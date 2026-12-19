# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay a compiled hub step and freeze its resource and feature ledgers.

[Role] Submit physical kernel plans and collect replay timing, memory, and feature receipts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from graphlib import CycleError, TopologicalSorter
from itertools import chain
from math import ceil, inf, isfinite, prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeAlias, TypeVar

from mindie_agent.contracts.abi_invocation import (
    AbiAttrArg,
    AbiInvocationSpec,
    AbiTensorArg,
    L1BackendKind,
)
from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, StackReleasePin
from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.hub.abi_resolver import (
    SUPERKERNEL_FAMILY,
    SuperKernelAbiBinding,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)
from mindie_agent.sim.hub.hardware_env import cold_datacopy_read_rate
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import (
    ROPE_PRECOMPUTE_SYMBOL,
    SealedSuperKernelProgram,
    companion_parent_id,
    seal_die_physics,
)
from mindie_agent.sim.hub.lowering.seal import superkernel_dcci_phase
from mindie_agent.sim.hub.lowering.types import same_rank_value
from mindie_agent.sim.hub.roofline import (
    US_PER_MS,
    CubeTimes,
    DramService,
    KernelReplayTiming,
    KernelResourceWork,
    SettledAccessService,
    dram_service,
    fixpipe_rate,
    kernel_roofline,
    l2_service_rate,
    ratio,
    step_roofline,
)
from mindie_agent.sim.ir import FabricPortKey
from mindie_agent.sim.ir.abi_derivation import ModeledAbiInvocationMemo
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DispatchEnvelopeSpec,
    DTypeCode,
    DTypePeakEntry,
    FabricTierSpec,
    OccurrenceKey,
    PortName,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    ResourceKey,
    parse_dtype_code,
)
from mindie_agent.sim.ir.feature_plan import (
    CaptureSegmentKey,
    FeatureExecutionEntry,
    FeatureExecutionReceipt,
)
from mindie_agent.sim.ir.hub_contracts import LeafFamilyRegistry, LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    StreamEventHandle,
    StreamWaitHandle,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import (
    MAX_WAVE_PHASES,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    ResourceWorkTerms,
    StageRole,
    TileWaveSpec,
    WavePhaseSpec,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import (
    LEAF_SPEC_KINDS,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.modeling_contracts import FusedLeafProgram
from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_enums import parse_kernel_family
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    ObsWallTiming,
    ReceiptScope,
    StepCaptureSummary,
    StepStreamSyncEdge,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    GMM_ACTIVATION_SCALE_PORTS,
    GMM_WEIGHT_SCALE_PORTS,
    HcclCommGroup,
    PhysicalCaptureDeclaration,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    ReplayRequestView,
    ReplaySsmBoundary,
    ReplayStars,
    SealedDiePhysics,
    SealedExecutionEnvelope,
    SealedRegionProgram,
    SealedRunnerTransfers,
    implicit_weight_scale_demand,
    kernel_work_totals,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    SubgraphConservationReceipt,
    verify_declared_work_and_scale_conservation,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Metric, Slot, scalar_present
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.capacity.ledger import (
    ScheduledLeafMemory,
    project_memory_capacity,
    settle_resident_memory,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.execution.cohort_launch import (
    PrefixedResourceView,
    launch_native_cohort,
)
from mindie_agent.sim.prediction.network.peaks import DirectedTransportService
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import tier_port_key
from mindie_agent.sim.prediction.operators.moe_transport import (
    bind_native_peer as bind_moe_native_peer,
)
from mindie_agent.sim.prediction.program.catalog import submit_pipeline_catalog
from mindie_agent.sim.prediction.program.pipeline import SerialRegionProgram
from mindie_agent.sim.prediction.program.stages import native_program_binding
from mindie_agent.sim.prediction.runtime.engine import (
    Allocation,
    Engine,
    Event,
    Resource,
    SubmissionState,
    check_active_deadline,
)
from mindie_agent.sim.prediction.runtime.engine_submit import LiveAccess
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf
from mindie_agent.sim.prediction.runtime.host_submission import (
    NS_PER_MS,
    DispatchInterval,
    StarsDescriptorQueue,
    SubmissionPolicy,
    _calibrated_stars_spec,
    _stars_is_noop_placeholder,
    clock_ns,
    framework_dispatch_proxy_ms,
    kernel_minimum_ms,
    net_stars_pacing,
    settle_obs_wall,
)
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    LeafMemoryAccessPattern,
    admit_memory_ledger,
    cache_policy_for_arch,
    primitive_working_set_sweep,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafAccessKey,
    LeafNativeStatus,
    LeafResourceBinding,
    LoweredLeafProgram,
    NativePeerBinder,
    lower_leaf_program,
    native_disabled_reason,
    resolve_leaf_service_modes,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AccessBinding,
    AddressRun,
    AddressRunPlan,
    BurstTurnRule,
    ByteLedger,
    CachePolicy,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
    StageLimit,
    VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.primitive_program import primitive_work
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.primitives.schema import PrimitiveTable, parse_primitive_table
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
from mindie_agent.sim.schema.device_input import (
    MemoryAccessBurstPenalty,
    MemoryAccessSpec,
    StarsSpec,
)
from mindie_agent.sim.schema.export_format import EXPOSED_BUCKET_MAP
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec
from mindie_agent.sim.schema.json_wire import decode_json_object
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.stack_contracts import validate_admission_commitment
from mindie_agent.sim.schema.workload import PrefixIdentity, RecoverSsmBoundary, RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.collectives.launch import _LaunchInput


@dataclass(frozen=True, slots=True)
class _ExposedBucket:
    resource: str
    duration_ns: int


@dataclass(frozen=True, slots=True)
class _Replay:
    kernels: tuple[EvaluatedKernelReceipt, ...]
    duration_us: float
    critical_path_us: float
    scalar_ranks: frozenset[int]
    host_dispatch_work_us: float = 0.0
    exposed_host_bubble_us: float = 0.0
    capture: StepCaptureSummary = StepCaptureSummary()
    exposed_ns: tuple[_ExposedBucket, ...] = ()
    stream_sync_edges: tuple[StepStreamSyncEdge, ...] = ()
    scheduled_by_die: tuple[tuple[int, tuple[ScheduledLeafMemory, ...]], ...] = ()
    step_span_ns: int = 0
    kernel_work: tuple[KernelResourceWork, ...] = ()
    subgraph_conservation: Slot[SubgraphConservationReceipt] = EMPTY_SLOT
    obs_wall: Slot[ObsWallTiming] = EMPTY_SLOT


def leaf_occurrence(op: PhysicalKernelOp, registry: LeafFamilyRegistry) -> PhysicalKernelOp:
    """Bind concrete graph operator names to the registered implementation owner."""
    implementation = op.abi_binding.implementation_id
    owner = next((descriptor.family_name for descriptor in registry.descriptors()
                  if implementation in descriptor.owned_implementation_ids), op.family)
    return replace(op, family=parse_kernel_family(owner)) if owner != op.family else op


def leaf_native_binder(program: LeafExecutionProgram) -> NativePeerBinder:
    if program.family != "moe_transport":
        raise ModelingError(f"leaf_native_peer_requires_protocol_binder:{program.family}")
    return bind_moe_native_peer


_LeafGeometryKey = tuple[Hashable, ...]
_LowerLeaf = Callable[[PhysicalKernelOp, ResolvedHardwareEnv], LoweredLeafProgram]


class PeriodicLeafLowering:
    """Share leaf lowering and fabric binding across layers with identical service."""

    def __init__(self, lower: _LowerLeaf, registry: LeafFamilyRegistry, *, occurrence_bound: frozenset[OccurrenceKey]=frozenset()) -> None:
        self._lower = lower
        self._occurrence_bound = occurrence_bound
        self._owners = {implementation: descriptor.family_name for descriptor in registry.descriptors()
                        for implementation in descriptor.owned_implementation_ids}
        self._entries: dict[tuple[tuple[int, int, int], int], tuple[Slot[HcclCommGroup], LoweredLeafProgram]] = {}
        self._local_templates: dict[tuple[str, int], LoweredLeafProgram] = {}
        self._ports: dict[int, tuple[tuple[TensorPortContract, ...], tuple[TensorPortContract, ...]]] = {}
        self._geometries: dict[_LeafGeometryKey, int] = {}
        self._geometry_ids: dict[_LeafGeometryKey, tuple[int, _LeafGeometryKey]] = {}

    def _port_geometry(self, ports: tuple[TensorPortContract, ...]) -> tuple[TensorPortContract, ...]:
        key = id(ports)
        if key not in self._ports:
            self._ports[key] = ports, tuple(
                replace(port, producer_op_id="", producer_rank=-1)
                if port.producer_kind == "persistent_buffer"
                else replace(port, producer_op_id="")
                for port in ports
            )
        return self._ports[key][1]

    def _geometry(self, op: PhysicalKernelOp, *, exchange: bool) -> int:
        # These leaves use producer identities only for lineage and emitted
        # ports. The engine's live residency still reads the original ports.
        objects = (op.abi_binding, op.spec, op.capture_eligibility.value if op.capture_eligibility.present else None,
                   op.stream_overlap.value if op.stream_overlap.present else None,
                   op.hccl_group.value if op.hccl_group.present else None, op.input_ports, op.output_ports)
        io_tensors = (
            (
                tuple((t.logical_shape, t.payload_bytes, t.physical_bytes, t.scale_bytes) for t in op.inputs),
                tuple((t.logical_shape, t.payload_bytes, t.physical_bytes, t.scale_bytes) for t in op.outputs),
            )
            if op.family in {"hyper_connections", "linear_attention"} and (op.inputs or op.outputs) else ()
        )
        scalars = op.family, op.workspace_bytes, op.stream_id, op.capture_mode, bool(op.inputs), io_tensors
        identity = (*scalars, *map(id, objects))
        if (cached := self._geometry_ids.get(identity)) is not None:
            return cached[0]
        spec = op.spec
        if exchange and isinstance(spec, MoeDispatchKernelSpec) and spec.routing.present:
            # This DAG reads the routing facts. The layer's contract ID is
            # provenance and remains on the physical occurrence.
            routing = replace(spec.routing.value, contract_id="")
            spec = replace(spec, routing=Slot.of(routing))
        shape = (*scalars, op.abi_binding, spec, op.capture_eligibility, op.stream_overlap,
                 op.hccl_group, self._port_geometry(op.input_ports), self._port_geometry(op.output_ports))
        geometry = self._geometries.setdefault(shape, len(self._geometries))
        self._geometry_ids[identity] = geometry, objects
        return geometry

    def bind(self, physical: PhysicalKernelOp, hw: ResolvedHardwareEnv, resources: dict[str, Resource], *, share_local: bool=False) -> tuple[PhysicalKernelOp, LoweredLeafProgram]:
        if physical.occurrence_key in self._occurrence_bound:
            return _bind_fabric(hw, physical, self._lower(physical, hw), resources)
        family = self._owners.get(physical.abi_binding.implementation_id, physical.family)
        spec = physical.spec
        local = not physical.hccl_group.present and (
            family in {
                "matrix", "mx_quant_matrix", "grouped_moe",
                "attention", "mla", "moe_routing", "vector", "rotary",
                "mla_prolog", "causal_conv", "paged_mla", "sharedkv",
                "kda", "hyper_connections", "linear_attention",
            }
            or (family == "sparse_indexer" and spec.kind == "cache_commit"
                and spec.state_plane == "gqa_kv" and not spec.transfer.present
                and spec.variant not in {"sparse_kv_offload", "pd_kv_handoff_cast"})
        )
        exchange = (family == "moe_transport" and spec.kind == "moe_dispatch"
                    and spec.variant in {"moe_alltoall", "moe_alltoallv",
                                            "moe_allgather_dispatch", "moe_reducescatter_combine"})
        # Allreduce consumes its sealed spec and communicator. The same rank
        # and stream can share the stage program across layers.
        allreduce = (
            family == "collectives"
            and spec.kind == "collective"
            and spec.collective in {"allreduce", "allgather", "reduce_scatter"}
        )
        if not (local or exchange or allreduce):
            return _bind_fabric(hw, physical, self._lower(physical, hw), resources)
        replica, stage, die, op_id = physical.occurrence_key
        key = (replica, stage, die), self._geometry(physical, exchange=exchange)
        template_key = None
        if share_local and local and stage == 0:
            # Local builders put the die only in their HBM addresses. The
            # shadow's service template is used only for proof and projection.
            template_key = op_id, key[1]
            if (template := self._local_templates.get(template_key)) is not None:
                return physical, template
        if (binding := self._entries.get(key)) is None:
            physical, leaf = _bind_fabric(hw, physical, self._lower(physical, hw), resources)
            binding = self._entries[key] = physical.hccl_group, leaf
        group, entry = binding
        source = entry.source
        if (template_key is not None and not group.present and not entry._resource_lowering.present
                and not source.native_peer.present
                and not source.stream_overlap.signal_events and not source.stream_overlap.wait_events):
            self._local_templates[template_key] = entry
        if group != physical.hccl_group:
            physical = replace(physical, hccl_group=group)
        return physical, entry


def _occurrence_lineage(op: PhysicalKernelOp, lineage: CaptureAndCalibrationLineage) -> CaptureAndCalibrationLineage:
    if lineage.occurrence_key == op.occurrence_key:
        return lineage
    return CaptureAndCalibrationLineage(
        occurrence_key=op.occurrence_key,
        source_logical_ids=op.source_logical_ids,
        family=lineage.family,
        implementation_id=lineage.implementation_id,
        aclnn_symbol=lineage.aclnn_symbol,
        core_type=lineage.core_type,
        capture=lineage.capture,
        theoretical_bound=lineage.theoretical_bound,
        primitive_manifest_sha256=lineage.primitive_manifest_sha256,
        upstream_source_ref=lineage.upstream_source_ref,
    )


def _occurrence_source(op: PhysicalKernelOp, source: LeafExecutionProgram) -> LeafExecutionProgram:
    if source.occurrence_key == op.occurrence_key:
        return source
    if source.family == "grouped_moe":
        outputs = tuple(replace(port, producer_op_id=op.occurrence_key[-1]) for port in source.emitted_ports)
    elif source.family == "mx_quant_matrix" and len(source.emitted_ports) == len(op.output_ports):
        outputs = tuple(
            replace(src_port, producer_op_id=op_port.producer_op_id)
            for src_port, op_port in zip(source.emitted_ports, op.output_ports, strict=True)
        )
    else:
        outputs = (*op.output_ports, *source.emitted_ports[len(op.output_ports):])
    return replace(source, occurrence_key=op.occurrence_key, lineage=_occurrence_lineage(op, source.lineage),
                   emitted_ports=outputs)


ReplayKey: TypeAlias = tuple[int, str]
CaptureGroup: TypeAlias = tuple[int, int, int, str, CaptureSegmentKey | int | str, int]
CaptureUpdates: TypeAlias = Mapping[CaptureGroup, Mapping[int | str, list[ReplayKey]]]
_EMPTY_CAPTURE = PhysicalCaptureDeclaration()
_ReplayDependencies = Mapping[ReplayKey, tuple[ReplayKey, ...]]
_EventProducers = Mapping[str, tuple[ReplayKey, StreamEventHandle]]
_Admitted = Mapping[ReplayKey, tuple[str, Event]]
_LaunchGroup = ReplayKey | tuple[tuple[int, ...], str, str, int, int]
_PortSignature = tuple[int, float, str, str, int]


_RankSource: TypeAlias = Sequence[tuple[int, Sequence[LogicalOpNode]]]


def _restore_ssm_boundary(boundary: ReplaySsmBoundary) -> RecoverSsmBoundary:
    return RecoverSsmBoundary(
        null_block_id=boundary.null_block_id,
        source_state_idx=Override(boundary.source_state_idx),
        final_state_idx=boundary.final_state_idx,
        boundary_state_idx=boundary.boundary_state_idx,
        boundary_tokens=boundary.boundary_tokens,
    )


def _restore_request_view(view: ReplayRequestView | RequestView) -> RequestView:
    if isinstance(view, RequestView):
        return view
    return RequestView(
        request_id=view.request_id,
        q_len=view.q_len,
        context=view.context,
        samples=view.samples,
        phase=view.phase,
        prefix_tokens=view.prefix_tokens,
        priority=view.priority,
        padding=view.padding,
        semantic_phase=view.semantic_phase,
        execution_mode=view.execution_mode,
        media_encoded=view.media_encoded,
        draft_verify=view.draft_verify,
        draft_prepare=view.draft_prepare,
        draft_proposal_tokens=view.draft_proposal_tokens,
        draft_accepted_tokens=view.draft_accepted_tokens,
        draft_advanced_tokens=view.draft_advanced_tokens,
        prompt_tokens=view.prompt_tokens,
        global_q_len=view.global_q_len,
        query_ranges=view.query_ranges,
        prefix_identity=PrefixIdentity(view.prefix_identity.cache_key, view.prefix_identity.generation),
        padded_q_len=view.padded_q_len,
        padded_seq_len=view.padded_seq_len,
        state_version=view.state_version,
        state_slot=view.state_slot,
        state_generation=view.state_generation,
        previous_state_publication=view.previous_state_publication,
        next_draft_proposal_tokens=view.next_draft_proposal_tokens,
        mamba_block_table=view.mamba_block_table,
        recover_ssm_boundary=view.recover_ssm_boundary.map(_restore_ssm_boundary),
        draft_acceptance_resolved=view.draft_acceptance_resolved,
    )


def physical_request_views(plan: PhysicalKernelPlan) -> Mapping[int, tuple[RequestView, ...]]:
    """Project sealed views onto the request interface used by the workload engine."""
    return {replica: tuple(map(_restore_request_view, views)) for replica, views in plan.requests_by_replica}


def _op_capture_declarations(executable: _RankSource) -> dict[ReplayKey, PhysicalCaptureDeclaration]:
    return replay_declarations(
        ((replica, node.op_id), fr.node_capture(node)) for replica, nodes in executable for node in nodes
    )


def replay_declarations(
    sources: Iterable[tuple[ReplayKey, PhysicalCaptureDeclaration]],
) -> dict[ReplayKey, PhysicalCaptureDeclaration]:
    """Keep only frozen fields required by physical replay."""
    rows: dict[ReplayKey, PhysicalCaptureDeclaration] = {}
    projected: dict[PhysicalCaptureDeclaration, PhysicalCaptureDeclaration] = {}
    for key, source in sources:
        capture = projected.get(source)
        if capture is None:
            capture = PhysicalCaptureDeclaration(
                source.layer, source.segment, source.segment_ordinal, source.epoch, source.bucket,
                source.mode, source.requires_mutable_task_update, source.requires_d2h_sync,
                source.host_sync, source.producer_scope,
            )
            projected[source] = capture
        rows[key] = capture
    return rows


def _capture_group(kernel: PhysicalKernelOp, declaration: PhysicalCaptureDeclaration) -> CaptureGroup:
    replica, stage, rank, _ = kernel.occurrence_key
    return replica, stage, rank, kernel.capture_mode, declaration.segment.value if declaration.segment.present else declaration.segment_ordinal, declaration.epoch


def _capture_occurrences(
    by_key: dict[ReplayKey, PhysicalKernelOp], lowered: dict[ReplayKey, LoweredLeafProgram],
    declarations: dict[ReplayKey, PhysicalCaptureDeclaration],
) -> None:
    blocked = {key for key, leaf in lowered.items()
               if not (by_key[key].capture_eligibility.value_or(leaf.source.lineage.capture)).graph_capturable}
    full_blocked = {_capture_group(by_key[key], declarations.get(key, _EMPTY_CAPTURE)) for key in blocked
                    if by_key[key].capture_mode == "aclgraph_full"}
    segment_epochs: defaultdict[tuple[int, int, int], int] = defaultdict(int)
    for key, op in by_key.items():
        mode = op.capture_mode
        leaf = lowered[key]
        capture = op.capture_eligibility.value_or(leaf.source.lineage.capture)
        raw = declarations.get(key, _EMPTY_CAPTURE)
        if mode != "eager" and (key in blocked or _capture_group(op, raw) in full_blocked):
            mode = "eager"
        if mode != capture.effective_capture_mode:
            capture = replace(capture, effective_capture_mode=mode)
        if mode != op.capture_mode:
            by_key[key] = replace(op, capture_mode=mode)
        if capture is not leaf.source.lineage.capture and not same_rank_value(capture, leaf.source.lineage.capture):
            lowered[key] = replace(leaf, source=replace(leaf.source, lineage=replace(leaf.source.lineage, capture=capture)))
        stream_group = op.occurrence_key[0], op.occurrence_key[1], op.occurrence_key[2]
        if mode == "eager":
            segment_epochs[stream_group] += 1
        elif mode == "aclgraph_piecewise":
            declarations[key] = replace(raw, epoch=segment_epochs[stream_group])


def _mutable_graph_task(
    kernel: PhysicalKernelOp, declaration: PhysicalCaptureDeclaration, leaf: Slot[LoweredLeafProgram],
) -> bool:
    eligibility = leaf.value.source.lineage.capture if leaf.present else (kernel.capture_eligibility.value if kernel.capture_eligibility.present else None)
    return bool((eligibility and eligibility.requires_mutable_task_update)
                or declaration.requires_mutable_task_update.value_or(False))


def _graph_task_updates(
    kernels: tuple[PhysicalKernelOp, ...], declarations: Mapping[ReplayKey, PhysicalCaptureDeclaration],
    lowered: Mapping[ReplayKey, LoweredLeafProgram],
) -> CaptureUpdates:
    layers: defaultdict[CaptureGroup, defaultdict[int | str, list[ReplayKey]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for kernel in kernels:
        replica, _, _, op_id = kernel.occurrence_key
        key = replica, op_id
        raw = declarations.get(key, _EMPTY_CAPTURE)
        if kernel.capture_mode != "eager" and _mutable_graph_task(kernel, raw, Slot.of(lowered[key]) if key in lowered else Slot()):
            layers[_capture_group(kernel, raw)][(raw.layer.value if raw.layer.present else op_id)].append(key)
    return layers


def _capture_summary(
    kernels: tuple[PhysicalKernelOp, ...], declarations: Mapping[ReplayKey, PhysicalCaptureDeclaration],
    lowered: Mapping[ReplayKey, LoweredLeafProgram], envelope: Slot[DispatchEnvelopeSpec], *,
    graph_replays: int, updates: int,
) -> StepCaptureSummary:
    modes: set[str] = set()
    buckets: set[int] = set()
    reasons: set[str] = set()
    for kernel in kernels:
        replica, _, _, op_id = kernel.occurrence_key
        key = replica, op_id
        raw = declarations.get(key, _EMPTY_CAPTURE)
        leaf = lowered.get(key)
        eligibility = leaf.source.lineage.capture if leaf is not None else (kernel.capture_eligibility.value if kernel.capture_eligibility.present else None)
        if kernel.capture_mode == "eager":
            if eligibility and (reason := eligibility.blocker_reason or eligibility.aicpu_fallback_reason):
                reasons.add(reason)
            continue
        modes.add(kernel.capture_mode)
        if raw.bucket.present:
            buckets.add(raw.bucket.value)
    mode: Literal["aclgraph_piecewise", "aclgraph_full"] = "aclgraph_piecewise" if "aclgraph_piecewise" in modes else "aclgraph_full"
    return StepCaptureSummary(
        mode if graph_replays else "eager", Slot.of(max(buckets)) if graph_replays and buckets else Slot(),
        updates,
        updates * envelope.value.mutable_task_update_ms * US_PER_MS if envelope.present else 0.0,
        graph_replays, Slot.of(",".join(sorted(reasons))) if reasons else Slot(),
    )


def _memory(
    plan: PhysicalKernelPlan, scheduled_by_die: Mapping[int, tuple[ScheduledLeafMemory, ...]],
) -> MemoryCapacityReceipt:
    capacity = plan.execution_envelope.value.capacity_state
    return project_memory_capacity(settle_resident_memory(
        capacity.resident_baseline.value, plan.hardware_env, scheduled_by_die,
    ))


def _path_floor(
    dependencies: Mapping[ReplayKey, tuple[ReplayKey, ...]], floors: Mapping[ReplayKey, float],
) -> float:
    finish: dict[ReplayKey, float] = {}
    for key in TopologicalSorter(dependencies).static_order():
        predecessors = dependencies.get(key, ())
        if key in floors:
            finish[key] = floors[key] + max((finish[dep] for dep in predecessors), default=0.0)
        elif key in dependencies:
            raise ModelingError(f"kernel_resource_floor_missing:{key}")
        else:
            # External predecessors are ready at the boundary of the local cut.
            finish[key] = 0.0
    return max(finish.values(), default=0.0)


_TransportResult = TypeVar("_TransportResult")


@dataclass(frozen=True, slots=True)
class _TransportShape:
    coordinate: int
    stage: int
    role: str
    family: str
    implementation: str
    dtype: str
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    logical_output_shapes: tuple[tuple[int, ...], ...]
    output_shape: Slot[tuple[int, ...]]
    wire_bytes: float
    sharding: OpShardingContract
    quant: OpQuantContract
    moe: OpMoeContract
    memory: OpMemoryContract
    transport: Slot[TransportExecutionDeclaration]
    execution_core: str
    producer_scope: str


def _node_wire_bytes(node: LogicalOpNode) -> float:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    if node.execution.lowering.resource_work.present and node.execution.lowering.resource_work.value.hccl_bytes > 0.0:
        return float(node.execution.lowering.resource_work.value.hccl_bytes)
    return derive_node_link_bytes(node)


class TransportShapeMemo(Generic[_TransportResult]):
    """Memoize directed transport work within one topology and projection mode."""

    def __init__(self, build: Callable[[LogicalOpNode, int], _TransportResult]) -> None:
        self._build = build
        self._entries: dict[_TransportShape, tuple[_TransportResult, str]] = {}

    def resolve(self, node: LogicalOpNode, coordinate: int) -> tuple[_TransportResult, str]:
        # MegaMoE names its dispatch and combine communicators independently.
        if node.execution.moe.megamoe_geometry.present:
            return self._build(node, coordinate), node.op_id
        sharding = (
            replace(
                node.sharding, collective_id=EMPTY_SLOT,
                reverse_of_collective=EMPTY_SLOT, reverse_of_collective_parts=(),
            )
            if (
                node.sharding.collective_id.present
                or node.sharding.reverse_of_collective.present
                or node.sharding.reverse_of_collective_parts
            )
            else node.sharding
        )
        moe = (
            replace(node.execution.moe, moe_init_routing=EMPTY_SLOT)
            if node.execution.moe.moe_init_routing.present
            else node.execution.moe
        )
        low = node.execution.lowering
        family = low.semantic_family.value.value if low.semantic_family.present else node.semantic_kind
        impl = (
            low.implementation.value if low.implementation.present
            else low.kernel.value.value if low.kernel.present else ""
        )
        in_shapes = (
            tuple(port.shape.value_or(()) for port in node.ports.tensor_inputs)
            if node.ports.tensor_inputs else tuple(spec.shape for spec in node.logical_inputs)
        )
        out_shapes = (
            tuple(port.shape.value_or(()) for port in node.ports.tensor_outputs)
            if node.ports.tensor_outputs else tuple(spec.shape for spec in node.logical_outputs)
        )
        key = _TransportShape(
            coordinate, node.stage, node.role, family, impl, fr.node_primary_dtype(node).value,
            in_shapes, out_shapes, tuple(spec.shape for spec in node.logical_outputs),
            node.ports.output_shape, _node_wire_bytes(node),
            sharding, node.quant, moe, node.execution.memory, node.execution.transport,
            low.execution_core.text_or(""), node.capture.value.producer_scope if node.capture.present else "",
        )
        if key not in self._entries:
            self._entries[key] = self._build(node, coordinate), node.op_id
        return self._entries[key]


def _directed_cut_us(service: DirectedTransportService, node: LogicalOpNode, replica: int) -> Slot[float]:
    bound = service.bound_ms(node, replica)
    return Slot.of(bound.value * US_PER_MS) if bound.present else EMPTY_SLOT


def _companion_logical_node(
    op: PhysicalKernelOp, op_id: str, stage: int, phase: str, shape: tuple[int, ...], dtype: str, impl: str,
) -> LogicalOpNode:
    role: LogicalRole = "prefill" if phase == "prefill" else "mixed" if phase == "mixed" else "decode"
    dt = parse_dtype_code(dtype) if dtype else DTypeCode.BF16
    nbytes = int(round(prod(shape) * dtype_bytes(dt.value))) if shape else 0
    outs = (TensorSpec("output", shape, dt, nbytes),)
    fam = parse_kernel_family(op.family)
    return LogicalOpNode(
        op_id=op_id, semantic_kind=fam, layer_idx=-1, role=role,
        logical_inputs=(), logical_outputs=outs, data_deps=(), control_deps=(),
        quant_role=fam, stage=stage,
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of(impl))),
    )


def _iter_rank_logical_nodes(executable: _RankSource) -> Iterator[tuple[int, tuple[LogicalOpNode, ...]]]:
    for replica, nodes in executable:
        yield replica, tuple(nodes)


_IntraLinkSignature: TypeAlias = tuple[
    tuple[int, ...], str, float, float, str, int, int, int, int,
    float, float, float, float, tuple[tuple[int, float], ...],
    str, str, tuple[CollectiveBandSpec, ...], str, str, str, float,
    tuple[CollectiveBandSpec, ...],
]


def _symmetric_tp_replica_map(topology: Topology) -> dict[tuple[int, int], int]:
    """Map single-node DP replicas with isomorphic intra-replica sub-topologies to a template replica."""
    parallel = topology.parallel
    dp = max(1, int(parallel.external_dp) * int(parallel.dp))
    pp = max(1, int(parallel.pp))
    if dp <= 1 or not topology.machine.dies:
        return {}
    ranks_by_coord: dict[tuple[int, int], tuple[int, ...]] = {}
    rank_owner: dict[int, tuple[int, int, int]] = {}
    for replica in range(dp):
        for stage in range(pp):
            ranks = topology.ranks(replica, stage)
            if len(ranks) <= 1:
                continue
            nodes = {topology._node_of(r) for r in ranks}
            if len(nodes) != 1:
                continue
            ranks_by_coord[replica, stage] = ranks
            for pos, r in enumerate(ranks):
                rank_owner[r] = (replica, stage, pos)
    if not ranks_by_coord:
        return {}
    intra_links: dict[tuple[int, int], list[_IntraLinkSignature]] = defaultdict(list)
    for link in topology.links.values():
        if not link.members:
            continue
        first_owner = rank_owner.get(link.members[0])
        if first_owner is None:
            continue
        coord = (first_owner[0], first_owner[1])
        positions: list[int] = []
        same_coord = True
        for member in link.members:
            owner = rank_owner.get(member)
            if owner is None or owner[0] != coord[0] or owner[1] != coord[1]:
                same_coord = False
                break
            positions.append(owner[2])
        if not same_coord:
            continue
        link_scope = topology._link_scope.get(link.name)
        channel_rail = topology._channel_rail.get(link.channel)
        channel_startup = topology._channel_startup_ms.get(link.channel)
        channel_bands = topology._channel_bands.get(link.channel)
        intra_links[coord].append((
            tuple(sorted(positions)),
            link.channel,
            link.capacity_bytes_per_ms,
            link.latency_us,
            link.semantics,
            link.transaction_bytes.value_or(-1),
            link.alignment_bytes,
            link.protocol_overhead_bytes,
            link.switch_hops,
            link.switch_hop_latency_us.value_or(-1.0),
            link.switch_capacity_bytes_per_ms.value_or(-1.0),
            link.bw_utilization,
            link.peak_capacity_bytes_per_ms.value_or(-1.0),
            tuple(sorted((rank_owner[m][2], rate) for m, rate in link.endpoint_rates if m in rank_owner)),
            link.scope.value_or(""),
            str(link.rail_id),
            link.protocol_bands,
            link.protocol,
            link_scope if link_scope is not None else "",
            str(channel_rail) if channel_rail is not None else "",
            channel_startup if channel_startup is not None else 0.0,
            channel_bands if channel_bands is not None else (),
        ))
    template_by_sig: dict[Hashable, int] = {}
    canonical: dict[tuple[int, int], int] = {}
    dies = topology.machine.dies
    for coord, ranks in ranks_by_coord.items():
        replica, stage = coord
        base_pkg = topology._package_key(ranks[0])[1]
        die_sig = tuple(
            (
                topology._package_key(r)[1] - base_pkg,
                dies[topology._rank_device[r]].memory_bytes,
                dies[topology._rank_device[r]].rates,
                dies[topology._rank_device[r]].launch_us,
            )
            for r in ranks
        )
        coord_links = intra_links.get(coord)
        link_sig = tuple(sorted(coord_links if coord_links is not None else (), key=repr))
        sig: Hashable = (stage, len(ranks), die_sig, link_sig, topology._matches_p18_scope(ranks))
        canonical[coord] = template_by_sig.setdefault(sig, replica)
    return canonical


def _directed_cuts(
    topology: Slot[Topology], executable: _RankSource, typed: Collection[ReplayKey],
) -> dict[ReplayKey, float]:
    cuts: dict[ReplayKey, float] = {}
    memo: Slot[TransportShapeMemo[Slot[float]]] = EMPTY_SLOT
    tp_canonical: dict[tuple[int, int], int] = (
        _symmetric_tp_replica_map(topology.value) if topology.present else {}
    )
    ep_canonical: dict[tuple[int, tuple[tuple[int, ...], ...]], int] = {}
    for replica, nodes in _iter_rank_logical_nodes(executable):
        for node in nodes:
            key = replica, node.op_id
            if key not in typed or _node_wire_bytes(node) <= 0.0:
                continue
            if not memo.present:
                service = DirectedTransportService(topology)
                memo = Slot.of(TransportShapeMemo(partial(_directed_cut_us, service)))
            coord = replica
            lookup_node = node
            if topology.present and not node.execution.moe.megamoe_geometry.present:
                axis_name = node.sharding.group_axis.value.value if node.sharding.group_axis.present else ""
                src_stage = node.sharding.source_stage.value_or(node.stage)
                if (
                    tp_canonical
                    and (node.semantic_kind == "tp_allreduce" or axis_name == "tp")
                    and (mapped := tp_canonical.get((replica, src_stage))) is not None
                ):
                    ranks = topology.value.ranks(replica, src_stage)
                    if (
                        (not node.sharding.group_ranks or node.sharding.group_ranks == ranks)
                        and (
                            not node.sharding.comm_group_size.present
                            or node.sharding.comm_group_size.value <= len(ranks)
                        )
                    ):
                        coord = mapped
                        if mapped != replica and node.sharding.group_ranks:
                            lookup_node = replace(
                                node,
                                sharding=replace(
                                    node.sharding,
                                    group_ranks=topology.value.ranks(mapped, src_stage),
                                ),
                            )
                elif axis_name == "ep" and not node.sharding.group_ranks:
                    ep_groups = topology.value.groups("ep", replica, src_stage)
                    if ep_groups:
                        coord = ep_canonical.setdefault((src_stage, ep_groups), replica)
            result, _ = memo.value.resolve(lookup_node, coord)
            if result.present:
                cuts[key] = result.value
    return cuts


_AIC_ENGINE_PIPES = frozenset({"cube", "mte1", "mte2_aic", "fixpipe"})
_AIV_ENGINE_PIPES = frozenset({"vector", "mte2_aiv", "mte3", "scalar_store_issue", "gm_hbm_cacheline_128b"})
_AIC_ENGINE_PREFIXES = ("mte1_", "mte2_aic_")
_AIV_ENGINE_PREFIXES = ("mte2_aiv_", "mte3_", "reg_", "ub_", "pipe_", "simt")


def _pipe_units(pipe: str, arch: DieMicroarchSpec) -> int:
    if pipe in _AIC_ENGINE_PIPES or pipe.startswith(_AIC_ENGINE_PREFIXES):
        return arch.aic_count
    if pipe in _AIV_ENGINE_PIPES or pipe.startswith(_AIV_ENGINE_PREFIXES):
        return arch.aiv_count
    return 1


def _typed_engine_spec(hw: ResolvedHardwareEnv, kernels: tuple[PhysicalKernelOp, ...]) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    arch = hw.microarch.value if hw.microarch.present else None
    rates = {pipe: arch.chip_pipe_rate(pipe) / 1_000 for pipe, amount in arch.pipe_rates_per_s if amount > 0} if arch else {}
    overlay = dict(hw.rate_overlay.value.rates) if hw.rate_overlay.present else {}
    modes = resolve_leaf_service_modes(hw)
    rates.update((pipe, value / US_PER_MS) for pipe, value in overlay.items()
                 if pipe != "cube" and not modes.has(pipe) and value > 0)
    for name, mode in modes.items():
        rates.pop(name, None)
        rates.setdefault(mode.role, mode.physical_rate_per_s / US_PER_MS)
    rates["cube"] = 1.0  # Cube demand is normalized to milliseconds at the selected precision.
    rates.setdefault("vector", dict(hw.vector_peaks_tflops)["vector"] * 1e9)
    rates.setdefault("hbm", hw.hbm_peak_gbps * 1e6)
    if hw.fabric.present:
        # Shared per-die SDMA injection is bounded by the fastest reachable
        # D2D endpoint. Each transfer also carries its own route-specific cap.
        fabric = hw.fabric.value
        peak = max((tier.aggregate_physical_peak_gbps(tier.domain_max_ranks)
                    for tier in fabric.tiers if tier.scope != "host"), default=0.0)
        if peak > 0:
            rates.setdefault("sdma", min(peak * 1e6, rates["hbm"]))
    if hw.aicpu_count:
        rates["aicpu"] = hw.aicpu_count
    if (l2_rate := l2_service_rate(hw)) > 0 and isfinite(l2_rate):
        rates["l2"] = l2_rate / US_PER_MS
    pools = (
        {
            "l1": arch.l1_bytes,
            "l0a": arch.l0a_bytes,
            "l0b": arch.l0b_bytes,
            "l0c": arch.l0c_bytes,
            "ub": arch.ub_bytes,
            "l2": arch.l2_bytes,
            "hbm": hw.installed_hbm_bytes,
            "ssbuffer": arch.l1_bytes,
        }
        if arch
        else {}
    )
    pool_units = (
        {
            "l1": arch.aic_count,
            "l0a": arch.aic_count,
            "l0b": arch.aic_count,
            "l0c": arch.aic_count,
            "ssbuffer": arch.aic_count,
            "ub": arch.aiv_count,
            "l2": 1,
            "hbm": 1,
        }
        if arch
        else {}
    )
    return rates, pools, pool_units



def _cube_service_hardware(hw: ResolvedHardwareEnv) -> ResolvedHardwareEnv:
    """Bind calibrated Cube service ceilings without mutating nominal architectural peaks."""
    overlay = hw.rate_overlay.value if hw.rate_overlay.present else None
    if overlay is None:
        return hw
    native_dtypes: frozenset[str] = (
        frozenset(dtype.value for dtype in hw.microarch.value.native_matrix_dtypes)
        if hw.microarch.present else frozenset()
    )
    bound_peaks = ComputeArchSpec.bind_calibrated_cube_peaks(
        hw.cube_peaks_tflops,
        overlay.compute_peaks,
        native_matrix_dtypes=native_dtypes,
    )
    return hw if bound_peaks == hw.cube_peaks_tflops else replace(
        hw, cube_peak_entries=tuple(DTypePeakEntry(ResourceKey(dtype), rate) for dtype, rate in bound_peaks),
    )


def _resource(pipe: str, rate: float, arch: Slot[DieMicroarchSpec], *, prefix: str="") -> Resource:
    units = int(rate) if pipe == "aicpu" else _pipe_units(pipe, arch.value) if arch.present else 1
    return Resource(f"{prefix}{pipe}", rate, units=units)


def _typed_engine(hw: ResolvedHardwareEnv, kernels: tuple[PhysicalKernelOp, ...]) -> Engine:
    rates, pools, pool_units = _typed_engine_spec(hw, kernels)
    return Engine(
        (*tuple(_resource(pipe, rate, hw.microarch) for pipe, rate in rates.items()),
         Resource("framework_dispatch", 1.0), Resource("host_dispatch", 1.0)),
        pools=pools,
        pool_units=pool_units,
        pipeline_catalog_submitter=Slot.of(submit_pipeline_catalog),
    )


def _fabric_group(hw: ResolvedHardwareEnv, op: PhysicalKernelOp, source: LeafExecutionProgram) -> Slot[HcclCommGroup]:
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is not None and group.fabric_tier != "infer":
        return Slot.of(group)
    if group is None and not source.total_work.hccl_bytes:
        return EMPTY_SLOT
    die = op.occurrence_key[2]
    ranks = group.ranks if group is not None else (die,)
    fabric = hw.fabric.value if hw.fabric.present else None
    if fabric is None:
        raise ModelingError(f"link_fabric_tier_missing:{op.occurrence_key}")
    if group is None:
        # The leaf may publish wire work even when the logical node declared zero bytes.
        tiers = {term.fabric.value.port.port_or_rail_id.partition(":")[0]
                 for stage, _ in source.stage_runs() for term in stage.work.extended
                 if term.fabric.present}
        if len(tiers) > 1:
            raise ModelingError(f"link_fabric_tier_ambiguous:{op.occurrence_key}")
        tier = (tier_result.value if (tier_result := fabric.tier(next(iter(tiers)))).found else None) if tiers else None
    else:
        tier = None
    if tier is None:
        pod_width = (fabric.superpod_size.value if fabric.superpod_size.present else None) or fabric.ranks_per_node
        tier = fabric.resolve_tier_for_group(
            len(ranks), spans_packages=len({rank // fabric.dies_per_package for rank in ranks}) > 1,
            spans_nodes=len({rank // fabric.ranks_per_node for rank in ranks}) > 1,
            spans_pods=len({rank // pod_width for rank in ranks}) > 1,
        )
    if group is None:
        group = HcclCommGroup(f"leaf:{die}", ranks, "HCCS")
    return Slot.of(replace(group, fabric_tier=tier.tier,
                           effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks))))


def _bind_fabric(hw: ResolvedHardwareEnv, op: PhysicalKernelOp, leaf: LoweredLeafProgram, resources: dict[str, Resource]) -> tuple[PhysicalKernelOp, LoweredLeafProgram]:
    source = leaf.source
    group = fabric_group.value if (fabric_group := _fabric_group(hw, op, source)).present else None
    if group is None and not any(
        stage.work.hccl_bytes or any(term.fabric.present
                                     for term in stage.work.extended)
        for stage, _ in source.stage_runs()
    ):
        return op, leaf
    fabric = hw.fabric.value if hw.fabric.present else None
    default_tier = (tier_result.value if (tier_result := fabric.tier(group.fabric_tier)).found else None) if fabric and group else None
    die = op.occurrence_key[2]
    changed = False

    def register(port: FabricPortKey, tier: Slot[FabricTierSpec], explicit_rate: float = 0.0) -> None:
        row = port.engine_resource_name
        if not tier.present and not explicit_rate:
            raise ModelingError(f"link_fabric_tier_missing:{row}")
        rate = explicit_rate or tier.value.service_bw_gbps * tier.value.rails * 1e6
        if row not in resources:
            resources[row] = Resource(row, rate)
        elif resources[row].rate != rate:
            raise ModelingError(f"fabric_port_rate_mismatch:{row}")

    def bind(stage: LeafStageSpec) -> LeafStageSpec:
        nonlocal changed
        work = stage.work
        terms = list(work.extended)
        if work.hccl_bytes:
            if default_tier is None or fabric is None or group is None:
                raise ModelingError(f"link_fabric_tier_missing:{op.occurrence_key}")
            peers = tuple(rank for rank in group.ranks if rank != die) or (die,)
            peer = peers[0]
            if default_tier.scope == "host":
                direction: Literal["d2h", "h2d"] = "d2h" if default_tier.tier == "host_d2h" else "h2d"
                port = FabricPortKey("pcie_rc", die // fabric.ranks_per_node, default_tier.tier, direction)
                terms.append(fabric_pipe_work("hccl_tx", work.hccl_bytes, port))
            else:
                tx = tier_port_key(default_tier, die, peer, fabric.ranks_per_node, "tx")
                rx = tier_port_key(default_tier, peer, die, fabric.ranks_per_node, "rx")
                terms.extend((fabric_pipe_work("hccl_tx", work.hccl_bytes, tx),
                              fabric_pipe_work("hccl_rx", work.hccl_bytes, rx)))
        rows: set[str] = set()
        switch_load: dict[FabricPortKey, float] = defaultdict(float)
        for term in terms:
            if not term.fabric.present:
                continue
            binding = term.fabric.value
            port = binding.port
            tier_name = port.port_or_rail_id.partition(":")[0]
            tier = ((tier_result.value if (tier_result := fabric.tier(tier_name)).found else None) if fabric else None) or default_tier
            register(port, Slot.of(tier) if tier is not None else EMPTY_SLOT, binding.port_rate)
            rows.add(port.engine_resource_name)
            if fabric is not None and tier is not None and tier.switch_capacity_gbps.present and port.resource_kind != "switch_rail":
                domain = port.node_id * fabric.ranks_per_node // tier.domain_max_ranks
                switch = FabricPortKey("switch_rail", domain, tier.tier, port.direction)
                register(switch, Slot.of(tier), tier.switch_capacity_gbps.value * 1e6)
                switch_load[switch] += term.amount
        if source.native_peer.present or not rows:
            return stage
        terms.extend(fabric_pipe_work("switch_plane", amount, port) for port, amount in switch_load.items())
        link_cap = min((cap.max_rate for cap in stage.caps if cap.pipe_name in {"link", "hccl"}), default=inf)
        caps = tuple(cap for cap in stage.caps if cap.pipe_name not in {"link", "hccl"} and (
            cap.pipe_name not in rows or link_cap == inf
        ))
        if link_cap != inf:
            caps += tuple(PipeCapTerm(ResourceKey(row), min(link_cap, min(
                (cap.max_rate for cap in stage.caps if cap.pipe_name == row), default=inf,
            ))) for row in sorted(rows))
        if work.hccl_bytes or switch_load or caps != stage.caps:
            changed = True
            return replace(stage, work=replace(work, hccl_bytes=0, extended=tuple(terms)), caps=caps)
        return stage

    service = map_leaf_stages(source, bind)
    if changed:
        leaf = lower_leaf_program(service.bind_vector_service(dict(hw.vector_peaks_tflops)), hw)
        leaf = replace(leaf, source=service)
    return (replace(op, hccl_group=Slot.of(group) if group is not None else Slot.empty())
            if group != (op.hccl_group.value if op.hccl_group.present else None) else op), leaf


class _CohortQueue(Protocol):
    def submit_ready(
        self, engine: Engine, name: str, ready: Event, completed: Event, *,
        interval_ms: float, first_ms: float, declared_pacing: bool = False,
    ) -> tuple[Event, Event]: ...


@dataclass(slots=True)
class _SubmissionQueues(SubmissionState):
    cohort: dict[int, _CohortQueue] = field(default_factory=dict)
    scoped: dict[str, StarsDescriptorQueue] = field(default_factory=dict)

    def clear(self) -> None:
        self.cohort.clear()
        self.scoped.clear()


def _submission_queues(engine: Engine) -> _SubmissionQueues:
    if not engine.submission_state.present:
        state = _SubmissionQueues()
        engine.submission_state = Slot.of(state)
        return state
    existing = engine.submission_state.value
    if not isinstance(existing, _SubmissionQueues):
        raise ModelingError("invalid_engine_submission_state")
    return existing


def _restore_stars(sealed: ReplayStars) -> StarsSpec:
    return StarsSpec(
        queue_scope=sealed.queue_scope,
        queue_depth=sealed.queue_depth,
        lanes=sealed.lanes,
        issue_interval_us=sealed.issue_interval_us,
        first_issue_us=sealed.first_issue_us,
        release_policy=sealed.release_policy,
        evidence_id=sealed.evidence_id,
    )


def _stars_spec(device: SealedDiePhysics, envelope: Slot[DispatchEnvelopeSpec]) -> Slot[StarsSpec]:
    if not device.stars.present:
        return EMPTY_SLOT
    stars = _restore_stars(device.stars.value)
    if _stars_is_noop_placeholder(stars):
        return Slot.of(_calibrated_stars_spec(stars, envelope.value)) if envelope.present else EMPTY_SLOT
    return Slot.of(stars)


def _scoped_stars_queues(
    engine: Engine, kernels: tuple[PhysicalKernelOp, ...], devices: Mapping[int, SealedDiePhysics],
    specs: Mapping[int, StarsSpec], namespace: str,
) -> dict[tuple[int, int, int], StarsDescriptorQueue]:
    registry = _submission_queues(engine).scoped
    queues = {}
    for replica, stage, die, _ in (op.occurrence_key for op in kernels):
        key = replica, stage, die
        if die not in specs or key in queues:
            continue
        spec = specs[die]
        device = devices[die]
        controller = {
            "die": f"die{die}",
            "package": f"n{device.node}:pkg{device.package}",
            "node": f"n{device.node}",
            "replica": f"{namespace}r{replica}",
        }.get(spec.queue_scope, f"{namespace}r{replica}:s{stage}")
        queue = registry.get(controller)
        if queue is None:
            queue = StarsDescriptorQueue(spec, die_id=die, controller_id=controller)
            queue.ensure_engine_resources(engine)
            registry[controller] = queue
        elif queue.spec != spec:
            raise ModelingError(f"stars_controller_spec_conflict:{controller}")
        queues[key] = queue
    return queues


def _cohort_engine(
    hw: ResolvedHardwareEnv, lowered: Mapping[ReplayKey, LoweredLeafProgram], ranks: Mapping[ReplayKey, int],
    fabric_resources: Mapping[str, Resource], *, engine_slot: Slot[Engine] = EMPTY_SLOT,
    stars_by_die: Mapping[int, StarsSpec] = MappingProxyType({}),
) -> tuple[Engine, dict[int, _CohortQueue], dict[int, PrefixedResourceView]]:
    engine = engine_slot.value if engine_slot.present else None
    rates, pools, pool_units = _typed_engine_spec(hw, ())
    dies = tuple(sorted(set(ranks.values())))
    dispatch_pipes = ("framework_dispatch", "host_dispatch")
    buses = {bus.die: bus for leaf in lowered.values() for bus in leaf.buses}
    if engine is None:
        engine = Engine((*fabric_resources.values(), *(
            _resource(pipe, rate, hw.microarch, prefix=f"die:{die}:")
            for die in dies for pipe, rate in rates.items()
        ), *(Resource(f"die:{die}:{pipe}", 1.0) for die in dies for pipe in dispatch_pipes)),
            pools={f"die:{die}:{pool}": size for die in dies for pool, size in pools.items()},
            pool_units={f"die:{die}:{pool}": units for die in dies for pool, units in pool_units.items()},
            pipeline_catalog_submitter=Slot.of(submit_pipeline_catalog),
        )
    else:
        for name in (
            *(f"die:{die}:{pipe}" for die in dies for pipe in (*rates, *dispatch_pipes)),
            *(f"die:{die}:{pipe}" for die in buses for pipe in ("hbm_read", "hbm_write")),
            *fabric_resources,
        ):
            if name not in engine.resources:
                raise ModelingError(f"cohort_resource_missing:{name}")
    for die, bus in buses.items():
        read, write = f"die:{die}:hbm_read", f"die:{die}:hbm_write"
        if (read, write) not in engine._declared_hbm_buses:
            physical = replace(bus, row_r=read, row_w=write)
            if engine_slot.present:
                engine.bind_hbm_bus(physical, base=Slot.of(""))
            else:
                engine.add_hbm_bus(physical, base=Slot.of(""))
    aliases = {row: f"die:{die}:{pipe}" for die, bus in buses.items()
               for row, pipe in ((bus.row_r, "hbm_read"), (bus.row_w, "hbm_write"))}
    registry = _submission_queues(engine).cohort
    default_dies = tuple(die for die in dies if die not in stars_by_die)
    for die in default_dies:
        if die not in registry:
            queue = StarsDescriptorQueue.for_physical_die(die)
            queue.ensure_engine_resources(engine)
            registry[die] = queue
    queues = {die: registry[die] for die in default_dies}
    views = {die: PrefixedResourceView(engine, die, aliases) for die in dies}
    return engine, queues, views


def _typed_dependencies(kernels: tuple[PhysicalKernelOp, ...]) -> dict[ReplayKey, tuple[ReplayKey, ...]]:
    streams: dict[tuple[int, int, int, int], ReplayKey] = {}
    dependencies: dict[ReplayKey, tuple[ReplayKey, ...]] = {}
    for kernel in kernels:
        replica, stage, rank, op_id = kernel.occurrence_key
        stream = replica, rank, stage, kernel.stream_id
        key = replica, op_id
        predecessors = tuple((replica, dep) for dep in (*kernel.data_deps, *kernel.control_deps))
        dependencies[key] = (*predecessors, streams[stream]) if stream in streams else predecessors
        streams[stream] = key
    return dependencies


def _native_cohort_key(op: PhysicalKernelOp, leaf: LoweredLeafProgram) -> tuple[tuple[int, ...], str, str, int]:
    peer_ranks = tuple(sorted(leaf.source.native_peer.value.peer_ranks)) if leaf.source.native_peer.present else ()
    group_id = op.hccl_group.value.group_id if op.hccl_group.present else ""
    return (peer_ranks, group_id, op.abi_binding.implementation_id, op.occurrence_key[1])


def _launch_cohort_group(engine: Engine, members: tuple[ReplayKey, ...], admitted: _Admitted, lowered: Mapping[ReplayKey, LoweredLeafProgram], ranks: Mapping[ReplayKey, int], views: Mapping[int, PrefixedResourceView], cohort_idx: int, namespace: str) -> Iterator[tuple[ReplayKey, Event]]:
    launches: list[_LaunchInput] = []
    placement: dict[int, int] = {}
    member_dies = {ranks[key] for key in members}
    peer_dies = lowered[members[0]].source.native_peer.value.peer_ranks
    if missing := set(peer_dies).intersection(views).difference(member_dies):
        raise ModelingError(f"native_cohort_internal_peers_missing:{cohort_idx}:{sorted(missing)}")
    for key in members:
        name, ready = admitted[key]
        leaf = lowered[key]
        protocol = leaf.source.native_peer.value
        rank = protocol.peer_ranks.index(protocol.local_rank)
        placement[rank] = ranks[key]
        program = native_program_binding(leaf.program)
        if not program.present:
            raise ModelingError(f"native_cohort_requires_native_program:{key}")
        launch: _LaunchInput = {
            "program": program.value, "name": name, "ready": ready,
            "rank_index": rank, "peer_count": len(protocol.peer_ranks),
            "resource_names": views[ranks[key]].resource_names,
        }
        if protocol.queue_trace.present:
            launch["payload_packet_bytes"] = protocol.chunk_bytes
        launches.append(launch)
    result = launch_native_cohort(engine, launches, name_prefix=f"{namespace}native_cohort:{cohort_idx}",
                                  owner="native_cohort", defer=True, die_map=placement)
    for key in members:
        name, ready = admitted[key]
        done = result["parents"][name]
        floor = lowered[key].source.floor
        bound = max(floor.minimum_ms, floor.setup_ms, floor.barrier_floor_ms, floor.dispatch_floor_ms)
        if bound:
            timing = engine.submit(f"{name}:floor", after=(ready,), latency=bound)
            done = engine.submit(f"{name}:transport_done", after=(done, timing))
        yield key, done


def map_leaf_stages(leaf: LeafExecutionProgram, transform: Callable[[LeafStageSpec], LeafStageSpec]) -> LeafExecutionProgram:
    """Apply a service binding without materializing periodic waves."""
    def stages(items: tuple[LeafStageSpec, ...]) -> tuple[LeafStageSpec, ...]:
        return tuple(map(transform, items))

    def phase(item: WavePhaseSpec) -> WavePhaseSpec:
        return replace(item, stages=stages(item.stages))

    def wave(item: TileWaveSpec) -> TileWaveSpec:
        return replace(item, phases=tuple(map(phase, item.phases)),
                       drain_phase=Slot(tuple(map(phase, item.drain_phase.entries))))

    return replace(leaf, stages=stages(leaf.stages), tile_waves=tuple(map(wave, leaf.tile_waves)),
                   branches=tuple(replace(branch, stages=stages(branch.stages),
                                          tile_waves=tuple(map(wave, branch.tile_waves))) for branch in leaf.branches))


def _default_memory_access(arch: DieMicroarchSpec) -> MemoryAccessSpec:
    return MemoryAccessSpec(
        sector_bytes=arch.l2_sector_bytes, l2_line_bytes=arch.l2_line_bytes,
        l2_sector_bytes=arch.l2_sector_bytes, hbm_burst_granule_bytes=arch.hbm_burst_granule_bytes,
    )


def _admission_view(
    engine: Engine, hw: ResolvedHardwareEnv, dies: Iterable[int],
    devices: Mapping[int, SealedDiePhysics],
    primitive_table: Slot[PrimitiveTable],
) -> Slot[AdmissionMemoryView]:
    if engine.admission_memory_view.present or not hw.microarch.present:
        return engine.admission_memory_view
    engine_dies = (int(parts[1]) for row in engine.resources
                   if len(parts := row.split(":")) == 3 and parts[0] == "die"
                   and parts[1].isascii() and parts[1].isdecimal() and parts[2] == "hbm")
    view = _l2_residency_view(hw, chain(dies, engine_dies), primitive_table, devices=devices)
    engine.attach_admission_memory_view(view)
    return Slot.of(view)


def _l2_residency_view(
    hw: ResolvedHardwareEnv, dies: Iterable[int], primitive_table: Slot[PrimitiveTable], *,
    devices: Mapping[int, SealedDiePhysics] = MappingProxyType({}),
) -> AdmissionMemoryView:
    """Use identical physical cache budgets and allocation policy for live and serial replay."""
    arch = hw.microarch.value
    capacity = int(arch.l2_bytes * min(1.0, arch.l2_effective_fraction))
    default_access = Slot.of(_default_memory_access(arch))
    capacities = dict.fromkeys(chain(dies, devices), capacity)
    raw = dict.fromkeys(capacities, arch.l2_bytes)
    write_allocate = dict.fromkeys(capacities, arch.write_allocate)
    by_die = dict.fromkeys(capacities, default_access)
    for die, device in devices.items():
        capacities[die] = device.l2_capacity_bytes
        raw[die] = device.raw_l2_bytes
        write_allocate[die] = device.write_allocate
        if device.memory_access.present:
            access = device.memory_access.value
            by_die[die] = Slot.of(MemoryAccessSpec(
                sector_bytes=access.sector_bytes,
                burst_turn_penalty=tuple(
                    MemoryAccessBurstPenalty(
                        row.domain, row.min_stride_bytes, row.max_stride_bytes, row.penalty_bytes, row.evidence_id,
                    )
                    for row in access.burst_turn_penalty
                ),
                l2_line_bytes=access.l2_line_bytes,
                l2_sector_bytes=access.l2_sector_bytes,
                hbm_burst_granule_bytes=access.hbm_burst_granule_bytes,
                hbm_scatter_row_open_bytes=access.hbm_scatter_row_open_bytes,
            ))
    arch_id = next((device.arch_preset for device in devices.values()), "")
    if not arch_id:
        arch_id = primitive_table.value.arch_preset if primitive_table.present else hw.arch_preset
    return AdmissionMemoryView(
        capacities, memory_access=default_access, memory_access_by_die=by_die,
        raw_l2_bytes_by_die=raw, write_allocate_by_die=write_allocate,
        granule_bytes=Slot.of(arch.l2_sector_bytes) if not devices else EMPTY_SLOT,
        ws_sweep=primitive_working_set_sweep(primitive_table),
        arch_id=Slot.of(arch_id) if arch_id else EMPTY_SLOT,
    )


@dataclass(slots=True)
class _SettledTraffic:
    read_delta: float = 0.0
    write_delta: float = 0.0
    hit_delta: int = 0
    allocated_write_bytes: int = 0
    copy_hit_delta: int = 0
    miss_delta: int = 0
    writeback_bytes: float = 0.0
    accesses: dict[LeafAccessKey, SettledAccessService] = field(default_factory=dict)
    footprints: list[_L2Footprint] = field(default_factory=list)

    def writeback(self, _payload: int, service: float) -> None:
        self.writeback_bytes += service

    def record(
        self, identity: LeafAccessKey, access: DirectionalHbmAccess, ledger: ByteLedger, *,
        allocate_output: bool = False, count: int = 1,
    ) -> None:
        service = self.accesses.get(identity)
        if service is None:
            service = self.accesses[identity] = SettledAccessService()
        service.executions += count
        service.dram_bytes += ledger.dram_bus_transaction_bytes * count
        service.l2_hit_bytes += ledger.l2_hit_bytes * count
        service.miss_copy_bytes += ledger.dram_miss_copy_bytes * count
        delta = (ledger.dram_bus_transaction_bytes - access.dram_service_bytes) * count
        if access.direction == "read":
            self.read_delta += delta
        else:
            self.write_delta += delta
            if allocate_output:
                self.allocated_write_bytes += ledger.l2_hit_bytes
        hits = (ledger.l2_hit_bytes - access.hit_bytes) * count
        self.hit_delta += hits
        if access.l2_hits_on_copy_pipe:
            self.copy_hit_delta += hits
        self.miss_delta += (ledger.dram_miss_copy_bytes - access.miss_bytes) * count

    def settle(self, source: LeafExecutionProgram) -> tuple[LeafExecutionProgram, DramService]:
        service = dram_service(
            source, read_adjustment=self.read_delta, write_adjustment=self.write_delta,
            hit_adjustment=self.hit_delta, writeback_bytes=self.writeback_bytes,
        )
        service = replace(service, copy_pipe_hit_bytes=service.copy_pipe_hit_bytes + self.copy_hit_delta,
                          allocated_write_bytes=self.allocated_write_bytes)
        delta = source.memory_delta
        baseline_miss = sum(access.miss_bytes * count for stage, count in source.stage_runs()
                            for access in stage.hbm_accesses)
        memory = replace(delta, hbm_read_bytes=service.read_bytes, hbm_write_bytes=service.write_bytes,
                         l2_hit_bytes=service.l2_hit_bytes,
                         l2_miss_bytes=max(delta.l2_miss_bytes, baseline_miss) + self.miss_delta)
        work = replace(source.total_work, hbm_read_bytes=service.read_bytes, hbm_write_bytes=service.write_bytes,
                       l2_bytes=source.total_work.l2_bytes + self.hit_delta)
        return replace(source, memory_delta=memory, total_work=work), service


@dataclass(slots=True)
class _AccessCursor:
    offset: int = 0
    rtt_charged: bool = False
    admission_tail: Event | None = None


@dataclass(frozen=True, slots=True)
class _LiveTransfer:
    identity: LeafAccessKey
    access: DirectionalHbmAccess
    key: ReuseKey
    cursor: _AccessCursor
    working_set: int
    residency: AdmissionMemoryView
    traffic: _SettledTraffic
    cold_read_ms: float
    streaming: bool
    label: str
    geometry: MemoryAccessSpec
    burst_rules: tuple[BurstTurnRule, ...]
    cache_policy: CachePolicy
    visibility: VisibilityContract
    private_write: bool = False
    blocking_read: bool = True
    report_allocation_as_hit: bool = False

    def __call__(
        self, engine: Engine, name: str, ready: Event, owner: str, *,
        row: str, units: tuple[int, ...], cap: float, hbm_caps: tuple[float, float], scale: float, priority: int,
        stage_limits: tuple[StageLimit, ...],
    ) -> Event:
        access, view = self.access, self.residency
        match access.copy_pipe:
            case "mte2_aic" | "mte2_aiv" | "mte3" | "fixpipe" as copy_pipe:
                pass
            case other:
                raise ModelingError(f"live_transfer_unsupported_copy_pipe:{other}")
        die = access.die
        read_row, write_row = f"die:{die}:hbm_read", f"die:{die}:hbm_write"
        offset, size = _access_range(access, self.cursor)
        bus, _ = engine._declared_hbm_buses[read_row, write_row]
        bus = replace(bus, memory_access=Slot.of(self.geometry),
                      cold_read_rtt_ms=max(bus.cold_read_rtt_ms, self.cold_read_ms) if self.blocking_read else 0.0)
        after: tuple[Event, ...] = (ready,)
        admission = None
        if access.direction == "read" and bus.cold_read_rtt_ms > 0 and not self.cursor.rtt_charged:
            # A retry can wait for an overlapping fill. Resolve the next RTT
            # decision after this admission, while allowing deliveries to overlap.
            if self.cursor.admission_tail is not None:
                after = (ready, self.cursor.admission_tail)
            admission = engine.future(name + ":rtt_decision")
            self.cursor.admission_tail = admission
        l2_row = f"die:{die}:l2"
        l2 = engine.resources.get(l2_row)
        pipe = engine.resources[row]
        owners = units or tuple(range(pipe.units))
        # Price the bytes at the copy-pipe rate and cap their service separately.
        copy_rate = (pipe.rate * len(owners) / pipe.units) / scale
        owner_unit = owners[0]
        geometry = self.geometry
        access_spec = view.memory_access_for(die)
        runs = AddressRunPlan(
            (AddressRun(offset, 1, size, size),),
            sector_bytes=Slot.of(access.sector_bytes),
            l2_line_bytes=Slot.of(geometry.l2_line_bytes), l2_sector_bytes=Slot.of(geometry.l2_sector_bytes),
            hbm_burst_granule_bytes=geometry.hbm_burst_granule_bytes,
            hbm_scatter_row_open_bytes=access_spec.value.hbm_scatter_row_open_bytes if access_spec.present else 0,
        )
        def observe_admission(ledger: ByteLedger) -> None:
            if access.direction == "read" and ledger.dram_bus_transaction_bytes > 0:
                self.cursor.rtt_charged = True
            if admission is not None:
                engine.resolve(admission)

        pattern = LeafMemoryAccessPattern(
            self.key.backing_allocation, self.key.tensor_version, die, owner_unit, access.direction, copy_pipe,
            access.logical_bytes, runs, reuse_key=Slot.of(self.key),
            reuse_distance_bytes=Slot.of(self.working_set),
            visibility=self.visibility,
            cache_policy=self.cache_policy,
            l2_hits_on_copy_pipe=access.l2_hits_on_copy_pipe,
            on_bind=Slot.of(observe_admission) if admission is not None else EMPTY_SLOT,
        )

        def resolve_pattern() -> MemoryAccessPattern:
            if (l2 is None and not access.l2_hits_on_copy_pipe
                    and view.preview_access(pattern, Slot.of(pattern.runs.aligned_copy_bytes()))[0]):
                raise ModelingError(f"l2_service_rate_required:{self.label}")
            if pattern.blocking and self.cursor.rtt_charged:
                return replace(pattern, blocking=False)
            return pattern

        def delivered(ledger: ByteLedger, _coverage: SectorCoverage, _extra: int) -> None:
            self.traffic.record(self.identity, access, ledger,
                                allocate_output=self.private_write and not self.report_allocation_as_hit)

        binding = AccessBinding(
            bus, copy_rate, copy_rate, l2.rate if l2 is not None else copy_rate,
            row, l2_row, self.burst_rules, copy_rate,
        )
        bus_caps = {row_id: cap for row_id, cap in zip((read_row, write_row), hbm_caps, strict=True) if isfinite(cap)}
        if isfinite(cap):
            bus_caps[row] = cap
        live = LiveAccess(
            view, resolve_pattern, binding, owners, bus_caps, stage_limits,
            Slot.of(delivered), Slot.of(self.traffic.writeback),
        )
        return engine.submit_live_access(
            name, live, after=after, owner=owner, priority=priority, release=engine.now,
        )


_PortKey: TypeAlias = tuple[int, str]
_AccessRun: TypeAlias = tuple[LeafStageSpec, DirectionalHbmAccess, int]


def _port_backing(op: PhysicalKernelOp, port: TensorPortContract, *, output: bool = False) -> _PortKey:
    replica, stage, die, op_id = op.occurrence_key
    producer, port_name = (op_id, port.port_name) if output else (port.producer_op_id, port.producer_port_name)
    return die, f"{replica}:{stage}:{producer}:{port_name}"


_PortStream: TypeAlias = tuple[str, str, ReuseKey]


def _access_stream(
    op: PhysicalKernelOp, stage: LeafStageSpec, access: DirectionalHbmAccess,
    versions: Mapping[_PortKey, int],
) -> _PortStream | None:
    if access.access_identity.present:
        identity = access.access_identity.value
        if identity.die != access.die or identity.access_kind != access.direction:
            raise ModelingError(f"leaf_access_identity_mismatch:{op.occurrence_key}:{stage.stage_id}")
        return access.direction, identity.port_name.value, ReuseKey(identity.die, identity.alloc, identity.version)
    if access.die != op.occurrence_key[2]:
        return None
    if access.operand_port.present:
        name = access.operand_port.value.value
    elif sum(item.direction == access.direction for item in stage.hbm_accesses) == 1:
        name = stage.stage_id
    else:
        return None
    output = access.direction == "write"
    ports = op.output_ports if output else op.input_ports
    matches = tuple(port for port in ports if port.port_name == name)
    if not matches and not access.operand_port.present:
        # The generic transfer stage declares its copy route through placement.
        placed_transfer = stage.stage_role is StageRole.TRANSFER and any(
            term.pipe == access.copy_pipe for term in stage.placement
        )
        directional_dma = stage.stage_role is (StageRole.DMA_WRITE if output else StageRole.DMA_READ)
        if directional_dma or placed_transfer:
            matches = tuple(port for port in ports if not port.onchip_ub_resident)
            if len(matches) == 1 and access.logical_bytes > matches[0].physical_bytes:
                return None
    if len(matches) != 1 or matches[0].onchip_ub_resident:
        return None
    port = matches[0]
    name = port.port_name
    if not output and name in {"key_cache", "value_cache", "kv_cache"} and access.logical_bytes > port.physical_bytes:
        # A paged read can cover history in addition to the just-published
        # append. An anonymous history range cannot alias the append at byte 0.
        die, alloc = _port_backing(op, port, output=True)
        backing = die, f"history:{alloc}"
    elif output or (port.producer_op_id and port.producer_port_name):
        backing = _port_backing(op, port, output=output)
    else:
        die, alloc = _port_backing(op, port, output=True)
        kind = "weight" if name in {"weight", "weights"} else "input"
        backing = die, f"{kind}:{alloc}"
    return access.direction, name, ReuseKey(*backing, _backing_version(versions, backing))


def _backing_version(versions: Mapping[_PortKey, int], backing: _PortKey) -> int:
    """Version zero denotes an allocation before its first graph write."""
    version = versions.get(backing)
    return 0 if version is None else version


_WEIGHT_INPUTS = frozenset(("weight", "weights", "w", "b", "x2", "weight_offset", "antiquant_offset", *GMM_WEIGHT_SCALE_PORTS))


def _streams_weight(op: PhysicalKernelOp, port_name: str) -> bool:
    return isinstance(op.spec, MatrixKernelSpec) and op.spec.l2_weight_cache_disable and port_name in _WEIGHT_INPUTS


def _access_range(access: DirectionalHbmAccess, cursor: _AccessCursor) -> tuple[int, int]:
    if access.access_identity.present:
        identity = access.access_identity.value
        return identity.range_lo, identity.byte_span
    offset = cursor.offset
    cursor.offset += access.aligned_bytes
    return offset, access.aligned_bytes


@dataclass(frozen=True, slots=True)
class _L2Footprint:
    """One unique addressed range set, independent of the leaf's charged copy traffic."""

    key: ReuseKey
    pattern: MemoryAccessPattern
    runs: tuple[_AccessRun, ...]
    can_credit: bool


def _footprint(
    op: PhysicalKernelOp, stream: _PortStream, runs: list[_AccessRun], geometry: MemoryAccessSpec,
) -> _L2Footprint:
    direction, port_name, key = stream
    first = runs[0][1]
    match first.copy_pipe:
        case "mte2_aic" | "mte2_aiv" | "mte3" | "fixpipe" as pipe:
            pass
        case other:
            raise ModelingError(f"l2_footprint_unsupported_copy_pipe:{other}")
    ranges: list[tuple[int, int]] = []
    total = 0
    anonymous = 0
    for _, access, count in runs:
        total += access.aligned_bytes * count
        if access.access_identity.present:
            identity = access.access_identity.value
            ranges.append((identity.range_lo, identity.range_lo + identity.byte_span))
        else:
            anonymous += access.aligned_bytes * count
    if anonymous:
        ports = op.input_ports if direction == "read" else op.output_ports
        width = next((port.physical_bytes for port in ports if port.port_name == port_name), 0)
        if width and not key.backing_allocation.startswith("history:"):
            anonymous = min(anonymous, align_up(width, first.sector_bytes))
        ranges.append((0, anonymous))
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(hi, merged[-1][1])
        else:
            merged.append((lo, hi))
    unique = sum(hi - lo for lo, hi in merged)
    plan = AddressRunPlan(
        tuple(AddressRun(lo, 1, hi - lo, hi - lo) for lo, hi in merged),
        sector_bytes=Slot.of(first.sector_bytes), l2_line_bytes=Slot.of(geometry.l2_line_bytes),
        l2_sector_bytes=Slot.of(geometry.l2_sector_bytes),
        hbm_burst_granule_bytes=geometry.hbm_burst_granule_bytes,
    )
    pattern = MemoryAccessPattern(
        key.backing_allocation, key.tensor_version, key.die, 0, first.direction, pipe,
        unique, plan, reuse_key=Slot.of(key),
        cache_policy="streaming" if direction == "read" and _streams_weight(op, port_name) else "normal",
    )
    # Overlapping panels and intra-op reuse are already in the leaf. Only
    # disjoint, entirely cold accesses can receive additional cross-op credit.
    can_credit = (direction == "read" and total == unique and all(
        not access.hit_bytes and access.miss_bytes == access.aligned_bytes for _, access, _ in runs
    ))
    return _L2Footprint(key, pattern, tuple(runs), can_credit)


def _apply_resident_reads(
    source: LeafExecutionProgram, view: AdmissionMemoryView, stats: _SettledTraffic,
    transfers: dict[LeafAccessKey, _LiveTransfer],
) -> LeafExecutionProgram:
    """Keep coupled rows on a single Engine stage while substituting proven L2 hits."""
    updated: dict[LeafAccessKey, DirectionalHbmAccess] = {}
    for touch in stats.footprints:
        if not touch.can_credit or not view.is_resident(touch.key):
            continue
        pattern = touch.pattern
        hit, miss = view.preview_access(pattern)
        if not hit:
            continue
        # A compressed phase may repeat one expression for several cores.
        # A partial range is only individually addressable for a single copy.
        if miss and (len(touch.runs) != 1 or touch.runs[0][2] != 1):
            continue
        for stage, access, count in touch.runs:
            identity = id(stage), id(access)
            if miss:
                ledger, _, _ = admit_memory_ledger(pattern, Slot.of(view))
                if ledger.aligned_transfer_bytes != access.aligned_bytes:
                    continue
                ledger = replace(ledger, dram_bus_transaction_bytes=min(
                    access.dram_service_bytes, ledger.dram_bus_transaction_bytes,
                ))
            else:
                ledger = ByteLedger(access.logical_bytes, access.aligned_bytes, 0.0, access.aligned_bytes, 0, 0)
            stats.record(identity, access, ledger, count=count)
            updated[identity] = replace(access, hit_bytes=ledger.l2_hit_bytes, miss_bytes=ledger.dram_miss_copy_bytes,
                                        dram_service_bytes=ledger.dram_bus_transaction_bytes)
    if not updated:
        return source

    def bind(stage: LeafStageSpec) -> LeafStageSpec:
        if not any((id(stage), id(item)) in updated for item in stage.hbm_accesses):
            return stage
        bound = replace(stage, hbm_accesses=tuple(
            updated[key] if (key := (id(stage), id(item))) in updated else item
            for item in stage.hbm_accesses
        ))
        for item in stage.hbm_accesses:
            if (transfer := transfers.get((id(stage), id(item)))) is not None:
                transfers[id(bound), id(item)] = transfer
        return bound

    return map_leaf_stages(source, bind)


def _publish_l2_footprints(
    engine: Engine, name: str, die: int, completion: Event, view: AdmissionMemoryView, stats: _SettledTraffic,
) -> Event:
    """Publish delivered lines at completion, respecting pending dirty evictions."""
    settled = engine.future(f"{name}:l2_settled")

    def publish(delivered: Event) -> None:
        for touch in stats.footprints:
            view.admit_footprint(touch.pattern)
        writebacks = view.drain_writebacks(die)
        if not writebacks:
            engine.resolve(settled)
            return
        bus, _ = engine._declared_hbm_buses[f"die:{die}:hbm_read", f"die:{die}:hbm_write"]
        entries = tuple((wb.die, wb.key.backing_allocation, wb.key.tensor_version, wb.coverage, wb.bytes)
                        for wb in writebacks)
        engine._launch_access_writebacks(
            f"{name}:dirty_writeback", entries, (delivered,), view, bus, name, 0,
            writeback_observer=Slot.of(stats.writeback), on_done=Slot.of(lambda: engine.resolve(settled)),
        )

    engine.on_complete(completion, publish, native_hook=True)
    return settled


def _bind_l2_transfers(
    op: PhysicalKernelOp, source: LeafExecutionProgram, hw: ResolvedHardwareEnv, residency: AdmissionMemoryView,
    versions: Mapping[_PortKey, int], traffic: _SettledTraffic, cold_read_ms: float,
) -> dict[LeafAccessKey, _LiveTransfer]:
    die = op.occurrence_key[2]
    if source.hbm_bus_policy != "coupled_directional" or not residency.has_die(die):
        return {}
    memory = residency.memory_access_for(die)
    if not memory.present and not hw.microarch.present:
        return {}
    geometry = memory.value if memory.present else _default_memory_access(hw.microarch.value)
    burst = geometry.hbm_burst_granule_bytes
    burst_rules = tuple(BurstTurnRule(
        0, EMPTY_SLOT, item.min_stride_bytes, item.max_stride_bytes,
        item.penalty_bytes, item.evidence_id,
    ) for item in geometry.burst_turn_penalty)
    arch_id = residency.arch_id.value_or("")
    normal_policy = cache_policy_for_arch(arch_id, "normal")
    streaming_policy = cache_policy_for_arch(arch_id, "streaming")
    public_visibility = VisibilityContract(private_workspace=False)
    private_visibility = VisibilityContract(private_workspace=True)
    multi_owner = {id(stage) for wave in chain(source.tile_waves, *(branch.tile_waves for branch in source.branches))
                   if len(wave.owner_cores) != 1 for stage, _ in wave.stage_runs()}
    groups: dict[_PortStream, list[_AccessRun]] = defaultdict(list)
    for stage, count in source.stage_runs():
        for access in stage.hbm_accesses:
            if (not access.aligned_bytes or access.l2_bypass or access.die != die
                    or access.copy_pipe not in ("mte2_aic", "mte2_aiv", "mte3", "fixpipe")):
                continue
            stream = _access_stream(op, stage, access, versions)
            if stream is not None:
                groups[stream].append((stage, access, count))
    transfers: dict[LeafAccessKey, _LiveTransfer] = {}
    for stream, runs in groups.items():
        direction, port_name, reuse = stream
        backing = reuse.die, reuse.backing_allocation
        graph_write = direction == "write" and versions.get(backing) == reuse.tensor_version
        if ((direction == "write" and not graph_write and not any(
            access.access_identity.present for _, access, _ in runs
        )) or any(
            access.hit_bytes or access.miss_bytes != access.aligned_bytes
            or (not access.access_identity.present and (
                access.dram_service_bytes != access.aligned_bytes or access.aligned_bytes % burst
            ))
            or id(stage) in multi_owner or stage.cohort.present
            or (stage.coupled and (len(stage.hbm_accesses) != 1 or stage.work.extended
                                  or any(row != access.copy_pipe for row in primitive_work(stage.work, hw))))
            for stage, access, _ in runs
        )):
            traffic.footprints.append(_footprint(op, stream, runs, geometry))
            continue
        working_set = sum(access.aligned_bytes * count for _, access, count in runs
                          if not access.access_identity.present)
        cursor = _AccessCursor()
        streaming = direction == "read" and _streams_weight(op, port_name)
        for stage, access, _ in runs:
            identity = id(stage), id(access)
            size = access.access_identity.value.byte_span if access.access_identity.present else working_set
            is_private_write = (
                graph_write and port_name != "residual" and stage.stage_role is not StageRole.RESIDUAL_STORE
            )
            transfers[identity] = _LiveTransfer(
                identity, access, reuse, cursor, size, residency, traffic, cold_read_ms,
                streaming, str(op.occurrence_key), geometry, burst_rules,
                streaming_policy if streaming else normal_policy,
                private_visibility if is_private_write else public_visibility,
                # The residual branch materializes a tensor for a later block.
                private_write=is_private_write,
                # Generic transfers historically report private stores as L2 service.
                report_allocation_as_hit=(stage.stage_role is StageRole.TRANSFER and not (
                    access.operand_port.present or access.access_identity.present
                )),
            )
    # A mixed load launches its static and admitted copies together. The
    # invocation floor covers the static cold read on this stage.
    for runs in groups.values():
        for stage, access, _ in runs:
            identity = id(stage), id(access)
            if (access.direction == "read" and not access.access_identity.present
                    and (transfer := transfers.get(identity)) is not None and any(
                        item.direction == "read" and item.dram_service_bytes > 0 and (id(stage), id(item)) not in transfers
                        for item in stage.hbm_accesses
                    )):
                transfers[identity] = replace(transfer, blocking_read=False)
    return transfers


def _uses_serial_prefill_residency(
    plan: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...],
    dependencies: _ReplayDependencies, hw: ResolvedHardwareEnv, active_dies: set[int],
) -> bool:
    order = tuple(dependencies)
    return bool(
        plan.replay_context.present and plan.replay_context.value.logical_phase == "prefill"
        and len(active_dies) == 1
        and len({decl.layer.value for _, decl in plan.capture_declarations if decl.layer.present}) > 1
        and all(op.capture_mode == "eager" for op in kernels)
        and all(previous in dependencies[key] for previous, key in zip(order[:-1], order[1:], strict=True))
        and hw.microarch.present and hw.microarch.value.l2_effective_fraction and hw.microarch.value.l2_bytes
    )


def _residency_access(
    residency: AdmissionMemoryView, die: int, backing: str, byte_count: int, *, sector_bytes: int,
    pipe: Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"], direction: Literal["read", "write"] = "read",
    policy: Literal["normal", "streaming"] = "normal",
) -> tuple[int, int]:
    runs = AddressRunPlan((AddressRun(0, 1, byte_count, byte_count),), sector_bytes=Slot.of(sector_bytes))
    pattern = MemoryAccessPattern(backing, 0, die, 0, direction, pipe, byte_count, runs,
                                  reuse_key=Slot.of(ReuseKey(die, backing, 0)), cache_policy=policy)
    return residency.admit_access(pattern, Slot.of(byte_count))


def _admit_output_ports(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, residency: AdmissionMemoryView,
    input_users: Counter[_PortKey], source: LeafExecutionProgram | None = None,
    versions: dict[_PortKey, int] | None = None,
) -> None:
    arch = hw.microarch.value
    outputs = {port.port_name: _port_backing(op, port, output=True) for port in op.output_ports}
    filled_ports: set[str] = set()
    if source is not None:
        cursors: dict[_PortStream, _AccessCursor] = {}
        for stage, count in source.stage_runs():
            for access in stage.hbm_accesses:
                if access.direction != "write" or not access.aligned_bytes:
                    continue
                stream = _access_stream(op, stage, access, versions or {})
                if stream is None:
                    continue
                _, name, key = stream
                backing = key.die, key.backing_allocation
                filled_ports.add(name)
                if access.l2_bypass or not residency.has_die(key.die):
                    continue
                repeats = count
                if access.access_identity.present:
                    if versions is not None and outputs.get(name) == backing:
                        versions[backing] = key.tensor_version
                    repeats = 1  # Repeats of an explicit write cover the same range.
                cursor = cursors.setdefault(stream, _AccessCursor())
                offset, size = _access_range(access, cursor)
                cursor.offset += (repeats - 1) * size
                _admit_slice(residency, key, arch, access, offset, size * repeats)
    for port in op.output_ports:
        backing = _port_backing(op, port, output=True)
        if (input_users[backing] > 0 and port.physical_bytes and not port.onchip_ub_resident
                and port.port_name not in filled_ports):
            # The leaf already billed the producer's DRAM write. Keep a clean copy of that backing.
            size = ceil(port.physical_bytes / arch.l2_sector_bytes) * arch.l2_sector_bytes
            _residency_access(residency, *backing, size, sector_bytes=arch.l2_sector_bytes, pipe="mte3", direction="write")


def _admit_slice(
    view: AdmissionMemoryView, key: ReuseKey, arch: DieMicroarchSpec,
    access: DirectionalHbmAccess, offset: int, size: int, *, streaming: bool = False,
) -> ByteLedger:
    memory = view.memory_access_for(key.die)
    geometry = memory.value if memory.present else _default_memory_access(arch)
    runs = AddressRunPlan(
        (AddressRun(offset, 1, size, size),), sector_bytes=Slot.of(access.sector_bytes),
        l2_line_bytes=Slot.of(geometry.l2_line_bytes), l2_sector_bytes=Slot.of(geometry.l2_sector_bytes),
        hbm_burst_granule_bytes=geometry.hbm_burst_granule_bytes,
    )
    match access.copy_pipe:
        case "mte2_aic" | "mte2_aiv" | "mte3" | "fixpipe" as pipe:
            pass
        case other:
            raise ModelingError(f"serial_transfer_unsupported_copy_pipe:{other}")
    pattern = MemoryAccessPattern(
        key.backing_allocation, key.tensor_version, key.die, 0, access.direction, pipe,
        access.logical_bytes, runs, reuse_key=Slot.of(key),
        cache_policy="streaming" if streaming else "normal",
    )
    return admit_memory_ledger(pattern, Slot.of(view), bus_memory_access=Slot.of(geometry), commit=True)[0]


L2ReadTemplates: TypeAlias = dict[tuple[int, tuple[tuple[int, int, int, float], ...]], LeafExecutionProgram]


class _SerialL2WaveLimit(ModelingError):
    """The exact serial service no longer fits in one compressed wave."""


def _bind_l2_reads(
    op: PhysicalKernelOp, source: LeafExecutionProgram, hw: ResolvedHardwareEnv,
    residency: Slot[AdmissionMemoryView], input_users: Counter[_PortKey], templates: L2ReadTemplates,
    versions: Mapping[_PortKey, int] | None = None,
) -> LeafExecutionProgram:
    """INV-L2-IDENTITY: admit each serial slice against its exact versioned backing."""
    if not residency.present or not hw.microarch.present or source.hbm_bus_policy == "l2_bypass":
        return source
    arch, view = hw.microarch.value, residency.value
    cursors: dict[_PortStream, _AccessCursor] = {}
    streams: dict[LeafAccessKey, _PortStream] = {}
    users: set[tuple[str, ReuseKey]] = set()
    recovered = 0
    saved = 0.0
    shared_hits = False
    signature: list[tuple[int, int, int, float]] = []
    run_index = 0

    groups: dict[_PortStream, list[_AccessRun]] = defaultdict(list)
    for stage, count in source.stage_runs():
        for access in stage.hbm_accesses:
            if (access.direction == "read" and access.aligned_bytes and not access.l2_bypass
                    and view.has_die(access.die) and access.copy_pipe in ("mte2_aic", "mte2_aiv", "mte3", "fixpipe")):
                stream = _access_stream(op, stage, access, versions or {})
                if stream is not None:
                    groups[stream].append((stage, access, count))
    footprints: list[_L2Footprint] = []
    for stream, runs in groups.items():
        key = stream[2]
        if any(item.hit_bytes or item.miss_bytes != item.aligned_bytes for _, item, _ in runs):
            geometry = view.memory_access_for(key.die).value_or(_default_memory_access(arch))
            footprints.append(_footprint(op, stream, runs, geometry))
            backing = key.die, key.backing_allocation
            if input_users[backing] > 0 and _backing_version(versions or {}, backing) == key.tensor_version:
                users.add((stream[1], key))
        else:
            for stage, access, _ in runs:
                streams[id(stage), id(access)] = stream
    if not groups:
        return source

    def bind(stage: LeafStageSpec) -> LeafStageSpec:
        nonlocal recovered, saved, shared_hits, run_index
        accesses = list(stage.hbm_accesses)
        for index, access in enumerate(accesses):
            stream = streams.get((id(stage), id(access)))
            if stream is None:
                continue
            run_index += 1
            key = stream[2]
            backing = key.die, key.backing_allocation
            if input_users[backing] > 0 and _backing_version(versions or {}, backing) == key.tensor_version:
                users.add((stream[1], key))
            offset, size = _access_range(access, cursors.setdefault(stream, _AccessCursor()))
            if not size:
                continue
            ledger = _admit_slice(view, key, arch, access, offset, size, streaming=_streams_weight(op, stream[1]))
            hit = min(access.aligned_bytes, ledger.l2_hit_bytes)
            miss = access.aligned_bytes - hit
            dram = ledger.dram_bus_transaction_bytes
            if not access.access_identity.present:
                dram = min(access.dram_service_bytes, dram)
            if hit == access.hit_bytes and dram == access.dram_service_bytes:
                continue
            accesses[index] = replace(access, hit_bytes=hit, miss_bytes=miss, dram_service_bytes=dram)
            signature.append((run_index, hit, miss, dram))
            recovered += hit - access.hit_bytes
            shared_hits |= bool(hit and not access.l2_hits_on_copy_pipe)
            saved += access.dram_service_bytes - dram
        return replace(stage, hbm_accesses=tuple(accesses)) if accesses != list(stage.hbm_accesses) else stage

    def wave(item: TileWaveSpec) -> TileWaveSpec:
        phases = item.phases
        if not any((id(stage), id(access)) in streams for stage, _ in item.stage_runs()
                   for access in stage.hbm_accesses):
            return item
        if len(item.owner_cores) > 1 or (item.drain_phase.present and item.wave_repeats > 1):
            # Distinct owners and repeated drains require the live per-wave
            # ledger if the admitted range changes the priced stage.
            raise _SerialL2WaveLimit(f"serial_l2_parallel_wave:{op.occurrence_key}:{item.wave_signature_id}")
        bound: list[WavePhaseSpec] = []

        def admit_phase(phase: WavePhaseSpec, result: list[WavePhaseSpec]) -> None:
            if not any((id(stage), id(access)) in streams for stage in phase.stages for access in stage.hbm_accesses):
                result.append(phase)
                return
            for _ in range(phase.repeat_count):
                stages = tuple(map(bind, phase.stages))
                if (result and result[-1].phase_id == phase.phase_id and result[-1].stages == stages
                        and result[-1].sync_edges == phase.sync_edges and result[-1].is_drain == phase.is_drain):
                    previous = result[-1]
                    result[-1] = replace(previous, repeat_count=previous.repeat_count + 1)
                else:
                    result.append(replace(phase, stages=stages, repeat_count=1))
                if len(result) > MAX_WAVE_PHASES:
                    raise _SerialL2WaveLimit(f"serial_l2_wave_phase_limit:{op.occurrence_key}:{item.wave_signature_id}")

        before = len(signature)
        for _ in range(item.wave_repeats):
            for phase in phases:
                admit_phase(phase, bound)
            if len(bound) > MAX_WAVE_PHASES:
                raise _SerialL2WaveLimit(f"serial_l2_wave_phase_limit:{op.occurrence_key}:{item.wave_signature_id}")
        drain: list[WavePhaseSpec] = []
        for phase in item.drain_phase.entries:
            admit_phase(phase, drain)
        if before == len(signature):
            return item
        return replace(item, phases=tuple(bound), wave_repeats=1, drain_phase=Slot(tuple(drain)))

    stages = tuple(map(bind, source.stages))
    waves = tuple(map(wave, source.tile_waves))
    branches = tuple(replace(branch, stages=tuple(map(bind, branch.stages)), tile_waves=tuple(map(wave, branch.tile_waves)))
                     for branch in source.branches)
    for touch in footprints:
        view.admit_footprint(touch.pattern)
    for _, key in users:
        backing = key.die, key.backing_allocation
        input_users[backing] -= 1
        if input_users[backing] <= 0:
            view.retire_workspace(key)
    if not signature:
        return source
    if shared_hits and l2_service_rate(hw) <= 0:
        raise ModelingError(f"l2_service_rate_required:{op.occurrence_key}")
    template_key = id(source), tuple(signature)
    if (prior := templates.get(template_key)) is not None:
        return prior
    delta = source.memory_delta
    accounted_misses = sum(access.miss_bytes * count for stage, count in source.stage_runs()
                            for access in stage.hbm_accesses)
    bound_source = replace(source, stages=stages, tile_waves=waves, branches=branches, memory_delta=replace(
        delta, l2_hit_bytes=delta.l2_hit_bytes + recovered,
        l2_miss_bytes=max(delta.l2_miss_bytes, accounted_misses) - recovered,
        hbm_read_bytes=round(max(delta.hbm_read_bytes, saved) - saved),
    ), total_work=replace(source.total_work, l2_bytes=source.total_work.l2_bytes + recovered,
                          hbm_read_bytes=max(source.total_work.hbm_read_bytes, saved) - saved))
    templates[template_key] = bound_source
    return bound_source


def _cold_read_floor(hw: ResolvedHardwareEnv, primitive_table: Slot[PrimitiveTable]) -> float:
    if not primitive_table.present or hw.primitive_binding.mode == "disabled":
        return 0.0
    rate = cold_datacopy_read_rate(primitive_table.value, "16KB")
    peak = read_band.value if (read_band := hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")).found else None
    return max(0.0, 16 * 1024 * (1 / rate - 1 / peak)) * US_PER_MS if rate and peak else 0.0


def _has_launch_floor(source: LeafExecutionProgram, service: DramService) -> bool:
    work = source.total_work
    return bool(work.total_aic_flops or work.total_aiv_ops or work.extended or service.read_bytes or service.write_bytes)


def _with_launch_floor(source: LeafExecutionProgram, envelope: Slot[DispatchEnvelopeSpec],
                       cold_read_ms: float, *, service: DramService | None = None,
                       primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT) -> LeafExecutionProgram:
    """Apply the invocation minimum to scheduled completion."""
    minimum = source.floor.minimum_ms
    if service is None:
        service = dram_service(source)
    if _has_launch_floor(source, service):
        minimum = max(minimum, kernel_minimum_ms(envelope, primitive_table, source.core_type.lower()),
                      cold_read_ms if service.read_bytes else 0.0)
    return replace(source, floor=replace(source.floor, minimum_ms=minimum)) if minimum != source.floor.minimum_ms else source


def _event_producers(lowered: Mapping[ReplayKey, LoweredLeafProgram], external_events: Mapping[str, float | Event]) -> dict[str, tuple[ReplayKey, StreamEventHandle]]:
    producers = {}
    for key, leaf in lowered.items():
        overlap = leaf.source.stream_overlap
        if not overlap.signal_events:
            continue
        leaf_stages = {stage.stage_id for stage in leaf.source.stages}
        for signal in overlap.signal_events:
            if signal.event_id in producers or signal.event_id in external_events:
                raise ModelingError(f"leaf_stream_event_multiple_producers:{signal.event_id}")
            if (signal.producer_op_id, signal.producer_stream_id, signal.producer_domain) != (
                    key[1], overlap.stream_id, overlap.stream_domain):
                raise ModelingError(f"leaf_stream_signal_binding_mismatch:{key}:{signal.event_id}")
            if signal.signal_stage and leaf.source.execution_kind == "native_peer":
                raise ModelingError(f"native_peer_stage_signal_unmodeled:{key}:{signal.event_id}")
            if signal.signal_stage and signal.signal_stage not in leaf_stages:
                raise ModelingError(f"leaf_stream_signal_stage_missing:{key}:{signal.signal_stage}")
            producers[signal.event_id] = key, signal
    for key, leaf in lowered.items():
        overlap = leaf.source.stream_overlap
        if not overlap.wait_events:
            continue
        leaf_stages = {stage.stage_id for stage in leaf.source.stages}
        for wait in overlap.wait_events:
            if wait.event_id not in producers and wait.event_id not in external_events:
                raise ModelingError(f"leaf_stream_event_producer_required:{key}:{wait.event_id}")
            if (wait.consumer_stream_id, wait.consumer_domain) != (overlap.stream_id, overlap.stream_domain):
                raise ModelingError(f"leaf_stream_wait_binding_mismatch:{key}:{wait.event_id}")
            if wait.wait_stage and leaf.source.execution_kind == "native_peer":
                raise ModelingError(f"native_peer_stage_wait_unmodeled:{key}:{wait.event_id}")
            if wait.wait_stage and wait.wait_stage not in leaf_stages:
                raise ModelingError(f"leaf_stream_wait_stage_missing:{key}:{wait.wait_stage}")
    return producers


def _stream_completion_dependencies(dependencies: _ReplayDependencies, lowered: Mapping[ReplayKey, LoweredLeafProgram], producers: _EventProducers) -> dict[ReplayKey, tuple[ReplayKey, ...]]:
    return {
        key: tuple(dict.fromkeys((*deps, *(
            producers[wait.event_id][0]
            for wait in lowered[key].source.stream_overlap.wait_events
            if not wait.wait_stage and wait.event_id in producers and not producers[wait.event_id][1].signal_stage
        )), True)) for key, deps in dependencies.items()
    }


def _launch_groups(by_key: Mapping[ReplayKey, PhysicalKernelOp], lowered: Mapping[ReplayKey, LoweredLeafProgram], dependencies: _ReplayDependencies, producers: _EventProducers) -> tuple[tuple[ReplayKey, ...], ...]:
    membership: dict[ReplayKey, _LaunchGroup] = {}
    members: dict[_LaunchGroup, list[ReplayKey]] = defaultdict(list)
    sequence: dict[tuple[int, tuple[tuple[int, ...], str, str, int]], int] = defaultdict(int)
    try:
        occurrences = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ModelingError(f"physical_plan_dependency_cycle:{exc}") from exc
    for key in occurrences:
        if key not in by_key:
            if key[1] != "analysis_input":
                raise ModelingError(f"physical_plan_dependency_missing:{key}")
            continue
        op, source = by_key[key], lowered[key].source
        group: _LaunchGroup = key
        if source.native_peer.present:
            identity = _native_cohort_key(op, lowered[key])
            seq_key = op.occurrence_key[2], identity
            group = (*identity, sequence[seq_key])
            sequence[seq_key] += 1
        membership[key] = group
        members[group].append(key)
    edges = {}
    for group, keys in members.items():
        prerequisites = dict.fromkeys((dep for key in keys for dep in dependencies[key] if dep in membership), True)
        for key in keys:
            for wait in lowered[key].source.stream_overlap.wait_events:
                if wait.event_id not in producers:
                    continue
                producer, signal = producers[wait.event_id]
                local_stage_link = (by_key[producer].occurrence_key[2] == by_key[key].occurrence_key[2]
                                    and (signal.signal_stage or wait.wait_stage))
                if not local_stage_link:
                    prerequisites[producer] = True
        if any(membership[dep] == group for dep in prerequisites):
            raise ModelingError(f"physical_plan_internal_cohort_dependency:{keys}")
        edges[group] = tuple(dict.fromkeys((membership[dep] for dep in prerequisites), True))
    try:
        return tuple(tuple(members[group]) for group in TopologicalSorter(edges).static_order())
    except CycleError as exc:
        raise ModelingError(f"physical_plan_cohort_dependency_cycle:{exc}") from exc


def _l1_backend_overheads(op: PhysicalKernelOp, envelope: Slot[DispatchEnvelopeSpec]) -> tuple[float, float, float]:
    """Return extra host submission, device launch, and completion synchronization time."""
    backend = op.abi_binding.l1_backend
    if op.capture_mode != "eager" or not envelope.present or (op.spec.kind == "aicpu_comm" and not op.spec.transfers):
        return 0.0, 0.0, 0.0
    dispatch = envelope.value
    match backend:
        case L1BackendKind.CUSTOM_CSRC:
            # The extension submits a device command on the current stream.
            return dispatch.host_submit_burst_ms, dispatch.issue_interval_ms, 0.0
        case L1BackendKind.TRITON_ASCEND:
            # The generated launcher adds a stream event for its program boundary.
            return dispatch.host_submit_ms, dispatch.issue_interval_ms, dispatch.stream_event_ms
        case L1BackendKind.TILELANG_PTO:
            # The launcher hands off to the device program and synchronizes paired cores.
            return dispatch.host_submit_ms, dispatch.issue_interval_ms + dispatch.stream_event_ms, dispatch.paired_sync_ms
        case L1BackendKind.COMM_FABRIC_OFFLOAD:
            # A device queue handoff and a completion event surround fabric service.
            return 0.0, dispatch.issue_interval_ms + dispatch.stream_event_ms, dispatch.stream_event_ms
        case _:
            # The baseline uses the existing dispatch and completion policies.
            return 0.0, 0.0, 0.0


def _dispatch_terms(op: PhysicalKernelOp, source: LeafExecutionProgram, envelope: Slot[DispatchEnvelopeSpec], policy: SubmissionPolicy, primitive_table: Slot[PrimitiveTable], *, burst: bool, framework_default: Slot[float],
                    source_dram: Callable[[LeafExecutionProgram], DramService] = dram_service) -> tuple[float, float, float, float]:
    if op.capture_mode == "eager" and companion_parent_id(op) != op.occurrence_key[-1]:
        return 0.0, 0.0, 0.0, 0.0
    eligibility = source.lineage.capture
    captured = op.capture_mode != "eager"
    framework, host = (0.0, 0.0) if policy.device_only else policy.host_launch_terms(
        captured=captured, envelope=envelope, burst=burst,
        eager_default=Slot.of(eligibility.eager_host_launch_us / US_PER_MS) if eligibility.eager_host_launch_us else EMPTY_SLOT,
        replay_default=Slot.of(eligibility.captured_replay_launch_us / US_PER_MS) if eligibility.captured_replay_launch_us else EMPTY_SLOT,
        device_boundary=eligibility.host_launch_boundary == "device_kernel",
        framework_default=framework_default,
        piecewise=op.capture_mode == "aclgraph_piecewise",
    )
    if not captured and not policy.device_only:
        host += _l1_backend_overheads(op, envelope)[0]
    if captured or source.floor.dispatch_floor_ms or source.floor.provenance == "p15_dispatch_envelope":
        return framework, host, 0.0, 0.0
    work = source.total_work
    if work.aicpu_ms:
        return framework, host, 0.0, 0.0
    billed = _has_launch_floor(source, source_dram(source)) or any(
        stage.latency_ms > 0.0 for stage, _ in source.stage_runs()
    )
    pacing: tuple[float, float] = net_stars_pacing(
        envelope, primitive_table, owner_kind=source.core_type.lower(), minimum_already_billed=billed,
    )
    return framework, host, *pacing


_COLLECTIVE_ARRIVAL_ROLES = frozenset({
    StageRole.RANK_BARRIER,
    StageRole.CCU_PRESYNC,
    StageRole.WIRE_EXCHANGE,
})


def _release_rank_arrivals(
    engine: Engine, skew_ready: Event, dependencies: tuple[Event, ...], declared_ms: float, ready: Event,
) -> None:
    times = tuple(event_time(event) for event in dependencies)
    residual_ms = max(0.0, declared_ms - (max(times) - min(times)))
    if residual_ms:
        def release_skew(_: Event) -> None:
            engine.resolve(skew_ready)

        engine.submit(f"{skew_ready.name}:residual", latency=residual_ms, after=(ready,),
                      on_complete=release_skew, native_hook=True)
    else:
        engine.resolve(skew_ready)


def _rank_arrival_waits(engine: Engine, groups: tuple[tuple[ReplayKey, ...], ...], names: Mapping[ReplayKey, str], by_key: Mapping[ReplayKey, PhysicalKernelOp], lowered: Mapping[ReplayKey, LoweredLeafProgram], stream_events: dict[str, Event]) -> tuple[dict[ReplayKey, tuple[Event, Slot[StreamEventHandle]]], dict[ReplayKey, StreamWaitHandle]]:
    """Bind arrival flags only when every rank of the physical communicator is present."""
    cohorts: dict[tuple[tuple[str, tuple[int, ...], int], int], dict[int, ReplayKey]] = defaultdict(dict)
    ordinals: dict[tuple[tuple[str, tuple[int, ...], int], int], int] = defaultdict(int)
    stages: dict[ReplayKey, str] = {}
    signal_stages: dict[ReplayKey, str] = {}
    for members in groups:
        for key in members:
            op, source = by_key[key], lowered[key].source
            group = op.hccl_group.value if op.hccl_group.present else None
            if group is None or len(group.ranks) <= 1 or source.execution_kind != "dag":
                continue
            if (source.family == "collectives"
                    and op.abi_binding.implementation_id in {"allreduce", "reduce_scatter", "allgather"}):
                stage = next((item.stage_id for item in source.stages
                              if item.stage_role in _COLLECTIVE_ARRIVAL_ROLES), "")
            elif source.family == "mc2":
                stage = next((item.stage_id for item in source.stages
                              if item.stage_role is StageRole.PEER_ARRIVAL), "")
            else:
                continue
            if not stage:
                continue
            _, pipeline_stage, rank, _ = op.occurrence_key
            identity = group.group_id, group.ranks, pipeline_stage
            ordinal = ordinals[identity, rank]
            ordinals[identity, rank] += 1
            cohorts[identity, ordinal][rank] = key
            stages[key] = stage
            publish_stage = next((item.stage_id for item in source.stages
                                  if item.stage_role is StageRole.PUBLISH_OPERAND), "")
            if publish_stage:
                signal_stages[key] = publish_stage
    arrivals, waits = {}, {}
    for (identity, _), ranks in cohorts.items():
        if ranks.keys() != set(identity[1]):
            continue
        members = tuple(ranks.values())
        if len({by_key[key].abi_binding.implementation_id for key in members}) != 1:
            continue
        dependencies = []
        for key in members:
            signal_id = f"{names[key]}:rank_arrival"
            event = engine.future(signal_id)
            dependencies.append(event)
            signal: Slot[StreamEventHandle] = EMPTY_SLOT
            if signal_stage := signal_stages.get(key):
                overlap = lowered[key].source.stream_overlap
                signal = Slot.of(StreamEventHandle(signal_id, key[1], overlap.stream_id, overlap.stream_domain, signal_stage))
                stream_events[signal_id] = event
            arrivals[key] = event, signal
        event_id = f"{names[members[0]]}:participants_arrived"
        after = tuple(dependencies)
        declared_ms = max((stage.latency_ms for key in members for stage in lowered[key].source.stages
                           if stage.stage_role is StageRole.RANK_READY_SKEW), default=0.0)
        if declared_ms:
            skew_ready = engine.future(f"{event_id}:skew_ready")
            engine.submit(f"{event_id}:observed", after=after, native_hook=True,
                          on_complete=partial(_release_rank_arrivals, engine, skew_ready, after, declared_ms))
            after = (*after, skew_ready)
        stream_events[event_id] = engine.submit(event_id, after=after)
        for key in members:
            overlap = lowered[key].source.stream_overlap
            waits[key] = StreamWaitHandle(event_id, overlap.stream_id, overlap.stream_domain,
                                          wait_stage=stages[key], wait_kind="hccl_remote_signal")
    return arrivals, waits


def event_time(event: Event) -> float:
    if event.time is None:
        raise ModelingError(f"replay_event_unsettled:{event.name}")
    return event.time


def event_start(event: Event) -> float:
    if event.started is None:
        raise ModelingError(f"replay_event_not_started:{event.name}")
    return event.started


def _ns(time_ms: float) -> int:
    return clock_ns(time_ms)


def _exposed_buckets(
    kernels: Sequence[EvaluatedKernelReceipt], host_windows: Iterable[tuple[int, int]],
) -> tuple[list[int], tuple[_ExposedBucket, ...]]:
    """Split each device-active slice among its kernels and count exposed host waits."""
    buckets = ("comm", "aicpu", "cube", "vector", "hbm", "host_bubble")
    bounds = {"aic": "cube", "aiv": "vector", "l2": "hbm", "host_dma": "h2d"}
    endpoints: dict[int, list[int]] = defaultdict(list)
    kernel_buckets: dict[int, str] = {}
    for index, kernel in enumerate(kernels):
        bucket = EXPOSED_BUCKET_MAP.get(bounds.get(kernel.bound_type, kernel.bound_type))
        if bucket is not None and kernel.start_ns < kernel.end_ns:
            kernel_buckets[index] = bucket
            endpoints[kernel.start_ns].append(index)
            endpoints[kernel.end_ns].append(index)
    host_endpoints: Counter[int] = Counter()
    for start, end in host_windows:
        if start < end:
            host_endpoints[start] += 1
            host_endpoints[end] -= 1
    active: dict[int, None] = {}
    exposure = [0] * len(kernels)
    totals: Counter[str] = Counter()
    last = host_active = 0
    for time in sorted(endpoints.keys() | host_endpoints.keys()):
        if active:
            share, remainder = divmod(time - last, len(active))
            for position, index in enumerate(active):
                exposure[index] += share + (position < remainder)
        elif host_active:
            totals["host_bubble"] += time - last
        for index in endpoints[time]:
            if index in active:
                del active[index]
            else:
                active[index] = None
        host_active += host_endpoints[time]
        last = time
    for index, bucket in kernel_buckets.items():
        totals[bucket] += exposure[index]
    return exposure, tuple(_ExposedBucket(bucket, totals[bucket]) for bucket in buckets)


@dataclass(frozen=True, slots=True)
class _SubmittedIteration:
    engine: Engine
    completion: Mapping[ReplayKey, Event]
    occurrences: Mapping[ReplayKey, PhysicalKernelOp]
    leaves: Mapping[ReplayKey, LoweredLeafProgram]
    dependencies: _ReplayDependencies
    events: Mapping[ReplayKey, tuple[Event, Event, LeafExecutionProgram]]
    dispatch: Mapping[ReplayKey, tuple[Event, Event, Event, Event]]
    dispatch_waits: Sequence[tuple[Event, Event]]
    stream_events: Mapping[str, Event]
    producers: _EventProducers
    cuts: Mapping[ReplayKey, float]
    capture: StepCaptureSummary
    replay_dies: dict[int, int]
    result_ready: tuple[Event, ...]
    traffic: Mapping[ReplayKey, _SettledTraffic]
    native: Mapping[ReplayKey, LeafNativeStatus]
    dram_by_occurrence: Mapping[ReplayKey, DramService]
    start_ns: int
    forward_ends: Mapping[ReplayKey, Event]
    dispatch_intervals: Mapping[int, Sequence[DispatchInterval]]
    subgraph_conservation: Slot[SubgraphConservationReceipt] = EMPTY_SLOT
    replay_replicas: Mapping[int, int] = field(default_factory=dict)


def _normalized_replica_ports(ports: tuple[TensorPortContract, ...], die: int) -> tuple[TensorPortContract, ...]:
    return tuple(
        replace(port, producer_op_id="r:persistent_buffer", producer_rank=-1)
        if port.producer_kind == "persistent_buffer" and port.producer_rank == die
        else port
        for port in ports
    )


def _normalized_capture_segment(segment: Slot[CaptureSegmentKey], die: int) -> Slot[CaptureSegmentKey]:
    if not segment.present:
        return segment
    seg = segment.value
    prefix = f"r{die}_"
    if seg.graph_invocation_id.startswith(prefix):
        return Slot.of(replace(seg, graph_invocation_id="r_" + seg.graph_invocation_id[len(prefix):]))
    return segment


_HCCL_WIRE_DELIVERIES = frozenset({"hccl_tx_bytes", "hccl_rx_bytes", "hccl_reduce_elements"})


def _replica_replay_sources(
    by_key: Mapping[ReplayKey, PhysicalKernelOp], lowered: Mapping[ReplayKey, LoweredLeafProgram],
    declarations: Mapping[ReplayKey, PhysicalCaptureDeclaration], cuts: Mapping[ReplayKey, float],
    fabric_resources: Mapping[str, Resource],
) -> dict[int, int]:
    """Find ranks with isomorphic schedules on mutually disjoint resources."""
    # Classify complete schedules by successive prefixes. A busy replica
    # need not have the same program as the padding-only replicas.
    prefixes: dict[tuple[int, tuple[Hashable, ...]], int] = {}
    signals = {
        signal.event_id: (key, index)
        for key in by_key
        for index, signal in enumerate(lowered[key].source.stream_overlap.signal_events)
    }
    port_owners: dict[str, int] = {}
    port_views: dict[int, dict[str, _PortSignature]] = defaultdict(dict)
    # Start from the empty prefix in first-occurrence order. The first
    # member of each complete class becomes its replay representative.
    classes = {kernel.occurrence_key[2]: -1 for kernel in by_key.values()}
    active_ranks = set(classes)
    die_to_replica: dict[int, int] = {}
    replica_to_die: dict[int, int] = {}
    for op in by_key.values():
        replica, stage, die, _ = op.occurrence_key
        if stage or die_to_replica.setdefault(die, replica) != replica or replica_to_die.setdefault(replica, die) != die:
            return {}
    local_stages: dict[int, tuple[Hashable, ...]] = {}
    checked_stages = set()
    for key, op in by_key.items():
        replica, stage, die, op_id = op.occurrence_key
        # A rendezvous depends on every active participant, even when the
        # local service programs on two disjoint dies are isomorphic.
        if (op.hccl_group.present and lowered[key].source.family in {"collectives", "mc2"}
                and len(active_ranks.intersection(op.hccl_group.value.ranks)) > 1):
            return {}
        for io_ports in (op.input_ports, op.output_ports):
            for port in io_ports:
                if port.producer_kind == "persistent_buffer" and port.producer_rank not in (-1, die):
                    return {}
        leaf = lowered[key]
        source = leaf.source
        service_die = source.occurrence_key[2]
        overlap = source.stream_overlap
        if stage or source.native_peer.present or op.capture_mode == "aclgraph_piecewise":
            return {}
        if overlap.signal_events or overlap.wait_events:
            # Keep signal stage, stream, domain, and wait kind. Only the
            # replica-local identifier is replaced by its producer and slot.
            if any(wait.event_id not in signals or signals[wait.event_id][0][0] != replica
                   for wait in overlap.wait_events):
                return {}
            overlap = replace(
                overlap,
                signal_events=tuple(replace(signal, event_id=str(i)) for i, signal in enumerate(overlap.signal_events)),
                wait_events=tuple(
                    replace(wait, event_id=f"{producer[1]}:{index}")
                    for wait in overlap.wait_events for producer, index in (signals[wait.event_id],)
                ),
            )
        if service_die != die:
            service_replica = die_to_replica.get(service_die)
            owner = lowered.get((service_replica, op_id)) if service_replica is not None else None
            if owner is None or source is not owner.source:
                return {}

        ports = port_views[die]

        for stage_spec, _ in source.stage_runs():
            stage_key = service_die, id(stage_spec)
            if stage_key in checked_stages:
                continue
            unreplayable_deliveries = bool(stage_spec.deliveries) and not (
                source.family in {"moe_transport", "mc2", "collectives"}
                and all(delivery.counter_id in _HCCL_WIRE_DELIVERIES for delivery in stage_spec.deliveries)
            )
            if (unreplayable_deliveries or any(access.die != service_die for access in stage_spec.hbm_accesses)
                    or any(":" in term.pipe for term in stage_spec.work.extended)
                    or any(":" in placement.pipe for placement in stage_spec.placement)
                    or any(":" in alloc.pool for alloc in stage_spec.allocations)
                    or stage_spec.cohort.present):
                return {}
            for term in stage_spec.work.extended:
                if term.fabric.present:
                    row = term.fabric.value.port.engine_resource_name
                    if service_die != die or port_owners.setdefault(row, die) != die:
                        return {}
                    if row not in ports:
                        resource = fabric_resources[row]
                        ports[row] = (len(ports), resource.rate, resource.unit, resource.policy, resource.units)
            if any(":" in cap.pipe_name and cap.pipe_name not in ports for cap in stage_spec.caps):
                return {}
            checked_stages.add(stage_key)

        def local_stage(
            stage: LeafStageSpec, die: int = die, ports: Mapping[str, _PortSignature] = ports,
        ) -> tuple[Hashable, ...]:
            identity = id(stage)
            if identity in local_stages:
                return local_stages[identity]
            extended: list[Hashable] = []
            for term in stage.work.extended:
                if not term.fabric.present:
                    extended.append(term)
                    continue
                extended.append((term.pipe, term.amount, term.unit, ports[term.fabric.value.port.engine_resource_name]))
            caps = tuple(sorted(
                ((0, port_sig, cap.max_rate, cap.rate_scope)
                 if (port_sig := ports.get(cap.pipe_name)) is not None
                 else (1, cap.pipe_name, cap.max_rate, cap.rate_scope))
                for cap in stage.caps
            ))
            work = replace(stage.work, extended=()) if extended else stage.work
            accesses = tuple(replace(access, die=0) for access in stage.hbm_accesses)
            normalized = (replace(stage, work=work, caps=(), hbm_accesses=()), tuple(extended), caps, accesses)
            local_stages[identity] = normalized
            return normalized

        def local_phase(phase: WavePhaseSpec) -> tuple[Hashable, ...]:
            return (phase.phase_id, phase.sync_edges, phase.repeat_count, phase.is_drain,
                    tuple(map(local_stage, phase.stages)))

        def local_wave(wave: TileWaveSpec) -> tuple[Hashable, ...]:
            return (
                wave.wave_signature_id, wave.owner_cores, wave.slots_depth, wave.wave_repeats,
                tuple(map(local_phase, wave.phases)),
                local_phase(wave.drain_phase.value) if wave.drain_phase.present else None,
            )

        stages = tuple(map(local_stage, source.stages))
        waves = tuple(map(local_wave, source.tile_waves))
        branches = tuple(
            (branch.branch_id, branch.stream_id, branch.sync_edges,
             tuple(map(local_stage, branch.stages)), tuple(map(local_wave, branch.tile_waves)))
            for branch in source.branches
        )
        raw = declarations.get(key, _EMPTY_CAPTURE)
        signature = (
            op_id, op.capture_mode, op.stream_id, _normalized_replica_ports(op.input_ports, die),
            _normalized_replica_ports(op.output_ports, die), op.data_deps, op.control_deps,
            overlap, source.family, source.hbm_bus_policy, source.lineage.capture, source.floor, source.execution_kind,
            source.total_work.aic_flops, leaf.dispatch_ms, leaf.stream_event_ms,
            source.sync_edges, source.use_c11_wave_accel, source.memory_delta, stages, waves, branches, cuts.get(key),
            replace(raw, segment=_normalized_capture_segment(raw.segment, die)), op.abi_binding.l1_backend, source.total_work.aicpu_ms,
            _mutable_graph_task(op, raw, Slot.of(leaf)),
        )
        prefix = classes[die], signature
        classes[die] = prefixes.setdefault(prefix, len(prefixes))
    templates: dict[int, int] = {}
    replay = {die: templates.setdefault(group, die) for die, group in classes.items()}
    return replay if len(templates) < len(classes) else {}


_DEFAULT_SUBMISSION = SubmissionPolicy()


def _superkernel_grouped_inputs(
    op: PhysicalKernelOp, region: SealedSuperKernelProgram,
) -> dict[int, tuple[PhysicalKernelOp, TensorPortContract, LeafExecutionProgram]]:
    """Recover each external GMM operand and its own sealed traffic phase.

    Fusion emits external input ports in member order. Duplicate names are
    renamed at the boundary, while the member stages retain native names.
    """
    members = {member.occurrence_key[-1] for member in op.region_members}
    phases = {phase.occurrence_key[-1]: phase for phase in region.phases}
    result = {}
    index = 0
    for member in op.region_members:
        external = tuple(port for port in member.input_ports if port.producer_op_id not in members)
        if isinstance(member.spec, MatrixKernelSpec) and member.spec.grouped.present:
            phase = phases.get(member.occurrence_key[-1])
            if phase is None:
                raise ModelingError(f"subgraph_conservation_violation:missing_grouped_phase:{member.occurrence_key}")
            remap = {port.port_name: op.input_ports[index + i].port_name for i, port in enumerate(external)}
            for i, port in enumerate(external, index):
                fused = op.input_ports[i]
                bound = port.scales.bound_port
                if (fused.dtype != port.dtype or fused.logical_shape != port.logical_shape
                        or (bound and remap.get(bound) != fused.scales.bound_port)):
                    raise ModelingError(f"subgraph_conservation_violation:grouped_scale_binding:{member.occurrence_key}:{i}")
                result[i] = member, port, phase
        index += len(external)
    if index != len(op.input_ports):
        raise ModelingError(f"subgraph_conservation_violation:grouped_member_inputs:{op.occurrence_key}")
    return result


def _claim_grouped_input_scales(
    key: OccurrenceKey, port: TensorPortContract, required: int, declared: int,
    accesses: Counter[tuple[str, str]], used: Counter[str],
) -> int:
    """Debit only the operand's scale reads, once across all of its expert slices."""
    weight = port.port_name == "weight" or port.port_name.startswith("weight_slice")
    role = "weight" if weight else "activation"
    tags = GMM_WEIGHT_SCALE_PORTS if weight else GMM_ACTIVATION_SCALE_PORTS
    bound = port.scales.bound_port
    if bound and bound not in tags:
        raise ModelingError(f"subgraph_conservation_violation:grouped_scale_binding:{key}:{port.port_name}:{bound}")
    total = sum(accesses["read", name] for name in tags)
    consumed = used[role]
    supplied = min(declared, total - consumed)
    if supplied < required:
        raise ModelingError(f"subgraph_conservation_violation:insufficient_leaf_scale_traffic:{key}:{port.port_name}")
    used[role] = consumed + supplied
    return supplied


def _claim_dispatch_output_scales(
    key: OccurrenceKey, port: TensorPortContract, required: int, accesses: Counter[tuple[str, str]],
) -> int:
    """A bound MC2 scale output must supply its own live rows."""
    actual = accesses["write", port.scales.bound_port]
    if actual < required:
        raise ModelingError(
            f"subgraph_conservation_violation:insufficient_leaf_scale_traffic:{key}:{port.port_name}:"
            f"{actual}<{required}"
        )
    return min(actual, port.scale_bytes)


def _dispatch_scale_traffic(
    spec: MoeDispatchKernelSpec, source: LeafExecutionProgram, *, reading: bool,
) -> int:
    if spec.stage != "dispatch" or not spec.activation_scale_bytes_per_row.present:
        return 0
    row_scale = spec.activation_scale_bytes_per_row.value
    row_bytes = ceil(spec.hidden_size * dtype_bytes(spec.dispatch_dtype)) + row_scale
    total = 0
    for stage, repeats in source.stage_runs():
        transferred = round(stage.work.hbm_read_bytes if reading else stage.work.hbm_write_bytes)
        if stage.stage_role is StageRole.DISPATCH_SCALES:
            total += repeats * transferred
        elif stage.stage_role is StageRole.DISPATCH_PAYLOAD:
            total += repeats * (transferred // row_bytes) * row_scale
    return total


@memoized_operation
def submit_iteration_plan(
    plan: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...],
    lower: _LowerLeaf | PeriodicLeafLowering, *,
    machine: Slot[Hardware] = EMPTY_SLOT, submission: SubmissionPolicy = _DEFAULT_SUBMISSION,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    external_events: Mapping[str, float | Event] = MappingProxyType({}),
    engine: Slot[Engine] = EMPTY_SLOT, die_map: Slot[Mapping[int, int]] = EMPTY_SLOT,
    predecessor_events: tuple[Event, ...] = (), namespace: str = "",
    reuse_replay: bool = False, runner_step: bool | None = None, record_execution: bool = False,
    resident_phases: tuple[FusedLeafProgram, ...] = (),
) -> _SubmittedIteration:
    """[Cohesive-Pipeline] Submit typed occurrences and native peer cohorts onto a shared clock."""
    _reject_diagnostic_input(plan)
    if not plan.execution_envelope.present:
        raise ModelingError("physical_plan_execution_envelope_required")
    _validate_admission(plan.execution_envelope.value, stack_id=plan.stack_id)
    bound_kernels = tuple(kernel for _, group in plan.kernels_by_rank for kernel in group)
    if kernels != bound_kernels:
        def occurrence_key(kernel: PhysicalKernelOp) -> OccurrenceKey:
            return kernel.occurrence_key

        if (len(kernels) != len(bound_kernels)
                or sorted(kernels, key=occurrence_key) != sorted(bound_kernels, key=occurrence_key)):
            raise ModelingError("physical_plan_submission_kernels_mismatch")
    demand = plan.subgraph_demand
    source_keys = {(op.occurrence_key[0], op.occurrence_key[-1]): op.subgraph_source_key for op in bound_kernels}
    required = {
        (entry.replica, entry.pp_stage, entry.die, entry.source_id, entry.semantic_role): entry
        for entry in demand.value.entries if entry.has_positive_work_demand or entry.has_positive_scale_demand
    } if demand.present else {}
    hw = _cube_service_hardware(plan.hardware_env)
    owns_engine = not engine.present
    ranks_to_dies = die_map.value if die_map.present else None
    placement = plan.execution_envelope.value.placement_physics if plan.execution_envelope.present else None
    schedule = plan.execution_envelope.value.runner_schedule if plan.execution_envelope.present else None
    replay_context = plan.replay_context
    sealed_dies = placement.dies if placement is not None else seal_die_physics(machine.value.dies) if machine.present else ()
    devices = {
        (ranks_to_dies[device.rank] if ranks_to_dies is not None else device.rank): device
        for device in sealed_dies if ranks_to_dies is None or device.rank in ranks_to_dies
    }
    stars_by_die = {die: calibrated.value for die, device in devices.items()
                    if (calibrated := _stars_spec(device, hw.dispatch_envelope)).present}
    if not owns_engine and ranks_to_dies is None:
        raise ModelingError("cohort_die_map_required")
    if ranks_to_dies is not None:
        if len(set(ranks_to_dies.values())) != len(ranks_to_dies) or any(type(die) is not int or die < 0 for die in ranks_to_dies.values()):
            raise ModelingError("cohort_die_map_invalid")

        def physical(local_rank: int) -> int:
            if local_rank not in ranks_to_dies:
                raise ModelingError(f"cohort_die_map_missing:{local_rank}")
            return ranks_to_dies[local_rank]

        kernels = tuple(replace(
            op, occurrence_key=(op.occurrence_key[0], op.occurrence_key[1], physical(op.occurrence_key[2]), op.occurrence_key[3]),
            hccl_group=Slot(tuple(replace(group, ranks=tuple(map(physical, group.ranks)))
                                  for group in op.hccl_group.entries)),
        ) for op in kernels)
    by_key = {(op.occurrence_key[0], op.occurrence_key[3]): op for op in kernels}
    if len(by_key) != len(kernels):
        raise ModelingError("duplicate_physical_plan_occurrence")
    dependencies = _typed_dependencies(kernels)
    lowered: dict[ReplayKey, LoweredLeafProgram] = {}
    fabric_resources: dict[str, Resource] = {}
    par = replay_context.value.parallel if replay_context.present else None
    share_local = (reuse_replay and owns_engine and not external_events and not predecessor_events and not die_map.present
                   and par is not None and (par.ep > 1 or par.dp > 1 or par.external_dp > 1)
                   and par.pcp == 1 and par.pp == 1)
    def bind(
        op: PhysicalKernelOp, hardware: ResolvedHardwareEnv, resources: dict[str, Resource],
    ) -> tuple[PhysicalKernelOp, LoweredLeafProgram]:
        if isinstance(lower, PeriodicLeafLowering):
            return lower.bind(op, hardware, resources, share_local=share_local)
        return _bind_fabric(hardware, op, lower(op, hardware), resources)
    validated_sources = set()
    baseline_dram: dict[int, tuple[LeafExecutionProgram, DramService]] = {}
    scale_accesses: dict[int, tuple[LeafExecutionProgram, Counter[tuple[str, str]], dict[str, int]]] = {}

    def source_dram(source: LeafExecutionProgram) -> DramService:
        # A leaf template's traffic is unchanged by occurrence lineage and
        # the launch floor. Live traffic adjustments still settle separately.
        identity = id(source)
        if (entry := baseline_dram.get(identity)) is None:
            entry = baseline_dram[identity] = source, dram_service(source)
        return entry[1]

    sealed_groups = {
        (key[0], key[3]): region for key, region in plan.sealed_region_programs
        if isinstance(region, SealedSuperKernelProgram)
    }

    def subgraph_supply(key: ReplayKey, op: PhysicalKernelOp, source: LeafExecutionProgram) -> tuple[int, int, int]:
        source_key = source_keys[key]
        work_demand = required.get((*source_key, f"{key[-1]}:compute"))
        op.validate_subgraph_declarations(
            required_aic=work_demand.required_aic_flops if work_demand is not None else 0,
            required_aiv=work_demand.required_aiv_ops if work_demand is not None else 0,
        )
        aic = source.total_work.total_aic_flops
        aiv = source.total_work.total_aiv_ops
        kernel_aic, kernel_aiv = kernel_work_totals(op)
        if kernel_aic > 0 and not aic > 0:
            raise ModelingError(f"subgraph_conservation_violation:zero_leaf_aic_flops:{op.occurrence_key}")
        if ((work_demand is not None and work_demand.required_aiv_ops > 0)
                or (kernel_aiv > 0 and op.spec.kind in {"vector_norm", "diffusion"})) and not aiv > 0:
            raise ModelingError(f"subgraph_conservation_violation:zero_leaf_aiv_ops:{op.occurrence_key}")
        scale_traffic = 0
        region = sealed_groups.get(key)
        by_input = _superkernel_grouped_inputs(op, region) if region is not None else {}
        grouped_reads: defaultdict[OccurrenceKey, Counter[str]] = defaultdict(Counter)
        for direction, ports in (("input", op.input_ports), ("output", op.output_ports)):
            for index, port in enumerate(ports):
                entry = required.get((*source_key, f"{key[-1]}:{direction}:{index}:{port.port_name}"))
                member_input = by_input.get(index) if direction == "input" else None
                owner, original, traffic = member_input or (op, port, source)
                implicit = direction == "input" and implicit_weight_scale_demand(owner, original).present
                count = owner.implicit_weight_scale_bytes if implicit else port.scale_bytes
                scale_demand = entry.required_scale_bytes if entry is not None else 0
                if count < scale_demand:
                    raise ModelingError(
                        f"subgraph_conservation_violation:zero_or_underdeclared_scale_bytes:"
                        f"{op.occurrence_key}:{port.port_name}"
                    )
                if not (implicit or (port.scale_dtype.strip().lower() not in {"", "none"} and count)):
                    continue
                if id(traffic) not in scale_accesses:
                    accesses: Counter[tuple[str, str]] = Counter()
                    untagged: defaultdict[str, int] = defaultdict(int)
                    for stage, repeats in traffic.stage_runs():
                        for access in stage.hbm_accesses:
                            amount = repeats * access.logical_bytes
                            if access.operand_port.present:
                                accesses[access.direction, access.operand_port.value.value] += amount
                            else:
                                untagged[access.direction] += amount
                    scale_accesses[id(traffic)] = traffic, accesses, dict(untagged)
                _, access_map, untagged_map = scale_accesses[id(traffic)]
                if (direction == "output" and source.family == "mc2" and port.scales.bound_port
                        and isinstance(op.spec, MoeDispatchKernelSpec) and op.spec.stage == "dispatch"):
                    scale_traffic += _claim_dispatch_output_scales(op.occurrence_key, port, scale_demand, access_map)
                    continue
                if direction == "input" and (member_input is not None or (
                        region is None and isinstance(owner.spec, MatrixKernelSpec) and owner.spec.grouped.present)):
                    scale_traffic += _claim_grouped_input_scales(
                        owner.occurrence_key, original, scale_demand, count, access_map, grouped_reads[owner.occurrence_key],
                    )
                    continue
                transfer = "read" if direction == "input" else "write"
                explicit = tuple(
                    side.port_name for side in ports
                    if side is not port and side.dtype == port.scale_dtype
                    and (not port.producer_op_id or side.producer_op_id == port.producer_op_id)
                    and ("scale" in side.port_name or "scale" in side.producer_port_name)
                )
                names: tuple[str, ...]
                if implicit:
                    names = ("scale_b", "weight_scale", "weight_scales", "x2_scale", "scale")
                elif explicit:
                    names = explicit
                else:
                    names = ()
                directional = {name: size for (access_direction, name), size in access_map.items()
                               if access_direction == transfer}
                scale_tagged = any("scale" in name or name in names for name in directional)
                actual = sum(size for name, size in directional.items() if "scale" in name or name in names)
                if not implicit:
                    payload = directional.get(port.port_name)
                    if payload is not None:
                        actual += max(0, payload - port.physical_bytes)
                if source.family == "moe_transport" and isinstance(op.spec, MoeDispatchKernelSpec):
                    actual += _dispatch_scale_traffic(op.spec, source, reading=transfer == "read")
                if actual < scale_demand and not scale_tagged and not (implicit and directional):
                    service = source_dram(source)
                    executed = (service.read_bytes if transfer == "read" else
                                service.write_bytes + source.total_work.fixpipe_bytes)
                    untagged_bytes = untagged_map.get(transfer)
                    actual = max(actual, int(executed + service.l2_hit_bytes),
                                 0 if untagged_bytes is None else untagged_bytes)
                if actual < scale_demand:
                    raise ModelingError(
                        f"subgraph_conservation_violation:insufficient_leaf_scale_traffic:{op.occurrence_key}:{port.port_name}"
                    )
                scale_traffic += min(actual, count)
        return round(aic), round(aiv), scale_traffic

    supplies: dict[ReplayKey, tuple[int, int, int]] = {}
    for key, op in by_key.items():
        op, leaf = bind(op, hw, fabric_resources)
        by_key[key], lowered[key] = op, leaf
        source = leaf.source
        supplies[key] = subgraph_supply(key, op, source)
        if id(source) in validated_sources:
            continue
        if source.total_work.fixpipe_bytes:
            fixpipe_rate(hw, op.occurrence_key)
        service = source_dram(source)
        if service.l2_hit_bytes > service.copy_pipe_hit_bytes and not l2_service_rate(hw) > 0:
            raise ModelingError(f"l2_service_rate_required:{op.occurrence_key}")
        validated_sources.add(id(source))
    producers = _event_producers(lowered, external_events)
    dependencies = _stream_completion_dependencies(dependencies, lowered, producers)
    ranks = {key: op.occurrence_key[2] for key, op in by_key.items()}
    declarations = dict(plan.capture_declarations)
    for occurrence, segment in plan.capture_segments:
        key = occurrence[0], occurrence[3]
        if key in by_key and by_key[key].capture_mode != "eager":
            declarations[key] = replace(declarations.get(key, _EMPTY_CAPTURE), segment=Slot.of(segment))
    unbound = by_key.copy() if share_local else {}
    _capture_occurrences(by_key, lowered, declarations)
    kernels = tuple(by_key.values())
    # A resident pair has one invocation and two ordered compute phases. Keep
    # the original dependency graph and reserve the intermediate across both.
    cuts = dict(plan.directed_wire_cuts_us)
    starts: dict[ReplayKey, tuple[ReplayKey, tuple[Allocation, ...]]] = {}
    ends: dict[ReplayKey, tuple[Allocation, ...]] = {}
    resident_base_lower = _plan_lowering(plan)[1] if resident_phases else None
    resident_serial_prefill = (
        bool(resident_phases) and owns_engine
        and not (schedule is not None and schedule.runner_io and runner_step is not False)
        and not external_events and not predecessor_events
        and _uses_serial_prefill_residency(plan, kernels, dependencies, hw, set(ranks.values()))
    )
    for pair in resident_phases:
        first, second = pair.producer.occurrence_key, pair.consumer.occurrence_key
        writer, reader = (first[0], first[3]), (second[0], second[3])
        if (writer not in by_key or reader not in by_key or (first[0], first[1], first[2]) != (second[0], second[1], second[2])
                or by_key[writer].occurrence_key != first or by_key[reader].occurrence_key != second
                or writer not in dependencies[reader] or writer in starts or reader in ends
                or writer in ends or reader in starts or writer == reader or reuse_replay or not owns_engine
                or by_key[writer].stream_id != by_key[reader].stream_id
                or by_key[writer].capture_mode != by_key[reader].capture_mode
                or by_key[writer].hccl_group.present or by_key[reader].hccl_group.present
                or any(lowered[k].source.native_peer.present or k in cuts for k in (writer, reader))):
            raise ModelingError("modeling_invalid_resident_pair")
        port_name = pair.producer_port.value
        writer_ports = by_key[writer].output_ports
        reader_ports = by_key[reader].input_ports
        matched_out = tuple(item for item in writer_ports if item.port_name == port_name)
        matched_in = tuple(
            item for item in reader_ports
            if item.producer_op_id == first[3] and item.producer_port_name == port_name
        )
        consumers = sum(
            item.producer_op_id == first[3] and item.producer_port_name == port_name
            for key, op in by_key.items() if key[0] == first[0]
            for item in op.input_ports
        )
        if len(matched_out) != 1 or len(matched_in) != 1 or consumers != 1:
            raise ModelingError("modeling_invalid_resident_port")
        out_port, in_port = matched_out[0], matched_in[0]
        if (out_port.onchip_ub_resident or in_port.onchip_ub_resident
                or sum(item.port_name == in_port.port_name for item in reader_ports) != 1
                or out_port.storage_format != in_port.storage_format
                or out_port.dtype != in_port.dtype
                or out_port.physical_bytes != in_port.physical_bytes
                or out_port.logical_shape != in_port.logical_shape
                or out_port.physical_shape != in_port.physical_shape
                or out_port.scale_bytes or in_port.scale_bytes):
            raise ModelingError("modeling_invalid_resident_port")
        _validate_resident_sram(pair, hw)
        if resident_base_lower is not None:
            base_writer = _occurrence_source(
                by_key[writer], resident_base_lower.bind(by_key[writer], hw, fabric_resources)[1].source,
            )
            base_reader = _occurrence_source(
                by_key[reader], resident_base_lower.bind(by_key[reader], hw, fabric_resources)[1].source,
            )
            _validate_resident_phase_conservation(
                base_writer, pair.producer, "write", out_port.port_name,
                allow_bridge=bool(pair.l1_units), serial_prefill=resident_serial_prefill,
            )
            _validate_resident_phase_conservation(
                base_reader, pair.consumer, "read", in_port.port_name,
                allow_bridge=False, serial_prefill=resident_serial_prefill,
            )
        by_key[writer] = replace(by_key[writer], output_ports=tuple(
            replace(port, onchip_ub_resident=True) if port.port_name == port_name else port for port in writer_ports
        ))
        by_key[reader] = replace(by_key[reader], input_ports=tuple(
            replace(port, onchip_ub_resident=True)
            if port.producer_op_id == first[3] and port.producer_port_name == port_name else port for port in reader_ports
        ))
        token = Allocation(f"resident:{writer}", f"die:{first[2]}:ub", pair.resident_bytes, pair.units)
        reservations: tuple[Allocation, ...] = (token,)
        if pair.l1_units:
            reservations += (Allocation(f"handoff:{writer}", f"die:{first[2]}:l1", pair.resident_bytes, pair.l1_units),)
        starts[writer] = reader, reservations
        ends[reader] = reservations
    replay_dies = {}
    runner_io = schedule is not None and schedule.runner_io and runner_step is not False
    active_dies = set(ranks.values())
    caps = {devices[die].service_class for die in active_dies if die in devices}
    stars_controllers = Counter(
        (spec.queue_scope, devices[die].node, devices[die].package if spec.queue_scope == "package" else -1)
        for die in active_dies
        if (spec := stars_by_die.get(die)) is not None and spec.queue_scope in ("package", "node")
    )
    shared_stars = any(count > 1 for count in stars_controllers.values())
    if share_local and not runner_io and not shared_stars and len(caps) <= 1 and len(active_dies) > 1:
        replay_dies = _replica_replay_sources(by_key, lowered, declarations, cuts, fabric_resources)
    if isinstance(lower, PeriodicLeafLowering) and share_local:
        for key, leaf in lowered.items():
            die = ranks[key]
            if (not replay_dies or replay_dies[die] == die) and leaf.source.occurrence_key[2] != die:
                _, bound = lower.bind(unbound[key], hw, fabric_resources)
                capture = leaf.source.lineage.capture
                if not same_rank_value(bound.source.lineage.capture, capture):
                    bound = replace(bound, source=replace(
                        bound.source, lineage=replace(bound.source.lineage, capture=capture),
                    ))
                lowered[key] = bound
                supplies[key] = subgraph_supply(key, by_key[key], bound.source)
    supplied_aic: defaultdict[OccurrenceKey, int] = defaultdict(int)
    supplied_aiv: defaultdict[OccurrenceKey, int] = defaultdict(int)
    supplied_scales: defaultdict[OccurrenceKey, int] = defaultdict(int)
    for key, (aic, aiv, scales) in supplies.items():
        source_key = source_keys[key]
        supplied_aic[source_key] += aic
        supplied_aiv[source_key] += aiv
        supplied_scales[source_key] += scales
    conservation = _subgraph_supply_receipt(plan, supplied_aic, supplied_aiv, supplied_scales)
    clock, queues, views = _cohort_engine(hw, lowered, ranks, fabric_resources, engine_slot=engine,
                                         stars_by_die=stars_by_die)
    if record_execution:
        if not primitive_table.present:
            raise ModelingError("recorded_plan_requires_primitive_table")
        clock.enable_execution_recording(primitive_table_sha256=primitive_table.value.envelope_sha256)
    start_ns = _ns(clock.now)
    scoped_queues = _scoped_stars_queues(clock, kernels, devices, stars_by_die, namespace)
    names = {key: f"{namespace}r{key[0]}:{key[1]}" for key in by_key
             if not replay_dies or ranks[key] == replay_dies[ranks[key]]}
    if record_execution:
        clock.bind_execution_owners((owner, by_key[key].occurrence_key) for key, owner in names.items())
    stream_events = {event_id: clock.future(f"{namespace}{event_id}")
                     for event_id, (producer, _) in producers.items() if producer in names}
    for event_id, release in external_events.items():
        stream_events[event_id] = (clock.submit(f"{namespace}{event_id}", release=release)
                                   if isinstance(release, (int, float)) else release)
    launch_dependencies = (
        {key: deps for key, deps in dependencies.items() if ranks[key] == replay_dies[ranks[key]]}
        if replay_dies else dependencies
    )
    groups = _launch_groups(by_key, lowered, launch_dependencies, producers)
    rank_arrivals, rank_waits = (
        _rank_arrival_waits(clock, groups, names, by_key, lowered, stream_events)
        if len(active_dies) > 1 else ({}, {})
    )
    # The communicator barrier accounts for declared skew once at entry.
    for key in rank_waits:
        leaf = lowered[key]
        source = leaf.source
        skew_ids = {stage.stage_id for stage in source.stages if stage.stage_role is StageRole.RANK_READY_SKEW}
        if skew_ids:
            source = replace(
                source, stages=tuple(stage for stage in source.stages if stage.stage_role is not StageRole.RANK_READY_SKEW),
                sync_edges=tuple(edge for edge in source.sync_edges if edge.src_stage not in skew_ids),
            )
            lowered[key] = replace(lower_leaf_program(source, hw), dispatch_ms=leaf.dispatch_ms)
    completion = {key: clock.future(f"{name}:complete") for key, name in names.items()}
    replay_replicas: dict[int, int] = {}
    if replay_dies:
        replay_replicas = {die: key[0] for key, die in ranks.items()}
        for key, die in ranks.items():
            template = replay_replicas[replay_dies[die]], key[1]
            completion[key] = completion[template]
            if template != key:
                for signal, original in zip(lowered[key].source.stream_overlap.signal_events,
                                            lowered[template].source.stream_overlap.signal_events, strict=True):
                    stream_events[signal.event_id] = stream_events[original.event_id]
    envelope = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    cold_read_ms = _cold_read_floor(hw, primitive_table)
    # Multi-layer serial prefill shares the timing probe's residency and
    # dispatch model. A single layer needs no fold and uses the live ledger.
    serial_prefill = (
        owns_engine and not runner_io and not external_events and not predecessor_events
        and _uses_serial_prefill_residency(plan, kernels, dependencies, hw, active_dies)
    )
    if serial_prefill:
        serial_residency = _l2_residency_view(hw, active_dies, primitive_table, devices=devices)
        serial_users = Counter(
            _port_backing(op, port) for op in kernels for port in op.input_ports
            if port.producer_op_id and port.producer_port_name and not port.onchip_ub_resident
        )
        templates: L2ReadTemplates = {}
        serial_versions: dict[_PortKey, int] = {}
        serial_leaves = {}
        try:
            for key, op in by_key.items():
                leaf = lowered[key]
                source = _bind_l2_reads(op, leaf.source, hw, Slot.of(serial_residency), serial_users, templates, serial_versions)
                if source.hbm_bus_policy != "l2_bypass":
                    _admit_output_ports(op, hw, serial_residency, serial_users, source, serial_versions)
                if source is not leaf.source:
                    serial_leaves[key] = replace(
                        lower_leaf_program(source.bind_vector_service(dict(hw.vector_peaks_tflops)), hw), source=source,
                    )
        except _SerialL2WaveLimit:
            serial_prefill = False
        else:
            lowered.update(serial_leaves)
    declared_stars = {
        die for die, device in devices.items()
        if device.stars.present and not _stars_is_noop_placeholder(_restore_stars(device.stars.value))
    }
    replay_issue_ms = StarsDescriptorQueue.replay_issue_ms(hw.dispatch_envelope, primitive_table)
    attached = EMPTY_SLOT if serial_prefill else _admission_view(clock, hw, views, devices, primitive_table)
    residency = attached.value if attached.present else None
    input_users = Counter(
        _port_backing(by_key[key], port)
        for key in names for port in by_key[key].input_ports
        if port.producer_op_id and port.producer_port_name and not port.onchip_ub_resident
    ) if residency is not None or not owns_engine else Counter()
    versions = {
        backing: clock.bump_allocation_version(f"die:{backing[0]}:{backing[1]}")
        for key in names for port in by_key[key].output_ports
        if (backing := _port_backing(by_key[key], port, output=True)) in input_users
    } if input_users else {}
    reader_dies: dict[str, set[int]] = defaultdict(set)
    for die, allocation in input_users:
        reader_dies[allocation].add(die)
    policy = SubmissionPolicy.from_schedule(schedule.submission) if schedule is not None else submission
    # Rewritten model calls cross the framework even when their physical leaf
    # describes a device-kernel boundary. Standalone leaves retain their boundary.
    framework_default = (Slot.of(framework_dispatch_proxy_ms(hw.dispatch_envelope))
                         if replay_context.present else EMPTY_SLOT)
    synchronous = hw.runtime_env.present and hw.runtime_env.value.task_queue_level == 0
    updates_by_graph = {} if policy.device_only else _graph_task_updates(kernels, declarations, lowered)
    capture_members: dict[CaptureGroup, list[Event]] = defaultdict(list)
    for key, op in by_key.items():
        if op.capture_mode != "eager" and key in names:
            capture_members[_capture_group(op, declarations.get(key, _EMPTY_CAPTURE))].append(completion[key])
    graph_launches: dict[CaptureGroup, Event] = {}
    host_tails: dict[int, Event] = {}
    dispatch_waits: list[tuple[Event, Event]] = []
    dispatch_intervals: dict[int, list[DispatchInterval]] = {die: [] for die in sorted(active_dies)}
    dispatch: dict[ReplayKey, tuple[Event, Event, Event, Event]] = {}
    task_updates: dict[ReplayKey, Event] = {}
    events: dict[ReplayKey, tuple[Event, Event, LeafExecutionProgram]] = {}
    forward_ends: dict[ReplayKey, Event] = {}
    dram_by_occurrence: dict[ReplayKey, DramService] = {}
    admitted: dict[ReplayKey, tuple[str, Event]] = {}
    traffic: dict[ReplayKey, _SettledTraffic] = {}
    active_l2: dict[ReplayKey, str] = {}
    native_status: dict[ReplayKey, LeafNativeStatus] = {key: LeafNativeStatus() for key in names}
    launch_programs: dict[tuple[int, int, tuple[LeafAccessKey, ...]], tuple[LoweredLeafProgram, bool]] = {}
    inputs: dict[int, Event] = {}
    transfers: dict[int, SealedRunnerTransfers] = {}
    dma_paths: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    dma_band = hw.primitive_band("P20_host_dma_sync", "pinned_dma_startup_ns")
    dma_startup_ms = dma_band.value / NS_PER_MS if dma_band.found else 0.0

    def submit_dma(die: int, name: str, direction: Literal["h2d", "d2h"], size: int, after: tuple[Event, ...]) -> Event:
        names = dma_paths[die][0 if direction == "h2d" else 1]
        ready = (clock.submit(f"{name}:startup", after=after, latency=dma_startup_ms,
                              execution_origin=StageRole.TRANSFER),) if dma_startup_ms else after
        copied = clock.submit(name, dict.fromkeys(names, float(size)), after=ready)
        if direction == "d2h":
            dispatch_intervals[die].append(DispatchInterval("d2h", copied, Slot.of(after)))
        return copied

    if runner_io and schedule is not None and placement is not None:
        by_replica = dict(schedule.transfers_by_replica)
        for replica, _, die, _ in (by_key[key].occurrence_key for key in names):
            if replica in by_replica:
                transfers[die] = by_replica[replica]
        dma_paths = {die: (h2d, d2h) for die, h2d, d2h in placement.host_dma_paths if die in transfers}
        active = {name for h2d, d2h in dma_paths.values() for name in (*h2d, *d2h)}
        clock.extend(tuple(Resource(entry.channel.value, entry.rate_bytes_per_ms, "bytes")
                           for entry in placement.host_dma_rates if entry.channel.value in active))
        for die, transfer in transfers.items():
            after = tuple(predecessor_events)
            for tensor, size in (("idx_mapping", transfer.index_bytes),
                                 ("cu_num_logits", transfer.logits_offsets_bytes),
                                 ("query_start_loc", transfer.query_offsets_bytes)):
                if size:
                    after = (submit_dma(die,
                                                    f"{namespace}d{die}:h2d:{tensor}", "h2d", size, after),)
            inputs[die], = after

    def admit(key: ReplayKey) -> tuple[str, Event]:
        op, leaf = by_key[key], lowered[key]
        die = ranks[key]
        native = leaf.source.execution_kind == "native_peer"
        deps = [completion[predecessor] for predecessor in dependencies[key] if predecessor in completion]
        deps.extend(predecessor_events)
        if die in inputs:
            deps.append(inputs[die])
        waits = tuple(stream_events[wait.event_id] for wait in leaf.source.stream_overlap.wait_events
                      if native or not wait.wait_stage)
        if waits:
            dispatch_intervals[die].extend(DispatchInterval("sync", signal, Slot.of(tuple(deps))) for signal in waits)
            deps.extend(waits)
        name = names[key]
        data_ready = clock.submit(f"{name}:data_ready", after=tuple(dict.fromkeys(deps, True)))
        if key in ends:
            admitted[key] = name, data_ready
            return name, data_ready
        raw = declarations.get(key, _EMPTY_CAPTURE)
        group = _capture_group(op, raw) if op.capture_mode != "eager" else None
        issued = graph_launches.get(group) if group is not None else None
        if issued is None:
            previous = host_tails.get(die)
            framework, host, interval, first = _dispatch_terms(
                op, leaf.source, hw.dispatch_envelope, policy, primitive_table, burst=previous is not None,
                framework_default=framework_default, source_dram=source_dram,
            )
            piecewise_sync = policy.piecewise_sync_ms if op.capture_mode == "aclgraph_piecewise" and not policy.device_only else 0.0
            host += piecewise_sync
            after = (() if previous is None else (previous,)) + tuple(predecessor_events)
            capture = leaf.source.lineage.capture
            host_read = (capture.requires_d2h_sync or capture.blocker_reason == "host_control_flow_sync"
                         or raw.synchronizes_host)
            # NPUGraph::replay enqueues on the current stream (torch_npu/csrc/core/npu/NPUGraph.cpp:396-410).
            # A real host read, such as vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:669-673,
            # waits before submitting dependent work (flag sits on the dependent consumer op). Device dependencies still gate execution below.
            pre_replay_sync = (
                schedule is not None and not policy.device_only and op.capture_mode == "aclgraph_full"
                and (schedule.synchronize_full_draft_replay if raw.producer_scope == "draft"
                     else schedule.synchronize_full_replay)
            )
            if synchronous or piecewise_sync or host_read or pre_replay_sync:
                dispatch_intervals[die].append(DispatchInterval("sync", data_ready, Slot.of(after)))
                after = (*after, data_ready)
            if framework:
                dispatched = views[die].submit(f"{name}:framework_dispatch", {"framework_dispatch": framework}, after=after, owner=name)
                submitted = (views[die].submit(f"{name}:host_submit", {"host_dispatch": host}, after=(dispatched,), owner=name)
                             if host else dispatched)
            elif host:
                dispatched = submitted = views[die].submit(f"{name}:host_submit", {"host_dispatch": host}, after=after, owner=name)
            else:
                dispatched = submitted = clock.submit(f"{name}:host_ready", after=after)
            if framework:
                dispatch_intervals[die].append(DispatchInterval("host", dispatched))
            if host:
                dispatch_intervals[die].append(DispatchInterval("host", submitted))
            if framework or host or host_read:
                host_tails[die] = submitted
            # A piecewise segment waits for its entry dependencies before
            # taking a descriptor credit. Otherwise queued segments can hold
            # all credits while the segments they depend on are waiting to issue.
            replica, stage, _, _ = op.occurrence_key
            scoped = scoped_queues.get((replica, stage, die))
            stream_predecessor = scoped is not None and scoped.spec.release_policy == "stream_predecessor_done"
            eligible = (submitted if op.capture_mode == "aclgraph_full" and not stream_predecessor else
                        clock.submit(f"{name}:descriptor_ready", after=(submitted, data_ready)))
            queue = queues[die] if scoped is None else scoped
            floor = leaf.source.floor
            declared_pacing = (
                die in declared_stars and group is None and not leaf.source.total_work.aicpu_ms
                and not floor.dispatch_floor_ms and floor.provenance != "p15_dispatch_envelope"
                and companion_parent_id(op) == op.occurrence_key[-1]
            )
            credit_until = completion[starts[key][0]] if key in starts else completion[key]
            if group is not None:
                credit_until = clock.submit(f"{name}:graph_complete", after=tuple(capture_members[group]))
            descriptor_start, issued = queue.submit_ready(
                clock, name, eligible, credit_until, interval_ms=interval, first_ms=first,
                declared_pacing=declared_pacing,
            )
            if declared_pacing or interval or first:
                dispatch_intervals[die].append(DispatchInterval("stars", issued))
            dispatch[key] = dispatched, submitted, descriptor_start, issued
            if group is not None:
                graph_launches[group] = issued
                # The graph launch and attention updates use separate streams
                # (vllm-ascend/vllm_ascend/compilation/acl_graph.py:315-325).
                if envelope is not None and (update_ms := envelope.mutable_task_update_ms):
                    for layer, members in updates_by_graph.get(group, {}).items():
                        submitted = views[die].submit(f"{name}:task_update:{layer}", {"host_dispatch": update_ms},
                                                      after=(submitted,))
                        dispatch_intervals[die].append(DispatchInterval("host", submitted))
                        task_updates.update(dict.fromkeys(members, submitted))
                        host_tails[die] = submitted
        after = (data_ready, issued)
        if update := task_updates.get(key):
            after = (*after, update)
        ready = clock.submit(f"{name}:ready", after=after)
        if group is not None and replay_issue_ms:
            ready = StarsDescriptorQueue.submit_replay_task(clock, die, name, ready, replay_issue_ms)
            dispatch_intervals[die].append(DispatchInterval("stars", ready))
        _, launch_ms, _ = _l1_backend_overheads(op, hw.dispatch_envelope)
        if launch_ms:
            ready = clock.submit(f"{name}:backend_launch", after=(ready,), latency=launch_ms, execution_origin=StageRole.LAUNCH, owner=name)
        if key in rank_arrivals:
            event, signal = rank_arrivals[key]
            if not signal.present:
                def publish_arrival(_: Event, arrival: Event = event) -> None:
                    clock.resolve(arrival)

                # Local launch service is modeled separately from rank readiness.
                arrival_ready = data_ready if leaf.source.family == "collectives" else ready
                clock.on_complete(arrival_ready, publish_arrival, native_hook=True)
        if key in starts:
            ready = clock.submit(f"{name}:resident_acquire", after=(ready,), acquire=starts[key][1])
        dispatch_waits.append((data_ready, ready))
        admitted[key] = name, ready
        return name, ready

    def native_steps() -> int:
        return clock.native_steps

    def publish(key: ReplayKey, ready: Event, done: Event, source: LeafExecutionProgram, service: DramService) -> None:
        if key in ends:
            done = clock.submit(f"{names[key]}:resident_release", after=(done,), free=ends[key])
        forward_ends[key] = done
        _, _, dcci_ms = _l1_backend_overheads(by_key[key], hw.dispatch_envelope)
        if dcci_ms:
            done = clock.submit(f"{names[key]}:backend_completion_sync", after=(done,), latency=dcci_ms,
                                execution_origin=StageRole.SYNC)
            dispatch_intervals[ranks[key]].append(DispatchInterval("sync", done))
        events[key] = ready, done, source
        dram_by_occurrence[key] = service
        status = native_status[key]
        start_steps = native_steps()

        def started(_: Event) -> None:
            nonlocal start_steps
            start_steps = native_steps()

        if not ready.done:
            clock.on_complete(ready, started, native_hook=True)

        def complete(_: Event) -> None:
            status.used = status.wave_used or (event_time(done) > event_time(ready) and native_steps() > start_steps)
            status.disabled_reason = "" if status.used else status.wave_reason or native_disabled_reason(clock)
            if residency is not None:
                if key in active_l2:
                    residency.exit_stream(ranks[key], active_l2.pop(key))
                for port in by_key[key].input_ports:
                    if not port.producer_op_id or not port.producer_port_name or port.onchip_ub_resident:
                        continue
                    backing = _port_backing(by_key[key], port)
                    input_users[backing] -= 1
                    if not input_users[backing] and backing in versions and residency.has_die(backing[0]):
                        residency.retire_workspace(ReuseKey(*backing, versions[backing]))
            if source.native_peer.present:
                for signal in source.stream_overlap.signal_events:
                    clock.resolve(stream_events[signal.event_id])
            clock.resolve(completion[key])

        clock.on_complete(done, complete, native_hook=True)

    accesses: dict[ReplayKey, dict[LeafAccessKey, _LiveTransfer]] = {}
    if residency is not None:
        managed_reads: Counter[ReuseKey] = Counter()
        for key in names:
            stats = _SettledTraffic()
            live_transfers = _bind_l2_transfers(by_key[key], lowered[key].source, hw, residency, versions, stats, cold_read_ms)
            if live_transfers or stats.footprints:
                accesses[key] = live_transfers
                traffic[key] = stats
                read_keys = {transfer.key
                             for transfer in live_transfers.values() if transfer.access.direction == "read"}
                read_keys.update(touch.key for touch in stats.footprints if touch.can_credit)
                managed_reads.update(read_keys)
        # A store becomes private only if all of its consumers use the live L2
        # ledger and the backing has no readers on other dies.
        for key, live_transfers in accesses.items():
            selected = {}
            for identity, access_transfer in live_transfers.items():
                backing = access_transfer.key.die, access_transfer.key.backing_allocation
                if access_transfer.access.direction == "read" or (
                    access_transfer.private_write and residency.write_allocate_for(backing[0])
                    and managed_reads[access_transfer.key] == input_users[backing]
                    and len(reader_dies[backing[1]]) == 1
                ):
                    selected[identity] = access_transfer
                elif access_transfer.access.access_identity.present or residency.write_allocate_for(backing[0]):
                    selected[identity] = replace(access_transfer, private_write=False,
                                                 visibility=VisibilityContract(private_workspace=False))
            accesses[key] = selected
            if not accesses[key] and not traffic[key].footprints:
                del traffic[key]

    def start_leaf(key: ReplayKey, name: str, ready: Event) -> None:
        die = ranks[key]
        leaf = lowered[key]
        op = by_key[key]
        source = leaf.source
        transfers = accesses.get(key) or {}
        stats = traffic.get(key)
        priced = source
        if residency is not None and stats is not None:
            stream = f"{namespace}r{key[0]}:s{op.stream_id}"
            residency.enter_stream(die, stream)
            active_l2[key] = stream
            if stats.footprints:
                priced = _apply_resident_reads(source, residency, stats, transfers)
        reusable = priced is source
        launch_key = (id(leaf), die, tuple(sorted(transfers)) if transfers else ()) if reusable else None
        cached_launch = launch_programs.get(launch_key) if launch_key is not None else None
        if cached_launch is None:
            bound = leaf
            view = views[die]
            if transfers or not reusable:
                bound = lower_leaf_program(priced, hw, live_accesses=transfers, rank_resources=view.resources)
                bound = replace(bound, dispatch_ms=leaf.dispatch_ms)
            bound = bound.bind_rank(LeafResourceBinding(view.resources, view.resource_names, view.pool_names))
            has_unmanaged_read = (
                True
                if not transfers and reusable
                else any(
                    any(access.direction == "read" and access.dram_service_bytes > 0
                        and (id(stage), id(access)) not in transfers for access in stage.hbm_accesses)
                    if stage.hbm_accesses else stage.work.hbm_read_bytes > 0
                    for stage, _ in priced.stage_runs()
                )
            )
            if launch_key is not None:
                launch_programs[launch_key] = bound, has_unmanaged_read
        else:
            bound, has_unmanaged_read = cached_launch
            if transfers:
                bound = bound.rebind_live_accesses(transfers)
        launch_cold_read_ms = cold_read_ms if has_unmanaged_read else 0.0
        service = source_dram(source)
        source = _with_launch_floor(_occurrence_source(op, source), envelope_slot, launch_cold_read_ms,
                                    service=service, primitive_table=primitive_table)
        leaf = replace(bound, source=source)
        if key in rank_waits:
            overlap = source.stream_overlap
            _, signal = rank_arrivals[key]
            signals = (*overlap.signal_events, *signal.entries)
            waited = replace(overlap, wait_events=(*overlap.wait_events, rank_waits[key]), signal_events=signals)
            leaf = replace(leaf, source=replace(source, stream_overlap=waited),
                           stream_event_ms=leaf.stream_event_ms if overlap.wait_events else 0.0)
        done = leaf.start(clock, name, ready, owner=name, stream_events=stream_events,
                          native_status=native_status[key])
        if stats is not None and stats.footprints and residency is not None:
            done = _publish_l2_footprints(clock, name, die, done, residency, stats)
        if cut_us := cuts.get(key):
            floor = clock.submit(f"{name}:link_floor", after=(ready,), latency=cut_us / US_PER_MS,
                                 execution_origin=StageRole.WIRE_EXCHANGE)
            done = clock.submit(f"{name}:transport_done", after=(done, floor))
        publish(key, ready, done, source, service)

    envelope_slot = hw.dispatch_envelope
    for cohort_idx, members in enumerate(groups):
        for key in members:
            name, ready = admit(key)
        if lowered[members[0]].source.execution_kind == "native_peer":
            for key in members:
                leaf = lowered[key]
                service = source_dram(leaf.source)
                source = _with_launch_floor(leaf.source, envelope_slot, cold_read_ms, service=service,
                                            primitive_table=primitive_table)
                lowered[key] = replace(leaf, source=source)
                dram_by_occurrence[key] = service
            for key, done in _launch_cohort_group(clock, members, admitted, lowered, ranks, views, cohort_idx, namespace):
                _, ready = admitted[key]
                if cut_us := cuts.get(key):
                    floor = clock.submit(f"{names[key]}:link_floor", after=(ready,), latency=cut_us / US_PER_MS,
                                         execution_origin=StageRole.WIRE_EXCHANGE)
                    done = clock.submit(f"{names[key]}:transport_done", after=(done, floor))
                publish(key, ready, done, lowered[key].source, dram_by_occurrence[key])
        else:
            key, = members
            clock.on_complete(ready, partial(start_leaf, key, name), native_hook=True)
    result_ready = []
    for key in names:
        op = by_key[key]
        die = ranks[key]
        if die not in transfers or declarations.get(key, _EMPTY_CAPTURE).producer_scope == "draft":
            continue
        if op.family in {"sampling", "acceptance"} and op.output_ports:
            size = sum(port.physical_bytes for port in op.output_ports)
            result_ready.append(submit_dma(
                die, f"{names[key]}:d2h:sampled_tokens", "d2h", size, (completion[key],),
            ))
        if op.family == "token_commit" and (size := transfers[die].state_bytes):
            result_ready.append(submit_dma(
                die, f"{names[key]}:d2h:computed_tokens", "d2h", size, (completion[key],),
            ))
    copies = Counter(replay_dies.values())
    replays = sum(copies[group[2]] for group in graph_launches) if replay_dies else len(graph_launches)
    return _SubmittedIteration(clock, completion, by_key, lowered, dependencies, events, dispatch, dispatch_waits,
                               stream_events, producers, cuts,
                               _capture_summary(kernels, declarations, lowered, Slot.of(envelope) if envelope is not None else Slot(),
                                                graph_replays=replays,
                                                updates=sum(map(len, updates_by_graph.values()))), replay_dies,
                               tuple(result_ready), traffic, native_status, dram_by_occurrence,
                               start_ns, forward_ends, dispatch_intervals, conservation,
                               MappingProxyType(replay_replicas))


def _sync_edges(submitted: _SubmittedIteration, segments: Mapping[OccurrenceKey, CaptureSegmentKey]) -> tuple[StepStreamSyncEdge, ...]:
    labels: dict[str, Literal["STARS_EventSync", "NotifyRecord_Wait", "AICPUToDevice", "Barrier"]] = {"stream_event": "STARS_EventSync", "hccl_remote_signal": "NotifyRecord_Wait",
              "ffts_paired_sync": "Barrier", "host_sync": "Barrier"}
    edges: list[StepStreamSyncEdge] = []
    for key, leaf in submitted.leaves.items():
        dst = submitted.occurrences[key]
        for wait in leaf.source.stream_overlap.wait_events:
            if (producer := submitted.producers.get(wait.event_id)) is None:
                continue
            template = (submitted.replay_replicas[submitted.replay_dies[dst.occurrence_key[2]]], key[1]) if submitted.replay_dies else key
            ready, _, _ = submitted.events[template]
            src_key, signal = producer
            src = submitted.occurrences[src_key]
            signal_ms = event_time(submitted.stream_events[wait.event_id])
            kind = "AICPUToDevice" if submitted.leaves[src_key].source.total_work.aicpu_ms else labels[wait.wait_kind]
            edges.append(StepStreamSyncEdge(
                len(edges), kind, src.occurrence_key[2], str(signal.producer_stream_id), src.occurrence_key,
                _ns(signal_ms), dst.occurrence_key[2], str(wait.consumer_stream_id), dst.occurrence_key,
                _ns(max(event_time(ready), signal_ms)),
                Slot.of(segments[dst.occurrence_key]) if dst.capture_mode != "eager" and dst.occurrence_key in segments else Slot(),
            ))
    return tuple(edges)



def _settled_memory_schedule(
    scheduled: Mapping[int, list[ScheduledLeafMemory]], engine: Engine, replay_dies: Mapping[int, int],
) -> Iterator[tuple[int, tuple[ScheduledLeafMemory, ...]]]:
    """Project measured core-local SRAM peaks and live HBM kernel intervals."""
    cleared: dict[int, MemoryFootprintDelta] = {}
    for die, intervals in sorted(scheduled.items()):
        prefix = f"die:{replay_dies.get(die, die)}:"
        engine_peaks: Mapping[str, float] = engine.peak_allocated
        deltas = tuple(item.leaf.memory_delta for item in intervals)
        l1 = max(round(engine_peaks.get(prefix + "l1", 0.0)), max((row.l1_peak_bytes for row in deltas), default=0))
        l0a = max(round(engine_peaks.get(prefix + "l0a", 0.0)), max((row.l0a_peak_bytes for row in deltas), default=0))
        l0b = max(round(engine_peaks.get(prefix + "l0b", 0.0)), max((row.l0b_peak_bytes for row in deltas), default=0))
        l0c = max(round(engine_peaks.get(prefix + "l0c", 0.0)), max((row.l0c_peak_bytes for row in deltas), default=0))
        ub = max(round(engine_peaks.get(prefix + "ub", 0.0)), max((row.ub_peak_bytes for row in deltas), default=0))
        first_live = next((i for i, item in enumerate(intervals) if item.start_us < item.end_us), None)
        settled = []
        for i, item in enumerate(intervals):
            delta = item.leaf.memory_delta
            if i == first_live:
                updated = replace(delta, l1_peak_bytes=l1, l0a_peak_bytes=l0a, l0b_peak_bytes=l0b,
                                  l0c_peak_bytes=l0c, ub_peak_bytes=ub)
            else:
                identity = id(delta)
                if identity not in cleared:
                    cleared[identity] = replace(
                        delta, l1_peak_bytes=0, l0a_peak_bytes=0, l0b_peak_bytes=0, l0c_peak_bytes=0, ub_peak_bytes=0,
                    )
                updated = cleared[identity]
            settled.append(ScheduledLeafMemory(replace(item.leaf, memory_delta=updated), item.start_us, item.end_us))
        yield die, tuple(settled)


def _subgraph_supply_receipt(
    plan: PhysicalKernelPlan, aic: Mapping[OccurrenceKey, int],
    aiv: Mapping[OccurrenceKey, int], scales: Mapping[OccurrenceKey, int],
) -> Slot[SubgraphConservationReceipt]:
    if not plan.subgraph_demand.present:
        return EMPTY_SLOT
    envelope = plan.execution_envelope.value
    return Slot.of(verify_declared_work_and_scale_conservation(
        plan.subgraph_demand.value, aic, aiv, scales,
        provenance_tier=envelope.provenance_tier, five_tuple=envelope.five_tuple_key,
        enforcement_mode="strict_fail_closed" if envelope.provenance_tier == ProvenanceTier.SEALED_SIMULATION
        else "probe_record_only",
    ))


class _StepObserver(Protocol):
    """Receive the Engine that actually evaluated this plan, before its owner closes it."""

    def __call__(self, engine: Engine, table: PrimitiveTable, /) -> None: ...


class _AccelStatusObserver(Protocol):
    """Receive the Engine acceleration telemetry snapshot after replay advances."""

    def __call__(self, status: JsonObject, /) -> None: ...


def build_typed_replay(
    plan: PhysicalKernelPlan, kernels: tuple[PhysicalKernelOp, ...],
    lower: _LowerLeaf | PeriodicLeafLowering, *,
    machine: Slot[Hardware] = EMPTY_SLOT, submission: SubmissionPolicy = _DEFAULT_SUBMISSION,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    external_events: Mapping[str, float | Event] = MappingProxyType({}), reuse_replay: bool = False,
    step_observer: Slot[_StepObserver] = EMPTY_SLOT,
    accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
) -> _Replay:
    """[Cohesive-Pipeline] Replay scheduled occurrences and collect their timing and resource receipts."""
    if not kernels:
        return _Replay((), 0.0, 0.0, frozenset(), subgraph_conservation=_subgraph_supply_receipt(plan, {}, {}, {}))
    submitted = submit_iteration_plan(plan, kernels, lower, machine=machine, submission=submission,
                                      primitive_table=primitive_table, external_events=external_events,
                                      reuse_replay=reuse_replay,
                                      runner_step=None, record_execution=step_observer.present)
    # This call owns the Engine. Shared serving iterations use submit_iteration_plan
    # directly and retain their frontier across steps.
    with ExitStack() as resources:
        resources.callback(submitted.engine.close)
        replay = _settle_typed_replay(plan, submitted, record_execution=step_observer.present,
                                      accel_observer=accel_observer)
        if step_observer.present:
            step_observer.value(submitted.engine, primitive_table.value)
            resources.pop_all()
        return replay


def _settle_typed_replay(
    plan: PhysicalKernelPlan, submitted: _SubmittedIteration, *,
    record_execution: bool, accel_observer: Slot[_AccelStatusObserver],
) -> _Replay:
    """[Cohesive-Pipeline] Settle all timing, service and memory evidence before returning ownership."""
    hw = plan.hardware_env
    engine = submitted.engine
    engine.advance()
    if accel_observer.present:
        accel_observer.value(engine.accel_status())
    if unresolved := tuple(key for key, event in submitted.completion.items() if event.time is None):
        raise ModelingError(f"physical_plan_completion_unresolved:{unresolved}")
    segments = dict(plan.capture_segments)
    receipts: list[EvaluatedKernelReceipt] = []
    kernel_work: list[KernelResourceWork] = []
    scheduled: dict[int, list[ScheduledLeafMemory]] = defaultdict(list)
    scalars: set[int] = set()
    invocations = ModeledAbiInvocationMemo()
    shadow_work: dict[tuple[int, int], ResourceWorkTerms] = {}
    settled_sources: dict[ReplayKey, LeafExecutionProgram] = {}
    dram_by_template: dict[ReplayKey, DramService] = {}
    timing_by_template: dict[ReplayKey, KernelReplayTiming] = {}
    rooflines: dict[ReplayKey, tuple[EvaluatedKernelReceipt, KernelResourceWork]] = {}
    cube_times: CubeTimes = {}
    for key, op in submitted.occurrences.items():
        die = op.occurrence_key[2]
        template_key = (submitted.replay_replicas[submitted.replay_dies[die]], key[1]) if submitted.replay_dies else key
        ready, done, source = submitted.events[template_key]
        start, end = event_time(ready), event_time(done)
        segment = segments.get(op.occurrence_key) if op.capture_mode != "eager" else None
        abi = op.abi_binding
        invocation = (_superkernel_invocation(op, abi) if isinstance(abi, SuperKernelAbiBinding)
                      else invocations.resolve(op))
        if key == template_key:
            stats = submitted.traffic.get(key)
            if stats is None:
                dram_by_template[key] = submitted.dram_by_occurrence[key]
            else:
                source, dram_by_template[key] = stats.settle(source)
            settled_sources[key] = source
            scheduled[die].append(ScheduledLeafMemory(source, start * US_PER_MS, end * US_PER_MS))
            host_ns = descriptor_ns = 0
            if (dispatch := submitted.dispatch.get(key)) is not None:
                dispatched, host, descriptor, issued = dispatch
                host_ns = _ns(event_time(host)) - _ns(event_start(dispatched))
                descriptor_ns = _ns(event_time(issued)) - _ns(event_time(descriptor))
            timing_by_template[key] = KernelReplayTiming(_ns(start), _ns(end), host_ns, descriptor_ns)
        else:
            source = settled_sources[template_key]
            original = submitted.leaves[key].source
            template_op = submitted.occurrences[template_key]
            template_src = submitted.leaves[template_key].source
            same_source = original is template_src or (
                original.total_work == template_src.total_work
                and original.useful_flops == template_src.useful_flops
                and original.hbm_bus_policy == template_src.hbm_bus_policy
                and original.family == template_src.family
                and original.core_type == template_src.core_type
                and original.floor == template_src.floor
                and original.lineage.capture == template_src.lineage.capture
                and original.lineage.aclnn_symbol == template_src.lineage.aclnn_symbol
                and original.lineage.implementation_id == template_src.lineage.implementation_id
                and original.lineage.core_type == template_src.lineage.core_type
                and original.lineage.theoretical_bound == template_src.lineage.theoretical_bound
                and original.lineage.upstream_source_ref == template_src.lineage.upstream_source_ref
            )
            same_hccl = (
                op.hccl_group == template_op.hccl_group
                or (
                    op.hccl_group.present
                    and template_op.hccl_group.present
                    and op.hccl_group.value.fabric_tier == template_op.hccl_group.value.fabric_tier
                    and len(op.hccl_group.value.ranks) == len(template_op.hccl_group.value.ranks)
                    and op.hccl_group.value.effective_rank_peak_gbps == template_op.hccl_group.value.effective_rank_peak_gbps
                )
            )
            if (same_source and op.spec == template_op.spec and same_hccl
                    and op.family == template_op.family and op.abi_binding == template_op.abi_binding
                    and submitted.cuts.get(key) == submitted.cuts.get(template_key)):
                # The shared local leaf has the same physical work, live L2
                # service and timestamps. Rebind only occurrence evidence.
                prior, work = rooflines[template_key]
                receipts.append(EvaluatedKernelReceipt(
                    occurrence_key=op.occurrence_key,
                    aclnn_symbol=prior.aclnn_symbol,
                    family=prior.family,
                    stream_id=prior.stream_id,
                    core_type=prior.core_type,
                    start_us=prior.start_us,
                    duration_us=prior.duration_us,
                    l_star_us=prior.l_star_us,
                    gap_vs_l_star_us=prior.gap_vs_l_star_us,
                    compute_ops=prior.compute_ops,
                    hbm_read_bytes=prior.hbm_read_bytes,
                    hbm_write_bytes=prior.hbm_write_bytes,
                    hbm_total_bytes=prior.hbm_total_bytes,
                    link_bytes=prior.link_bytes,
                    mfu=prior.mfu,
                    mbu=prior.mbu,
                    link_util=prior.link_util,
                    bound_type=prior.bound_type,
                    gap_ratio=prior.gap_ratio,
                    vector_ops=prior.vector_ops,
                    l2_hit_bytes=prior.l2_hit_bytes,
                    host_dma_bytes=prior.host_dma_bytes,
                    fabric_tier=prior.fabric_tier,
                    vec_mfu=prior.vec_mfu,
                    read_mbu=prior.read_mbu,
                    write_mbu=prior.write_mbu,
                    host_dma_util=prior.host_dma_util,
                    roofline_efficiency=prior.roofline_efficiency,
                    cv_overlap_ratio=prior.cv_overlap_ratio,
                    active_feature_flags=prior.active_feature_flags,
                    capture_lineage=(Slot.of(_occurrence_lineage(op, prior.capture_lineage.value))
                                     if prior.capture_lineage.present else EMPTY_SLOT),
                    issued_work=prior.issued_work,
                    useful_flops=prior.useful_flops,
                    traffic_basis=prior.traffic_basis,
                    l2_miss_bytes=prior.l2_miss_bytes,
                    implementation_id=prior.implementation_id,
                    start_ns=prior.start_ns,
                    end_ns=prior.end_ns,
                    duration_ns=prior.duration_ns,
                    host_submit_ns=prior.host_submit_ns,
                    descriptor_issue_ns=prior.descriptor_issue_ns,
                    capture_segment_key=Slot.of(segment) if segment is not None else Slot(),
                    microarch=prior.microarch,
                    pipeline_schedule=prior.pipeline_schedule,
                    native_accel_used=prior.native_accel_used,
                    native_disabled_reason=prior.native_disabled_reason,
                    abi_invocation=Slot.of(invocation) if invocation is not None else Slot(),
                ))
                kernel_work.append(replace(work, rank=die))
                if source.hbm_bus_policy == "legacy_scalar":
                    scalars.add(die)
                continue
            identity = id(original.total_work), id(source.total_work)
            if identity not in shadow_work:
                shadow_work[identity] = replace(
                    original.total_work, hbm_read_bytes=source.total_work.hbm_read_bytes,
                    hbm_write_bytes=source.total_work.hbm_write_bytes, l2_bytes=source.total_work.l2_bytes,
                )
            source = replace(source, occurrence_key=op.occurrence_key, lineage=_occurrence_lineage(op, original.lineage),
                             useful_flops=original.useful_flops, total_work=shadow_work[identity])
        settled = submitted.traffic.get(template_key)
        receipt, physical_work = kernel_roofline(
            op, hw, start * US_PER_MS, (end - start) * US_PER_MS, Slot.of(source),
            transport_cut_us=Slot.of(submitted.cuts[key]) if key in submitted.cuts else Slot(),
            admitted_dram=Slot.of(dram_by_template[template_key]), cube_times=Slot.of(cube_times),
            replay_timing=Slot.of(timing_by_template[template_key]),
            capture_segment_key=Slot.of(segment) if segment is not None else Slot(),
            abi_invocation=Slot.of(invocation) if invocation is not None else Slot(),
            settled_accesses=settled.accesses if settled is not None else None,
            native_accel_used=submitted.native[template_key].used,
            native_disabled_reason=submitted.native[template_key].disabled_reason,
        )
        if key == template_key and submitted.replay_dies:
            rooflines[key] = receipt, physical_work
        kernel_work.append(physical_work)
        receipts.append(receipt)
        if source.hbm_bus_policy == "legacy_scalar":
            scalars.add(die)
    max_time = max(map(event_time, (*submitted.completion.values(), *submitted.result_ready)))
    step_span_ns = max(_ns(max_time), max((receipt.end_ns for receipt in receipts), default=0))
    if record_execution:
        engine.set_execution_terminals(
            (*submitted.completion.values(), *submitted.result_ready), physical_plan_sha256=plan.physical_plan_sha256,
            leaves=tuple(RecordedLeaf(
                _occurrence_source(op, submitted.leaves[key].source),
                dram_by_template[key].read_bytes, dram_by_template[key].write_bytes,
                _ns(event_time(submitted.events[key][0])), _ns(event_time(submitted.events[key][1])),
            ) for key, op in submitted.occurrences.items()),
        )
    bounds = (
        submitted.start_ns,
        min(_ns(event_time(ready)) for ready, _, _ in submitted.events.values()),
        max(_ns(event_time(done)) for done in submitted.forward_ends.values()),
        step_span_ns,
    )
    # Exposure is the union over actual time. Service adds per replica,
    # merging multiple waits on the same signal exactly once on each die.
    obs_wall = settle_obs_wall(*bounds, chain.from_iterable(submitted.dispatch_intervals.values()))
    for template, copies in Counter(submitted.replay_dies.values()).items():
        if copies > 1:
            local = settle_obs_wall(*bounds, submitted.dispatch_intervals[template])
            obs_wall = replace(
                obs_wall,
                host_dispatch_work_ns=obs_wall.host_dispatch_work_ns + local.host_dispatch_work_ns * (copies - 1),
                stars_issue_service_ns=obs_wall.stars_issue_service_ns + local.stars_issue_service_ns * (copies - 1),
                stream_sync_service_ns=obs_wall.stream_sync_service_ns + local.stream_sync_service_ns * (copies - 1),
                d2h_barrier_service_ns=obs_wall.d2h_barrier_service_ns + local.d2h_barrier_service_ns * (copies - 1),
            )
    serviced: Mapping[str, float] = engine.serviced
    floors = dict(zip(submitted.occurrences, (receipt.l_star_us for receipt in receipts), strict=True))
    exposure, buckets = _exposed_buckets(
        receipts, ((_ns(event_time(start)), _ns(event_time(end))) for start, end in submitted.dispatch_waits),
    )
    # Rounded interval endpoints can add a nanosecond to the raw kernel duration.
    exposed_receipts = tuple(
        replace(receipt, exposed_ns=ns, exposed_us=min(receipt.duration_us, ns / US_PER_MS)) if ns else receipt
        for receipt, ns in zip(receipts, exposure, strict=True)
    )
    host_work = sum((
        serviced[f"die:{submitted.replay_dies[int(die)]}:{pipe}"] if submitted.replay_dies else amount
        for row, amount in serviced.items()
        if row.endswith((":framework_dispatch", ":host_dispatch"))
        for _, die, pipe in (row.split(":"),)
    ), 0.0)
    memory = tuple(_settled_memory_schedule(scheduled, engine, submitted.replay_dies))
    if submitted.replay_dies:
        # Capacity consumes the intervals, scratch/HBM footprints, and local
        # operator IDs. The proved-disjoint ranks share all three.
        intervals_by_die = dict(memory)
        memory = tuple((die, intervals_by_die[template]) for die, template in sorted(submitted.replay_dies.items()))
    return _Replay(exposed_receipts, max_time * US_PER_MS,
                   _path_floor(submitted.dependencies, floors),
                   frozenset(scalars), host_work * US_PER_MS,
                   next(bucket.duration_ns for bucket in buckets if bucket.resource == "host_bubble") / US_PER_MS,
                   submitted.capture, buckets, _sync_edges(submitted, segments),
                   memory, step_span_ns=step_span_ns,
                   kernel_work=tuple(kernel_work), subgraph_conservation=submitted.subgraph_conservation,
                   obs_wall=Slot.of(obs_wall))


def _feature_receipt(plan: PhysicalKernelPlan, receipts: Iterable[EvaluatedKernelReceipt], logical_ids: set[ReplayKey]) -> Slot[FeatureExecutionReceipt]:
    feature_plan = plan.feature_plan.value if plan.feature_plan.present else None
    if feature_plan is None:
        return EMPTY_SLOT
    evaluated = {receipt.occurrence_key: receipt for receipt in receipts}
    evidence: dict[str, list[PhysicalKernelOp]] = defaultdict(list)
    disabled_features = feature_plan.disabled_feature_ids
    enabled_features = feature_plan.enabled_feature_ids
    shared_expert_flags = {"shared_expert_multistream_overlap", "multistream_overlap_shared_expert"}
    for _, kernels in plan.kernels_by_rank:
        for kernel in kernels:
            receipt = evaluated[kernel.occurrence_key]
            flags = set(kernel.feature_lineage_ids).union(receipt.active_feature_flags)
            if (flags & shared_expert_flags or (kernel.stream_overlap.present
                    and kernel.stream_overlap.value.stream_domain == "compute_shared_expert")):
                flags.update(shared_expert_flags)
            if (feature_plan.phase == "decode" and receipt.capture_lineage.present
                    and receipt.capture_lineage.value.capture.effective_capture_mode != "eager"):
                flags.add("aclgraph_decode_capture")
            if leaked := flags & disabled_features:
                raise ModelingError(f"disabled_feature_leak:{min(leaked)}:{kernel.occurrence_key}")
            for feature in sorted(flags & enabled_features):
                evidence[feature].append(kernel)
    entries = []
    for state in feature_plan.features:
        feature_kernels = evidence[state.feature_id]
        removed = {(kernel.occurrence_key[0], old) for kernel in feature_kernels for old in kernel.source_logical_ids
                   if old != kernel.occurrence_key[3] and (kernel.occurrence_key[0], old) in logical_ids}
        added = sum((kernel.occurrence_key[0], kernel.occurrence_key[3]) not in logical_ids for kernel in feature_kernels)
        entries.append(FeatureExecutionEntry(
            state.feature_id, state.state, bool(feature_kernels), tuple(kernel.occurrence_key for kernel in feature_kernels),
            len(removed), added, len(feature_kernels) - added,
            "no_executed_occurrence" if state.state == "enabled" and not feature_kernels else "",
        ))
    return Slot.of(FeatureExecutionReceipt(feature_plan.feature_plan_sha256, feature_plan.stack_id, feature_plan.feature_track,
                                   feature_plan.phase, feature_plan.role, tuple(entries)))


_BoundaryInput = TypeVar("_BoundaryInput")


def _reject_diagnostic_input(*values: _BoundaryInput) -> None:
    if any(isinstance(value, OnboardingGapLedger) for value in values):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")


def _validate_admission(
    commitment: SealedExecutionEnvelope | EvaluatedOriginReceipt, *, stack_id: str,
) -> None:
    _reject_diagnostic_input(commitment)
    validate_admission_commitment(commitment, stack_id=stack_id)


def _validate_plan_admission(plan: PhysicalKernelPlan) -> SealedExecutionEnvelope:
    _reject_diagnostic_input(plan)
    if not plan.execution_envelope.present:
        raise ModelingError("physical_plan_execution_envelope_required")
    envelope = plan.execution_envelope.value
    _validate_admission(envelope, stack_id=plan.stack_id)
    if envelope.five_tuple_key.value.hw_sku != plan.hardware_env.canonical_sku:
        raise ModelingError("stage_e_admission_hardware_mismatch")
    plan.validate_executable_abis()
    return envelope


def _validate_receipt_plan(receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, scope: ReceiptScope) -> None:
    _reject_diagnostic_input(receipt, plan)
    if receipt.provenance_tier == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    envelope = plan.execution_envelope.value
    if (receipt.physical_plan_sha256 != plan.physical_plan_sha256 or receipt.scope != scope
            or receipt.hardware_env != plan.hardware_env
            or receipt.workload_binding_sha256 != plan.workload_binding_sha256
            or receipt.resolved_deployment_sha256 != plan.resolved_deployment_sha256
            or receipt.admission_mode != envelope.admission_mode or receipt.provenance_tier != envelope.provenance_tier
            or receipt.five_tuple_key != envelope.five_tuple_key or receipt.scope_sha256 != envelope.scope_sha256
            or receipt.ledger_sha256 != envelope.ledger_sha256):
        raise ModelingError("origin_evaluation_plan_mismatch")


def evaluate_plan(
    plan: PhysicalKernelPlan, scope: ReceiptScope, *,
    registry: LeafFamilyRegistry, lower: _LowerLeaf | PeriodicLeafLowering,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT, reuse_replay: bool = False,
) -> EvaluatedOriginReceipt:
    _validate_plan_admission(plan)
    return _evaluate_admitted_plan(plan, scope, registry=registry, lower=lower,
                                   primitive_table=primitive_table, reuse_replay=reuse_replay)


def _evaluate_admitted_plan(
    plan: PhysicalKernelPlan, scope: ReceiptScope, *,
    registry: LeafFamilyRegistry, lower: _LowerLeaf | PeriodicLeafLowering,
    primitive_table: Slot[PrimitiveTable], reuse_replay: bool,
    step_observer: Slot[_StepObserver] = EMPTY_SLOT,
    accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
) -> EvaluatedOriginReceipt:
    kernels = tuple(kernel for _, planned in plan.kernels_by_rank for kernel in planned)
    context = plan.replay_context.value
    envelope = plan.execution_envelope.value
    placement = envelope.placement_physics
    requests_by_replica = physical_request_views(plan)
    logical_ids = set(context.logical_op_ids)
    admitted = set()
    for kernel in kernels:
        key = kernel.family, kernel.spec.kind, id(kernel.abi_binding)
        if key in admitted:
            continue
        registry.lookup(leaf_occurrence(kernel, registry))
        admitted.add(key)
    replay = build_typed_replay(plan, kernels, lower, primitive_table=primitive_table,
                                reuse_replay=reuse_replay, step_observer=step_observer,
                                accel_observer=accel_observer)
    duration = replay.duration_us
    prefill = sum(view.logical_q_len for requests in requests_by_replica.values()
                  for view in requests if view.phase == "prefill" and not view.padding)
    decode_count = sum(view.phase == "decode" and not view.padding
                       for requests in requests_by_replica.values() for view in requests)
    accepted = float(context.speculative.accepted_tokens_expected)
    committed = decode_count * accepted
    allocated_dies = placement.die_count
    used_dies = (min(allocated_dies, max(len(replay.scheduled_by_die), context.parallel.world_size))
                 if replay.scheduled_by_die else 0)
    seconds = duration / 1e6
    seconds_per_fleet = seconds * allocated_dies
    span_ns = replay.step_span_ns
    exposed = {bucket.resource: bucket.duration_ns for bucket in replay.exposed_ns}
    native_op_count = sum(kernel.native_accel_used for kernel in replay.kernels)
    summary = StepSummaryMetrics(
        duration, 0.0, 0.0, 0.0, 0.0, 0.0, prefill + committed,
        scalar_present(ratio(duration / US_PER_MS, accepted)) if decode_count and accepted else Metric.not_applicable(),
        scalar_present(duration / US_PER_MS) if prefill else Metric.not_applicable(),
        ratio(prefill, seconds_per_fleet), ratio(committed, seconds_per_fleet),
        host_dispatch_work_us=replay.host_dispatch_work_us, exposed_host_bubble_us=replay.exposed_host_bubble_us,
        exposed_cube_us=exposed.get("cube", 0) / US_PER_MS, exposed_vector_us=exposed.get("vector", 0) / US_PER_MS,
        exposed_hbm_us=exposed.get("hbm", 0) / US_PER_MS, exposed_comm_us=exposed.get("comm", 0) / US_PER_MS,
        exposed_aicpu_us=exposed.get("aicpu", 0) / US_PER_MS,
        step_span_ns=span_ns, idle_or_wait_ns=span_ns - sum(exposed.values()),
        native_op_count=native_op_count,
        python_continuation_count=len(replay.kernels) - native_op_count,
        native_disabled_reasons=tuple(sorted({kernel.native_disabled_reason for kernel in replay.kernels
                                              if kernel.native_disabled_reason})),
        allocated_dies=allocated_dies, used_dies=used_dies,
        goodput_cluster_tps=ratio(prefill + committed, seconds),
        goodput_tps_per_allocated_die=ratio(prefill + committed, seconds_per_fleet),
        goodput_tps_per_used_die=ratio(prefill + committed, seconds * used_dies),
        goodput_tps_per_node=ratio(prefill + committed, seconds * placement.node_count),
        obs_wall=replay.obs_wall,
    )
    return EvaluatedOriginReceipt(
        plan.physical_plan_sha256, plan.hardware_env, scope, replay.kernels,
        _memory(plan, dict(replay.scheduled_by_die)),
        step_roofline(summary, replay.kernels, plan.hardware_env, scalar_ranks=replay.scalar_ranks,
                      critical_path_us=replay.critical_path_us,
                      kernel_work=Slot.of(replay.kernel_work)),
        Metric.unobserved(), Slot.of(replay.capture),
        _feature_receipt(plan, replay.kernels, logical_ids),
        stream_sync_edges=replay.stream_sync_edges,
        resolved_deployment_sha256=plan.resolved_deployment_sha256,
        workload_binding_sha256=plan.workload_binding_sha256,
        admission_mode=envelope.admission_mode,
        provenance_tier=envelope.provenance_tier,
        five_tuple_key=envelope.five_tuple_key,
        scope_sha256=envelope.scope_sha256,
        ledger_sha256=envelope.ledger_sha256,
        subgraph_conservation=replay.subgraph_conservation,
    )



def _superkernel_invocation(op: PhysicalKernelOp, abi: SuperKernelAbiBinding) -> AbiInvocationSpec:
    def ports(direction: Literal["input", "output"], items: tuple[TensorPortContract, ...]) -> tuple[AbiTensorArg, ...]:
        return tuple(AbiTensorArg(
            index, port.port_name, direction, port.port_name, "tensor", shape=port.logical_shape,
            physical_shape=port.physical_shape, dtype=port.dtype, storage_format=port.storage_format,
            provenance="modeled",
        ) for index, port in enumerate(items))

    return AbiInvocationSpec(
        abi.abi_id, abi.aclnn_symbol, abi.ecosystem, SUPERKERNEL_FAMILY, "modeled_sim", "complete",
        ports("input", op.input_ports), ports("output", op.output_ports),
        (AbiAttrArg("dcci_after_kernel_end", abi.dcci_enabled, "bool", True, "modeled",
                    source_ref=abi.region.compiler_receipt_sha256.value),
         AbiAttrArg("core_type", abi.core_type, "str", True, "modeled", source_ref=abi.upstream_source_ref)),
    )

_REGION_FAMILY = "resident_region"
_REGION_IMPLEMENTATION = "ascendc.resident_region"


@dataclass(frozen=True, slots=True)
class _SealedRegionKernel:
    regions: Mapping[OccurrenceKey, SealedRegionProgram]

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        region = self.regions.get(op.occurrence_key)
        if region is None:
            raise ModelingError(f"sealed_region_program_required:{op.occurrence_key}")
        phases = region.phases
        fragment = phases[-1]
        matrix: defaultdict[ComputePrecision, float] = defaultdict(float)
        vector: defaultdict[ComputePrecision, float] = defaultdict(float)
        useful: defaultdict[ComputePrecision, float] = defaultdict(float)
        works = tuple(phase.total_work for phase in phases)
        read_bytes = write_bytes = 0.0
        for phase in phases:
            for dtype, flops in phase.total_work.aic_flops:
                matrix[dtype] += flops
            for dtype, ops in phase.total_work.aiv_ops_by_dtype:
                vector[dtype] += ops
            useful_flops = phase.useful_flops
            for dtype, flops in useful_flops.value if useful_flops.status == "present" else phase.total_work.aic_flops:
                useful[dtype] += flops
            for stage, count in phase.stage_runs():
                if stage.hbm_accesses:
                    read_bytes += count * sum(
                        access.dram_service_bytes for access in stage.hbm_accesses if access.direction == "read"
                    )
                    write_bytes += count * sum(
                        access.dram_service_bytes for access in stage.hbm_accesses if access.direction == "write"
                    )
                else:
                    read_bytes += count * stage.work.hbm_read_bytes
                    write_bytes += count * stage.work.hbm_write_bytes
        work = ResourceWorkTerms(
            aic_flops=tuple(sorted(matrix.items())),
            # A partially typed breakdown would hide every untyped phase
            # from total_aiv_ops. Keep per-precision terms on the sealed
            # phases and publish an aggregate only when it is complete.
            aiv_ops_by_dtype=() if any(w.aiv_ops and not w.aiv_ops_by_dtype for w in works) else tuple(sorted(vector.items())),
            aiv_ops=sum(terms.total_aiv_ops for terms in works),
            mte1_bytes=sum(terms.mte1_bytes for terms in works),
            mte2_aic_bytes=sum(terms.mte2_aic_bytes for terms in works),
            mte2_aiv_bytes=sum(terms.mte2_aiv_bytes for terms in works),
            mte3_bytes=sum(terms.mte3_bytes for terms in works),
            fixpipe_bytes=sum(terms.fixpipe_bytes for terms in works),
            hbm_read_bytes=sum(terms.hbm_read_bytes for terms in works),
            hbm_write_bytes=sum(terms.hbm_write_bytes for terms in works),
            l2_bytes=sum(terms.l2_bytes for terms in works),
            extended=tuple(term for terms in works for term in terms.extended),
        )
        abi = op.abi_binding
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work,
            replace(fragment.lineage, occurrence_key=op.occurrence_key,
                    source_logical_ids=op.source_logical_ids, family=op.family,
                    implementation_id=abi.implementation_id, aclnn_symbol=abi.aclnn_symbol,
                    core_type="MIX" if matrix and (vector or work.aiv_ops) else "AIC" if matrix else "AIV",
                    capture=op.capture_eligibility.value_or(fragment.lineage.capture)),
            op.stream_overlap.value_or(fragment.stream_overlap) if isinstance(abi, SuperKernelAbiBinding)
            else fragment.stream_overlap, emitted_ports=op.output_ports,
            stages=(LeafStageSpec("region_service", work=replace(
                work, hbm_read_bytes=round(read_bytes), hbm_write_bytes=round(write_bytes),
            )),),
            memory_delta=replace(
                region.memory_delta,
                workspace_peak_bytes=max(phase.memory_delta.workspace_peak_bytes for phase in phases),
            ),
            hbm_bus_policy="coupled_directional", useful_flops=Metric.present(tuple(sorted(useful.items()))),
        )


def _lower_superkernel(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, abi: SuperKernelAbiBinding, region: SealedSuperKernelProgram,
) -> LoweredLeafProgram:
    if (region.abi != abi or op.family != SUPERKERNEL_FAMILY
            or abi.query.soc_arch != hw.soc_arch or abi.query.sku_id.lower() != hw.canonical_sku.lower()):
        raise ModelingError(f"superkernel_sealed_abi_mismatch:{op.occurrence_key}")
    floor_ms = superkernel_dcci_floor(hw, abi.aclnn_symbol, abi.core_type, dcci_enabled=abi.dcci_enabled)
    if abi.dcci_enabled and (
        len(region.phases) < 2 or not region.dcci_writeback_bytes.present
        or region.phases[-1] != superkernel_dcci_phase(
            op, region.phases[-2], region.dcci_writeback_bytes.value, floor_ms,
        )
    ):
        superkernel_capability_gap(abi.aclnn_symbol, "superkernel_sealed_dcci_phase_required", entry="evaluator")
    source = _SealedRegionKernel({op.occurrence_key: region}).build_program(op, hw)
    return _lower_serial_region(source, region, hw)


def _lower_serial_region(
    source: LeafExecutionProgram, region: SealedRegionProgram, hw: ResolvedHardwareEnv,
) -> LoweredLeafProgram:
    phases = tuple(
        lower_leaf_program(phase.bind_vector_service(dict(hw.vector_peaks_tflops)), hw)
        for phase in region.phases
    )
    handoffs = region.phase_handoffs_ms.value_or((0.0,) + (region.handoff_ms,) * (len(phases) - 1))
    buses = {bus.die: bus for phase in phases for bus in phase.buses}
    serial: SerialRegionProgram[LeafResourceBinding] = SerialRegionProgram(phases, handoffs)
    return LoweredLeafProgram(source, serial, tuple(buses.values()), 0.0)


def _bind_matrix_result_port(program: LeafExecutionProgram, op: PhysicalKernelOp) -> LeafExecutionProgram:
    # These stages publish the matrix result. Partial Fixpipe spills have
    # their own stage and do not belong to the result allocation.
    port = Slot.of(PortName(op.output_ports[0].port_name))

    def bind(stage: LeafStageSpec) -> LeafStageSpec:
        if stage.stage_role is not StageRole.RESULT_STORE or len(stage.hbm_accesses) != 1:
            return stage
        access, = stage.hbm_accesses
        if access.direction != "write" or access.operand_port.present or access.access_identity.present:
            return stage
        return replace(stage, hbm_accesses=(replace(access, operand_port=port),))

    return map_leaf_stages(program, bind)


def _align_kv_scatter_read(program: LeafExecutionProgram, arch: DieMicroarchSpec) -> LeafExecutionProgram:
    # Match the loaded payload and slot indices to the HBM transaction granule.
    # Copy work retains the leaf's source byte count.
    if len(program.stages) != 2:
        return program
    load, store = program.stages
    if load.stage_role is not StageRole.CACHE_LOAD or store.stage_role is not StageRole.CACHE_STORE:
        return program
    if len(load.hbm_accesses) != 1:
        return program
    read, = load.hbm_accesses
    service = align_up(read.miss_bytes, arch.hbm_burst_granule_bytes)
    if service <= read.dram_service_bytes:
        return program
    return replace(
        program, stages=(replace(load, hbm_accesses=(replace(read, dram_service_bytes=service),)), store),
        total_work=replace(program.total_work, hbm_read_bytes=service),
        memory_delta=replace(program.memory_delta, hbm_read_bytes=service),
    )


class _IdealLeafOccurrence(PhysicalKernelOp):
    """Carry the replay boundary's ideal permission across typed leaf calls."""

    __slots__ = ()

    def validate_executable_abi(self, *, allow_ideal: bool = True) -> ResolvedAbiCapability:
        return super().validate_executable_abi(allow_ideal=allow_ideal)


def _ideal_leaf_occurrence(op: PhysicalKernelOp) -> PhysicalKernelOp:
    return _IdealLeafOccurrence(
        op.occurrence_key, op.source_logical_ids, op.family, op.abi_binding, op.inputs, op.outputs, op.spec,
        op.workspace_bytes, op.hccl_group, op.stream_id, op.capture_mode, op.data_deps, op.control_deps,
        op.input_ports, op.output_ports, op.stream_overlap, op.feature_lineage_ids,
        op.capture_eligibility, op.semantics, op.logical_attrs,
    )


def lower_physical_kernel(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, registry: LeafFamilyRegistry, *,
    bind_native_peer: Slot[NativePeerBinder] = EMPTY_SLOT,
    sealed_leaf: Slot[LeafExecutionProgram] = EMPTY_SLOT,
    sealed_region: Slot[SealedRegionProgram] = EMPTY_SLOT,
    allow_ideal: bool = False,
) -> LoweredLeafProgram:
    """Compile an occurrence through its registered typed physics leaf."""
    families = registry
    abi = op.validate_executable_abi(allow_ideal=allow_ideal)
    if isinstance(abi, SuperKernelAbiBinding):
        if not sealed_region.present or not isinstance(sealed_region.value, SealedSuperKernelProgram):
            superkernel_capability_gap(abi.aclnn_symbol, "superkernel_sealed_phases_required", entry="evaluator")
        return _lower_superkernel(op, hw, abi, sealed_region.value)
    if sealed_region.present and isinstance(sealed_region.value, SealedSuperKernelProgram):
        raise ModelingError(f"superkernel_sealed_abi_mismatch:{op.occurrence_key}")
    op = leaf_occurrence(op, families)
    descriptor = families.lookup(op)
    abi = op.abi_binding
    if (descriptor.family_name != op.family or op.spec.kind not in descriptor.supported_spec_kinds
            or abi.implementation_id not in descriptor.owned_implementation_ids):
        raise ModelingError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}")
    if not descriptor.declared_feature_flags.issuperset(abi.active_feature_flags):
        raise ModelingError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
    if op.spec.kind == "cache_commit":
        # The scatter's destination operands name resident allocations.
        # Only the payload and slots are fetched by the cache physics leaf.
        rank = op.occurrence_key[2]
        destinations = frozenset(
            port.port_name for port in op.input_ports
            if port.port_name in {"key_cache", "value_cache"}
            and port.producer_kind == "persistent_buffer"
            and port.producer_rank in {-1, rank}
        )
        if destinations:
            reads = tuple((layout, port) for layout, port in zip(op.inputs, op.input_ports, strict=True)
                          if port.port_name not in destinations)
            op = replace(op, inputs=tuple(layout for layout, _ in reads), input_ports=tuple(port for _, port in reads))
    leaf_hw = hw
    if (op.family == "aicpu_comm" and hw.soc_arch in {"A3", "A5"} and hw.dispatch_envelope.present
            and not hw.dispatch_envelope.value.aicpu_launch_floor_ms and hw.microarch.present):
        # Bundled A3/A5 tables do not carry a measured P17 expansion floor.
        # Use the device's general non-cube invocation floor.
        floor = next((value for name, value in hw.microarch.value.invocation_floors_ms if name == "vector"), 0.0)
        envelope = replace(hw.dispatch_envelope.value, aicpu_launch_floor_ms=floor)
        leaf_hw = replace(hw, primitive_binding=replace(hw.primitive_binding, dispatch_envelope=Slot.of(envelope)))
    leaf_op = _ideal_leaf_occurrence(op) if allow_ideal else op
    program = sealed_leaf.value if sealed_leaf.present else descriptor.kernel.build_program(leaf_op, leaf_hw)
    if program.total_work.fixpipe_bytes:
        fixpipe_rate(hw, op.occurrence_key)
    if not sealed_leaf.present:
        if program.family in {"matrix", "mx_quant_matrix"} and len(op.output_ports) == 1:
            program = _bind_matrix_result_port(program, op)
        if (op.spec.kind == "cache_commit" and op.spec.variant == "scatter_pa_kv_cache"
                and op.spec.state_plane == "gqa_kv" and not op.spec.transfer.present and hw.microarch.present):
            program = _align_kv_scatter_read(program, hw.microarch.value)
    if abi.aclnn_symbol == ROPE_PRECOMPUTE_SYMBOL:
        floor = hw.dispatch_envelope.value.min_kernel_floor_ms if hw.dispatch_envelope.present else 0.0
        if not floor and hw.microarch.present:
            floor = next((value for name, value in hw.microarch.value.invocation_floors_ms if name == "vector"), 0.0)
        program = replace(program, floor=replace(program.floor, minimum_ms=floor))
    if (program.occurrence_key, program.family, program.implementation_id) != (
        op.occurrence_key, op.family, abi.implementation_id,
    ):
        raise ModelingError(f"leaf_program_binding_mismatch:{op.occurrence_key}")
    if sealed_region.present:
        return _lower_serial_region(program, sealed_region.value, hw)
    service = program.bind_vector_service(dict(hw.vector_peaks_tflops))
    if hw.microarch.present and any(cap.rate_scope != "chip_total" for stage, _ in service.stage_runs() for cap in stage.caps):
        def resolve_caps(stage: LeafStageSpec) -> LeafStageSpec:
            placement: dict[str, tuple[int, ...]] = {term.pipe: term.units for term in stage.placement}
            return replace(stage, caps=tuple(
                replace(cap, rate_scope="chip_total", max_rate=cap.resolved_chip_rate(
                    hw.microarch.value,
                    active_units=(
                        len(placement[cap.pipe_name])
                        if cap.pipe_name in placement and placement[cap.pipe_name]
                        else "installed"
                    ),
                )) if cap.rate_scope != "chip_total" else cap for cap in stage.caps
            ))
        service = map_leaf_stages(service, resolve_caps)
    binder = bind_native_peer
    if not binder.present and service.execution_kind == "native_peer":
        binder = Slot.of(leaf_native_binder(service))
    lowered = lower_leaf_program(service, hw, bind_native_peer=binder.value) if binder.present else lower_leaf_program(service, hw)
    return replace(lowered, source=program) if service is not program else lowered

def replay_primitive_table(plan: PhysicalKernelPlan) -> Slot[PrimitiveTable]:
    envelope = plan.execution_envelope.value.primitive_supply.table_envelope
    return Slot.of(parse_primitive_table(decode_json_object(envelope), verify_envelope=False)) if envelope else EMPTY_SLOT


def evaluate_physical_plan(
    plan: PhysicalKernelPlan, *, scope: ReceiptScope | None = None, reuse_replay: bool = True,
    accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
) -> EvaluatedOriginReceipt:
    """Replay a byte-sealed plan under INV-CASE-FREE-REPLAY."""
    _validate_plan_admission(plan)
    if not plan.replay_context.present:
        raise ModelingError("physical_plan_replay_context_required")
    return _evaluate_physical_plan(plan, scope=scope, reuse_replay=reuse_replay, accel_observer=accel_observer)


def evaluate_recorded_plan(
    plan: PhysicalKernelPlan, *, scope: ReceiptScope | None = None,
) -> tuple[EvaluatedOriginReceipt, Engine, PrimitiveTable]:
    """Replay once with full causal evidence and return the Engine used for that receipt."""
    envelope = _validate_plan_admission(plan)
    if not plan.replay_context.present:
        raise ModelingError("physical_plan_replay_context_required")
    if not envelope.primitive_supply.table_envelope:
        raise ModelingError("recorded_plan_requires_primitive_table")
    recorded: list[tuple[Engine, PrimitiveTable]] = []

    def collect(engine: Engine, table: PrimitiveTable) -> None:
        if table.envelope_sha256 != envelope.primitive_supply.primitive_table_sha256:
            raise ModelingError("recorded_plan_primitive_table_mismatch")
        resources.callback(engine.close)
        recorded.append((engine, table))

    with ExitStack() as resources:
        receipt = _evaluate_physical_plan(plan, scope=scope, reuse_replay=False, step_observer=Slot.of(collect))
        if len(recorded) != 1:
            raise ModelingError("recorded_plan_requires_one_execution")
        engine, table = recorded[0]
        _validate_receipt_plan(receipt, plan, scope if scope is not None else envelope.replay_scope.step_scope)
        engine.bind_recorded_origin(receipt.physical_plan_sha256, receipt.receipt_sha256, hardware_env=Slot.of(plan.hardware_env))
        resources.pop_all()
        return receipt, engine, table


@memoized_operation
def _evaluate_physical_plan(
    plan: PhysicalKernelPlan, *, scope: ReceiptScope | None, reuse_replay: bool,
    step_observer: Slot[_StepObserver] = EMPTY_SLOT,
    accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
) -> EvaluatedOriginReceipt:
    check_active_deadline()
    registry, lower = _plan_lowering(plan)
    return _evaluate_admitted_plan(
        plan, scope if scope is not None else plan.execution_envelope.value.replay_scope.step_scope,
        registry=registry, lower=lower, primitive_table=replay_primitive_table(plan),
        reuse_replay=reuse_replay and not (plan.sealed_leaf_programs or plan.sealed_region_programs),
        step_observer=step_observer, accel_observer=accel_observer,
    )


def _plan_lowering(
    plan: PhysicalKernelPlan, phases: tuple[FusedLeafProgram, ...] = (),
) -> tuple[DefaultLeafFamilyRegistry, PeriodicLeafLowering]:
    sealed_leaves = dict(plan.sealed_leaf_programs)
    sealed_regions = dict(plan.sealed_region_programs)
    for pair in phases:
        for phase in (pair.producer, pair.consumer):
            if phase.occurrence_key in sealed_regions:
                raise ModelingError("modeling_nested_resident_region")
            sealed_leaves[phase.occurrence_key] = phase
    sealed_keys = frozenset(sealed_leaves.keys() | sealed_regions.keys())
    registry = DefaultLeafFamilyRegistry()
    if sealed_regions:
        kinds = {
            (SUPERKERNEL_FAMILY, SUPERKERNEL_FAMILY) if isinstance(region, SealedSuperKernelProgram)
            else (_REGION_FAMILY, _REGION_IMPLEMENTATION)
            for region in sealed_regions.values()
        }
        descriptors = tuple(
            LeafKernelDescriptor(family, LEAF_SPEC_KINDS, frozenset({implementation}), _SealedRegionKernel(sealed_regions))
            for family, implementation in sorted(kinds)
        )
        registry = DefaultLeafFamilyRegistry((*registry.descriptors(), *descriptors))

    def lower(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LoweredLeafProgram:
        check_active_deadline()
        key = op.occurrence_key
        if (key in sealed_regions and not isinstance(sealed_regions[key], SealedSuperKernelProgram)
                and (op.family, op.abi_binding.implementation_id) != (_REGION_FAMILY, _REGION_IMPLEMENTATION)):
            raise ModelingError(f"sealed_region_binding_mismatch:{key}")
        return lower_physical_kernel(
            op, hw, registry,
            sealed_leaf=Slot.of(sealed_leaves[key]) if key in sealed_leaves else EMPTY_SLOT,
            sealed_region=Slot.of(sealed_regions[key]) if key in sealed_regions else EMPTY_SLOT,
            allow_ideal=plan.stack_id == StackReleasePin.IDEAL_TARGET.value,
        )

    return registry, PeriodicLeafLowering(lower, registry, occurrence_bound=sealed_keys)


def _access_port_name(access: DirectionalHbmAccess) -> str:
    if access.access_identity.present:
        return access.access_identity.value.port_name.value
    return access.operand_port.value.value if access.operand_port.present else ""


def _matches_resident_edge(
    access: DirectionalHbmAccess, direction: Literal["read", "write"], port_name: str,
) -> bool:
    return access.direction == direction and _access_port_name(access) == port_name


def _validate_resident_sram(pair: FusedLeafProgram, hw: ResolvedHardwareEnv) -> None:
    if not hw.microarch.present:
        raise ModelingError("modeling_resident_microarch_required")
    arch = hw.microarch.value
    ub_peak = max(pair.producer.memory_delta.ub_peak_bytes, pair.consumer.memory_delta.ub_peak_bytes)
    l1_peak = max(pair.producer.memory_delta.l1_peak_bytes, pair.consumer.memory_delta.l1_peak_bytes)
    simt = False
    for phase in (pair.producer, pair.consumer):
        acquisitions: Counter[tuple[str, int]] = Counter()
        for stage, count in phase.stage_runs():
            simt |= any(term.pipe == "simt_ops" and term.amount > 0 for term in stage.work.extended)
            for alloc in stage.allocations:
                if alloc.action == "acquire" and alloc.pool in ("ub", "l1"):
                    for unit in alloc.units:
                        acquisitions[alloc.pool, unit] += count * alloc.size_bytes
        for (pool, _), size in acquisitions.items():
            if pool == "ub":
                ub_peak = max(ub_peak, size)
            else:
                l1_peak = max(l1_peak, size)
    ub_limit = arch.ub_bytes
    if simt:
        if not arch.simt_supported or arch.simt_ub_carveout_bytes < 0:
            raise ModelingError("modeling_resident_sram_overflow")
        ub_limit -= arch.simt_ub_carveout_bytes
    if pair.resident_bytes <= arch.ub_bytes and ub_peak + pair.resident_bytes > ub_limit:
        raise ModelingError("modeling_resident_sram_overflow")
    if pair.l1_units and pair.resident_bytes <= arch.l1_bytes and l1_peak + pair.resident_bytes > arch.l1_bytes:
        raise ModelingError("modeling_resident_sram_overflow")


def _same_non_edge_work(
    base: ResourceWorkTerms, fused: ResourceWorkTerms, *, allow_bridge: bool,
) -> bool:
    if (fused.aic_flops != base.aic_flops or fused.aiv_ops != base.aiv_ops
            or fused.aiv_ops_by_dtype != base.aiv_ops_by_dtype
            or fused.mte1_bytes != base.mte1_bytes
            or fused.hccl_bytes != base.hccl_bytes
            or fused.aicpu_ms != base.aicpu_ms
            or fused.fabric_work != base.fabric_work):
        return False
    prefix = len(base.extended)
    if fused.extended[:prefix] != base.extended:
        return False
    extra = fused.extended[prefix:]
    return not extra or (allow_bridge and all(term.pipe == "mte3_ub_l1" for term in extra))


def _same_non_edge_access(
    base: DirectionalHbmAccess, fused: DirectionalHbmAccess, *, allow_serial_read_hit: bool,
) -> bool:
    if fused == base:
        return True
    if not (allow_serial_read_hit and base.direction == "read" and not base.l2_bypass):
        return False
    if replace(
        fused, hit_bytes=base.hit_bytes, miss_bytes=base.miss_bytes, dram_service_bytes=base.dram_service_bytes,
    ) != base:
        return False
    return (0 <= fused.hit_bytes <= fused.aligned_bytes
            and fused.hit_bytes + fused.miss_bytes == fused.aligned_bytes
            and fused.dram_service_bytes <= base.dram_service_bytes)


def _validate_resident_phase_conservation(
    base_leaf: LeafExecutionProgram, fused_leaf: LeafExecutionProgram,
    edge_dir: Literal["read", "write"], edge_port: str, *, allow_bridge: bool, serial_prefill: bool,
) -> None:
    if (fused_leaf.occurrence_key != base_leaf.occurrence_key
            or fused_leaf.family != base_leaf.family
            or fused_leaf.implementation_id != base_leaf.implementation_id
            or fused_leaf.execution_kind != base_leaf.execution_kind
            or fused_leaf.emitted_ports != base_leaf.emitted_ports
            or fused_leaf.useful_flops != base_leaf.useful_flops
            or fused_leaf.hbm_bus_policy != base_leaf.hbm_bus_policy
            or fused_leaf.sync_edges != base_leaf.sync_edges
            or fused_leaf.native_peer != base_leaf.native_peer
            or not _same_non_edge_work(base_leaf.total_work, fused_leaf.total_work, allow_bridge=allow_bridge)):
        raise ModelingError("modeling_invalid_resident_phase_mutation")
    base_runs = tuple(base_leaf.service_runs())
    fused_runs = tuple(fused_leaf.service_runs())
    if len(base_runs) != len(fused_runs):
        raise ModelingError("modeling_invalid_resident_phase_mutation")
    allow_serial_read = serial_prefill and base_leaf.hbm_bus_policy != "l2_bypass"
    total_removed_dram = 0.0
    serial_read_saved = 0.0
    for (b_stage, b_rep, b_own), (f_stage, f_rep, f_own) in zip(base_runs, fused_runs, strict=True):
        if ((b_stage.stage_id, b_stage.stage_role, b_rep, b_own)
                != (f_stage.stage_id, f_stage.stage_role, f_rep, f_own)
                or f_stage.allocations != b_stage.allocations
                or f_stage.deliveries != b_stage.deliveries
                or f_stage.caps != b_stage.caps
                or f_stage.placement != b_stage.placement
                or f_stage.latency_ms != b_stage.latency_ms
                or not _same_non_edge_work(b_stage.work, f_stage.work, allow_bridge=allow_bridge)):
            raise ModelingError("modeling_invalid_resident_phase_mutation")
        b_edge = tuple(a for a in b_stage.hbm_accesses if _matches_resident_edge(a, edge_dir, edge_port))
        f_edge = tuple(a for a in f_stage.hbm_accesses if _matches_resident_edge(a, edge_dir, edge_port))
        b_other = tuple(a for a in b_stage.hbm_accesses if not _matches_resident_edge(a, edge_dir, edge_port))
        f_other = tuple(a for a in f_stage.hbm_accesses if not _matches_resident_edge(a, edge_dir, edge_port))
        if len(b_other) != len(f_other):
            raise ModelingError("modeling_invalid_resident_phase_mutation")
        if f_edge and (
            len(f_edge) != len(b_edge)
            or not all(_same_non_edge_access(ba, fa, allow_serial_read_hit=allow_serial_read)
                       for ba, fa in zip(b_edge, f_edge, strict=True))
        ):
            raise ModelingError("modeling_invalid_resident_phase_mutation")
        count = b_rep * b_own
        for ba, fa in zip(b_other, f_other, strict=True):
            if not _same_non_edge_access(ba, fa, allow_serial_read_hit=allow_serial_read):
                raise ModelingError("modeling_invalid_resident_phase_mutation")
            if ba.direction == "read" and fa.dram_service_bytes < ba.dram_service_bytes:
                serial_read_saved += (ba.dram_service_bytes - fa.dram_service_bytes) * count
        stage_removed = sum(a.dram_service_bytes for a in b_edge) - sum(a.dram_service_bytes for a in f_edge)
        total_removed_dram += stage_removed * count
        if edge_dir == "write":
            if (f_stage.work.hbm_read_bytes != b_stage.work.hbm_read_bytes
                    or f_stage.work.hbm_write_bytes + round(stage_removed) + 1e-6 < b_stage.work.hbm_write_bytes):
                raise ModelingError("modeling_invalid_resident_phase_mutation")
        else:
            if (f_stage.work.hbm_write_bytes != b_stage.work.hbm_write_bytes
                    or f_stage.work.hbm_read_bytes + round(stage_removed) + 1e-6 < b_stage.work.hbm_read_bytes):
                raise ModelingError("modeling_invalid_resident_phase_mutation")
    bw, fw = base_leaf.total_work, fused_leaf.total_work
    if edge_dir == "write":
        if (fw.hbm_write_bytes + round(total_removed_dram) + 1e-6 < bw.hbm_write_bytes
                or fw.hbm_read_bytes + serial_read_saved + 1e-6 < bw.hbm_read_bytes):
            raise ModelingError("modeling_invalid_resident_phase_mutation")
    else:
        if (fw.hbm_write_bytes != bw.hbm_write_bytes
                or fw.hbm_read_bytes + round(total_removed_dram) + serial_read_saved + 1e-6 < bw.hbm_read_bytes):
            raise ModelingError("modeling_invalid_resident_phase_mutation")


def settled_port_dram(
    plan: PhysicalKernelPlan,
) -> dict[tuple[OccurrenceKey, Literal["read", "write"], str], int]:
    """Return settled per-(occurrence, direction, port) DRAM bytes for one baseline replay."""
    _validate_plan_admission(plan)
    _, lower = _plan_lowering(plan)
    kernels = tuple(op for _, group in plan.kernels_by_rank for op in group)
    submitted = submit_iteration_plan(
        plan, kernels, lower, primitive_table=replay_primitive_table(plan), record_execution=False,
    )
    clock = submitted.engine
    try:
        clock.advance()
        frontier = (*submitted.completion.values(), *submitted.result_ready)
        if any(not event.done for event in frontier):
            raise ModelingError("modeling_resident_execution_unsettled")
        totals: defaultdict[tuple[OccurrenceKey, Literal["read", "write"], str], float] = defaultdict(float)
        for key, op in submitted.occurrences.items():
            die = op.occurrence_key[2]
            template_key = (submitted.replay_replicas[submitted.replay_dies[die]], key[1]) if submitted.replay_dies else key
            source = submitted.events[template_key][2]
            stats = submitted.traffic.get(template_key)
            access_stats = stats.accesses if stats is not None else None
            for stage, count in source.stage_runs():
                for access in stage.hbm_accesses:
                    port = _access_port_name(access)
                    if not port:
                        continue
                    settled = access_stats.get((id(stage), id(access))) if access_stats is not None else None
                    dram = settled.dram_bytes if settled is not None else access.dram_service_bytes * count
                    totals[op.occurrence_key, access.direction, port] += dram
        return {entry: round(amount) for entry, amount in totals.items()}
    finally:
        clock.close()


class _SettledPortDramObserver(Protocol):
    """Receive baseline settled per-(occurrence, direction, port) DRAM totals."""

    def __call__(
        self, settled: Mapping[tuple[OccurrenceKey, Literal["read", "write"], str], int], /,
    ) -> None: ...


def replay_resident_phases(
    plan: PhysicalKernelPlan, phases: tuple[FusedLeafProgram, ...], *,
    settled_ports_observer: Slot[_SettledPortDramObserver] = EMPTY_SLOT,
) -> tuple[int, tuple[RecordedLeaf, ...]]:
    """Run a modeling hypothesis without producing an admitted execution receipt."""
    if settled_ports_observer.present:
        if phases:
            raise ModelingError("modeling_invalid_settled_port_query")
        settled_ports_observer.value(settled_port_dram(plan))
        return 0, ()
    _validate_plan_admission(plan)
    if not phases:
        raise ModelingError("modeling_empty_resident_replay")
    _, lower = _plan_lowering(plan, phases)
    kernels = tuple(op for _, group in plan.kernels_by_rank for op in group)
    submitted = submit_iteration_plan(
        plan, kernels, lower, primitive_table=replay_primitive_table(plan), record_execution=True,
        resident_phases=phases,
    )
    clock = submitted.engine
    try:
        clock.advance()
        frontier = (*submitted.completion.values(), *submitted.result_ready)
        if any(not event.done for event in frontier):
            raise ModelingError("modeling_resident_execution_unsettled")
        leaves: list[RecordedLeaf] = []
        for key, op in submitted.occurrences.items():
            source = submitted.events[key][2]
            stats = submitted.traffic.get(key)
            service = stats.settle(source)[1] if stats is not None else submitted.dram_by_occurrence[key]
            leaves.append(RecordedLeaf(
                _occurrence_source(op, source), service.read_bytes, service.write_bytes,
                _ns(event_time(submitted.events[key][0])), _ns(event_time(submitted.events[key][1])),
            ))
        clock.set_execution_terminals(frontier)
        return clock.execution_trace().span_ns, tuple(leaves)
    finally:
        clock.close()
