# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layout-realized kernel plan and its execution bindings."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Set
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    DispatchEnvelopeSpec,
    FabricTier,
    LinkSemantics,
    ModelingError,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    cached_canonical_sha256,
    canonical_sha256,
    validate_executable_abi,
)
from .bindings import OccurrenceKey as OccurrenceKey
from .conservation import DeadObligationNodeError
from .domain_types import HostDmaRateEntry, SubmissionScheduleSpec
from .feature_plan import CaptureBoundaryPolicy, CaptureSegmentKey, ResolvedFeaturePlan, StepPhase
from .leaf_linkage import CaptureEligibility, StreamOverlapContract, TensorPortContract
from .leaf_program import LeafExecutionProgram, MemoryFootprintDelta, ResourceWorkTerms
from .leaf_specs import LeafKernelSpec
from .logical_graph import ParallelTopology, SpeculativeContract, logical_boundary_sha256
from .memory_ledger import ResidentMemoryLedger
from .op_contracts import PhysicalCaptureDeclaration as PhysicalCaptureDeclaration
from .op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, LogicalOpAttributes
from .op_semantics import OpAlgebraicSemantics
from .total_values import EMPTY_SLOT, Slot
from .window_lag import TerminalLagMode

_CACHE_INPUT_PORT_NAMES = frozenset({"key_cache", "value_cache"})
_REQUIRED_PERSISTENT_PORT_NAMES = _CACHE_INPUT_PORT_NAMES | {"gamma"}
_KEY_PORT_ROLES = frozenset({"k", "key", "out_k", "key_cache", "k_proj", "key_proj"})
_VALUE_PORT_ROLES = frozenset({"v", "value", "out_v", "value_cache", "v_proj", "value_proj"})

ReplayOpKey = tuple[int, str]


@dataclass(frozen=True, slots=True)
class ReplayBurstPenalty:
    """Burst-turnaround byte penalty for one mutually exclusive stride domain."""

    domain: str
    min_stride_bytes: int
    max_stride_bytes: Slot[int]
    penalty_bytes: float
    evidence_id: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "domain": encode(self.domain),
            "evidence_id": encode(self.evidence_id),
            "max_stride_bytes": encode(self.max_stride_bytes),
            "min_stride_bytes": encode(self.min_stride_bytes),
            "penalty_bytes": encode(self.penalty_bytes),
        }


@dataclass(frozen=True, slots=True)
class ReplayPhysicsRecord:
    """DMA granularity, L2 geometry and HBM burst/row-open parameters."""

    sector_bytes: int
    burst_turn_penalty: tuple[ReplayBurstPenalty, ...]
    l2_line_bytes: int
    l2_sector_bytes: int
    hbm_burst_granule_bytes: int
    hbm_scatter_row_open_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "burst_turn_penalty": encode(self.burst_turn_penalty),
            "hbm_burst_granule_bytes": encode(self.hbm_burst_granule_bytes),
            "hbm_scatter_row_open_bytes": encode(self.hbm_scatter_row_open_bytes),
            "l2_line_bytes": encode(self.l2_line_bytes),
            "l2_sector_bytes": encode(self.l2_sector_bytes),
            "sector_bytes": encode(self.sector_bytes),
        }


@dataclass(frozen=True, slots=True)
class ReplayStars:
    """Device STARS hardware descriptor-issue FIFO queue specification."""

    queue_scope: str
    queue_depth: int
    lanes: int
    issue_interval_us: float
    first_issue_us: float
    release_policy: str
    evidence_id: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "evidence_id": encode(self.evidence_id),
            "first_issue_us": encode(self.first_issue_us),
            "issue_interval_us": encode(self.issue_interval_us),
            "lanes": encode(self.lanes),
            "queue_depth": encode(self.queue_depth),
            "queue_scope": encode(self.queue_scope),
            "release_policy": encode(self.release_policy),
        }


@dataclass(frozen=True, slots=True)
class ReplayPrefixIdentity:
    cache_key: str = ""
    generation: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_key": encode(self.cache_key),
            "generation": encode(self.generation),
        }


@dataclass(frozen=True, slots=True)
class ReplaySsmBoundary:
    null_block_id: int
    source_state_idx: tuple[Slot[int], ...] = ()
    final_state_idx: Slot[int] = EMPTY_SLOT
    boundary_state_idx: Slot[int] = EMPTY_SLOT
    boundary_tokens: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "null_block_id": encode(self.null_block_id),
            "source_state_idx": encode(self.source_state_idx),
            "final_state_idx": encode(self.final_state_idx),
            "boundary_state_idx": encode(self.boundary_state_idx),
            "boundary_tokens": encode(self.boundary_tokens),
        }


@dataclass(frozen=True, slots=True)
class ReplayRequestView:
    """Sealed request geometry and request-local state used by physical replay."""

    request_id: str
    q_len: int
    context: int
    samples: bool
    phase: str
    prefix_tokens: int = 0
    priority: int = 0
    padding: bool = False
    semantic_phase: str = ""
    execution_mode: str = ""
    media_encoded: bool = False
    draft_verify: bool = True
    draft_prepare: bool = True
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    # Integer commits sampled or allocated by the acceptance policy.
    draft_advanced_tokens: int = 0
    prompt_tokens: int = 0
    global_q_len: int = 0
    query_ranges: tuple[tuple[int, int], ...] = ()
    #: Physical prefix-pool identity of the request's immutable prefix.
    prefix_identity: ReplayPrefixIdentity = ReplayPrefixIdentity()
    #: Optional outer physical tensor padding lengths for rectangular BSND/BNSD/BSH layouts.
    padded_q_len: int = 0
    padded_seq_len: int = 0
    #: Monotonic per-request recurrent/KV state version, slot & prior publication.
    state_version: int = 0
    state_slot: Slot[int] = EMPTY_SLOT
    state_generation: int = 0
    previous_state_publication: str = ""
    #: Next-step speculative proposal width decoupled from the current verified width.
    next_draft_proposal_tokens: Slot[int] = EMPTY_SLOT
    #: Optional typed Mamba/SSM block table row & boundary descriptor for align-mode RecoverSSM.
    mamba_block_table: tuple[int, ...] = field(default_factory=tuple)
    recover_ssm_boundary: Slot[ReplaySsmBoundary] = EMPTY_SLOT
    draft_acceptance_resolved: bool = False

    @property
    def logical_q_len(self) -> int:
        return 0 if self.padding else self.q_len

    @property
    def verify_query_len(self) -> int:
        """Count target query rows including speculative proposals exactly once."""
        q_len = int(self.q_len or 0)
        if self.padding:
            return q_len
        proposals = int(self.draft_proposal_tokens or 0)
        if self.phase == "decode" and proposals > 0:
            return 1 + proposals
        return q_len + proposals

    @property
    def kv_len(self) -> int:
        if self.padding:
            return 0
        return self.context + (self.global_q_len or self.q_len)

    @property
    def physical_q_len(self) -> int:
        """Outer physical query stride (``padded_q_len`` for BSND/BNSD/BSH, else ``q_len``)."""
        return max(int(self.q_len), int(self.padded_q_len))

    @property
    def physical_kv_len(self) -> int:
        """Outer physical KV stride (``padded_seq_len`` for BSND/BNSD/BSH, else ``kv_len``)."""
        return max(int(self.kv_len), int(self.padded_seq_len))

    @property
    def prefix_cache_key(self) -> str:
        return self.prefix_identity.cache_key

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        payload: JsonObject = {
            "context": encode(self.context),
            "draft_acceptance_resolved": encode(self.draft_acceptance_resolved),
            "draft_accepted_tokens": encode(self.draft_accepted_tokens),
            "draft_advanced_tokens": encode(self.draft_advanced_tokens),
            "draft_prepare": encode(self.draft_prepare),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "draft_verify": encode(self.draft_verify),
            "execution_mode": encode(self.execution_mode),
            "global_q_len": encode(self.global_q_len),
            "mamba_block_table": encode(self.mamba_block_table),
            "media_encoded": encode(self.media_encoded),
            "next_draft_proposal_tokens": encode(self.next_draft_proposal_tokens),
            "padded_q_len": encode(self.padded_q_len),
            "padded_seq_len": encode(self.padded_seq_len),
            "padding": encode(self.padding),
            "phase": encode(self.phase),
            "prefix_identity": encode(self.prefix_identity),
            "prefix_tokens": encode(self.prefix_tokens),
            "previous_state_publication": encode(self.previous_state_publication),
            "priority": encode(self.priority),
            "prompt_tokens": encode(self.prompt_tokens),
            "q_len": encode(self.q_len),
            "query_ranges": encode(self.query_ranges),
            "recover_ssm_boundary": encode(self.recover_ssm_boundary),
            "request_id": encode(self.request_id),
            "samples": encode(self.samples),
            "semantic_phase": encode(self.semantic_phase),
            "state_generation": encode(self.state_generation),
            "state_slot": encode(self.state_slot),
            "state_version": encode(self.state_version),
        }
        return payload


@dataclass(frozen=True, slots=True)
class HcclCommGroup:
    group_id: str
    ranks: tuple[int, ...]
    transport: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"]
    comm_quant_mode: int | Literal["default"] = "default"
    fabric_tier: FabricTier | Literal["infer"] = "infer"
    link_semantics: LinkSemantics = "per_port"
    effective_rank_peak_gbps: float = 0.0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "comm_quant_mode": encode(self.comm_quant_mode),
            "effective_rank_peak_gbps": encode(self.effective_rank_peak_gbps),
            "fabric_tier": encode(self.fabric_tier),
            "group_id": encode(self.group_id),
            "link_semantics": encode(self.link_semantics),
            "ranks": encode(self.ranks),
            "transport": encode(self.transport),
        }


@dataclass(frozen=True, slots=True)
class PhysicalTensorLayout:
    name: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    storage_format: str
    dtype: str
    payload_bytes: int
    physical_bytes: int
    scale_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "logical_shape": encode(self.logical_shape),
            "name": encode(self.name),
            "payload_bytes": encode(self.payload_bytes),
            "physical_bytes": encode(self.physical_bytes),
            "physical_shape": encode(self.physical_shape),
            "scale_bytes": encode(self.scale_bytes),
            "storage_format": encode(self.storage_format),
        }


@dataclass(frozen=True, slots=True)
class PhysicalKernelOp:
    occurrence_key: OccurrenceKey
    source_logical_ids: tuple[str, ...]
    family: str
    abi_binding: ResolvedAbiCapability
    inputs: tuple[PhysicalTensorLayout, ...]
    outputs: tuple[PhysicalTensorLayout, ...]
    spec: LeafKernelSpec
    workspace_bytes: int
    hccl_group: Slot[HcclCommGroup]
    stream_id: int
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    input_ports: tuple[TensorPortContract, ...] = ()
    output_ports: tuple[TensorPortContract, ...] = ()
    stream_overlap: Slot[StreamOverlapContract] = field(default_factory=Slot.empty)
    declared_work: ResourceWorkTerms = field(default_factory=ResourceWorkTerms)
    feature_lineage_ids: tuple[str, ...] = ()
    capture_eligibility: Slot[CaptureEligibility] = field(default_factory=Slot.empty)
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    logical_attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES

    def validate_executable_abi(self) -> ResolvedAbiCapability:
        """Require a concrete ABI before passing this op to typed replay."""
        return validate_executable_abi(self.abi_binding)

    @property
    def kernel_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_binding": encode(self.abi_binding),
            "capture_eligibility": encode(self.capture_eligibility),
            "capture_mode": encode(self.capture_mode),
            "control_deps": encode(self.control_deps),
            "data_deps": encode(self.data_deps),
            "declared_work": encode(self.declared_work),
            "family": encode(self.family),
            "feature_lineage_ids": encode(self.feature_lineage_ids),
            "hccl_group": encode(self.hccl_group),
            "input_ports": encode(self.input_ports),
            "inputs": encode(self.inputs),
            "occurrence_key": encode(self.occurrence_key),
            "output_ports": encode(self.output_ports),
            "outputs": encode(self.outputs),
            "source_logical_ids": encode(self.source_logical_ids),
            "spec": encode(self.spec),
            "stream_id": encode(self.stream_id),
            "stream_overlap": encode(self.stream_overlap),
            "workspace_bytes": encode(self.workspace_bytes),
            "semantics": encode(self.semantics),
            "logical_attrs": encode(self.logical_attrs),
        }


@dataclass(frozen=True, slots=True)
class PhysicalRegionMembership:
    """The evaluated operator occurrences owned by a lowered semantic region."""
    region_id: str
    kind: str
    scope: Literal["target", "draft", "vision", "diffusion"]
    stage: int
    layer: int
    op_ids: tuple[str, ...]
    entry_op_ids: tuple[str, ...] = ()
    exit_op_ids: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "entry_op_ids": encode(self.entry_op_ids),
            "exit_op_ids": encode(self.exit_op_ids),
            "kind": encode(self.kind),
            "layer": encode(self.layer),
            "op_ids": encode(self.op_ids),
            "region_id": encode(self.region_id),
            "scope": encode(self.scope),
            "stage": encode(self.stage),
        }


SemanticRegion = PhysicalRegionMembership


@dataclass(frozen=True, slots=True)
class PersistentBufferSpec:
    buffer_id: str
    role: str
    rank: int
    layout: PhysicalTensorLayout

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "buffer_id": encode(self.buffer_id),
            "layout": encode(self.layout),
            "rank": encode(self.rank),
            "role": encode(self.role),
        }


@dataclass(frozen=True, slots=True)
class PhysicalReplayContext:
    """Logical workload facts needed by replay and the resident-memory ledger."""

    logical_phase: StepPhase
    prompt_tokens: int
    context_tokens: int
    batch_size: int
    parallel: ParallelTopology
    speculative: SpeculativeContract
    checkpoint_quant: ResolvedCheckpointQuant
    logical_op_ids: tuple[ReplayOpKey, ...]
    runner_io: bool = False
    graph_capture_keys: tuple[int, ...] = ()
    graph_capture_mode: str = ""
    role: Literal["colocated", "pd_prefill", "pd_decode"] = "colocated"
    requested_feature_essence: bool = False
    primitive_table_envelope: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch_size": encode(self.batch_size),
            "checkpoint_quant": encode(self.checkpoint_quant),
            "context_tokens": encode(self.context_tokens),
            "graph_capture_keys": encode(self.graph_capture_keys),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "logical_op_ids": encode(self.logical_op_ids),
            "logical_phase": encode(self.logical_phase),
            "parallel": encode(self.parallel),
            "primitive_table_envelope": encode(self.primitive_table_envelope),
            "prompt_tokens": encode(self.prompt_tokens),
            "requested_feature_essence": encode(self.requested_feature_essence),
            "role": encode(self.role),
            "runner_io": encode(self.runner_io),
            "speculative": encode(self.speculative),
        }


@dataclass(frozen=True, slots=True)
class SealedRegionProgram:
    """Ordered leaf phases and their physical handoff and residency costs."""

    phases: tuple[LeafExecutionProgram, ...]
    handoff_ms: float
    phase_handoffs_ms: Slot[tuple[float, ...]] = EMPTY_SLOT
    memory_delta: MemoryFootprintDelta = field(default_factory=MemoryFootprintDelta)

    def __post_init__(self) -> None:
        phase_handoffs = self.phase_handoffs_ms.value_or(())
        if not self.phases or (self.phase_handoffs_ms.present and len(phase_handoffs) != len(self.phases)):
            raise ModelingError("sealed_region_phase_count_mismatch")
        if any(not isfinite(ms) or ms < 0.0 for ms in (self.handoff_ms, *phase_handoffs)):
            raise ModelingError("sealed_region_invalid_handoff")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "phases": encode(self.phases),
            "handoff_ms": encode(self.handoff_ms),
            "phase_handoffs_ms": encode(self.phase_handoffs_ms),
            "memory_delta": encode(self.memory_delta),
        }


@dataclass(frozen=True, slots=True)
class ReplayScopeSpec:
    scope_kind: Literal["single_step", "multi_step_window"] = "single_step"
    window_steps: int = 1
    terminal_lag_mode: TerminalLagMode = TerminalLagMode.READER_EPILOGUE_DRAIN
    step_scope: Literal["model", "body", "subgraph"] = "model"

    def __post_init__(self) -> None:
        if type(self.window_steps) is not int or self.window_steps < 1:
            raise ModelingError("invalid_replay_scope_window_steps")
        if self.scope_kind == "single_step" and self.window_steps != 1:
            raise ModelingError("single_step_replay_scope_requires_one_step")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "scope_kind": encode(self.scope_kind),
            "window_steps": encode(self.window_steps),
            "terminal_lag_mode": encode(self.terminal_lag_mode),
            "step_scope": encode(self.step_scope),
        }


@dataclass(frozen=True, slots=True)
class SealedDiePhysics:
    rank: int
    node: int
    package: int
    service_class: int
    arch_preset: str
    l2_capacity_bytes: int
    memory_access: Slot[ReplayPhysicsRecord]
    stars: Slot[ReplayStars]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rank": encode(self.rank),
            "node": encode(self.node),
            "package": encode(self.package),
            "service_class": encode(self.service_class),
            "arch_preset": encode(self.arch_preset),
            "l2_capacity_bytes": encode(self.l2_capacity_bytes),
            "memory_access": encode(self.memory_access),
            "stars": encode(self.stars),
        }


@dataclass(frozen=True, slots=True)
class SealedPlacementPhysics:
    hardware_env_sha256: str
    die_count: int
    total_hbm_bytes: int
    interconnect_topology_sha256: str
    dies: tuple[SealedDiePhysics, ...] = ()
    stage_ranks: tuple[tuple[tuple[int, int], tuple[int, ...]], ...] = ()
    node_count: int = 0
    host_dma_rates: tuple[HostDmaRateEntry, ...] = ()
    host_dma_paths: tuple[tuple[int, tuple[str, ...], tuple[str, ...]], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "hardware_env_sha256": encode(self.hardware_env_sha256),
            "die_count": encode(self.die_count),
            "total_hbm_bytes": encode(self.total_hbm_bytes),
            "interconnect_topology_sha256": encode(self.interconnect_topology_sha256),
            "dies": encode(self.dies),
            "stage_ranks": encode(self.stage_ranks),
            "node_count": encode(self.node_count),
            "host_dma_rates": encode(self.host_dma_rates),
            "host_dma_paths": encode(self.host_dma_paths),
        }


@dataclass(frozen=True, slots=True)
class SealedRunnerTransfers:
    index_bytes: int
    query_offsets_bytes: int
    logits_offsets_bytes: int
    state_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "index_bytes": encode(self.index_bytes),
            "query_offsets_bytes": encode(self.query_offsets_bytes),
            "logits_offsets_bytes": encode(self.logits_offsets_bytes),
            "state_bytes": encode(self.state_bytes),
        }


@dataclass(frozen=True, slots=True)
class SealedRunnerSchedule:
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
    host_dispatch_policy: str
    stream_concurrency: int
    submission: SubmissionScheduleSpec = SubmissionScheduleSpec()
    runner_io: bool = False
    transfers_by_replica: tuple[tuple[int, SealedRunnerTransfers], ...] = ()
    synchronize_full_replay: bool = False
    synchronize_full_draft_replay: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_mode": encode(self.capture_mode),
            "host_dispatch_policy": encode(self.host_dispatch_policy),
            "stream_concurrency": encode(self.stream_concurrency),
            "submission": encode(self.submission),
            "runner_io": encode(self.runner_io),
            "transfers_by_replica": encode(self.transfers_by_replica),
            "synchronize_full_replay": encode(self.synchronize_full_replay),
            "synchronize_full_draft_replay": encode(self.synchronize_full_draft_replay),
        }


@dataclass(frozen=True, slots=True)
class SealedCapacityState:
    usable_hbm_ratio: float
    kv_pool_blocks: int
    kv_block_bytes: int
    resident_weight_bytes: int
    resident_baseline: Slot[ResidentMemoryLedger] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if not 0.0 < self.usable_hbm_ratio <= 1.0:
            raise ModelingError("invalid_sealed_capacity_usable_hbm_ratio")
        if any(type(value) is not int or value < 0 for value in (
            self.kv_pool_blocks, self.kv_block_bytes, self.resident_weight_bytes,
        )):
            raise ModelingError("invalid_sealed_capacity_nonnegative_integer")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "usable_hbm_ratio": encode(self.usable_hbm_ratio),
            "kv_pool_blocks": encode(self.kv_pool_blocks),
            "kv_block_bytes": encode(self.kv_block_bytes),
            "resident_weight_bytes": encode(self.resident_weight_bytes),
            "resident_baseline": encode(self.resident_baseline),
        }


@dataclass(frozen=True, slots=True)
class SealedPrimitiveSupply:
    primitive_table_sha256: str
    provenance_sha256: str
    matched_band_count: int
    table_envelope: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "primitive_table_sha256": encode(self.primitive_table_sha256),
            "provenance_sha256": encode(self.provenance_sha256),
            "matched_band_count": encode(self.matched_band_count),
            "table_envelope": encode(self.table_envelope),
        }


@dataclass(frozen=True, slots=True, order=True)
class PhysicalPortBinding:
    port_name: str
    producer_op_id: str
    producer_port_name: str
    dtype: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port_name": encode(self.port_name), "producer_op_id": encode(self.producer_op_id),
            "producer_port_name": encode(self.producer_port_name), "dtype": encode(self.dtype),
        }


PhysicalPortBindings = tuple[PhysicalPortBinding, ...]
AdmittedOccurrences = tuple[tuple[int, OccurrenceKey, PhysicalPortBindings], ...]


def executable_port_bindings(
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...],
) -> AdmittedOccurrences:
    return tuple(
        (rank, op.occurrence_key, tuple(sorted(
            PhysicalPortBinding(port.port_name, port.producer_op_id, port.producer_port_name, port.dtype)
            for port in op.input_ports
        )))
        for rank, kernels in kernels_by_rank for op in kernels
    )


@dataclass(frozen=True, slots=True)
class SealedExecutionEnvelope:
    replay_scope: ReplayScopeSpec
    placement_physics: SealedPlacementPhysics
    runner_schedule: SealedRunnerSchedule
    capacity_state: SealedCapacityState
    primitive_supply: SealedPrimitiveSupply
    implementation_manifest_sha256: str
    logical_admission_sha256: str = ""
    admitted_occurrences: AdmittedOccurrences = ()
    logical_roots: tuple[ReplayOpKey, ...] = ()
    logical_graph_payload_sha256: str = ""

    def with_port_bindings(self, graph_sha256: str, occurrences: AdmittedOccurrences) -> SealedExecutionEnvelope:
        return replace(self, admitted_occurrences=occurrences,
                       logical_admission_sha256=canonical_sha256((graph_sha256, self.logical_roots, occurrences)))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replay_scope": encode(self.replay_scope),
            "placement_physics": encode(self.placement_physics),
            "runner_schedule": encode(self.runner_schedule),
            "capacity_state": encode(self.capacity_state),
            "primitive_supply": encode(self.primitive_supply),
            "implementation_manifest_sha256": encode(self.implementation_manifest_sha256),
            "logical_admission_sha256": encode(self.logical_admission_sha256),
            "admitted_occurrences": encode(self.admitted_occurrences),
            "logical_roots": encode(self.logical_roots),
            "logical_graph_payload_sha256": encode(self.logical_graph_payload_sha256),
        }


def _validate_cache_port_role(kernel: PhysicalKernelOp, port: TensorPortContract) -> None:
    if kernel.family != "cache_store" or port.port_name not in _CACHE_INPUT_PORT_NAMES | {"key", "value"}:
        return
    opposite = _VALUE_PORT_ROLES if port.port_name in {"key", "key_cache"} else _KEY_PORT_ROLES
    producer_role = port.producer_op_id.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    if port.producer_port_name in opposite or producer_role in opposite:
        raise ModelingError(f"cache_port_role_mismatch:{kernel.occurrence_key}:{port.port_name}")


def _validate_live_occurrences(
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...], logical_roots: tuple[ReplayOpKey, ...],
) -> None:
    by_key = {kernel.occurrence_key: kernel for _, kernels in kernels_by_rank for kernel in kernels}
    by_id: dict[ReplayOpKey, list[OccurrenceKey]] = defaultdict(list)
    for key in by_key:
        by_id[key[0], key[-1]].append(key)
    parents: dict[OccurrenceKey, set[OccurrenceKey]] = {}
    for key, kernel in by_key.items():
        replica, stage, rank, _ = key
        lineage = {parent for port in kernel.input_ports
                   if (parent := (replica, stage, rank, port.producer_op_id)) in by_key}
        for dep in (*kernel.data_deps, *kernel.control_deps):
            local = replica, stage, rank, dep
            lineage.update((local,) if local in by_key else by_id.get((replica, dep), ()))
        parents[key] = lineage
    roots = set(logical_roots)
    pending = [key for key, kernel in by_key.items() if (key[0], key[-1]) in roots or any(
        (key[0], source) in roots and (key[0], source) not in by_id for source in kernel.source_logical_ids
    ) or (kernel.family == "aicpu_comm" and key[-1].endswith(".aicpu_comm")
          and (key[0], key[-1].removesuffix(".aicpu_comm")) in by_id)]
    live: set[OccurrenceKey] = set()
    while pending:
        key = pending.pop()
        if key not in live:
            live.add(key)
            pending.extend(parents[key] - live)
    if dead := by_key.keys() - live:
        raise DeadObligationNodeError(f"dead_physical_obligation_nodes:{sorted(dead)}")


@dataclass(frozen=True, slots=True)
class PhysicalKernelPlan:
    logical_graph_sha256: str
    hardware_env: ResolvedHardwareEnv
    stack_id: str
    rewrite_plan_digest: str
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]
    semantic_regions: tuple[PhysicalRegionMembership, ...]
    persistent_buffers: tuple[PersistentBufferSpec, ...]
    feature_plan: Slot[ResolvedFeaturePlan] = field(default_factory=Slot.empty)
    resolved_deployment_sha256: str = ""
    resolved_scheduling: Slot[tuple[Slot[DispatchEnvelopeSpec], CaptureBoundaryPolicy]] = field(
        default_factory=Slot.empty
    )
    abi_snapshot_digest: str = ""
    workload_binding_sha256: str = ""
    memory_bindings_sha256: str = ""
    sparse_span_digest: str = ""
    capture_segments: tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...] = ()
    requests_by_replica: tuple[tuple[int, tuple[ReplayRequestView, ...]], ...] = ()
    capture_declarations: tuple[tuple[ReplayOpKey, PhysicalCaptureDeclaration], ...] = ()
    directed_wire_cuts_us: tuple[tuple[ReplayOpKey, float], ...] = ()
    replay_context: Slot[PhysicalReplayContext] = field(default_factory=Slot.empty)
    sealed_leaf_programs: tuple[tuple[OccurrenceKey, LeafExecutionProgram], ...] = ()
    sealed_region_programs: tuple[tuple[OccurrenceKey, SealedRegionProgram], ...] = ()
    execution_envelope: Slot[SealedExecutionEnvelope] = field(default_factory=Slot.empty)
    schema_version: Literal["sim.physical_plan/1"] = field(init=False, default="sim.physical_plan/1")

    @property
    def request_views(self) -> Mapping[int, tuple[ReplayRequestView, ...]]:
        return dict(self.requests_by_replica)

    def validate_executable_abis(self) -> None:
        """Enforce PortsClosed, INV-CONSERVATION-PHANTOM and INV-LEDGER-PORT-BIJECTION."""
        if not self.kernels_by_rank:
            return
        if not self.execution_envelope.present:
            raise ModelingError("physical_plan_missing_admission_witness")
        envelope = self.execution_envelope.value
        if not (self.logical_graph_sha256 and envelope.logical_admission_sha256 and envelope.admitted_occurrences):
            raise ModelingError("physical_plan_missing_admission_witness")
        if envelope.logical_admission_sha256 != canonical_sha256((
            self.logical_graph_sha256, envelope.logical_roots, envelope.admitted_occurrences,
        )):
            raise ModelingError("physical_plan_invalid_admission_digest")
        if not envelope.logical_graph_payload_sha256 or self.logical_graph_sha256 != logical_boundary_sha256(
            envelope.logical_graph_payload_sha256, envelope.logical_roots,
        ):
            raise ModelingError("physical_plan_invalid_logical_root_commitment")
        if self.sealed_leaf_programs or self.sealed_region_programs:
            occurrences = {kernel.occurrence_key for _, kernels in self.kernels_by_rank for kernel in kernels}
            sealed_keys = (*(key for key, _ in self.sealed_leaf_programs),
                           *(key for key, _ in self.sealed_region_programs))
            if len(sealed_keys) != len(set(sealed_keys)) or not occurrences.issuperset(sealed_keys):
                raise ModelingError("physical_plan_invalid_sealed_occurrences")
        buffers_by_rank: dict[int, dict[str, PersistentBufferSpec]] = defaultdict(dict)
        for buffer in self.persistent_buffers:
            buffers_by_rank[buffer.rank][buffer.buffer_id] = buffer
        seen_ranks: set[int] = set()
        validated_abis: set[int] = set()
        for rank, kernels in self.kernels_by_rank:
            buffers = buffers_by_rank[rank]
            kernels_by_op_id = {op.occurrence_key[-1]: op for op in kernels}
            if rank in seen_ranks or len(kernels_by_op_id) != len(kernels):
                raise ModelingError(f"duplicate_physical_occurrence:{rank}")
            seen_ranks.add(rank)
            valid_producers = kernels_by_op_id.keys() | buffers.keys()
            output_ports_by_op_id = {
                op_id: {port.port_name: port for port in op.output_ports}
                for op_id, op in kernels_by_op_id.items()
            }
            buffer_prefix = f"r{rank}:"
            for kernel in kernels:
                identity = id(kernel.abi_binding)
                if identity not in validated_abis:
                    kernel.validate_executable_abi()
                    validated_abis.add(identity)
                if kernel.occurrence_key[2] != rank or len(output_ports_by_op_id[kernel.occurrence_key[-1]]) != len(kernel.output_ports):
                    raise ModelingError(f"invalid_physical_occurrence_ports:{kernel.occurrence_key}")
                for port in kernel.input_ports:
                    producer = port.producer_op_id
                    producers: Set[str] = valid_producers
                    _validate_cache_port_role(kernel, port)
                    # Matrix weights can be implicit ABI operands. Embedding weights own buffers.
                    bound_weight = port.port_name == "weight" and (
                        kernel.family == "embedding" or producer.startswith(buffer_prefix)
                    )
                    if bound_weight or port.port_name in _REQUIRED_PERSISTENT_PORT_NAMES:
                        if not producer:
                            raise ModelingError(
                                f"missing_persistent_input_port_producer:{rank}:{kernel.occurrence_key[-1]}:"
                                f"{port.port_name}"
                            )
                        # A normalization gamma can also come from a gamma-shift kernel.
                        if (bound_weight or port.port_name in _CACHE_INPUT_PORT_NAMES
                                or producer.startswith(buffer_prefix)):
                            producers = buffers.keys()
                    if producer and producer not in producers:
                        raise ModelingError(
                            f"dangling_input_port_producer:{rank}:{kernel.occurrence_key[-1]}:"
                            f"{port.port_name}:{producer}"
                        )
                    if producer in buffers and producer not in kernels_by_op_id:
                        if buffers[producer].layout.dtype != port.dtype:
                            raise ModelingError(f"buffer_port_dtype_mismatch:{producer}:{port.port_name}")
                        continue
                    if not producer:
                        continue
                    out_ports = output_ports_by_op_id[producer]
                    context = f"{rank}:{kernel.occurrence_key[-1]}:{port.port_name}:{producer}"
                    if port.producer_port_name:
                        if port.producer_port_name not in out_ports:
                            raise ModelingError(
                                f"dangling_input_port_producer_port:{context}.{port.producer_port_name}"
                            )
                        output = out_ports[port.producer_port_name]
                        if output.dtype != port.dtype:
                            raise ModelingError(
                                f"input_port_dtype_mismatch:{context}.{port.producer_port_name}:"
                                f"{output.dtype}!={port.dtype}"
                            )
                    else:
                        raise ModelingError(f"missing_input_port_producer_port_name:{context}")

        _validate_live_occurrences(self.kernels_by_rank, envelope.logical_roots)
        if executable_port_bindings(self.kernels_by_rank) != envelope.admitted_occurrences:
            raise ModelingError("physical_port_binding_bijection_mismatch")

    @property
    def physical_plan_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = {
            "abi_snapshot_digest": encode(self.abi_snapshot_digest),
            "capture_declarations": encode(self.capture_declarations),
            "directed_wire_cuts_us": encode(self.directed_wire_cuts_us),
            "execution_envelope": encode(self.execution_envelope),
            "feature_plan": encode(self.feature_plan),
            "hardware_env": encode(self.hardware_env),
            "kernels_by_rank": encode(self.kernels_by_rank),
            "logical_graph_sha256": encode(self.logical_graph_sha256),
            "memory_bindings_sha256": encode(self.memory_bindings_sha256),
            "persistent_buffers": encode(self.persistent_buffers),
            "replay_context": encode(self.replay_context),
            "requests_by_replica": encode(self.requests_by_replica),
            "resolved_deployment_sha256": encode(self.resolved_deployment_sha256),
            "resolved_scheduling": encode(self.resolved_scheduling),
            "rewrite_plan_digest": encode(self.rewrite_plan_digest),
            "schema_version": encode(self.schema_version),
            "semantic_regions": encode(self.semantic_regions),
            "sparse_span_digest": encode(self.sparse_span_digest),
            "stack_id": encode(self.stack_id),
            "workload_binding_sha256": encode(self.workload_binding_sha256),
            "capture_segments": encode(self.capture_segments),
            "sealed_leaf_programs": encode(self.sealed_leaf_programs),
            "sealed_region_programs": encode(self.sealed_region_programs),
        }
        return fields
