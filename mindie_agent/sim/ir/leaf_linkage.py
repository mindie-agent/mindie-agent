# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed cross-leaf coupling contracts shared by PhysicalKernelOp and LeafExecutionProgram."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import gcd, isfinite
from typing import Literal, get_args

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir.bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    OccurrenceKey,
    _require_dtype_code,
    _require_optional_dtype_code,
)
from mindie_agent.sim.ir.total_values import JsonObject

from .op_enums import CollectiveKind, CommStage, KernelFamily
from .total_values import Slot

# ---------------------------------------------------------------------------
# 1. TensorPortContract — Layout + Quant Scale Producer-Consumer Linkage
# ---------------------------------------------------------------------------

StorageFormat = Literal[
    "ND",
    "NZ",
    "FRACTAL_NZ",
    "FRACTAL_NZ_C0_32",
    "INT4PACK",
    "BNSD",
    "BSND",
    "TND",
    "PA_BSND",
    "PA_BBND",
    "PA_BNBD",
    "PA_NZ",
    "PACKED_LATENT",
    "TURBOQUANT_V4",
    "TURBOQUANT_SFA",
    "C8_MXFP",
    "MXFP8",
    "MXFP4",
    "N2TGD",
]
STORAGE_FORMATS: tuple[StorageFormat, ...] = get_args(StorageFormat)

ScalePlaneKind = Literal[
    "none",
    "e8m0_block1x32",     # MXFP8 / MXFP4 block-32 E8M0 microscaling
    "per_token_fp32",     # Dynamic per-token INT8 / FP8 / C8 scale
    "per_channel_fp32",   # Static / weight per-channel scale
    "per_group_fp16",     # Group-wise W4A8 / W4A16 scale (e.g. group=128)
    "per_head_fp32",      # Attention / QFA / TurboQuant per-head or per-page scale
    "dual_packed_scale",  # V4.1 MQSMLA / C8+MXFP dual scale plane
]


@dataclass(frozen=True, slots=True)
class ScalePlane:
    kind: ScalePlaneKind
    dtype: DTypeCode | Literal[""]
    packing: str
    shape: tuple[int, ...]
    byte_count: int
    group_size: int
    bound_port: str = ""
    expert_banks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_optional_dtype_code(self.dtype, "scale_plane_dtype")
        if min(self.byte_count, self.group_size, *self.shape, 0) < 0:
            raise ValueError("invalid_scale_plane_geometry")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "byte_count": encode(self.byte_count),
            "bound_port": encode(self.bound_port),
            "dtype": encode(self.dtype),
            "expert_banks": encode(self.expert_banks),
            "group_size": encode(self.group_size),
            "kind": encode(self.kind),
            "packing": encode(self.packing),
            "shape": encode(self.shape),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.byte_count), wire(self.bound_port), wire(self.dtype), wire(self.expert_banks),
            wire(self.group_size), wire(self.kind), wire(self.packing), wire(self.shape),
        )


@dataclass(frozen=True, slots=True)
class DirectedCell:
    source: int
    destination: int
    phase: CommStage
    payload_bytes: int
    protocol_bytes: int
    frames: int

    def __post_init__(self) -> None:
        if not self.phase or min(self.source, self.destination, self.payload_bytes,
                                 self.protocol_bytes, self.frames) < 0:
            raise ValueError("invalid_directed_cell")


@dataclass(frozen=True, slots=True)
class CommIntent:
    collective_kind: CollectiveKind | Literal["all_to_all"]
    group_axis: MeshAxisName
    transport_axis: MeshAxisName
    ranks: tuple[int, ...]
    source_stage: int
    payload_dtype: DTypeCode
    directed_cells: tuple[DirectedCell, ...] = ()

    def __post_init__(self) -> None:
        _require_dtype_code(self.payload_dtype, "comm_intent_payload_dtype")
        members = frozenset(self.ranks)
        if (not self.collective_kind or not members
                or len(members) != len(self.ranks) or min(members) < 0 or self.source_stage < 0):
            raise ValueError("invalid_comm_intent")
        if any(cell.source not in members or cell.destination not in members for cell in self.directed_cells):
            raise ValueError("comm_intent_cell_outside_group")


_NO_SCALE = ScalePlane("none", "", "", (), 0, 0)


@dataclass(frozen=True, slots=True)
class TensorPortContract:
    """Lossless producer->consumer tensor layout, quantization & scale-plane contract.

    Links AddRMSNormQuant -> GEMM/MC2, MLAProlog -> PagedMLA/MQSMLA/SFA, and
    NZ <-> ND boundaries without silent double-quant or dropped scale bytes.
    """

    port_name: str
    storage_format: StorageFormat
    dtype: DTypeCode
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    payload_bytes: int
    physical_bytes: int
    scales: ScalePlane = _NO_SCALE
    producer_op_id: str = ""
    producer_port_name: str = ""
    quant_already_materialized: bool = False
    onchip_ub_resident: bool = False
    producer_kind: Literal["op", "persistent_buffer", "external_boundary", "transdata"] = "op"
    producer_rank: int = -1

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "tensor_port_contract_dtype")
        if self.producer_kind not in {"op", "persistent_buffer", "external_boundary", "transdata"}:
            raise ValueError(f"tensor_port_contract_invalid_producer_kind:{self.producer_kind}")

    @property
    def scale_plane(self) -> ScalePlaneKind:
        return self.scales.kind

    @property
    def scale_dtype(self) -> DTypeCode | Literal[""]:
        return self.scales.dtype

    @property
    def scale_shape(self) -> tuple[int, ...]:
        return self.scales.shape

    @property
    def scale_bytes(self) -> int:
        return self.scales.byte_count

    @property
    def scale_group_size(self) -> int:
        return self.scales.group_size

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "logical_shape": encode(self.logical_shape),
            "onchip_ub_resident": encode(self.onchip_ub_resident),
            "payload_bytes": encode(self.payload_bytes),
            "physical_bytes": encode(self.physical_bytes),
            "physical_shape": encode(self.physical_shape),
            "port_name": encode(self.port_name),
            "producer_kind": encode(self.producer_kind),
            "producer_op_id": encode(self.producer_op_id),
            "producer_port_name": encode(self.producer_port_name),
            "producer_rank": encode(self.producer_rank),
            "quant_already_materialized": encode(self.quant_already_materialized),
            "scales": encode(self.scales),
            "storage_format": encode(self.storage_format),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.dtype), wire(self.logical_shape), wire(self.onchip_ub_resident),
            wire(self.payload_bytes), wire(self.physical_bytes), wire(self.physical_shape),
            wire(self.port_name), wire(self.producer_kind), wire(self.producer_op_id),
            wire(self.producer_port_name), wire(self.producer_rank),
            wire(self.quant_already_materialized), wire(self.scales), wire(self.storage_format),
        )


def bind_persistent_buffer(port: TensorPortContract, rank: int, buffer_id: str) -> TensorPortContract:
    """Bind a tensor port to a rank-local persistent buffer without op-id string parsing."""
    return replace(port, producer_op_id=buffer_id, producer_kind="persistent_buffer", producer_rank=rank)


def bind_external_boundary(port: TensorPortContract) -> TensorPortContract:
    """Mark a tensor port as fed by an external step/body boundary."""
    return replace(port, producer_op_id="", producer_kind="external_boundary", producer_rank=-1)


def bind_op_producer(
    port: TensorPortContract,
    producer_op_id: str,
    producer_port_name: str,
    *,
    transdata: bool = False,
) -> TensorPortContract:
    """Bind a tensor port to an upstream kernel or layout-conversion producer."""
    return replace(
        port,
        producer_op_id=producer_op_id,
        producer_port_name=producer_port_name,
        producer_kind="transdata" if transdata else "op",
        producer_rank=-1,
    )


# ---------------------------------------------------------------------------
# 2. SpeculativeStepContract — Verify (1+K) -> Commit/Rollback -> Draft Linkage
# ---------------------------------------------------------------------------

SpeculativeMethod = Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"]
SpeculativeRole = Literal[
    "none", "target_verify", "cache_commit", "draft_step", "rejection_sample"
]


@dataclass(frozen=True, slots=True)
class SpeculativeStepContract:
    """Couples TargetVerify (1+K, e.g. GDN q=8 vs q=9 / KDA RecoverSSM) ->
    CacheCommit (transient slots, exact 3->2 / 7->4 accepted_tokens_expected,
    rollback slots, mrv2_aligned_ssm_copy) -> DraftProgram (draft0 sync +
    serial NextN / block DFlash / DSpark / EAGLE3 / NGram).
    """

    method: SpeculativeMethod
    step_role: SpeculativeRole
    num_speculative_tokens: int
    verify_width: int
    accepted_tokens_expected: float | Fraction
    transient_slots_per_req: int
    rollback_slots_expected: float | Fraction
    draft_step_index: int = 0
    draft_step_count: int = 0
    draft_query_tokens: int = 1
    draft_is_block_parallel: bool = False
    mrv2_aligned_ssm_copy: bool = False
    recover_ssm_enabled: bool = False
    ssm_state_base_version: int = 0
    ssm_state_published_version: int = 0
    kv_lookahead_slots: int = 0
    ngram_history_tokens: int = 0
    rejection_sampler_mode: Literal["none", "standard", "mrv2_fused"] = "none"
    next_draft_proposal_tokens: int = 0

    @property
    def committed_tokens_expected(self) -> float | Fraction:
        return self.accepted_tokens_expected

    @property
    def accepted_draft_tokens_expected(self) -> float | Fraction:
        return max(0, self.committed_tokens_expected - 1)

    def __post_init__(self) -> None:
        if not 0 <= self.next_draft_proposal_tokens <= self.num_speculative_tokens:
            raise ValueError("spec_next_draft_proposal_out_of_bounds")
        if self.num_speculative_tokens < 0:
            raise ValueError("spec_num_tokens_negative")
        if self.verify_width != 1 + self.num_speculative_tokens:
            raise ValueError(
                f"spec_verify_width_mismatch:{self.verify_width}!={1 + self.num_speculative_tokens}"
            )
        if not 0.0 <= self.accepted_tokens_expected <= self.verify_width + 1e-9:
            raise ValueError("spec_accepted_tokens_out_of_bounds")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accepted_tokens_expected": encode(self.accepted_tokens_expected),
            "draft_is_block_parallel": encode(self.draft_is_block_parallel),
            "draft_query_tokens": encode(self.draft_query_tokens),
            "draft_step_count": encode(self.draft_step_count),
            "draft_step_index": encode(self.draft_step_index),
            "kv_lookahead_slots": encode(self.kv_lookahead_slots),
            "method": encode(self.method),
            "mrv2_aligned_ssm_copy": encode(self.mrv2_aligned_ssm_copy),
            "next_draft_proposal_tokens": encode(self.next_draft_proposal_tokens),
            "ngram_history_tokens": encode(self.ngram_history_tokens),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "recover_ssm_enabled": encode(self.recover_ssm_enabled),
            "rejection_sampler_mode": encode(self.rejection_sampler_mode),
            "rollback_slots_expected": encode(self.rollback_slots_expected),
            "ssm_state_base_version": encode(self.ssm_state_base_version),
            "ssm_state_published_version": encode(self.ssm_state_published_version),
            "step_role": encode(self.step_role),
            "transient_slots_per_req": encode(self.transient_slots_per_req),
            "verify_width": encode(self.verify_width),
        }


# ---------------------------------------------------------------------------
# 3. RoutingRealizationContract — MoE End-to-End Conservation Linkage
#    Structurally locks PURE-004 (EP divisibility) and PURE-010 (draft/MTP
#    token_shards + verify_width 1+K decoupling from SP-only target bindings).
#    Physics note (PURE-005 dropped as real small-batch HBM physics): models
#    BOTH active_experts_per_rank (cold weight-read HBM drops legitimately when
#    skewed at B < E) AND straggler max_rank_received_tokens (saturated B >= E).
# ---------------------------------------------------------------------------

RoutingPolicyKind = Literal["balanced", "source_force_eplb", "skewed"]
RoutingAllocationBasis = Literal[
    "",
    "source_force_eplb_cursor",
    "continuous_balanced_cursor",
    "grouped_balanced_cursor",
    "explicit_token_routes",
    "probabilistic_ep_estimate",
    "uniform_balanced",
]
RoutingRealizationMode = Literal["exact_routing", "probabilistic_estimate"]
RoutingApplicabilityScope = Literal[
    "",
    "exact_token_expert_ledger",
    "balanced_expert_ledger",
    "force_eplb_source_ledger",
    "probabilistic_straggler_ep_bound",
    "probabilistic_mc2_decode",
    "synthetic_uniform_test",
]


@dataclass(frozen=True, slots=True)
class TokenRouteWitness:
    """One ordered send slot and its receiving handle, including collisions."""

    source_rank: int
    token_index: int
    choice_index: int
    destination_rank: int
    destination_slot: int
    handle: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "choice_index": encode(self.choice_index),
            "destination_rank": encode(self.destination_rank),
            "destination_slot": encode(self.destination_slot),
            "handle": encode(self.handle),
            "source_rank": encode(self.source_rank),
            "token_index": encode(self.token_index),
        }


@dataclass(frozen=True, slots=True)
class UrmaQueueEntry:
    """One peer submission with its payload and queue reservation geometry."""

    peer_rank: int
    sq_id: int
    wqebb_offset: int
    wqebb_count: int
    reserved_wqebbs: int
    cq_id: int
    payload_bytes: int
    transport: Literal["URMA", "UBMEM"] = "URMA"

    def __post_init__(self) -> None:
        if not 0 < self.wqebb_count <= self.reserved_wqebbs:
            raise ValueError("urma_wqebb_reservation_invalid")
        if min(self.peer_rank, self.sq_id, self.wqebb_offset, self.cq_id, self.payload_bytes) < 0:
            raise ValueError("urma_queue_entry_invalid")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cq_id": encode(self.cq_id),
            "payload_bytes": encode(self.payload_bytes),
            "peer_rank": encode(self.peer_rank),
            "reserved_wqebbs": encode(self.reserved_wqebbs),
            "sq_id": encode(self.sq_id),
            "transport": encode(self.transport),
            "wqebb_count": encode(self.wqebb_count),
            "wqebb_offset": encode(self.wqebb_offset),
        }


@dataclass(frozen=True, slots=True)
class UrmaQueueTrace:
    submissions: tuple[UrmaQueueEntry, ...]
    completion_drains: tuple[tuple[int, int], ...] = ()  # (CQ id, completion count)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "completion_drains": encode(self.completion_drains),
            "submissions": encode(self.submissions),
        }


def uniform_incoming_rows(assignments: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """Rows each source sends to this destination under the cyclic EP split."""
    peers = len(assignments)
    if not 0 <= rank < peers:
        raise ValueError("routing_uniform_rank_required")
    return tuple(count // peers + ((rank - src) % peers < count % peers)
                 for src, count in enumerate(assignments))


@dataclass(frozen=True, slots=True)
class RoutingRealizationContract:
    """Shared MoE token/slot conservation contract across Router -> InitRouting ->
    Dispatch (MC2/AllToAllV/DeepEP/AllGather) -> GroupedGEMM -> Combine.
    """

    contract_id: str
    routing_policy: RoutingPolicyKind
    ep_world_size: int
    num_logical_experts: int
    num_physical_experts: int
    redundant_slots: int
    top_k: int
    global_routed_tokens: int
    local_input_tokens: int
    local_received_tokens: int
    per_expert_token_counts: tuple[int, ...]
    active_experts_per_rank: int
    mean_rank_received_tokens: float
    max_rank_received_tokens: int
    straggler_skew_ratio: float
    straggler_rank_token_counts: tuple[int, ...] = ()
    dispatch_capacity_rows: int = 0
    drop_pad_mode: Literal["dropless", "drop_pad"] = "dropless"
    routing_sp_enabled: bool = False
    token_shards: int = 1
    is_draft_layer: bool = False
    verify_width: int = 1
    speculative: Slot[SpeculativeStepContract] = field(default_factory=Slot.empty)
    ordered_routes: tuple[TokenRouteWitness, ...] = ()
    valid_tokens: int = 0  # Global source tokens before top-k fan-out.
    uniform_source_assignments: tuple[int, ...] = ()
    peer_assignment_rows: tuple[tuple[int, ...], ...] = ()
    deduplicated_peer_rows: tuple[tuple[int, ...], ...] = ()
    deduplicated_combine_reductions: tuple[int, ...] = ()
    source_valid_tokens: tuple[int, ...] = ()
    source_allocated_tokens: tuple[int, ...] = ()
    allocation_basis: RoutingAllocationBasis = ""
    valid_slots: int = 0
    source_valid_slots: tuple[int, ...] = ()
    capacity_slots: int = 0
    source_allocated_slots: tuple[int, ...] = ()
    padded_transport_slots: int = 0
    duplicate_send_slots: int = 0
    dropped_routed_tokens: int = 0
    realization_mode: RoutingRealizationMode = "exact_routing"
    applicability_scope: RoutingApplicabilityScope = ""

    def __post_init__(self) -> None:
        assignments = self.uniform_source_assignments
        if assignments and (len(assignments) != self.ep_world_size or self.top_k < 1
                            or any(type(count) is not int or count < 0 for count in assignments)
                            or sum(assignments) != self.global_routed_tokens):
            raise ValueError("routing_uniform_source_assignments_invalid")
        if self.peer_assignment_rows:
            if (
                len(self.peer_assignment_rows) != self.ep_world_size
                or any(
                    len(row) != self.ep_world_size or any(type(v) is not int or v < 0 for v in row)
                    for row in self.peer_assignment_rows
                )
            ):
                raise ValueError("routing_peer_assignment_rows_invalid")
            row_sums = tuple(sum(row) for row in self.peer_assignment_rows)
            col_sums = tuple(
                sum(row[dst] for row in self.peer_assignment_rows)
                for dst in range(self.ep_world_size)
            )
            if sum(row_sums) != self.global_routed_tokens:
                raise ValueError("routing_peer_assignment_total_mismatch")
            if assignments and row_sums != assignments:
                raise ValueError("routing_peer_assignment_source_mismatch")
            if col_sums and (max(col_sums) != self.max_rank_received_tokens or self.local_received_tokens not in col_sums):
                raise ValueError("routing_peer_assignment_destination_mismatch")
        if self.deduplicated_peer_rows:
            if (
                len(self.deduplicated_peer_rows) != self.ep_world_size
                or any(
                    len(row) != self.ep_world_size or any(type(v) is not int or v < 0 for v in row)
                    for row in self.deduplicated_peer_rows
                )
            ):
                raise ValueError("routing_deduplicated_peer_rows_invalid")
            if self.peer_assignment_rows and any(
                self.deduplicated_peer_rows[src][dst] > self.peer_assignment_rows[src][dst]
                for src in range(self.ep_world_size)
                for dst in range(self.ep_world_size)
            ):
                raise ValueError("routing_deduplicated_exceeds_slot_assignments")
        if self.deduplicated_combine_reductions and (
            len(self.deduplicated_combine_reductions) != self.ep_world_size
            or any(type(v) is not int or v < 0 for v in self.deduplicated_combine_reductions)
        ):
            raise ValueError("routing_deduplicated_combine_reductions_invalid")
        if self.source_valid_tokens and (
            len(self.source_valid_tokens) != self.ep_world_size
            or any(type(v) is not int or v < 0 for v in self.source_valid_tokens)
            or sum(self.source_valid_tokens) != self.valid_tokens
        ):
            raise ValueError("routing_source_valid_tokens_invalid")
        if self.source_allocated_tokens and (
            len(self.source_allocated_tokens) != self.ep_world_size
            or any(type(v) is not int or v < 0 for v in self.source_allocated_tokens)
            or (
                self.source_valid_tokens
                and any(
                    v > a for v, a in zip(self.source_valid_tokens, self.source_allocated_tokens, strict=True)
                )
            )
        ):
            raise ValueError("routing_source_allocated_tokens_invalid")
        if any(not 0 <= route.source_rank < self.ep_world_size
               or not 0 <= route.destination_rank < self.ep_world_size
               or not 0 <= route.choice_index < self.top_k
               or min(route.token_index, route.destination_slot, route.handle) < 0
               for route in self.ordered_routes):
            raise ValueError("routing_ordered_witness_out_of_bounds")
        # PURE-004: Fail closed on non-divisible EP expert partitioning.
        if self.ep_world_size < 1 or self.num_logical_experts < 1:
            raise ValueError("routing_invalid_ep_or_experts")
        if self.num_physical_experts != self.num_logical_experts + self.redundant_slots:
            raise ValueError("routing_physical_experts_mismatch")
        if self.ep_world_size > 1 and self.num_physical_experts % self.ep_world_size != 0:
            raise ValueError(
                f"experts_not_divisible_by_ep:{self.num_physical_experts}%{self.ep_world_size}"
            )
        local_experts = self.num_physical_experts // self.ep_world_size
        if len(self.per_expert_token_counts) != local_experts:
            raise ValueError(
                f"routing_local_expert_len_mismatch:{len(self.per_expert_token_counts)}!={local_experts}"
            )
        if sum(self.per_expert_token_counts) != self.local_received_tokens:
            raise ValueError("routing_local_token_conservation_violated")
        if self.active_experts_per_rank != sum(1 for c in self.per_expert_token_counts if c > 0):
            raise ValueError("routing_active_experts_mismatch")
        # Mathematical identity (max >= mean; NOT a wall-clock monotonicity claim at B < E,
        # where fewer active_experts_per_rank legitimately reduces cold HBM weight traffic!).
        if not isfinite(self.straggler_skew_ratio) or self.straggler_skew_ratio < 1.0 - 1e-9:
            raise ValueError(f"routing_straggler_skew_below_one:{self.straggler_skew_ratio}")
        if self.max_rank_received_tokens < self.local_received_tokens:
            raise ValueError("routing_max_rank_below_local_received")
        if self.max_rank_received_tokens + 1e-6 < self.mean_rank_received_tokens:
            raise ValueError("routing_max_rank_below_mean")
        if self.straggler_rank_token_counts:
            if len(self.straggler_rank_token_counts) != local_experts:
                raise ValueError("routing_straggler_expert_len_mismatch")
            if sum(self.straggler_rank_token_counts) != self.max_rank_received_tokens:
                raise ValueError("routing_straggler_token_conservation_violated")
        # PURE-010: Draft/MTP layers (token_shards=1) carry explicit routing_sp_enabled &
        # verify_width so they never inherit SP-only target bindings (vllm_ascend_sp_mc2).
        if self.token_shards < 1:
            raise ValueError(f"routing_token_shards_invalid:{self.token_shards}")
        if self.speculative.present and self.verify_width != self.speculative.value.verify_width:
            raise ValueError(
                f"routing_spec_verify_width_mismatch:{self.verify_width}!={self.speculative.value.verify_width}"
            )
        self._validate_five_way_ledger()

    def _validate_five_way_ledger(self) -> None:
        """Enforce non-conflated five-way slot accounting, global valid-slot conservation, and explicit mode."""
        for name, value in (
            ("valid_slots", self.valid_slots),
            ("capacity_slots", self.capacity_slots),
            ("padded_transport_slots", self.padded_transport_slots),
            ("duplicate_send_slots", self.duplicate_send_slots),
            ("dropped_routed_tokens", self.dropped_routed_tokens),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"routing_{name}_invalid:{value}")
        for name, vec in (
            ("source_valid_slots", self.source_valid_slots),
            ("source_allocated_slots", self.source_allocated_slots),
        ):
            if vec and (len(vec) != self.ep_world_size or any(type(v) is not int or v < 0 for v in vec)):
                raise ValueError(f"routing_{name}_invalid")
        if self.drop_pad_mode == "dropless" and self.dropped_routed_tokens != 0:
            raise ValueError(f"routing_dropless_cannot_drop_tokens:{self.dropped_routed_tokens}")
        if self.realization_mode == "probabilistic_estimate" and self.peer_assignment_rows:
            raise ValueError("routing_probabilistic_cannot_carry_exact_peer_matrix")
        if self.realization_mode == "exact_routing" and self.allocation_basis == "probabilistic_ep_estimate":
            raise ValueError("routing_exact_mode_probabilistic_basis_mismatch")
        if self.realization_mode == "probabilistic_estimate" and self.applicability_scope == "exact_token_expert_ledger":
            raise ValueError("routing_probabilistic_mode_exact_scope_mismatch")
        self._validate_valid_slot_conservation()
        self._validate_capacity_and_transport_bounds()

    def _validate_valid_slot_conservation(self) -> None:
        if self.source_valid_tokens:
            if self.valid_tokens and sum(self.source_valid_tokens) != self.valid_tokens:
                raise ValueError("routing_valid_tokens_sum_mismatch")
            expected_per_source = tuple(v * self.top_k for v in self.source_valid_tokens)
            expected_valid_total = sum(expected_per_source)
            if self.source_valid_slots and self.source_valid_slots != expected_per_source:
                raise ValueError("routing_source_valid_slots_mismatch")
            if self.drop_pad_mode == "dropless":
                if self.global_routed_tokens != expected_valid_total:
                    raise ValueError(
                        f"routing_global_valid_slots_conservation_mismatch:{expected_valid_total}!={self.global_routed_tokens}"
                    )
                if self.uniform_source_assignments and self.uniform_source_assignments != expected_per_source:
                    raise ValueError("routing_uniform_assignments_source_valid_mismatch")
                if self.valid_slots and self.valid_slots != expected_valid_total:
                    raise ValueError("routing_valid_slots_total_mismatch")
                if self.peer_assignment_rows:
                    row_sums = tuple(sum(row) for row in self.peer_assignment_rows)
                    if row_sums != expected_per_source:
                        raise ValueError("routing_peer_row_sums_source_valid_mismatch")
            else:
                if self.valid_slots and self.valid_slots != expected_valid_total:
                    raise ValueError("routing_valid_slots_total_mismatch")
                if self.valid_slots and self.valid_slots - self.dropped_routed_tokens != self.global_routed_tokens:
                    raise ValueError("routing_drop_pad_conservation_mismatch")
            return
        if self.drop_pad_mode == "dropless":
            if self.valid_tokens > 0 and self.global_routed_tokens != self.valid_tokens * self.top_k:
                raise ValueError("routing_valid_tokens_global_routed_mismatch")
            if self.valid_slots > 0 and self.valid_slots != self.global_routed_tokens:
                raise ValueError("routing_valid_slots_global_routed_mismatch")
            if self.source_valid_slots and sum(self.source_valid_slots) != self.global_routed_tokens:
                raise ValueError("routing_source_valid_slots_sum_mismatch")
        elif self.valid_slots and self.valid_slots - self.dropped_routed_tokens != self.global_routed_tokens:
            raise ValueError("routing_drop_pad_conservation_mismatch")

    def _validate_capacity_and_transport_bounds(self) -> None:
        if self.source_allocated_tokens and self.source_allocated_slots:
            expected_alloc = tuple(a * self.top_k for a in self.source_allocated_tokens)
            if self.source_allocated_slots != expected_alloc:
                raise ValueError("routing_source_allocated_slots_mismatch")
        if self.capacity_slots and self.source_allocated_slots and self.capacity_slots != sum(self.source_allocated_slots):
            raise ValueError("routing_capacity_slots_sum_mismatch")
        if self.drop_pad_mode == "dropless":
            if self.capacity_slots and self.valid_slots and self.capacity_slots < self.valid_slots:
                raise ValueError("routing_capacity_below_valid_slots")
            if self.padded_transport_slots and self.valid_slots and self.padded_transport_slots < self.valid_slots:
                raise ValueError("routing_padded_transport_below_valid_slots")
        if self.peer_assignment_rows and self.deduplicated_peer_rows:
            peer_total = sum(sum(row) for row in self.peer_assignment_rows)
            dedup_total = sum(sum(row) for row in self.deduplicated_peer_rows)
            if dedup_total > peer_total:
                raise ValueError("routing_deduplicated_rows_exceed_peer_rows")
            if self.duplicate_send_slots and self.duplicate_send_slots != peer_total - dedup_total:
                raise ValueError("routing_duplicate_send_slots_mismatch")
        if self.duplicate_send_slots and self.valid_slots and self.duplicate_send_slots > self.valid_slots:
            raise ValueError("routing_duplicate_sends_exceed_valid_slots")

    def uniform_rank_traffic(
        self, rank: int, *, deduplicate: bool = False,
    ) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        """Return outgoing and incoming pair counts (including self) and combine reductions."""
        peers, top_k = self.ep_world_size, self.top_k
        if not 0 <= rank < peers:
            raise ValueError("routing_uniform_rank_required")
        if deduplicate and self.deduplicated_peer_rows:
            outgoing = self.deduplicated_peer_rows[rank]
            incoming = tuple(row[rank] for row in self.deduplicated_peer_rows)
            reductions = self.deduplicated_combine_reductions[rank] if self.deduplicated_combine_reductions else 0
            return outgoing, incoming, reductions
        if not deduplicate and self.peer_assignment_rows:
            outgoing = self.peer_assignment_rows[rank]
            incoming = tuple(row[rank] for row in self.peer_assignment_rows)
            return outgoing, incoming, 0
        assignments = self.uniform_source_assignments
        if not assignments:
            raise ValueError("routing_uniform_rank_required")
        if not deduplicate:
            base, remainder = divmod(assignments[rank], peers)
            outgoing = tuple(base + ((dst - rank) % peers < remainder) for dst in range(peers))
            incoming = uniform_incoming_rows(assignments, rank)
            return outgoing, incoming, 0

        # A token visits at most one full circle of distinct peers. Its start
        # phase repeats every peers/gcd(top_k, peers) tokens.
        period = peers // gcd(top_k, peers)
        unique = min(top_k, peers)
        outgoing_counts = [0] * peers
        incoming_counts = [0] * peers
        reductions = 0
        for src, count in enumerate(assignments):
            full, tail = divmod(count, top_k)
            cycles, remainder = divmod(full, period)
            for phase in range(period):
                weight = cycles + (phase < remainder)
                start = (src + phase * top_k) % peers
                if (rank - start) % peers < unique:
                    incoming_counts[src] += weight
                if src == rank:
                    for offset in range(unique):
                        outgoing_counts[(start + offset) % peers] += weight
            start = (src + full * top_k) % peers
            tail_unique = min(tail, peers)
            if (rank - start) % peers < tail_unique:
                incoming_counts[src] += 1
            if src == rank:
                for offset in range(tail_unique):
                    outgoing_counts[(start + offset) % peers] += 1
                reductions += full * (unique - 1) + max(0, tail_unique - 1)
            base, extra = divmod(count, peers)
            reductions += base + ((rank - src) % peers < extra) - incoming_counts[src]
        return tuple(outgoing_counts), tuple(incoming_counts), reductions

    def local_token_groups(self) -> Counter[int]:
        """Count source tokens by the number of expert results to expand or reduce."""
        if not self.ordered_routes and self.uniform_source_assignments:
            # Explicit witnesses share the source-local token index across ranks.
            # The number of choices for an index changes only at each source's tail.
            changes: Counter[int] = Counter()
            for count in self.uniform_source_assignments:
                full, tail = divmod(count, self.top_k)
                changes[0] += self.top_k
                changes[full] -= self.top_k - tail
                if tail:
                    changes[full + 1] -= tail
            result: Counter[int] = Counter()
            choices = previous = 0
            for index, delta in sorted(changes.items()):
                if index > previous:
                    result[choices] += index - previous
                choices += delta
                previous = index
            return result
        if len(self.ordered_routes) == self.global_routed_tokens:
            return Counter(Counter(route.token_index for route in self.ordered_routes).values())
        expanded = min(self.local_received_tokens, self.local_input_tokens * self.top_k)
        tokens = min(self.local_input_tokens, expanded)
        if not tokens:
            return Counter()
        minimum, extra = divmod(expanded, tokens)
        # Use the exact top-k when every input choice is live. For a partial
        # aggregate, distribute its live expert rows over the input tokens.
        return Counter({minimum: tokens - extra, minimum + 1: extra})

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = {
            "active_experts_per_rank": encode(self.active_experts_per_rank),
            "allocation_basis": encode(self.allocation_basis),
            "applicability_scope": encode(self.applicability_scope),
            "capacity_slots": encode(self.capacity_slots),
            "contract_id": encode(self.contract_id),
            "deduplicated_combine_reductions": encode(self.deduplicated_combine_reductions),
            "deduplicated_peer_rows": encode(self.deduplicated_peer_rows),
            "dispatch_capacity_rows": encode(self.dispatch_capacity_rows),
            "drop_pad_mode": encode(self.drop_pad_mode),
            "ep_world_size": encode(self.ep_world_size),
            "global_routed_tokens": encode(self.global_routed_tokens),
            "is_draft_layer": encode(self.is_draft_layer),
            "local_input_tokens": encode(self.local_input_tokens),
            "local_received_tokens": encode(self.local_received_tokens),
            "max_rank_received_tokens": encode(self.max_rank_received_tokens),
            "mean_rank_received_tokens": encode(self.mean_rank_received_tokens),
            "num_logical_experts": encode(self.num_logical_experts),
            "num_physical_experts": encode(self.num_physical_experts),
            "ordered_routes": encode(self.ordered_routes),
            "peer_assignment_rows": encode(self.peer_assignment_rows),
            "per_expert_token_counts": encode(self.per_expert_token_counts),
            "redundant_slots": encode(self.redundant_slots),
            "routing_policy": encode(self.routing_policy),
            "routing_sp_enabled": encode(self.routing_sp_enabled),
            "dropped_routed_tokens": encode(self.dropped_routed_tokens),
            "duplicate_send_slots": encode(self.duplicate_send_slots),
            "padded_transport_slots": encode(self.padded_transport_slots),
            "realization_mode": encode(self.realization_mode),
            "source_allocated_slots": encode(self.source_allocated_slots),
            "source_allocated_tokens": encode(self.source_allocated_tokens),
            "source_valid_slots": encode(self.source_valid_slots),
            "source_valid_tokens": encode(self.source_valid_tokens),
            "speculative": encode(self.speculative),
            "straggler_rank_token_counts": encode(self.straggler_rank_token_counts),
            "straggler_skew_ratio": encode(self.straggler_skew_ratio),
            "token_shards": encode(self.token_shards),
            "top_k": encode(self.top_k),
            "valid_tokens": encode(self.valid_tokens),
            "verify_width": encode(self.verify_width),
            "uniform_source_assignments": encode(self.uniform_source_assignments),
            "valid_slots": encode(self.valid_slots),
        }
        return fields


# ---------------------------------------------------------------------------
# 4. CacheTransferContract — PD Disaggregation & Multi-Plane State Linkage
# ---------------------------------------------------------------------------

StatePlaneKind = Literal[
    "gqa_kv", "mla_latent", "index_k", "ssm_state", "conv_state", "engram"
]
TransferDirection = Literal[
    "prefill_to_decode", "hbm_to_host", "host_to_hbm", "host_to_ssd", "peer_rdma"
]
TransferTransport = Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H", "SSD"]


FirstTokenCommitBoundary = Literal["prefill_commit", "post_handoff_commit"]


@dataclass(frozen=True, slots=True)
class CacheTransferContract:
    """Multi-plane PD disaggregation & offload transfer contract (S2-01 / S2-05)."""

    transfer_id: str
    state_plane: StatePlaneKind
    direction: TransferDirection
    prefill_dtype: DTypeCode
    decode_dtype: DTypeCode
    prefill_layout: StorageFormat
    decode_layout: StorageFormat
    src_ranks: tuple[int, ...]
    dst_ranks: tuple[int, ...]
    byte_ranges: tuple[tuple[int, int], ...]
    payload_bytes: int
    scale_bytes: int
    wire_bytes: int
    transport: TransferTransport
    is_blocking_ttft: bool = False
    blocking_ttft_us: float = 0.0
    requires_cast_before_send: bool = False

    def __post_init__(self) -> None:
        _require_dtype_code(self.prefill_dtype, "cache_transfer_prefill_dtype")
        _require_dtype_code(self.decode_dtype, "cache_transfer_decode_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "blocking_ttft_us": encode(self.blocking_ttft_us),
            "byte_ranges": encode(self.byte_ranges),
            "decode_dtype": encode(self.decode_dtype),
            "decode_layout": encode(self.decode_layout),
            "direction": encode(self.direction),
            "dst_ranks": encode(self.dst_ranks),
            "is_blocking_ttft": encode(self.is_blocking_ttft),
            "payload_bytes": encode(self.payload_bytes),
            "prefill_dtype": encode(self.prefill_dtype),
            "prefill_layout": encode(self.prefill_layout),
            "requires_cast_before_send": encode(self.requires_cast_before_send),
            "scale_bytes": encode(self.scale_bytes),
            "src_ranks": encode(self.src_ranks),
            "state_plane": encode(self.state_plane),
            "transfer_id": encode(self.transfer_id),
            "transport": encode(self.transport),
            "wire_bytes": encode(self.wire_bytes),
        }


# ---------------------------------------------------------------------------
# 5. StreamOverlapContract — Compute-Comm & Multi-Stream Linkage
# ---------------------------------------------------------------------------

StreamDomain = Literal[
    "compute",  # Legacy unpartitioned shared-KV stream.
    "compute_main",
    "compute_shared_expert",
    "comm_hccl_tp_sp",
    "comm_hccl_ep_mc2",
    "comm_hccl_cp_ring",
    "comm_hccl_dcp",
    "comm_hccl_pp",
    "comm_hccl_ulysses",
    "dma_cache_offload",
    "aicpu_metadata",
]
StreamWaitKind = Literal[
    "stream_event", "hccl_remote_signal", "ffts_paired_sync", "host_sync"
]


@dataclass(frozen=True, slots=True)
class StreamEventHandle:
    """Cross-leaf EventSignal token published by a producer op or stage."""

    event_id: str
    producer_op_id: str
    producer_stream_id: int
    producer_domain: StreamDomain
    signal_stage: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "event_id": encode(self.event_id),
            "producer_domain": encode(self.producer_domain),
            "producer_op_id": encode(self.producer_op_id),
            "producer_stream_id": encode(self.producer_stream_id),
            "signal_stage": encode(self.signal_stage),
        }


@dataclass(frozen=True, slots=True)
class StreamWaitHandle:
    """Cross-leaf EventWait dependency consumed by a downstream op or stage."""

    event_id: str
    consumer_stream_id: int
    consumer_domain: StreamDomain
    wait_stage: str = ""
    wait_kind: StreamWaitKind = "stream_event"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "consumer_domain": encode(self.consumer_domain),
            "consumer_stream_id": encode(self.consumer_stream_id),
            "event_id": encode(self.event_id),
            "wait_kind": encode(self.wait_kind),
            "wait_stage": encode(self.wait_stage),
        }


@dataclass(frozen=True, slots=True)
class StreamOverlapContract:
    """Deterministic multi-stream overlap & core partitioning contract.

    Composes MC2/MegaMoE + SharedExpert (H1-3-12), TP+SP, PCP Ring,
    DCP Query Gather, PP SendRecv, and Ulysses AllToAll cleanly into Engine/C11.
    """

    stream_id: int
    stream_domain: StreamDomain
    overlap_group_id: str = ""
    aic_core_partition: tuple[int, ...] = field(default_factory=tuple)
    aiv_core_partition: tuple[int, ...] = field(default_factory=tuple)
    wait_events: tuple[StreamWaitHandle, ...] = ()
    signal_events: tuple[StreamEventHandle, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_core_partition": encode(self.aic_core_partition),
            "aiv_core_partition": encode(self.aiv_core_partition),
            "overlap_group_id": encode(self.overlap_group_id),
            "signal_events": encode(self.signal_events),
            "stream_domain": encode(self.stream_domain),
            "stream_id": encode(self.stream_id),
            "wait_events": encode(self.wait_events),
        }


# ---------------------------------------------------------------------------
# 6. CaptureAndCalibrationLineage — ACLGraph + RealizedBinding + H2 Linkage
#    Structurally locks PURE-001 (L* monotonicity) and PURE-011 (ACLGraph <= eager).
# ---------------------------------------------------------------------------

CoreType = Literal["AIC", "AIV", "MIX", "HCCL", "AICPU", "LAUNCH"]
CaptureMode = Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
HostLaunchBoundary = Literal[
    "device_kernel",
    "aclgraph_replay",
    "eager_host_dispatch",
    "aicpu_host_sync",
    "hccl_collective_call",
]


@dataclass(frozen=True, slots=True)
class CaptureEligibility:
    graph_capturable: bool
    effective_capture_mode: CaptureMode
    host_launch_boundary: HostLaunchBoundary
    eager_host_launch_us: float = 0.0
    captured_replay_launch_us: float = 0.0
    aicpu_fallback_reason: str = ""
    requires_d2h_sync: bool = False
    blocker_reason: str = ""
    mutates_host_visible_state: bool = False
    requires_mutable_task_update: bool = False

    def __post_init__(self) -> None:
        if self.eager_host_launch_us < 0.0 or self.captured_replay_launch_us < 0.0:
            raise ValueError("capture_launch_us_negative")
        # PURE-011: Capturable replay launch overhead MUST NEVER exceed eager launch overhead.
        if self.graph_capturable and self.captured_replay_launch_us > self.eager_host_launch_us + 1e-9:
            raise ValueError(
                f"aclgraph_launch_exceeds_eager:{self.captured_replay_launch_us}>{self.eager_host_launch_us}"
            )
        if self.requires_d2h_sync and self.graph_capturable:
            raise ValueError("d2h_sync_incompatible_with_graph_capture")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aicpu_fallback_reason": encode(self.aicpu_fallback_reason),
            "blocker_reason": encode(self.blocker_reason),
            "captured_replay_launch_us": encode(self.captured_replay_launch_us),
            "eager_host_launch_us": encode(self.eager_host_launch_us),
            "effective_capture_mode": encode(self.effective_capture_mode),
            "graph_capturable": encode(self.graph_capturable),
            "host_launch_boundary": encode(self.host_launch_boundary),
            "mutates_host_visible_state": encode(self.mutates_host_visible_state),
            "requires_d2h_sync": encode(self.requires_d2h_sync),
            "requires_mutable_task_update": encode(self.requires_mutable_task_update),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.aicpu_fallback_reason), wire(self.blocker_reason),
            wire(self.captured_replay_launch_us), wire(self.eager_host_launch_us),
            wire(self.effective_capture_mode), wire(self.graph_capturable),
            wire(self.host_launch_boundary), wire(self.mutates_host_visible_state),
            wire(self.requires_d2h_sync), wire(self.requires_mutable_task_update),
        )


@dataclass(frozen=True, slots=True)
class TheoreticalLowerBound:
    """Canonical theoretical lower bound L* (µs) emitted once per leaf program (locks PURE-001).

    hbm_floor_us MUST be computed against the same L2-hit-adjusted DRAM traffic
    (memory_delta.l2_miss_bytes) used by Engine so graph-level L2 hits never make
    isolated operator_costs produce bounds.precedence > duration_ms.
    """

    compute_floor_us: float
    hbm_floor_us: float
    link_floor_us: float
    launch_floor_us: float = 0.0
    l2_hit_adjusted: bool = True
    l_star_us: float = 0.0

    def __post_init__(self) -> None:
        floors = (self.compute_floor_us, self.hbm_floor_us, self.link_floor_us, self.launch_floor_us)
        if any(not isfinite(v) or v < 0.0 for v in floors) or not isfinite(self.l_star_us):
            raise ValueError("theoretical_lower_bound_nonfinite_or_negative")
        expected = max(floors)
        if abs(self.l_star_us - expected) > 1e-9:
            raise ValueError(f"theoretical_l_star_mismatch:{self.l_star_us}!={expected}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "compute_floor_us": encode(self.compute_floor_us),
            "hbm_floor_us": encode(self.hbm_floor_us),
            "l2_hit_adjusted": encode(self.l2_hit_adjusted),
            "l_star_us": encode(self.l_star_us),
            "launch_floor_us": encode(self.launch_floor_us),
            "link_floor_us": encode(self.link_floor_us),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.compute_floor_us), wire(self.hbm_floor_us), wire(self.l2_hit_adjusted),
            wire(self.l_star_us), wire(self.launch_floor_us), wire(self.link_floor_us),
        )


@dataclass(frozen=True, slots=True)
class CaptureAndCalibrationLineage:
    """1:1 alignment record for EvaluatedOriginReceipt, kernel_details.csv,
    profiler RealizedBinding, and H2 metamorphic/property tests.
    """

    occurrence_key: OccurrenceKey
    source_logical_ids: tuple[str, ...]
    family: KernelFamily
    implementation_id: str
    aclnn_symbol: str
    core_type: CoreType
    capture: CaptureEligibility
    theoretical_bound: TheoreticalLowerBound
    primitive_manifest_sha256: str = ""
    upstream_source_ref: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aclnn_symbol": encode(self.aclnn_symbol),
            "capture": encode(self.capture),
            "core_type": encode(self.core_type),
            "family": encode(self.family),
            "implementation_id": encode(self.implementation_id),
            "occurrence_key": encode(self.occurrence_key),
            "primitive_manifest_sha256": encode(self.primitive_manifest_sha256),
            "source_logical_ids": encode(self.source_logical_ids),
            "theoretical_bound": encode(self.theoretical_bound),
            "upstream_source_ref": encode(self.upstream_source_ref),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.aclnn_symbol), wire(self.capture), wire(self.core_type),
            wire(self.family), wire(self.implementation_id), wire(self.occurrence_key),
            wire(self.primitive_manifest_sha256), wire(self.source_logical_ids),
            wire(self.theoretical_bound), wire(self.upstream_source_ref),
        )
