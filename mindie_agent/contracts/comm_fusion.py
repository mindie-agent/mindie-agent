# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib-only contracts for W2 Dual-Die Compute-Comm Fusion Protocol (Slice 07).

[Role]
  Declare canonical immutable contracts and deterministic JSON wire codecs for:
  - SKU-scoped independent fabric capabilities (``UBMEM | URMA | HCOMM``),
  - per-token per-destination-rank routing conservation ``U(s, r)`` and DeepEP byte ledgers,
  - pre-launch mutual handshake (``send_counts == transpose(recv_counts)``),
  - per-direction per-peer slot & credit state machine with strict message key
    ``(epoch, src, dst, direction, sequence)`` and reserved control channel,
  - same-device-clock causal overlap ``|union(comm) ∩ union(compute)|``, and
  - slowest-rank P50/P95 full-group-drain summaries across sync -> overlap -> low-bit stages.

[Invariants]
  - Pure Python stdlib + relative ``mindie_agent.contracts.*`` imports only.
  - Every contract record is ``@dataclass(frozen=True, slots=True)`` with fail-closed validation.
  - ``hardware_supported=False`` can never pair with ``runtime_available=True``.
  - ``sum(slot_counts_by_state) == depth`` is enforced on every ``SlotStateCounts`` instance.
  - Exact canonical SKU strings only (family aliases are rejected).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal, get_args

from .codec import reject_duplicate_keys
from .kernel import CANONICAL_SKU_PROFILES, UINT64_MAX

COMM_FUSION_PLAN_SCHEMA: Literal["mindie.comm-fusion-plan/1"] = "mindie.comm-fusion-plan/1"
COMM_FUSION_REPORT_SCHEMA: Literal["mindie.comm-fusion-report/1"] = "mindie.comm-fusion-report/1"
COMM_FUSION_CAPABILITY_SCHEMA: Literal["mindie.comm-fusion-capabilities/1"] = (
    "mindie.comm-fusion-capabilities/1"
)
COMM_FUSION_OVERLAP_TRACE_SCHEMA: Literal["mindie.comm-fusion-overlap-trace/1"] = (
    "mindie.comm-fusion-overlap-trace/1"
)
COMM_FUSION_PROTOCOL_VERSION: int = 1
UB_RDMA_SQ_WQEBB_LIMIT: int = 32_768
UB_RDMA_ROWS_PER_SQE: int = 6

RegistrationSemantic = Literal[
    "symmetric_ub_window",
    "urma_jetty_segment",
    "hccl_communicator_tensor",
]
OrderingSemantic = Literal[
    "ub_load_store_fence",
    "urma_qp_ordered_cq",
    "hccl_stream_ordered",
]
CompletionSemantic = Literal[
    "remote_flag_poll",
    "cq_drain_and_ack",
    "stream_event_and_barrier",
]
FabricProbeStatus = Literal[
    "verified",
    "unavailable",
    "hardware_unsupported",
    "not_probed",
]
CommTopologyKind = Literal[
    "2die_ub",
    "2die_sio",
    "2die_hccs",
    "2die",
    "1die",
    "unknown",
]
RouteLedgerPhase = Literal["cold_dispatch", "cached_dispatch", "combine"]
IntervalStreamKind = Literal["comm", "compute"]
SlotLifecycleMilestone = Literal[
    "credit_acquired",
    "send_accepted",
    "src_reusable",
    "dst_readable",
    "compute_started",
    "compute_completed",
    "credit_returned",
]
RuntimeProtocolEventKind = Literal[
    "credit_acquired",
    "send_accepted",
    "src_reusable",
    "dst_readable",
    "compute_started",
    "compute_completed",
    "credit_returned",
    "empty_peer_done",
]
OverlapVerdict = Literal[
    "genuine_overlap_with_e2e_gain",
    "local_concurrency_no_e2e_gain",
    "performance_regression",
    "zero_overlap",
    "causal_violation",
]
StageProgressionVerdict = Literal[
    "overlap_gain_verified",
    "overlap_verified_neutral_e2e",
    "sync_only_verified",
    "performance_regression",
    "zero_overlap",
    "protocol_failed",
]

_VALID_REGISTRATION: frozenset[str] = frozenset(get_args(RegistrationSemantic))
_VALID_ORDERING: frozenset[str] = frozenset(get_args(OrderingSemantic))
_VALID_COMPLETION: frozenset[str] = frozenset(get_args(CompletionSemantic))
_VALID_PROBE_STATUS: frozenset[str] = frozenset(get_args(FabricProbeStatus))
_VALID_TOPOLOGIES: frozenset[str] = frozenset(get_args(CommTopologyKind))
_VALID_ROUTE_PHASES: frozenset[str] = frozenset(get_args(RouteLedgerPhase))
_VALID_STREAM_KINDS: frozenset[str] = frozenset(get_args(IntervalStreamKind))
_VALID_MILESTONES: frozenset[str] = frozenset(get_args(SlotLifecycleMilestone))
_VALID_RUNTIME_EVENT_KINDS: frozenset[str] = frozenset(get_args(RuntimeProtocolEventKind))
_VALID_OVERLAP_VERDICTS: frozenset[str] = frozenset(get_args(OverlapVerdict))
_VALID_STAGE_PROGRESSION_VERDICTS: frozenset[str] = frozenset(get_args(StageProgressionVerdict))
_CANONICAL_SKUS: frozenset[str] = frozenset(CANONICAL_SKU_PROFILES.keys())


class FabricBackend(StrEnum):
    """Independent transport fabric backends; never conflate or silently substitute."""

    UBMEM = "UBMEM"
    URMA = "URMA"
    HCOMM = "HCOMM"


class TransferDirection(StrEnum):
    """Independent channel direction key for per-direction per-peer slot & credit FSM."""

    DISPATCH = "dispatch"
    COMBINE = "combine"
    UNIDIRECTIONAL = "unidirectional"


class SlotState(StrEnum):
    """Strict 5-state slot lifecycle: free -> reserved -> in_flight -> ready -> consuming -> free."""

    FREE = "free"
    RESERVED = "reserved"
    IN_FLIGHT = "in_flight"
    READY = "ready"
    CONSUMING = "consuming"


class ControlMessageKind(StrEnum):
    """Messages carried exclusively on the reserved control channel to prevent credit deadlock."""

    CREDIT_RETURN = "credit_return"
    EMPTY_PEER_DONE = "empty_peer_done"
    EPOCH_ABORT = "epoch_abort"
    DRAIN_ACK = "drain_ack"


class ProtocolStage(StrEnum):
    """Vertical-slice measurement stages separating overlap gains from bitwidth reduction."""

    SYNC_BASELINE = "sync_baseline"
    OVERLAP_ENABLED = "overlap_enabled"
    LOW_BIT_CUTOVER = "low_bit_cutover"


def _require_uint(label: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum or value > UINT64_MAX:
        raise ValueError(f"{label} must be an integer in [{minimum}, {UINT64_MAX}], got {value!r}")


def _require_bool(label: str, value: object) -> None:
    if type(value) is not bool:
        raise ValueError(f"{label} must be a bool, got {value!r}")


def _require_nonempty_str(label: str, value: object) -> None:
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a non-empty string without NUL bytes, got {value!r}")


def _require_canonical_sku(sku: object) -> None:
    _require_nonempty_str("sku", sku)
    if sku not in _CANONICAL_SKUS:
        raise ValueError(
            f"sku {sku!r} must be an exact canonical SKU in {sorted(_CANONICAL_SKUS)} (family aliases forbidden)"
        )


def _require_finite_float(
    label: str,
    value: float,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> None:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    fval = float(value)
    if positive and fval <= 0.0:
        raise ValueError(f"{label} must be > 0, got {value!r}")
    if nonnegative and fval < 0.0:
        raise ValueError(f"{label} must be >= 0, got {value!r}")


def _optional_field(raw: Mapping[str, object], key: str, default: object) -> object:
    if key in raw:
        return raw[key]
    return default


def _require_field(raw: Mapping[str, object], key: str) -> object:
    if key not in raw:
        raise ValueError(f"missing required contract field {key!r}")
    return raw[key]


def _expect_int(raw: Mapping[str, object], key: str) -> int:
    val = _require_field(raw, key)
    if type(val) is not int:
        raise ValueError(f"field {key!r} must be int, got {val!r}")
    return val


def _expect_bool(raw: Mapping[str, object], key: str) -> bool:
    val = _require_field(raw, key)
    if type(val) is not bool:
        raise ValueError(f"field {key!r} must be bool, got {val!r}")
    return val


def _expect_str(raw: Mapping[str, object], key: str) -> str:
    val = _require_field(raw, key)
    if type(val) is not str:
        raise ValueError(f"field {key!r} must be str, got {val!r}")
    return val


def _expect_float(raw: Mapping[str, object], key: str) -> float:
    val = _require_field(raw, key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"field {key!r} must be finite float, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"field {key!r} must be finite float, got {val!r}")
    return fval


@dataclass(frozen=True, slots=True)
class FabricBackendCapability:
    """Independent capability declaration for one fabric backend on one exact canonical SKU."""

    backend: FabricBackend
    sku: str
    hardware_supported: bool
    runtime_available: bool
    probe_status: FabricProbeStatus
    registration_semantic: RegistrationSemantic
    ordering_semantic: OrderingSemantic
    completion_semantic: CompletionSemantic
    supports_zero_copy_put: bool
    supports_device_initiated_doorbell: bool
    requires_host_collective_init: bool
    max_inline_control_bytes: int
    sq_wqebb_limit: int
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.backend, FabricBackend):
            raise ValueError(f"backend must be FabricBackend, got {self.backend!r}")
        _require_canonical_sku(self.sku)
        _require_bool("hardware_supported", self.hardware_supported)
        _require_bool("runtime_available", self.runtime_available)
        if not self.hardware_supported and self.runtime_available:
            raise ValueError(
                f"backend {self.backend.value} on {self.sku} cannot claim runtime_available=True "
                "when hardware_supported=False"
            )
        if self.probe_status not in _VALID_PROBE_STATUS:
            raise ValueError(f"unsupported probe_status {self.probe_status!r}")
        if not self.hardware_supported and self.probe_status != "hardware_unsupported":
            raise ValueError(
                f"hardware_supported=False requires probe_status='hardware_unsupported', got {self.probe_status!r}"
            )
        if self.runtime_available and self.probe_status != "verified":
            raise ValueError(
                f"runtime_available=True requires probe_status='verified', got {self.probe_status!r}"
            )
        if self.registration_semantic not in _VALID_REGISTRATION:
            raise ValueError(f"unsupported registration_semantic {self.registration_semantic!r}")
        if self.ordering_semantic not in _VALID_ORDERING:
            raise ValueError(f"unsupported ordering_semantic {self.ordering_semantic!r}")
        if self.completion_semantic not in _VALID_COMPLETION:
            raise ValueError(f"unsupported completion_semantic {self.completion_semantic!r}")
        _require_bool("supports_zero_copy_put", self.supports_zero_copy_put)
        _require_bool("supports_device_initiated_doorbell", self.supports_device_initiated_doorbell)
        _require_bool("requires_host_collective_init", self.requires_host_collective_init)
        _require_uint("max_inline_control_bytes", self.max_inline_control_bytes)
        _require_uint("sq_wqebb_limit", self.sq_wqebb_limit)
        if type(self.detail) is not str or "\x00" in self.detail:
            raise ValueError(f"detail must be a string without NUL bytes, got {self.detail!r}")

    def to_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["backend"] = self.backend.value
        return out


@dataclass(frozen=True, slots=True)
class FabricCapabilityMatrix:
    """Complete per-SKU capability matrix independently covering UBMEM, URMA, and HCOMM."""

    sku: str
    topology: CommTopologyKind
    visible_die_count: int
    capabilities: tuple[FabricBackendCapability, ...]
    recommended_first_slice_backend: FabricBackend | None
    schema: Literal["mindie.comm-fusion-capabilities/1"] = COMM_FUSION_CAPABILITY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != COMM_FUSION_CAPABILITY_SCHEMA:
            raise ValueError(f"unexpected capability matrix schema {self.schema!r}")
        _require_canonical_sku(self.sku)
        if self.topology not in _VALID_TOPOLOGIES:
            raise ValueError(f"unsupported topology {self.topology!r}")
        _require_uint("visible_die_count", self.visible_die_count)
        if not self.capabilities:
            raise ValueError("capabilities must be non-empty")
        seen_backends: set[FabricBackend] = set()
        for cap in self.capabilities:
            if not isinstance(cap, FabricBackendCapability):
                raise ValueError(f"capability entry must be FabricBackendCapability, got {cap!r}")
            if cap.sku != self.sku:
                raise ValueError(f"capability SKU {cap.sku!r} != matrix SKU {self.sku!r}")
            if cap.backend in seen_backends:
                raise ValueError(f"duplicate fabric backend {cap.backend.value!r}")
            seen_backends.add(cap.backend)
        if seen_backends != {FabricBackend.UBMEM, FabricBackend.URMA, FabricBackend.HCOMM}:
            raise ValueError("capabilities must declare all three independent backends: UBMEM, URMA, HCOMM")
        if self.recommended_first_slice_backend is not None:
            if not isinstance(self.recommended_first_slice_backend, FabricBackend):
                raise ValueError(
                    f"recommended_first_slice_backend must be FabricBackend | None, "
                    f"got {self.recommended_first_slice_backend!r}"
                )
            rec = self.for_backend(self.recommended_first_slice_backend)
            if not (rec.hardware_supported and rec.runtime_available):
                raise ValueError(
                    f"recommended_first_slice_backend {rec.backend.value!r} is not both "
                    "hardware_supported and runtime_available"
                )
            if self.visible_die_count < 2:
                raise ValueError("recommended_first_slice_backend requires visible_die_count >= 2")

    def for_backend(self, backend: FabricBackend) -> FabricBackendCapability:
        for cap in self.capabilities:
            if cap.backend is backend:
                return cap
        raise KeyError(f"backend {backend!r} not found in capability matrix")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "sku": self.sku,
            "topology": self.topology,
            "visible_die_count": self.visible_die_count,
            "capabilities": [cap.to_dict() for cap in self.capabilities],
            "recommended_first_slice_backend": (
                self.recommended_first_slice_backend.value
                if self.recommended_first_slice_backend is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class TokenRouteAssignment:
    """Ordered top-k expert selections for one token originating on src_rank after expert remap."""

    src_rank: int
    token_idx: int
    expert_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_uint("src_rank", self.src_rank)
        _require_uint("token_idx", self.token_idx)
        if not self.expert_ids:
            raise ValueError("expert_ids must contain at least one selected expert")
        for eid in self.expert_ids:
            _require_uint("expert_id", eid)
        if len(set(self.expert_ids)) != len(self.expert_ids):
            raise ValueError(f"token {self.token_idx} on rank {self.src_rank} has duplicate expert_ids")


@dataclass(frozen=True, slots=True)
class PeerRouteEdgeSummary:
    """Exact per-edge routing conservation and separated byte ledgers for (src_rank -> dst_rank)."""

    src_rank: int
    dst_rank: int
    is_local: bool
    unique_tokens: int
    expanded_expert_rows: int
    remote_wire_packets: int
    combine_return_packets: int
    last_matching_lane_by_token: tuple[tuple[int, int], ...]
    logical_payload_bytes: int
    align_and_scale_bytes: int
    control_header_bytes: int
    wire_transfer_bytes: int
    local_reorder_bytes: int

    def __post_init__(self) -> None:
        _require_uint("src_rank", self.src_rank)
        _require_uint("dst_rank", self.dst_rank)
        _require_bool("is_local", self.is_local)
        if self.is_local != (self.src_rank == self.dst_rank):
            raise ValueError("is_local must equal (src_rank == dst_rank)")
        for label, val in (
            ("unique_tokens", self.unique_tokens),
            ("expanded_expert_rows", self.expanded_expert_rows),
            ("remote_wire_packets", self.remote_wire_packets),
            ("combine_return_packets", self.combine_return_packets),
            ("logical_payload_bytes", self.logical_payload_bytes),
            ("align_and_scale_bytes", self.align_and_scale_bytes),
            ("control_header_bytes", self.control_header_bytes),
            ("wire_transfer_bytes", self.wire_transfer_bytes),
            ("local_reorder_bytes", self.local_reorder_bytes),
        ):
            _require_uint(label, val)
        if self.unique_tokens > self.expanded_expert_rows:
            raise ValueError(
                f"unique_tokens ({self.unique_tokens}) cannot exceed expanded_expert_rows ({self.expanded_expert_rows})"
            )
        if self.is_local:
            if self.remote_wire_packets != 0 or self.combine_return_packets != 0 or self.wire_transfer_bytes != 0:
                raise ValueError("local self-routing must incur zero remote wire packets and zero wire bytes")
        else:
            if self.remote_wire_packets != self.unique_tokens or self.combine_return_packets != self.unique_tokens:
                raise ValueError("remote deduplicated dispatch and combine counts must equal U(s, r)")
        if len(self.last_matching_lane_by_token) != self.unique_tokens:
            raise ValueError("last_matching_lane_by_token length must equal unique_tokens")
        seen_tokens: set[int] = set()
        for tok, lane in self.last_matching_lane_by_token:
            _require_uint("token_idx", tok)
            _require_uint("lane_idx", lane)
            if tok in seen_tokens:
                raise ValueError(f"duplicate token_idx {tok} in last_matching_lane_by_token")
            seen_tokens.add(tok)

    def to_dict(self) -> dict[str, object]:
        return {
            "src_rank": self.src_rank,
            "dst_rank": self.dst_rank,
            "is_local": self.is_local,
            "unique_tokens": self.unique_tokens,
            "expanded_expert_rows": self.expanded_expert_rows,
            "remote_wire_packets": self.remote_wire_packets,
            "combine_return_packets": self.combine_return_packets,
            "last_matching_lane_by_token": [
                [tok, lane] for tok, lane in self.last_matching_lane_by_token
            ],
            "logical_payload_bytes": self.logical_payload_bytes,
            "align_and_scale_bytes": self.align_and_scale_bytes,
            "control_header_bytes": self.control_header_bytes,
            "wire_transfer_bytes": self.wire_transfer_bytes,
            "local_reorder_bytes": self.local_reorder_bytes,
        }


@dataclass(frozen=True, slots=True)
class RouteConservationReport:
    """Group-wide routing conservation report proving U(s, r) wire packet count vs expanded rows."""

    world_size: int
    num_experts: int
    top_k: int
    hidden_dim: int
    dtype: str
    wire_transport_proxy: bool
    phase: RouteLedgerPhase
    scale_packs_16b: int
    record_bytes_per_packet: int
    edges: tuple[PeerRouteEdgeSummary, ...]
    send_counts_matrix: tuple[tuple[int, ...], ...]
    expanded_rows_matrix: tuple[tuple[int, ...], ...]
    total_remote_wire_packets: int
    total_remote_expanded_rows: int
    total_local_expanded_rows: int
    total_logical_payload_bytes: int
    total_align_and_scale_bytes: int
    total_control_header_bytes: int
    total_wire_transfer_bytes: int
    total_local_reorder_bytes: int
    dedup_savings_packets: int
    sqes_required_total: int
    wqebbs_required_total: int
    within_sq_wqebb_limit: bool

    def __post_init__(self) -> None:
        _require_uint("world_size", self.world_size, minimum=2)
        _require_uint("num_experts", self.num_experts, minimum=1)
        _require_uint("top_k", self.top_k, minimum=1)
        _require_uint("hidden_dim", self.hidden_dim, minimum=1)
        _require_nonempty_str("dtype", self.dtype)
        _require_bool("wire_transport_proxy", self.wire_transport_proxy)
        if self.phase not in _VALID_ROUTE_PHASES:
            raise ValueError(f"unsupported phase {self.phase!r}")
        _require_uint("scale_packs_16b", self.scale_packs_16b)
        _require_uint("record_bytes_per_packet", self.record_bytes_per_packet, minimum=1)
        if len(self.edges) != self.world_size * self.world_size:
            raise ValueError("edges must cover all world_size * world_size (src, dst) pairs")
        if len(self.send_counts_matrix) != self.world_size or any(
            len(row) != self.world_size for row in self.send_counts_matrix
        ):
            raise ValueError("send_counts_matrix must be world_size x world_size")
        if len(self.expanded_rows_matrix) != self.world_size or any(
            len(row) != self.world_size for row in self.expanded_rows_matrix
        ):
            raise ValueError("expanded_rows_matrix must be world_size x world_size")
        for r in range(self.world_size):
            if self.send_counts_matrix[r][r] != 0:
                raise ValueError("diagonal send_counts_matrix[r][r] must be 0")
        if self.dedup_savings_packets != self.total_remote_expanded_rows - self.total_remote_wire_packets:
            raise ValueError("dedup_savings_packets must equal total_remote_expanded_rows - total_remote_wire_packets")
        _require_bool("within_sq_wqebb_limit", self.within_sq_wqebb_limit)
        if self.within_sq_wqebb_limit != (self.wqebbs_required_total <= UB_RDMA_SQ_WQEBB_LIMIT):
            raise ValueError("within_sq_wqebb_limit contradicts wqebbs_required_total")

    def edge(self, src_rank: int, dst_rank: int) -> PeerRouteEdgeSummary:
        for item in self.edges:
            if item.src_rank == src_rank and item.dst_rank == dst_rank:
                return item
        raise KeyError(f"edge ({src_rank}, {dst_rank}) not found")

    def to_dict(self) -> dict[str, object]:
        return {
            "world_size": self.world_size,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "hidden_dim": self.hidden_dim,
            "dtype": self.dtype,
            "wire_transport_proxy": self.wire_transport_proxy,
            "phase": self.phase,
            "scale_packs_16b": self.scale_packs_16b,
            "record_bytes_per_packet": self.record_bytes_per_packet,
            "edges": [e.to_dict() for e in self.edges],
            "send_counts_matrix": [list(row) for row in self.send_counts_matrix],
            "expanded_rows_matrix": [list(row) for row in self.expanded_rows_matrix],
            "total_remote_wire_packets": self.total_remote_wire_packets,
            "total_remote_expanded_rows": self.total_remote_expanded_rows,
            "total_local_expanded_rows": self.total_local_expanded_rows,
            "total_logical_payload_bytes": self.total_logical_payload_bytes,
            "total_align_and_scale_bytes": self.total_align_and_scale_bytes,
            "total_control_header_bytes": self.total_control_header_bytes,
            "total_wire_transfer_bytes": self.total_wire_transfer_bytes,
            "total_local_reorder_bytes": self.total_local_reorder_bytes,
            "dedup_savings_packets": self.dedup_savings_packets,
            "sqes_required_total": self.sqes_required_total,
            "wqebbs_required_total": self.wqebbs_required_total,
            "within_sq_wqebb_limit": self.within_sq_wqebb_limit,
        }


@dataclass(frozen=True, slots=True)
class PeerHandshakeOffer:
    """Pre-launch handshake declaration exchanged by each rank before entering data phase."""

    rank: int
    world_size: int
    group_epoch: int
    rank_map: tuple[int, ...]
    protocol_version: int
    backend: FabricBackend
    sku: str
    direction: TransferDirection
    dtype: str
    layout: str
    slot_capacity_bytes: int
    credit_depth: int
    reserved_control_slots: int
    send_counts: tuple[int, ...]
    recv_counts: tuple[int, ...]
    memory_registered: bool
    registration_scope: str
    completion_probe_ok: bool

    def __post_init__(self) -> None:
        _require_uint("world_size", self.world_size, minimum=2)
        _require_uint("rank", self.rank)
        if self.rank >= self.world_size:
            raise ValueError(f"rank {self.rank} must be < world_size {self.world_size}")
        _require_uint("group_epoch", self.group_epoch, minimum=1)
        if len(self.rank_map) != self.world_size or len(set(self.rank_map)) != self.world_size:
            raise ValueError("rank_map must contain world_size distinct physical die IDs")
        for phy_id in self.rank_map:
            _require_uint("rank_map_entry", phy_id)
        _require_uint("protocol_version", self.protocol_version, minimum=1)
        if not isinstance(self.backend, FabricBackend):
            raise ValueError(f"backend must be FabricBackend, got {self.backend!r}")
        _require_canonical_sku(self.sku)
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_nonempty_str("dtype", self.dtype)
        _require_nonempty_str("layout", self.layout)
        _require_uint("slot_capacity_bytes", self.slot_capacity_bytes, minimum=1)
        _require_uint("credit_depth", self.credit_depth, minimum=1)
        _require_uint("reserved_control_slots", self.reserved_control_slots)
        if len(self.send_counts) != self.world_size or len(self.recv_counts) != self.world_size:
            raise ValueError("send_counts and recv_counts must have length world_size")
        for idx, count in enumerate(self.send_counts):
            _require_uint(f"send_counts[{idx}]", count)
        for idx, count in enumerate(self.recv_counts):
            _require_uint(f"recv_counts[{idx}]", count)
        _require_bool("memory_registered", self.memory_registered)
        _require_nonempty_str("registration_scope", self.registration_scope)
        _require_bool("completion_probe_ok", self.completion_probe_ok)

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "group_epoch": self.group_epoch,
            "rank_map": list(self.rank_map),
            "protocol_version": self.protocol_version,
            "backend": self.backend.value,
            "sku": self.sku,
            "direction": self.direction.value,
            "dtype": self.dtype,
            "layout": self.layout,
            "slot_capacity_bytes": self.slot_capacity_bytes,
            "credit_depth": self.credit_depth,
            "reserved_control_slots": self.reserved_control_slots,
            "send_counts": list(self.send_counts),
            "recv_counts": list(self.recv_counts),
            "memory_registered": self.memory_registered,
            "registration_scope": self.registration_scope,
            "completion_probe_ok": self.completion_probe_ok,
        }


@dataclass(frozen=True, slots=True)
class HandshakeVerificationResult:
    """Result of mutual pre-launch verification across all ranks in a communication group."""

    accepted: bool
    group_epoch: int
    world_size: int
    backend: FabricBackend
    sku: str
    reasons: tuple[str, ...]
    is_asymmetric: bool
    empty_peer_edges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        _require_bool("accepted", self.accepted)
        _require_uint("group_epoch", self.group_epoch)
        _require_uint("world_size", self.world_size)
        if not isinstance(self.backend, FabricBackend):
            raise ValueError(f"backend must be FabricBackend, got {self.backend!r}")
        _require_canonical_sku(self.sku)
        for r in self.reasons:
            _require_nonempty_str("reason", r)
        if self.accepted and self.reasons:
            raise ValueError("accepted handshake cannot carry rejection reasons")
        if not self.accepted and not self.reasons:
            raise ValueError("rejected handshake must explain at least one failure reason")
        _require_bool("is_asymmetric", self.is_asymmetric)
        for src, dst in self.empty_peer_edges:
            _require_uint("empty_peer_src", src)
            _require_uint("empty_peer_dst", dst)
            if src == dst:
                raise ValueError("empty_peer_edges must only list remote edges (src != dst)")

    def to_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "group_epoch": self.group_epoch,
            "world_size": self.world_size,
            "backend": self.backend.value,
            "sku": self.sku,
            "reasons": list(self.reasons),
            "is_asymmetric": self.is_asymmetric,
            "empty_peer_edges": [[s, d] for s, d in self.empty_peer_edges],
        }


@dataclass(frozen=True, slots=True)
class MessageKey:
    """Canonical message identity (epoch, src, dst, direction, sequence)."""

    epoch: int
    src: int
    dst: int
    direction: TransferDirection
    sequence: int

    def __post_init__(self) -> None:
        _require_uint("epoch", self.epoch, minimum=1)
        _require_uint("src", self.src)
        _require_uint("dst", self.dst)
        if self.src == self.dst:
            raise ValueError("remote transport MessageKey requires src != dst")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("sequence", self.sequence)

    def slot_index(self, depth: int) -> int:
        _require_uint("depth", depth, minimum=1)
        return self.sequence % depth

    def to_dict(self) -> dict[str, object]:
        return {
            "epoch": self.epoch,
            "src": self.src,
            "dst": self.dst,
            "direction": self.direction.value,
            "sequence": self.sequence,
        }


@dataclass(frozen=True, slots=True)
class ControlMessage:
    """Control-plane packet transmitted on the disjoint reserved control channel."""

    kind: ControlMessageKind
    epoch: int
    src: int
    dst: int
    direction: TransferDirection
    sequence: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ControlMessageKind):
            raise ValueError(f"kind must be ControlMessageKind, got {self.kind!r}")
        _require_uint("epoch", self.epoch, minimum=1)
        _require_uint("src", self.src)
        _require_uint("dst", self.dst)
        if self.src == self.dst:
            raise ValueError("ControlMessage requires src != dst")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("sequence", self.sequence)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "epoch": self.epoch,
            "src": self.src,
            "dst": self.dst,
            "direction": self.direction.value,
            "sequence": self.sequence,
        }


@dataclass(frozen=True, slots=True)
class SlotStateCounts:
    """Per-state slot inventory enforcing invariant sum(counts_by_state) == depth."""

    free: int
    reserved: int
    in_flight: int
    ready: int
    consuming: int
    depth: int

    def __post_init__(self) -> None:
        _require_uint("depth", self.depth, minimum=1)
        for label, val in (
            ("free", self.free),
            ("reserved", self.reserved),
            ("in_flight", self.in_flight),
            ("ready", self.ready),
            ("consuming", self.consuming),
        ):
            _require_uint(label, val)
        total = self.free + self.reserved + self.in_flight + self.ready + self.consuming
        if total != self.depth:
            raise ValueError(
                f"slot conservation invariant violated: sum(counts_by_state)={total} != depth={self.depth}"
            )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RuntimeProtocolEvent:
    """Actual runtime-observed protocol event captured during live dual-die execution.

    Carries the real observed message identity ``(epoch, src, dst, direction, sequence)``,
    observing rank, device-clock timestamp, and optional slot/payload/parity evidence so the
    protocol auditor replays real worker histories rather than synthesizing them from final counts.
    """

    kind: RuntimeProtocolEventKind
    epoch: int
    src: int
    dst: int
    direction: TransferDirection
    sequence: int
    rank: int
    timestamp_ns: int
    payload_bytes: int = 0
    slot_idx: int | None = None
    parity_ok: bool | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_RUNTIME_EVENT_KINDS:
            raise ValueError(f"unsupported runtime protocol event kind {self.kind!r}")
        _require_uint("epoch", self.epoch, minimum=1)
        _require_uint("src", self.src)
        _require_uint("dst", self.dst)
        if self.src == self.dst:
            raise ValueError("RuntimeProtocolEvent requires src != dst")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("sequence", self.sequence)
        _require_uint("rank", self.rank)
        _require_uint("timestamp_ns", self.timestamp_ns)
        _require_uint("payload_bytes", self.payload_bytes)
        if self.slot_idx is not None:
            _require_uint("slot_idx", self.slot_idx)
        if self.parity_ok is not None:
            _require_bool("parity_ok", self.parity_ok)

    def message_key(self) -> MessageKey:
        return MessageKey(
            epoch=self.epoch,
            src=self.src,
            dst=self.dst,
            direction=self.direction,
            sequence=self.sequence,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "epoch": self.epoch,
            "src": self.src,
            "dst": self.dst,
            "direction": self.direction.value,
            "sequence": self.sequence,
            "rank": self.rank,
            "timestamp_ns": self.timestamp_ns,
            "payload_bytes": self.payload_bytes,
            "slot_idx": self.slot_idx,
            "parity_ok": self.parity_ok,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RuntimeProtocolEvent:
        kind_raw = _expect_str(raw, "kind")
        kind_typed: RuntimeProtocolEventKind
        if kind_raw == "credit_acquired":
            kind_typed = "credit_acquired"
        elif kind_raw == "send_accepted":
            kind_typed = "send_accepted"
        elif kind_raw == "src_reusable":
            kind_typed = "src_reusable"
        elif kind_raw == "dst_readable":
            kind_typed = "dst_readable"
        elif kind_raw == "compute_started":
            kind_typed = "compute_started"
        elif kind_raw == "compute_completed":
            kind_typed = "compute_completed"
        elif kind_raw == "credit_returned":
            kind_typed = "credit_returned"
        elif kind_raw == "empty_peer_done":
            kind_typed = "empty_peer_done"
        else:
            raise ValueError(f"unsupported runtime protocol event kind {kind_raw!r}")
        slot_raw = _optional_field(raw, "slot_idx", None)
        if slot_raw is not None and type(slot_raw) is not int:
            raise ValueError(f"field 'slot_idx' must be int or null, got {slot_raw!r}")
        parity_raw = _optional_field(raw, "parity_ok", None)
        if parity_raw is not None and type(parity_raw) is not bool:
            raise ValueError(f"field 'parity_ok' must be bool or null, got {parity_raw!r}")
        payload_raw = _optional_field(raw, "payload_bytes", 0)
        if type(payload_raw) is not int:
            raise ValueError(f"field 'payload_bytes' must be int, got {payload_raw!r}")
        return cls(
            kind=kind_typed,
            epoch=_expect_int(raw, "epoch"),
            src=_expect_int(raw, "src"),
            dst=_expect_int(raw, "dst"),
            direction=TransferDirection(_expect_str(raw, "direction")),
            sequence=_expect_int(raw, "sequence"),
            rank=_expect_int(raw, "rank"),
            timestamp_ns=_expect_int(raw, "timestamp_ns"),
            payload_bytes=payload_raw,
            slot_idx=slot_raw,
            parity_ok=parity_raw,
        )


@dataclass(frozen=True, slots=True)
class SlotTransitionEvent:
    """Immutable audit log entry for one state transition on a peer channel slot."""

    key: MessageKey
    slot_idx: int
    from_state: SlotState
    to_state: SlotState
    lifecycle_milestone: SlotLifecycleMilestone
    counts_after: SlotStateCounts

    def __post_init__(self) -> None:
        if not isinstance(self.key, MessageKey):
            raise ValueError("key must be MessageKey")
        _require_uint("slot_idx", self.slot_idx)
        if self.slot_idx >= self.counts_after.depth:
            raise ValueError(f"slot_idx {self.slot_idx} >= depth {self.counts_after.depth}")
        if not isinstance(self.from_state, SlotState) or not isinstance(self.to_state, SlotState):
            raise ValueError("from_state and to_state must be SlotState")
        if self.lifecycle_milestone not in _VALID_MILESTONES:
            raise ValueError(f"unsupported lifecycle_milestone {self.lifecycle_milestone!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key.to_dict(),
            "slot_idx": self.slot_idx,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "lifecycle_milestone": self.lifecycle_milestone,
            "counts_after": self.counts_after.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ChannelAuditSummary:
    """End-of-epoch conservation, drain, and memory-deregistration audit for one peer channel."""

    epoch: int
    src: int
    dst: int
    direction: TransferDirection
    depth: int
    reserved_control_slots: int
    expected_packets: int
    sent_count: int
    arrived_count: int
    consumed_count: int
    returned_credit_count: int
    in_flight_count: int
    empty_peer_completed: bool
    control_messages_delivered: int
    rejected_stale_acks: int
    rejected_cross_epoch: int
    rejected_invalid_sequence: int
    final_slot_counts: SlotStateCounts
    aborted: bool
    memory_safe_to_deregister: bool
    drained_clean: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_uint("epoch", self.epoch, minimum=1)
        _require_uint("src", self.src)
        _require_uint("dst", self.dst)
        if self.src == self.dst:
            raise ValueError("ChannelAuditSummary requires src != dst")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("depth", self.depth, minimum=1)
        _require_uint("reserved_control_slots", self.reserved_control_slots, minimum=1)
        for label, val in (
            ("expected_packets", self.expected_packets),
            ("sent_count", self.sent_count),
            ("arrived_count", self.arrived_count),
            ("consumed_count", self.consumed_count),
            ("returned_credit_count", self.returned_credit_count),
            ("in_flight_count", self.in_flight_count),
            ("control_messages_delivered", self.control_messages_delivered),
            ("rejected_stale_acks", self.rejected_stale_acks),
            ("rejected_cross_epoch", self.rejected_cross_epoch),
            ("rejected_invalid_sequence", self.rejected_invalid_sequence),
        ):
            _require_uint(label, val)
        for label, val in (
            ("empty_peer_completed", self.empty_peer_completed),
            ("aborted", self.aborted),
            ("memory_safe_to_deregister", self.memory_safe_to_deregister),
            ("drained_clean", self.drained_clean),
        ):
            _require_bool(label, val)
        if self.final_slot_counts.depth != self.depth:
            raise ValueError("final_slot_counts.depth must match channel depth")
        if self.drained_clean and not self.memory_safe_to_deregister:
            raise ValueError("drained_clean=True requires memory_safe_to_deregister=True")
        if self.drained_clean and self.final_slot_counts.free != self.depth:
            raise ValueError("drained_clean=True requires all slots returned to FREE")
        for r in self.reasons:
            _require_nonempty_str("reason", r)

    def to_dict(self) -> dict[str, object]:
        return {
            "epoch": self.epoch,
            "src": self.src,
            "dst": self.dst,
            "direction": self.direction.value,
            "depth": self.depth,
            "reserved_control_slots": self.reserved_control_slots,
            "expected_packets": self.expected_packets,
            "sent_count": self.sent_count,
            "arrived_count": self.arrived_count,
            "consumed_count": self.consumed_count,
            "returned_credit_count": self.returned_credit_count,
            "in_flight_count": self.in_flight_count,
            "empty_peer_completed": self.empty_peer_completed,
            "control_messages_delivered": self.control_messages_delivered,
            "rejected_stale_acks": self.rejected_stale_acks,
            "rejected_cross_epoch": self.rejected_cross_epoch,
            "rejected_invalid_sequence": self.rejected_invalid_sequence,
            "final_slot_counts": self.final_slot_counts.to_dict(),
            "aborted": self.aborted,
            "memory_safe_to_deregister": self.memory_safe_to_deregister,
            "drained_clean": self.drained_clean,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class DeviceTimeInterval:
    """Single device-clock execution interval on one rank's unified clock domain."""

    interval_id: str
    rank: int
    stream_kind: IntervalStreamKind
    clock_domain: str
    start_ns: int
    end_ns: int
    causal_group_id: str = "independent"
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str("interval_id", self.interval_id)
        _require_uint("rank", self.rank)
        if self.stream_kind not in _VALID_STREAM_KINDS:
            raise ValueError(f"unsupported stream_kind {self.stream_kind!r}")
        _require_nonempty_str("clock_domain", self.clock_domain)
        _require_uint("start_ns", self.start_ns)
        _require_uint("end_ns", self.end_ns)
        if self.end_ns < self.start_ns:
            raise ValueError(f"end_ns ({self.end_ns}) < start_ns ({self.start_ns}) for {self.interval_id!r}")
        _require_nonempty_str("causal_group_id", self.causal_group_id)
        for dep in self.depends_on:
            _require_nonempty_str("depends_on", dep)
            if dep == self.interval_id:
                raise ValueError(f"interval {self.interval_id!r} cannot depend on itself")

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    def to_dict(self) -> dict[str, object]:
        return {
            "interval_id": self.interval_id,
            "rank": self.rank,
            "stream_kind": self.stream_kind,
            "clock_domain": self.clock_domain,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "causal_group_id": self.causal_group_id,
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DeviceTimeInterval:
        deps_raw = _optional_field(raw, "depends_on", [])
        if not isinstance(deps_raw, list) or not all(isinstance(d, str) for d in deps_raw):
            raise ValueError("depends_on must be a list of strings")
        group_raw = _optional_field(raw, "causal_group_id", "independent")
        if not isinstance(group_raw, str):
            raise ValueError("causal_group_id must be a string")
        sk = _expect_str(raw, "stream_kind")
        if sk == "comm":
            stream_kind: IntervalStreamKind = "comm"
        elif sk == "compute":
            stream_kind = "compute"
        else:
            raise ValueError(f"unsupported stream_kind {sk!r}")
        return cls(
            interval_id=_expect_str(raw, "interval_id"),
            rank=_expect_int(raw, "rank"),
            stream_kind=stream_kind,
            clock_domain=_expect_str(raw, "clock_domain"),
            start_ns=_expect_int(raw, "start_ns"),
            end_ns=_expect_int(raw, "end_ns"),
            causal_group_id=group_raw,
            depends_on=tuple(deps_raw),
        )


@dataclass(frozen=True, slots=True)
class CausalOverlapReport:
    """Exact same-device-clock causal intersection |union(comm) ∩ union(compute)| report.

    Explicitly separates:
    1. ``protocol_correct`` (zero causal violations),
    2. ``overlap_observed`` (independently established ``causal_intersection_ns > 0``), and
    3. ``wall_time_improved`` / ``performance_regressed`` (E2E latency gain vs regression).
    """

    rank: int
    clock_domain: str
    comm_union_ns: int
    compute_union_ns: int
    total_union_ns: int
    causal_intersection_ns: int
    raw_intersection_ns: int
    causal_violation_ns: int
    overlap_fraction_of_min: float
    overlap_fraction_of_comm: float
    zero_overlap: bool
    wall_time_improved: bool | None
    verdict: OverlapVerdict
    protocol_correct: bool = True
    overlap_observed: bool = False
    performance_regressed: bool = False
    overlap_milestone_passed: bool = False

    def __post_init__(self) -> None:
        _require_uint("rank", self.rank)
        _require_nonempty_str("clock_domain", self.clock_domain)
        for label, val in (
            ("comm_union_ns", self.comm_union_ns),
            ("compute_union_ns", self.compute_union_ns),
            ("total_union_ns", self.total_union_ns),
            ("causal_intersection_ns", self.causal_intersection_ns),
            ("raw_intersection_ns", self.raw_intersection_ns),
            ("causal_violation_ns", self.causal_violation_ns),
        ):
            _require_uint(label, val)
        if self.causal_intersection_ns > self.raw_intersection_ns:
            raise ValueError("causal_intersection_ns cannot exceed raw_intersection_ns")
        if self.raw_intersection_ns > min(self.comm_union_ns, self.compute_union_ns):
            raise ValueError("raw_intersection_ns cannot exceed min(comm_union_ns, compute_union_ns)")
        _require_finite_float("overlap_fraction_of_min", self.overlap_fraction_of_min, nonnegative=True)
        _require_finite_float("overlap_fraction_of_comm", self.overlap_fraction_of_comm, nonnegative=True)
        if self.overlap_fraction_of_min > 1.0 + 1e-9 or self.overlap_fraction_of_comm > 1.0 + 1e-9:
            raise ValueError("overlap fractions must lie in [0, 1]")
        _require_bool("zero_overlap", self.zero_overlap)
        if self.zero_overlap != (self.causal_intersection_ns == 0):
            raise ValueError("zero_overlap must match (causal_intersection_ns == 0)")
        if self.wall_time_improved is not None:
            _require_bool("wall_time_improved", self.wall_time_improved)
        _require_bool("protocol_correct", self.protocol_correct)
        _require_bool("overlap_observed", self.overlap_observed)
        _require_bool("performance_regressed", self.performance_regressed)
        _require_bool("overlap_milestone_passed", self.overlap_milestone_passed)
        if self.protocol_correct != (self.causal_violation_ns == 0):
            raise ValueError("protocol_correct must match (causal_violation_ns == 0)")
        if self.overlap_observed != (self.causal_violation_ns == 0 and self.causal_intersection_ns > 0):
            raise ValueError("overlap_observed must match (causal_violation_ns == 0 and causal_intersection_ns > 0)")
        if self.wall_time_improved is True and self.performance_regressed:
            raise ValueError("wall_time_improved=True cannot pair with performance_regressed=True")
        expected_milestone = self.protocol_correct and self.overlap_observed and (not self.performance_regressed)
        if self.overlap_milestone_passed != expected_milestone:
            raise ValueError(
                f"overlap_milestone_passed ({self.overlap_milestone_passed}) contradicts "
                f"(protocol_correct={self.protocol_correct}, overlap_observed={self.overlap_observed}, "
                f"performance_regressed={self.performance_regressed})"
            )
        if self.verdict not in _VALID_OVERLAP_VERDICTS:
            raise ValueError(f"unsupported overlap verdict {self.verdict!r}")
        if self.causal_violation_ns > 0 and self.verdict != "causal_violation":
            raise ValueError("positive causal_violation_ns must emit verdict='causal_violation'")
        if self.zero_overlap and self.causal_violation_ns == 0 and self.verdict != "zero_overlap":
            raise ValueError("zero causal intersection must emit verdict='zero_overlap'")
        if self.verdict == "performance_regression" and not self.performance_regressed:
            raise ValueError("verdict='performance_regression' requires performance_regressed=True")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RankDrainLatencySummary:
    """Slowest-rank P50/P95 latency summary measured strictly after full group drain."""

    stage: ProtocolStage
    dtype: str
    wire_transport_proxy: bool
    world_size: int
    sample_count: int
    per_rank_p50_us: tuple[float, ...]
    per_rank_p95_us: tuple[float, ...]
    slowest_rank_p50_us: float
    slowest_rank_p95_us: float
    full_group_drained: bool
    isolated_comm_slowest_p50_us: float | None = None
    isolated_compute_slowest_p50_us: float | None = None
    overlap_reports: tuple[CausalOverlapReport, ...] = ()
    wire_protocol_active: bool = True
    channel_audits: tuple[ChannelAuditSummary, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.stage, ProtocolStage):
            raise ValueError(f"stage must be ProtocolStage, got {self.stage!r}")
        _require_nonempty_str("dtype", self.dtype)
        _require_bool("wire_transport_proxy", self.wire_transport_proxy)
        _require_uint("world_size", self.world_size, minimum=2)
        _require_uint("sample_count", self.sample_count, minimum=1)
        if len(self.per_rank_p50_us) != self.world_size or len(self.per_rank_p95_us) != self.world_size:
            raise ValueError("per_rank_p50_us and per_rank_p95_us must have length world_size")
        for idx, (p50, p95) in enumerate(zip(self.per_rank_p50_us, self.per_rank_p95_us, strict=True)):
            _require_finite_float(f"per_rank_p50_us[{idx}]", p50, positive=True)
            _require_finite_float(f"per_rank_p95_us[{idx}]", p95, positive=True)
            if p95 + 1e-9 < p50:
                raise ValueError(f"per_rank_p95_us[{idx}] ({p95}) < per_rank_p50_us[{idx}] ({p50})")
        _require_finite_float("slowest_rank_p50_us", self.slowest_rank_p50_us, positive=True)
        _require_finite_float("slowest_rank_p95_us", self.slowest_rank_p95_us, positive=True)
        if self.slowest_rank_p95_us + 1e-9 < self.slowest_rank_p50_us:
            raise ValueError("slowest_rank_p95_us cannot be smaller than slowest_rank_p50_us")
        _require_bool("full_group_drained", self.full_group_drained)
        _require_bool("wire_protocol_active", self.wire_protocol_active)
        if self.isolated_comm_slowest_p50_us is not None:
            _require_finite_float("isolated_comm_slowest_p50_us", self.isolated_comm_slowest_p50_us, positive=True)
        if self.isolated_compute_slowest_p50_us is not None:
            _require_finite_float("isolated_compute_slowest_p50_us", self.isolated_compute_slowest_p50_us, positive=True)
        for audit in self.channel_audits:
            if not isinstance(audit, ChannelAuditSummary):
                raise ValueError(f"channel_audits entries must be ChannelAuditSummary, got {audit!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage.value,
            "dtype": self.dtype,
            "wire_transport_proxy": self.wire_transport_proxy,
            "world_size": self.world_size,
            "sample_count": self.sample_count,
            "per_rank_p50_us": list(self.per_rank_p50_us),
            "per_rank_p95_us": list(self.per_rank_p95_us),
            "slowest_rank_p50_us": self.slowest_rank_p50_us,
            "slowest_rank_p95_us": self.slowest_rank_p95_us,
            "full_group_drained": self.full_group_drained,
            "wire_protocol_active": self.wire_protocol_active,
            "isolated_comm_slowest_p50_us": self.isolated_comm_slowest_p50_us,
            "isolated_compute_slowest_p50_us": self.isolated_compute_slowest_p50_us,
            "overlap_reports": [rep.to_dict() for rep in self.overlap_reports],
            "channel_audits": [audit.to_dict() for audit in self.channel_audits],
        }


@dataclass(frozen=True, slots=True)
class CommFusionStageProgression:
    """Complete Slice 07 protocol report strictly separating sync -> overlap -> low-bit stages."""

    sku: str
    topology: CommTopologyKind
    backend: FabricBackend
    direction: TransferDirection
    world_size: int
    group_epoch: int
    route_conservation: RouteConservationReport
    handshake: HandshakeVerificationResult
    channel_audits: tuple[ChannelAuditSummary, ...]
    sync_baseline_bf16: RankDrainLatencySummary
    overlap_enabled_bf16: RankDrainLatencySummary | None
    low_bit_cutover: RankDrainLatencySummary | None
    overlap_speedup_x: float | None
    low_bit_incremental_speedup_x: float | None
    low_bit_vs_sync_speedup_x: float | None
    numerical_parity_bf16_ok: bool
    numerical_parity_low_bit_ok: bool | None
    passed: bool
    failure_reasons: tuple[str, ...]
    protocol_correct: bool = True
    causal_overlap_observed: bool = False
    performance_improved: bool | None = None
    performance_regressed: bool = False
    verdict: StageProgressionVerdict = "protocol_failed"
    low_bit_channel_audits: tuple[ChannelAuditSummary, ...] = ()
    schema: Literal["mindie.comm-fusion-report/1"] = COMM_FUSION_REPORT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != COMM_FUSION_REPORT_SCHEMA:
            raise ValueError(f"unexpected comm-fusion report schema {self.schema!r}")
        _require_canonical_sku(self.sku)
        if self.topology not in _VALID_TOPOLOGIES:
            raise ValueError(f"unsupported topology {self.topology!r}")
        if not isinstance(self.backend, FabricBackend):
            raise ValueError(f"backend must be FabricBackend, got {self.backend!r}")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("world_size", self.world_size, minimum=2)
        _require_uint("group_epoch", self.group_epoch, minimum=1)
        if self.sync_baseline_bf16.stage is not ProtocolStage.SYNC_BASELINE:
            raise ValueError("sync_baseline_bf16 must have stage=ProtocolStage.SYNC_BASELINE")
        if self.sync_baseline_bf16.dtype.lower() not in ("bf16", "bfloat16"):
            raise ValueError(
                f"sync_baseline_bf16 must be BF16, got {self.sync_baseline_bf16.dtype!r}"
            )
        if self.overlap_enabled_bf16 is not None:
            if self.overlap_enabled_bf16.stage is not ProtocolStage.OVERLAP_ENABLED:
                raise ValueError("overlap_enabled_bf16 must have stage=ProtocolStage.OVERLAP_ENABLED")
            if self.overlap_enabled_bf16.dtype.lower() not in ("bf16", "bfloat16"):
                raise ValueError(
                    "overlap_enabled_bf16 must stay BF16 so overlap gains never conflate with bitwidth reduction"
                )
        if self.low_bit_cutover is not None and self.low_bit_cutover.stage is not ProtocolStage.LOW_BIT_CUTOVER:
            raise ValueError("low_bit_cutover must have stage=ProtocolStage.LOW_BIT_CUTOVER")
        for label, val in (
            ("overlap_speedup_x", self.overlap_speedup_x),
            ("low_bit_incremental_speedup_x", self.low_bit_incremental_speedup_x),
            ("low_bit_vs_sync_speedup_x", self.low_bit_vs_sync_speedup_x),
        ):
            if val is not None:
                _require_finite_float(label, val, positive=True)
        _require_bool("numerical_parity_bf16_ok", self.numerical_parity_bf16_ok)
        if self.numerical_parity_low_bit_ok is not None:
            _require_bool("numerical_parity_low_bit_ok", self.numerical_parity_low_bit_ok)
        _require_bool("passed", self.passed)
        _require_bool("protocol_correct", self.protocol_correct)
        _require_bool("causal_overlap_observed", self.causal_overlap_observed)
        if self.performance_improved is not None:
            _require_bool("performance_improved", self.performance_improved)
        _require_bool("performance_regressed", self.performance_regressed)
        if self.performance_improved is True and self.performance_regressed:
            raise ValueError("performance_improved=True cannot pair with performance_regressed=True")
        if self.verdict not in _VALID_STAGE_PROGRESSION_VERDICTS:
            raise ValueError(f"unsupported stage progression verdict {self.verdict!r}")
        for reason in self.failure_reasons:
            _require_nonempty_str("failure_reason", reason)
        if self.passed and self.failure_reasons:
            raise ValueError("passed=True report cannot carry failure_reasons")
        if not self.passed and not self.failure_reasons:
            raise ValueError("passed=False report must explain at least one failure reason")
        for audit in self.channel_audits:
            if not isinstance(audit, ChannelAuditSummary):
                raise ValueError(f"channel_audits entries must be ChannelAuditSummary, got {audit!r}")
        for audit in self.low_bit_channel_audits:
            if not isinstance(audit, ChannelAuditSummary):
                raise ValueError(f"low_bit_channel_audits entries must be ChannelAuditSummary, got {audit!r}")
        if self.passed:
            if not self.protocol_correct:
                raise ValueError("passed=True requires protocol_correct=True")
            if self.overlap_enabled_bf16 is not None:
                if not self.causal_overlap_observed:
                    raise ValueError("passed=True with overlap_enabled_bf16 requires causal_overlap_observed=True")
                if not self.overlap_enabled_bf16.wire_protocol_active:
                    raise ValueError("passed=True requires overlap_enabled_bf16.wire_protocol_active=True")
            if self.low_bit_cutover is not None:
                if not self.low_bit_cutover.wire_protocol_active:
                    raise ValueError("passed=True requires low_bit_cutover.wire_protocol_active=True")
                if not self.low_bit_channel_audits or not all(
                    a.drained_clean and a.memory_safe_to_deregister for a in self.low_bit_channel_audits
                ):
                    raise ValueError(
                        "passed=True with low_bit_cutover requires clean stage-specific low_bit_channel_audits"
                    )
            if self.performance_regressed:
                raise ValueError("passed=True cannot pair with performance_regressed=True")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "sku": self.sku,
            "topology": self.topology,
            "backend": self.backend.value,
            "direction": self.direction.value,
            "world_size": self.world_size,
            "group_epoch": self.group_epoch,
            "route_conservation": self.route_conservation.to_dict(),
            "handshake": self.handshake.to_dict(),
            "channel_audits": [audit.to_dict() for audit in self.channel_audits],
            "low_bit_channel_audits": [audit.to_dict() for audit in self.low_bit_channel_audits],
            "sync_baseline_bf16": self.sync_baseline_bf16.to_dict(),
            "overlap_enabled_bf16": (
                self.overlap_enabled_bf16.to_dict() if self.overlap_enabled_bf16 is not None else None
            ),
            "low_bit_cutover": (
                self.low_bit_cutover.to_dict() if self.low_bit_cutover is not None else None
            ),
            "overlap_speedup_x": self.overlap_speedup_x,
            "low_bit_incremental_speedup_x": self.low_bit_incremental_speedup_x,
            "low_bit_vs_sync_speedup_x": self.low_bit_vs_sync_speedup_x,
            "numerical_parity_bf16_ok": self.numerical_parity_bf16_ok,
            "numerical_parity_low_bit_ok": self.numerical_parity_low_bit_ok,
            "protocol_correct": self.protocol_correct,
            "causal_overlap_observed": self.causal_overlap_observed,
            "performance_improved": self.performance_improved,
            "performance_regressed": self.performance_regressed,
            "verdict": self.verdict,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True, slots=True)
class CommFusionPlan:
    """Declarative plan for offline dry-run or live 2-die comm-fusion execution."""

    sku: str
    backend: FabricBackend
    direction: TransferDirection
    world_size: int
    group_epoch: int
    rank_map: tuple[int, ...]
    expert_to_rank: tuple[int, ...]
    assignments: tuple[TokenRouteAssignment, ...]
    top_k: int
    hidden_dim: int
    ffn_dim: int
    dtype: str
    low_bit_dtype: str | None
    phase: RouteLedgerPhase
    scale_packs_16b: int
    slot_capacity_bytes: int
    credit_depth: int
    reserved_control_slots: int
    layout: str = "row_major"
    registration_scope: str = "2die_ub"
    schema: Literal["mindie.comm-fusion-plan/1"] = COMM_FUSION_PLAN_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != COMM_FUSION_PLAN_SCHEMA:
            raise ValueError(f"unexpected comm-fusion plan schema {self.schema!r}")
        _require_canonical_sku(self.sku)
        if not isinstance(self.backend, FabricBackend):
            raise ValueError(f"backend must be FabricBackend, got {self.backend!r}")
        if not isinstance(self.direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {self.direction!r}")
        _require_uint("world_size", self.world_size, minimum=2)
        _require_uint("group_epoch", self.group_epoch, minimum=1)
        if len(self.rank_map) != self.world_size or len(set(self.rank_map)) != self.world_size:
            raise ValueError("rank_map must contain world_size distinct physical die IDs")
        for phy_id in self.rank_map:
            _require_uint("rank_map_entry", phy_id)
        if not self.expert_to_rank:
            raise ValueError("expert_to_rank must be non-empty")
        for owner in self.expert_to_rank:
            _require_uint("expert_owner", owner)
            if owner >= self.world_size:
                raise ValueError(f"expert owner rank {owner} >= world_size {self.world_size}")
        _require_uint("top_k", self.top_k, minimum=1)
        _require_uint("hidden_dim", self.hidden_dim, minimum=1)
        _require_uint("ffn_dim", self.ffn_dim, minimum=1)
        _require_nonempty_str("dtype", self.dtype)
        if self.low_bit_dtype is not None:
            _require_nonempty_str("low_bit_dtype", self.low_bit_dtype)
        if self.phase not in _VALID_ROUTE_PHASES:
            raise ValueError(f"unsupported phase {self.phase!r}")
        _require_uint("scale_packs_16b", self.scale_packs_16b)
        _require_uint("slot_capacity_bytes", self.slot_capacity_bytes, minimum=1)
        _require_uint("credit_depth", self.credit_depth, minimum=1)
        _require_uint("reserved_control_slots", self.reserved_control_slots, minimum=1)
        _require_nonempty_str("layout", self.layout)
        _require_nonempty_str("registration_scope", self.registration_scope)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "sku": self.sku,
            "backend": self.backend.value,
            "direction": self.direction.value,
            "world_size": self.world_size,
            "group_epoch": self.group_epoch,
            "rank_map": list(self.rank_map),
            "expert_to_rank": list(self.expert_to_rank),
            "assignments": [
                {
                    "src_rank": a.src_rank,
                    "token_idx": a.token_idx,
                    "expert_ids": list(a.expert_ids),
                }
                for a in self.assignments
            ],
            "top_k": self.top_k,
            "hidden_dim": self.hidden_dim,
            "ffn_dim": self.ffn_dim,
            "dtype": self.dtype,
            "low_bit_dtype": self.low_bit_dtype,
            "phase": self.phase,
            "scale_packs_16b": self.scale_packs_16b,
            "slot_capacity_bytes": self.slot_capacity_bytes,
            "credit_depth": self.credit_depth,
            "reserved_control_slots": self.reserved_control_slots,
            "layout": self.layout,
            "registration_scope": self.registration_scope,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CommFusionPlan:
        schema = _expect_str(raw, "schema")
        if schema != COMM_FUSION_PLAN_SCHEMA:
            raise ValueError(f"expected schema={COMM_FUSION_PLAN_SCHEMA!r}, got {schema!r}")
        rank_map_raw = _require_field(raw, "rank_map")
        expert_map_raw = _require_field(raw, "expert_to_rank")
        assigns_raw = _require_field(raw, "assignments")
        if not isinstance(rank_map_raw, list) or not all(type(x) is int for x in rank_map_raw):
            raise ValueError("rank_map must be a list of ints")
        if not isinstance(expert_map_raw, list) or not all(type(x) is int for x in expert_map_raw):
            raise ValueError("expert_to_rank must be a list of ints")
        if not isinstance(assigns_raw, list):
            raise ValueError("assignments must be a list of TokenRouteAssignment objects")
        assignments: list[TokenRouteAssignment] = []
        for entry in assigns_raw:
            if not isinstance(entry, Mapping):
                raise ValueError("each assignment must be an object")
            eids = _require_field(entry, "expert_ids")
            if not isinstance(eids, list) or not all(type(e) is int for e in eids):
                raise ValueError("expert_ids must be a list of ints")
            assignments.append(
                TokenRouteAssignment(
                    src_rank=_expect_int(entry, "src_rank"),
                    token_idx=_expect_int(entry, "token_idx"),
                    expert_ids=tuple(eids),
                )
            )
        low_bit_raw = _optional_field(raw, "low_bit_dtype", None)
        if low_bit_raw is not None and not isinstance(low_bit_raw, str):
            raise ValueError("low_bit_dtype must be str or null")
        phase_str = _expect_str(raw, "phase")
        if phase_str == "cold_dispatch":
            phase: RouteLedgerPhase = "cold_dispatch"
        elif phase_str == "cached_dispatch":
            phase = "cached_dispatch"
        elif phase_str == "combine":
            phase = "combine"
        else:
            raise ValueError(f"unsupported phase {phase_str!r}")
        layout = _expect_str(raw, "layout") if "layout" in raw else "row_major"
        reg_scope = _expect_str(raw, "registration_scope") if "registration_scope" in raw else "2die_ub"
        return cls(
            sku=_expect_str(raw, "sku"),
            backend=FabricBackend(_expect_str(raw, "backend")),
            direction=TransferDirection(_expect_str(raw, "direction")),
            world_size=_expect_int(raw, "world_size"),
            group_epoch=_expect_int(raw, "group_epoch"),
            rank_map=tuple(rank_map_raw),
            expert_to_rank=tuple(expert_map_raw),
            assignments=tuple(assignments),
            top_k=_expect_int(raw, "top_k"),
            hidden_dim=_expect_int(raw, "hidden_dim"),
            ffn_dim=_expect_int(raw, "ffn_dim"),
            dtype=_expect_str(raw, "dtype"),
            low_bit_dtype=low_bit_raw,
            phase=phase,
            scale_packs_16b=_expect_int(raw, "scale_packs_16b"),
            slot_capacity_bytes=_expect_int(raw, "slot_capacity_bytes"),
            credit_depth=_expect_int(raw, "credit_depth"),
            reserved_control_slots=_expect_int(raw, "reserved_control_slots"),
            layout=layout,
            registration_scope=reg_scope,
        )


def dumps_comm_fusion_plan(plan: CommFusionPlan) -> str:
    """Serialize CommFusionPlan deterministically to canonical UTF-8 JSON."""
    return json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n"


def loads_comm_fusion_plan(text: str) -> CommFusionPlan:
    """Parse CommFusionPlan strictly rejecting duplicate JSON keys and malformed fields."""
    decoded = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(decoded, Mapping):
        raise ValueError("comm-fusion plan JSON must be an object")
    return CommFusionPlan.from_dict(decoded)


def loads_overlap_trace_intervals(text: str) -> tuple[int, float | None, float | None, tuple[DeviceTimeInterval, ...]]:
    """Parse a mindie.comm-fusion-overlap-trace/1 JSON document into typed device-clock intervals."""
    decoded = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(decoded, Mapping):
        raise ValueError("overlap trace JSON must be an object")
    schema = _expect_str(decoded, "schema")
    if schema != COMM_FUSION_OVERLAP_TRACE_SCHEMA:
        raise ValueError(f"expected schema={COMM_FUSION_OVERLAP_TRACE_SCHEMA!r}, got {schema!r}")
    rank = _expect_int(decoded, "rank")
    baseline_us: float | None = None
    overlapped_us: float | None = None
    if "baseline_serial_us" in decoded and decoded["baseline_serial_us"] is not None:
        baseline_us = _expect_float(decoded, "baseline_serial_us")
    if "overlapped_e2e_us" in decoded and decoded["overlapped_e2e_us"] is not None:
        overlapped_us = _expect_float(decoded, "overlapped_e2e_us")
    ivs_raw = _require_field(decoded, "intervals")
    if not isinstance(ivs_raw, list) or not ivs_raw:
        raise ValueError("intervals must be a non-empty list")
    intervals: list[DeviceTimeInterval] = []
    for entry in ivs_raw:
        if not isinstance(entry, Mapping):
            raise ValueError("each interval must be a JSON object")
        intervals.append(DeviceTimeInterval.from_dict(entry))
    return rank, baseline_us, overlapped_us, tuple(intervals)


def dumps_overlap_trace_intervals(
    *,
    rank: int,
    intervals: Sequence[DeviceTimeInterval],
    baseline_serial_us: float | None = None,
    overlapped_e2e_us: float | None = None,
) -> str:
    """Serialize same-device-clock intervals into mindie.comm-fusion-overlap-trace/1 JSON."""
    _require_uint("rank", rank)
    payload: dict[str, object] = {
        "schema": COMM_FUSION_OVERLAP_TRACE_SCHEMA,
        "rank": rank,
        "baseline_serial_us": baseline_serial_us,
        "overlapped_e2e_us": overlapped_e2e_us,
        "intervals": [iv.to_dict() for iv in intervals],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


__all__ = (
    "COMM_FUSION_CAPABILITY_SCHEMA",
    "COMM_FUSION_OVERLAP_TRACE_SCHEMA",
    "COMM_FUSION_PLAN_SCHEMA",
    "COMM_FUSION_PROTOCOL_VERSION",
    "COMM_FUSION_REPORT_SCHEMA",
    "UB_RDMA_ROWS_PER_SQE",
    "UB_RDMA_SQ_WQEBB_LIMIT",
    "CausalOverlapReport",
    "ChannelAuditSummary",
    "CommFusionPlan",
    "CommFusionStageProgression",
    "CommTopologyKind",
    "CompletionSemantic",
    "ControlMessage",
    "ControlMessageKind",
    "DeviceTimeInterval",
    "FabricBackend",
    "FabricBackendCapability",
    "FabricCapabilityMatrix",
    "FabricProbeStatus",
    "HandshakeVerificationResult",
    "IntervalStreamKind",
    "MessageKey",
    "OrderingSemantic",
    "OverlapVerdict",
    "PeerHandshakeOffer",
    "PeerRouteEdgeSummary",
    "ProtocolStage",
    "RankDrainLatencySummary",
    "RegistrationSemantic",
    "RouteConservationReport",
    "RouteLedgerPhase",
    "RuntimeProtocolEvent",
    "RuntimeProtocolEventKind",
    "SlotLifecycleMilestone",
    "SlotState",
    "SlotStateCounts",
    "SlotTransitionEvent",
    "StageProgressionVerdict",
    "TokenRouteAssignment",
    "TransferDirection",
    "dumps_comm_fusion_plan",
    "dumps_overlap_trace_intervals",
    "loads_comm_fusion_plan",
    "loads_overlap_trace_intervals",
)
