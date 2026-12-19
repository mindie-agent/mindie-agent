# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-Python W2 Dual-Die Compute-Comm Fusion Protocol engine (Slice 07).

[Role]
  Implement the control-plane and analytical protocol engine for dual-die
  compute-communication fusion without importing ``torch`` or ``torch_npu``:
  1. Independent canonical-SKU capability modeling for ``UBMEM``, ``URMA``, and ``HCOMM``.
  2. Exact per-token per-destination-rank routing conservation ``U(s, r)`` and
     DeepEP-Ascend separated payload/scale/control/wire/local byte ledgers.
  3. Pre-launch mutual handshake verifying ``send_counts == transpose(recv_counts)``,
     slot capacity, epoch agreement, registration, and reserved control channel.
  4. Per-direction per-peer independent slot & credit finite state machine
     enforcing ``sum(slot_counts_by_state) == depth``, strict message key
     ``(epoch, src, dst, direction, sequence)``, empty-peer completion,
     stale-ACK / cross-epoch fail-closed rejection, and deadlock-free reserved
     control-channel progress.
  5. Same-device-clock causal overlap ``|union(comm) ∩ union(compute)|`` and
     full-group-drain slowest-rank P50/P95 stage progression separating BF16
     sync baseline, BF16 overlap, and independent low-bit cutover.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mindie_agent.contracts.comm_fusion import (
    COMM_FUSION_PROTOCOL_VERSION,
    UB_RDMA_ROWS_PER_SQE,
    UB_RDMA_SQ_WQEBB_LIMIT,
    CausalOverlapReport,
    ChannelAuditSummary,
    CommFusionPlan,
    CommFusionStageProgression,
    CommTopologyKind,
    ControlMessage,
    ControlMessageKind,
    DeviceTimeInterval,
    FabricBackend,
    FabricBackendCapability,
    FabricCapabilityMatrix,
    FabricProbeStatus,
    HandshakeVerificationResult,
    MessageKey,
    OverlapVerdict,
    PeerHandshakeOffer,
    PeerRouteEdgeSummary,
    ProtocolStage,
    RankDrainLatencySummary,
    RouteConservationReport,
    RouteLedgerPhase,
    RuntimeProtocolEvent,
    SlotLifecycleMilestone,
    SlotState,
    SlotStateCounts,
    SlotTransitionEvent,
    StageProgressionVerdict,
    TokenRouteAssignment,
    TransferDirection,
)
from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES
from mindie_agent.contracts.reconciliation import percentile

# Normalized element byte width and wire_transport_proxy flag matching target_kit/distributed_bench.py.
_COMM_DTYPE_SPEC: Mapping[str, tuple[int, bool]] = {
    "bf16": (2, False),
    "bfloat16": (2, False),
    "fp16": (2, False),
    "float16": (2, False),
    "fp32": (4, False),
    "float32": (4, False),
    "int8": (1, False),
    "uint8": (1, False),
    "fp8": (1, True),
    "fp8_e4m3": (1, True),
    "float8_e4m3fn": (1, True),
    "fp8_e5m2": (1, True),
    "float8_e5m2": (1, True),
}

_BACKEND_PREFERENCE_ORDER: tuple[FabricBackend, ...] = (
    FabricBackend.UBMEM,
    FabricBackend.URMA,
    FabricBackend.HCOMM,
)


class ProtocolViolationError(ValueError):
    """Fail-closed protocol violation raised on stale ACK, cross-epoch, or invalid slot/seq transitions."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.detail = message


def align_up(value: int, alignment: int = 32) -> int:
    """Round non-negative integer ``value`` up to the next multiple of power-of-two ``alignment``."""
    if type(value) is not int or value < 0:
        raise ValueError(f"value must be a non-negative int, got {value!r}")
    if type(alignment) is not int or alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power-of-two int, got {alignment!r}")
    return (value + alignment - 1) & ~(alignment - 1)


def comm_dtype_spec(dtype: str) -> tuple[int, bool]:
    """Return ``(element_bytes, wire_transport_proxy)`` for a supported comm dtype."""
    if type(dtype) is not str or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    key = dtype.strip().lower()
    if key not in _COMM_DTYPE_SPEC:
        raise ValueError(f"unsupported comm dtype {dtype!r}; supported: {sorted(_COMM_DTYPE_SPEC)}")
    return _COMM_DTYPE_SPEC[key]


# ---------------------------------------------------------------------------
# 1. Independent SKU & Runtime Fabric Capability Scope (UBMEM | URMA | HCOMM)
# ---------------------------------------------------------------------------


def static_fabric_capabilities(sku: str) -> tuple[FabricBackendCapability, ...]:
    """Return static hardware fabric capability declarations for one exact canonical SKU.

    Hardware support is strictly separated from runtime availability: all hardware-supported
    backends start with ``runtime_available=False`` and ``probe_status='not_probed'`` until
    a real runtime probe verifies them.
    """
    if type(sku) is not str or sku not in CANONICAL_SKU_PROFILES:
        raise ValueError(
            f"sku {sku!r} must be an exact canonical SKU in {sorted(CANONICAL_SKU_PROFILES)} "
            "(family aliases are forbidden)"
        )
    profile = CANONICAL_SKU_PROFILES[sku]
    is_a5_ub = profile.npu_arch == "dav-3510"

    ubmem_cap = FabricBackendCapability(
        backend=FabricBackend.UBMEM,
        sku=sku,
        hardware_supported=is_a5_ub,
        runtime_available=False,
        probe_status="not_probed" if is_a5_ub else "hardware_unsupported",
        registration_semantic="symmetric_ub_window",
        ordering_semantic="ub_load_store_fence",
        completion_semantic="remote_flag_poll",
        supports_zero_copy_put=is_a5_ub,
        supports_device_initiated_doorbell=is_a5_ub,
        requires_host_collective_init=False,
        max_inline_control_bytes=64 if is_a5_ub else 0,
        sq_wqebb_limit=UB_RDMA_SQ_WQEBB_LIMIT if is_a5_ub else 0,
        detail=(
            "Ascend950 Unified Bus symmetric memory window (requires runtime probe)"
            if is_a5_ub
            else f"{sku} ({profile.npu_arch}) lacks Ascend950 UBMEM unified-bus memory fabric"
        ),
    )
    urma_cap = FabricBackendCapability(
        backend=FabricBackend.URMA,
        sku=sku,
        hardware_supported=is_a5_ub,
        runtime_available=False,
        probe_status="not_probed" if is_a5_ub else "hardware_unsupported",
        registration_semantic="urma_jetty_segment",
        ordering_semantic="urma_qp_ordered_cq",
        completion_semantic="cq_drain_and_ack",
        supports_zero_copy_put=is_a5_ub,
        supports_device_initiated_doorbell=is_a5_ub,
        requires_host_collective_init=False,
        max_inline_control_bytes=64 if is_a5_ub else 0,
        sq_wqebb_limit=UB_RDMA_SQ_WQEBB_LIMIT if is_a5_ub else 0,
        detail=(
            "Ascend950 URMA jetty/CQ RDMA segment transport (requires runtime probe)"
            if is_a5_ub
            else f"{sku} ({profile.npu_arch}) lacks Ascend950 URMA jetty fabric"
        ),
    )
    hcomm_cap = FabricBackendCapability(
        backend=FabricBackend.HCOMM,
        sku=sku,
        hardware_supported=True,
        runtime_available=False,
        probe_status="not_probed",
        registration_semantic="hccl_communicator_tensor",
        ordering_semantic="hccl_stream_ordered",
        completion_semantic="stream_event_and_barrier",
        supports_zero_copy_put=False,
        supports_device_initiated_doorbell=False,
        requires_host_collective_init=True,
        max_inline_control_bytes=0,
        sq_wqebb_limit=0,
        detail="HCCL / HCOMM stream-ordered communicator over UB/HCCS/SIO (requires runtime probe)",
    )
    return (ubmem_cap, urma_cap, hcomm_cap)


def resolve_fabric_capability_matrix(
    *,
    sku: str,
    topology: CommTopologyKind,
    visible_die_count: int,
    runtime_probes: Mapping[FabricBackend, tuple[bool, str]] | None = None,
) -> FabricCapabilityMatrix:
    """Combine exact canonical-SKU hardware capabilities with independent per-backend runtime probes."""
    if type(visible_die_count) is not int or visible_die_count < 0:
        raise ValueError(f"visible_die_count must be a non-negative int, got {visible_die_count!r}")
    probes = runtime_probes if runtime_probes is not None else {}
    resolved_caps: list[FabricBackendCapability] = []
    for base_cap in static_fabric_capabilities(sku):
        if base_cap.backend in probes:
            avail, detail = probes[base_cap.backend]
            if type(avail) is not bool:
                raise ValueError(f"probe availability for {base_cap.backend.value} must be bool, got {avail!r}")
            if type(detail) is not str:
                raise ValueError(f"probe detail for {base_cap.backend.value} must be str, got {detail!r}")
            if avail and not base_cap.hardware_supported:
                raise ValueError(
                    f"runtime probe claimed {base_cap.backend.value} available on {sku}, "
                    "which is hardware-unsupported"
                )
            if not base_cap.hardware_supported:
                status: FabricProbeStatus = "hardware_unsupported"
                eff_avail = False
            elif avail:
                status = "verified"
                eff_avail = True
            else:
                status = "unavailable"
                eff_avail = False
            resolved_caps.append(
                FabricBackendCapability(
                    backend=base_cap.backend,
                    sku=base_cap.sku,
                    hardware_supported=base_cap.hardware_supported,
                    runtime_available=eff_avail,
                    probe_status=status,
                    registration_semantic=base_cap.registration_semantic,
                    ordering_semantic=base_cap.ordering_semantic,
                    completion_semantic=base_cap.completion_semantic,
                    supports_zero_copy_put=base_cap.supports_zero_copy_put,
                    supports_device_initiated_doorbell=base_cap.supports_device_initiated_doorbell,
                    requires_host_collective_init=base_cap.requires_host_collective_init,
                    max_inline_control_bytes=base_cap.max_inline_control_bytes,
                    sq_wqebb_limit=base_cap.sq_wqebb_limit,
                    detail=detail or base_cap.detail,
                )
            )
        else:
            resolved_caps.append(base_cap)

    recommended: FabricBackend | None = None
    if visible_die_count >= 2:
        by_backend = {c.backend: c for c in resolved_caps}
        for candidate in _BACKEND_PREFERENCE_ORDER:
            cap = by_backend[candidate]
            if cap.hardware_supported and cap.runtime_available:
                recommended = candidate
                break

    return FabricCapabilityMatrix(
        sku=sku,
        topology=topology,
        visible_die_count=visible_die_count,
        capabilities=tuple(resolved_caps),
        recommended_first_slice_backend=recommended,
    )


def require_backend_available(
    matrix: FabricCapabilityMatrix,
    backend: FabricBackend,
    *,
    require_dual_die: bool = True,
) -> FabricBackendCapability:
    """Fail-closed gate ensuring the explicitly requested backend is hardware-supported and runtime-verified."""
    cap = matrix.for_backend(backend)
    if not cap.hardware_supported:
        raise ValueError(
            f"fabric backend {backend.value} is hardware-unsupported on canonical SKU {matrix.sku}: {cap.detail}"
        )
    if not cap.runtime_available:
        raise ValueError(
            f"fabric backend {backend.value} is unavailable at runtime on {matrix.sku} "
            f"(probe_status={cap.probe_status}): {cap.detail}"
        )
    if require_dual_die and matrix.visible_die_count < 2:
        raise ValueError(
            f"dual-die comm-fusion requires >= 2 visible dies, observed visible_die_count={matrix.visible_die_count}"
        )
    return cap


# ---------------------------------------------------------------------------
# 2. Routing Conservation U(s, r) & DeepEP Byte Ledgers
# ---------------------------------------------------------------------------


def compute_deepep_record_bytes(
    *,
    hidden_dim: int,
    top_k: int,
    dtype: str,
    phase: RouteLedgerPhase,
    scale_packs_16b: int = 0,
) -> tuple[int, int, int, int]:
    """Return ``(logical_payload, align_and_scale, control_header, total_record_bytes)`` per remote token-rank.

    Matches the exact DeepEP-Ascend registered-memory record equations:
    - ``A(x) = align_up(x, 32)``
    - ``cold_dispatch``: ``H * b_act + A(2 * p) + A(A(8 * k) + 4 * k + 4)``
    - ``cached_dispatch``: ``H * b_act + A(2 * p) + A(4 * k)``
    - ``combine``: ``2 * H + A(4 * k)``
    """
    if type(hidden_dim) is not int or hidden_dim < 1:
        raise ValueError(f"hidden_dim must be a positive int, got {hidden_dim!r}")
    if type(top_k) is not int or top_k < 1:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}")
    if type(scale_packs_16b) is not int or scale_packs_16b < 0:
        raise ValueError(f"scale_packs_16b must be a non-negative int, got {scale_packs_16b!r}")
    elem_bytes, _ = comm_dtype_spec(dtype)

    if phase == "cold_dispatch":
        logical_payload = hidden_dim * elem_bytes
        align_and_scale = align_up(2 * scale_packs_16b, 32)
        control_header = align_up(align_up(8 * top_k, 32) + 4 * top_k + 4, 32)
    elif phase == "cached_dispatch":
        logical_payload = hidden_dim * elem_bytes
        align_and_scale = align_up(2 * scale_packs_16b, 32)
        control_header = align_up(4 * top_k, 32)
    elif phase == "combine":
        logical_payload = 2 * hidden_dim
        align_and_scale = 0
        control_header = align_up(4 * top_k, 32)
    else:
        raise ValueError(f"unsupported route ledger phase {phase!r}")

    total_record = logical_payload + align_and_scale + control_header
    return logical_payload, align_and_scale, control_header, total_record


def compute_deepep_sqes_and_wqebbs(remote_rows: int) -> tuple[int, int]:
    """Return ``(sqe_count, wqebb_count)`` for ``remote_rows`` sent to one peer under DeepEP WQEBB framing."""
    if type(remote_rows) is not int or remote_rows < 0:
        raise ValueError(f"remote_rows must be a non-negative int, got {remote_rows!r}")
    if remote_rows == 0:
        return 0, 0
    sqes = (remote_rows + UB_RDMA_ROWS_PER_SQE - 1) // UB_RDMA_ROWS_PER_SQE
    wqebbs = 0
    remaining = remote_rows
    while remaining > 0:
        m = min(remaining, UB_RDMA_ROWS_PER_SQE)
        data_wqebbs = (48 + 32 * m + 63) // 64
        wqebbs += data_wqebbs + 4
        remaining -= m
    return sqes, wqebbs


def compute_route_conservation(
    *,
    world_size: int,
    expert_to_rank: Sequence[int],
    assignments: Sequence[TokenRouteAssignment],
    top_k: int,
    hidden_dim: int,
    dtype: str,
    phase: RouteLedgerPhase = "cold_dispatch",
    scale_packs_16b: int = 0,
) -> RouteConservationReport:
    """Compute exact per-token per-destination-rank deduplicated packet counts U(s, r) and byte ledgers."""
    if type(world_size) is not int or world_size < 2:
        raise ValueError(f"world_size must be an integer >= 2, got {world_size!r}")
    if not expert_to_rank:
        raise ValueError("expert_to_rank must be non-empty")
    num_experts = len(expert_to_rank)
    for eid, owner in enumerate(expert_to_rank):
        if type(owner) is not int or not (0 <= owner < world_size):
            raise ValueError(f"expert_to_rank[{eid}]={owner!r} out of range [0, {world_size})")
    if type(top_k) is not int or top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    _elem_bytes, wire_proxy = comm_dtype_spec(dtype)
    logical_b, scale_b, ctrl_b, record_b = compute_deepep_record_bytes(
        hidden_dim=hidden_dim,
        top_k=top_k,
        dtype=dtype,
        phase=phase,
        scale_packs_16b=scale_packs_16b,
    )

    seen_token_keys: set[tuple[int, int]] = set()
    # edge_token_lanes[(s, r)][token_idx] = list of matching top-k lane indices
    edge_token_lanes: dict[tuple[int, int], dict[int, list[int]]] = {
        (s, r): {} for s in range(world_size) for r in range(world_size)
    }

    for item in assignments:
        if not isinstance(item, TokenRouteAssignment):
            raise ValueError(f"assignment must be TokenRouteAssignment, got {item!r}")
        if item.src_rank >= world_size:
            raise ValueError(f"assignment src_rank {item.src_rank} >= world_size {world_size}")
        if len(item.expert_ids) != top_k:
            raise ValueError(
                f"token ({item.src_rank}, {item.token_idx}) selected {len(item.expert_ids)} experts, "
                f"expected top_k={top_k}"
            )
        tkey = (item.src_rank, item.token_idx)
        if tkey in seen_token_keys:
            raise ValueError(f"duplicate TokenRouteAssignment for (src_rank={item.src_rank}, token_idx={item.token_idx})")
        seen_token_keys.add(tkey)
        for lane_idx, eid in enumerate(item.expert_ids):
            if eid >= num_experts:
                raise ValueError(f"expert_id {eid} >= num_experts {num_experts}")
            dst_rank = expert_to_rank[eid]
            edge_token_lanes[(item.src_rank, dst_rank)].setdefault(item.token_idx, []).append(lane_idx)

    edges: list[PeerRouteEdgeSummary] = []
    send_matrix = [[0 for _ in range(world_size)] for _ in range(world_size)]
    expanded_matrix = [[0 for _ in range(world_size)] for _ in range(world_size)]

    total_remote_wire = 0
    total_remote_expanded = 0
    total_local_expanded = 0
    total_logical = 0
    total_scale = 0
    total_ctrl = 0
    total_wire = 0
    total_local_reorder = 0
    total_sqes = 0
    total_wqebbs = 0

    for s in range(world_size):
        for r in range(world_size):
            tok_map = edge_token_lanes[(s, r)]
            is_local = s == r
            unique_tokens = len(tok_map)
            expanded_rows = sum(len(lanes) for lanes in tok_map.values())
            last_lanes = tuple((tok_idx, lanes[-1]) for tok_idx, lanes in sorted(tok_map.items()))
            expanded_matrix[s][r] = expanded_rows

            if is_local:
                remote_pkts = 0
                combine_pkts = 0
                edge_logical = unique_tokens * logical_b
                edge_scale = 0
                edge_ctrl = 0
                edge_wire = 0
                edge_local_reorder = expanded_rows * logical_b
                total_local_expanded += expanded_rows
            else:
                remote_pkts = unique_tokens
                combine_pkts = unique_tokens
                send_matrix[s][r] = remote_pkts
                edge_logical = remote_pkts * logical_b
                edge_scale = remote_pkts * scale_b
                edge_ctrl = remote_pkts * ctrl_b
                edge_wire = remote_pkts * record_b
                edge_local_reorder = expanded_rows * logical_b
                total_remote_wire += remote_pkts
                total_remote_expanded += expanded_rows
                sqes, wqebbs = compute_deepep_sqes_and_wqebbs(remote_pkts)
                total_sqes += sqes
                total_wqebbs += wqebbs

            total_logical += edge_logical
            total_scale += edge_scale
            total_ctrl += edge_ctrl
            total_wire += edge_wire
            total_local_reorder += edge_local_reorder

            edges.append(
                PeerRouteEdgeSummary(
                    src_rank=s,
                    dst_rank=r,
                    is_local=is_local,
                    unique_tokens=unique_tokens,
                    expanded_expert_rows=expanded_rows,
                    remote_wire_packets=remote_pkts,
                    combine_return_packets=combine_pkts,
                    last_matching_lane_by_token=last_lanes,
                    logical_payload_bytes=edge_logical,
                    align_and_scale_bytes=edge_scale,
                    control_header_bytes=edge_ctrl,
                    wire_transfer_bytes=edge_wire,
                    local_reorder_bytes=edge_local_reorder,
                )
            )

    return RouteConservationReport(
        world_size=world_size,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        dtype=dtype.strip().lower(),
        wire_transport_proxy=wire_proxy,
        phase=phase,
        scale_packs_16b=scale_packs_16b,
        record_bytes_per_packet=record_b,
        edges=tuple(edges),
        send_counts_matrix=tuple(tuple(row) for row in send_matrix),
        expanded_rows_matrix=tuple(tuple(row) for row in expanded_matrix),
        total_remote_wire_packets=total_remote_wire,
        total_remote_expanded_rows=total_remote_expanded,
        total_local_expanded_rows=total_local_expanded,
        total_logical_payload_bytes=total_logical,
        total_align_and_scale_bytes=total_scale,
        total_control_header_bytes=total_ctrl,
        total_wire_transfer_bytes=total_wire,
        total_local_reorder_bytes=total_local_reorder,
        dedup_savings_packets=total_remote_expanded - total_remote_wire,
        sqes_required_total=total_sqes,
        wqebbs_required_total=total_wqebbs,
        within_sq_wqebb_limit=(total_wqebbs <= UB_RDMA_SQ_WQEBB_LIMIT),
    )


def minimal_dedup_counterexample_plans(
    *,
    hidden_dim: int = 7168,
    dtype: str = "bf16",
    phase: RouteLedgerPhase = "cold_dispatch",
) -> tuple[RouteConservationReport, RouteConservationReport]:
    """Construct the canonical minimal counterexample proving expert totals cannot recover wire packets.

    2 ranks, 4 experts (experts 0,1 on rank 0; experts 2,3 on rank 1), 2 tokens on rank 0, top_k=2:
    - Plan A: token 0 -> (0, 1) [2 local], token 1 -> (2, 3) [2 remote].
      Per-expert totals = (1, 1, 1, 1), remote expanded rows = 2, deduplicated wire packets U(0, 1) = 1.
    - Plan B: token 0 -> (0, 2) [1 local, 1 remote], token 1 -> (1, 3) [1 local, 1 remote].
      Per-expert totals = (1, 1, 1, 1), remote expanded rows = 2, deduplicated wire packets U(0, 1) = 2.
    """
    expert_to_rank = (0, 0, 1, 1)
    plan_a = compute_route_conservation(
        world_size=2,
        expert_to_rank=expert_to_rank,
        assignments=(
            TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 1)),
            TokenRouteAssignment(src_rank=0, token_idx=1, expert_ids=(2, 3)),
        ),
        top_k=2,
        hidden_dim=hidden_dim,
        dtype=dtype,
        phase=phase,
    )
    plan_b = compute_route_conservation(
        world_size=2,
        expert_to_rank=expert_to_rank,
        assignments=(
            TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 2)),
            TokenRouteAssignment(src_rank=0, token_idx=1, expert_ids=(1, 3)),
        ),
        top_k=2,
        hidden_dim=hidden_dim,
        dtype=dtype,
        phase=phase,
    )
    return plan_a, plan_b


# ---------------------------------------------------------------------------
# 3. Pre-Launch Mutual Handshake & Per-Direction Per-Peer Slot/Credit FSM
# ---------------------------------------------------------------------------


def build_handshake_offers_from_route(
    route: RouteConservationReport,
    *,
    group_epoch: int,
    rank_map: Sequence[int],
    backend: FabricBackend,
    sku: str,
    direction: TransferDirection,
    slot_capacity_bytes: int,
    credit_depth: int,
    reserved_control_slots: int = 2,
    layout: str = "row_major",
    registration_scope: str = "2die_ub",
    memory_registered: bool = True,
    completion_probe_ok: bool = True,
) -> tuple[PeerHandshakeOffer, ...]:
    """Derive exact mutually consistent pre-launch handshake offers from a RouteConservationReport."""
    ws = route.world_size
    rm = tuple(rank_map)
    offers: list[PeerHandshakeOffer] = []
    for r in range(ws):
        send_row = route.send_counts_matrix[r]
        recv_col = tuple(route.send_counts_matrix[s][r] for s in range(ws))
        offers.append(
            PeerHandshakeOffer(
                rank=r,
                world_size=ws,
                group_epoch=group_epoch,
                rank_map=rm,
                protocol_version=COMM_FUSION_PROTOCOL_VERSION,
                backend=backend,
                sku=sku,
                direction=direction,
                dtype=route.dtype,
                layout=layout,
                slot_capacity_bytes=slot_capacity_bytes,
                credit_depth=credit_depth,
                reserved_control_slots=reserved_control_slots,
                send_counts=send_row,
                recv_counts=recv_col,
                memory_registered=memory_registered,
                registration_scope=registration_scope,
                completion_probe_ok=completion_probe_ok,
            )
        )
    return tuple(offers)


def verify_prelaunch_handshake(
    offers: Sequence[PeerHandshakeOffer],
    *,
    capabilities: FabricCapabilityMatrix | None = None,
    required_payload_bytes: int | None = None,
) -> HandshakeVerificationResult:
    """Verify pre-launch mutual agreement across all ranks before entering the data phase.

    Checks rank completeness, epoch/protocol/backend/SKU/layout/capacity/depth agreement,
    ``send_counts == transpose(recv_counts)`` (explicitly allowing valid asymmetric routing),
    reserved control channel presence, memory registration, completion probe, and backend capability.
    """
    if not offers:
        raise ValueError("verify_prelaunch_handshake requires at least one PeerHandshakeOffer")
    if required_payload_bytes is not None and (type(required_payload_bytes) is not int or required_payload_bytes < 1):
        raise ValueError(f"required_payload_bytes must be a positive int, got {required_payload_bytes!r}")

    ref = offers[0]
    reasons: list[str] = []

    by_rank: dict[int, PeerHandshakeOffer] = {}
    for offer in offers:
        if offer.rank in by_rank:
            reasons.append(f"duplicate_rank:{offer.rank}")
        else:
            by_rank[offer.rank] = offer

    expected_ranks = set(range(ref.world_size))
    missing_ranks = sorted(expected_ranks - set(by_rank.keys()))
    extra_ranks = sorted(set(by_rank.keys()) - expected_ranks)
    if missing_ranks:
        reasons.append(f"missing_ranks:{missing_ranks}")
    if extra_ranks:
        reasons.append(f"unexpected_ranks:{extra_ranks}")

    for offer in offers:
        if offer.world_size != ref.world_size:
            reasons.append(f"world_size_mismatch:rank={offer.rank}")
        if offer.group_epoch != ref.group_epoch:
            reasons.append(f"epoch_mismatch:rank={offer.rank}:expected={ref.group_epoch}:got={offer.group_epoch}")
        if offer.rank_map != ref.rank_map:
            reasons.append(f"rank_map_mismatch:rank={offer.rank}")
        if offer.protocol_version != ref.protocol_version:
            reasons.append(f"protocol_version_mismatch:rank={offer.rank}")
        if offer.backend is not ref.backend:
            reasons.append(f"backend_mismatch:rank={offer.rank}")
        if offer.sku != ref.sku:
            reasons.append(f"sku_mismatch:rank={offer.rank}")
        if offer.direction is not ref.direction:
            reasons.append(f"direction_mismatch:rank={offer.rank}")
        if offer.dtype != ref.dtype:
            reasons.append(f"dtype_mismatch:rank={offer.rank}")
        if offer.layout != ref.layout:
            reasons.append(f"layout_mismatch:rank={offer.rank}")
        if offer.slot_capacity_bytes != ref.slot_capacity_bytes:
            reasons.append(f"slot_capacity_mismatch:rank={offer.rank}")
        if offer.credit_depth != ref.credit_depth:
            reasons.append(f"credit_depth_mismatch:rank={offer.rank}")
        if offer.reserved_control_slots != ref.reserved_control_slots:
            reasons.append(f"reserved_control_slots_mismatch:rank={offer.rank}")
        if offer.reserved_control_slots < 1:
            reasons.append(f"reserved_control_channel_missing:rank={offer.rank}")
        if offer.registration_scope != ref.registration_scope:
            reasons.append(f"registration_scope_mismatch:rank={offer.rank}")
        if not offer.memory_registered:
            reasons.append(f"memory_not_registered:rank={offer.rank}")
        if not offer.completion_probe_ok:
            reasons.append(f"completion_probe_failed:rank={offer.rank}")
        if offer.send_counts[offer.rank] != 0:
            reasons.append(f"nonzero_self_send_count:rank={offer.rank}")
        if offer.recv_counts[offer.rank] != 0:
            reasons.append(f"nonzero_self_recv_count:rank={offer.rank}")
        if required_payload_bytes is not None and offer.slot_capacity_bytes < required_payload_bytes:
            reasons.append(
                f"capacity_exceeded:rank={offer.rank}:slot={offer.slot_capacity_bytes}<required={required_payload_bytes}"
            )

    if capabilities is not None:
        if capabilities.sku != ref.sku:
            reasons.append(f"capability_sku_mismatch:matrix={capabilities.sku}:offer={ref.sku}")
        else:
            cap = capabilities.for_backend(ref.backend)
            if not cap.hardware_supported:
                reasons.append(f"backend_hardware_unsupported:{ref.backend.value}:{ref.sku}")
            elif not cap.runtime_available:
                reasons.append(f"backend_runtime_unavailable:{ref.backend.value}:{cap.probe_status}")
            if capabilities.visible_die_count < ref.world_size:
                reasons.append(
                    f"insufficient_visible_dies:visible={capabilities.visible_die_count}<world_size={ref.world_size}"
                )

    is_asymmetric = False
    empty_peer_edges: list[tuple[int, int]] = []
    if not missing_ranks and not extra_ranks and len(by_rank) == ref.world_size:
        for s in range(ref.world_size):
            for r in range(ref.world_size):
                if s == r:
                    continue
                s_send_r = by_rank[s].send_counts[r]
                r_recv_s = by_rank[r].recv_counts[s]
                if s_send_r != r_recv_s:
                    reasons.append(
                        f"send_recv_transpose_mismatch:edge={s}->{r}:send={s_send_r}!=recv={r_recv_s}"
                    )
                r_send_s = by_rank[r].send_counts[s]
                if s_send_r != r_send_s:
                    is_asymmetric = True
                if s_send_r == 0 and r_recv_s == 0:
                    empty_peer_edges.append((s, r))

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return HandshakeVerificationResult(
        accepted=(len(dedup_reasons) == 0),
        group_epoch=ref.group_epoch,
        world_size=ref.world_size,
        backend=ref.backend,
        sku=ref.sku,
        reasons=dedup_reasons,
        is_asymmetric=is_asymmetric,
        empty_peer_edges=tuple(empty_peer_edges),
    )


@dataclass(slots=True)
class _SlotRecord:
    slot_idx: int
    state: SlotState = SlotState.FREE
    active_key: MessageKey | None = None
    payload_bytes: int = 0
    src_reusable: bool = True
    dst_readable: bool = False


class PeerChannelStateMachine:
    """Independent per-direction per-peer slot & credit state machine with reserved control channel.

    Enforces:
    - ``sum(slot_counts_by_state) == depth`` at initialization and after every state transition.
    - Strict message identity ``(epoch, src, dst, direction, sequence)`` with ``slot = sequence % depth``.
    - Strict transition chain ``free -> reserved -> in_flight -> ready -> consuming -> free``.
    - Distinct tracking of send acceptance, source-buffer reusability, destination readability,
      compute consumption, and credit return.
    - Fail-closed rejection of stale ACKs, duplicate completions, invalid sequences, and cross-epoch data.
    - Disjoint reserved control channel preventing credit deadlock even when 100% of data slots are busy.
    - Explicit empty-peer completion protocol for valid asymmetric routing with 0 tokens on an edge.
    """

    def __init__(
        self,
        *,
        epoch: int,
        src: int,
        dst: int,
        direction: TransferDirection,
        depth: int,
        slot_capacity_bytes: int,
        expected_packets: int,
        reserved_control_slots: int = 2,
    ) -> None:
        if type(epoch) is not int or epoch < 1:
            raise ValueError(f"epoch must be >= 1, got {epoch!r}")
        if type(src) is not int or src < 0 or type(dst) is not int or dst < 0 or src == dst:
            raise ValueError(f"src and dst must be distinct non-negative ints, got ({src!r}, {dst!r})")
        if not isinstance(direction, TransferDirection):
            raise ValueError(f"direction must be TransferDirection, got {direction!r}")
        if type(depth) is not int or depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth!r}")
        if type(slot_capacity_bytes) is not int or slot_capacity_bytes < 1:
            raise ValueError(f"slot_capacity_bytes must be >= 1, got {slot_capacity_bytes!r}")
        if type(expected_packets) is not int or expected_packets < 0:
            raise ValueError(f"expected_packets must be >= 0, got {expected_packets!r}")
        if type(reserved_control_slots) is not int or reserved_control_slots < 1:
            raise ValueError(
                f"reserved_control_slots must be >= 1 to prevent credit deadlock, got {reserved_control_slots!r}"
            )

        self.epoch = epoch
        self.src = src
        self.dst = dst
        self.direction = direction
        self.depth = depth
        self.slot_capacity_bytes = slot_capacity_bytes
        self.expected_packets = expected_packets
        self.reserved_control_slots = reserved_control_slots

        self._slots: list[_SlotRecord] = [_SlotRecord(slot_idx=i) for i in range(depth)]
        self._available_credits: int = depth
        self._next_reserve_seq: int = 0
        self._next_arrival_seq: int = 0
        self._sent_count: int = 0
        self._arrived_count: int = 0
        self._consumed_count: int = 0
        self._returned_credit_count: int = 0
        self._retired_sequences: set[int] = set()
        self._empty_peer_completed: bool = False
        self._aborted: bool = False
        self._abort_reason: str = ""

        # Disjoint reserved control queue (never competes with data credits) plus a dedicated
        # emergency abort slot so EPOCH_ABORT is never dropped even when the control queue is full.
        self._control_queue: deque[ControlMessage] = deque()
        self._abort_control_msg: ControlMessage | None = None
        self._control_delivered: int = 0

        self._rejected_stale_acks: int = 0
        self._rejected_cross_epoch: int = 0
        self._rejected_invalid_sequence: int = 0
        self._transitions: list[SlotTransitionEvent] = []

    @property
    def available_credits(self) -> int:
        return self._available_credits

    @property
    def transitions(self) -> tuple[SlotTransitionEvent, ...]:
        return tuple(self._transitions)

    @property
    def pending_control_messages(self) -> int:
        return len(self._control_queue) + (1 if self._abort_control_msg is not None else 0)

    def counts(self) -> SlotStateCounts:
        by_state = {state: 0 for state in SlotState}
        for rec in self._slots:
            by_state[rec.state] += 1
        return SlotStateCounts(
            free=by_state[SlotState.FREE],
            reserved=by_state[SlotState.RESERVED],
            in_flight=by_state[SlotState.IN_FLIGHT],
            ready=by_state[SlotState.READY],
            consuming=by_state[SlotState.CONSUMING],
            depth=self.depth,
        )

    def _validate_message_identity(self, key: MessageKey, *, is_ack: bool = False) -> None:
        if key.epoch != self.epoch:
            self._rejected_cross_epoch += 1
            raise ProtocolViolationError(
                "CROSS_EPOCH_REJECTED",
                f"channel ({self.src}->{self.dst}, {self.direction.value}) epoch={self.epoch} "
                f"rejected message from epoch={key.epoch} seq={key.sequence}",
            )
        if key.src != self.src or key.dst != self.dst or key.direction is not self.direction:
            if is_ack:
                self._rejected_stale_acks += 1
            else:
                self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "WRONG_PEER_OR_DIRECTION",
                f"expected ({self.src}->{self.dst}, {self.direction.value}), "
                f"got ({key.src}->{key.dst}, {key.direction.value})",
            )

    def _record_transition(
        self,
        key: MessageKey,
        slot_idx: int,
        from_state: SlotState,
        to_state: SlotState,
        milestone: SlotLifecycleMilestone,
    ) -> SlotTransitionEvent:
        counts_after = self.counts()
        if counts_after.free != self._available_credits:
            raise ProtocolViolationError(
                "CREDIT_CONSERVATION_MISMATCH",
                f"free slots ({counts_after.free}) != available_credits ({self._available_credits})",
            )
        ev = SlotTransitionEvent(
            key=key,
            slot_idx=slot_idx,
            from_state=from_state,
            to_state=to_state,
            lifecycle_milestone=milestone,
            counts_after=counts_after,
        )
        self._transitions.append(ev)
        return ev

    def acquire_credit(self, key: MessageKey, *, payload_bytes: int) -> SlotTransitionEvent:
        """Reserve one credit and transition slot ``sequence % depth`` from FREE -> RESERVED."""
        self._validate_message_identity(key)
        if self._aborted:
            raise ProtocolViolationError("CHANNEL_ABORTED", f"cannot reserve after abort: {self._abort_reason}")
        if self.expected_packets == 0:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "EMPTY_PEER_DATA_REJECTED",
                "expected_packets==0 channel accepts only complete_empty_peer(), not data sends",
            )
        if type(payload_bytes) is not int or payload_bytes < 1 or payload_bytes > self.slot_capacity_bytes:
            raise ProtocolViolationError(
                "PAYLOAD_CAPACITY_EXCEEDED",
                f"payload_bytes={payload_bytes} outside [1, {self.slot_capacity_bytes}]",
            )
        if key.sequence != self._next_reserve_seq or key.sequence >= self.expected_packets:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "INVALID_SEQUENCE",
                f"expected next sequence {self._next_reserve_seq} (< {self.expected_packets}), got {key.sequence}",
            )
        if self._available_credits <= 0:
            raise ProtocolViolationError(
                "NO_DATA_CREDIT",
                f"all {self.depth} data slots are occupied; drain via reserved control channel before reserving",
            )
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.state is not SlotState.FREE:
            raise ProtocolViolationError(
                "SLOT_NOT_FREE",
                f"slot {slot_idx} is in state {rec.state.value}, cannot reserve for seq={key.sequence}",
            )
        rec.state = SlotState.RESERVED
        rec.active_key = key
        rec.payload_bytes = payload_bytes
        rec.src_reusable = False
        rec.dst_readable = False
        self._available_credits -= 1
        self._next_reserve_seq += 1
        return self._record_transition(key, slot_idx, SlotState.FREE, SlotState.RESERVED, "credit_acquired")

    def post_send(self, key: MessageKey) -> SlotTransitionEvent:
        """Issue transport send (RESERVED -> IN_FLIGHT); source buffer remains pinned until src_reusable."""
        self._validate_message_identity(key)
        if self._aborted:
            raise ProtocolViolationError("CHANNEL_ABORTED", f"cannot post send after abort: {self._abort_reason}")
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.state is not SlotState.RESERVED or rec.active_key != key:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "INVALID_SEND_TRANSITION",
                f"slot {slot_idx} state={rec.state.value} active={rec.active_key} cannot post_send({key})",
            )
        rec.state = SlotState.IN_FLIGHT
        self._sent_count += 1
        return self._record_transition(key, slot_idx, SlotState.RESERVED, SlotState.IN_FLIGHT, "send_accepted")

    def mark_source_reusable(self, key: MessageKey) -> SlotTransitionEvent:
        """Record distinct source-buffer reusability milestone while packet is IN_FLIGHT or READY."""
        self._validate_message_identity(key)
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.active_key != key or rec.state not in (SlotState.IN_FLIGHT, SlotState.READY):
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "INVALID_SOURCE_REUSE_STATE",
                f"slot {slot_idx} state={rec.state.value} active={rec.active_key} cannot mark source reusable for {key}",
            )
        rec.src_reusable = True
        return self._record_transition(key, slot_idx, rec.state, rec.state, "src_reusable")

    def deliver_arrival(self, key: MessageKey) -> SlotTransitionEvent:
        """Confirm destination visibility and transition IN_FLIGHT -> READY."""
        self._validate_message_identity(key)
        if key.sequence in self._retired_sequences:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "DUPLICATE_RETIRED_PACKET",
                f"sequence {key.sequence} was already completed and retired in epoch {self.epoch}",
            )
        if key.sequence != self._next_arrival_seq:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "OUT_OF_ORDER_OR_UNKNOWN_ARRIVAL",
                f"expected arrival sequence {self._next_arrival_seq}, got {key.sequence}",
            )
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.state is not SlotState.IN_FLIGHT or rec.active_key != key:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "INVALID_ARRIVAL_STATE",
                f"slot {slot_idx} state={rec.state.value} active={rec.active_key} cannot accept arrival {key}",
            )
        rec.state = SlotState.READY
        rec.src_reusable = True
        rec.dst_readable = True
        self._arrived_count += 1
        self._next_arrival_seq += 1
        return self._record_transition(key, slot_idx, SlotState.IN_FLIGHT, SlotState.READY, "dst_readable")

    def begin_consume(self, key: MessageKey) -> SlotTransitionEvent:
        """Begin downstream compute consumption (READY -> CONSUMING) only after visibility."""
        self._validate_message_identity(key)
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.state is not SlotState.READY or rec.active_key != key or not rec.dst_readable:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "INVALID_CONSUME_STATE",
                f"slot {slot_idx} state={rec.state.value} active={rec.active_key} not READY for consume {key}",
            )
        rec.state = SlotState.CONSUMING
        return self._record_transition(key, slot_idx, SlotState.READY, SlotState.CONSUMING, "compute_started")

    def enqueue_control(self, message: ControlMessage) -> None:
        """Enqueue a control-plane message on the disjoint reserved control channel.

        Succeeds even when 100% of data slots are occupied (``available_credits == 0``),
        preventing credit deadlock.
        """
        if message.epoch != self.epoch:
            self._rejected_cross_epoch += 1
            raise ProtocolViolationError(
                "CROSS_EPOCH_CONTROL_REJECTED",
                f"control message epoch={message.epoch} != channel epoch={self.epoch}",
            )
        if message.src != self.src or message.dst != self.dst or message.direction is not self.direction:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "WRONG_PEER_OR_DIRECTION",
                f"control message peer/dir mismatch: expected ({self.src}->{self.dst}, {self.direction.value})",
            )
        if len(self._control_queue) >= self.reserved_control_slots:
            raise ProtocolViolationError(
                "CONTROL_QUEUE_FULL",
                f"reserved control channel capacity ({self.reserved_control_slots}) reached; poll control messages",
            )
        self._control_queue.append(message)

    def poll_control(self) -> ControlMessage | None:
        """Pop the next pending control message in strict FIFO order (draining abort slot last)."""
        if self._control_queue:
            msg = self._control_queue.popleft()
            self._control_delivered += 1
            return msg
        if self._abort_control_msg is not None:
            msg = self._abort_control_msg
            self._abort_control_msg = None
            self._control_delivered += 1
            return msg
        return None

    def drain_control(self) -> tuple[ControlMessage, ...]:
        """Drain and return all pending reserved-control messages in strict FIFO order."""
        drained: list[ControlMessage] = []
        while True:
            msg = self.poll_control()
            if msg is None:
                break
            drained.append(msg)
        return tuple(drained)

    def complete_consume_and_return_credit(
        self,
        key: MessageKey,
        *,
        via_reserved_control: bool = True,
    ) -> SlotTransitionEvent:
        """Complete consumption and return credit (CONSUMING -> FREE), rejecting stale/cross-epoch ACKs.

        When ``via_reserved_control=True``, enqueues ``CREDIT_RETURN`` onto the reserved control
        FIFO without disturbing any previously queued control messages; callers pump delivery via
        ``poll_control()`` or ``drain_control()``.
        """
        self._validate_message_identity(key, is_ack=True)
        if key.sequence in self._retired_sequences:
            self._rejected_stale_acks += 1
            raise ProtocolViolationError(
                "STALE_ACK_REJECTED",
                f"duplicate/stale credit ACK for already retired sequence {key.sequence} in epoch {self.epoch}",
            )
        slot_idx = key.slot_index(self.depth)
        rec = self._slots[slot_idx]
        if rec.state is not SlotState.CONSUMING or rec.active_key != key:
            self._rejected_stale_acks += 1
            raise ProtocolViolationError(
                "STALE_OR_INVALID_ACK",
                f"slot {slot_idx} state={rec.state.value} active={rec.active_key} rejected ACK for {key}",
            )
        if via_reserved_control:
            ctrl = ControlMessage(
                kind=ControlMessageKind.CREDIT_RETURN,
                epoch=self.epoch,
                src=self.src,
                dst=self.dst,
                direction=self.direction,
                sequence=key.sequence,
            )
            self.enqueue_control(ctrl)

        rec.state = SlotState.FREE
        rec.active_key = None
        rec.payload_bytes = 0
        rec.src_reusable = True
        rec.dst_readable = False
        self._available_credits += 1
        self._consumed_count += 1
        self._returned_credit_count += 1
        self._retired_sequences.add(key.sequence)
        return self._record_transition(key, slot_idx, SlotState.CONSUMING, SlotState.FREE, "credit_returned")

    def complete_empty_peer(self, *, epoch: int) -> ControlMessage:
        """Cleanly close a 0-packet peer edge by enqueuing EMPTY_PEER_DONE on the reserved control FIFO."""
        if epoch != self.epoch:
            self._rejected_cross_epoch += 1
            raise ProtocolViolationError(
                "CROSS_EPOCH_EMPTY_PEER_REJECTED",
                f"empty-peer completion epoch={epoch} != channel epoch={self.epoch}",
            )
        if self.expected_packets != 0:
            self._rejected_invalid_sequence += 1
            raise ProtocolViolationError(
                "NON_EMPTY_PEER_CANNOT_SHORT_CIRCUIT",
                f"expected_packets={self.expected_packets} > 0 cannot use empty-peer completion",
            )
        if self._empty_peer_completed:
            self._rejected_stale_acks += 1
            raise ProtocolViolationError(
                "DUPLICATE_EMPTY_PEER_COMPLETION",
                f"empty peer ({self.src}->{self.dst}) already completed in epoch {self.epoch}",
            )
        msg = ControlMessage(
            kind=ControlMessageKind.EMPTY_PEER_DONE,
            epoch=self.epoch,
            src=self.src,
            dst=self.dst,
            direction=self.direction,
            sequence=0,
        )
        self.enqueue_control(msg)
        self._empty_peer_completed = True
        return msg

    def abort_epoch(self, reason: str) -> ControlMessage:
        """Freeze new sends and record EPOCH_ABORT on the guaranteed emergency abort slot."""
        if not reason.strip():
            raise ValueError("abort reason must be non-empty")
        self._aborted = True
        self._abort_reason = reason.strip()
        msg = ControlMessage(
            kind=ControlMessageKind.EPOCH_ABORT,
            epoch=self.epoch,
            src=self.src,
            dst=self.dst,
            direction=self.direction,
            sequence=self._next_reserve_seq,
        )
        self._abort_control_msg = msg
        return msg

    def unsettled_sequences(self) -> tuple[int, ...]:
        """Return sorted sequence numbers currently holding any non-FREE slot."""
        return tuple(
            sorted(rec.active_key.sequence for rec in self._slots if rec.state is not SlotState.FREE and rec.active_key is not None)
        )

    def audit(self) -> ChannelAuditSummary:
        """Audit conservation, full drain, and registered-memory deregistration safety."""
        final_counts = self.counts()
        reasons: list[str] = []
        if self._aborted:
            reasons.append(f"epoch_aborted:{self._abort_reason}")
        if final_counts.free != self.depth:
            reasons.append(f"unsettled_slots:{self.depth - final_counts.free}")
        if self.expected_packets == 0:
            if not self._empty_peer_completed:
                reasons.append("empty_peer_not_completed")
        else:
            if not (
                self._sent_count
                == self._arrived_count
                == self._consumed_count
                == self._returned_credit_count
                == self.expected_packets
            ):
                reasons.append(
                    "conservation_mismatch:"
                    f"expected={self.expected_packets},"
                    f"sent={self._sent_count},"
                    f"arrived={self._arrived_count},"
                    f"consumed={self._consumed_count},"
                    f"returned={self._returned_credit_count}"
                )
        pending_ctrl = self.pending_control_messages
        if pending_ctrl > 0:
            reasons.append(f"undrained_control_messages:{pending_ctrl}")

        all_slots_free = final_counts.free == self.depth
        counts_conserved = (
            self._sent_count
            == self._arrived_count
            == self._consumed_count
            == self._returned_credit_count
            == self.expected_packets
        )
        empty_ok = (self.expected_packets > 0) or self._empty_peer_completed
        # Registered memory can only be deregistered once zero transfers are live and all slots are FREE.
        memory_safe = (
            all_slots_free and (not self._aborted) and counts_conserved and empty_ok and pending_ctrl == 0
        )
        drained_clean = memory_safe and not reasons

        return ChannelAuditSummary(
            epoch=self.epoch,
            src=self.src,
            dst=self.dst,
            direction=self.direction,
            depth=self.depth,
            reserved_control_slots=self.reserved_control_slots,
            expected_packets=self.expected_packets,
            sent_count=self._sent_count,
            arrived_count=self._arrived_count,
            consumed_count=self._consumed_count,
            returned_credit_count=self._returned_credit_count,
            in_flight_count=final_counts.in_flight,
            empty_peer_completed=self._empty_peer_completed,
            control_messages_delivered=self._control_delivered,
            rejected_stale_acks=self._rejected_stale_acks,
            rejected_cross_epoch=self._rejected_cross_epoch,
            rejected_invalid_sequence=self._rejected_invalid_sequence,
            final_slot_counts=final_counts,
            aborted=self._aborted,
            memory_safe_to_deregister=memory_safe,
            drained_clean=drained_clean,
            reasons=tuple(reasons),
        )


class DualDieProtocolSession:
    """Group coordinator driving pre-launch handshake and per-edge independent slot/credit FSMs."""

    def __init__(
        self,
        *,
        offers: Sequence[PeerHandshakeOffer],
        capabilities: FabricCapabilityMatrix | None = None,
        required_payload_bytes: int | None = None,
    ) -> None:
        self.handshake = verify_prelaunch_handshake(
            offers,
            capabilities=capabilities,
            required_payload_bytes=required_payload_bytes,
        )
        if not self.handshake.accepted:
            raise ProtocolViolationError(
                "HANDSHAKE_REJECTED",
                f"pre-launch handshake rejected: {list(self.handshake.reasons)}",
            )
        ref = offers[0]
        by_rank = {o.rank: o for o in offers}
        self.epoch = ref.group_epoch
        self.world_size = ref.world_size
        self.direction = ref.direction
        self.channels: dict[tuple[int, int], PeerChannelStateMachine] = {}
        for s in range(self.world_size):
            for r in range(self.world_size):
                if s == r:
                    continue
                self.channels[(s, r)] = PeerChannelStateMachine(
                    epoch=self.epoch,
                    src=s,
                    dst=r,
                    direction=self.direction,
                    depth=ref.credit_depth,
                    slot_capacity_bytes=ref.slot_capacity_bytes,
                    expected_packets=by_rank[s].send_counts[r],
                    reserved_control_slots=ref.reserved_control_slots,
                )

    def channel(self, src: int, dst: int) -> PeerChannelStateMachine:
        return self.channels[(src, dst)]

    def execute_all_edges_pipelined(self, *, payload_bytes: int) -> tuple[ChannelAuditSummary, ...]:
        """Drive every remote edge through pipelined slot/credit execution + empty-peer completion."""
        audits: list[ChannelAuditSummary] = []
        for (src, dst), ch in sorted(self.channels.items()):
            if ch.expected_packets == 0:
                ch.complete_empty_peer(epoch=self.epoch)
                ch.drain_control()
                audits.append(ch.audit())
                continue
            total = ch.expected_packets
            # Pipeline up to `ch.depth` slots in flight simultaneously to prove credit reuse and wrap-around.
            next_issue = 0
            next_consume = 0
            while next_consume < total:
                while next_issue < total and ch.available_credits > 0:
                    key = MessageKey(
                        epoch=self.epoch,
                        src=src,
                        dst=dst,
                        direction=self.direction,
                        sequence=next_issue,
                    )
                    ch.acquire_credit(key, payload_bytes=payload_bytes)
                    ch.post_send(key)
                    ch.mark_source_reusable(key)
                    ch.deliver_arrival(key)
                    next_issue += 1
                consume_key = MessageKey(
                    epoch=self.epoch,
                    src=src,
                    dst=dst,
                    direction=self.direction,
                    sequence=next_consume,
                )
                ch.begin_consume(consume_key)
                ch.complete_consume_and_return_credit(consume_key, via_reserved_control=True)
                ch.drain_control()
                next_consume += 1
            audits.append(ch.audit())
        return tuple(audits)

    def audit_all(self) -> tuple[ChannelAuditSummary, ...]:
        return tuple(self.channels[k].audit() for k in sorted(self.channels))


def merge_rank_protocol_event_logs(
    sender_events: Sequence[RuntimeProtocolEvent],
    receiver_events: Sequence[RuntimeProtocolEvent],
) -> tuple[RuntimeProtocolEvent, ...]:
    """Interleave sender and receiver observed event logs strictly preserving each rank's order.

    Never sorts by sequence number or synthesizes events. Whenever the sender observes a
    wire-delivered ``credit_returned`` ACK, the next chunk's observed receiver events
    (up through ``compute_completed``) are emitted in the receiver's exact recorded order
    prior to applying the credit return, so out-of-order arrivals, missing ACKs, stale ACKs,
    and cross-epoch packets remain fully visible to ``audit_runtime_protocol_events()``.
    """
    merged: list[RuntimeProtocolEvent] = []
    r_idx = 0
    r_len = len(receiver_events)

    def _drain_one_receiver_chunk() -> None:
        nonlocal r_idx
        while r_idx < r_len:
            rev = receiver_events[r_idx]
            merged.append(rev)
            r_idx += 1
            if rev.kind == "compute_completed":
                break

    for sev in sender_events:
        if sev.kind == "credit_returned":
            _drain_one_receiver_chunk()
            merged.append(sev)
        else:
            merged.append(sev)

    while r_idx < r_len:
        merged.append(receiver_events[r_idx])
        r_idx += 1

    return tuple(merged)


def audit_runtime_protocol_events(
    *,
    offers: Sequence[PeerHandshakeOffer],
    runtime_events: Sequence[RuntimeProtocolEvent | Mapping[str, object]],
    capabilities: FabricCapabilityMatrix | None = None,
    required_payload_bytes: int | None = None,
) -> tuple[HandshakeVerificationResult, tuple[ChannelAuditSummary, ...]]:
    """Verify pre-launch handshake and drive per-edge FSMs directly from runtime-observed events.

    Unlike count-based reconstruction, every transition is driven strictly by an observed
    ``RuntimeProtocolEvent`` carrying the worker-observed ``(epoch, src, dst, direction, sequence)``
    message key, slot index, and device-clock timestamp.
    """
    hs = verify_prelaunch_handshake(
        offers,
        capabilities=capabilities,
        required_payload_bytes=required_payload_bytes,
    )
    if not hs.accepted:
        return hs, ()

    by_rank = {o.rank: o for o in offers}
    ref = by_rank[0]
    channels: dict[tuple[int, int], PeerChannelStateMachine] = {}
    for s in range(ref.world_size):
        for r in range(ref.world_size):
            if s == r:
                continue
            channels[(s, r)] = PeerChannelStateMachine(
                epoch=ref.group_epoch,
                src=s,
                dst=r,
                direction=ref.direction,
                depth=ref.credit_depth,
                slot_capacity_bytes=ref.slot_capacity_bytes,
                expected_packets=by_rank[s].send_counts[r],
                reserved_control_slots=ref.reserved_control_slots,
            )

    def _abort_once(ch: PeerChannelStateMachine, reason: str) -> None:
        if not ch._aborted:
            ch.abort_epoch(reason)

    # Track per-(channel, seq) compute_completed receipts and per-(rank, channel, seq) timestamp order.
    compute_completed_keys: dict[tuple[int, int], set[MessageKey]] = {k: set() for k in channels}
    last_ts_by_rank_seq: dict[tuple[int, int, int, int], int] = {}
    fallback_edge = sorted(channels.keys())[0]

    for idx, raw_ev in enumerate(runtime_events):
        try:
            ev = (
                raw_ev
                if isinstance(raw_ev, RuntimeProtocolEvent)
                else RuntimeProtocolEvent.from_dict(raw_ev)
            )
        except ValueError as exc:
            _abort_once(channels[fallback_edge], f"malformed_runtime_event[{idx}]:{exc}")
            continue

        edge = (ev.src, ev.dst)
        if edge not in channels:
            _abort_once(
                channels[fallback_edge],
                f"unknown_peer_edge:{ev.src}->{ev.dst}:kind={ev.kind}:seq={ev.sequence}",
            )
            continue

        ch = channels[edge]
        key = ev.message_key()

        if ev.kind != "empty_peer_done":
            if ev.slot_idx is not None and ev.slot_idx != key.slot_index(ch.depth):
                _abort_once(
                    ch,
                    f"slot_index_mismatch:seq={ev.sequence}:observed_slot={ev.slot_idx}:"
                    f"expected_slot={key.slot_index(ch.depth)}",
                )
                continue
            # Check intra-rank device timestamp monotonicity for the same message key on the same rank.
            ts_key = (ev.rank, ev.src, ev.dst, ev.sequence)
            prev_ts = last_ts_by_rank_seq.get(ts_key)
            if prev_ts is not None and ev.timestamp_ns < prev_ts:
                _abort_once(
                    ch,
                    f"non_monotonic_event_timestamp:rank={ev.rank}:seq={ev.sequence}:"
                    f"kind={ev.kind}:ts={ev.timestamp_ns}<prev={prev_ts}",
                )
                continue
            last_ts_by_rank_seq[ts_key] = ev.timestamp_ns

        try:
            if ev.kind == "credit_acquired":
                pbytes = ev.payload_bytes if ev.payload_bytes > 0 else (required_payload_bytes or 0)
                ch.acquire_credit(key, payload_bytes=pbytes)
            elif ev.kind == "send_accepted":
                ch.post_send(key)
            elif ev.kind == "src_reusable":
                ch.mark_source_reusable(key)
            elif ev.kind == "dst_readable":
                ch.deliver_arrival(key)
            elif ev.kind == "compute_started":
                ch.begin_consume(key)
            elif ev.kind == "compute_completed":
                ch._validate_message_identity(key)
                slot_idx = key.slot_index(ch.depth)
                rec = ch._slots[slot_idx]
                if rec.state is not SlotState.CONSUMING or rec.active_key != key:
                    ch._rejected_invalid_sequence += 1
                    raise ProtocolViolationError(
                        "INVALID_COMPUTE_COMPLETE_STATE",
                        f"slot {slot_idx} state={rec.state.value} active={rec.active_key} "
                        f"cannot complete compute for {key}",
                    )
                if ev.parity_ok is False:
                    raise ProtocolViolationError(
                        "CHUNK_PARITY_FAILED",
                        f"receiver reported numerical parity failure on {key}",
                    )
                compute_completed_keys[edge].add(key)
            elif ev.kind == "credit_returned":
                if key not in compute_completed_keys[edge]:
                    # Check identity first so cross-epoch / stale-ACK counters increment accurately.
                    ch._validate_message_identity(key, is_ack=True)
                    if key.sequence in ch._retired_sequences:
                        ch._rejected_stale_acks += 1
                        raise ProtocolViolationError(
                            "STALE_ACK_REJECTED",
                            f"duplicate/stale credit ACK for retired sequence {key.sequence} in epoch {ch.epoch}",
                        )
                    raise ProtocolViolationError(
                        "ACK_BEFORE_COMPUTE_COMPLETED",
                        f"credit_returned arrived for {key} before receiver compute_completed",
                    )
                ch.complete_consume_and_return_credit(key, via_reserved_control=True)
                ch.drain_control()
                compute_completed_keys[edge].discard(key)
            elif ev.kind == "empty_peer_done":
                ch.complete_empty_peer(epoch=ev.epoch)
                ch.drain_control()
            else:
                raise ProtocolViolationError("UNKNOWN_EVENT_KIND", f"unsupported event kind {ev.kind!r}")
        except ProtocolViolationError as exc:
            _abort_once(ch, f"{exc.code}:{exc.detail}")

    return hs, tuple(channels[k].audit() for k in sorted(channels))


# ---------------------------------------------------------------------------
# 4. Same-Device-Clock Causal Overlap & Slowest-Rank P50/P95 Accounting
# ---------------------------------------------------------------------------


def merge_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Merge half-open integer intervals ``[start, end)`` into sorted disjoint spans."""
    nonempty: list[tuple[int, int]] = []
    for start, end in intervals:
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            raise ValueError(f"invalid interval [{start!r}, {end!r})")
        if end > start:
            nonempty.append((start, end))
    if not nonempty:
        return ()
    nonempty.sort()
    merged: list[tuple[int, int]] = [nonempty[0]]
    for start, end in nonempty[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def interval_union_length(intervals: Sequence[tuple[int, int]]) -> int:
    """Return total duration ``|union(intervals)|`` of integer intervals."""
    return sum(end - start for start, end in merge_intervals(intervals))


def interval_intersection_length(
    a: Sequence[tuple[int, int]],
    b: Sequence[tuple[int, int]],
) -> int:
    """Return exact intersection duration ``|union(a) ∩ union(b)|`` using a linear two-pointer sweep."""
    ma = merge_intervals(a)
    mb = merge_intervals(b)
    i = 0
    j = 0
    total = 0
    while i < len(ma) and j < len(mb):
        s = max(ma[i][0], mb[j][0])
        e = min(ma[i][1], mb[j][1])
        if e > s:
            total += e - s
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def compute_causal_overlap(
    intervals: Sequence[DeviceTimeInterval],
    *,
    rank: int,
    baseline_serial_us: float | None = None,
    overlapped_e2e_us: float | None = None,
) -> CausalOverlapReport:
    """Compute exact same-device-clock causal intersection ``|union(comm) ∩ union(compute)|``.

    - Refuses mixed ranks or mixed clock domains (cross-device raw ticks are never subtracted).
    - Never fabricates overlap: disjoint comm/compute windows report ``causal_intersection_ns == 0``
      and ``overlap_fraction == 0.0``.
    - Excludes causally dependent producer->consumer intersections from credited overlap and
      reports them as ``causal_violation_ns``.
    """
    if type(rank) is not int or rank < 0:
        raise ValueError(f"rank must be a non-negative int, got {rank!r}")
    if not intervals:
        raise ValueError("compute_causal_overlap requires at least one DeviceTimeInterval")

    rank_ivs = [iv for iv in intervals if iv.rank == rank]
    if len(rank_ivs) != len(intervals):
        other_ranks = sorted({iv.rank for iv in intervals if iv.rank != rank})
        raise ValueError(
            f"cross-rank interval mixing forbidden (expected rank={rank}, found other ranks={other_ranks}); "
            "never compare raw timestamps across devices"
        )

    clock_domains = {iv.clock_domain for iv in rank_ivs}
    if len(clock_domains) != 1:
        raise ValueError(
            f"mixed clock domains on rank {rank}: {sorted(clock_domains)}; "
            "causal overlap requires a single unified device clock domain"
        )
    clock_domain = next(iter(clock_domains))

    by_id: dict[str, DeviceTimeInterval] = {}
    for iv in rank_ivs:
        if iv.interval_id in by_id:
            raise ValueError(f"duplicate interval_id {iv.interval_id!r}")
        by_id[iv.interval_id] = iv

    # Validate every depends_on target exists and the dependency graph is strictly acyclic.
    for iv in rank_ivs:
        for dep_id in iv.depends_on:
            if dep_id not in by_id:
                raise ValueError(
                    f"interval {iv.interval_id!r} references unknown depends_on target {dep_id!r}"
                )

    visit_state: dict[str, int] = {iv_id: 0 for iv_id in by_id}
    ancestors: dict[str, frozenset[str]] = {}

    def _resolve_ancestors(node_id: str) -> frozenset[str]:
        state = visit_state[node_id]
        if state == 2:
            return ancestors[node_id]
        if state == 1:
            raise ValueError(f"cyclic causal dependency detected involving interval {node_id!r}")
        visit_state[node_id] = 1
        acc: set[str] = set()
        for dep_id in by_id[node_id].depends_on:
            acc.add(dep_id)
            acc.update(_resolve_ancestors(dep_id))
        visit_state[node_id] = 2
        resolved = frozenset(acc)
        ancestors[node_id] = resolved
        return resolved

    for iv_id in by_id:
        _resolve_ancestors(iv_id)

    comm_ivs = [iv for iv in rank_ivs if iv.stream_kind == "comm"]
    comp_ivs = [iv for iv in rank_ivs if iv.stream_kind == "compute"]

    comm_spans = [(iv.start_ns, iv.end_ns) for iv in comm_ivs]
    comp_spans = [(iv.start_ns, iv.end_ns) for iv in comp_ivs]
    comm_union_ns = interval_union_length(comm_spans)
    compute_union_ns = interval_union_length(comp_spans)
    total_union_ns = interval_union_length([*comm_spans, *comp_spans])
    raw_intersection_ns = interval_intersection_length(comm_spans, comp_spans)

    # Check ALL direct and transitive causal edges (both overlapping and disjoint consumer-before-producer!).
    violation_spans: list[tuple[int, int]] = []
    for consumer in rank_ivs:
        for producer_id in ancestors[consumer.interval_id]:
            producer = by_id[producer_id]
            if consumer.start_ns < producer.end_ns:
                violation_spans.append((consumer.start_ns, producer.end_ns))

    # Credit overlap ONLY between comm/compute pairs that are transitively causally independent.
    independent_overlaps: list[tuple[int, int]] = []
    for c_iv in comm_ivs:
        c_anc = ancestors[c_iv.interval_id]
        for p_iv in comp_ivs:
            s = max(c_iv.start_ns, p_iv.start_ns)
            e = min(c_iv.end_ns, p_iv.end_ns)
            if e <= s:
                continue
            is_dependent = (c_iv.interval_id in ancestors[p_iv.interval_id]) or (p_iv.interval_id in c_anc)
            if not is_dependent:
                independent_overlaps.append((s, e))

    causal_intersection_ns = interval_union_length(independent_overlaps)
    causal_violation_ns = interval_union_length(violation_spans)

    min_union_ns = min(comm_union_ns, compute_union_ns)
    overlap_fraction_of_min = (causal_intersection_ns / min_union_ns) if min_union_ns > 0 else 0.0
    overlap_fraction_of_comm = (causal_intersection_ns / comm_union_ns) if comm_union_ns > 0 else 0.0
    zero_overlap = causal_intersection_ns == 0

    wall_improved: bool | None = None
    perf_regressed = False
    if baseline_serial_us is not None or overlapped_e2e_us is not None:
        if baseline_serial_us is None or overlapped_e2e_us is None:
            raise ValueError("baseline_serial_us and overlapped_e2e_us must be provided together")
        if (
            type(baseline_serial_us) not in (int, float)
            or type(overlapped_e2e_us) not in (int, float)
            or not math.isfinite(float(baseline_serial_us))
            or not math.isfinite(float(overlapped_e2e_us))
            or float(baseline_serial_us) <= 0.0
            or float(overlapped_e2e_us) <= 0.0
        ):
            raise ValueError("baseline_serial_us and overlapped_e2e_us must be positive finite numbers")
        base_f = float(baseline_serial_us)
        ovl_f = float(overlapped_e2e_us)
        wall_improved = ovl_f < base_f
        perf_regressed = ovl_f > base_f

    protocol_correct = causal_violation_ns == 0
    overlap_observed = protocol_correct and (not zero_overlap)
    overlap_milestone_passed = protocol_correct and overlap_observed and (not perf_regressed)

    verdict: OverlapVerdict
    if causal_violation_ns > 0:
        verdict = "causal_violation"
    elif zero_overlap:
        verdict = "zero_overlap"
    elif wall_improved is True:
        verdict = "genuine_overlap_with_e2e_gain"
    elif perf_regressed:
        verdict = "performance_regression"
    else:
        verdict = "local_concurrency_no_e2e_gain"

    return CausalOverlapReport(
        rank=rank,
        clock_domain=clock_domain,
        comm_union_ns=comm_union_ns,
        compute_union_ns=compute_union_ns,
        total_union_ns=total_union_ns,
        causal_intersection_ns=causal_intersection_ns,
        raw_intersection_ns=raw_intersection_ns,
        causal_violation_ns=causal_violation_ns,
        overlap_fraction_of_min=overlap_fraction_of_min,
        overlap_fraction_of_comm=overlap_fraction_of_comm,
        zero_overlap=zero_overlap,
        wall_time_improved=wall_improved,
        verdict=verdict,
        protocol_correct=protocol_correct,
        overlap_observed=overlap_observed,
        performance_regressed=perf_regressed,
        overlap_milestone_passed=overlap_milestone_passed,
    )


def overlap_payload_passes_milestone(payload: Mapping[str, object]) -> bool:
    """Return True iff a CausalOverlapReport dict satisfies the strict overlap milestone gate.

    Requires protocol correctness (zero causal violations), independently observed positive
    causal intersection (``causal_intersection_ns > 0``), and absence of E2E performance regression.
    """
    violation = payload.get("causal_violation_ns")
    intersection = payload.get("causal_intersection_ns")
    verdict = payload.get("verdict")
    regressed = payload.get("performance_regressed", False)
    if type(violation) is not int or type(intersection) is not int:
        return False
    if violation != 0 or intersection <= 0:
        return False
    if regressed is True or verdict in ("causal_violation", "zero_overlap", "performance_regression"):
        return False
    milestone_flag = payload.get("overlap_milestone_passed")
    if milestone_flag is not None:
        return milestone_flag is True
    return True


def summarize_slowest_rank_latencies(
    *,
    stage: ProtocolStage,
    dtype: str,
    per_trial_rank_us: Sequence[Sequence[float]],
    full_group_drained: bool,
    isolated_comm_per_trial_rank_us: Sequence[Sequence[float]] | None = None,
    isolated_compute_per_trial_rank_us: Sequence[Sequence[float]] | None = None,
    overlap_reports: Sequence[CausalOverlapReport] = (),
    wire_protocol_active: bool = True,
    channel_audits: Sequence[ChannelAuditSummary] = (),
) -> RankDrainLatencySummary:
    """Compute exact slowest-rank P50/P95 after full group drain across multi-rank trials."""
    if type(full_group_drained) is not bool:
        raise ValueError(f"full_group_drained must be bool, got {full_group_drained!r}")
    if type(wire_protocol_active) is not bool:
        raise ValueError(f"wire_protocol_active must be bool, got {wire_protocol_active!r}")
    if not per_trial_rank_us:
        raise ValueError("per_trial_rank_us must contain at least one trial")
    world_size = len(per_trial_rank_us[0])
    if world_size < 2:
        raise ValueError(f"world_size must be >= 2, got {world_size}")

    _elem_bytes, wire_proxy = comm_dtype_spec(dtype)
    validated_trials: list[tuple[float, ...]] = []
    for t_idx, trial in enumerate(per_trial_rank_us):
        if len(trial) != world_size:
            raise ValueError(f"trial {t_idx} length {len(trial)} != world_size {world_size}")
        vals: list[float] = []
        for r_idx, v in enumerate(trial):
            if type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) <= 0.0:
                raise ValueError(f"trial[{t_idx}][{r_idx}] must be positive finite float, got {v!r}")
            vals.append(float(v))
        validated_trials.append(tuple(vals))

    per_rank_p50: list[float] = []
    per_rank_p95: list[float] = []
    for r in range(world_size):
        col = [trial[r] for trial in validated_trials]
        p50 = percentile(col, 0.50)
        p95 = percentile(col, 0.95)
        assert p50 is not None and p95 is not None
        per_rank_p50.append(p50)
        per_rank_p95.append(p95)

    slowest_per_trial = [max(trial) for trial in validated_trials]
    slow_p50 = percentile(slowest_per_trial, 0.50)
    slow_p95 = percentile(slowest_per_trial, 0.95)
    assert slow_p50 is not None and slow_p95 is not None

    def _slowest_p50_optional(rows: Sequence[Sequence[float]] | None, label: str) -> float | None:
        if rows is None:
            return None
        if not rows:
            raise ValueError(f"{label} must be non-empty when provided")
        slows: list[float] = []
        for idx, row in enumerate(rows):
            if len(row) != world_size:
                raise ValueError(f"{label}[{idx}] length {len(row)} != world_size {world_size}")
            parsed = [float(x) for x in row]
            if any(not math.isfinite(x) or x <= 0.0 for x in parsed):
                raise ValueError(f"{label}[{idx}] contains non-positive or non-finite latency")
            slows.append(max(parsed))
        res = percentile(slows, 0.50)
        assert res is not None
        return res

    return RankDrainLatencySummary(
        stage=stage,
        dtype=dtype.strip().lower(),
        wire_transport_proxy=wire_proxy,
        world_size=world_size,
        sample_count=len(validated_trials),
        per_rank_p50_us=tuple(per_rank_p50),
        per_rank_p95_us=tuple(per_rank_p95),
        slowest_rank_p50_us=slow_p50,
        slowest_rank_p95_us=slow_p95,
        full_group_drained=full_group_drained,
        isolated_comm_slowest_p50_us=_slowest_p50_optional(
            isolated_comm_per_trial_rank_us, "isolated_comm_per_trial_rank_us"
        ),
        isolated_compute_slowest_p50_us=_slowest_p50_optional(
            isolated_compute_per_trial_rank_us, "isolated_compute_per_trial_rank_us"
        ),
        overlap_reports=tuple(overlap_reports),
        wire_protocol_active=wire_protocol_active,
        channel_audits=tuple(channel_audits),
    )


def evaluate_stage_progression(
    *,
    sku: str,
    topology: CommTopologyKind,
    backend: FabricBackend,
    direction: TransferDirection,
    world_size: int,
    group_epoch: int,
    route_conservation: RouteConservationReport,
    handshake: HandshakeVerificationResult,
    channel_audits: Sequence[ChannelAuditSummary],
    sync_baseline_bf16: RankDrainLatencySummary,
    overlap_enabled_bf16: RankDrainLatencySummary | None = None,
    low_bit_cutover: RankDrainLatencySummary | None = None,
    low_bit_channel_audits: Sequence[ChannelAuditSummary] | None = None,
    numerical_parity_bf16_ok: bool,
    numerical_parity_low_bit_ok: bool | None = None,
) -> CommFusionStageProgression:
    """Assemble and validate strict 3-stage vertical-slice progression (sync -> overlap -> low-bit).

    Strictly separates:
    1. ``protocol_correct``: handshake, clean per-edge FSM drain, deregistration safety, parity, and zero causal violations.
    2. ``causal_overlap_observed``: independently observed ``causal_intersection_ns > 0`` on the overlap stage(s).
    3. ``performance_improved`` vs ``performance_regressed``: explicit E2E latency gain vs regression verdict.
    """
    protocol_failures: list[str] = []
    if not handshake.accepted:
        protocol_failures.append(f"handshake_rejected:{','.join(handshake.reasons)}")
    if not channel_audits:
        protocol_failures.append("missing_channel_audits")
    for audit in channel_audits:
        if not audit.drained_clean:
            protocol_failures.append(f"channel_not_drained:{audit.src}->{audit.dst}:{','.join(audit.reasons)}")
        if not audit.memory_safe_to_deregister:
            protocol_failures.append(f"memory_not_safe_to_deregister:{audit.src}->{audit.dst}")
    if not sync_baseline_bf16.full_group_drained:
        protocol_failures.append("sync_baseline_not_full_group_drained")
    if not numerical_parity_bf16_ok:
        protocol_failures.append("bf16_numerical_parity_failed")

    overlap_failures: list[str] = []
    perf_failures: list[str] = []

    overlap_speedup: float | None = None
    causal_overlap_observed = False
    performance_improved: bool | None = None
    performance_regressed = False

    if overlap_enabled_bf16 is not None:
        if not overlap_enabled_bf16.full_group_drained:
            protocol_failures.append("overlap_stage_not_full_group_drained")
        if not overlap_enabled_bf16.wire_protocol_active:
            protocol_failures.append("overlap_stage_wire_protocol_disabled")
        for audit in overlap_enabled_bf16.channel_audits:
            if not audit.drained_clean:
                protocol_failures.append(
                    f"overlap_channel_not_drained:{audit.src}->{audit.dst}:{','.join(audit.reasons)}"
                )
            if not audit.memory_safe_to_deregister:
                protocol_failures.append(f"overlap_memory_not_safe_to_deregister:{audit.src}->{audit.dst}")
        for rep in overlap_enabled_bf16.overlap_reports:
            if rep.causal_violation_ns > 0:
                protocol_failures.append(f"overlap_causal_violation:rank={rep.rank}:ns={rep.causal_violation_ns}")
        if not overlap_enabled_bf16.overlap_reports:
            overlap_failures.append("overlap_stage_missing_overlap_reports")
        else:
            causal_overlap_observed = any(
                rep.causal_violation_ns == 0 and rep.causal_intersection_ns > 0
                for rep in overlap_enabled_bf16.overlap_reports
            )
            if not causal_overlap_observed:
                overlap_failures.append("overlap_stage_zero_causal_overlap")

        sync_p50 = sync_baseline_bf16.slowest_rank_p50_us
        ovl_p50 = overlap_enabled_bf16.slowest_rank_p50_us
        overlap_speedup = sync_p50 / ovl_p50
        performance_improved = ovl_p50 < sync_p50
        if ovl_p50 > sync_p50:
            performance_regressed = True
            perf_failures.append(
                f"overlap_performance_regression:sync_p50_us={sync_p50:.3f}<overlap_p50_us={ovl_p50:.3f}"
            )

    low_bit_incremental: float | None = None
    low_bit_vs_sync: float | None = None
    resolved_low_bit_audits: tuple[ChannelAuditSummary, ...] = ()
    if low_bit_cutover is not None:
        if overlap_enabled_bf16 is None:
            protocol_failures.append("low_bit_cutover_requires_bf16_overlap_stage_first")
        if not low_bit_cutover.full_group_drained:
            protocol_failures.append("low_bit_stage_not_full_group_drained")
        if not low_bit_cutover.wire_protocol_active:
            protocol_failures.append("low_bit_stage_wire_protocol_disabled")
        resolved_low_bit_audits = (
            tuple(low_bit_channel_audits)
            if low_bit_channel_audits is not None
            else tuple(low_bit_cutover.channel_audits)
        )
        if not resolved_low_bit_audits:
            protocol_failures.append("low_bit_stage_missing_channel_audits")
        else:
            for audit in resolved_low_bit_audits:
                if not audit.drained_clean:
                    protocol_failures.append(
                        f"low_bit_channel_not_drained:{audit.src}->{audit.dst}:{','.join(audit.reasons)}"
                    )
                if not audit.memory_safe_to_deregister:
                    protocol_failures.append(f"low_bit_memory_not_safe_to_deregister:{audit.src}->{audit.dst}")
        for rep in low_bit_cutover.overlap_reports:
            if rep.causal_violation_ns > 0:
                protocol_failures.append(f"low_bit_causal_violation:rank={rep.rank}:ns={rep.causal_violation_ns}")
        if not low_bit_cutover.overlap_reports:
            causal_overlap_observed = False
            overlap_failures.append("low_bit_stage_missing_overlap_reports")
        elif not any(
            rep.causal_violation_ns == 0 and rep.causal_intersection_ns > 0
            for rep in low_bit_cutover.overlap_reports
        ):
            causal_overlap_observed = False
            overlap_failures.append("low_bit_stage_zero_causal_overlap")
        if numerical_parity_low_bit_ok is not True:
            protocol_failures.append("low_bit_numerical_parity_failed")
        low_bit_vs_sync = sync_baseline_bf16.slowest_rank_p50_us / low_bit_cutover.slowest_rank_p50_us
        if overlap_enabled_bf16 is not None:
            low_bit_incremental = overlap_enabled_bf16.slowest_rank_p50_us / low_bit_cutover.slowest_rank_p50_us

    protocol_correct = len(protocol_failures) == 0
    failures = [*protocol_failures, *overlap_failures, *perf_failures]

    verdict: StageProgressionVerdict
    if not protocol_correct:
        verdict = "protocol_failed"
    elif overlap_enabled_bf16 is None:
        verdict = "sync_only_verified"
    elif not causal_overlap_observed or overlap_failures:
        verdict = "zero_overlap"
    elif performance_regressed:
        verdict = "performance_regression"
    elif performance_improved is True:
        verdict = "overlap_gain_verified"
    else:
        verdict = "overlap_verified_neutral_e2e"

    return CommFusionStageProgression(
        sku=sku,
        topology=topology,
        backend=backend,
        direction=direction,
        world_size=world_size,
        group_epoch=group_epoch,
        route_conservation=route_conservation,
        handshake=handshake,
        channel_audits=tuple(channel_audits),
        low_bit_channel_audits=resolved_low_bit_audits,
        sync_baseline_bf16=sync_baseline_bf16,
        overlap_enabled_bf16=overlap_enabled_bf16,
        low_bit_cutover=low_bit_cutover,
        overlap_speedup_x=overlap_speedup,
        low_bit_incremental_speedup_x=low_bit_incremental,
        low_bit_vs_sync_speedup_x=low_bit_vs_sync,
        numerical_parity_bf16_ok=numerical_parity_bf16_ok,
        numerical_parity_low_bit_ok=numerical_parity_low_bit_ok,
        protocol_correct=protocol_correct,
        causal_overlap_observed=causal_overlap_observed,
        performance_improved=performance_improved,
        performance_regressed=performance_regressed,
        verdict=verdict,
        passed=(len(failures) == 0),
        failure_reasons=tuple(failures),
    )


def dry_run_comm_fusion_plan(
    plan: CommFusionPlan,
    *,
    capabilities: FabricCapabilityMatrix | None = None,
) -> dict[str, object]:
    """Validate a CommFusionPlan purely offline: routing conservation, handshake, and FSM drain."""
    route = compute_route_conservation(
        world_size=plan.world_size,
        expert_to_rank=plan.expert_to_rank,
        assignments=plan.assignments,
        top_k=plan.top_k,
        hidden_dim=plan.hidden_dim,
        dtype=plan.dtype,
        phase=plan.phase,
        scale_packs_16b=plan.scale_packs_16b,
    )
    offers = build_handshake_offers_from_route(
        route,
        group_epoch=plan.group_epoch,
        rank_map=plan.rank_map,
        backend=plan.backend,
        sku=plan.sku,
        direction=plan.direction,
        slot_capacity_bytes=plan.slot_capacity_bytes,
        credit_depth=plan.credit_depth,
        reserved_control_slots=plan.reserved_control_slots,
        layout=plan.layout,
        registration_scope=plan.registration_scope,
    )
    caps = capabilities
    if caps is None:
        # Offline dry-run verifies static SKU hardware support without fabricating live runtime availability.
        static_caps = static_fabric_capabilities(plan.sku)
        target_cap = next(c for c in static_caps if c.backend is plan.backend)
        if not target_cap.hardware_supported:
            hs = verify_prelaunch_handshake(
                offers,
                capabilities=resolve_fabric_capability_matrix(
                    sku=plan.sku,
                    topology="unknown",
                    visible_die_count=plan.world_size,
                ),
                required_payload_bytes=route.record_bytes_per_packet,
            )
            return {
                "schema": "mindie.comm-fusion-dry-run/1",
                "passed": False,
                "sku": plan.sku,
                "backend": plan.backend.value,
                "route_conservation": route.to_dict(),
                "handshake": hs.to_dict(),
                "channel_audits": [],
                "failure_reasons": list(hs.reasons),
            }
        hs = verify_prelaunch_handshake(
            offers,
            capabilities=None,
            required_payload_bytes=route.record_bytes_per_packet,
        )
    else:
        hs = verify_prelaunch_handshake(
            offers,
            capabilities=caps,
            required_payload_bytes=route.record_bytes_per_packet,
        )

    if not hs.accepted:
        return {
            "schema": "mindie.comm-fusion-dry-run/1",
            "passed": False,
            "sku": plan.sku,
            "backend": plan.backend.value,
            "route_conservation": route.to_dict(),
            "handshake": hs.to_dict(),
            "channel_audits": [],
            "failure_reasons": list(hs.reasons),
        }

    session = DualDieProtocolSession(
        offers=offers,
        capabilities=caps,
        required_payload_bytes=route.record_bytes_per_packet,
    )
    audits = session.execute_all_edges_pipelined(payload_bytes=route.record_bytes_per_packet)
    all_drained = all(a.drained_clean and a.memory_safe_to_deregister for a in audits)
    reasons: list[str] = []
    if not route.within_sq_wqebb_limit:
        reasons.append(f"sq_wqebb_limit_exceeded:{route.wqebbs_required_total}>{UB_RDMA_SQ_WQEBB_LIMIT}")
    if not all_drained:
        reasons.append("channel_drain_failed")
    return {
        "schema": "mindie.comm-fusion-dry-run/1",
        "passed": (len(reasons) == 0),
        "sku": plan.sku,
        "backend": plan.backend.value,
        "route_conservation": route.to_dict(),
        "handshake": hs.to_dict(),
        "channel_audits": [a.to_dict() for a in audits],
        "failure_reasons": reasons,
    }


__all__ = (
    "DualDieProtocolSession",
    "PeerChannelStateMachine",
    "ProtocolViolationError",
    "align_up",
    "audit_runtime_protocol_events",
    "build_handshake_offers_from_route",
    "comm_dtype_spec",
    "compute_causal_overlap",
    "compute_deepep_record_bytes",
    "compute_deepep_sqes_and_wqebbs",
    "compute_route_conservation",
    "dry_run_comm_fusion_plan",
    "evaluate_stage_progression",
    "interval_intersection_length",
    "interval_union_length",
    "merge_intervals",
    "merge_rank_protocol_event_logs",
    "minimal_dedup_counterexample_plans",
    "overlap_payload_passes_milestone",
    "require_backend_available",
    "resolve_fabric_capability_matrix",
    "static_fabric_capabilities",
    "summarize_slowest_rank_latencies",
    "verify_prelaunch_handshake",
)
