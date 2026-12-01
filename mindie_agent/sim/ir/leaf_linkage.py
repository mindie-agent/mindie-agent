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

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Literal

from .bindings import OccurrenceKey

# ---------------------------------------------------------------------------
# 1. TensorPortContract — Layout + Quant Scale Producer-Consumer Linkage
# ---------------------------------------------------------------------------

StorageFormat = Literal[
    "ND",
    "NZ",
    "FRACTAL_NZ",
    "INT4PACK",
    "BNSD",
    "BSND",
    "TND",
    "PA_BSND",
    "PA_BBND",
    "PA_NZ",
    "PACKED_LATENT",
    "TURBOQUANT_V4",
    "TURBOQUANT_SFA",
    "C8_MXFP",
    "MXFP8",
    "MXFP4",
    "N2TGD",
]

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
class TensorPortContract:
    """Lossless producer->consumer tensor layout, quantization & scale-plane contract.

    Links AddRMSNormQuant -> GEMM/MC2, MLAProlog -> PagedMLA/MQSMLA/SFA, and
    NZ <-> ND boundaries without silent double-quant or dropped scale bytes.
    """

    port_name: str
    storage_format: StorageFormat
    dtype: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    payload_bytes: int
    physical_bytes: int
    scale_plane: ScalePlaneKind = "none"
    scale_dtype: str = ""
    scale_shape: tuple[int, ...] = ()
    scale_bytes: int = 0
    scale_group_size: int = 0
    producer_op_id: str = ""
    producer_port_name: str = ""
    quant_already_materialized: bool = False
    onchip_ub_resident: bool = False


# ---------------------------------------------------------------------------
# 2. SpeculativeStepContract — Verify (1+K) -> Commit/Rollback -> Draft Linkage
# ---------------------------------------------------------------------------

SpeculativeMethod = Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram"]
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


# ---------------------------------------------------------------------------
# 3. RoutingRealizationContract — MoE End-to-End Conservation Linkage
#    Structurally locks PURE-004 (EP divisibility) and PURE-010 (draft/MTP
#    token_shards + verify_width 1+K decoupling from SP-only target bindings).
#    Physics note (PURE-005 dropped as real small-batch HBM physics): models
#    BOTH active_experts_per_rank (cold weight-read HBM drops legitimately when
#    skewed at B < E) AND straggler max_rank_received_tokens (saturated B >= E).
# ---------------------------------------------------------------------------

RoutingPolicyKind = Literal["balanced", "source_force_eplb", "skewed"]


@dataclass(frozen=True, slots=True)
class TokenRouteWitness:
    """One ordered send slot and its receiving handle, including collisions."""

    source_rank: int
    token_index: int
    choice_index: int
    destination_rank: int
    destination_slot: int
    handle: int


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


@dataclass(frozen=True, slots=True)
class UrmaQueueTrace:
    submissions: tuple[UrmaQueueEntry, ...]
    completion_drains: tuple[tuple[int, int], ...] = ()  # (CQ id, completion count)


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
    speculative: SpeculativeStepContract | None = None
    ordered_routes: tuple[TokenRouteWitness, ...] = ()

    def __post_init__(self) -> None:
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
        if self.speculative is not None and self.verify_width != self.speculative.verify_width:
            raise ValueError(
                f"routing_spec_verify_width_mismatch:{self.verify_width}!={self.speculative.verify_width}"
            )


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
    prefill_dtype: str
    decode_dtype: str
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


# ---------------------------------------------------------------------------
# 5. StreamOverlapContract — Compute-Comm & Multi-Stream Linkage
# ---------------------------------------------------------------------------

StreamDomain = Literal[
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


@dataclass(frozen=True, slots=True)
class StreamWaitHandle:
    """Cross-leaf EventWait dependency consumed by a downstream op or stage."""

    event_id: str
    consumer_stream_id: int
    consumer_domain: StreamDomain
    wait_stage: str = ""
    wait_kind: StreamWaitKind = "stream_event"


@dataclass(frozen=True, slots=True)
class StreamOverlapContract:
    """Deterministic multi-stream overlap & core partitioning contract.

    Composes MC2/MegaMoE + SharedExpert (H1-3-12), TP+SP, PCP Ring,
    DCP Query Gather, PP SendRecv, and Ulysses AllToAll cleanly into Engine/C11.
    """

    stream_id: int
    stream_domain: StreamDomain
    overlap_group_id: str = ""
    aic_core_partition: tuple[int, ...] = ()
    aiv_core_partition: tuple[int, ...] = ()
    wait_events: tuple[StreamWaitHandle, ...] = ()
    signal_events: tuple[StreamEventHandle, ...] = ()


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
    aicpu_fallback_reason: str | None = None
    requires_d2h_sync: bool = False
    blocker_reason: str | None = None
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


@dataclass(frozen=True, slots=True)
class CaptureAndCalibrationLineage:
    """1:1 alignment record for EvaluatedOriginReceipt, kernel_details.csv,
    profiler RealizedBinding, and H2 metamorphic/property tests.
    """

    occurrence_key: OccurrenceKey
    source_logical_ids: tuple[str, ...]
    family: str
    implementation_id: str
    aclnn_symbol: str
    core_type: CoreType
    capture: CaptureEligibility
    theoretical_bound: TheoreticalLowerBound
    primitive_manifest_sha256: str = ""
    upstream_source_ref: str = ""
