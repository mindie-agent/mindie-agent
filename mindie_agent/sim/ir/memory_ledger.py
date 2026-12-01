# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen multi-plane state, offload policy and capacity ledger."""

from dataclasses import dataclass, field
from typing import Literal

from .bindings import cached_canonical_sha256
from .leaf_linkage import StatePlaneKind

BufferProvenance = Literal[
    "derived_config", "observed_profile", "explicit_override", "disabled", "unresolved"
]


@dataclass(frozen=True, slots=True)
class OffloadPolicySpec:
    """Pure L0 offload policy contract shared across L2 compose, L4 offload/capacity, and L5 sweep.
    Replaces all D1/D3 upward/cross imports into prediction/offload/policy.py.
    """

    kvc_hbm_ratio: float = 1.0
    kvc_ddr_ratio: float = 0.0
    kvc_ssd_ratio: float = 0.0
    expert_hbm_ratio: float = 1.0
    expert_ddr_ratio: float = 0.0
    engram_cpu_offload: bool = False
    engram_transfer_mode: Literal["device_hbm", "uva_gather", "pinned_staging"] = "device_hbm"
    h2d_bw_gbps: float = 0.0
    d2h_bw_gbps: float = 0.0
    ssd_read_bw_gbps: float = 0.0
    ssd_write_bw_gbps: float = 0.0
    async_prefetch_layers: int = 1
    writeback_blocking: bool = False

    def __post_init__(self) -> None:
        if abs((self.kvc_hbm_ratio + self.kvc_ddr_ratio + self.kvc_ssd_ratio) - 1.0) > 1e-6:
            raise ValueError("offload_kvc_ratios_must_sum_to_one")
        if abs((self.expert_hbm_ratio + self.expert_ddr_ratio) - 1.0) > 1e-6:
            raise ValueError("offload_expert_ratios_must_sum_to_one")


@dataclass(frozen=True, slots=True)
class WeightResidencyBreakdown:
    """Single source of truth for per-die resident & host-offloaded model weights."""

    logical_payload_bytes: int        # Target backbone logical weights (excl. vision, draft, engram)
    fractal_nz_pad_bytes: int         # Physical 16xC0 FRACTAL_NZ padding overhead (A2/A3 + A5 MXFP NZ)
    quant_aux_scale_bytes: int        # Post-load scales/offsets/biases (W4A8 16B/ch, W8A8 aux, E8M0 pair-pad)
    prepared_weight_bytes: int        # Extra non-aliased runtime-prepared weights (repacked/transposed)
    draft_weight_bytes: int           # Draft weights (+ PP>1 owned VocabParallelEmbedding H1-4-04, GLM eh_proj H1-4-08)
    vision_weight_bytes: int          # Vision encoder weights (+ Kimi pixel LUT H1-7-11)
    engram_weight_hbm_bytes: int      # Engram table bytes on HBM (0 when engram_cpu_offload=True!)
    engram_weight_host_bytes: int     # Engram table bytes in Host DRAM (UVA/pinned when cpu_offload=True)
    expert_weight_host_bytes: int = 0 # Host-offloaded MoE expert weights
    load_peak_extra_bytes: int = 0    # Transient cast/repack peak during model load

    @property
    def resident_hbm_total_bytes(self) -> int:
        return (
            self.logical_payload_bytes
            + self.fractal_nz_pad_bytes
            + self.quant_aux_scale_bytes
            + self.prepared_weight_bytes
            + self.draft_weight_bytes
            + self.vision_weight_bytes
            + self.engram_weight_hbm_bytes
        )


@dataclass(frozen=True, slots=True)
class StatePlaneResidency:
    """Per-plane residency & paging record for one of the 6 canonical StatePlaneKind planes."""

    plane: StatePlaneKind
    dtype: str
    allocated_hbm_bytes: int          # Physical page/pool-aligned HBM bytes (incl. lookahead & KVPP/scratch)
    valid_hbm_bytes: int              # Logical live token/state payload bytes
    host_dram_bytes: int = 0          # Offloaded tier bytes in Host DRAM
    ssd_bytes: int = 0                # Offloaded tier bytes on NVMe/SSD
    hbm_staging_bytes: int = 0        # Required on-device HBM staging buffer for offloaded reads/writes
    page_block_tokens: int = 0        # Effective physical page block size (e.g., 128, 512 for C8-MXFP)
    lookahead_tokens: int = 0         # Speculative lookahead slots (K for MTP/Eagle/DSpark, K+1 for DFlash: H1-4-05)
    owned_layer_count: int = 0        # Respects PP partition (H1-6-06) & KVPP owner map (H1-6-01)
    sized_by_max_num_seqs: bool = False  # True for RecoverSSM (H1-2-05) & GDN K+1 slots (H1-4-06)

    def __post_init__(self) -> None:
        if any(
            v < 0
            for v in (
                self.allocated_hbm_bytes, self.valid_hbm_bytes,
                self.host_dram_bytes, self.ssd_bytes, self.hbm_staging_bytes,
            )
        ):
            raise ValueError(f"state_plane_negative_bytes:{self.plane}")
        if self.valid_hbm_bytes > self.allocated_hbm_bytes:
            raise ValueError(f"state_plane_valid_exceeds_allocated:{self.plane}")


@dataclass(frozen=True, slots=True)
class MultiPlaneStateBudget:
    """Closed 6-plane state budget uniting KV, MLA latent, index_k, SSM, conv, and Engram."""

    planes: tuple[StatePlaneResidency, ...]
    draft_state_hbm_bytes: int = 0    # Non-subsumed draft KV/recurrent state on last PP stage

    def __post_init__(self) -> None:
        seen = [p.plane for p in self.planes]
        if len(seen) != len(set(seen)):
            raise ValueError("duplicate_state_plane_in_budget")

    @property
    def total_hbm_allocated_bytes(self) -> int:
        return sum(p.allocated_hbm_bytes for p in self.planes) + self.draft_state_hbm_bytes

    @property
    def total_hbm_staging_bytes(self) -> int:
        return sum(p.hbm_staging_bytes for p in self.planes)

    @property
    def total_hbm_bytes(self) -> int:
        return self.total_hbm_allocated_bytes + self.total_hbm_staging_bytes

    @property
    def total_host_dram_bytes(self) -> int:
        return sum(p.host_dram_bytes for p in self.planes)

    @property
    def total_ssd_bytes(self) -> int:
        return sum(p.ssd_bytes for p in self.planes)

    def plane_bytes(self, kind: StatePlaneKind) -> int:
        for p in self.planes:
            if p.plane == kind:
                return p.allocated_hbm_bytes + p.hbm_staging_bytes
        return 0


@dataclass(frozen=True, slots=True)
class PersistentBufferBudget:
    """Explicit itemized persistent HBM buffers (zero hidden zeros!)."""

    gdn_prefill_checkpoint_workspace_bytes: int = 0  # H1-2-03: FP32 [max_num_seqs, Hv_local, Dv, Dk] persistent!
    hccl_comm_buffer_bytes: int = 0                  # Live OOM: HCCL_BUFFSIZE / HCCL_BUFFSIZE_EP * 2 * active_domains
    hccl_buffsize_mib_configured: int = 0
    hccl_active_domains: tuple[str, ...] = ()        # e.g. ("tp", "ep", "dp")
    aclgraph_pool_bytes: int = 0                     # H1-7-04: ACLGraph capture memory pool
    aclgraph_pool_provenance: BufferProvenance = "disabled"
    ngram_history_bytes: int = 0                     # H1-4-10: int32[max_num_seqs, max_model_len]
    megamoe_symbuf_bytes: int = 0                    # H1-3-14: symmetric receive buffer
    static_kv_scale_bytes: int = 0                   # H1-5-02/03/14: FAQuant MLA + C8-MXFP V + dense C8 inv scales
    runtime_overhead_bytes: int = 0                  # CANN/PyTorch allocator base reserve

    allocator_fragmentation_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return (
            self.gdn_prefill_checkpoint_workspace_bytes
            + self.hccl_comm_buffer_bytes
            + self.aclgraph_pool_bytes
            + self.ngram_history_bytes
            + self.megamoe_symbuf_bytes
            + self.static_kv_scale_bytes
            + self.runtime_overhead_bytes
            + self.allocator_fragmentation_bytes
        )


@dataclass(frozen=True, slots=True)
class TransientWorkspacePeak:
    """Simultaneous transient HBM workspace & on-chip peak summed from LeafExecutionProgram.memory_delta."""

    peak_hbm_bytes: int                              # Interval-sweep max over concurrent streams' MemoryFootprintDelta
    peak_source_op_ids: tuple[str, ...] = ()         # Exact concurrent op IDs achieving peak_hbm_bytes
    max_l1_peak_bytes: int = 0                       # On-chip admission check against DieMicroarchSpec
    max_l0a_peak_bytes: int = 0                      # Catches H2-02 (splitk_l0a_0) before Engine execution!
    max_l0b_peak_bytes: int = 0
    max_l0c_peak_bytes: int = 0
    max_ub_peak_bytes: int = 0
    reclaimable_async_bytes: int = 0                 # Async delayed-release bytes held across step boundary


@dataclass(frozen=True, slots=True)
class DieResidentMemoryLedger:
    """Single authoritative per-die HBM & Host/SSD conservation ledger."""

    replica: int
    stage: int
    rank: int
    die_id: int
    installed_hbm_bytes: int
    usable_hbm_budget_bytes: int
    weights: WeightResidencyBreakdown
    state_planes: MultiPlaneStateBudget
    persistent_buffers: PersistentBufferBudget
    transient_workspace: TransientWorkspacePeak
    total_used_bytes: int
    load_peak_bytes: int
    headroom_bytes: int
    fits_hbm: bool

    def __post_init__(self) -> None:
        # HARD CONSERVATION LAW (closes S1-01 / S1-04 / evaluator bucket drift forever):
        expected_total = (
            self.weights.resident_hbm_total_bytes
            + self.state_planes.total_hbm_bytes
            + self.persistent_buffers.total_bytes
            + self.transient_workspace.peak_hbm_bytes
        )
        if self.total_used_bytes != expected_total:
            raise ValueError(
                f"oom_ledger_conservation_violated:{self.total_used_bytes}!={expected_total}"
            )
        expected_headroom = self.usable_hbm_budget_bytes - self.total_used_bytes
        if self.headroom_bytes != expected_headroom:
            raise ValueError(
                f"oom_ledger_headroom_mismatch:{self.headroom_bytes}!={expected_headroom}"
            )
        expected_fits = (
            self.total_used_bytes <= self.usable_hbm_budget_bytes
            and self.load_peak_bytes <= self.usable_hbm_budget_bytes
        )
        if self.fits_hbm != expected_fits:
            raise ValueError(f"oom_ledger_fits_hbm_mismatch:{self.fits_hbm}!={expected_fits}")

    @property
    def total_host_dram_bytes(self) -> int:
        return (
            self.weights.engram_weight_host_bytes
            + self.weights.expert_weight_host_bytes
            + self.state_planes.total_host_dram_bytes
        )


@dataclass(frozen=True, slots=True)
class ResidentMemoryLedger:
    """Cluster-wide multi-die memory & OOM conservation receipt (replaces dual Memory + MemoryCalculatorLedger)."""

    dies: tuple[DieResidentMemoryLedger, ...]
    offload_policy: OffloadPolicySpec
    bottleneck_die_index: int
    fits_hbm: bool
    unresolved_buffer_warnings: tuple[str, ...] = ()  # e.g. ("aclgraph_pool_unresolved",) per H1-7-04
    schema_version: Literal["sim.resident_memory_ledger/1"] = field(
        init=False, default="sim.resident_memory_ledger/1"
    )
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.dies:
            raise ValueError("resident_memory_ledger_empty_dies")
        if not 0 <= self.bottleneck_die_index < len(self.dies):
            raise ValueError("resident_memory_ledger_bottleneck_index_out_of_range")
        if self.fits_hbm != all(d.fits_hbm for d in self.dies):
            raise ValueError("resident_memory_ledger_cluster_fits_mismatch")

    @property
    def bottleneck_die(self) -> DieResidentMemoryLedger:
        return self.dies[self.bottleneck_die_index]

    @property
    def ledger_sha256(self) -> str:
        return cached_canonical_sha256(self)
