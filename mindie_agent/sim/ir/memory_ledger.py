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

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    DTypeCode,
    ModelingError,
    cached_canonical_sha256,
)
from .bindings import L2AccessIdentity as L2AccessIdentity
from .bindings import L2AccessKind as L2AccessKind
from .bindings import L2OperandRole as L2OperandRole
from .leaf_linkage import StatePlaneKind

BufferProvenance = Literal[
    "derived_config", "observed_profile", "explicit_override", "disabled", "unresolved"
]
L2CachePolicy = Literal["normal", "persistent", "disable"]


class LeafCapacityError(ValueError):
    """Raised fail-closed when physical SRAM (UB/L1/L0A/L0B/L0C) or HBM budget is exceeded."""


@dataclass(frozen=True, slots=True)
class L2SectorEntry:
    sector_key: str
    dirty: bool
    bytes_resident: int


@dataclass(frozen=True, slots=True)
class RankKVPageLease:
    """Per-rank physical page lease (avoids Rule #0 collision with catalog/cache_pages.py:KVPageAllocation)."""

    owner_rank: int
    pool_id: str
    instance_id: int
    page_block_size: int
    physical_page_ids: tuple[int, ...]
    bytes_per_page: int
    shared_page_count: int
    private_page_count: int
    total_hbm_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bytes_per_page": encode(self.bytes_per_page),
            "instance_id": encode(self.instance_id),
            "owner_rank": encode(self.owner_rank),
            "page_block_size": encode(self.page_block_size),
            "physical_page_ids": encode(self.physical_page_ids),
            "pool_id": encode(self.pool_id),
            "private_page_count": encode(self.private_page_count),
            "shared_page_count": encode(self.shared_page_count),
            "total_hbm_bytes": encode(self.total_hbm_bytes),
        }


@dataclass(frozen=True, slots=True)
class L2ResidencyEntry:
    """A resident byte prefix of a versioned replay region on one die."""

    key: str
    resident_bytes: int
    cache_policy: Literal["normal", "persistent"] = "normal"

    def __post_init__(self) -> None:
        if not self.key or type(self.resident_bytes) is not int or self.resident_bytes <= 0:
            raise ValueError("invalid_l2_residency_entry")
        if self.cache_policy not in ("normal", "persistent"):
            raise ValueError("invalid_l2_resident_cache_policy")


@dataclass(frozen=True, slots=True)
class L2ResidencyState:
    """Immutable per-die L2 snapshot in least- to most-recent order."""

    capacity_bytes: int
    sector_bytes: int | Literal["byte_prefixes"] = "byte_prefixes"
    clean_resident_bytes: int = 0
    dirty_resident_bytes: int = 0
    evicted_dirty_writeback_bytes: int = 0
    stride_bw_factor: float = 1.0
    admit_l2_write: bool = True
    keyed_sector_digest: str = ""
    sector_lru_snapshot: tuple[L2SectorEntry, ...] = ()
    entries: tuple[L2ResidencyEntry, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.sector_bytes, int) and self.sector_bytes <= 0:
            raise ValueError("invalid_l2_sector_bytes")
        if self.capacity_bytes < 0:
            raise ValueError("invalid_usable_l2_bytes")
        if len({entry.key for entry in self.entries}) != len(self.entries):
            raise ValueError("duplicate_l2_residency_key")
        if self.resident_bytes > self.usable_l2_bytes:
            raise ValueError("l2_residency_exceeds_usable_capacity")

    @property
    def usable_l2_bytes(self) -> int:
        return self.capacity_bytes

    @property
    def resident_bytes(self) -> int:
        if isinstance(self.sector_bytes, int):
            return self.clean_resident_bytes + self.dirty_resident_bytes
        return sum(entry.resident_bytes for entry in self.entries)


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_prefetch_layers": encode(self.async_prefetch_layers),
            "d2h_bw_gbps": encode(self.d2h_bw_gbps),
            "engram_cpu_offload": encode(self.engram_cpu_offload),
            "engram_transfer_mode": encode(self.engram_transfer_mode),
            "expert_ddr_ratio": encode(self.expert_ddr_ratio),
            "expert_hbm_ratio": encode(self.expert_hbm_ratio),
            "h2d_bw_gbps": encode(self.h2d_bw_gbps),
            "kvc_ddr_ratio": encode(self.kvc_ddr_ratio),
            "kvc_hbm_ratio": encode(self.kvc_hbm_ratio),
            "kvc_ssd_ratio": encode(self.kvc_ssd_ratio),
            "ssd_read_bw_gbps": encode(self.ssd_read_bw_gbps),
            "ssd_write_bw_gbps": encode(self.ssd_write_bw_gbps),
            "writeback_blocking": encode(self.writeback_blocking),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "draft_weight_bytes": encode(self.draft_weight_bytes),
            "engram_weight_hbm_bytes": encode(self.engram_weight_hbm_bytes),
            "engram_weight_host_bytes": encode(self.engram_weight_host_bytes),
            "expert_weight_host_bytes": encode(self.expert_weight_host_bytes),
            "fractal_nz_pad_bytes": encode(self.fractal_nz_pad_bytes),
            "load_peak_extra_bytes": encode(self.load_peak_extra_bytes),
            "logical_payload_bytes": encode(self.logical_payload_bytes),
            "prepared_weight_bytes": encode(self.prepared_weight_bytes),
            "quant_aux_scale_bytes": encode(self.quant_aux_scale_bytes),
            "vision_weight_bytes": encode(self.vision_weight_bytes),
        }


@dataclass(frozen=True, slots=True)
class StatePlaneResidency:
    """Per-plane residency & paging record for one of the 6 canonical StatePlaneKind planes."""

    plane: StatePlaneKind
    dtype: DTypeCode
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
        if not isinstance(self.dtype, DTypeCode):
            raise ModelingError(f"state_plane_dtype_requires_dtype_code:{self.dtype!r}")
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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocated_hbm_bytes": encode(self.allocated_hbm_bytes),
            "dtype": encode(self.dtype),
            "hbm_staging_bytes": encode(self.hbm_staging_bytes),
            "host_dram_bytes": encode(self.host_dram_bytes),
            "lookahead_tokens": encode(self.lookahead_tokens),
            "owned_layer_count": encode(self.owned_layer_count),
            "page_block_tokens": encode(self.page_block_tokens),
            "plane": encode(self.plane),
            "sized_by_max_num_seqs": encode(self.sized_by_max_num_seqs),
            "ssd_bytes": encode(self.ssd_bytes),
            "valid_hbm_bytes": encode(self.valid_hbm_bytes),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "draft_state_hbm_bytes": encode(self.draft_state_hbm_bytes),
            "planes": encode(self.planes),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aclgraph_pool_bytes": encode(self.aclgraph_pool_bytes),
            "aclgraph_pool_provenance": encode(self.aclgraph_pool_provenance),
            "allocator_fragmentation_bytes": encode(self.allocator_fragmentation_bytes),
            "gdn_prefill_checkpoint_workspace_bytes": encode(self.gdn_prefill_checkpoint_workspace_bytes),
            "hccl_active_domains": encode(self.hccl_active_domains),
            "hccl_buffsize_mib_configured": encode(self.hccl_buffsize_mib_configured),
            "hccl_comm_buffer_bytes": encode(self.hccl_comm_buffer_bytes),
            "megamoe_symbuf_bytes": encode(self.megamoe_symbuf_bytes),
            "ngram_history_bytes": encode(self.ngram_history_bytes),
            "runtime_overhead_bytes": encode(self.runtime_overhead_bytes),
            "static_kv_scale_bytes": encode(self.static_kv_scale_bytes),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "max_l0a_peak_bytes": encode(self.max_l0a_peak_bytes),
            "max_l0b_peak_bytes": encode(self.max_l0b_peak_bytes),
            "max_l0c_peak_bytes": encode(self.max_l0c_peak_bytes),
            "max_l1_peak_bytes": encode(self.max_l1_peak_bytes),
            "max_ub_peak_bytes": encode(self.max_ub_peak_bytes),
            "peak_hbm_bytes": encode(self.peak_hbm_bytes),
            "peak_source_op_ids": encode(self.peak_source_op_ids),
            "reclaimable_async_bytes": encode(self.reclaimable_async_bytes),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "die_id": encode(self.die_id),
            "fits_hbm": encode(self.fits_hbm),
            "headroom_bytes": encode(self.headroom_bytes),
            "installed_hbm_bytes": encode(self.installed_hbm_bytes),
            "load_peak_bytes": encode(self.load_peak_bytes),
            "persistent_buffers": encode(self.persistent_buffers),
            "rank": encode(self.rank),
            "replica": encode(self.replica),
            "stage": encode(self.stage),
            "state_planes": encode(self.state_planes),
            "total_used_bytes": encode(self.total_used_bytes),
            "transient_workspace": encode(self.transient_workspace),
            "usable_hbm_budget_bytes": encode(self.usable_hbm_budget_bytes),
            "weights": encode(self.weights),
        }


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

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bottleneck_die_index": encode(self.bottleneck_die_index),
            "dies": encode(self.dies),
            "fits_hbm": encode(self.fits_hbm),
            "offload_policy": encode(self.offload_policy),
            "schema_version": encode(self.schema_version),
            "unresolved_buffer_warnings": encode(self.unresolved_buffer_warnings),
        }
