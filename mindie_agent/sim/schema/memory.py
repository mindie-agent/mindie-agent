# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable memory accounting and per-die allocation receipts."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

QUANT_RULE_FOLLOW_PRESET = "FollowPreset"

KV_DTYPE_SENSITIVE_COMPONENTS = frozenset({
    "gqa_kv", "mla_kv", "window", "compressed_kv", "dcp_dp_cohort_kv",
    "page_group_reserve_seq",
})
_PREPARED_WEIGHT_GROUP = "Prepared Runtime Weights"

@dataclass(frozen=True, slots=True)
class WeightLedgerRow:
    """One structural tensor family in the closed-form per-die Weight/Quant table."""

    group: str
    name: str
    category: str
    global_rows: int
    global_cols: int
    shard_rule: str
    shard_axis: int
    local_rows: int
    local_cols: int
    stage_repeats: tuple[int, ...]
    max_stage_repeats: int
    quant_format: str
    payload_bytes: int
    scale_bytes: int
    aux_bytes: int
    per_die_bytes: int
    is_engram_or_ple: bool
    is_quant_excluded: bool = False
    quant_note: str = ""
    native_bf16_bytes: int = 0
    quant_rule: str = QUANT_RULE_FOLLOW_PRESET
    is_vision: bool = False
    peak_stage_repeats: int = 0
    hbm_resident_bytes: int = 0
    host_offload_bytes: int = 0


@dataclass(frozen=True, slots=True)
class CacheLedgerRow:
    """One closed-form cache/state component in the Memory/Quant calculator."""

    component: str
    cache_kind: str
    active_layers_per_stage: tuple[int, ...]
    max_stage_layers: int
    bytes_per_token_per_layer: float
    per_request_bytes: float
    batch_total_bytes: float
    scales_with_tokens: bool
    per_stage_bytes: tuple[float, ...] = ()
    bytes_per_token_by_dtype: tuple[tuple[str, float], ...] = ()
    per_request_bytes_by_dtype: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class StageBudgetRow:
    """Per-PP-stage HBM & Host DRAM memory budget summary."""

    stage: int
    owned_layers: int
    weight_payload_bytes: float
    weight_scale_aux_bytes: float
    engram_ple_hbm_bytes: float
    engram_ple_host_bytes: float
    cache_bytes: float
    workspace_peak_bytes: float
    reserve_bytes: float
    total_hbm_bytes: float
    usable_hbm_budget_bytes: float
    headroom_bytes: float
    fits_hbm: bool
    per_request_cache_bytes: float = 0.0
    comm_buffer_bytes: int = 0
    allocator_fragmentation_bytes: int = 0
    load_peak_hbm_bytes: int = 0
    offload_ssd_bytes: int = 0
    recurrent_snapshot_hbm_bytes: int = 0


@dataclass(frozen=True, slots=True)
class MemoryCalculatorLedger:
    """Closed-form Memory / Quant / Cache / Engram-PLE / PP HBM budget ledger."""

    model_name: str
    hardware_sku: str
    phase: str
    weight_quant: str
    cache_dtype: str
    engram_host_offload: bool
    dp: int
    tp: int
    ep: int
    pp: int
    dcp: int
    pcp: int
    local_tp: int
    shared_tp: int
    total_dies: int
    seq_len: int
    concurrency: int
    block_size: int
    spec_tokens: int
    local_cache_tokens: int
    die_hbm_capacity_bytes: float
    gpu_memory_utilization: float
    usable_hbm_bytes: float
    weight_rows: tuple[WeightLedgerRow, ...]
    cache_rows: tuple[CacheLedgerRow, ...]
    stage_budgets: tuple[StageBudgetRow, ...]
    max_stage_hbm_bytes: float
    max_stage_host_offload_bytes: float
    fits_hbm: bool
    sim_memory_weight_bytes_by_stage: tuple[float, ...]
    sim_memory_cache_bytes_by_stage: tuple[float, ...]
    weight_quant_display: str = ""
    quant_exclusions: tuple[str, ...] = ()
    weight_footprint_per_die_bytes: float = 0.0
    per_request_cache_bytes_max_stage: float = 0.0
    max_hbm_concurrency_per_dp: int = 0
    include_vision_tower: bool = False
    apply_preset_to_ignored: bool = False
    native_bf16_weight_footprint_per_die_bytes: float = 0.0
    vision_weight_bytes_per_die: float = 0.0
    weight_compression_ratio: float = 1.0
    peak_weight_stage: int = 0


@dataclass(frozen=True, slots=True)
class ResidentGrantEntry:
    """One physical backing grant inside a per-die ``ResidentMemoryReceipt``."""

    grant_id: str
    category: str
    physical_backing_id: str
    alias_of: str = ""
    generation: int = 0
    tier: str = "hbm"
    checkpoint_bytes: int = 0
    runtime_bytes: int = 0
    allocated_bytes: int = 0
    valid_bytes: int = 0
    lifetime: str = "persistent"
    billed_once_bytes: int = 0
    reclaimable: bool = False
    release_event: str = ""
    replica: Slot[int] = EMPTY_SLOT
    stage: Slot[int] = EMPTY_SLOT
    rank: Slot[int] = EMPTY_SLOT
    die_id: Slot[int] = EMPTY_SLOT
    physical_unit_ids: tuple[int, ...] = ()
    acquire_ns: Slot[int] = EMPTY_SLOT
    release_ns: Slot[int] = EMPTY_SLOT

    def to_dict(self) -> JsonObject:
        payload: JsonObject = {
            "grant_id": self.grant_id,
            "category": self.category,
            "physical_backing_id": self.physical_backing_id,
            "alias_of": self.alias_of,
            "generation": int(self.generation),
            "tier": self.tier,
            "checkpoint_bytes": int(self.checkpoint_bytes),
            "runtime_bytes": int(self.runtime_bytes),
            "allocated_bytes": int(self.allocated_bytes),
            "valid_bytes": int(self.valid_bytes),
            "lifetime": self.lifetime,
            "billed_once_bytes": int(self.billed_once_bytes),
            "reclaimable": bool(self.reclaimable),
            "release_event": str(self.release_event),
        }
        for key, slot in (
            ("replica", self.replica), ("stage", self.stage), ("rank", self.rank), ("die_id", self.die_id),
            ("acquire_ns", self.acquire_ns), ("release_ns", self.release_ns),
        ):
            if slot.present:
                payload[key] = int(slot.value)
        if self.physical_unit_ids:
            payload["physical_unit_ids"] = [int(unit) for unit in self.physical_unit_ids]
        return payload



@dataclass(frozen=True, slots=True)
class DieResidentReceipt:
    """Simultaneous live, reclaimable, and peak HBM residency on one physical die."""

    replica: int
    stage: int
    rank: int
    die_id: int
    usable_hbm_bytes: int
    checkpoint_weight_bytes: int
    prepared_weight_bytes: int
    prepared_load_peak_bytes: int
    vision_weight_bytes: int
    kv_cache_allocated_bytes: int
    kv_cache_valid_bytes: int
    index_cache_allocated_bytes: int
    index_cache_valid_bytes: int
    recurrent_state_bytes: int
    draft_cache_bytes: int
    workspace_bytes: int
    reserve_bytes: int
    staging_bytes: int
    dynamic_grant_bytes: int
    simultaneous_live_hbm_bytes: int
    simultaneous_peak_hbm_bytes: int
    load_peak_hbm_bytes: int
    free_hbm_headroom_bytes: int
    host_dram_bytes: int
    grants: tuple[ResidentGrantEntry, ...] = ()
    reclaimable_hbm_bytes: int = 0
    reclaimable_release_events: tuple[str, ...] = ()

    @property
    def usable_bytes(self) -> int:
        return int(self.usable_hbm_bytes)

    @property
    def current_live_bytes(self) -> int:
        return int(self.simultaneous_live_hbm_bytes)

    @property
    def reclaimable_bytes(self) -> int:
        return int(self.reclaimable_hbm_bytes)

    @property
    def historical_peak_bytes(self) -> int:
        return int(self.simultaneous_peak_hbm_bytes)

    @property
    def immediate_free_hbm_headroom_bytes(self) -> int:
        return int(self.usable_hbm_bytes - self.simultaneous_live_hbm_bytes)

    @property
    def post_reclaim_free_hbm_headroom_bytes(self) -> int:
        return int(
            self.usable_hbm_bytes
            - (self.simultaneous_live_hbm_bytes - self.reclaimable_hbm_bytes)
        )

    @property
    def historical_free_hbm_headroom_bytes(self) -> int:
        return int(self.usable_hbm_bytes - self.simultaneous_peak_hbm_bytes)

    def to_dict(self) -> JsonObject:
        return {
            "replica": int(self.replica),
            "stage": int(self.stage),
            "rank": int(self.rank),
            "die_id": int(self.die_id),
            "usable_hbm_bytes": int(self.usable_hbm_bytes),
            "checkpoint_weight_bytes": int(self.checkpoint_weight_bytes),
            "prepared_weight_bytes": int(self.prepared_weight_bytes),
            "prepared_load_peak_bytes": int(self.prepared_load_peak_bytes),
            "vision_weight_bytes": int(self.vision_weight_bytes),
            "kv_cache_allocated_bytes": int(self.kv_cache_allocated_bytes),
            "kv_cache_valid_bytes": int(self.kv_cache_valid_bytes),
            "index_cache_allocated_bytes": int(self.index_cache_allocated_bytes),
            "index_cache_valid_bytes": int(self.index_cache_valid_bytes),
            "recurrent_state_bytes": int(self.recurrent_state_bytes),
            "draft_cache_bytes": int(self.draft_cache_bytes),
            "workspace_bytes": int(self.workspace_bytes),
            "reserve_bytes": int(self.reserve_bytes),
            "staging_bytes": int(self.staging_bytes),
            "dynamic_grant_bytes": int(self.dynamic_grant_bytes),
            "simultaneous_live_hbm_bytes": int(self.simultaneous_live_hbm_bytes),
            "reclaimable_hbm_bytes": int(self.reclaimable_hbm_bytes),
            "reclaimable_release_events": list(self.reclaimable_release_events),
            "simultaneous_peak_hbm_bytes": int(self.simultaneous_peak_hbm_bytes),
            "load_peak_hbm_bytes": int(self.load_peak_hbm_bytes),
            "free_hbm_headroom_bytes": int(self.free_hbm_headroom_bytes),
            "immediate_free_hbm_headroom_bytes": self.immediate_free_hbm_headroom_bytes,
            "post_reclaim_free_hbm_headroom_bytes": self.post_reclaim_free_hbm_headroom_bytes,
            "historical_free_hbm_headroom_bytes": self.historical_free_hbm_headroom_bytes,
            "host_dram_bytes": int(self.host_dram_bytes),
            "grants": [grant.to_dict() for grant in self.grants],
        }



@dataclass(frozen=True, slots=True)
class ResidentMemoryReceipt:
    """Authoritative per-die resident memory receipt keyed by scenario/phase/occurrence."""

    scenario: str
    phase: str
    occurrence: str
    vision_accounting: str
    dies: tuple[DieResidentReceipt, ...]
    allocation_context_digest: str = ""

    @property
    def allocation_digest(self) -> str:
        return compute_resident_memory_digest(
            self.scenario, self.phase, self.occurrence, self.vision_accounting,
            self.dies, allocation_context_digest=self.allocation_context_digest,
        )

    @property
    def live_die_hbm_bytes(self) -> int:
        return max((die.simultaneous_live_hbm_bytes for die in self.dies), default=0)

    @property
    def reclaimable_die_hbm_bytes(self) -> int:
        return max((die.reclaimable_hbm_bytes for die in self.dies), default=0)

    @property
    def peak_die_hbm_bytes(self) -> int:
        return max((die.simultaneous_peak_hbm_bytes for die in self.dies), default=0)

    @property
    def min_free_hbm_headroom_bytes(self) -> int:
        return min((die.free_hbm_headroom_bytes for die in self.dies), default=0)

    @property
    def min_immediate_free_hbm_headroom_bytes(self) -> int:
        return min((die.immediate_free_hbm_headroom_bytes for die in self.dies), default=0)

    @property
    def min_post_reclaim_free_hbm_headroom_bytes(self) -> int:
        return min((die.post_reclaim_free_hbm_headroom_bytes for die in self.dies), default=0)

    @property
    def min_historical_free_hbm_headroom_bytes(self) -> int:
        return min((die.historical_free_hbm_headroom_bytes for die in self.dies), default=0)

    def die_receipt(self, replica: int, stage: int, rank: int) -> DieResidentReceipt:
        for die in self.dies:
            if die.replica == replica and die.stage == stage and die.rank == rank:
                return die
        raise KeyError((replica, stage, rank))

    def to_dict(self) -> JsonObject:
        return {
            "scenario": self.scenario,
            "phase": self.phase,
            "occurrence": self.occurrence,
            "vision_accounting": self.vision_accounting,
            "allocation_digest": self.allocation_digest,
            "allocation_context_digest": self.allocation_context_digest,
            "live_die_hbm_bytes": self.live_die_hbm_bytes,
            "reclaimable_die_hbm_bytes": self.reclaimable_die_hbm_bytes,
            "peak_die_hbm_bytes": self.peak_die_hbm_bytes,
            "min_free_hbm_headroom_bytes": self.min_free_hbm_headroom_bytes,
            "min_immediate_free_hbm_headroom_bytes": self.min_immediate_free_hbm_headroom_bytes,
            "min_post_reclaim_free_hbm_headroom_bytes": self.min_post_reclaim_free_hbm_headroom_bytes,
            "min_historical_free_hbm_headroom_bytes": self.min_historical_free_hbm_headroom_bytes,
            "dies": [die.to_dict() for die in self.dies],
        }



@dataclass(frozen=True, slots=True)
class CacheLedgerProjection:
    """Internal per-die / per-stage / per-component exact integer cache projection.

    Pairs the frozen D0 Contract 3 ``ResidentMemoryReceipt`` with exact integer
    component allocations per PP stage so ``export/memory_ledger.py`` projects
    with 0 B multi-key bijection and zero shadow HBM recomputation.
    """

    receipt: ResidentMemoryReceipt
    bottleneck_rank_by_stage: tuple[int, ...]
    per_stage_component_batch_bytes: tuple[dict[str, int], ...]
    per_stage_component_per_req_bytes: tuple[dict[str, float], ...]
    active_layers_by_component: dict[str, tuple[int, ...]]
    cache_kind_by_component: dict[str, str]
    fixed_per_die_components: frozenset[str]
    normalized_block_size: int
    uses_hybrid_pool: bool = False



def compute_resident_memory_digest(
    scenario: str, phase: str, occurrence: str, vision_accounting: str,
    dies: Sequence[DieResidentReceipt], *, allocation_context_digest: str = "",
) -> str:
    """Compute a deterministic SHA-256 over per-die allocations, scratch, lifetimes, and placements."""
    del occurrence  # provenance metadata, not physical allocation content
    placement_key: Callable[[DieResidentReceipt], tuple[int, int, int, int]] = (
        lambda row: (int(row.replica), int(row.stage), int(row.rank), int(row.die_id))
    )
    ordered = sorted(dies, key=placement_key)
    payload = {
        "scenario": str(scenario), "phase": str(phase),
        "vision_accounting": str(vision_accounting),
        "allocation_context_digest": str(allocation_context_digest),
        "dies": [die.to_dict() for die in ordered],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


MXFP_GROUP_SIZE = 32
BF16_BYTES, FP32_BYTES = 2, 4
INT8_CHANNEL_AUX_BYTES = 8
INT4_CHANNEL_AUX_BYTES = 16
WEIGHT_QUANT_FORMATS: dict[str, dict[str, float | int]] = {
    "BF16": {"bytes": 2.0, "group": 0, "scale": 0, "aux": 0},
    "FP32": {"bytes": 4.0, "group": 0, "scale": 0, "aux": 0},
    "FP8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": 0},
    "W8A8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": INT8_CHANNEL_AUX_BYTES},
    "W4A8": {"bytes": 0.5, "group": 0, "scale": 0, "aux": INT4_CHANNEL_AUX_BYTES},
    "W4A16": {"bytes": 0.5, "group": MXFP_GROUP_SIZE, "scale": 2 * BF16_BYTES, "aux": 0},
    "MXFP8": {"bytes": 1.0, "group": MXFP_GROUP_SIZE, "scale": 1, "aux": 0},
    "MXFP4": {"bytes": 0.5, "group": MXFP_GROUP_SIZE, "scale": 1, "aux": 0},
    "INT8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": INT8_CHANNEL_AUX_BYTES},
    "INT4": {"bytes": 0.5, "group": 0, "scale": 0, "aux": INT4_CHANNEL_AUX_BYTES},
}



def _weight_format_storage_spec(fmt: str) -> dict[str, float | int]:
    """Canonical per-format storage spec aligned with registered ``quant_preset``."""
    spec = dict(WEIGHT_QUANT_FORMATS[fmt])
    if fmt in {"W4A8", "INT4"}:
        # Canonical W4A8_DYNAMIC routed experts store 1 per-channel FP32 scale per row.
        spec["aux"] = int(FP32_BYTES)
    return spec
