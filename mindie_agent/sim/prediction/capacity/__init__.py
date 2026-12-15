# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Placement-aware resident memory and dynamic request ownership.

[Role] Derive weight/cache geometry and account for live allocations.
[Invariants] Stored observations cannot overwrite geometry. Each replica owns
  its cache; PP stages and physical ranks retain separate capacities. A reserved
  pool and the bytes used inside it are not added twice. Cache allocation
  (payload/page tail/scale/page metadata) is reported separately from accesses.
  Every grant/selected/shared/reader holder owns an explicit physical backing
  (rank/stage/storage/tier/generation/range); one batch commits only when all
  physical-union candidates fit, and failed/admitted decisions never leak state.
[Timeouts & Locks] Bounded by layers and active requests, no I/O or locks.
[Side-Effect Policy] Mutates only this prediction's cache ledger.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TypeVar

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.catalog.cache import (
    cache_component_split,
    cache_row_split,
    layer_cache_components,
    local_kv_heads,
    owned_token_rows,
)
from mindie_agent.sim.catalog.cache_pages import (
    Allocation,
    AllocationPlan,
    CachePageGroup,
    CachePages,
)
from mindie_agent.sim.catalog.expert_slots import ExpertSlotPlan
from mindie_agent.sim.catalog.weight_terms import term_bytes, term_payload_bytes
from mindie_agent.sim.catalog.weights import (
    layer_weight_terms,
    stage_weight_bytes,
    stage_weight_terms,
)
from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, CacheDtypeBinding, StoragePoolId
from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.ir.window_lag import BounceBufferLease, MemoryPoolTier
from mindie_agent.sim.ir.workload_distribution import CacheOwnershipSpec
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.hardware import PhysicalRankMap
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.memory import (
    DieResidentReceipt,
    ResidentGrantEntry,
    ResidentMemoryReceipt,
)
from mindie_agent.sim.schema.model_types import (
    CacheRegionFormatSpec,
    QuantSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.runtime_contracts import SparseKvOffloadBudgetSpec

from ..runtime.contracts import (
    AllocationBinding,
    AllocationKey,
    BackingKey,
    CapacityDomainState,
    EventKey,
    OccurrenceKey,
    PoolKey,
)
from ..runtime.ledger import Ledger
from ..runtime.state import RuntimeState
from . import reporting
from .cache import _CacheStageParts
from .contracts import (
    CachePageGroupInput,
    MemoryPolicy,
    RankTokenOwners,
    _normalise_owner_spans,
)
from .ledger import (
    RecoverSsmRingBreakdown,
    ScheduledLeafMemory,
    _MemoryLedgerMixin,
    estimate_recover_ssm_snapshot_ring_bytes,
    prepared_weight_bytes,
    project_memory_capacity,
    recover_ssm_snapshot_ring_breakdown,
    settle_resident_memory,
)
from .residency import (
    ScheduledBounceBufferLease as ScheduledBounceBufferLease,
)
from .residency import (
    StoragePoolResidency as StoragePoolResidency,
)
from .residency import (
    _ep_rank_weight_signature,
    _ExpertRankSignature,
    _model_has_expert_quant_overrides,
    _PlacedStageWeights,
    _resolve_offload_ratios,
    _routed_expert_bytes_by_stage,
    _speculative_execution_policy,
    _wire_int,
    place_stage_weights,
)
from .residency import (
    memfabric_shared_host_bytes as memfabric_shared_host_bytes,
)

__all__ = [
    "Allocation",
    "AllocationBinding",
    "AllocationKey",
    "AllocationPlan",
    "BackingKey",
    "CachePages",
    "CapacityDomainState",
    "CaseSpec",
    "DieResidentReceipt",
    "EventKey",
    "HBM",
    "HOST_DRAM",
    "Ledger",
    "Mapping",
    "Memory",
    "MemoryPolicy",
    "OccurrenceKey",
    "PoolKey",
    "QuantSpec",
    "RecoverSsmRingBreakdown",
    "ResidentGrantEntry",
    "ResidentMemoryReceipt",
    "ScheduledLeafMemory",
    "ScheduledBounceBufferLease",
    "SSD_NVME",
    "StoragePoolId",
    "StoragePoolResidency",
    "annotations",
    "cache_component_split",
    "cache_row_split",
    "dataclass",
    "dtype_bytes",
    "estimate_recover_ssm_snapshot_ring_bytes",
    "layer_cache_components",
    "layer_weight_terms",
    "local_kv_heads",
    "math",
    "memfabric_shared_host_bytes",
    "owned_token_rows",
    "prepared_weight_bytes",
    "project_memory_capacity",
    "recover_ssm_snapshot_ring_breakdown",
    "replace",
    "stage_weight_bytes",
    "stage_weight_terms",
    "term_bytes",
    "term_payload_bytes",
    "settle_resident_memory",
]


MAX_STATIC_MEMORY_TEMPLATES = 16
MAX_STATIC_GEOMETRY_CACHE_ENTRIES = 256
_GeometryKey = tuple[str | int | bool | None, ...]
_Geometry = TypeVar("_Geometry")


def _cached_geometry(
    cache: dict[_GeometryKey, _Geometry], key: _GeometryKey, compute: Callable[[], _Geometry],
) -> _Geometry:
    hit = cache.get(key)
    if hit is not None:
        return hit
    value = compute()
    if len(cache) >= MAX_STATIC_GEOMETRY_CACHE_ENTRIES:
        cache.clear()
    cache[key] = value
    return value


def _rank_owners(raw: JsonValue) -> RankTokenOwners | None:
    if isinstance(raw, dict):
        raw = raw.get("token_spans") or raw.get("spans") or raw.get("rows", JsonNull.NULL)
    if is_wire_null(raw):
        return None
    label = "memory_token_owner_partition_invalid"
    rows = wire_array(raw, label)
    counts = tuple(row for row in rows if isinstance(row, int) and type(row) is not bool)
    if len(counts) == len(rows):
        return counts
    spans: list[tuple[int, int]] = []
    for row in rows:
        lo, hi = wire_array(row, label)
        spans.append((int(wire_number(lo, label)), int(wire_number(hi, label))))
    return tuple(spans)


def _policy_page_group(raw: JsonValue) -> CachePageGroupInput:
    group = CachePageGroup.from_mapping(wire_mapping(raw, "memory_cache_page_group_invalid"))
    declaration: CachePageGroupInput = {
        "tokens_per_page": group.tokens_per_page,
        "bytes_per_layer_page": group.bytes_per_layer_page,
        "bytes_per_group_page": group.bytes_per_group_page,
        "resident_tokens": group.resident_tokens.value if group.resident_tokens.present else None,
        "max_in_flight_tokens": group.max_in_flight_tokens,
        "recycling_pages": group.recycling_pages,
        "fixed_pages": group.fixed_pages,
        "allocation": group.allocation,
        "metadata_bytes_per_page": group.metadata_bytes_per_page,
        "metadata_scan": group.metadata_scan,
        "auxiliary": group.auxiliary,
    }
    if group.members:
        declaration["members"] = tuple({"layer": layer, "component": component} for layer, component in group.members)
    else:
        declaration["layers"] = group.layers
        declaration["components"] = group.components
    return declaration


def _policy_bounce_lease(raw: JsonValue) -> BounceBufferLease:
    lease = wire_mapping(raw, "memory_bounce_lease_invalid")
    pool_id = lease.get("storage_pool_id", JsonNull.NULL)
    return BounceBufferLease(
        MemoryPoolTier(str(lease["pool"])),
        wire_integer(lease["slot_count"], "memory_bounce_slot_count_invalid"),
        wire_integer(lease["slot_bytes"], "memory_bounce_slot_bytes_invalid"),
        EMPTY_SLOT if is_wire_null(pool_id) else Slot.of(StoragePoolId(str(pool_id))),
    )


def _memory_policy(raw: Mapping[str, JsonValue]) -> MemoryPolicy:
    settings = dict(raw)

    def number(key: str, default: float) -> float:
        return wire_number(settings.pop(key, default), f"memory_policy_invalid:{key}")

    def optional_number(key: str) -> float | None:
        value = settings.pop(key, JsonNull.NULL)
        return None if is_wire_null(value) else wire_number(value, f"memory_policy_invalid:{key}")

    def optional_integer(key: str) -> int | None:
        value = settings.pop(key, JsonNull.NULL)
        return None if is_wire_null(value) else wire_integer(value, f"memory_policy_invalid:{key}")

    pools = settings.pop("storage_pools", [HBM.value, HOST_DRAM.value, SSD_NVME.value])
    policy = MemoryPolicy(
        workspace_bytes=number("workspace_bytes", 0),
        graph_pool_bytes=number("graph_pool_bytes", 0),
        communication_buffer_bytes=number("communication_buffer_bytes", 0),
        runtime_bytes=number("runtime_bytes", 0),
        derive_workspace=bool(settings.pop("derive_workspace", True)),
        cache_page_groups=tuple(_policy_page_group(group) for group in wire_array(
            settings.pop("cache_page_groups", []), "memory_cache_page_groups_invalid",
        )),
        async_delayed_release_steps=optional_integer("async_delayed_release_steps"),
        async_in_flight_lookahead_steps=optional_integer("async_in_flight_lookahead_steps"),
        async_workspace_buffer_multiplier=optional_number("async_workspace_buffer_multiplier"),
        expert_ddr_ratio=optional_number("expert_ddr_ratio"),
        kvc_ddr_ratio=optional_number("kvc_ddr_ratio"),
        kvc_ssd_ratio=optional_number("kvc_ssd_ratio"),
        concurrent_workspace_copies=wire_integer(
            settings.pop("concurrent_workspace_copies", 1), "memory_concurrent_workspace_copies_invalid",
        ),
        temporary_dequant_bytes=number("temporary_dequant_bytes", 0),
        rank_token_owners=_rank_owners(settings.pop("rank_token_owners", JsonNull.NULL)),
        storage_pools=tuple(StoragePoolId(str(pool)) for pool in wire_array(pools, "memory_storage_pools_invalid")),
        bounce_buffer_leases=tuple(_policy_bounce_lease(lease) for lease in wire_array(
            settings.pop("bounce_buffer_leases", []), "memory_bounce_leases_invalid",
        )),
    )
    if settings:
        raise TypeError(f"memory_policy_unknown_setting:{next(iter(settings))}")
    return policy


@dataclass(frozen=True, slots=True)
class _StaticMemoryTemplate:
    """Immutable workspace-independent weight placement and accounting."""

    enable_shared_expert_dp: bool
    enable_pcp_o_proj_weight_sharding: bool
    dcp_q_replicate: bool
    slot_plans: Mapping[int, ExpertSlotPlan] | None
    vision_accounting: str
    engram_host_dram_bytes: tuple[float, ...]
    c8_static_channel_scale_by_stage: tuple[int, ...]
    ep_rank_sigs: tuple[tuple[_ExpertRankSignature, ...], ...]
    ep_static_ledgers: tuple[Mapping[str, tuple[float, ...]], ...]
    weight_placements: tuple[tuple[tuple[int | None, int, bool], tuple[_PlacedStageWeights, ...]], ...]


def _sparse_offload_budget_dict(budget: SparseKvOffloadBudgetSpec, pp: int) -> JsonObject:
    raw_opts = budget.options.value.to_wire_value() if budget.options.present else {}
    opts_obj: JsonObject = raw_opts if isinstance(raw_opts, dict) else {}
    static_stage: list[JsonValue] = (
        list(budget.static_npu_bytes_per_stage_rank.value)
        if budget.static_npu_bytes_per_stage_rank.present
        else [0.0] * pp
    )
    return {
        "implementation": budget.implementation,
        "options": opts_obj,
        "tp": budget.tp,
        "tp_groups": [list(group) for group in budget.tp_groups],
        "offload_layers": list(budget.offload_layers),
        "offload_layers_by_stage": [list(group) for group in budget.offload_layers_by_stage],
        "full_indexer_layers": list(budget.full_indexer_layers),
        "shared_indexer_layers": list(budget.shared_indexer_layers),
        "kv_row_bytes": budget.kv_row_bytes,
        "index_row_bytes": budget.index_row_bytes,
        "kv_row_bytes_by_layer": {str(e.layer_index): e.value for e in budget.kv_row_bytes_by_layer},
        "index_row_bytes_by_layer": {str(e.layer_index): e.value for e in budget.index_row_bytes_by_layer},
        "block_size": budget.block_size,
        "topk_buffer_size": budget.topk_buffer_size,
        "copy_sfa_pool_capacity": budget.copy_sfa_pool_capacity,
        "topk_buffer_rows": budget.topk_buffer_rows,
        "topk_buffer_width": budget.topk_buffer_width,
        "topk_buffer_bytes_per_layer": budget.topk_buffer_bytes_per_layer,
        "lru_table_bytes_per_layer": budget.lru_table_bytes_per_layer,
        "slot_map_bytes_per_layer": budget.slot_map_bytes_per_layer,
        "static_npu_bytes_per_offload_layer": budget.static_npu_bytes_per_offload_layer,
        "static_npu_bytes_per_stage_rank": static_stage,
        "dram_pool_bytes_per_dp": budget.dram_pool_bytes_per_dp,
        "dram_alignment_reserve_bytes": budget.dram_alignment_reserve_bytes,
        "usable_dram_bytes_per_dp": budget.usable_dram_bytes_per_dp,
        "usable_dram_bytes_per_layer": budget.usable_dram_bytes_per_layer,
        "dram_block_bytes": budget.dram_block_bytes,
        "dram_limit_blocks": budget.dram_limit_blocks,
        "dram_max_tokens_per_dp": budget.dram_max_tokens_per_dp,
        "workload_limit_blocks": budget.workload_limit_blocks,
        "active_npu_kv_layers": budget.active_npu_kv_layers,
        "h2d_effective_bw_gbps": budget.h2d_effective_bw_gbps,
        "d2h_effective_bw_gbps": budget.d2h_effective_bw_gbps,
        "h2d_alpha_us": budget.h2d_alpha_us,
        "d2h_alpha_us": budget.d2h_alpha_us,
    }


class Memory(_MemoryLedgerMixin):
    """Placement-aware memory model and allocation ledger for one prediction."""

    ledger_domain: CapacityDomainState | None
    runtime_state: Slot[RuntimeState]
    fleet_weight_capacity = staticmethod(reporting.fleet_weight_capacity)
    rank_capacity_failure = staticmethod(reporting.rank_capacity_failure)

    def __init__(
        self, case: CaseSpec, policy: MemoryPolicy | None = None, *,
        workspace_tokens: int | None = None, cache_state_abi: CacheDtypeBinding | None = None,
        cache_ownership: Sequence[CacheOwnershipSpec] | None = None,
    ) -> None:
        self.sharding_policy = self._declared_sharding_policy(case)
        self.speculative_policy = _speculative_execution_policy(case.runtime)
        owners = tuple(cache_ownership) if cache_ownership is not None else ()
        snapshot_pools: dict[tuple[str, int, int, int], int] = {}
        parallel = case.runtime.parallel
        rank_count = parallel.dp * parallel.pp * parallel.tp * parallel.pcp
        for owner in owners:
            if not isinstance(owner, CacheOwnershipSpec):
                raise ValueError("cache_ownership_requires_typed_specs")
            limits = (owner.max_recurrent_snapshots_per_rank, owner.recurrent_snapshot_hbm_bytes)
            if any(type(limit) is not int or limit < 0 for limit in limits):
                raise ValueError("invalid_recurrent_snapshot_pool")
            if not all(limits):
                continue
            if not owner.producer_ranks:
                raise ValueError("recurrent_snapshot_pool_requires_producer_ranks")
            size = owner.recurrent_snapshot_hbm_bytes
            for rank in owner.producer_ranks:
                if type(rank) is not int or not 0 <= rank < rank_count:
                    raise ValueError(f"recurrent_snapshot_rank_out_of_range:{rank}")
                key = owner.pool_id, owner.instance_id, owner.dp_replica, rank
                if snapshot_pools.setdefault(key, size) != size:
                    raise ValueError(f"conflicting_recurrent_snapshot_pool:{key}")
        self._snapshot_pool_bytes: dict[int, int] = {}
        for (_, _, _, rank), size in snapshot_pools.items():
            self._snapshot_pool_bytes[rank] = self._snapshot_pool_bytes.get(rank, 0) + size
        self.cache_state_abi = cache_state_abi
        if cache_state_abi is not None and cache_state_abi.prefill_kv_handoff_dtype.present:
            prefill_spec = CacheRegionFormatSpec(
                region_key="gqa_kv:prefill",
                dtype=cache_state_abi.main_kv_dtype.value,
            )
            updated_policy = case.model.cache_policy.with_region(prefill_spec)
            updated_model = replace(case.model, cache_policy=updated_policy)
            case = replace(case, model=updated_model)
        self.case = case
        self._cached_placement = None
        self.policy = policy if policy is not None else _memory_policy(case.runtime.memory)
        p = case.runtime.parallel
        resolved_ws_tokens = self._resolve_workspace_tokens(workspace_tokens)
        self.workspace_tokens = resolved_ws_tokens
        offload = _resolve_offload_ratios(case, self.policy)
        partition = case.runtime.pp_layer_partition.value_or(())
        self.layers = tuple(partition or (
            (case.model.layers // p.pp + (stage < case.model.layers % p.pp))
            for stage in range(p.pp)
        ))
        self.layer_stage = tuple(stage for stage, count in enumerate(self.layers) for _ in range(count))
        from mindie_agent.sim.catalog.speculative_state import resolve_speculative_query_tokens
        declared = case.runtime.speculative_input.draft_proposal_count
        self.query_tokens = (
            self.speculative_policy.verify_query_tokens if self.speculative_policy is not None
            else resolve_speculative_query_tokens(case.runtime)
        )
        if (self.speculative_policy is None
                and case.model.cache_policy.cache_allocator == "paired_sfa"
                and declared > 0):
            self.query_tokens = declared + 1
        from mindie_agent.sim.catalog.paired_sfa import page_groups
        paired_groups = page_groups(case, dict(enumerate(self.layer_stage)), self.query_tokens)
        self.paired_sfa = bool(paired_groups)
        if paired_groups and self.policy.cache_page_groups:
            raise ValueError("paired_sfa_and_explicit_cache_page_groups_conflict")
        self.pages = CachePages(
            paired_groups or tuple(
                wire_mapping(project_json(group), "memory_cache_page_group_invalid")
                for group in self.policy.cache_page_groups
            ),
            {layer.index: set(layer_cache_components(
                case.model, layer, p, case.runtime.max_model_len,
                capacity_padded=False, runtime=Slot.of(case.runtime),
                query_tokens=Slot.of(self.query_tokens) if self.query_tokens is not None else EMPTY_SLOT)) for layer in case.model.layer_plans},
            self.layer_stage,
        )
        from mindie_agent.sim.catalog.cache_ownership import _active_draft_kind
        self.draft_kind = _active_draft_kind(case.model, Slot.of(case.runtime))
        self.offload = offload
        self.kvc_hbm_ratio = max(
            0.0, 1.0 - self.offload["kvc_ddr_ratio"] - self.offload["kvc_ssd_ratio"]
        )
        self._cache_components: dict[_GeometryKey, list[_CacheStageParts]] = {}
        self._cohort_cache_parts: dict[_GeometryKey, list[dict[str, float]]] = {}
        self._cohort_cache_bytes: dict[_GeometryKey, list[float]] = {}
        tpl = self._static_weights(IdentityKey(case), self.layers, tuple(offload.items()), self.draft_kind)
        self.enable_shared_expert_dp = tpl.enable_shared_expert_dp
        self.enable_pcp_o_proj_weight_sharding = tpl.enable_pcp_o_proj_weight_sharding
        self.dcp_q_replicate = tpl.dcp_q_replicate
        self.slot_plans = tpl.slot_plans
        self.vision_accounting = tpl.vision_accounting
        self.engram_host_dram_bytes = list(tpl.engram_host_dram_bytes)
        self.c8_static_channel_scale_by_stage = tpl.c8_static_channel_scale_by_stage
        self._ep_rank_sigs = tpl.ep_rank_sigs
        self._ep_static_ledgers = tpl.ep_static_ledgers
        self._weight_placements = dict(tpl.weight_placements)
        per_ep_staging = self._compute_staging_by_ep(case, p, resolved_ws_tokens)
        self._apply_stage_weight_ledgers(p, self._ep_static_ledgers, per_ep_staging)
        self._init_workspace_capacity(case, p, resolved_ws_tokens)
        self._init_allocation_state(case, p)

    @staticmethod
    def _declared_sharding_policy(case: CaseSpec) -> PerLinearShardingPolicy | None:
        essence = case.runtime.engine_feature_essence
        policy = essence.value.sharding if essence.present else None
        if policy is not None and not policy.rules and policy.strict_total_coverage:
            return None
        return policy

    @staticmethod
    @_bounded_lru_cache(maxsize=MAX_STATIC_MEMORY_TEMPLATES)
    def _static_weights(
        case: IdentityKey[CaseSpec], layers: tuple[int, ...],
        offload: tuple[tuple[str, float], ...], draft_kind: str,
    ) -> _StaticMemoryTemplate:
        geometry = Memory.__new__(Memory)
        geometry.case = case.value
        geometry._cached_placement = None
        geometry.layers = layers
        geometry.layer_stage = tuple(stage for stage, count in enumerate(layers) for _ in range(count))
        geometry.offload = dict(offload)
        geometry.draft_kind = draft_kind
        geometry.sharding_policy = Memory._declared_sharding_policy(case.value)
        geometry._weight_placements = {}
        geometry._init_weights(case.value, case.value.runtime.parallel)
        return _StaticMemoryTemplate(
            enable_shared_expert_dp=geometry.enable_shared_expert_dp,
            enable_pcp_o_proj_weight_sharding=geometry.enable_pcp_o_proj_weight_sharding,
            dcp_q_replicate=geometry.dcp_q_replicate,
            slot_plans=geometry.slot_plans,
            vision_accounting=geometry.vision_accounting,
            engram_host_dram_bytes=tuple(geometry.engram_host_dram_bytes),
            c8_static_channel_scale_by_stage=geometry.c8_static_channel_scale_by_stage,
            ep_rank_sigs=geometry._ep_rank_sigs,
            ep_static_ledgers=geometry._ep_static_ledgers,
            weight_placements=tuple(geometry._weight_placements.items()),
        )

    def with_workspace_tokens(self, workspace_tokens: int | None) -> Memory:
        """Return a fresh ``Memory`` for ``workspace_tokens`` reusing static weights & pages."""
        resolved_ws_tokens = self._resolve_workspace_tokens(workspace_tokens)
        case = self.case
        p = case.runtime.parallel
        clone = type(self).__new__(type(self))
        clone.case = case
        clone._cached_placement = self._cached_placement
        clone.cache_state_abi = self.cache_state_abi
        clone._snapshot_pool_bytes = self._snapshot_pool_bytes
        clone.sharding_policy = self.sharding_policy
        clone.speculative_policy = self.speculative_policy
        clone.policy = self.policy
        clone.workspace_tokens = resolved_ws_tokens
        clone.layers = self.layers
        clone.layer_stage = self.layer_stage
        clone.query_tokens = self.query_tokens
        clone.paired_sfa = self.paired_sfa
        clone.pages = self.pages
        clone.draft_kind = self.draft_kind
        clone.offload = dict(self.offload)
        clone.kvc_hbm_ratio = self.kvc_hbm_ratio
        clone.enable_shared_expert_dp = self.enable_shared_expert_dp
        clone.enable_pcp_o_proj_weight_sharding = self.enable_pcp_o_proj_weight_sharding
        clone.dcp_q_replicate = self.dcp_q_replicate
        clone.slot_plans = self.slot_plans
        clone.vision_accounting = self.vision_accounting
        clone.engram_host_dram_bytes = list(self.engram_host_dram_bytes)
        clone.c8_static_channel_scale_by_stage = self.c8_static_channel_scale_by_stage
        clone._ep_rank_sigs = self._ep_rank_sigs
        clone._ep_static_ledgers = self._ep_static_ledgers
        clone._weight_placements = self._weight_placements
        clone._rank_ep_ids = self._rank_ep_ids
        clone._cache_components = self._cache_components
        clone._cohort_cache_parts = self._cohort_cache_parts
        clone._cohort_cache_bytes = self._cohort_cache_bytes
        per_ep_staging = clone._compute_staging_by_ep(case, p, resolved_ws_tokens)
        clone._apply_stage_weight_ledgers(p, clone._ep_static_ledgers, per_ep_staging)
        clone._init_workspace_capacity(case, p, resolved_ws_tokens, rank_ep_ids=clone._rank_ep_ids)
        clone._init_allocation_state(case, p)
        return clone

    def _init_weights(self, case: CaseSpec, p: ParallelSpec) -> None:
        sharding_ov = case.runtime.sharding_overrides
        shared_expert_dp = sharding_ov.enable_shared_expert_dp
        pcp_o_proj_shard = sharding_ov.enable_pcp_o_proj_weight_sharding
        from mindie_agent.sim.catalog.context_parallel import dcp_q_replicate_enabled
        has_sparse_mla = any(
            lp.indexer or lp.owns_topk or lp.topk_owner_layer_id >= 0 or lp.index_k_owner_layer_id >= 0
            for lp in case.model.layer_plans
        )
        dcp_q_rep = (
            int(p.cp) > 1
            and any(lp.attention == "mla" for lp in case.model.layer_plans)
            and dcp_q_replicate_enabled(
                Slot.of(case.runtime),
                pcp_factor=int(p.dcp_pcp_factor),
                dp_width=int(p.dcp_dp_width),
                sparse=has_sparse_mla,
            )
        )
        self.enable_shared_expert_dp = shared_expert_dp
        self.enable_pcp_o_proj_weight_sharding = pcp_o_proj_shard
        self.dcp_q_replicate = dcp_q_rep
        self.slot_plans = None
        mixed_expert_quant = _model_has_expert_quant_overrides(case.model)
        if (int(p.redundant_experts_per_rank or 0) > 0
                or mixed_expert_quant
                or any(plan.ffn == "moe" and int(plan.num_experts) > 0
                       and int(plan.num_experts) % max(1, int(p.ep)) != 0
                       for plan in case.model.layer_plans)):
            from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
            from mindie_agent.sim.schema.runtime_features import split_routing_features
            _logical, slot_routing = split_routing_features(
                dict(case.runtime.routing or {}))
            moe_plans = [
                plan for plan in case.model.layer_plans
                if plan.ffn == "moe" and int(plan.num_experts) > 0
            ]
            if moe_plans:
                self.slot_plans = MappingProxyType({
                    plan.index: expert_slot_plan(
                        plan, p, routing=slot_routing)
                    for plan in moe_plans
                })
        vis_ov = case.runtime.execution_overrides.vision_accounting
        declared_vis = vis_ov.value.mode if vis_ov.present else ""
        self.vision_accounting = (
            declared_vis
            or (
                "full_checkpoint"
                if (case.model.vision.present and (
                    not case.model.auxiliary.present or case.model.auxiliary.value.include_vision_weights
                ))
                else "text_backbone"
            )
        )
        include_vision_opt = self.vision_accounting == "full_checkpoint"
        self._init_stage_weight_ledgers(
            case, p,
            include_vision_opt=include_vision_opt,
            mixed_expert_quant=mixed_expert_quant,
        )
        stages = self._placed_stage_weights(0 if self.slot_plans is not None else None, include_vision=include_vision_opt)
        self.engram_host_dram_bytes = [
            float(sum(w.host_bytes for w in stage.allocations if w.term.category in {"engram_table", "ple_table"}))
            for stage in stages
        ]
        self.c8_static_channel_scale_by_stage = self._resolve_c8_static_channel_scale_by_stage(case, p)

    def _placed_stage_weights(
        self, ep_rank: int | None, *, include_vision: bool, rank: int = 0,
    ) -> tuple[_PlacedStageWeights, ...]:
        case = self.case
        p = case.runtime.parallel
        # Rank only affects geometry when a rule binds placement to mesh coordinates.
        rank = rank if self.sharding_policy is not None else 0
        key = ep_rank, rank, include_vision
        if key not in self._weight_placements:
            slot_plans: dict[int | str, ExpertSlotPlan] | None = (
                {index: plan for index, plan in self.slot_plans.items()}
                if self.slot_plans is not None else None
            )
            all_terms = stage_weight_terms(
                case.model, p, include_draft=bool(self.draft_kind), draft_kind=self.draft_kind,
                include_engram_tables=Slot.of(True), include_vision=Slot.of(include_vision),
                layer_partition=Slot.of(self.layers),
                slot_plans=Slot.of(slot_plans) if slot_plans is not None else EMPTY_SLOT,
                ep_rank=Slot.of(ep_rank) if ep_rank is not None else EMPTY_SLOT, runtime=Slot.of(case.runtime),
            )
            width = p.tp * p.pcp
            replica, stage_rank = divmod(rank, width * p.pp)
            lane = stage_rank % width
            self._weight_placements[key] = tuple(
                place_stage_weights(self, terms, stage=stage, rank=(replica * p.pp + stage) * width + lane)
                for stage, terms in enumerate(all_terms)
            )
        return self._weight_placements[key]

    def _weights_on_die(self, replica: int, stage: int, rank: int, *, include_vision: bool) -> _PlacedStageWeights:
        ep_rank = self._rank_ep_ids[replica][stage][rank] if self.slot_plans is not None else None
        physical_rank = (replica * self.case.runtime.parallel.pp + stage) * self.width + rank
        return self._placed_stage_weights(ep_rank, include_vision=include_vision, rank=physical_rank)[stage]

    def _recurrent_snapshot_bytes(self, replica: int, stage: int, rank: int) -> int:
        physical_rank = (replica * self.case.runtime.parallel.pp + stage) * self.width + rank
        return self._snapshot_pool_bytes.get(physical_rank, 0)

    def _compute_single_ep_weight_ledger(
        self, *, ep_rank: int | None, include_vision_opt: bool,
    ) -> dict[str, list[float]]:
        stages = self._placed_stage_weights(ep_rank, include_vision=include_vision_opt)
        net: list[float] = [stage.hbm_bytes for stage in stages]
        net_payload: list[float] = [sum(w.hbm_payload_bytes for w in stage.allocations) for stage in stages]
        # Expert offload is a split of the same placed backing, while staging is transient.
        routed = [tuple(w for w in stage.allocations if w.is_routed_expert) for stage in stages]
        saved: list[float] = [sum(w.host_bytes for w in weights) for weights in routed]
        routed_payload: list[float] = [sum(w.entry.storage_bytes for w in weights) for weights in routed]
        saved_payload: list[float] = [sum(w.entry.storage_bytes - w.hbm_payload_bytes for w in weights) for weights in routed]
        return {
            "gross": [hbm + host for hbm, host in zip(net, saved, strict=True)], "net": net,
            "payload": net_payload, "meta": [total - payload for total, payload in zip(net, net_payload, strict=True)],
            "routed": [sum(w.hbm_bytes + w.host_bytes for w in weights) for weights in routed],
            "routed_payload": routed_payload, "saved": saved, "saved_payload": saved_payload,
        }

    def _compute_staging_by_ep(self, case: CaseSpec, p: ParallelSpec, resolved_ws_tokens: int) -> tuple[list[float], ...]:
        off_ratio = self.offload["expert_ddr_ratio"]
        n_entries = len(self._ep_static_ledgers)
        if off_ratio <= 0.0:
            return tuple([0.0] * p.pp for _ in range(n_entries))
        if n_entries > 1 and self._ep_rank_sigs:
            stg_cache: dict[tuple[_ExpertRankSignature, ...], list[float]] = {}
            out: list[list[float]] = []
            for rank_i, sig in enumerate(self._ep_rank_sigs):
                cached = stg_cache.get(sig)
                if cached is None:
                    _, _, stage_stg = _routed_expert_bytes_by_stage(
                        case, self.layer_stage, workspace_tokens=max(1, resolved_ws_tokens),
                        slot_plans=self.slot_plans, ep_rank=rank_i,
                    )
                    cached = [off_ratio * v for v in stage_stg]
                    stg_cache[sig] = cached
                out.append(list(cached))
            return tuple(out)
        _, _, stage_stg = _routed_expert_bytes_by_stage(
            case, self.layer_stage, workspace_tokens=max(1, resolved_ws_tokens),
            slot_plans=self.slot_plans, ep_rank=(0 if self.slot_plans is not None else None),
        )
        return ([off_ratio * v for v in stage_stg],)

    def _apply_stage_weight_ledgers(
        self,
        p: ParallelSpec,
        static_rows: Sequence[Mapping[str, Sequence[float]]],
        per_ep_staging: Sequence[Sequence[float]],
    ) -> None:
        n_ep = len(static_rows)
        if n_ep > 1:
            derive_ws = bool(self.policy.derive_workspace)
            def worst_rank(stage: int) -> int:
                def usage(rank: int) -> tuple[float, float]:
                    net = static_rows[rank]["net"][stage]
                    staging = per_ep_staging[rank][stage] if derive_ws else 0.0
                    return net + staging, net

                return max(range(n_ep), key=usage)

            worst_ep = tuple(worst_rank(stage) for stage in range(p.pp))
            self.bottleneck_ep_rank_by_stage = worst_ep
            self.gross_weights_by_ep_rank = tuple(list(row["gross"]) for row in static_rows)
            self.weights_by_ep_rank = tuple(list(row["net"]) for row in static_rows)
            self.expert_staging_by_ep_rank = tuple(list(stg) for stg in per_ep_staging)
            self.gross_weights = [static_rows[worst_ep[st]]["gross"][st] for st in range(p.pp)]
            self.weights = [static_rows[worst_ep[st]]["net"][st] for st in range(p.pp)]
            self.weights_payload = [static_rows[worst_ep[st]]["payload"][st] for st in range(p.pp)]
            self.weights_quant_metadata = [static_rows[worst_ep[st]]["meta"][st] for st in range(p.pp)]
            self.routed_expert_bytes = [static_rows[worst_ep[st]]["routed"][st] for st in range(p.pp)]
            self.routed_expert_payload_bytes = [static_rows[worst_ep[st]]["routed_payload"][st] for st in range(p.pp)]
            self.expert_hbm_saved = [static_rows[worst_ep[st]]["saved"][st] for st in range(p.pp)]
            self.expert_payload_hbm_saved = [static_rows[worst_ep[st]]["saved_payload"][st] for st in range(p.pp)]
            self.expert_staging_workspace = [per_ep_staging[worst_ep[st]][st] for st in range(p.pp)]
            return

        single = static_rows[0]
        stg_0 = list(per_ep_staging[0])
        self.bottleneck_ep_rank_by_stage = (0,) * p.pp
        self.gross_weights_by_ep_rank = (list(single["gross"]),)
        self.weights_by_ep_rank = (list(single["net"]),)
        self.expert_staging_by_ep_rank = (list(stg_0),)
        self.gross_weights = list(single["gross"])
        self.weights = list(single["net"])
        self.weights_payload = list(single["payload"])
        self.weights_quant_metadata = list(single["meta"])
        self.routed_expert_bytes = list(single["routed"])
        self.routed_expert_payload_bytes = list(single["routed_payload"])
        self.expert_hbm_saved = list(single["saved"])
        self.expert_payload_hbm_saved = list(single["saved_payload"])
        self.expert_staging_workspace = stg_0

    def _init_stage_weight_ledgers(
        self,
        case: CaseSpec,
        p: ParallelSpec,
        *,
        include_vision_opt: bool,
        mixed_expert_quant: bool,
    ) -> None:
        ep = max(1, int(p.ep))
        static_keys = (
            "gross", "net", "payload", "meta",
            "routed", "routed_payload", "saved", "saved_payload",
        )
        if self.slot_plans is not None and ep > 1:
            from mindie_agent.sim.catalog.weight_layer_terms import _layer_resolved_quant
            layer_quants = (
                {plan.index: _layer_resolved_quant(case.model, plan)
                 for plan in case.model.layer_plans if plan.index in self.slot_plans}
                if mixed_expert_quant else None
            )
            sig_cache: dict[tuple[_ExpertRankSignature, ...], dict[str, list[float]]] = {}
            per_ep: list[dict[str, list[float]]] = []
            sigs: list[tuple[_ExpertRankSignature, ...]] = []
            for rank_i in range(ep):
                sig = _ep_rank_weight_signature(
                    case.model, self.slot_plans, rank_i,
                    mixed_quant=mixed_expert_quant, layer_quants=layer_quants,
                )
                sigs.append(sig)
                entry = sig_cache.get(sig)
                if entry is None:
                    entry = self._compute_single_ep_weight_ledger(
                        ep_rank=rank_i,
                        include_vision_opt=include_vision_opt,
                    )
                    sig_cache[sig] = entry
                per_ep.append(entry)
            self._ep_rank_sigs = tuple(sigs)
            self._ep_static_ledgers = tuple(
                MappingProxyType({k: tuple(row[k]) for k in static_keys}) for row in per_ep
            )
            return

        single = self._compute_single_ep_weight_ledger(
            ep_rank=(0 if self.slot_plans is not None else None),
            include_vision_opt=include_vision_opt,
        )
        self._ep_rank_sigs = ()
        self._ep_static_ledgers = (MappingProxyType({k: tuple(single[k]) for k in static_keys}),)

    def _ep_rank_for_die(self, replica: int, stage: int, local_rank: int, placement: PhysicalRankMap | None = None) -> int:
        from mindie_agent.sim.schema.common import ModelingError
        from mindie_agent.sim.schema.parallel import ReplicaLocalRank

        p = self.case.runtime.parallel
        if p.ep <= 1:
            return 0
        if placement is None:
            placement = self.case.machine.validate_placement(p)
        try:
            return int(placement.coord_for(replica, stage, ReplicaLocalRank(local_rank)).ep_rank)
        except ModelingError as exc:
            if p.rank_table.present and str(exc).startswith("rank_table_rank_unassigned:"):
                raise ModelingError(f"ep_rank_membership_missing:{replica}:{stage}:{local_rank}") from exc
            raise

    def _resolve_c8_static_channel_scale_by_stage(self, case: CaseSpec, p: ParallelSpec) -> tuple[int, ...]:
        """Resolve fixed per-die load-time GQA static C8/FAQuant scale/offset planes."""
        from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE
        from mindie_agent.sim.catalog.cache_format import (
            FAQUANT_KV_TAG,
            _declared_kv_tag,
            dense_c8_kv_planes,
            gqa_kv_formats,
            resolve_layer_cache_abis,
        )

        model = case.model
        pp = max(1, int(p.pp))
        stage_bytes = [0] * pp
        if not model.layer_plans:
            return tuple(stage_bytes)
        is_faquant = _declared_kv_tag(model).upper().replace("-", "_") == FAQUANT_KV_TAG
        allowed_freq = {"checkpoint", "layer"} if is_faquant else {"checkpoint"}
        block = max(1, int(case.runtime.kv_block_size or DEFAULT_CACHE_BLOCK_SIZE))
        declared_scale = model.cache_policy.kv_scale_dtype
        scale_options = {"scale_dtype": str(declared_scale).strip().lower()} if declared_scale else {}
        for plan in model.layer_plans:
            if plan.attention not in {"gqa", "projection_only"}:
                continue
            key_fmt, val_fmt, _shared = gqa_kv_formats(model, plan=Slot.of(plan))
            is_static_c8 = (
                (key_fmt.dtype == "int8" and key_fmt.scale_dtype == "none")
                or (val_fmt.dtype == "int8" and val_fmt.scale_dtype == "none")
            )
            if not is_static_c8:
                continue
            stage = self.layer_stage[plan.index] if plan.index < len(self.layer_stage) else pp - 1
            if 0 <= int(plan.kv_owner_layer_id) < int(plan.index):
                if is_faquant:
                    heads = local_kv_heads(int(plan.num_kv_heads or model.num_kv_heads), int(p.tp))
                    q_heads = max(1, int(plan.num_heads or model.num_heads) // max(1, int(p.tp)))
                    head_dim = int(plan.head_dim or model.head_dim)
                    if heads > 0 and head_dim > 0:
                        q_planes = dense_c8_kv_planes(
                            heads, block, head_dim,
                            faquant=True, num_q_heads=q_heads, **scale_options,
                        )
                        stage_bytes[stage] += sum(
                            int(pl.bytes_per_unit)
                            for pl in q_planes
                            if pl.allocation_frequency == "layer" and pl.write_trigger == "load"
                        )
                continue
            abis = resolve_layer_cache_abis(
                model, plan, p, runtime=Slot.of(case.runtime), stage=stage,
            )
            per_layer = sum(
                int(pl.bytes_per_unit)
                for abi in abis
                for pl in abi.planes
                if pl.allocation_frequency in allowed_freq and pl.write_trigger == "load"
            )
            stage_bytes[stage] += per_layer
        return tuple(stage_bytes)

    def _init_workspace_capacity(self, case: CaseSpec, p: ParallelSpec, workspace_tokens: int, *, rank_ep_ids: tuple[tuple[tuple[int, ...], ...], ...] | None = None) -> None:
        async_enabled = bool(case.runtime.async_scheduling)
        self.async_delayed_release_steps = (
            (1 if async_enabled else 0) if self.policy.async_delayed_release_steps is None
            else max(0, int(self.policy.async_delayed_release_steps))
        )
        self.async_in_flight_lookahead_steps = (
            (1 if async_enabled else 0) if self.policy.async_in_flight_lookahead_steps is None
            else max(0, int(self.policy.async_in_flight_lookahead_steps))
        )
        self.async_workspace_buffer_multiplier = (
            (1.0 if async_enabled else 0.0) if self.policy.async_workspace_buffer_multiplier is None
            else max(0.0, float(self.policy.async_workspace_buffer_multiplier))
        )
        copies = self.policy.concurrent_workspace_copies
        if isinstance(copies, bool) or not isinstance(copies, int) or copies < 1:
            raise ValueError("memory_concurrent_workspace_copies_requires_positive_integer")
        self.concurrent_workspace_copies = copies
        temporary = self.policy.temporary_dequant_bytes
        if (isinstance(temporary, bool) or not isinstance(temporary, (int, float))
                or not math.isfinite(float(temporary)) or float(temporary) < 0.0):
            raise ValueError("memory_temporary_dequant_bytes_requires_nonnegative")
        self.temporary_dequant_bytes = float(temporary)
        width = p.tp * p.pcp
        self.async_workspace = (
            self._async_inflight_workspace(workspace_tokens)
            if self.policy.derive_workspace and self.async_workspace_buffer_multiplier > 0
            else [0.0] * p.pp
        )
        base_workspace = (self._workspace(workspace_tokens) if self.policy.derive_workspace
                          else [0.0] * p.pp)
        self.workspace_base = [value * copies for value in base_workspace]
        staging_workspace = (self.expert_staging_workspace if self.policy.derive_workspace
                             else [0.0] * p.pp)
        self.workspace_expert_staging = list(staging_workspace)
        budget_slot = case.runtime.execution_overrides.sparse_kv_offload_budget
        self.sparse_offload = _sparse_offload_budget_dict(budget_slot.value, p.pp) if budget_slot.present else None
        self._memfabric_host_rows = (0, 0)
        if budget_slot.present:
            budget = budget_slot.value
            use_copy_sfa = budget.options.present and budget.options.value.use_fused_copy_sfa.value_or(False)
            if (use_copy_sfa and case.model.activation_dtype == "bf16"
                    and case.machine.arch_family.upper() == "A3"):
                row_sizes = {entry.layer_index: entry.value for entry in budget.kv_row_bytes_by_layer}
                layers = [case.model.layer_plans[index] for index in budget.offload_layers]
                if all(
                    row_sizes.get(layer.index)
                    == 2 * (layer.kv_lora_rank + layer.qk_rope_head_dim)
                    for layer in layers
                ):
                    self._memfabric_host_rows = (
                        sum(2 * layer.kv_lora_rank for layer in layers),
                        sum(2 * layer.qk_rope_head_dim for layer in layers),
                    )
            static_offload: list[float] = (
                list(budget.static_npu_bytes_per_stage_rank.value)
                if budget.static_npu_bytes_per_stage_rank.present
                else [0.0] * p.pp
            )
        else:
            static_offload = [0.0] * p.pp
        self.workspace_static_offload = list(static_offload)
        self.workspace = [
            base + extra + stage_buf + offload
            for base, extra, stage_buf, offload in zip(
                self.workspace_base, self.async_workspace, staging_workspace, static_offload, strict=True,
            )
        ]
        self.temporary_dequant = [self.temporary_dequant_bytes] * p.pp
        self.width = max(1, int(width))
        owner_placement = self.policy.rank_token_owners
        if owner_placement is None:
            owners_slot = case.runtime.execution_overrides.rank_token_owners
            if owners_slot.present:
                partition = owners_slot.value
                if partition.spans:
                    owner_placement = partition.spans
                elif partition.counts:
                    owner_placement = _rank_owners(list(partition.counts))
        self.rank_token_owners = _normalise_owner_spans(
            owner_placement, self.width)
        fixed_per_rank = [
            self.weights[stage] + self.policy.reserved + self.workspace[stage]
            + self.temporary_dequant[stage]
            + float(self.c8_static_channel_scale_by_stage[stage])
            for stage in range(p.pp)
        ]
        self.fixed_per_rank = fixed_per_rank
        if rank_ep_ids is None:
            placement = case.machine.validate_placement(p) if len(self.weights_by_ep_rank) > 1 else None
            rank_ep_ids = tuple(
                tuple(
                    tuple(
                        self._ep_rank_for_die(replica, stage, local_rank, placement) if placement is not None else 0
                        for local_rank in range(len(self._stage_dies(replica, stage)))
                    )
                    for stage in range(p.pp)
                )
                for replica in range(p.dp)
            )
        self._rank_ep_ids = rank_ep_ids
        self.rank_weights = [
            [
                [
                    self._weights_on_die(
                        replica, stage, local_rank, include_vision=self.vision_accounting == "full_checkpoint",
                    ).hbm_bytes
                    for local_rank in range(len(rank_ep_ids[replica][stage]))
                ]
                for stage in range(p.pp)
            ]
            for replica in range(p.dp)
        ]
        self.rank_workspace = [
            [
                [
                    self.workspace_base[stage] + self.async_workspace[stage]
                    + (
                        self.expert_staging_by_ep_rank[rank_ep_ids[replica][stage][local_rank]][stage]
                        if self.policy.derive_workspace else 0.0
                    )
                    + self.workspace_static_offload[stage]
                    for local_rank in range(len(rank_ep_ids[replica][stage]))
                ]
                for stage in range(p.pp)
            ]
            for replica in range(p.dp)
        ]
        self.rank_capacity = [
            [
                [
                    die.hbm_bytes * case.runtime.gpu_memory_utilization
                    - (
                        self.rank_weights[replica][stage][local_rank]
                        + self.policy.reserved
                        + self.rank_workspace[replica][stage][local_rank]
                        + self.temporary_dequant[stage]
                        + float(self.c8_static_channel_scale_by_stage[stage])
                        + self._recurrent_snapshot_bytes(replica, stage, local_rank)
                    )
                    for local_rank, die in enumerate(self._stage_dies(replica, stage))
                ]
                for stage in range(p.pp)
            ]
            for replica in range(p.dp)
        ]
        self._base_rank_capacity = [
            [list(row) for row in replica_ranks]
            for replica_ranks in self.rank_capacity
        ]
        self.capacity = [
            [min(row) for row in replica_ranks]
            for replica_ranks in self.rank_capacity
        ]

    def _cache_component_breakdown(
        self, tokens: int, *, padded: bool, skip_covered: bool,
        rank: int | None = None, query_tokens: int | None = None,
        block_size_override: int | None = None, phase: str = "decode",
    ) -> list[_CacheStageParts]:
        key = (
            "cbd", int(tokens), bool(padded), bool(skip_covered),
            rank, query_tokens, block_size_override, str(phase or "decode").strip().lower(),
        )
        return _cached_geometry(
            self._cache_components, key,
            lambda: super(Memory, self)._cache_component_breakdown(
                tokens, padded=padded, skip_covered=skip_covered, rank=rank,
                query_tokens=query_tokens, block_size_override=block_size_override, phase=phase,
            ),
        )

    def _dp_cohort_extra_parts_by_stage(
        self,
        tokens: int,
        *,
        padded: bool = True,
        rank: int | None = None,
        query_tokens: int | None = None,
        phase: str = "decode",
        peer_count_override: int | None = None,
    ) -> list[dict[str, float]]:
        key = (
            "cohort_parts", int(tokens), bool(padded), rank, query_tokens,
            str(phase or "decode").strip().lower(), peer_count_override,
        )
        return _cached_geometry(
            self._cohort_cache_parts, key,
            lambda: super(Memory, self)._dp_cohort_extra_parts_by_stage(
                tokens, padded=padded, rank=rank, query_tokens=query_tokens,
                phase=phase, peer_count_override=peer_count_override,
            ),
        )

    def _rank_dp_cohort_cache_bytes(
        self,
        tokens: int,
        *,
        padded: bool = True,
        rank: int | None = None,
        query_tokens: int | None = None,
        phase: str = "decode",
    ) -> list[float]:
        key = (
            "cohort_bytes", int(tokens), bool(padded), rank, query_tokens,
            str(phase or "decode").strip().lower(),
        )
        def compute() -> list[float]:
            return super(Memory, self)._rank_dp_cohort_cache_bytes(
                tokens, padded=padded, rank=rank, query_tokens=query_tokens, phase=phase,
            )

        cached: list[float] = _cached_geometry(self._cohort_cache_bytes, key, compute)
        return list(cached)

    def _init_allocation_state(self, case: CaseSpec, p: ParallelSpec) -> None:
        self.peak = [[0.0] * p.pp for _ in range(p.dp)]
        self.peak_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.live = [[0.0] * p.pp for _ in range(p.dp)]
        self.request_tokens = {}
        self.request_valid_tokens = {}
        self.request_phases = {}
        self.request_query_tokens = {}
        self._request_hold_tokens = {}
        self._prepared_weights = {}
        self._prepared_persistent_by_stage = [0.0] * p.pp
        self._prepared_load_peak_by_stage = [0.0] * p.pp
        self.live_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.staging_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.selected_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.shared_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.granted_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.reader_rank = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        self.owners = {}
        self.owner_ranks = {}
        self.logical_owners = {}
        self.logical_owner_ranks = {}
        self.logical_host_owners = {}
        self.logical_staging_owners = {}
        self.logical_staging_rank = {}
        self.staging_owners = {}
        self.staging_owner_ranks = {}
        self._cohort_owner_ranks = {}
        self._cohort_staging_ranks = {}
        self._cohort_logical_owner_ranks = {}
        self._cohort_logical_staging_ranks = {}
        self._cohort_hold_snapshots = {}
        self.staging_live = [0.0] * p.dp
        self.async_consumer_holds = {}
        self.retired_requests = set()
        self.request_versions = {}
        self.grants = {}
        self.granted = [[0.0] * p.pp for _ in range(p.dp)]
        self._grant_bindings = {}
        self.effect_bindings = {}
        self.onchip_effects = {}
        self.granted_host = [0.0] * p.dp
        self.grant_hosts = {}
        self._grant_records = {}
        self.grant_backings = {}
        self._grant_readers = {}
        self.budget_version = 0
        self.release_events = []
        self.selected_plans = {}
        self.selected_items = {}
        self.selected_reserved = [[0.0] * p.pp for _ in range(p.dp)]
        self.selected_released = set()
        self.selected_physical = {}
        self.peak_combined = [[0.0] * p.pp for _ in range(p.dp)]
        self.shared_pages = {}
        self.shared_reserved = [[0.0] * p.pp for _ in range(p.dp)]
        self.delayed_owners = {}
        self.peak_delayed_release = [[0.0] * p.pp for _ in range(p.dp)]
        self.peak_kv_resident = [[0.0] * p.pp for _ in range(p.dp)]
        self.peak_kv_staging = [[0.0] * p.pp for _ in range(p.dp)]
        self.host_dram_capacity = [
            float(_wire_int(self.sparse_offload[
                "dram_pool_bytes_per_dp" if all(self._memfabric_host_rows) else "usable_dram_bytes_per_dp"
            ])) if self.sparse_offload else math.inf
            for _ in range(p.dp)
        ]
        self.host_dram_live = [0.0 for _ in range(p.dp)]
        self.host_dram_peak = [0.0 for _ in range(p.dp)]
        self.host_dram_owners = {}
        #: Unified physical holder ledger.  Key: (replica, kind, name).
        self._refs = {}
        #: Canonical RuntimeState capacity domain once adopted.  The detached
        #: domain is constructed here and adopted without copying its payload.
        self.runtime_state = EMPTY_SLOT
        self.ledger_domain = None
        self._typed_grants = {}
        self._domain_shadow_grants = {}
        self._ledger_serial = 0
        self._ledger_generations = {}
        self._init_storage_pools()
