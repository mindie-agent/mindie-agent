# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resident weights, offload ratios and workspace estimates.

[Role] Derive fixed and staging memory from model terms and placement.
[Invariants] Payload, quantization metadata, workspaces and reserves retain separate
  accounting. Explicit offload policy overrides case metadata.
[Timeouts & Locks] Bounded by layers, experts and active requests. No locks or I/O.
[Side-Effect Policy] Computes memory requirements from the supplied case.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict

from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.expert_slots import ExpertSlotPlan
from mindie_agent.sim.catalog.projection_placement import parameter_placement_table
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_query_tokens
from mindie_agent.sim.catalog.weight_terms import (
    WeightTerm,
    place_weight_term,
    term_bytes,
    term_payload_bytes,
)
from mindie_agent.sim.catalog.weights import _expand_resident_terms, layer_weight_terms
from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, StoragePoolId
from mindie_agent.sim.ir.feature_plan import SpeculativeExecutionPolicy
from mindie_agent.sim.ir.linear_sharding import (
    ParameterPlacementEntry,
    ParameterPlacementTable,
    StorageTier,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.ir.window_lag import BounceBufferLease
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonValue
from mindie_agent.sim.schema.json_wire import wire_mapping
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.runtime_contracts import Software

from ..runtime.contracts import Event, LocalBoundaryToken, ReaderKey
from ..runtime.engine_types import _MemoryField
from .contracts import (
    MemoryPolicy,
    _GenerationInput,
    _HoldBindingValue,
    _HoldSnapshot,
    _LedgerBoundary,
    _PhysicalRef,
    _slot_value,
)

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_pages import Allocation, AllocationPlan, CachePages
    from mindie_agent.sim.ir.bindings import CacheDtypeBinding
    from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
    from mindie_agent.sim.schema.hardware import Device, PhysicalRankMap
    from mindie_agent.sim.schema.runtime_contracts import SparseKvOffloadBudgetSpec
    from mindie_agent.sim.schema.stack_contracts import PreparedWeightSpec

    from ..evaluation import ReportValue
    from ..runtime.contracts import (
        AllocationBinding,
        AllocationKey,
        CapacityDomainState,
        OccurrenceKey,
        PoolKey,
    )
    from ..runtime.state import RuntimeState

_FFN_INTERMEDIATE_TENSORS = 3
_HOST_WEIGHT_TIERS = frozenset({"host_ddr", "host_pinned"})
_TABLE_CATEGORIES = frozenset({"engram_table", "ple_table"})
MEMFABRIC_ALIGNMENT_BYTES = 1 << 21


def _aligned_bytes(payload_bytes: int, alignment_bytes: int) -> int:
    return ((payload_bytes + alignment_bytes - 1) // alignment_bytes) * alignment_bytes


def memfabric_shared_host_bytes(key_bytes: int, value_bytes: int) -> int:
    """One shared host allocation containing independently aligned K and V."""
    if min(key_bytes, value_bytes) < 0:
        raise ValueError("memory_memfabric_negative_payload")
    alignment = MEMFABRIC_ALIGNMENT_BYTES
    return alignment + _aligned_bytes(key_bytes, alignment) + _aligned_bytes(value_bytes, alignment)


def _storage_pool_id(tier: str | StoragePoolId) -> StoragePoolId:
    if isinstance(tier, StoragePoolId):
        return tier
    if tier in {"", "hbm"}:
        return HBM
    if tier in {"host", "host_dram"}:
        return HOST_DRAM
    if tier in {"ssd", "local_nvme"}:
        return SSD_NVME
    return StoragePoolId(tier)


def _lease_pool(lease: BounceBufferLease) -> StoragePoolId:
    return lease.storage_pool_id.value_or(StoragePoolId(lease.pool.value))


@dataclass(frozen=True, slots=True)
class ScheduledBounceBufferLease:
    """Backing reserved from incoming submission through last outgoing use."""

    lease: BounceBufferLease
    acquire_ns: int
    release_ns: int
    replica: int = 0
    stage: int = 0
    rank: int = 0

    def __post_init__(self) -> None:
        if (type(self.acquire_ns) is not int or type(self.release_ns) is not int
                or not 0 <= self.acquire_ns < self.release_ns):
            raise ValueError("memory_bounce_invalid_lifetime")


@dataclass(frozen=True, slots=True)
class _StoragePoolLocation:
    pool: StoragePoolId
    replica: int
    stage: int = 0
    rank: int = 0


@dataclass(frozen=True, slots=True)
class _StoragePoolSpec:
    capacity_bytes: float
    alignment_bytes: int = 1


@dataclass(frozen=True, slots=True)
class StoragePoolResidency:
    pool: StoragePoolId
    replica: int
    stage: int
    rank: int
    capacity_bytes: float
    alignment_bytes: int
    resident_bytes: float
    bounce_peak_bytes: int


def _storage_pool_specs(case: CaseSpec, policy: MemoryPolicy) -> dict[StoragePoolId, _StoragePoolSpec]:
    """Bind declared replica-wide storage limits from the hardware topology."""
    declared = next(
        (Slot.of(val) for key, val in reversed(case.machine.topology_options) if key == "storage_pools"),
        EMPTY_SLOT,
    )
    if not declared.present:
        return {}
    configured = wire_mapping(declared.value, "memory_storage_pools_mapping_required")
    result = {}
    for name, raw in configured.items():
        pool = StoragePoolId(name)
        if pool not in policy.storage_pools:
            raise ValueError(f"memory_storage_pool_not_declared:{name}")
        spec = wire_mapping(raw, f"memory_storage_pool_spec_invalid:{name}")
        capacity = None
        alignment: JsonValue = 1
        if "capacity_bytes" in spec:
            capacity = spec["capacity_bytes"]
        if "alignment_bytes" in spec:
            alignment = spec["alignment_bytes"]
        if type(capacity) is not int or capacity < 0:
            raise ValueError(f"memory_storage_pool_capacity_invalid:{name}")
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"memory_storage_pool_alignment_invalid:{name}")
        result[pool] = _StoragePoolSpec(capacity, alignment)
    return result


def _bounce_pool_peaks(
    scheduled: Sequence[ScheduledBounceBufferLease],
    policy_bytes: Mapping[_StoragePoolLocation, int],
    alignment: Mapping[StoragePoolId, int],
) -> dict[_StoragePoolLocation, int]:
    events: dict[_StoragePoolLocation, list[tuple[int, int]]] = {}
    for row in scheduled:
        pool = _lease_pool(row.lease)
        location = (
            _StoragePoolLocation(pool, row.replica, row.stage, row.rank)
            if pool == HBM else _StoragePoolLocation(pool, row.replica)
        )
        size = row.lease.slot_count * _aligned_bytes(row.lease.slot_bytes, alignment[pool])
        endpoints = events.setdefault(location, [])
        endpoints.extend(((row.acquire_ns, size), (row.release_ns, -size)))
    peaks = dict(policy_bytes)
    for location, endpoints in events.items():
        live = peak = policy_bytes.get(location, 0)
        # At a shared timestamp release before acquiring the next lease.
        for _, delta in sorted(endpoints):
            live += delta
            peak = max(peak, live)
        peaks[location] = peak
    return peaks


@dataclass(frozen=True, slots=True)
class _PlacedWeight:
    term: WeightTerm
    entry: ParameterPlacementEntry
    hbm_bytes: int
    host_bytes: int
    hbm_payload_bytes: int

    @property
    def is_vision(self) -> bool:
        term = self.term
        if term.placement_scope == "vision":
            return True
        if term.placement_scope == "target" and (
            term.category in {"vision", "vision_pos", "projector"} or term.name.startswith("vision_")
        ):
            return True
        return (term.category == "image_token"
                or term.name.startswith(("aligner_", "merger_", "projector_", "image_")))

    @property
    def is_routed_expert(self) -> bool:
        return _is_routed_expert(self.term)


def _is_routed_expert(term: WeightTerm) -> bool:
    return term.category.partition(".")[0] == "routed_expert"


@dataclass(frozen=True, slots=True)
class _PlacedStageWeights:
    table: ParameterPlacementTable
    allocations: tuple[_PlacedWeight, ...]

    @property
    def hbm_bytes(self) -> int:
        return sum(weight.hbm_bytes for weight in self.allocations)


def place_stage_weights(memory: _MemoryState, terms: Iterable[WeightTerm], *, stage: int, rank: int) -> _PlacedStageWeights:
    """Bill each physical backing once, including padding, scales and transforms."""
    case = memory.case
    parallel = case.runtime.parallel
    node_ranks = case.machine.ranks_per_node
    quant = require_model_quant(case.model)
    policy = memory.sharding_policy
    placements = []
    representatives: dict[tuple[str, StorageTier], tuple[int, WeightTerm, ParameterPlacementEntry]] = {}
    for term in terms:
        for subterm, placed in _expand_resident_terms(
            term, parallel, memory.enable_shared_expert_dp,
            pcp_o_proj_weight_sharding=memory.enable_pcp_o_proj_weight_sharding,
            dcp_q_replicate=memory.dcp_q_replicate, model=Slot.of(case.model),
        ):
            host = case.runtime.engram_cpu_offload and subterm.category in _TABLE_CATEGORIES
            target = parallel if policy is not None and policy.resolve_rule(subterm.parameter_selector).found else placed
            placement = place_weight_term(
                replace(subterm, shard="replicated") if host else subterm,
                quant, target, node_ranks, rank=rank, pp_stage=stage,
                tier="host_ddr" if host else "hbm",
                host_numa_owner=Slot.of(rank // node_ranks) if host else EMPTY_SLOT,
                policy=Slot.of(policy) if policy is not None else EMPTY_SLOT,
            )
            if not placement.present:
                continue
            backing, entry = placement.value
            key = backing.backing_alloc_id, backing.tier
            previous = representatives.get(key)
            if previous is None or backing.total_backing_bytes > previous[0]:
                representatives[key] = backing.total_backing_bytes, subterm, entry
            placements.append((backing, entry))
    table = parameter_placement_table(placements)
    expert_offload = memory.offload_ratios.expert_ddr_ratio
    allocations = []
    for backing in table.backing_allocs:
        _, term, entry = representatives[backing.backing_alloc_id, backing.tier]
        total = backing.total_backing_bytes
        if backing.tier in _HOST_WEIGHT_TIERS:
            host_bytes = total
            hbm_payload = 0
        else:
            fraction = expert_offload if _is_routed_expert(term) else 0.0
            host_bytes = round(total * fraction)
            hbm_payload = entry.storage_bytes - round(entry.storage_bytes * fraction)
        allocations.append(_PlacedWeight(term, entry, total - host_bytes, host_bytes, hbm_payload))
    return _PlacedStageWeights(table, tuple(allocations))


def _override_field(fields: Sequence[tuple[str, FrozenJsonValue]], key: str) -> Slot[FrozenJsonValue]:
    for name, val in reversed(fields):
        if name == key:
            return Slot.of(val)
    return EMPTY_SLOT


def _quant_has_expert_overrides(quant: QuantSpec | None) -> bool:
    if quant is None:
        return False
    if quant.expert_quant_overrides:
        return True
    for _cat, fields in quant.category_overrides or ():
        ov = _override_field(fields, "expert_quant_overrides")
        if ov.present and ov.value:
            return True
    return False


def _model_has_expert_quant_overrides(model: ModelSpec) -> bool:
    """Return True when top-level or per-layer quantization carries per-expert overrides."""
    quant = (model.quant.value if model.quant.present else None)
    if _quant_has_expert_overrides(quant):
        return True
    has_layer_ov = bool(
        (quant is not None and quant.layer_quant_overrides)
        or model.lowering_hints.layer_quant_overrides
        or model.lowering_hints.native_layer_quant_overrides
    )
    if not has_layer_ov:
        return False
    from mindie_agent.sim.catalog.weight_layer_terms import _layer_resolved_quant
    for plan in model.layer_plans or ():
        if (plan.ffn == "moe" and int(plan.num_experts) > 0
                and _quant_has_expert_overrides(_layer_resolved_quant(model, plan))):
            return True
    return False


def _expert_override_bucket_key(quant: QuantSpec | None, eid: int) -> tuple[int, ...]:
    """Classify one expert ID into its exact override bucket tuple for bit-exact rank deduplication."""
    if quant is None:
        return ()
    buckets: list[int] = []
    idx = -1
    for pos, (indices, _fields) in enumerate(quant.expert_quant_overrides or ()):
        if eid in indices:
            idx = pos
            break
    buckets.append(idx)
    for _cat, fields in quant.category_overrides or ():
        ov_slot = _override_field(fields, "expert_quant_overrides")
        if not ov_slot.present or not isinstance(ov_slot.value, tuple) or not ov_slot.value:
            continue
        c_idx = -1
        for pos, bucket in enumerate(ov_slot.value):
            if isinstance(bucket, tuple) and bucket and isinstance(bucket[0], tuple) and eid in bucket[0]:
                c_idx = pos
                break
        buckets.append(c_idx)
    return tuple(buckets)


_ExpertBuckets = tuple[tuple[tuple[int, ...], int], ...]
_ExpertRankSignature = tuple[int, int, int] | tuple[int, int, int, _ExpertBuckets, _ExpertBuckets]


def _ep_rank_weight_signature(
    model: ModelSpec,
    slot_plans: Mapping[int, ExpertSlotPlan],
    ep_rank: int,
    *,
    mixed_quant: bool,
    layer_quants: Mapping[int, QuantSpec] | None = None,
) -> tuple[_ExpertRankSignature, ...]:
    """Bit-exact deduplication signature for one EP rank's routed-expert weight profile."""
    sig: list[_ExpertRankSignature] = []
    for layer_idx in sorted(slot_plans):
        slots = slot_plans[layer_idx]
        base_n = int(slots.base_slots_by_rank[ep_rank])
        extra_n = int(slots.redundant_slots_by_rank[ep_rank])
        if not mixed_quant:
            sig.append((layer_idx, base_n, extra_n))
            continue
        lquant = (layer_quants or {}).get(layer_idx) or (model.quant.value if model.quant.present else None)
        base_ids, extra_ids = slots.split_expert_ids(ep_rank)
        base_hist: dict[tuple[int, ...], int] = {}
        for eid in base_ids:
            bk = _expert_override_bucket_key(lquant, int(eid))
            base_hist[bk] = base_hist.get(bk, 0) + 1
        extra_hist: dict[tuple[int, ...], int] = {}
        for eid in extra_ids:
            bk = _expert_override_bucket_key(lquant, int(eid))
            extra_hist[bk] = extra_hist.get(bk, 0) + 1
        sig.append((
            layer_idx, base_n, extra_n,
            tuple(sorted(base_hist.items())),
            tuple(sorted(extra_hist.items())),
        ))
    return tuple(sig)


def _offload_ratio(name: str, value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"memory_offload_invalid_ratio:{name}:{value}")
    ratio = float(value)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"memory_offload_invalid_ratio:{name}:{value}")
    return ratio


@dataclass(frozen=True, slots=True)
class _OffloadRatios:
    expert_ddr_ratio: float
    kvc_ddr_ratio: float
    kvc_ssd_ratio: float

    def to_wire(self) -> dict[str, float]:
        return {"expert_ddr_ratio": self.expert_ddr_ratio, "kvc_ddr_ratio": self.kvc_ddr_ratio,
                "kvc_ssd_ratio": self.kvc_ssd_ratio}


def _resolve_offload_ratios(case: CaseSpec, policy: MemoryPolicy) -> _OffloadRatios:
    """Prefer explicit policy ratios, then the case's typed offload declaration."""
    offload_slot = case.runtime.execution_overrides.offload
    spec = offload_slot.value if offload_slot.present else None

    def pick(name: str, declared: float | None, fallback: float) -> float:
        if declared is not None:
            return _offload_ratio(name, declared)
        return _offload_ratio(name, fallback)

    ratios = _OffloadRatios(
        expert_ddr_ratio=pick("expert_ddr_ratio", policy.expert_ddr_ratio, spec.expert_ddr_ratio if spec is not None else 0.0),
        kvc_ddr_ratio=pick("kvc_ddr_ratio", policy.kvc_ddr_ratio, spec.kvc_ddr_ratio if spec is not None else 0.0),
        kvc_ssd_ratio=pick("kvc_ssd_ratio", policy.kvc_ssd_ratio, spec.kvc_ssd_ratio if spec is not None else 0.0),
    )
    if ratios.kvc_ddr_ratio + ratios.kvc_ssd_ratio > 1.0 + 1e-12:
        raise ValueError("memory_offload_kvc_ratios_exceed_unity")
    return ratios


def _layer_routed_bytes_for_rank(
    base_terms: Sequence[WeightTerm],
    slots: ExpertSlotPlan,
    ep_rank: int,
    quant: QuantSpec,
    parallel: ParallelSpec,
    node_ranks: int,
    *,
    routed_budget: int,
    mixed_quant: bool,
) -> tuple[float, float, float]:
    from mindie_agent.sim.catalog.expert_slots import routed_expert_weight_terms

    terms = list(routed_expert_weight_terms(base_terms, slots, ep_rank=ep_rank))
    routed = float(sum(term_bytes(term, quant, parallel, node_ranks) for term in terms))
    routed_payload = float(sum(term_payload_bytes(term, quant, parallel, node_ranks) for term in terms))
    base_ids, extra_ids = slots.split_expert_ids(ep_rank)
    all_ids = (*base_ids, *extra_ids)
    local_slots = max(1, len(all_ids))
    active_slots = min(len(all_ids), routed_budget)
    if active_slots <= 0 or routed <= 0.0:
        active_bytes = 0.0
    elif mixed_quant and active_slots < len(all_ids):
        per_expert = sorted(
            (
                float(sum(
                    term_bytes(
                        replace(t, count=1, resident_count=Slot.of(1), expert_ids=(int(eid),)),
                        quant, parallel, node_ranks,
                    )
                    for t in base_terms
                ))
                for eid in all_ids
            ),
            reverse=True,
        )
        active_bytes = min(routed, sum(per_expert[:active_slots]))
    else:
        active_bytes = min(routed, (routed / float(local_slots)) * float(active_slots))
    return routed, routed_payload, active_bytes


def _routed_expert_bytes_by_stage(
    case: CaseSpec, layer_stage: tuple[int, ...], *, workspace_tokens: int = 1,
    slot_plans: Mapping[int, ExpertSlotPlan] | None = None, ep_rank: int | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Routed-expert total, payload and active staging bytes per PP stage."""
    parallel = case.runtime.parallel
    quant = (case.model.quant.value if case.model.quant.present else None) or QuantSpec("bf16")
    pp = max(1, parallel.pp)
    ep = max(1, int(parallel.ep))
    tokens = max(1, int(workspace_tokens))
    mixed_quant = _model_has_expert_quant_overrides(case.model)
    if slot_plans and ep_rank is None and ep > 1:
        from mindie_agent.sim.catalog.weight_layer_terms import _layer_resolved_quant
        layer_quants = (
            {plan.index: _layer_resolved_quant(case.model, plan)
             for plan in case.model.layer_plans if plan.index in slot_plans}
            if mixed_quant else None
        )
        sig_cache: dict[tuple[_ExpertRankSignature, ...], tuple[list[float], list[float], list[float]]] = {}
        by_rank: list[tuple[list[float], list[float], list[float]]] = []
        for rank_i in range(ep):
            sig = _ep_rank_weight_signature(
                case.model, slot_plans, rank_i,
                mixed_quant=mixed_quant, layer_quants=layer_quants,
            )
            cached = sig_cache.get(sig)
            if cached is None:
                cached = _routed_expert_bytes_by_stage(
                    case, layer_stage, workspace_tokens=tokens,
                    slot_plans=slot_plans, ep_rank=rank_i,
                )
                sig_cache[sig] = cached
            by_rank.append(cached)
        best_res: list[float] = []
        best_pay: list[float] = []
        best_stg: list[float] = []
        for st in range(pp):
            def resident_bytes(rank: int, stage: int = st) -> float:
                return by_rank[rank][0][stage]

            lead = max(range(ep), key=resident_bytes)
            best_res.append(by_rank[lead][0][st])
            best_pay.append(by_rank[lead][1][st])
            best_stg.append(max(by_rank[r][2][st] for r in range(ep)))
        return best_res, best_pay, best_stg

    result = [0.0] * pp
    payload = [0.0] * pp
    staging = [0.0] * pp
    target_ep = 0 if ep_rank is None else int(ep_rank)
    for plan in case.model.layer_plans:
        if plan.ffn != "moe" or int(plan.num_experts) <= 0 or int(plan.moe_intermediate_size) <= 0:
            continue
        stage = layer_stage[plan.index] if plan.index < len(layer_stage) else 0
        terms = [term for term in layer_weight_terms(plan, case.model)
                 if term.category == "routed_expert"]
        num_exp = int(plan.num_experts)
        k = min(num_exp, max(1, int(plan.top_k)))
        ep_dp = max(1, int(parallel.ep_dp_width or 1))
        routed_budget = tokens * ep_dp * k
        slots = (slot_plans or {}).get(plan.index)
        if slots is not None:
            routed, routed_payload, active_layer_bytes = _layer_routed_bytes_for_rank(
                terms, slots, target_ep, quant, parallel, case.machine.ranks_per_node,
                routed_budget=routed_budget, mixed_quant=mixed_quant,
            )
        else:
            routed = float(sum(
                term_bytes(term, quant, parallel, case.machine.ranks_per_node)
                for term in terms
            ))
            routed_payload = float(sum(
                term_payload_bytes(term, quant, parallel, case.machine.ranks_per_node)
                for term in terms
            ))
            local_exp = max(1, (num_exp + ep - 1) // ep)
            worst_local = min(local_exp, routed_budget)
            active_layer_bytes = min(
                routed, float(worst_local) * (routed / float(local_exp)),
            )
        result[stage] += routed
        payload[stage] += routed_payload
        staging[stage] = max(staging[stage], min(routed, active_layer_bytes))
    return result, payload, staging



def _speculative_execution_policy(runtime: Software) -> SpeculativeExecutionPolicy | None:
    essence = runtime.engine_feature_essence
    if essence.present:
        return essence.value.speculative
    policy = runtime.speculative_input.speculative_policy
    return policy.value if policy.present else None


def resolve_ledger_workspace_tokens(
    case: CaseSpec, *, phase: str, resolved_seq: int, resolved_conc: int,
) -> int:
    rt = case.runtime
    if str(phase) == "prefill":
        return max(1, int(rt.max_num_batched_tokens or resolved_seq))
    policy = _speculative_execution_policy(rt)
    if policy is not None:
        return max(1, resolved_conc * policy.verify_query_tokens)
    q_tokens = resolve_speculative_query_tokens(rt, phase=str(phase))
    declared = rt.speculative_input.draft_proposal_count
    if case.model.cache_policy.cache_allocator == "paired_sfa" and declared > 0:
        q_tokens = declared + 1
    return max(1, int(resolved_conc) * max(1, int(q_tokens)))


_RankRows = tuple[tuple[float, ...], ...]
_HbmUsage = list[list[list[float]]]
_HostUsage = list[float]
_CohortRows = dict[int, _RankRows]
_CohortOwners = dict[tuple[int, str], _CohortRows]
_CohortHolds = dict[tuple[int, str], dict[str, tuple[_CohortRows, _CohortRows]]]
_RangesInput = Iterable[float | Iterable[float]]
_HoldEvent = Event | LocalBoundaryToken
_HolderKey = tuple[int, str, Hashable] | tuple[int, str, int | str, str]
_HolderRefs = tuple[_HolderKey, tuple[_PhysicalRef, ...]]
_GrantBackingKey = tuple[int, str | None, str, str, int | None]


class _GrantReaderWire(TypedDict):
    ref: _PhysicalRef
    generation: int | None
    event: _HoldEvent | None
    storage: str | None
    ranges: tuple[tuple[float, float], ...]
    rank: int
    readers: tuple[ReaderKey, ...]


@dataclass(frozen=True, slots=True)
class _GrantReader:
    ref: _PhysicalRef
    generation: Slot[int]
    event: Slot[_HoldEvent]
    storage: Slot[str]
    ranges: tuple[tuple[float, float], ...]
    readers: tuple[ReaderKey, ...]

    def to_wire(self) -> _GrantReaderWire:
        return {
            "ref": self.ref, "generation": _slot_value(self.generation),
            "event": _slot_value(self.event), "storage": _slot_value(self.storage),
            "ranges": self.ranges, "rank": self.ref.rank, "readers": self.readers,
        }


_GrantEvent: TypeAlias = _MemoryField | LocalBoundaryToken | None
_GrantField: TypeAlias = _GrantEvent | StoragePoolId | _RangesInput
_ReleaseField: TypeAlias = "_GrantField | Mapping[str, _HoldBindingValue | int] | _GrantReaderWire | ReportValue"


@dataclass(frozen=True, slots=True)
class _GrantRecord:
    replica: int
    name: str
    bytes: float
    owner: Slot[str]
    storage: Slot[str]
    tier: str
    rank: Slot[int]
    stage: int
    generation: Slot[int]
    ranges: Slot[tuple[float | tuple[float, ...], ...]]
    event: Slot[_HoldEvent | str | int | float]
    host_bytes: float
    physical_key: str
    ref_ranges: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class _OnchipEffect:
    pool: str
    size: float
    units: tuple[int, ...]
    lifetime: str
    owner: Slot[str]
    storage: Slot[str]
    ranges: tuple[tuple[float, float], ...]
    generation: Slot[int]
    event: Slot[_HoldEvent]


_SharedKey = tuple[int, str] | tuple[int, str, int, str, str]


@dataclass(frozen=True, slots=True)
class _SharedRecord:
    stages: tuple[float, ...]
    version: int
    refs: int
    owners: Mapping[str, int]
    storage: Slot[str]
    rank: Slot[int]
    tier: str


@dataclass(frozen=True, slots=True)
class _RequestRelease:
    request: str
    stages: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _ConsumerRelease:
    request: str
    consumer: str
    snapshot: _HoldSnapshot


@dataclass(frozen=True, slots=True)
class _ReaderRelease:
    grant: str
    consumer: str
    reader: _GrantReader


@dataclass(frozen=True, slots=True)
class _SelectedRelease:
    stage: int
    name: str


@dataclass(frozen=True, slots=True)
class _SharedRelease:
    owner: str
    physical_key: str
    record: _SharedRecord


@dataclass(frozen=True, slots=True)
class _Release:
    replica: int
    released_bytes: float
    holder: _GrantRecord | _RequestRelease | _ConsumerRelease | _ReaderRelease | _SelectedRelease | _SharedRelease


class _MemoryState(Protocol):
    """Shared capacity state and the accounting hooks supplied by the ledger."""

    case: CaseSpec
    _cached_placement: PhysicalRankMap | None
    policy: MemoryPolicy
    pages: CachePages
    cache_state_abi: CacheDtypeBinding | None
    speculative_policy: SpeculativeExecutionPolicy | None
    ledger_domain: CapacityDomainState | None
    runtime_state: Slot[RuntimeState]
    sparse_budget: Slot[SparseKvOffloadBudgetSpec]
    width: int
    budget_version: int
    _ledger_serial: int
    query_tokens: int
    async_delayed_release_steps: int
    async_in_flight_lookahead_steps: int
    concurrent_workspace_copies: int
    kvc_hbm_ratio: float
    async_workspace_buffer_multiplier: float
    paired_sfa: bool
    draft_kind: str
    vision_accounting: str
    sharding_policy: PerLinearShardingPolicy | None
    enable_shared_expert_dp: bool
    enable_pcp_o_proj_weight_sharding: bool
    dcp_q_replicate: bool
    layers: tuple[int, ...]
    layer_stage: tuple[int, ...]
    c8_static_channel_scale_by_stage: tuple[int, ...]
    _memfabric_host_rows: tuple[int, int]
    rank_token_owners: tuple[tuple[int, int], ...] | None
    weights: list[float]
    weights_payload: list[float]
    weights_quant_metadata: list[float]
    workspace: list[float]
    workspace_base: list[float]
    workspace_expert_staging: list[float]
    workspace_static_offload: list[float]
    async_workspace: list[float]
    temporary_dequant: list[float]
    engram_host_dram_bytes: list[float]
    expert_hbm_saved: list[float]
    gross_weights: list[float]
    routed_expert_bytes: list[float]
    _prepared_persistent_by_stage: list[float]
    _prepared_load_peak_by_stage: list[float]
    capacity: list[list[float]]
    granted: list[list[float]]
    live: list[list[float]]
    peak: list[list[float]]
    peak_combined: list[list[float]]
    peak_delayed_release: list[list[float]]
    peak_kv_resident: list[list[float]]
    peak_kv_staging: list[list[float]]
    selected_reserved: list[list[float]]
    shared_reserved: list[list[float]]
    _base_rank_capacity: _HbmUsage
    rank_capacity: _HbmUsage
    rank_weights: _HbmUsage
    rank_workspace: _HbmUsage
    live_rank: _HbmUsage
    peak_rank: _HbmUsage
    selected_rank: _HbmUsage
    shared_rank: _HbmUsage
    granted_rank: _HbmUsage
    reader_rank: _HbmUsage
    staging_rank: _HbmUsage
    host_dram_capacity: _HostUsage
    host_dram_live: _HostUsage
    host_dram_peak: _HostUsage
    granted_host: _HostUsage
    staging_live: _HostUsage
    offload_ratios: _OffloadRatios
    _cohort_owner_ranks: _CohortOwners
    _cohort_staging_ranks: _CohortOwners
    _cohort_logical_owner_ranks: _CohortOwners
    _cohort_logical_staging_ranks: _CohortOwners
    _cohort_hold_snapshots: _CohortHolds
    owner_ranks: dict[tuple[int, str], _RankRows]
    logical_owner_ranks: dict[tuple[int, str], _RankRows]
    staging_owner_ranks: dict[tuple[int, str], _RankRows]
    logical_staging_rank: dict[tuple[int, str], _RankRows]
    grants: dict[tuple[int, str], tuple[float, ...]]
    owners: dict[tuple[int, str], tuple[float, ...]]
    logical_owners: dict[tuple[int, str], tuple[float, ...]]
    staging_owners: dict[tuple[int, str], tuple[float, ...]]
    logical_staging_owners: dict[tuple[int, str], tuple[float, ...]]
    host_dram_owners: dict[tuple[int, str], float]
    logical_host_owners: dict[tuple[int, str], float]
    request_tokens: dict[tuple[int, str], int]
    request_valid_tokens: dict[tuple[int, str], int]
    request_query_tokens: dict[tuple[int, str], int]
    request_versions: dict[tuple[int, str], int]
    request_phases: dict[tuple[int, str], str]
    _request_hold_tokens: dict[tuple[int, str], dict[str, tuple[int, int, str]]]
    async_consumer_holds: dict[tuple[int, str], dict[str, _HoldSnapshot]]
    _grant_readers: dict[tuple[int, str], dict[str, _GrantReader]]
    _grant_records: dict[tuple[int, str], _GrantRecord]
    delayed_owners: dict[tuple[int, str], tuple[int, tuple[float, ...]]]
    retired_requests: set[tuple[int, str]]
    release_events: list[_Release]
    effect_bindings: dict[tuple[int, int, str], Slot[_HoldEvent]]
    onchip_effects: dict[tuple[int, int, str], _OnchipEffect]
    shared_pages: dict[_SharedKey, _SharedRecord]
    selected_plans: dict[tuple[int, int], AllocationPlan]
    selected_items: dict[tuple[int, int], dict[str, Allocation]]
    selected_physical: dict[tuple[int, int, str], float]
    selected_released: set[tuple[int, int, str]]
    _ledger_generations: dict[Hashable, int]
    _prepared_weights: dict[str, PreparedWeightSpec]
    _domain_shadow_grants: dict[PoolKey, tuple[AllocationKey, float]]
    _refs: dict[_HolderKey, tuple[_PhysicalRef, ...]]
    _typed_grants: dict[tuple[int, str], tuple[AllocationKey, ...]]
    _storage_alignment: dict[StoragePoolId, int]
    _storage_pool_config: dict[StoragePoolId, _StoragePoolSpec]
    _bounce_peaks: dict[_StoragePoolLocation, int]
    _policy_bounce_bytes: dict[_StoragePoolLocation, int]
    _pool_capacity: dict[_StoragePoolLocation, float]
    _scheduled_bounce: tuple[ScheduledBounceBufferLease, ...]

    def _stage_dies(self, replica: int, stage: int) -> tuple[Device, ...]:
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp or not 0 <= stage < p.pp:
            raise ValueError("memory_rank_plan_index_out_of_range")
        width = p.tp * p.pcp
        first = (replica * p.pp + stage) * width
        return self.case.machine.dies[first:first + width]

    # Physical accounting supplied by the ledger mixin.
    def _additional_pool_usage(
        self, extra_holders: Sequence[_HolderRefs] = (),
    ) -> dict[_StoragePoolLocation, float]: ...

    def storage_pool_residency(self) -> tuple[StoragePoolResidency, ...]: ...

    def _ledger_occurrence(self, replica: int, stage: int, rank: int) -> OccurrenceKey: ...

    def _ledger_boundary(self) -> _LedgerBoundary: ...

    def _typed_spec_bindings(self, replica: int, spec: _GrantRecord) -> tuple[AllocationBinding, ...]: ...

    def _account_rank(self, rank: int | None) -> int: ...

    def _make_ref(
        self, replica: int, *, rank: int | None, stage: int, storage: str | None,
        tier: str | StoragePoolId, physical_key: str | None, generation: _GenerationInput,
        size: float, ranges: _RangesInput | None = None, host_bytes: float = 0.0,
        host_ranges: _RangesInput | None = None,
    ) -> _PhysicalRef: ...

    def _set_ref(self, holder: _HolderKey, refs: tuple[_PhysicalRef, ...]) -> None: ...

    def _selected_refs(
        self, replica: int, stage: int, items: dict[str, Allocation],
    ) -> dict[str, _PhysicalRef]: ...

    def _grant_ref(self, spec: _GrantRecord) -> _PhysicalRef: ...

    def _shared_ref(self, replica: int, physical: str, record: _SharedRecord) -> tuple[_PhysicalRef, ...]: ...

    def _freed_total_bytes(
        self, before_hbm: _HbmUsage, before_host: _HostUsage,
        after_hbm: _HbmUsage, after_host: _HostUsage,
    ) -> float: ...

    def _candidate_only_usage(self, extra_holders: Sequence[_HolderRefs]) -> tuple[_HbmUsage, _HostUsage]: ...

    def _freed_replica_hbm(self, replica: int, before_hbm: _HbmUsage, after_hbm: _HbmUsage) -> float: ...

    def _state_usage(
        self, *, extra_holders: Iterable[_HolderRefs] = (), drop_holders: Iterable[_HolderKey] = (),
        exclude_request: tuple[int, str] | None = None, request_usage: _HbmUsage | None = None,
        staging_usage: _HbmUsage | None = None, host_request: _HostUsage | None = None,
        include_typed_domain: bool = True, include_bounce: bool = True,
    ) -> tuple[_HbmUsage, _HostUsage]: ...

    def _additional_pool_shortfalls(
        self, extra_holders: Sequence[_HolderRefs],
    ) -> dict[_StoragePoolLocation, float]: ...

    def _usage_budget_ok(self, hbm: _HbmUsage, host: _HostUsage) -> bool: ...

    def _sync_usage(self) -> None: ...

    def _rebuild_grant_backings(self) -> None: ...

    def _replica_occupied(self, replica: int) -> float: ...


class _MemoryWorkspaceMixin(_MemoryState, Protocol):
    def _max_speculative_proposals(self) -> int:
        from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals

        runtime = self.case.runtime
        spec_in = runtime.speculative_input
        spec_method = spec_in.spec_method.strip().lower()
        mode = spec_in.draft_mode.strip().lower()
        if spec_method == "none" or mode == "none":
            return 0
        proposal = int(resolve_speculative_proposals(runtime))
        if proposal <= 0 and spec_in.speculative_spec.present:
            proposal = int(spec_in.speculative_spec.value.draft_len)
        if proposal <= 0:
            auxiliary = self.case.model.auxiliary
            mtp = auxiliary.value.mtp if auxiliary.present else EMPTY_SLOT
            non_neural = spec_method in {"ngram", "ngram_gpu"} or mode in {"ngram", "ngram_gpu"}
            if (not non_neural and mtp.present
                    and (mode or spec_method or float(runtime.mtp_acceptance_length.value_or(1.0)) > 1.0)):
                proposal = int(mtp.value.proposal_tokens)
        return max(0, proposal)

    def _resolve_workspace_tokens(self, tokens: int | None = None) -> int:
        runtime = self.case.runtime
        if tokens is None:
            max_batched = int(runtime.max_num_batched_tokens)
            max_input = int(runtime.max_num_input_tokens.value_or(0))
            prefill_cap = min(max_batched, max_input) if max_input > 0 else max_batched
            max_seqs = max(1, int(runtime.max_num_seqs or 1))
            requests = self.case.workload.requests
            prefill_per_req = sorted(
                (max(1, min(int(r.prompt_tokens), prefill_cap)) for r in requests),
                reverse=True,
            )[:max_seqs]
            prefill_tokens = min(prefill_cap, sum(prefill_per_req))
            proposal = self._max_speculative_proposals()
            if proposal <= 0:
                return prefill_tokens
            decode_toks = sorted(
                (
                    1 + min(proposal, max(0, int(r.output_tokens) - 2), max(0, max_batched - 1))
                    for r in requests if int(r.output_tokens) > 1
                ),
                reverse=True,
            )[:max_seqs]
            if not decode_toks:
                return prefill_tokens
            pref_prefix = [0]
            for pt in prefill_per_req:
                pref_prefix.append(min(prefill_cap, pref_prefix[-1] + pt))
            best_mixed = prefill_tokens
            dec_sum = 0
            n_req = len(requests)
            for k in range(len(decode_toks) + 1):
                if k > 0:
                    dec_sum += decode_toks[k - 1]
                p_slots = min(max_seqs - k, n_req - k, len(prefill_per_req))
                p_contrib = pref_prefix[p_slots] if p_slots > 0 else 0
                best_mixed = max(best_mixed, min(max_batched, dec_sum + p_contrib))
            return best_mixed
        if type(tokens) is not int or tokens < 0:
            raise ValueError("memory_workspace_tokens_require_nonnegative_integer")
        return tokens

    def _draft_tap_stage_bytes(self, tokens: int) -> list[float]:
        """Place draft-tap hidden buffers only on producing-to-consuming PP stages."""
        model = self.case.model
        pp = max(1, int(self.case.runtime.parallel.pp))
        per_stage = [0.0] * pp
        if not self.draft_kind or not model.auxiliary.present:
            return per_stage
        from mindie_agent.sim.catalog.draft import optional_draft_spec
        draft = optional_draft_spec(model, self.draft_kind)
        per_tap = float(tokens) * float(model.hidden_size) * dtype_bytes(model.activation_dtype)
        draft_stage = pp - 1
        for layer_id in draft.target_layer_ids:
            idx = int(layer_id)
            if 0 <= idx < len(self.layer_stage):
                prod_stage = int(self.layer_stage[idx])
            elif idx < 0:
                resolved_idx = max(0, len(self.layer_stage) + idx)
                prod_stage = int(self.layer_stage[resolved_idx]) if self.layer_stage else 0
            else:
                prod_stage = draft_stage
            for stage in range(min(prod_stage, draft_stage), draft_stage + 1):
                per_stage[stage] += per_tap
        return per_stage

    def _async_inflight_workspace(self, tokens: int | None = None) -> list[float]:
        """Ping-pong step input/residual/output buffer retained across overlapped async steps."""
        model, runtime = self.case.model, self.case.runtime
        p = runtime.parallel
        resolved = self._resolve_workspace_tokens(tokens)
        result = [0.0] * p.pp
        for layer in model.layer_plans:
            stage = self.layer_stage[layer.index]
            residual = model.hidden_size * (2 + max(1, layer.hc_mult))
            step_buffer = resolved * residual * dtype_bytes(model.activation_dtype)
            result[stage] = max(result[stage], step_buffer)
        tap_bytes = self._draft_tap_stage_bytes(resolved)
        result = [value + tap for value, tap in zip(result, tap_bytes, strict=True)]
        return [value * self.async_workspace_buffer_multiplier for value in result]

    def _workspace(self, tokens: int | None = None) -> list[float]:
        """Resident simultaneous tensors for one layer, not lifetime traffic."""
        model, runtime = self.case.model, self.case.runtime
        p = runtime.parallel
        tokens = self._resolve_workspace_tokens(tokens)
        result = [0.0] * p.pp
        for layer in model.layer_plans:
            residual = model.hidden_size * (2 + max(1, layer.hc_mult))
            if layer.residual_block_size:
                residual += model.hidden_size * (layer.index // layer.residual_block_size + 1)
            if layer.attention in {"kda", "gdn"}:
                attention = (layer.conv_width + layer.linear_value_heads * layer.linear_head_dim) / p.tp
            elif layer.attention == "gqa":
                attention = (layer.num_heads / p.tp + 2 * local_kv_heads(layer.num_kv_heads, p.tp)) * layer.head_dim
            else:
                attention = layer.q_lora_rank + layer.kv_lora_rank + layer.num_heads / p.tp * (
                    layer.qk_nope_head_dim + layer.qk_rope_head_dim + layer.v_head_dim)
            ffn = (
                _FFN_INTERMEDIATE_TENSORS * layer.intermediate_size / p.tp
                if layer.ffn == "dense" else
                layer.top_k * (
                    2 * (layer.expert_latent_size or model.hidden_size)
                    + _FFN_INTERMEDIATE_TENSORS * layer.moe_intermediate_size / p.etp)
            )
            footprint = tokens * (residual + max(attention, ffn)) * dtype_bytes(model.activation_dtype)
            stage = self.layer_stage[layer.index]
            result[stage] = max(result[stage], footprint)
        tap_bytes = self._draft_tap_stage_bytes(tokens)
        result = [value + tap for value, tap in zip(result, tap_bytes, strict=True)]
        if model.vision.present:
            from mindie_agent.sim.catalog.media import media_geometry
            vision = model.vision.value
            for request in self.case.workload.requests:
                if not request.media_tokens or request.media_encoded:
                    continue
                patches, _, _, _ = media_geometry(runtime, vision, request.media_tokens)
                # Fused on-chip vision attention keeps score tiles off HBM (media.py).
                tensors = patches * (vision.qkv_width + 2 * vision.hidden_size
                                     + 2 * vision.intermediate_size) * dtype_bytes(model.activation_dtype)
                result[0] = max(result[0], tensors)
        return result
