# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime capacity bindings, simultaneous per-die peaks, and resident receipts.

[Role] Bind typed pools, charge live physical backing ranges, and emit the
  authoritative per-die ``ResidentMemoryReceipt`` and ``RecoverSSM`` snapshot
  ring HBM headroom calculations consumed by admission, solvers, and export.
[Invariants] Each physical ``(backing_id, generation, die, tier)`` is billed
  once for the union of live ranges. Invalid ranks raise
  ``ValueError("memory_rank_out_of_range")`` instead of coercing to rank 0.
  Peaks are true simultaneous per-die maxima, never cross-rank sums of separate
  resident and staging maxima.
[Timeouts & Locks] Bounded by physical ranks and live holders. No locks or I/O.
[Side-Effect Policy] Mutates only this prediction's capacity domain and usage
  counters; receipt builders are pure read-only projections.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, TypedDict

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.cache_index import index_row_parts
from mindie_agent.sim.catalog.cache_pages import Allocation
from mindie_agent.sim.catalog.cache_pools import (
    DEFAULT_MANAGER_BLOCK_ALIGN,
    FP8_PACKED_KV_DTYPES,
    INT8_PACKED_KV_DTYPES,
    KPOOL_BLOCK_QUANTUM,
    LINEAR_ATTENTION_KINDS,
    TAIL_BUFFER_SIDES,
    HybridPoolReceipt,
    PoolAllocatorContract,
    exact_element_bytes,
    resolve_pool_allocator_contract,
)
from mindie_agent.sim.catalog.config import entry_value
from mindie_agent.sim.ir import (
    DieResidentMemoryLedger,
    LeafExecutionProgram,
    LogicalModelGraph,
    MemoryCapacityReceipt,
    MultiPlaneStateBudget,
    OffloadPolicySpec,
    PersistentBufferBudget,
    PhysicalKernelPlan,
    ResidentMemoryLedger,
    ResolvedHardwareEnv,
    StatePlaneResidency,
    TransientWorkspacePeak,
    WeightResidencyBreakdown,
)
from mindie_agent.sim.ir.bindings import (
    HBM,
    HOST_DRAM,
    SSD_NVME,
    CacheDtypeBinding,
    CachePoolRegion,
    DTypeCode,
    StoragePoolId,
    parse_dtype_code,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.feature_plan import SpeculativeExecutionPolicy
from mindie_agent.sim.ir.leaf_linkage import StatePlaneKind
from mindie_agent.sim.ir.memory_ledger import BufferProvenance, LeafCapacityError
from mindie_agent.sim.ir.physical_plan import ReplayRequestView
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.memory import (
    CacheLedgerProjection,
    DieResidentReceipt,
    ResidentGrantEntry,
    ResidentMemoryReceipt,
)
from mindie_agent.sim.schema.scenario import (
    VISION_ACCOUNTING_SCOPES,
    SpaceTimeDirection,
    SpaceTimeMechanism,
    SpaceTimeTradeoffSpec,
)
from mindie_agent.sim.schema.stack import PreparedWeightSpec
from mindie_agent.sim.schema.workload import RequestView

from ..runtime.contracts import (
    AllocationBinding,
    AllocationKey,
    BackingKey,
    CapacityDomainState,
    Event,
    GrantResult,
    LocalBoundaryToken,
    OccurrenceKey,
    PoolKey,
    ReaderKey,
    ReleaseResult,
)
from ..runtime.ledger import Ledger
from ..runtime.state import RuntimeState
from .cache import _CacheStageParts, _PageStageParts
from .contracts import (
    _GenerationInput,
    _half_open_ranges,
    _hashable_generation,
    _HoldBindingValue,
    _HoldSnapshot,
    _LedgerBoundary,
    _PhysicalRef,
    _union_bytes,
)
from .reporting import _MemoryReportingMixin
from .requests import _Admission, _Boundary, _MemoryRequestsMixin
from .residency import (
    MEMFABRIC_ALIGNMENT_BYTES,
    ScheduledBounceBufferLease,
    StoragePoolResidency,
    _aligned_bytes,
    _bounce_pool_peaks,
    _CohortHolds,
    _CohortOwners,
    _GrantBacking,
    _GrantBackingKey,
    _GrantEvent,
    _GrantRecord,
    _HbmUsage,
    _HolderKey,
    _HolderRefs,
    _HoldEvent,
    _HostUsage,
    _lease_pool,
    _PlacedStageWeights,
    _RangesInput,
    _RankRows,
    _SharedRecord,
    _storage_pool_id,
    _storage_pool_specs,
    _StoragePoolLocation,
    _wire_int,
)

_MIB = 1024 * 1024
_GIB = 1024 * _MIB
_HCCL_DEFAULT_BUFFER_MIB = 200
_HCCL_DEFAULT_BUFFER_BYTES = _HCCL_DEFAULT_BUFFER_MIB * _MIB
_ACL_CONTEXT_BYTES = {
    "A3": round(1.48 * _GIB) - 3 * _HCCL_DEFAULT_BUFFER_BYTES,
    "A5": round(1.65 * _GIB) - 3 * _HCCL_DEFAULT_BUFFER_BYTES,
}
_STAGED_MOE_PROFILE_TOKENS = 2048
_STAGED_MOE_PROFILE_PEAK_BYTES = round(2.02 * _GIB)
_DieEvents = list[list[list[set[str]]]]
_SortedDieEvents = list[list[list[tuple[str, ...]]]]
_DieByteCounts = list[list[list[int]]]
_ByteRanges = tuple[tuple[float, float], ...]
_BackingRef = tuple[str, str, Hashable, str]
_HbmBackingKey = tuple[int, int, int, str, str, str, Hashable]
_HostBackingKey = tuple[int, int, int, str, str, Hashable]
_TimedHbmGrant = tuple[int, int, _BackingRef, float, bool, str]
_RequestViewInput = RequestView | ReplayRequestView | Mapping[str, JsonValue]


def _usable_hbm_bytes(hbm_bytes: int, gpu_memory_utilization: float) -> int:
    return math.floor(hbm_bytes * gpu_memory_utilization)


@dataclass(frozen=True, slots=True)
class StartupMemoryProfile:
    """Worker memory observed before CUDA/NPU graph pool allocation."""

    total_hbm_bytes: int
    peak_activation_bytes: int
    non_torch_bytes: int


def _startup_non_torch_bytes(runtime: Software, die: Device) -> int:
    """Account for ACL context and the communicator buffers active at startup."""
    parallel = runtime.parallel
    arch = die.arch_family
    axes = (
        ("world", parallel.world_size, 1),
        ("tp", parallel.tp, 1),
        ("ep", parallel.ep, 1),
        ("dcp", parallel.dcp, 1),
        ("pcp", parallel.pcp, 2),
        ("dp", parallel.dp, 2),
        ("pp", parallel.pp if arch == "A5" else 1, 2),
    )
    env = runtime.environment_declaration
    buffer_mib = env.configured_hccl_buffsize_mib.value_or(_HCCL_DEFAULT_BUFFER_MIB)
    ep_bytes = env.hccl_buffsize_ep_mib.value_or(buffer_mib) * _MIB
    return _ACL_CONTEXT_BYTES[arch] + sum(
        copies * (ep_bytes if axis == "ep" else buffer_mib * _MIB)
        for axis, width, copies in axes if width > 1
    )


def compute_kv_pool_blocks(
    *,
    hbm_bytes: int,
    gpu_memory_utilization: float,
    bytes_per_manager_block: int,
    weight_bytes: int,
    workspace_bytes: int,
    graph_capture_bytes: int = 0,
    recurrent_state_bytes: int = 0,
    other_reserved_bytes: int = 0,
    kv_cache_memory_bytes: Slot[int] = EMPTY_SLOT,
    num_gpu_blocks_override: Slot[int] = EMPTY_SLOT,
    coupled_rank_limit: Slot[int] = EMPTY_SLOT,
) -> int:
    """Compute allocator IDs from one rank's resolved physical page and startup budget."""
    reservations = (weight_bytes, workspace_bytes, graph_capture_bytes, recurrent_state_bytes, other_reserved_bytes)
    if (
        type(hbm_bytes) is not int or hbm_bytes <= 0
        or not 0 < gpu_memory_utilization <= 1
        or type(bytes_per_manager_block) is not int or bytes_per_manager_block <= 0
        or any(type(size) is not int or size < 0 for size in reservations)
        or any(type(value.value) is not int or value.value < 0
               for value in (kv_cache_memory_bytes, num_gpu_blocks_override, coupled_rank_limit) if value.present)
    ):
        raise ValueError("invalid_kv_pool_allocation_inputs")
    budget = kv_cache_memory_bytes.value_or(_usable_hbm_bytes(hbm_bytes, gpu_memory_utilization) - sum(reservations))
    blocks = num_gpu_blocks_override.value_or(max(0, budget // bytes_per_manager_block))
    return min(blocks, coupled_rank_limit.value_or(blocks))


class _ClassifiedBacking(TypedDict):
    ranges: list[tuple[float, float]]
    kinds: set[str]


class _PhysicalUsage(TypedDict):
    replica: int
    hbm_bytes_per_stage_rank: list[list[float]]
    host_bytes: float
    rank_capacity_bytes_per_stage_rank: list[list[float]]
    budget_version: int


class _ProjectedStage(TypedDict):
    kv_alloc: int
    kv_valid: int
    idx_alloc: int
    idx_valid: int
    rec: int
    draft: int
    page_group_reserve: int
    proj_staging: int
    proj_ssd: int
    components_batch: dict[str, int]
    components_per_req: dict[str, float]


class _DieBackings(TypedDict):
    unbacked_live: float
    unbacked_ret: float
    unbacked_events: set[str]
    all_ranges: dict[_BackingRef, list[tuple[float, float]]]
    ret_ranges: dict[_BackingRef, list[tuple[float, float]]]
    events: dict[_BackingRef, set[str]]


@dataclass(frozen=True, slots=True)
class ScheduledLeafMemory:
    leaf: LeafExecutionProgram
    start_us: float
    end_us: float

    def __post_init__(self) -> None:
        if not 0 <= self.start_us <= self.end_us < math.inf:
            raise ValueError("invalid_leaf_memory_interval")


def transient_workspace_peak(
    hardware: ResolvedHardwareEnv, intervals: Sequence[ScheduledLeafMemory],
) -> TransientWorkspacePeak:
    """Sweep per-die, half-open SRAM and HBM allocation lifetimes."""
    pools = ("hbm", "l1", "l0a", "l0b", "l0c", "ub")
    micro = (hardware.microarch.value if hardware.microarch.present else None)
    limits: dict[str, int] = {} if micro is None else {
        "l1": micro.l1_bytes, "l0a": micro.l0a_bytes, "l0b": micro.l0b_bytes,
        "l0c": micro.l0c_bytes, "ub": micro.ub_bytes,
    }
    endpoints = []
    for index, interval in enumerate(intervals):
        if interval.start_us == interval.end_us:
            continue
        leaf = interval.leaf
        delta = leaf.memory_delta
        sizes = (
            delta.workspace_peak_bytes, delta.l1_peak_bytes, delta.l0a_peak_bytes,
            delta.l0b_peak_bytes, delta.l0c_peak_bytes, delta.ub_peak_bytes,
        )
        if any(type(size) is not int or size < 0 for size in sizes):
            raise LeafCapacityError(f"leaf_capacity_invalid_bytes:{leaf.occurrence_key[3]}")
        endpoints.append((interval.start_us, True, index, leaf.occurrence_key[3], sizes))
        endpoints.append((interval.end_us, False, index, leaf.occurrence_key[3], sizes))

    current = dict.fromkeys(pools, 0)
    maxima = dict.fromkeys(pools, 0)
    endpoints.sort()
    hbm_peak_index = -1
    for event_index, (_, starts, _, op_id, sizes) in enumerate(endpoints):
        if starts and current["hbm"] + sizes[0] > maxima["hbm"]:
            hbm_peak_index = event_index
        for pool, size in zip(pools, sizes, strict=True):
            current[pool] += size if starts else -size
            maxima[pool] = max(maxima[pool], current[pool])
            if pool in limits and current[pool] > limits[pool]:
                raise LeafCapacityError(f"leaf_capacity_exceeded:{op_id}:{pool}:{current[pool]}>{limits[pool]}")
    active_hbm: dict[int, str] = {}
    for _, starts, index, op_id, sizes in endpoints[:hbm_peak_index + 1]:
        if sizes[0]:
            if starts:
                active_hbm[index] = op_id
            else:
                del active_hbm[index]
    return TransientWorkspacePeak(
        maxima["hbm"], tuple(sorted(set(active_hbm.values()))), maxima["l1"], maxima["l0a"],
        maxima["l0b"], maxima["l0c"], maxima["ub"],
    )


def _scheduled_fragmentation(
    hardware: ResolvedHardwareEnv, scheduled: Sequence[ScheduledLeafMemory], workspace: TransientWorkspacePeak,
) -> int:
    if not hardware.runtime_env.present:
        return 0
    conf = hardware.runtime_env.value.allocator_conf
    if conf.expandable_segments and not conf.max_split_size_mb.present:
        return 0
    sizes = [entry.leaf.memory_delta.workspace_peak_bytes for entry in scheduled
             if entry.start_us < entry.end_us and entry.leaf.memory_delta.workspace_peak_bytes > 0]
    return min(workspace.peak_hbm_bytes, max(sizes) - min(sizes)) if sizes else 0


def settle_resident_memory(
    baseline: ResidentMemoryLedger, hardware: ResolvedHardwareEnv,
    scheduled_by_die: Mapping[int, Sequence[ScheduledLeafMemory]],
) -> ResidentMemoryLedger:
    """Add scheduled transient allocations to the sealed per-die baseline."""
    dies = []
    peaks: dict[int, TransientWorkspacePeak] = {}
    for die in baseline.dies:
        scheduled = scheduled_by_die.get(die.die_id, ())
        key = id(scheduled)
        if key not in peaks:
            peaks[key] = transient_workspace_peak(hardware, scheduled)
        workspace = peaks[key]
        buffers = die.persistent_buffers
        fragmentation = buffers.allocator_fragmentation_bytes or _scheduled_fragmentation(hardware, scheduled, workspace)
        used = die.total_used_bytes + workspace.peak_hbm_bytes + fragmentation - buffers.allocator_fragmentation_bytes
        dies.append(replace(
            die, transient_workspace=replace(
                workspace, peak_hbm_bytes=workspace.peak_hbm_bytes + die.transient_workspace.peak_hbm_bytes,
            ), persistent_buffers=replace(buffers, allocator_fragmentation_bytes=fragmentation),
            total_used_bytes=used, headroom_bytes=die.usable_hbm_budget_bytes - used,
            fits_hbm=max(used, die.load_peak_bytes) <= die.usable_hbm_budget_bytes,
        ))
    def headroom(index: int) -> int:
        die = dies[index]
        return die.usable_hbm_budget_bytes - max(die.total_used_bytes, die.load_peak_bytes)

    bottleneck = min(range(len(dies)), key=headroom)
    return replace(baseline, dies=tuple(dies), bottleneck_die_index=bottleneck, fits_hbm=all(die.fits_hbm for die in dies))


def project_memory_capacity(ledger: ResidentMemoryLedger) -> MemoryCapacityReceipt:
    die = ledger.bottleneck_die
    state = die.state_planes
    cache_bytes = sum(state.plane_bytes(plane) for plane in ("gqa_kv", "mla_latent", "index_k"))
    return MemoryCapacityReceipt(
        installed_hbm_bytes=die.installed_hbm_bytes,
        usable_hbm_budget_bytes=die.usable_hbm_budget_bytes,
        weights_bytes=die.weights.resident_hbm_total_bytes,
        kv_cache_bytes=cache_bytes,
        recurrent_and_spec_state_bytes=state.total_hbm_bytes - cache_bytes,
        workspace_bytes=die.transient_workspace.peak_hbm_bytes,
        total_used_bytes=die.total_used_bytes,
        headroom_bytes=die.headroom_bytes,
        fits_hbm=ledger.fits_hbm,
        persistent_buffers_bytes=die.persistent_buffers.total_bytes,
        engram_host_dram_bytes=die.weights.engram_weight_host_bytes,
        offload_host_dram_bytes=state.total_host_dram_bytes,
        offload_ssd_bytes=state.total_ssd_bytes,
        ledger=Slot.of(ledger),
        comm_buffer_bytes=die.persistent_buffers.hccl_comm_buffer_bytes,
        allocator_fragmentation_bytes=die.persistent_buffers.allocator_fragmentation_bytes,
        load_peak_hbm_bytes=die.load_peak_bytes,
    )


def _grant_applies_to_die(
    grant: ResidentGrantEntry, replica: int, stage: int, rank: int, die_id: int,
) -> bool:
    return (
        grant.replica.value_or(replica) == replica
        and grant.stage.value_or(stage) == stage
        and grant.rank.value_or(rank) == rank
        and grant.die_id.value_or(die_id) == die_id
    )


def _timed_hbm_interval_peak(
    timed_hbm: Sequence[_TimedHbmGrant],
    all_ranges: Mapping[_BackingRef, Sequence[tuple[float, float]]],
    ret_ranges: Mapping[_BackingRef, Sequence[tuple[float, float]]],
) -> tuple[float, float, set[str]]:
    """Compute exact simultaneous HBM peak bytes across windowed extra grants."""
    pts = sorted({t for entry in timed_hbm for t in (entry[0], entry[1])})
    peak_live = 0.0
    peak_ret = 0.0
    evs: set[str] = set()
    for t0, t1 in zip(pts[:-1], pts[1:], strict=True):
        step_live: dict[_BackingRef, float] = {}
        step_ret: dict[_BackingRef, float] = {}
        for acq, rel, bkey, raw_b, is_recl, ev in timed_hbm:
            if acq <= t0 and rel >= t1:
                step_live[bkey] = max(step_live.get(bkey, 0.0), raw_b)
                if is_recl:
                    evs.add(ev)
                else:
                    step_ret[bkey] = max(step_ret.get(bkey, 0.0), raw_b)
        peak_live = max(
            peak_live,
            sum(max(0.0, b - _union_bytes(all_ranges.get(k, ()))) for k, b in step_live.items()),
        )
        peak_ret = max(
            peak_ret,
            sum(max(0.0, b - _union_bytes(ret_ranges.get(k, ()))) for k, b in step_ret.items()),
        )
    return peak_live, peak_ret, evs


def _exact_int_bound(value: float, name: str) -> int:
    """Validate an exact integer byte bound without float floor/ceil smearing."""
    if type(value) not in (int, float):
        raise ValueError(f"{name}_invalid")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name}_must_be_integer")
    return int(value)


def _exact_half_open_int_ranges(
    raw_ranges: _ByteRanges | None, amount: float,
) -> tuple[tuple[int, int], ...]:
    """Build exact integer half-open ``[lo, hi)`` byte ranges directly."""
    if raw_ranges:
        out: list[tuple[int, int]] = []
        for lo_raw, hi_raw in raw_ranges:
            lo = _exact_int_bound(lo_raw, "memory_byte_range")
            hi = _exact_int_bound(hi_raw, "memory_byte_range")
            if lo < 0 or hi < lo:
                raise ValueError("memory_byte_range_invalid")
            if hi > lo:
                out.append((lo, hi))
        return tuple(out)
    amt = _exact_int_bound(amount, "memory_byte_amount")
    if amt < 0:
        raise ValueError("memory_byte_amount_negative")
    return ((0, amt),) if amt > 0 else ()


@dataclass(frozen=True)
class RecoverSsmRingBreakdown:
    """Exact HBM cost of storing ``K`` speculative SSM snapshots vs ``RecoverSSM``."""

    batch_per_dp: int
    k_proposals: int
    verify_width: int
    linear_layers: int
    max_stage_linear_layers: int
    snapshot_ring_bytes_per_die: int
    base_state_bytes_per_die: int
    replay_records_bytes_per_die: int
    delta_hbm_vs_recover_ssm_bytes: int
    stage_snapshot_ring_bytes: tuple[int, ...]
    stage_delta_vs_recover_ssm_bytes: tuple[int, ...]


def prepared_weight_bytes(spec: PreparedWeightSpec) -> int:
    """Exact runtime HBM bytes for one ``PreparedWeightSpec`` (0 when aliased)."""
    if spec.alias_of:
        return 0
    elements = math.prod(spec.local_shape) if spec.local_shape else 0
    payload = exact_element_bytes(elements, spec.dtype) if elements > 0 else 0
    return int(payload + int(spec.extra_metadata_bytes))


def recover_ssm_snapshot_ring_breakdown(
    case: Case,
    batch_per_dp: int,
    k_proposals: int,
    *,
    runtime: Software | None = None,
) -> RecoverSsmRingBreakdown:
    """Exact per-die HBM cost of keeping ``K`` SSM snapshot ring slots per request."""
    from mindie_agent.sim.catalog.cache import layer_stage_map
    from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS
    from mindie_agent.sim.catalog.speculative_state import speculative_state_plan

    batch = int(batch_per_dp)
    k = int(k_proposals)
    if batch < 0 or k < 0:
        raise ValueError("recover_ssm_ring_args_must_be_nonnegative")
    rt = runtime if runtime is not None else case.runtime
    model = case.model
    parallel = rt.parallel
    pp = max(1, int(parallel.pp))
    stage_map = layer_stage_map(model, parallel, rt.pp_layer_partition.value_or(()))
    stage_extra = [0] * pp
    stage_base = [0] * pp
    stage_replay = [0] * pp
    stage_delta = [0] * pp
    stage_layers = [0] * pp
    verify_width = k + 1
    for plan in model.layer_plans:
        if plan.attention not in LINEAR_ATTENTION_KINDS:
            continue
        stage = stage_map[plan.index] if plan.index < len(stage_map) else pp - 1
        stage_layers[stage] += 1
        if batch == 0:
            continue
        ckpt = speculative_state_plan(
            Slot.of(model), plan, parallel, query_tokens=verify_width,
            recover_ssm=False, capacity_padded=True,
            runtime=Slot.of(rt),
        )
        replay = speculative_state_plan(
            Slot.of(model), plan, parallel, query_tokens=verify_width,
            recover_ssm=True, capacity_padded=True,
            runtime=Slot.of(rt),
        )
        base_b = int(round(replay.recurrent_bytes))
        extra_b = max(0, int(round(ckpt.recurrent_bytes)) - base_b)
        replay_b = int(round(replay.replay_bytes))
        delta_b = int(round(ckpt.total_bytes - replay.total_bytes))
        stage_base[stage] += batch * base_b
        stage_extra[stage] += batch * extra_b
        stage_replay[stage] += batch * replay_b
        stage_delta[stage] += batch * delta_b
    return RecoverSsmRingBreakdown(
        batch_per_dp=batch,
        k_proposals=k,
        verify_width=verify_width,
        linear_layers=sum(stage_layers),
        max_stage_linear_layers=max(stage_layers, default=0),
        snapshot_ring_bytes_per_die=max(stage_extra, default=0),
        base_state_bytes_per_die=max(stage_base, default=0),
        replay_records_bytes_per_die=max(stage_replay, default=0),
        delta_hbm_vs_recover_ssm_bytes=max(stage_delta, default=0),
        stage_snapshot_ring_bytes=tuple(stage_extra),
        stage_delta_vs_recover_ssm_bytes=tuple(stage_delta),
    )


def estimate_recover_ssm_snapshot_ring_bytes(
    case: Case,
    batch_per_dp: int,
    k_proposals: int,
    *,
    net_over_replay: bool = False,
    runtime: Software | None = None,
) -> int:
    """Exact bottleneck-die HBM bytes required for ``RecoverSSM`` snapshot ring."""
    bd = recover_ssm_snapshot_ring_breakdown(
        case, batch_per_dp, k_proposals, runtime=runtime,
    )
    return (
        bd.delta_hbm_vs_recover_ssm_bytes
        if net_over_replay else bd.snapshot_ring_bytes_per_die
    )


def _deduplicate_grant_entries(
    entries: Sequence[ResidentGrantEntry],
) -> tuple[tuple[ResidentGrantEntry, ...], int]:
    """Resolve ``alias_of`` chains and bill each ``(backing_id, gen, tier)`` ONCE."""
    by_id = {entry.grant_id: entry for entry in entries}
    billed_peaks: dict[tuple[str, int, str], int] = {}
    resolved_entries: list[ResidentGrantEntry] = []
    for entry in entries:
        backing = entry.physical_backing_id or entry.grant_id
        seen: set[str] = set()
        alias = entry.alias_of
        while alias and alias not in seen:
            seen.add(alias)
            target = by_id.get(alias)
            if target is None:
                backing = alias
                break
            backing = target.physical_backing_id or target.grant_id
            alias = target.alias_of
        raw_bytes = int(entry.allocated_bytes or entry.runtime_bytes)
        if entry.tier.lower() in {"hbm", ""} and entry.lifetime != "load_peak_only":
            key = (backing, int(entry.generation), entry.tier.lower() or "hbm")
            prev = billed_peaks.get(key, 0)
            delta = max(0, raw_bytes - prev)
            if raw_bytes > prev:
                billed_peaks[key] = raw_bytes
        else:
            delta = 0
        resolved_entries.append(replace(
            entry,
            physical_backing_id=backing,
            billed_once_bytes=delta,
            reclaimable=bool(entry.reclaimable),
            release_event=str(entry.release_event),
        ))
    return tuple(resolved_entries), sum(billed_peaks.values())


class _MemoryLedgerMixin(_MemoryRequestsMixin, _MemoryReportingMixin, Protocol):
    ledger_domain: CapacityDomainState | None
    runtime_state: Slot[RuntimeState]

    def _placed_stage_weights(
        self, ep_rank: int | None, *, include_vision: bool, rank: int = 0,
    ) -> tuple[_PlacedStageWeights, ...]: ...

    def _weights_on_die(
        self, replica: int, stage: int, rank: int, *, include_vision: bool,
    ) -> _PlacedStageWeights: ...

    def _recurrent_snapshot_bytes(self, replica: int, stage: int, rank: int) -> int: ...

    def kpool_startup_layout(self) -> Slot[PoolAllocatorContract]:
        """Resolve the physical page classes for a compressed MLA index pool."""
        model, runtime = self.case.model, self.case.runtime
        index_layers = tuple(
            layer for layer in model.layer_plans
            if layer.attention == "mla" and layer.owns_index_k and layer.index_kpool > 1
        )
        if not index_layers:
            return EMPTY_SLOT

        block_alignment = math.lcm(DEFAULT_MANAGER_BLOCK_ALIGN, index_layers[0].index_kpool * KPOOL_BLOCK_QUANTUM)
        requested_block = _aligned_bytes(runtime.kv_block_size, block_alignment)
        has_recurrent = any(layer.attention in LINEAR_ATTENTION_KINDS for layer in model.layer_plans)
        has_packed_mla = any(
            cache_format(model, "mla_kv", plan=Slot.of(layer), phase="decode").dtype
            in (INT8_PACKED_KV_DTYPES | FP8_PACKED_KV_DTYPES)
            for layer in index_layers
        )
        if has_recurrent and has_packed_mla:
            # C8 uses the smallest aligned MLA page that can host KDA.
            # Larger requests would only coarsen scheduling.
            requested_block = block_alignment
        # The catalog contract already models manager block normalization, KDA
        # state pitch, speculative lookahead and global group formation.
        layout = resolve_pool_allocator_contract(
            model, runtime.parallel, runtime=Slot.of(runtime),
            block_size=Slot.of(requested_block), query_tokens=Slot.of(self.query_tokens),
        )
        if all(layer.index_kpool_always_select_tail for layer in index_layers):
            return Slot.of(layout)

        # The request-side contract assumes a tail for every index. For startup,
        # only declared tail owners contribute to the small-page maximum/alignment.
        storage_rows = layout.normalized_block_size // layout.kpool_ratio
        row_widths = tuple(
            index_row_parts(model, layer.index_dim, plan=Slot.of(layer), phase="decode")
            for layer in index_layers
        )
        tail_rows = tuple(
            exact_element_bytes(TAIL_BUFFER_SIDES * layer.index_dim, "fp32")
            for layer in index_layers if layer.index_kpool_always_select_tail
        )
        ring_rows = layout.kpool_ratio + self.query_tokens - 1
        small_page = max(
            storage_rows * max(map(sum, row_widths)),
            ring_rows * max(tail_rows, default=0),
        )
        scale_strides = tuple(storage_rows * scale for _, scale, _ in row_widths if scale)
        if scale_strides:
            small_page = _aligned_bytes(small_page, math.lcm(*scale_strides, *tail_rows))
        return Slot.of(replace(layout, small_page_bytes=small_page))

    def kv_pool_blocks(
        self,
        abis: Sequence[CacheStateABI],
        regions: Sequence[CachePoolRegion],
        prepared_weights: Sequence[PreparedWeightSpec],
        *,
        startup_profile: Slot[StartupMemoryProfile] = EMPTY_SLOT,
        profile_worker_startup: bool = False,
    ) -> int:
        """Project startup reservations onto ranks and couple their manager capacity."""
        runtime = self.case.runtime
        kpool_layout = self.kpool_startup_layout()
        by_owner = {region.producer_key: region for region in regions}
        stage_pages: dict[int, int] = {}
        if kpool_layout.present:
            layout = kpool_layout.value
            # Independent scheduler groups share physical slots. Each global
            # block ID covers every local main/small slot and any private draft.
            stage_pages = {
                stage: page_bytes
                for stage, (main, small, draft) in enumerate(zip(
                    layout.local_slot_counts, layout.small_slot_counts,
                    layout.draft_page_bytes_by_stage, strict=True,
                ))
                if (page_bytes := main * layout.main_page_bytes + small * layout.small_page_bytes + draft)
            }
        stage_recurrent = [0] * runtime.parallel.pp
        prepared, _, _ = self._stage_prepared_weight_totals(prepared_weights)
        for abi in abis:
            stage = abi.placement.pp_stage
            has_region = abi.producer_key in by_owner
            if not kpool_layout.present and has_region:
                stage_pages[stage] = by_owner[abi.producer_key].slab_bytes_per_pool_block
            pooled = has_region or (kpool_layout.present and abi.scope == "target")
            stage_recurrent[stage] += sum(
                plane.exact_bytes() * (runtime.max_num_seqs if plane.allocation_frequency == "request_slot" else 1)
                for plane in abi.planes
                if plane.plane_id == "replay_records" or abi.component_role == "transient_state"
                or (abi.component_role == "recurrent_state" and not pooled)
            )

        memory_budget = entry_value(runtime.metadata, "kv_cache_memory_bytes")
        block_override = entry_value(runtime.metadata, "num_gpu_blocks_override")
        def rank_blocks(replica: int, stage: int, rank: int, die: Device, page_bytes: int) -> int:
            workspace_bytes = round(self.rank_workspace[replica][stage][rank] + self.temporary_dequant[stage])
            reserved = round(
                self.policy.workspace_bytes + self.policy.communication_buffer_bytes + self.policy.runtime_bytes
                + self.c8_static_channel_scale_by_stage[stage]
            )
            hbm_bytes = die.hbm_bytes
            if startup_profile.present:
                profile = startup_profile.value
                hbm_bytes, workspace_bytes, reserved = (
                    profile.total_hbm_bytes, profile.peak_activation_bytes, profile.non_torch_bytes,
                )
            elif profile_worker_startup and die.arch_family in _ACL_CONTEXT_BYTES:
                hbm_bytes = die.aclrt_total_hbm_bytes
                reserved += _startup_non_torch_bytes(runtime, die)
                if not kpool_layout.present and stage == runtime.parallel.pp - 1:
                    model = self.case.model
                    logit_tp = next(
                        (width for role, width in runtime.parallel.linear_sharding.placements if role == LinearShardingRole.LOGITS),
                        runtime.parallel.tp,
                    )
                    logits_width = math.ceil(model.vocab_size / logit_tp)
                    float_logits = die.arch_family == "A3" and model.weight_dtype == model.activation_dtype
                    bytes_per_token = dtype_bytes(model.activation_dtype) * model.hidden_size
                    if float_logits:
                        bytes_per_token += dtype_bytes("fp32") * logits_width
                    extra_tokens = max(0, runtime.max_num_batched_tokens - _STAGED_MOE_PROFILE_TOKENS)
                    workspace_bytes = round(_STAGED_MOE_PROFILE_PEAK_BYTES + extra_tokens * bytes_per_token)
            return compute_kv_pool_blocks(
                hbm_bytes=hbm_bytes,
                gpu_memory_utilization=runtime.gpu_memory_utilization,
                bytes_per_manager_block=page_bytes,
                weight_bytes=self._weights_on_die(replica, stage, rank, include_vision=True).hbm_bytes + prepared[stage],
                workspace_bytes=workspace_bytes,
                recurrent_state_bytes=stage_recurrent[stage] + self._recurrent_snapshot_bytes(replica, stage, rank),
                other_reserved_bytes=reserved,
                kv_cache_memory_bytes=Slot.of(_wire_int(memory_budget.value)) if memory_budget.present else EMPTY_SLOT,
                num_gpu_blocks_override=Slot.of(_wire_int(block_override.value)) if block_override.present else EMPTY_SLOT,
            )
        return min(
            rank_blocks(replica, stage, rank, die, page_bytes)
            for replica in range(runtime.parallel.dp)
            for stage, page_bytes in stage_pages.items()
            for rank, die in enumerate(self._stage_dies(replica, stage))
        )

    def _init_storage_pools(self) -> None:
        configured = _storage_pool_specs(self.case, self.policy)
        self._storage_pool_config = configured
        self._storage_alignment: dict[StoragePoolId, int] = {pool: 1 for pool in self.policy.storage_pools}
        self._storage_alignment.update((pool, spec.alignment_bytes) for pool, spec in configured.items())
        if all(self._memfabric_host_rows):
            self._storage_alignment[HOST_DRAM] = max(
                self._storage_alignment.get(HOST_DRAM, 1), MEMFABRIC_ALIGNMENT_BYTES,
            )
        self._pool_capacity: dict[_StoragePoolLocation, float] = {}
        for replica, stages in enumerate(self.rank_capacity):
            for pool in self.policy.storage_pools:
                spec = configured.get(pool)
                if pool == HBM:
                    for stage, ranks in enumerate(stages):
                        for rank, capacity in enumerate(ranks):
                            self._pool_capacity[_StoragePoolLocation(pool, replica, stage, rank)] = (
                                min(capacity, spec.capacity_bytes) if spec is not None else capacity
                            )
                else:
                    fallback = self.host_dram_capacity[replica] if pool == HOST_DRAM else (
                        math.inf if pool == SSD_NVME else 0
                    )
                    capacity = spec.capacity_bytes if spec is not None else fallback
                    self._pool_capacity[_StoragePoolLocation(pool, replica)] = capacity
                    if pool == HOST_DRAM:
                        self.host_dram_capacity[replica] = capacity
        for location, capacity in self._pool_capacity.items():
            if location.pool == HBM:
                self.rank_capacity[location.replica][location.stage][location.rank] = capacity
        policy_bytes: dict[_StoragePoolLocation, int] = {}
        for lease in self.policy.bounce_buffer_leases:
            pool = _lease_pool(lease)
            size = lease.slot_count * _aligned_bytes(lease.slot_bytes, self._storage_alignment[pool])
            for location in self._pool_capacity:
                if location.pool == pool:
                    policy_bytes[location] = policy_bytes.get(location, 0) + size
        self._policy_bounce_bytes = policy_bytes
        self._scheduled_bounce: tuple[ScheduledBounceBufferLease, ...] = ()
        self._bounce_peaks: dict[_StoragePoolLocation, int] = {}
        if policy_bytes:
            if not self._bounce_fits(policy_bytes):
                raise ValueError("memory_bounce_pool_capacity_exceeded")
            self._bounce_peaks = policy_bytes
        if self._bounce_peaks:
            self._sync_usage()

    def _bounce_fits(self, peaks: Mapping[_StoragePoolLocation, int]) -> bool:
        hbm, host = self._state_usage(include_bounce=False)
        other = self._additional_pool_usage()
        for location, peak in peaks.items():
            rep = location.replica
            if location.pool == HBM:
                occupied = hbm[rep][location.stage][location.rank]
            elif location.pool == HOST_DRAM:
                occupied = host[rep]
            else:
                occupied = other.get(location, 0.0)
            if occupied + peak > self._pool_capacity[location]:
                return False
        return True

    def reserve_bounce_buffer_leases(self, leases: Sequence[ScheduledBounceBufferLease]) -> bool:
        """Admit all scheduled leases atomically over their complete lifetimes."""
        if not leases:
            return True
        parallel = self.case.runtime.parallel
        for row in leases:
            pool = _lease_pool(row.lease)
            if not 0 <= row.replica < parallel.dp or pool not in self.policy.storage_pools:
                raise ValueError("memory_bounce_pool_location_invalid")
            if pool == HBM:
                if not 0 <= row.stage < parallel.pp or not 0 <= row.rank < self.width:
                    raise ValueError("memory_bounce_pool_location_invalid")
            elif row.stage != 0 or row.rank != 0:
                raise ValueError("memory_bounce_shared_pool_requires_replica_scope")
        candidate = (*self._scheduled_bounce, *leases)
        peaks = _bounce_pool_peaks(candidate, self._policy_bounce_bytes, self._storage_alignment)
        if not self._bounce_fits(peaks):
            return False
        self._scheduled_bounce = candidate
        self._bounce_peaks = peaks
        self._sync_usage()
        self.budget_version += 1
        return True

    def _additional_pool_usage(
        self, extra_holders: Sequence[_HolderRefs] = (),
    ) -> dict[_StoragePoolLocation, float]:
        """Union the live backing ranges in each replica-wide non-HBM pool."""
        holders = dict(self._refs)
        holders.update(extra_holders)
        backing_ranges: dict[
            tuple[_StoragePoolLocation, int, int, str, str, Hashable],
            list[tuple[float, float]],
        ] = {}
        for holder, refs in holders.items():
            for ref in refs:
                if ref.tier in {"", "hbm", "host"}:
                    continue
                location = _StoragePoolLocation(_storage_pool_id(ref.tier), holder[0])
                if location not in self._pool_capacity:
                    continue
                key = location, ref.rank, ref.stage, ref.storage, ref.physical_key, ref.generation
                backing_ranges.setdefault(key, []).extend(ref.ranges)
        totals: dict[_StoragePoolLocation, float] = {}
        for key, ranges in backing_ranges.items():
            location = key[0]
            totals[location] = totals.get(location, 0.0) + _union_bytes(ranges)
        return totals

    def storage_pool_residency(self) -> tuple[StoragePoolResidency, ...]:
        """Return persistent occupancy and the simultaneous aligned lease peak."""
        hbm, host = self._state_usage(include_bounce=False)
        other = self._additional_pool_usage()
        rows: list[StoragePoolResidency] = []
        for location, capacity in self._pool_capacity.items():
            pool, rep, stage, rank = location.pool, location.replica, location.stage, location.rank
            if pool == HBM:
                resident = hbm[rep][stage][rank]
            elif pool == HOST_DRAM:
                resident = host[rep]
            else:
                resident = other.get(location, 0.0)
            rows.append(StoragePoolResidency(
                pool, rep, stage, rank, capacity, self._storage_alignment[pool],
                resident, self._bounce_peaks.get(location, 0),
            ))
        return tuple(rows)

    # ------------------------------------------------------------------
    # Canonical RuntimeState capacity domain
    # ------------------------------------------------------------------
    def ledger_pool(self, replica: int, stage: int, rank: int, *,
                    tier: str = "hbm", domain: str | None = None) -> PoolKey:
        """Physical pool identity for one request allocation rank/stage."""
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp:
            raise ValueError("memory_grant_index_out_of_range")
        if not 0 <= stage < p.pp:
            raise ValueError("memory_stage_out_of_range")
        if not 0 <= rank < self.width:
            raise ValueError("memory_rank_out_of_range")
        domain_id = domain or (self.ledger_domain.domain_id
                               if self.ledger_domain is not None else "memory")
        return PoolKey(physical_domain=domain_id, rank=int(rank), tier=tier,
                       name=f"stage{int(stage)}", unit=int(replica))

    def _ledger_generation(self, value: _GenerationInput) -> int:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value)
        key = _hashable_generation(value)
        if key not in self._ledger_generations:
            self._ledger_generations[key] = len(self._ledger_generations)
        return self._ledger_generations[key]

    def _ledger_occurrence(self, replica: int, stage: int, rank: int) -> OccurrenceKey:
        self._ledger_serial += 1
        return OccurrenceKey(
            runtime_uid=str(self.runtime_state.value.uid if self.runtime_state.present else "memory"),
            launch=self._ledger_serial, ordinal=self._ledger_serial,
            replica=int(replica), rank=int(rank), stage=int(stage))

    def _ledger_boundary(self) -> _LedgerBoundary:
        self._ledger_serial += 1
        return _LedgerBoundary(self._ledger_serial)

    def _backing_physical_rank(self, replica: int, stage: int, rank: int, tier: str) -> int:
        """Globally unique physical die rank for ``BackingKey`` so distinct DP/PP pools never collide."""
        if str(tier or "hbm").lower() == "host":
            return -(int(replica) + 1)
        pp = max(1, int(self.case.runtime.parallel.pp))
        return (int(replica) * pp + int(stage)) * self.width + int(rank)

    def _typed_spec_bindings(self, replica: int, spec: _GrantRecord) -> tuple[AllocationBinding, ...]:
        """Construct typed ``AllocationBinding`` records with exact integer half-open ranges."""
        if self.ledger_domain is None:
            return ()
        stage = int(spec.get("stage", 0))
        rank_raw = spec.get("rank")
        rank = 0 if rank_raw is None else int(rank_raw)
        account_rank = self._account_rank(rank)
        amount = float(spec.get("bytes", 0.0))
        generation = self._ledger_generation(spec.get("generation"))
        occurrence = self._ledger_occurrence(replica, stage, rank)
        pool = _storage_pool_id(spec["tier"])
        tier = "host" if pool == HOST_DRAM else pool.value
        backing_id = spec["physical_key"]
        backing_rank = self._backing_physical_rank(replica, stage, account_rank, tier)
        backing = BackingKey(
            physical_domain=self.ledger_domain.domain_id,
            rank=backing_rank,
            tier=tier,
            storage_id=backing_id,
            generation=generation,
        )
        if tier == "host":
            primary_pool = PoolKey(
                physical_domain=self.ledger_domain.domain_id,
                rank=-1,
                tier="host",
                name="host",
                unit=int(replica),
            )
        else:
            primary_pool = self.ledger_pool(
                replica, stage, account_rank, tier=tier,
                domain=self.ledger_domain.domain_id,
            )
        ranges = _exact_half_open_int_ranges(spec.get("_ranges"), spec.get("bytes", 0))
        key = AllocationKey(
            occurrence=occurrence,
            scope_kind="invocation",
            scope_ordinal=stage,
            symbol=self._ledger_serial,
            generation=generation,
        )
        result = [AllocationBinding(
            key=key,
            pool=primary_pool,
            amount=amount,
            backing=Slot.of(backing) if backing is not None else EMPTY_SLOT,
            byte_ranges=ranges,
            owner=str(spec.get("owner") or ""),
            storage=str(spec.get("storage") or ""),
            access="readwrite",
        )]
        host_raw = spec.get("host_bytes", 0)
        host = float(host_raw)
        if host > 0.0:
            host_int = _exact_int_bound(host_raw, "memory_host_bytes")
            self._ledger_serial += 1
            host_key = AllocationKey(
                occurrence=self._ledger_occurrence(replica, stage, -1),
                scope_kind="external",
                scope_ordinal=self._ledger_serial,
                symbol=self._ledger_serial,
                generation=generation,
            )
            result.append(AllocationBinding(
                key=host_key,
                pool=PoolKey(
                    physical_domain=self.ledger_domain.domain_id,
                    rank=-1,
                    tier="host",
                    name="host",
                    unit=int(replica),
                ),
                amount=host,
                backing=Slot.of(BackingKey(
                    physical_domain=self.ledger_domain.domain_id,
                    rank=self._backing_physical_rank(replica, stage, -1, "host"),
                    tier="host",
                    storage_id=backing_id + "#host",
                    generation=generation,
                )),
                byte_ranges=((0, host_int),),
                owner=str(spec.get("owner") or ""),
                storage=str(spec.get("storage") or ""),
                access="readwrite",
            ))
        return tuple(result)

    def bind_runtime(self, state: RuntimeState, *, domain_id: str = "memory") -> CapacityDomainState:
        """Adopt a detached ledger domain into the one runtime root.

        Capacities are the same per-rank envelopes used by ``grant_batch``;
        an unbounded host tier is left absent (no configured ceiling) rather
        than encoded as a fake finite number.  Binding a second, different
        runtime to the same live domain raises ``memory_runtime_conflict``.
        """
        if self.ledger_domain is not None and (not self.runtime_state.present or self.runtime_state.value is not state):
            raise ValueError("memory_runtime_conflict")
        p = self.case.runtime.parallel
        capacities: dict[PoolKey, float] = {}
        for replica in range(p.dp):
            for stage in range(p.pp):
                for rank, cap in enumerate(self.rank_capacity[replica][stage]):
                    if math.isfinite(float(cap)):
                        capacities[self.ledger_pool(
                            replica, stage, rank, domain=domain_id)] = float(cap)
            host = float(self.host_dram_capacity[replica])
            if math.isfinite(host):
                capacities[PoolKey(
                    physical_domain=domain_id, rank=-1, tier="host",
                    name="host", unit=replica)] = host
        domain = Ledger.ensure_domain(
            state, domain_id, capacities=capacities, adopt=False)
        state.claim_capacity_domain(domain)
        self.runtime_state = Slot.of(state)
        self.ledger_domain = domain
        self._sync_domain_occupancy()
        return domain

    def _sync_domain_occupancy(self) -> None:
        """Mirror non-domain occupancy (KV, staging, selected, prepared weights) into ``ledger_domain``."""
        domain = self.ledger_domain
        if domain is None or not self.runtime_state.present:
            return
        shadow_map: dict[PoolKey, tuple[AllocationKey, float]] = self._domain_shadow_grants
        hbm_full, host_full = self._state_usage()
        for pool, cap in list(domain.capacities.items()):
            parsed = self._parse_ledger_pool(pool)
            if parsed is None:
                continue
            tier_kind, rep, st, rk = parsed
            prev_key, prev_amt = shadow_map.get(pool, (None, 0.0))
            prev_live = (
                prev_key is not None
                and prev_key in domain.grants
                and not domain.grants[prev_key].released
            )
            eff_prev = float(prev_amt) if prev_live else 0.0
            domain_real = max(0.0, float(domain.current.get(pool, 0.0)) - eff_prev)
            if tier_kind == "host":
                target_total = float(host_full[rep])
                prep_delta = 0.0
            else:
                target_total = float(hbm_full[rep][st][rk])
                prep_delta = max(0.0, float(cap) - float(self.rank_capacity[rep][st][rk]))
            missing = max(0.0, (target_total + prep_delta) - domain_real)
            if abs(missing - eff_prev) <= 1e-9 and (prev_live or missing <= 1e-9):
                continue
            if prev_live and prev_key is not None:
                Ledger.release(
                    self.runtime_state.value, prev_key, after=self._ledger_boundary(),
                )
            shadow_map.pop(pool, None)
            if missing <= 1e-9:
                continue
            avail = max(0.0, float(cap) - float(domain.current.get(pool, 0.0)))
            acq_amt = min(missing, avail) if math.isfinite(float(cap)) else missing
            if acq_amt <= 1e-9:
                continue
            occ = self._ledger_occurrence(rep, st, rk)
            s_key = AllocationKey(
                occurrence=occ,
                scope_kind="memory_occupancy",
                scope_ordinal=st,
                symbol=self._ledger_serial,
                generation=0,
            )
            binding = AllocationBinding(
                key=s_key,
                pool=pool,
                amount=acq_amt,
                byte_ranges=(),
                owner="memory:occupancy",
                storage="occupancy",
                access="readwrite",
            )
            res = Ledger.try_acquire(
                self.runtime_state.value, (binding,), holder=occ, at=self._ledger_boundary(),
            )
            if res.granted:
                shadow_map[pool] = (s_key, acq_amt)

    def _domain_peak_hbm(self, replica: int, stage: int, rank: int) -> float:
        """Read historical dynamic HBM peak recorded on ``self.ledger_domain`` for one die."""
        domain = self.ledger_domain
        if domain is None:
            return 0.0
        pool = self.ledger_pool(replica, stage, rank, domain=domain.domain_id)
        raw_peak = float(domain.peaks.get(pool, 0.0))
        if raw_peak <= 0.0:
            return 0.0
        cap = domain.capacities.get(pool)
        prep_delta = (
            max(0.0, float(cap) - float(self.rank_capacity[replica][stage][rank]))
            if cap is not None and math.isfinite(float(cap)) else 0.0
        )
        return max(0.0, raw_peak - prep_delta)

    def typed_binding(
        self, replica: int, name: str, *, tier: str = "hbm",
        rank: int | None = None, stage: int = 0, scope_kind: str = "invocation",
        scope_ordinal: int = 0, generation: int = 0,
        backing_key: str | None = None, ranges: _ByteRanges | None = None, amount: float | None = None,
        acquire: bool = True, parent: AllocationKey | None = None,
        access: str = "readwrite", storage: str = "", owner: str = "",
        occurrence: OccurrenceKey | None = None,
    ) -> AllocationBinding:
        """Typed binding for the canonical ledger; names remain provenance."""
        if self.ledger_domain is None:
            raise ValueError("memory_ledger_not_bound")
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp:
            raise ValueError("memory_grant_index_out_of_range")
        record = self._grant_records.get((replica, str(name)))
        if rank is None:
            rank = (record["rank"] if record is not None else None) or 0
        if stage == 0 and record is not None:
            stage = record["stage"]
        if not 0 <= stage < p.pp:
            raise ValueError("memory_stage_out_of_range")
        value = float((record["bytes"] if record is not None else 0.0) if amount is None else amount)
        domain_id = self.ledger_domain.domain_id
        tier_norm = str(tier or "hbm").lower()
        if tier_norm == "host":
            pool = PoolKey(
                physical_domain=domain_id, rank=-1, tier="host",
                name="host", unit=int(replica),
            )
        else:
            pool = self.ledger_pool(replica, stage, rank, tier=tier_norm, domain=domain_id)
        occurrence = occurrence or OccurrenceKey(
            runtime_uid=str(self.runtime_state.value.uid if self.runtime_state.present else "memory"),
            launch=0, ordinal=scope_ordinal, replica=replica, rank=rank,
            stage=stage)
        key = AllocationKey(
            occurrence=occurrence, scope_kind=scope_kind,
            scope_ordinal=scope_ordinal, symbol=int(scope_ordinal),
            generation=int(generation))
        backing = None
        if backing_key is not None:
            backing = BackingKey(
                physical_domain=domain_id,
                rank=self._backing_physical_rank(replica, stage, int(rank), tier_norm),
                tier=tier_norm,
                storage_id=str(backing_key), generation=int(generation))
        if ranges is not None:
            byte_ranges = _exact_half_open_int_ranges(ranges, value)
        else:
            raw = record["ranges"] if record is not None else None
            byte_ranges = _exact_half_open_int_ranges(_half_open_ranges(raw, value), value)
        return AllocationBinding(
            key=key, pool=pool, amount=value, backing=Slot.of(backing) if backing is not None else EMPTY_SLOT,
            byte_ranges=byte_ranges, reservation_parent=Slot.of(parent) if parent is not None else EMPTY_SLOT,
            owner=str(owner or (record["owner"] if record is not None else "")),
            storage=str(storage or (record["storage"] if record is not None else "")),
            access=access, acquire=acquire)

    def _parse_ledger_pool(self, pool: PoolKey) -> tuple[str, int, int, int] | None:
        if self.ledger_domain is None or pool.physical_domain != self.ledger_domain.domain_id:
            return None
        p = self.case.runtime.parallel
        tier = str(pool.tier or "hbm").lower()
        rep = int(pool.unit)
        if not 0 <= rep < p.dp:
            return None
        if tier == "host":
            return ("host", rep, 0, -1)
        if tier in {"hbm", ""} and str(pool.name).startswith("stage"):
            try:
                stage = int(str(pool.name)[5:])
            except ValueError:
                return None
            rank = int(pool.rank)
            if 0 <= stage < p.pp and 0 <= rank < self.width:
                return ("hbm", rep, stage, rank)
        return None

    def _mirrored_typed_keys(self) -> tuple[set[AllocationKey], set[ReaderKey]]:
        mirrored_allocs = {
            alloc for keys in self._typed_grants.values() for alloc in keys
        }
        shadow_map = self._domain_shadow_grants
        if shadow_map:
            for s_key, _amt in shadow_map.values():
                mirrored_allocs.add(s_key)
        mirrored_readers = {
            rk
            for readers in self._grant_readers.values()
            for snap in readers.values()
            for rk in snap.get("readers", ())
        }
        return mirrored_allocs, mirrored_readers

    def _typed_preflight_blocked(self, items: tuple[AllocationBinding, ...]) -> list[PoolKey]:
        """Check unified physical HBM/host budget for incoming typed bindings."""
        extra_holders = []
        unbacked_hbm: list[tuple[int, int, int, float, PoolKey]] = []
        unbacked_host: list[tuple[int, float, PoolKey]] = []
        pool_for_loc: dict[tuple[str, int, int, int], PoolKey] = {}
        for idx, item in enumerate(items):
            if not isinstance(item, AllocationBinding) or not item.acquire:
                continue
            if item.reservation_parent.present:
                continue
            parsed = self._parse_ledger_pool(item.pool)
            if parsed is None:
                continue
            tier_kind, rep, st, rk = parsed
            pool_for_loc[(tier_kind, rep, st, rk)] = item.pool
            if not item.backing.present:
                if tier_kind == "host":
                    unbacked_host.append((rep, float(item.amount), item.pool))
                else:
                    unbacked_hbm.append((rep, st, rk, float(item.amount), item.pool))
                continue
            ref_ranges = _half_open_ranges(item.byte_ranges, float(item.amount))
            if not ref_ranges:
                continue
            ref = _PhysicalRef(
                rank=rk if tier_kind == "hbm" else 0,
                stage=st,
                storage=str(item.storage or ""),
                tier=tier_kind,
                physical_key=str(item.backing.value.storage_id),
                generation=_hashable_generation(item.backing.value.generation),
                ranges=ref_ranges if tier_kind == "hbm" else (),
                host_ranges=ref_ranges if tier_kind == "host" else (),
            )
            extra_holders.append(((rep, "typed_cand", str(idx)), (ref,)))
        if not extra_holders and not unbacked_hbm and not unbacked_host:
            return []
        hbm, host = self._state_usage(extra_holders=extra_holders)
        for rep, st, rk, amt, _pool in unbacked_hbm:
            hbm[rep][st][rk] += amt
        for rep, amt, _pool in unbacked_host:
            host[rep] += amt
        blocked: list[PoolKey] = []
        for (tier_kind, rep, st, rk), pool in pool_for_loc.items():
            if tier_kind == "host":
                cap = self.host_dram_capacity[rep]
                if host[rep] > cap + max(1e-9, abs(cap) * 1e-12):
                    blocked.append(pool)
            else:
                cap = self.rank_capacity[rep][st][rk]
                if hbm[rep][st][rk] > cap + max(1e-9, abs(cap) * 1e-12):
                    blocked.append(pool)
        return blocked

    def grant_typed(self, bindings: Iterable[AllocationBinding], *, holder: str | OccurrenceKey, at: _Boundary) -> GrantResult:
        """Atomic typed grant against the adopted RuntimeState domain."""
        if self.ledger_domain is None:
            raise ValueError("memory_ledger_not_bound")
        items = tuple(bindings)
        blocked = self._typed_preflight_blocked(items)
        if blocked:
            return GrantResult(
                granted=False, allocations=(), blocked_pools=tuple(blocked),
            )
        result = Ledger.try_acquire(
            self.runtime_state.value, items, holder=holder, at=at,
        )
        if result.granted and result.allocations:
            self._sync_usage()
            self.budget_version += 1
        return result

    def retain_reader_typed(self, allocation: AllocationKey, *, reader: _Boundary,
                            ranges: Iterable[tuple[int, int]] = (), expected_generation: int | None = None) -> ReaderKey:
        if self.ledger_domain is None:
            raise ValueError("memory_ledger_not_bound")
        lease = Ledger.retain_reader(
            self.runtime_state.value, allocation, reader=reader, ranges=ranges,
            expected_generation=allocation.generation if expected_generation is None else expected_generation)
        self._sync_usage()
        self.budget_version += 1
        return lease

    def release_typed(self, allocation: AllocationKey, *, after: _Boundary,
                      expected_generation: int | None = None) -> ReleaseResult:
        if self.ledger_domain is None:
            raise ValueError("memory_ledger_not_bound")
        result = Ledger.release(
            self.runtime_state.value, allocation, after=after,
            expected_generation=allocation.generation if expected_generation is None else expected_generation)
        if result.released or result.deferred:
            self._sync_usage()
            self.budget_version += 1
        return result

    def ledger_usage(self) -> dict[PoolKey, float]:
        if self.ledger_domain is None:
            return {}
        return dict(self.ledger_domain.current)

    # ------------------------------------------------------------------
    # Unified physical reference ledger
    # ------------------------------------------------------------------
    def _account_rank(self, rank: int | None) -> int:
        """Validate physical rank; never coerce invalid ranks silently to 0."""
        if rank is None:
            return 0
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError("memory_rank_out_of_range")
        if not 0 <= rank < self.width:
            raise ValueError("memory_rank_out_of_range")
        return int(rank)

    def _make_ref(
        self, replica: int, *, rank: int | None, stage: int, storage: str | None, tier: str | StoragePoolId, physical_key: str | None,
        generation: _GenerationInput, size: float, ranges: _RangesInput | None = None, host_bytes: float = 0.0, host_ranges: _RangesInput | None = None,
    ) -> _PhysicalRef:
        if not 0 <= int(stage) < self.case.runtime.parallel.pp:
            raise ValueError("memory_physical_stage_out_of_range")
        pool = _storage_pool_id(tier or HBM)
        tier = "host" if pool == HOST_DRAM else pool.value
        ranges = _half_open_ranges(ranges, size)
        host = _half_open_ranges(host_ranges, host_bytes) if host_ranges is not None else (
            ((0.0, float(host_bytes)),) if float(host_bytes) > 0.0 else ())
        if tier == "host":
            host = ranges or host
            ranges = ()
        return _PhysicalRef(
            rank=self._account_rank(rank), stage=int(stage),
            storage=str(storage or ""), tier=tier,
            physical_key=str(physical_key or ""),
            generation=_hashable_generation(generation),
            ranges=tuple(ranges), host_ranges=tuple(host),
        )

    def _set_ref(self, holder: _HolderKey,
                 refs: tuple[_PhysicalRef, ...]) -> None:
        if refs:
            self._refs[holder] = tuple(refs)
        else:
            self._refs.pop(holder, None)

    def _selected_refs(
        self, replica: int, stage: int, items: dict[str, Allocation],
    ) -> dict[str, _PhysicalRef]:
        """One physical reference per selected holder, aliasing explicit roots."""
        by_name = dict(items)
        refs: dict[str, _PhysicalRef] = {}
        for item in items.values():
            if not item.live:
                continue
            source = item
            if item.pool.present:
                # Pool suballocations share the reservation's backing.
                pool = by_name.get(item.pool.value)
                if pool is not None:
                    source = pool
                key = source.physical_key.value_or(item.pool.value)
            elif item.alias_of.present:
                seen = set()
                current = item
                while current.alias_of.present:
                    if current.name in seen:
                        break
                    seen.add(current.name)
                    target = by_name.get(current.alias_of.value)
                    if target is None:
                        break
                    current = target
                source = current
                key = source.physical_key.value_or(item.physical_key.value_or(item.alias_of.value))
            else:
                key = item.physical_key.value_or(item.name)
            ranges = item.ranges if item.ranges.present else source.ranges
            refs[item.name] = self._make_ref(
                replica, rank=(source.rank.value if source.rank.present else None), stage=stage,
                storage=(source.storage.value if source.storage.present else None), tier=source.tier,
                physical_key=key, generation=(source.generation.value if source.generation.present else None),
                size=item.bytes, ranges=(ranges.value if ranges.present else None),
            )
        return refs

    def _grant_ref(self, spec: _GrantRecord) -> _PhysicalRef:
        return self._make_ref(
            spec["replica"], rank=spec.get("rank"), stage=spec["stage"],
            storage=spec.get("storage"), tier=spec.get("tier", "hbm"),
            physical_key=spec["physical_key"],
            generation=spec.get("generation"), size=spec["bytes"],
            ranges=spec.get("_ranges"),
            host_bytes=spec.get("host_bytes", 0.0),
        )

    def _shared_ref(self, replica: int, physical: str, record: _SharedRecord) -> tuple[_PhysicalRef, ...]:
        refs = []
        for stage, amount in enumerate(record["stages"]):
            if amount <= 0.0:
                continue
            refs.append(self._make_ref(
                replica, rank=record.get("rank"), stage=stage,
                storage=record.get("storage"), tier=record.get("tier", "hbm"),
                physical_key=physical, generation=None,
                size=float(amount),
            ))
        return tuple(refs)

    def _is_cross_dp_dcp_cohort_active(self) -> bool:
        p = self.case.runtime.parallel
        return (
            bool(p.cp_spans_dp)
            and int(p.dcp_dp_width or 1) > 1
            and self.rank_token_owners is None
        )

    def _accumulate_owner_map(
        self,
        target: list[list[list[float]]],
        owners: Mapping[tuple[int, str], tuple[tuple[float, ...], ...]],
        cohort_owners: Mapping[tuple[int, str], Mapping[int, tuple[tuple[float, ...], ...]]],
        *,
        exclude_request: tuple[int, str] | None = None,
    ) -> None:
        for key, rows in owners.items():
            if key == exclude_request:
                continue
            cohort_map = cohort_owners.get(key)
            if cohort_map is not None:
                for peer_rep, peer_rows in cohort_map.items():
                    for stage, row in enumerate(peer_rows):
                        for rank, value in enumerate(row):
                            target[peer_rep][stage][rank] += float(value)
                continue
            replica = key[0]
            for stage, row in enumerate(rows):
                for rank, value in enumerate(row):
                    target[replica][stage][rank] += float(value)

    def _request_usage_ranks(self) -> list[list[list[float]]]:
        result = [
            [[0.0] * self.width for _ in range(self.case.runtime.parallel.pp)]
            for _ in range(self.case.runtime.parallel.dp)
        ]
        self._accumulate_owner_map(result, self.owner_ranks, self._cohort_owner_ranks)
        return result

    def _staging_usage_ranks(self) -> list[list[list[float]]]:
        result = [
            [[0.0] * self.width for _ in range(self.case.runtime.parallel.pp)]
            for _ in range(self.case.runtime.parallel.dp)
        ]
        self._accumulate_owner_map(result, self.staging_owner_ranks, self._cohort_staging_ranks)
        return result

    def _cohort_logical_maps(self) -> tuple[_CohortOwners, _CohortOwners, _CohortHolds]:
        return self._cohort_logical_owner_ranks, self._cohort_logical_staging_ranks, self._cohort_hold_snapshots

    def _union_cohort_maps(
        self,
        base_map: Mapping[int, tuple[tuple[float, ...], ...]],
        extra_maps: Sequence[Mapping[int, tuple[tuple[float, ...], ...]]],
    ) -> dict[int, tuple[tuple[float, ...], ...]]:
        """Element-wise max across all peer replicas, stages, and local ranks."""
        p = self.case.runtime.parallel
        merged: dict[int, list[list[float]]] = {}
        for mapping in (base_map, *extra_maps):
            for peer_rep, rows in mapping.items():
                dst = merged.get(peer_rep)
                if dst is None:
                    dst = [[0.0] * self.width for _ in range(p.pp)]
                    merged[peer_rep] = dst
                for st, row in enumerate(rows):
                    for rk, val in enumerate(row):
                        fv = float(val)
                        if fv > dst[st][rk]:
                            dst[st][rk] = fv
        return {rep: tuple(tuple(row) for row in rows) for rep, rows in merged.items()}

    def _freed_total_bytes(self, before_hbm: _HbmUsage, before_host: _HostUsage, after_hbm: _HbmUsage, after_host: _HostUsage) -> float:
        """Sum positive per-die HBM and per-replica host byte reductions across all replicas."""
        p = self.case.runtime.parallel
        freed = 0.0
        for rep in range(p.dp):
            freed += max(0.0, float(before_host[rep]) - float(after_host[rep]))
            for st in range(p.pp):
                for rk in range(self.width):
                    freed += max(0.0, float(before_hbm[rep][st][rk]) - float(after_hbm[rep][st][rk]))
        return freed

    def _resident_admission(
        self, replica: int, request: str, tokens: int,
        *, query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode",
    ) -> _Admission:
        if not self._is_cross_dp_dcp_cohort_active():
            return super()._resident_admission(
                replica, request, tokens,
                query_tokens=query_tokens, proposal_tokens=proposal_tokens,
                phase=phase,
            )
        key = (replica, request)
        eff_q = self._resolve_request_query_tokens(
            key, query_tokens=query_tokens, proposal_tokens=proposal_tokens,
        )
        p = self.case.runtime.parallel
        if p.pp > 1:
            dp_width = max(1, int(p.dcp_dp_width or 1))
            cohort_start = (int(replica) // dp_width) * dp_width
            cohort_end = min(int(p.dp), cohort_start + dp_width)
            res_map: dict[int, tuple[tuple[float, ...], ...]] = {}
            stg_map: dict[int, tuple[tuple[float, ...], ...]] = {}
            for peer_rep in range(cohort_start, cohort_end):
                peer_res = [[0.0] * self.width for _ in range(p.pp)]
                peer_stg = [[0.0] * self.width for _ in range(p.pp)]
                for rk in range(self.width):
                    cohort_rk = ((peer_rep - cohort_start) * p.pp) * self.width + rk
                    if peer_rep == int(replica):
                        gross = self._rank_cache_bytes(
                            tokens, padded=True, rank=cohort_rk,
                            query_tokens=eff_q, phase=phase,
                        )
                    else:
                        gross = self._dp_cohort_extra_by_stage(
                            tokens, padded=True, rank=cohort_rk,
                            query_tokens=eff_q, phase=phase, peer_count_override=1,
                        )
                    layer_max = (
                        self._rank_max_layer_cache_bytes(
                            tokens, cohort_rk, query_tokens=eff_q, phase=phase,
                        )
                        if self.kvc_hbm_ratio < 1.0 else (0.0,) * p.pp
                    )
                    for st in range(p.pp):
                        if self.kvc_hbm_ratio == 1.0:
                            peer_res[st][rk] = float(gross[st])
                        else:
                            peer_res[st][rk] = float(gross[st]) * self.kvc_hbm_ratio
                            peer_stg[st][rk] = float(layer_max[st]) * (1.0 - self.kvc_hbm_ratio)
                res_map[peer_rep] = tuple(tuple(row) for row in peer_res)
                stg_map[peer_rep] = tuple(tuple(row) for row in peer_stg)
        else:
            _ra, _sa, res_map, stg_map = self._kv_residency_cohort(
                replica, tokens, query_tokens=eff_q, phase=phase,
            )
        logical_res_map = dict(res_map)
        logical_stg_map = dict(stg_map)
        _, _, cohort_holds = self._cohort_logical_maps()
        hold_snaps = cohort_holds.get(key, {})
        if hold_snaps:
            res_map = self._union_cohort_maps(
                logical_res_map, [snap[0] for snap in hold_snaps.values()],
            )
            stg_map = self._union_cohort_maps(
                logical_stg_map, [snap[1] for snap in hold_snaps.values()],
            )
        own_logical_res = logical_res_map[int(replica)]
        own_logical_stg = logical_stg_map[int(replica)]
        demand = tuple(max(row) for row in own_logical_res)
        demand_staging = tuple(max(row) for row in own_logical_stg)
        host_demand = self.host_dram_cache_bytes(tokens, query_tokens=eff_q, phase=phase)
        (physical, host_physical, physical_staging,
         physical_ranks, physical_staging_ranks) = self._physical_union(
            key, demand, host_demand, demand_staging,
            demand_ranks=res_map[int(replica)], staging_ranks=stg_map[int(replica)],
        )
        res_map[int(replica)] = physical_ranks
        stg_map[int(replica)] = physical_staging_ranks
        res_all = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        stg_all = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        for peer_rep, rows in res_map.items():
            res_all[peer_rep] = [list(row) for row in rows]
        for peer_rep, rows in stg_map.items():
            stg_all[peer_rep] = [list(row) for row in rows]
        host_request = [0.0] * p.dp
        host_request[replica] = float(host_physical)
        hbm, host = self._state_usage(
            exclude_request=key, request_usage=res_all,
            staging_usage=stg_all, host_request=host_request,
        )
        resolved_q = self._effective_cache_query_tokens(eff_q)
        return {
            "demand": demand, "physical": physical,
            "physical_ranks": physical_ranks,
            "demand_ranks": own_logical_res,
            "demand_staging": demand_staging,
            "demand_staging_ranks": own_logical_stg,
            "physical_staging": physical_staging,
            "physical_staging_ranks": physical_staging_ranks,
            "cohort_owner_ranks": res_map,
            "cohort_staging_ranks": stg_map,
            "cohort_logical_owner_ranks": logical_res_map,
            "cohort_logical_staging_ranks": logical_stg_map,
            "host_demand": float(host_demand),
            "host_physical": float(host_physical),
            "query_tokens": int(resolved_q),
            "candidate_hbm": hbm, "candidate_host": host,
            "ok": self._usage_budget_ok(hbm, host),
        }

    def resize(
        self, replica: int, request: str, tokens: int,
        *, query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode", valid_tokens: int | None = None,
    ) -> bool:
        if not self._is_cross_dp_dcp_cohort_active():
            return super().resize(
                replica, request, tokens,
                query_tokens=query_tokens, proposal_tokens=proposal_tokens,
                phase=phase, valid_tokens=valid_tokens,
            )
        key = (replica, request)
        candidate = self._resident_admission(
            replica, request, tokens,
            query_tokens=query_tokens, proposal_tokens=proposal_tokens,
            phase=phase,
        )
        if not candidate["ok"]:
            return False
        changed = (
            self.owners.get(key) != candidate["physical"]
            or self.owner_ranks.get(key) != candidate["physical_ranks"]
            or self._cohort_owner_ranks.get(key) != candidate["cohort_owner_ranks"]
            or self.logical_owners.get(key) != candidate["demand"]
            or self.host_dram_owners.get(key) != candidate["host_physical"]
            or self.staging_owners.get(key) != candidate["physical_staging"]
            or self.request_query_tokens.get(key) != candidate["query_tokens"]
        )
        log_res, log_stg, _ = self._cohort_logical_maps()
        log_res[key] = candidate["cohort_logical_owner_ranks"]
        log_stg[key] = candidate["cohort_logical_staging_ranks"]
        self._cohort_owner_ranks[key] = candidate["cohort_owner_ranks"]
        self._cohort_staging_ranks[key] = candidate["cohort_staging_ranks"]
        self._set_physical(
            replica, key, candidate["physical"], candidate["host_physical"],
            candidate["physical_staging"],
            physical_ranks=candidate["physical_ranks"],
            staging_ranks=candidate["physical_staging_ranks"],
        )
        self.logical_owners[key] = candidate["demand"]
        self.logical_owner_ranks[key] = candidate["demand_ranks"]
        self.logical_host_owners[key] = candidate["host_demand"]
        self.logical_staging_owners[key] = candidate["demand_staging"]
        self.logical_staging_rank[key] = candidate["demand_staging_ranks"]
        eff_valid = int(tokens) if valid_tokens is None else max(0, min(int(tokens), int(valid_tokens)))
        self.request_tokens[key] = int(tokens)
        self.request_valid_tokens[key] = eff_valid
        self.request_phases[key] = str(phase or "decode")
        self.request_query_tokens[key] = int(candidate["query_tokens"])
        self.request_versions[key] = self.request_versions.get(key, 0) + 1
        if changed:
            self.budget_version += 1
        return True

    def hold_for_async_consumer(
        self, replica: int, request: str, consumer: str, *,
        storage: str | None = None, ranges: _RangesInput | None = None, generation: int | None = None,
        event: _HoldEvent | None = None, grant: str | None = None, rank: int | None = None,
    ) -> bool:
        key = (replica, request)
        log_res, log_stg, cohort_holds = self._cohort_logical_maps()
        had_snap = grant is None and consumer in cohort_holds.get(key, {})
        ok = super().hold_for_async_consumer(
            replica, request, consumer, storage=storage, ranges=ranges,
            generation=generation, event=event, grant=grant, rank=rank,
        )
        if ok and grant is None and not had_snap and key in self._cohort_owner_ranks:
            snap_res = dict(log_res.get(key, self._cohort_owner_ranks[key]))
            snap_stg = dict(log_stg.get(key, self._cohort_staging_ranks.get(key, {})))
            cohort_holds.setdefault(key, {})[consumer] = (snap_res, snap_stg)
        return ok

    def release(self, replica: int, request: str) -> None:
        key = (replica, request)
        log_res, log_stg, cohort_holds = self._cohort_logical_maps()
        if key in self._cohort_owner_ranks and self.async_consumer_holds.get(key):
            p = self.case.runtime.parallel
            zeros = tuple((0.0,) * self.width for _ in range(p.pp))
            log_res[key] = {rep: zeros for rep in self._cohort_owner_ranks[key]}
            log_stg[key] = {rep: zeros for rep in self._cohort_staging_ranks.get(key, self._cohort_owner_ranks[key])}
            snaps = cohort_holds.get(key, {})
            if snaps:
                self._cohort_owner_ranks[key] = self._union_cohort_maps(
                    log_res[key], [s[0] for s in snaps.values()],
                )
                self._cohort_staging_ranks[key] = self._union_cohort_maps(
                    log_stg[key], [s[1] for s in snaps.values()],
                )
        super().release(replica, request)

    def _free_request(self, replica: int, request: str) -> None:
        key = (replica, request)
        before_hbm, before_host = self._state_usage()
        sizes = self.owners.get(key, (0.0,) * len(self.weights))
        events_before = len(self.release_events)
        log_res, log_stg, cohort_holds = self._cohort_logical_maps()
        self._cohort_owner_ranks.pop(key, None)
        self._cohort_staging_ranks.pop(key, None)
        log_res.pop(key, None)
        log_stg.pop(key, None)
        cohort_holds.pop(key, None)
        super()._free_request(replica, request)
        after_hbm, after_host = self._state_usage()
        freed_all = self._freed_total_bytes(before_hbm, before_host, after_hbm, after_host)
        if len(self.release_events) > events_before:
            self.release_events[-1]["released_bytes"] = freed_all
        elif freed_all > 0.0:
            self.budget_version += 1
            self.release_events.append({
                "kind": "request", "replica": replica, "request": request,
                "stages": sizes, "released_bytes": freed_all,
            })

    def release_async_consumer(
        self, replica: int, request: str, consumer: str, *,
        generation: int | None = None, event: _HoldEvent | None = None, rank: int | None = None,
    ) -> bool:
        key = (replica, request)
        before_hbm, before_host = self._state_usage()
        events_before = len(self.release_events)
        ok = super().release_async_consumer(
            replica, request, consumer, generation=generation, event=event, rank=rank,
        )
        if not ok:
            return False
        log_res, log_stg, cohort_holds = self._cohort_logical_maps()
        snaps = cohort_holds.get(key)
        if snaps is not None:
            snaps.pop(consumer, None)
            if not snaps:
                cohort_holds.pop(key, None)
        if key in self._cohort_owner_ranks:
            rem_snaps = cohort_holds.get(key, {})
            new_res = self._union_cohort_maps(
                log_res.get(key, {}), [s[0] for s in rem_snaps.values()],
            )
            new_stg = self._union_cohort_maps(
                log_stg.get(key, {}), [s[1] for s in rem_snaps.values()],
            )
            self._cohort_owner_ranks[key] = new_res
            self._cohort_staging_ranks[key] = new_stg
            if int(replica) in new_res:
                own_res = new_res[int(replica)]
                own_stg = new_stg.get(int(replica), self.staging_owner_ranks.get(key))
                self.owner_ranks[key] = own_res
                self.owners[key] = tuple(max(row) for row in own_res)
                if own_stg is not None:
                    self.staging_owner_ranks[key] = own_stg
                    self.staging_owners[key] = tuple(max(row) for row in own_stg)
            self._sync_usage()
        after_hbm, after_host = self._state_usage()
        freed_all = self._freed_total_bytes(before_hbm, before_host, after_hbm, after_host)
        if len(self.release_events) > events_before:
            self.release_events[-1]["released_bytes"] = freed_all
        return True

    def _add_typed_domain_usage(
        self,
        backing_ranges: dict[_HbmBackingKey, list[tuple[float, float]]],
        host_ranges: dict[_HostBackingKey, list[tuple[float, float]]],
        hbm: list[list[list[float]]],
        host: list[float],
        *,
        skip_reclaimable: bool = False,
    ) -> None:
        """Fold live non-mirrored ``self.ledger_domain`` grants & reader pins into usage."""
        if self.ledger_domain is None:
            return
        mirrored_allocs, mirrored_readers = self._mirrored_typed_keys()
        backing_storage: dict[BackingKey, str] = {}
        for grant in self.ledger_domain.grants.values():
            if grant.released or grant.key in mirrored_allocs:
                continue
            if skip_reclaimable and (grant.deferred or grant.last_use.present):
                continue
            parsed = self._parse_ledger_pool(grant.pool)
            if parsed is None:
                continue
            tier_kind, rep, st, rk = parsed
            if not grant.backing.present:
                if grant.acquire:
                    if tier_kind == "host":
                        host[rep] += float(grant.amount)
                    else:
                        hbm[rep][st][rk] += float(grant.amount)
                continue
            storage_str = str(grant.storage or "")
            backing_storage.setdefault(grant.backing.value, storage_str)
            if grant.acquire and grant.ranges:
                pairs = [(float(lo), float(hi)) for lo, hi in grant.ranges]
                gen = _hashable_generation(grant.backing.value.generation)
                if tier_kind == "host":
                    host_ranges.setdefault(
                        (rep, 0, st, storage_str, str(grant.backing.value.storage_id), gen), []
                    ).extend(pairs)
                else:
                    backing_ranges.setdefault(
                        (rep, rk, st, storage_str, tier_kind, str(grant.backing.value.storage_id), gen), []
                    ).extend(pairs)
        for backing_rec in self.ledger_domain.backings.values():
            parsed = self._parse_ledger_pool(backing_rec.pool)
            if parsed is None:
                continue
            tier_kind, rep, st, rk = parsed
            storage_str = backing_storage.get(backing_rec.key, "")
            gen = _hashable_generation(backing_rec.key.generation)
            for reader_key, r_ranges in backing_rec.reader_pins.items():
                if reader_key in mirrored_readers or not r_ranges:
                    continue
                if skip_reclaimable:
                    continue
                pairs = [(float(lo), float(hi)) for lo, hi in r_ranges]
                if tier_kind == "host":
                    host_ranges.setdefault(
                        (rep, 0, st, storage_str, str(backing_rec.key.storage_id), gen), []
                    ).extend(pairs)
                else:
                    backing_ranges.setdefault(
                        (rep, rk, st, storage_str, tier_kind, str(backing_rec.key.storage_id), gen), []
                    ).extend(pairs)

    def _candidate_only_usage(self, extra_holders: Sequence[_HolderRefs]) -> tuple[_HbmUsage, _HostUsage]:
        """Evaluate HBM/host usage of ONLY ``extra_holders`` (all live holders released)."""
        p = self.case.runtime.parallel
        hbm = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        host = [0.0] * p.dp
        backing_ranges: dict[_HbmBackingKey, list[tuple[float, float]]] = {}
        host_ranges: dict[_HostBackingKey, list[tuple[float, float]]] = {}
        for holder, refs in extra_holders:
            replica = holder[0]
            for ref in refs:
                if ref.tier == "host":
                    if ref.host_ranges:
                        host_ranges.setdefault((
                            replica, ref.rank, ref.stage, ref.storage,
                            ref.physical_key, ref.generation), []).extend(ref.host_ranges)
                    continue
                if ref.tier not in {"hbm", ""}:
                    continue
                backing_ranges.setdefault((
                    replica, ref.rank, ref.stage, ref.storage, ref.tier,
                    ref.physical_key, ref.generation), []).extend(ref.ranges)
                if ref.host_ranges:
                    host_ranges.setdefault((
                        replica, ref.rank, ref.stage, ref.storage,
                        ref.physical_key, ref.generation), []).extend(ref.host_ranges)
        for (replica, rank, stage, _storage, _tier, _key, _generation), ranges in backing_ranges.items():
            hbm[replica][stage][rank] += _union_bytes(ranges)
        for (replica, _rank, _stage, _storage, _key, _generation), ranges in host_ranges.items():
            host[replica] += _union_bytes(ranges)
        self._add_bounce_usage(hbm, host)
        return hbm, host

    def _freed_replica_hbm(self, replica: int, before_hbm: _HbmUsage, after_hbm: _HbmUsage) -> float:
        """Sum positive per-(stage, rank) physical HBM byte reductions on ``replica``."""
        p = self.case.runtime.parallel
        freed = 0.0
        for st in range(p.pp):
            for rk in range(self.width):
                freed += max(0.0, float(before_hbm[replica][st][rk]) - float(after_hbm[replica][st][rk]))
        return freed

    def _state_usage(
        self, *, extra_holders: Iterable[_HolderRefs] = (), drop_holders: Iterable[_HolderKey] = (), exclude_request: tuple[int, str] | None = None,
        request_usage: _HbmUsage | None = None, staging_usage: _HbmUsage | None = None, host_request: _HostUsage | None = None,
        include_typed_domain: bool = True, include_bounce: bool = True,
    ) -> tuple[_HbmUsage, _HostUsage]:
        """Candidate HBM/host usage without mutating any ledger state."""
        p = self.case.runtime.parallel
        hbm = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        host = [0.0] * p.dp
        holders = dict(self._refs)
        for holder in drop_holders:
            holders.pop(holder, None)
        for holder, refs in extra_holders:
            holders[holder] = tuple(refs)
        backing_ranges: dict[_HbmBackingKey, list[tuple[float, float]]] = {}
        host_ranges: dict[_HostBackingKey, list[tuple[float, float]]] = {}
        for holder, refs in holders.items():
            replica = holder[0]
            for ref in refs:
                if ref.tier == "host":
                    if ref.host_ranges:
                        host_ranges.setdefault((
                            replica, ref.rank, ref.stage, ref.storage,
                            ref.physical_key, ref.generation), []).extend(
                                ref.host_ranges)
                    continue
                if ref.tier not in {"hbm", ""}:
                    # On-chip/L2/SSD pools are owned by their real allocator;
                    # this ledger only budgets attached HBM and host DRAM.
                    continue
                backing_ranges.setdefault((
                    replica, ref.rank, ref.stage, ref.storage, ref.tier,
                    ref.physical_key, ref.generation), []).extend(ref.ranges)
                if ref.host_ranges:
                    host_ranges.setdefault((
                        replica, ref.rank, ref.stage, ref.storage,
                        ref.physical_key, ref.generation), []).extend(
                            ref.host_ranges)
        if include_typed_domain:
            self._add_typed_domain_usage(backing_ranges, host_ranges, hbm, host)
        for (replica, rank, stage, _storage, _tier, _key, _generation), ranges in \
                backing_ranges.items():
            hbm[replica][stage][rank] += _union_bytes(ranges)
        self._accumulate_owner_map(
            hbm, self.owner_ranks, self._cohort_owner_ranks, exclude_request=exclude_request,
        )
        self._accumulate_owner_map(
            hbm, self.staging_owner_ranks, self._cohort_staging_ranks, exclude_request=exclude_request,
        )
        if request_usage is not None:
            for replica, stages in enumerate(request_usage):
                for stage, row in enumerate(stages):
                    for rank, value in enumerate(row):
                        hbm[replica][stage][rank] += float(value)
        if staging_usage is not None:
            for replica, stages in enumerate(staging_usage):
                for stage, row in enumerate(stages):
                    for rank, value in enumerate(row):
                        hbm[replica][stage][rank] += float(value)
        host_payload = [0.0] * p.dp
        for (replica, request), value in self.host_dram_owners.items():
            if (replica, request) == exclude_request:
                continue
            host_payload[replica] += float(value)
        if host_request is not None:
            for replica, value in enumerate(host_request):
                host_payload[replica] += float(value)
        for replica, payload in enumerate(host_payload):
            host[replica] += self._memfabric_host_backing_bytes(payload)
        for (replica, _rank, _stage, _storage, _key, _generation), ranges in \
                host_ranges.items():
            host[replica] += _union_bytes(ranges)
        if include_bounce:
            self._add_bounce_usage(hbm, host)
        return hbm, host

    def _add_bounce_usage(self, hbm: list[list[list[float]]], host: list[float]) -> None:
        for location, peak in self._bounce_peaks.items():
            if location.pool == HBM:
                hbm[location.replica][location.stage][location.rank] += peak
            elif location.pool == HOST_DRAM:
                host[location.replica] += peak

    def _additional_pool_shortfalls(
        self, extra_holders: Sequence[_HolderRefs],
    ) -> dict[_StoragePoolLocation, float]:
        usage = self._additional_pool_usage(extra_holders)
        return {
            location: amount + self._bounce_peaks.get(location, 0) - self._pool_capacity[location]
            for location, amount in usage.items()
            if amount + self._bounce_peaks.get(location, 0) > self._pool_capacity[location]
        }

    def _usage_budget_ok(self, hbm: _HbmUsage, host: _HostUsage) -> bool:
        for replica in range(self.case.runtime.parallel.dp):
            for stage, row in enumerate(hbm[replica]):
                capacities = self.rank_capacity[replica][stage]
                for rank, used in enumerate(row):
                    cap = capacities[rank]
                    if used > cap + max(1e-9, abs(cap) * 1e-12):
                        return False
            cap = self.host_dram_capacity[replica]
            if host[replica] > cap + max(1e-9, abs(cap) * 1e-12):
                return False
        return True

    def _ref_category_usage(self) -> tuple[_HbmUsage, _HbmUsage, _HbmUsage, _HbmUsage]:
        p = self.case.runtime.parallel
        selected = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        shared = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        granted = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        readers = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        backings: dict[_HbmBackingKey, _ClassifiedBacking] = {}
        for holder, refs in self._refs.items():
            kind = holder[1]
            if kind == "grant_reader":
                category = "reader"
            elif kind == "selected":
                category = "selected"
            elif kind == "shared":
                category = "shared"
            elif kind == "grant":
                category = "grant"
            else:
                category = kind
            for ref in refs:
                if ref.tier not in {"hbm", ""} or not ref.ranges:
                    continue
                key = (holder[0], ref.rank, ref.stage, ref.storage,
                       ref.tier, ref.physical_key, ref.generation)
                entry = backings.setdefault(key, {"ranges": [], "kinds": set()})
                entry["ranges"].extend(ref.ranges)
                entry["kinds"].add(category)
        if self.ledger_domain is not None:
            mirrored_allocs, mirrored_readers = self._mirrored_typed_keys()
            backing_storage: dict[BackingKey, str] = {}
            for grant in self.ledger_domain.grants.values():
                if grant.released or grant.key in mirrored_allocs:
                    continue
                parsed = self._parse_ledger_pool(grant.pool)
                if parsed is None or parsed[0] != "hbm":
                    continue
                _tk, rep, st, rk = parsed
                if not grant.backing.present:
                    if grant.acquire:
                        granted[rep][st][rk] += float(grant.amount)
                    continue
                storage_str = str(grant.storage or "")
                backing_storage.setdefault(grant.backing.value, storage_str)
                if grant.acquire and grant.ranges:
                    key = (rep, rk, st, storage_str, "hbm",
                           str(grant.backing.value.storage_id),
                           _hashable_generation(grant.backing.value.generation))
                    entry = backings.setdefault(key, {"ranges": [], "kinds": set()})
                    entry["ranges"].extend((float(lo), float(hi)) for lo, hi in grant.ranges)
                    entry["kinds"].add("grant")
            for backing_rec in self.ledger_domain.backings.values():
                parsed = self._parse_ledger_pool(backing_rec.pool)
                if parsed is None or parsed[0] != "hbm":
                    continue
                _tk, rep, st, rk = parsed
                storage_str = backing_storage.get(backing_rec.key, "")
                gen = _hashable_generation(backing_rec.key.generation)
                for reader_key, r_ranges in backing_rec.reader_pins.items():
                    if reader_key in mirrored_readers or not r_ranges:
                        continue
                    key = (rep, rk, st, storage_str, "hbm",
                           str(backing_rec.key.storage_id), gen)
                    entry = backings.setdefault(key, {"ranges": [], "kinds": set()})
                    entry["ranges"].extend((float(lo), float(hi)) for lo, hi in r_ranges)
                    entry["kinds"].add("reader")
        for (replica, rank, stage, _storage, _tier, _key, _generation), entry in \
                backings.items():
            value = _union_bytes(entry["ranges"])
            kinds = entry["kinds"]
            if "selected" in kinds:
                selected[replica][stage][rank] += value
            elif "shared" in kinds:
                shared[replica][stage][rank] += value
            elif "grant" in kinds:
                granted[replica][stage][rank] += value
            elif "reader" in kinds:
                readers[replica][stage][rank] += value
        return selected, shared, granted, readers

    def _sync_usage(self) -> None:
        """Recompute committed counters and peaks from the current holders."""
        p = self.case.runtime.parallel
        hbm, host = self._state_usage()
        request = self._request_usage_ranks()
        staging = self._staging_usage_ranks()
        selected, shared, granted, readers = self._ref_category_usage()
        self.selected_rank = selected
        self.shared_rank = shared
        self.granted_rank = granted
        self.reader_rank = readers
        self.live_rank = request
        self.staging_rank = staging
        for replica in range(p.dp):
            self.live[replica] = [max(row) for row in request[replica]]
            self.staging_live[replica] = float(sum(
                max(row) for row in staging[replica]))
            self.host_dram_live[replica] = float(host[replica])
            self.host_dram_peak[replica] = max(
                self.host_dram_peak[replica], self.host_dram_live[replica])
            for stage in range(p.pp):
                stage_hbm = hbm[replica][stage]
                stage_req = request[replica][stage]
                stage_stg = staging[replica][stage]
                for rank_idx, die_used in enumerate(stage_hbm):
                    self.peak_rank[replica][stage][rank_idx] = max(
                        self.peak_rank[replica][stage][rank_idx], float(die_used),
                    )
                total = max(stage_hbm, default=0.0)
                resident = max(stage_req, default=0.0)
                stage_staging = max(stage_stg, default=0.0)
                # True simultaneous per-die peak: NEVER sum resident and staging
                # maxima that occurred on different physical ranks.
                simultaneous_req_stage = max(
                    (float(r) + float(s) for r, s in zip(stage_req, stage_stg, strict=True)),
                    default=0.0,
                )
                self.peak_combined[replica][stage] = max(
                    self.peak_combined[replica][stage], total)
                self.peak[replica][stage] = max(
                    self.peak[replica][stage], simultaneous_req_stage)
                self.peak_kv_resident[replica][stage] = max(
                    self.peak_kv_resident[replica][stage], resident)
                self.peak_kv_staging[replica][stage] = max(
                    self.peak_kv_staging[replica][stage], stage_staging)
                self.selected_reserved[replica][stage] = max(
                    selected[replica][stage])
                self.shared_reserved[replica][stage] = max(
                    shared[replica][stage])
                self.granted[replica][stage] = max(granted[replica][stage])
        self._rebuild_grant_backings()
        self._sync_domain_occupancy()

    def _rebuild_grant_backings(self) -> None:
        backings: dict[_GrantBackingKey, _GrantBacking] = {}
        for (replica, name), _record in self._grant_records.items():
            binding = self._grant_bindings[(replica, name)]
            key = (replica, binding["storage"], binding["tier"],
                   binding["physical_key"], binding["rank"])
            row = backings.setdefault(key, {
                "stages": [0.0] * self.case.runtime.parallel.pp,
                "host": 0.0, "names": [],
            })
            for stage, value in enumerate(self.grants.get((replica, name),
                                                          ())):
                row["stages"][stage] = max(row["stages"][stage], float(value))
            row["host"] = max(row["host"], float(
                self.grant_hosts.get((replica, name), 0.0)))
            row["names"].append(name)
        self.grant_backings = backings
        self.granted_host = [0.0] * self.case.runtime.parallel.dp
        for key, row in backings.items():
            self.granted_host[key[0]] += float(row["host"])

    def occupied_bytes(self, replica: int, stage: int, *, rank: int | None = None) -> float:
        """Committed HBM bytes (excluding fixed weights/reserve/workspace)."""
        hbm, _host = self._state_usage()
        if rank is None:
            return float(max(hbm[replica][stage]))
        return float(hbm[replica][stage][self._account_rank(rank)])

    def host_occupied_bytes(self, replica: int) -> float:
        _hbm, host = self._state_usage()
        return float(host[replica])

    def physical_usage(self, replica: int) -> _PhysicalUsage:
        """Explain committed per-rank usage from the same candidate ledger."""
        hbm, host = self._state_usage()
        return {
            "replica": replica,
            "hbm_bytes_per_stage_rank": hbm[replica],
            "host_bytes": host[replica],
            "rank_capacity_bytes_per_stage_rank": self.rank_capacity[replica],
            "budget_version": self.budget_version,
        }

    def _replica_occupied(self, replica: int) -> float:
        hbm, _host = self._state_usage()
        return float(sum(max(row) for row in hbm[replica]))

    # ------------------------------------------------------------------
    # Prepared weights, authoritative per-die receipt & HBM headroom
    # ------------------------------------------------------------------
    def _stage_prepared_weight_totals(
        self,
        specs: Sequence[PreparedWeightSpec],
    ) -> tuple[list[int], list[int], list[list[ResidentGrantEntry]]]:
        """Project ``PreparedWeightSpec`` allocations onto PP stages, billing aliases once."""
        p = self.case.runtime.parallel
        pp = max(1, int(p.pp))
        persistent = [0] * pp
        load_peak = [0] * pp
        per_stage_grants: list[list[ResidentGrantEntry]] = [[] for _ in range(pp)]
        seen_backings: dict[tuple[int, str], int] = {}
        for spec in specs:
            if not isinstance(spec, PreparedWeightSpec):
                raise ValueError("memory_prepared_weight_spec_invalid")
            raw_bytes = (
                exact_element_bytes(math.prod(spec.local_shape), spec.dtype)
                if spec.local_shape else 0
            ) + int(spec.extra_metadata_bytes)
            target_stages: list[int] = []
            if spec.layer_indices:
                for layer_idx in spec.layer_indices:
                    st = (
                        self.layer_stage[layer_idx]
                        if 0 <= layer_idx < len(self.layer_stage) else pp - 1
                    )
                    target_stages.append(st)
            else:
                target_stages.append(pp - 1 if spec.scope == "draft" else 0)
            for idx, st in enumerate(target_stages):
                backing = spec.alias_of or f"{spec.allocation_id}:s{st}:i{idx}"
                if spec.alias_of:
                    billed = 0
                else:
                    key = (st, backing)
                    prev = seen_backings.get(key, 0)
                    billed = max(0, raw_bytes - prev)
                    if raw_bytes > prev:
                        seen_backings[key] = raw_bytes
                if spec.lifetime == "load_peak_only":
                    load_peak[st] += billed
                    billed_steady = 0
                else:
                    persistent[st] += billed
                    billed_steady = billed
                per_stage_grants[st].append(ResidentGrantEntry(
                    grant_id=f"prepared:{spec.allocation_id}:s{st}:i{idx}",
                    category="prepared_weights",
                    physical_backing_id=backing,
                    alias_of=spec.alias_of,
                    generation=0,
                    tier="hbm",
                    checkpoint_bytes=0,
                    runtime_bytes=raw_bytes,
                    allocated_bytes=raw_bytes,
                    valid_bytes=raw_bytes,
                    lifetime=spec.lifetime,
                    billed_once_bytes=billed_steady,
                ))
        return persistent, load_peak, per_stage_grants

    def register_prepared_weights(self, specs: Sequence[PreparedWeightSpec]) -> None:
        """Register post-load ``PreparedWeightSpec`` copies on the unified ledger."""
        for spec in specs:
            if not isinstance(spec, PreparedWeightSpec):
                raise ValueError("memory_prepared_weight_spec_invalid")
            self._prepared_weights[spec.allocation_id] = spec
        persistent, load_peak, _ = self._stage_prepared_weight_totals(
            tuple(self._prepared_weights.values()),
        )
        self._prepared_persistent_by_stage = [float(v) for v in persistent]
        self._prepared_load_peak_by_stage = [float(v) for v in load_peak]
        p = self.case.runtime.parallel
        for replica in range(p.dp):
            for stage in range(p.pp):
                for rank in range(self.width):
                    self.rank_capacity[replica][stage][rank] = (
                        self._base_rank_capacity[replica][stage][rank]
                        - self._prepared_persistent_by_stage[stage]
                    )
            self.capacity[replica] = [
                min(row) for row in self.rank_capacity[replica]
            ]
        self._sync_domain_occupancy()
        self.budget_version += 1

    @staticmethod
    def _describe_release_event(event: _GrantEvent | _HoldBindingValue) -> str:
        if event is None:
            return ""
        if isinstance(event, str):
            return event.strip()
        if not isinstance(event, (Event, LocalBoundaryToken)):
            return repr(event)
        return f"event:{event.sequence}"

    def _collect_reclaimable_holders_and_events(self) -> tuple[set[_HolderKey], _DieEvents]:
        """Identify live holders backed by explicit release events/boundaries."""
        p = self.case.runtime.parallel
        drop_holders: set[_HolderKey] = set()
        events_by_die: _DieEvents = [
            [[set() for _ in range(self.width)] for _ in range(p.pp)]
            for _ in range(p.dp)
        ]

        def _add_ev(rep: int, st: int, rk: int, label: str) -> None:
            if label and 0 <= rep < p.dp and 0 <= st < p.pp and 0 <= rk < self.width:
                events_by_die[rep][st][rk].add(label)

        for (rep, name), binding in self._grant_bindings.items():
            ev_desc = self._describe_release_event(binding.get("event"))
            if not ev_desc:
                continue
            holder: _HolderKey = (rep, "grant", name)
            drop_holders.add(holder)
            for ref in self._refs.get(holder, ()):
                if ref.tier in {"hbm", ""} and ref.ranges:
                    _add_ev(rep, ref.stage, ref.rank, f"grant:{name}:{ev_desc}")
        for (rep, grant_name), readers in self._grant_readers.items():
            for consumer, snap in readers.items():
                ev_desc = self._describe_release_event(snap.get("event"))
                if not ev_desc:
                    continue
                holder = self._grant_reader_holder(rep, grant_name, consumer)
                drop_holders.add(holder)
                for ref in self._refs.get(holder, ()):
                    if ref.tier in {"hbm", ""} and ref.ranges:
                        _add_ev(rep, ref.stage, ref.rank, f"grant_reader:{grant_name}:{consumer}:{ev_desc}")
        for (rep, st, name), effect in self.effect_bindings.items():
            ev_desc = self._describe_release_event(effect.get("event"))
            if not ev_desc:
                continue
            holder = (rep, "selected", st, name)
            drop_holders.add(holder)
            for ref in self._refs.get(holder, ()):
                if ref.tier in {"hbm", ""} and ref.ranges:
                    _add_ev(rep, ref.stage, ref.rank, f"selected:{name}:{ev_desc}")
        if self.ledger_domain is not None:
            mirrored_allocs, _mirrored_readers = self._mirrored_typed_keys()
            for grant in self.ledger_domain.grants.values():
                if grant.released or grant.key in mirrored_allocs:
                    continue
                if not (grant.deferred or grant.last_use.present):
                    continue
                parsed = self._parse_ledger_pool(grant.pool)
                if parsed is None or parsed[0] != "hbm":
                    continue
                _tk, rep, st, rk = parsed
                ev_label = (
                    f"typed_grant:{grant.key.symbol}:{grant.last_use.value}"
                    if grant.last_use.present else f"typed_grant:{grant.key.symbol}:deferred"
                )
                _add_ev(rep, st, rk, ev_label)
        return drop_holders, events_by_die

    @staticmethod
    def _record_nonzero_rank_events(
        events_by_die: _DieEvents, replica: int, rows: Sequence[Sequence[float]], labels: Sequence[str],
    ) -> None:
        for st, row in enumerate(rows):
            for rk, val in enumerate(row):
                if float(val) > 0.0:
                    events_by_die[replica][st][rk].update(labels)

    @staticmethod
    def _add_rank_rows(target: _HbmUsage, replica: int, rows: Sequence[Sequence[float]]) -> None:
        for st, row in enumerate(rows):
            for rk, val in enumerate(row):
                target[replica][st][rk] += float(val)

    def _split_request_async_holds(self, key: tuple[int, str]) -> tuple[list[tuple[str, _HoldSnapshot]], tuple[str, ...]]:
        """Split ``async_consumer_holds[key]`` into unbounded vs explicit event-bound holds."""
        _rep, req = key
        holds = self.async_consumer_holds.get(key, {})
        unbounded: list[tuple[str, _HoldSnapshot]] = []
        event_labels: list[str] = []
        for cons, snap in sorted(holds.items()):
            ev_desc = self._describe_release_event(entry_value(snap.binding, "event").value_or(""))
            if ev_desc:
                event_labels.append(f"async_consumer:{req}:{cons}:{ev_desc}")
            else:
                unbounded.append((cons, snap))
        return unbounded, tuple(event_labels)

    def _max_rank_rows(self, rows_list: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
        p = self.case.runtime.parallel
        out = [[0.0] * self.width for _ in range(p.pp)]
        for rows in rows_list:
            for st, row in enumerate(rows):
                for rk, val in enumerate(row):
                    fv = float(val)
                    if fv > out[st][rk]:
                        out[st][rk] = fv
        return out

    def _record_reclaim_diff_events(
        self, events_by_die: _DieEvents, replica: int, phys_rows: Sequence[Sequence[float]], ret_rows: Sequence[Sequence[float]], labels: Sequence[str],
    ) -> None:
        if not labels:
            return
        for st, (p_row, r_row) in enumerate(zip(phys_rows, ret_rows, strict=True)):
            for rk, (pv, rv) in enumerate(zip(p_row, r_row, strict=True)):
                if float(pv) > float(rv) + 1e-9:
                    events_by_die[replica][st][rk].update(labels)

    def _fold_single_request_retention(
        self, key: tuple[int, str], phys_rows: _RankRows, retained_hbm: _HbmUsage, events_by_die: _DieEvents,
    ) -> None:
        """Retain logical + eventless hold ranges for one request and collect bound events."""
        rep, req = key
        p = self.case.runtime.parallel
        zeros = tuple((0.0,) * self.width for _ in range(p.pp))
        cohort_map = self._cohort_owner_ranks.get(key)
        stg_cohort = self._cohort_staging_ranks.get(key)
        log_res_all, log_stg_all, cohort_holds = self._cohort_logical_maps()
        unbounded, ev_labels = self._split_request_async_holds(key)
        if key in self.delayed_owners:
            rem, _sizes = self.delayed_owners[key]
            labels = (f"delayed_release:{req}:steps={int(rem)}",) + ev_labels
            if not unbounded:
                if cohort_map is not None:
                    for peer_rep, peer_rows in cohort_map.items():
                        self._record_nonzero_rank_events(events_by_die, peer_rep, peer_rows, labels)
                else:
                    self._record_nonzero_rank_events(events_by_die, rep, phys_rows, labels)
                return
        else:
            labels = ev_labels
        retired = key in self.retired_requests or key in self.delayed_owners
        if cohort_map is not None:
            base_res = {r: zeros for r in cohort_map} if retired else log_res_all.get(key, cohort_map)
            base_stg = (
                {r: zeros for r in (stg_cohort or cohort_map)}
                if retired else log_stg_all.get(key, stg_cohort or {})
            )
            snaps = cohort_holds.get(key, {})
            unb_res = [snaps[c][0] for c, _ in unbounded if c in snaps]
            unb_stg = [snaps[c][1] for c, _ in unbounded if c in snaps]
            ret_res = self._union_cohort_maps(base_res, unb_res)
            ret_stg = self._union_cohort_maps(base_stg, unb_stg)
            for peer_rep, peer_rows in cohort_map.items():
                r_rows = ret_res.get(peer_rep, zeros)
                s_rows = ret_stg.get(peer_rep, zeros)
                self._add_rank_rows(retained_hbm, peer_rep, r_rows)
                self._add_rank_rows(retained_hbm, peer_rep, s_rows)
                p_stg = stg_cohort.get(peer_rep, zeros) if stg_cohort is not None else zeros
                phys_sum = [[float(a) + float(b) for a, b in zip(pr, ps, strict=True)] for pr, ps in zip(peer_rows, p_stg, strict=True)]
                ret_sum = [[float(a) + float(b) for a, b in zip(rr, rs, strict=True)] for rr, rs in zip(r_rows, s_rows, strict=True)]
                self._record_reclaim_diff_events(events_by_die, peer_rep, phys_sum, ret_sum, labels)
            return
        base_r = zeros if retired else self.logical_owner_ranks.get(key, phys_rows)
        stg_rows = self.staging_owner_ranks.get(key, zeros)
        base_s = zeros if retired else self.logical_staging_rank.get(key, stg_rows)
        unb_r = [snap.rank_stages or self._replicate_ranks(snap.stages) for _, snap in unbounded]
        unb_s = [snap.rank_staging or self._replicate_ranks(snap.staging) for _, snap in unbounded]
        ret_r = self._max_rank_rows((base_r, *unb_r))
        ret_s = self._max_rank_rows((base_s, *unb_s))
        self._add_rank_rows(retained_hbm, rep, ret_r)
        self._add_rank_rows(retained_hbm, rep, ret_s)
        phys_sum = [[float(a) + float(b) for a, b in zip(pr, ps, strict=True)] for pr, ps in zip(phys_rows, stg_rows, strict=True)]
        ret_sum = [[float(a) + float(b) for a, b in zip(rr, rs, strict=True)] for rr, rs in zip(ret_r, ret_s, strict=True)]
        self._record_reclaim_diff_events(events_by_die, rep, phys_sum, ret_sum, labels)

    def _fold_request_reclaimable_retention(self, retained_hbm: _HbmUsage, events_by_die: _DieEvents) -> None:
        """Retain non-reclaimable request demand and record explicit release events."""
        for key, phys_rows in self.owner_ranks.items():
            self._fold_single_request_retention(key, phys_rows, retained_hbm, events_by_die)

    @staticmethod
    def _norm_receipt_gen(value: _GenerationInput) -> Hashable:
        if value is None:
            return 0
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
        return _hashable_generation(value)

    def _collect_non_request_backings(self) -> list[list[list[_DieBackings]]]:
        """Per-die live & retained non-request HBM backing maps and explicit release events."""
        p = self.case.runtime.parallel
        drop_holders, _holder_events = self._collect_reclaimable_holders_and_events()
        per_die: list[list[list[_DieBackings]]] = [
            [
                [
                    {
                        "unbacked_live": 0.0,
                        "unbacked_ret": 0.0,
                        "unbacked_events": set(),
                        "all_ranges": {},
                        "ret_ranges": {},
                        "events": {},
                    }
                    for _ in range(self.width)
                ]
                for _ in range(p.pp)
            ]
            for _ in range(p.dp)
        ]
        holder_ev_label: dict[_HolderKey, str] = {}
        for (rep, name), binding in self._grant_bindings.items():
            ev_desc = self._describe_release_event(binding.get("event"))
            if ev_desc:
                holder_ev_label[(rep, "grant", name)] = f"grant:{name}:{ev_desc}"
        for (rep, grant_name), readers in self._grant_readers.items():
            for consumer, snap in readers.items():
                ev_desc = self._describe_release_event(snap.get("event"))
                if ev_desc:
                    holder_ev_label[self._grant_reader_holder(rep, grant_name, consumer)] = (
                        f"grant_reader:{grant_name}:{consumer}:{ev_desc}"
                    )
        for (rep, st, name), effect in self.effect_bindings.items():
            ev_desc = self._describe_release_event(effect.get("event"))
            if ev_desc:
                holder_ev_label[(rep, "selected", st, name)] = f"selected:{name}:{ev_desc}"

        for holder, refs in self._refs.items():
            rep = holder[0]
            is_drop = holder in drop_holders
            ev_lbl = holder_ev_label.get(holder, "")
            for ref in refs:
                if ref.tier not in {"hbm", ""} or not ref.ranges:
                    continue
                slot = per_die[rep][ref.stage][ref.rank]
                bkey = (
                    str(ref.storage or ""),
                    str(ref.physical_key or ""),
                    self._norm_receipt_gen(ref.generation),
                    str(ref.tier or "hbm").lower() or "hbm",
                )
                slot["all_ranges"].setdefault(bkey, []).extend(ref.ranges)
                if not is_drop:
                    slot["ret_ranges"].setdefault(bkey, []).extend(ref.ranges)
                elif ev_lbl:
                    slot["events"].setdefault(bkey, set()).add(ev_lbl)

        if (domain := self.ledger_domain) is not None:
            self._fold_typed_domain_non_request_backings(domain, per_die)
        return per_die

    def _fold_typed_domain_non_request_backings(self, domain: CapacityDomainState, per_die: list[list[list[_DieBackings]]]) -> None:
        """Fold non-mirrored ``ledger_domain`` grants and reader pins into ``per_die``."""
        mirrored_allocs, mirrored_readers = self._mirrored_typed_keys()
        backing_storage: dict[BackingKey, str] = {}
        for grant in domain.grants.values():
            if grant.released or grant.key in mirrored_allocs:
                continue
            parsed = self._parse_ledger_pool(grant.pool)
            if parsed is None or parsed[0] != "hbm":
                continue
            _tk, rep, st, rk = parsed
            slot = per_die[rep][st][rk]
            is_recl = bool(grant.deferred or grant.last_use.present)
            ev_lbl = (
                f"typed_grant:{grant.key.symbol}:{grant.last_use.value}"
                if grant.last_use.present else f"typed_grant:{grant.key.symbol}:deferred"
            )
            if not grant.backing.present:
                if grant.acquire:
                    slot["unbacked_live"] += float(grant.amount)
                    if not is_recl:
                        slot["unbacked_ret"] += float(grant.amount)
                    else:
                        slot["unbacked_events"].add(ev_lbl)
                continue
            storage_str = str(grant.storage or "")
            backing_storage.setdefault(grant.backing.value, storage_str)
            if grant.acquire and grant.ranges:
                pairs = [(float(lo), float(hi)) for lo, hi in grant.ranges]
                bkey = (storage_str, str(grant.backing.value.storage_id), self._norm_receipt_gen(grant.backing.value.generation), "hbm")
                slot["all_ranges"].setdefault(bkey, []).extend(pairs)
                if not is_recl:
                    slot["ret_ranges"].setdefault(bkey, []).extend(pairs)
                else:
                    slot["events"].setdefault(bkey, set()).add(ev_lbl)
        for backing_rec in domain.backings.values():
            parsed = self._parse_ledger_pool(backing_rec.pool)
            if parsed is None or parsed[0] != "hbm":
                continue
            _tk, rep, st, rk = parsed
            slot = per_die[rep][st][rk]
            storage_str = backing_storage.get(backing_rec.key, "")
            bkey = (storage_str, str(backing_rec.key.storage_id), self._norm_receipt_gen(backing_rec.key.generation), "hbm")
            for reader_key, r_ranges in backing_rec.reader_pins.items():
                if reader_key in mirrored_readers or not r_ranges:
                    continue
                pairs = [(float(lo), float(hi)) for lo, hi in r_ranges]
                slot["all_ranges"].setdefault(bkey, []).extend(pairs)
                slot["events"].setdefault(bkey, set()).add(f"typed_reader:{reader_key}")

    def _request_reclaimable_usage_and_events(self) -> tuple[_DieByteCounts, _SortedDieEvents]:
        """Per-die request-only ``(reclaimable_bytes, sorted_events)`` from active/retired requests."""
        p = self.case.runtime.parallel
        req_live = self._request_usage_ranks()
        stg_live = self._staging_usage_ranks()
        retained_req = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        events_by_die: _DieEvents = [
            [[set() for _ in range(self.width)] for _ in range(p.pp)]
            for _ in range(p.dp)
        ]
        self._fold_request_reclaimable_retention(retained_req, events_by_die)
        reclaimable = [
            [
                [
                    max(0, int(round(
                        float(req_live[rep][st][rk]) + float(stg_live[rep][st][rk])
                        - float(retained_req[rep][st][rk])
                    )))
                    for rk in range(self.width)
                ]
                for st in range(p.pp)
            ]
            for rep in range(p.dp)
        ]
        sorted_events = [
            [
                [
                    tuple(sorted(events_by_die[rep][st][rk])) if reclaimable[rep][st][rk] > 0 else ()
                    for rk in range(self.width)
                ]
                for st in range(p.pp)
            ]
            for rep in range(p.dp)
        ]
        return reclaimable, sorted_events

    def _reclaimable_usage_and_events(self) -> tuple[_DieByteCounts, _SortedDieEvents]:
        """Per-die ``(reclaimable_hbm_bytes, sorted_release_events)`` via exact backing union."""
        p = self.case.runtime.parallel
        req_recl, req_events = self._request_reclaimable_usage_and_events()
        non_req = self._collect_non_request_backings()
        reclaimable = [[[0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        sorted_events: _SortedDieEvents = [[[() for _ in range(self.width)] for _ in range(p.pp)] for _ in range(p.dp)]
        for rep in range(p.dp):
            for st in range(p.pp):
                for rk in range(self.width):
                    slot = non_req[rep][st][rk]
                    nr_live = slot["unbacked_live"] + sum(_union_bytes(r) for r in slot["all_ranges"].values())
                    nr_ret = slot["unbacked_ret"] + sum(_union_bytes(r) for r in slot["ret_ranges"].values())
                    nr_recl = max(0, int(round(nr_live - nr_ret)))
                    total = int(req_recl[rep][st][rk]) + nr_recl
                    reclaimable[rep][st][rk] = total
                    if total <= 0:
                        continue
                    evs = set(req_events[rep][st][rk])
                    if slot["unbacked_live"] > slot["unbacked_ret"] + 1e-9:
                        evs.update(slot["unbacked_events"])
                    for bkey, b_evs in slot["events"].items():
                        if _union_bytes(slot["all_ranges"].get(bkey, ())) > _union_bytes(slot["ret_ranges"].get(bkey, ())) + 1e-9:
                            evs.update(b_evs)
                    sorted_events[rep][st][rk] = tuple(sorted(evs))
        return reclaimable, sorted_events

    def free_hbm_headroom_bytes(
        self,
        replica: int = 0,
        stage: int | None = None,
        rank: int | None = None,
        *,
        mode: str = "historical",
    ) -> int:
        """Authoritative free HBM headroom on the bottleneck (or addressed) die.

        ``mode`` selects the margin basis:
          * ``"historical"`` (default): ``usable - max(current_live, historical_peak)``
          * ``"immediate"``: ``usable - current_live``
          * ``"post_reclaim"``: ``usable - (current_live - reclaimable)``
        """
        if mode not in {"historical", "immediate", "post_reclaim"}:
            raise ValueError(f"memory_headroom_mode_invalid:{mode!r}")
        p = self.case.runtime.parallel
        if not 0 <= int(replica) < p.dp:
            raise ValueError("memory_grant_index_out_of_range")
        hbm, _ = self._state_usage()
        reclaimable = (
            self._reclaimable_usage_and_events()[0]
            if mode == "post_reclaim" else None
        )
        stages = (int(stage),) if stage is not None else tuple(range(p.pp))
        ranks = (self._account_rank(rank),) if rank is not None else tuple(range(self.width))
        headrooms: list[int] = []
        for st in stages:
            if not 0 <= st < p.pp:
                raise ValueError("memory_stage_out_of_range")
            for rk in ranks:
                cap = float(self.rank_capacity[replica][st][rk])
                live = float(hbm[replica][st][rk])
                if mode == "immediate":
                    used = live
                elif mode == "post_reclaim":
                    recl = float(reclaimable[replica][st][rk]) if reclaimable is not None else 0.0
                    used = max(0.0, live - recl)
                else:
                    used = max(
                        live,
                        float(self.peak_rank[replica][st][rk]),
                        self._domain_peak_hbm(replica, st, rk),
                    )
                headrooms.append(int(math.floor(cap - used)))
        return min(headrooms, default=0)

    def _resolve_vision_delta_by_stage(self, vision_accounting: str) -> tuple[list[int], list[int]]:
        """Return the representative placed vision bytes and the requested scope delta."""
        if vision_accounting not in VISION_ACCOUNTING_SCOPES:
            raise ValueError(f"vision_accounting_invalid:{vision_accounting!r}")
        included = self.vision_accounting == "full_checkpoint"
        wanted = vision_accounting == "full_checkpoint"
        vision = [sum(weight.hbm_bytes for weight in stage.allocations if weight.is_vision)
                  for stage in self._placed_stage_weights(None, include_vision=True)]
        return ([value if wanted else 0 for value in vision],
                [value * (int(wanted) - int(included)) for value in vision])

    def _unified_pool_stride_reserve_by_stage(
        self,
        sequence_tokens: int,
        *,
        query_tokens: int | None = None,
    ) -> list[float]:
        """Per-stage per-request unified hybrid-pool stride alignment reserve (all 4 regimes)."""
        p = self.case.runtime.parallel
        seq = int(sequence_tokens)
        if seq <= 0:
            return [0.0] * p.pp
        receipt = self._hybrid_pool_receipt(seq, num_requests=1, query_tokens=query_tokens)
        if receipt is None:
            return [0.0] * p.pp
        return [float(v) for v in receipt.stride_reserve_by_stage]

    def _projected_die_cache_pools(
        self,
        sequence_tokens: int,
        batch_per_dp: int,
        query_tokens: int | None,
        *,
        rank: int | None = None,
        phase: str = "decode",
        include_dp_cohort_extra: bool = True,
    ) -> tuple[list[_ProjectedStage], HybridPoolReceipt | None]:
        """Exact per-stage integer cache pools and component breakdowns for one physical rank."""
        from .cache import _COMPONENT_POOL_MAP

        p = self.case.runtime.parallel
        seq = int(sequence_tokens)
        b_int = int(batch_per_dp)
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        q_tok = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        lookahead = self._synchronous_lookahead_tokens(phase)
        alloc_seq = seq + min(lookahead, max(0, self.case.runtime.max_model_len - seq)) if seq else 0
        hybrid_b = (
            self._hybrid_pool_receipt(alloc_seq, num_requests=b_int, query_tokens=q_tok, phase=phase)
            if include_dp_cohort_extra else None
        )
        hybrid_1 = (
            self._hybrid_pool_receipt(alloc_seq, num_requests=1, query_tokens=q_tok, phase=phase)
            if hybrid_b is not None else None
        )
        eff_block = hybrid_b.contract.normalized_block_size if hybrid_b is not None else None
        alloc_stages = self._cache_component_breakdown(
            alloc_seq, padded=True, skip_covered=True, rank=rank, query_tokens=q_tok,
            block_size_override=eff_block, phase=phase,
        )
        valid_stages = self._cache_component_breakdown(
            seq, padded=False, skip_covered=True, rank=rank, query_tokens=q_tok,
            block_size_override=eff_block, phase=phase,
        )
        group_parts = (
            self._group_cache_parts(seq, rank=rank, query_tokens=q_tok, phase=phase, capacity_tokens=alloc_seq)
            if self.pages.groups else None
        )
        group_payload = (
            self.pages.stage_bytes(alloc_seq, self.case.runtime.max_model_len, p.pp)
            if self.pages.groups else None
        )
        group_metadata = (
            self.pages.metadata_stage_bytes(alloc_seq, self.case.runtime.max_model_len, p.pp)
            if self.pages.groups else None
        )
        if include_dp_cohort_extra:
            cohort_alloc_parts = self._dp_cohort_extra_parts_by_stage(
                alloc_seq, padded=True, rank=rank, query_tokens=q_tok, phase=phase,
            )
            cohort_valid_parts = self._dp_cohort_extra_parts_by_stage(
                seq, padded=False, rank=rank, query_tokens=q_tok, phase=phase,
            )
            rank_base_per_req = (
                None if hybrid_b is not None
                else self._rank_dp_cohort_cache_bytes(
                    alloc_seq, padded=True, rank=rank, query_tokens=q_tok, phase=phase,
                )
            )
        else:
            cohort_alloc_parts = [{"kv": 0.0, "index": 0.0, "draft": 0.0} for _ in range(p.pp)]
            cohort_valid_parts = [{"kv": 0.0, "index": 0.0, "draft": 0.0} for _ in range(p.pp)]
            rank_base_per_req = (
                list(self.cache_bytes(alloc_seq, padded=True, query_tokens=q_tok, phase=phase))
                if rank is None
                else self._rank_cache_bytes(
                    alloc_seq, padded=True, rank=int(rank), query_tokens=q_tok, phase=phase,
                )
            )
        c8_static_stages = tuple(self.c8_static_channel_scale_by_stage)
        hbm_ratio = float(self.kvc_hbm_ratio)
        if hbm_ratio < 1.0:
            layer_max = (
                self._rank_max_layer_cache_bytes(seq, int(rank), query_tokens=q_tok, phase=phase)
                if rank is not None
                else self._max_layer_cache_bytes(seq, query_tokens=q_tok, phase=phase)
            )
            proj_staging_stages = tuple(
                int(round(float(layer_max[st]) * (1.0 - hbm_ratio) * b_int))
                for st in range(p.pp)
            )
        else:
            proj_staging_stages = (0,) * p.pp

        per_stage: list[_ProjectedStage] = []
        for stage in range(p.pp):
            entry = self._assemble_stage_die_cache_pool(
                stage=stage,
                b_int=b_int,
                alloc_stage=alloc_stages[stage],
                valid_stage=valid_stages[stage],
                group_part=group_parts[stage] if group_parts is not None else None,
                group_payload_b=float(group_payload[stage]) if group_payload is not None else 0.0,
                group_meta_b=float(group_metadata[stage]) if group_metadata is not None else 0.0,
                cohort_alloc=cohort_alloc_parts[stage],
                cohort_valid=cohort_valid_parts[stage],
                hybrid_b=hybrid_b,
                hybrid_1=hybrid_1,
                rank_base_per_req_b=float(rank_base_per_req[stage]) if rank_base_per_req is not None else 0.0,
                c8_static_b=int(c8_static_stages[stage]) if stage < len(c8_static_stages) else 0,
                hbm_ratio=hbm_ratio,
                proj_staging_b=int(proj_staging_stages[stage]),
                pool_map=_COMPONENT_POOL_MAP,
            )
            per_stage.append(entry)
        abi = self.cache_state_abi
        if abi is not None and abi.kvpp_layer_owner_rank and rank is not None:
            adjustments = self._kvpp_cache_adjustments(seq, alloc_seq, rank, q_tok, phase, eff_block, abi)
            for entry, delta in zip(per_stage, adjustments, strict=True):
                keys: tuple[Literal["kv_alloc", "idx_alloc", "kv_valid", "idx_valid"], ...] = (
                    "kv_alloc", "idx_alloc", "kv_valid", "idx_valid",
                )
                for key, amount in zip(keys, delta, strict=True):
                    entry[key] += round(amount * b_int * hbm_ratio)
                entry["proj_ssd"] += round((delta[0] + delta[1]) * b_int * self.offload["kvc_ssd_ratio"])
        return per_stage, hybrid_b

    def _assemble_stage_die_cache_pool(
        self,
        *,
        stage: int,
        b_int: int,
        alloc_stage: _CacheStageParts,
        valid_stage: _CacheStageParts,
        group_part: _PageStageParts | None,
        group_payload_b: float,
        group_meta_b: float,
        cohort_alloc: dict[str, float],
        cohort_valid: dict[str, float],
        hybrid_b: HybridPoolReceipt | None,
        hybrid_1: HybridPoolReceipt | None,
        rank_base_per_req_b: float,
        c8_static_b: int,
        hbm_ratio: float,
        proj_staging_b: int,
        pool_map: dict[str, str],
    ) -> _ProjectedStage:
        """Conserve exact integer per-stage cache pools and component breakdowns."""
        alloc_pools = {
            "target_kv_bytes": 0.0, "indexer_k_bytes": 0.0,
            "recurrent_state_bytes": 0.0, "draft_kv_bytes": 0.0,
            "draft_state_bytes": 0.0,
        }
        valid_pools = {"target_kv_bytes": 0.0, "indexer_k_bytes": 0.0}
        comp_per_req: dict[str, float] = {}
        comp_batch: dict[str, int] = {}

        for name, detail in alloc_stage["components"].items():
            val = float(detail["total"])
            if val <= 0.0:
                continue
            comp_per_req[name] = comp_per_req.get(name, 0.0) + val
            key = pool_map.get(name)
            if key in alloc_pools:
                alloc_pools[key] += val
        for name, detail in valid_stage["components"].items():
            key = pool_map.get(name)
            if key in valid_pools:
                valid_pools[key] += float(detail["total"])

        group_reserve_per_req = 0.0
        if group_part is not None:
            known_group = 0.0
            for name, page in group_part["components"].items():
                part_alloc = float(page["alloc_payload"]) + float(page["alloc_scale"])
                part_valid = float(page["valid_payload"]) + float(page["valid_scale"])
                if part_alloc > 0.0:
                    comp_per_req[name] = comp_per_req.get(name, 0.0) + part_alloc
                key = pool_map.get(name)
                if key in alloc_pools:
                    alloc_pools[key] += part_alloc
                    known_group += part_alloc
                if key in valid_pools:
                    valid_pools[key] += part_valid
            group_reserve_per_req = max(0.0, group_payload_b - known_group)
            if group_reserve_per_req > 0.0:
                comp_per_req["page_group_reserve"] = (
                    comp_per_req.get("page_group_reserve", 0.0) + group_reserve_per_req
                )
            if group_meta_b > 0.0:
                comp_per_req["page_metadata"] = (
                    comp_per_req.get("page_metadata", 0.0) + group_meta_b
                )

        cohort_alloc_kv = float(cohort_alloc.get("kv", 0.0))
        cohort_alloc_idx = float(cohort_alloc.get("index", 0.0))
        cohort_alloc_drf = float(cohort_alloc.get("draft", 0.0))
        if cohort_alloc_kv > 0.0:
            comp_per_req["dcp_dp_cohort_kv"] = comp_per_req.get("dcp_dp_cohort_kv", 0.0) + cohort_alloc_kv
            alloc_pools["target_kv_bytes"] += cohort_alloc_kv
        if cohort_alloc_idx > 0.0:
            comp_per_req["dcp_dp_cohort_index"] = comp_per_req.get("dcp_dp_cohort_index", 0.0) + cohort_alloc_idx
            alloc_pools["indexer_k_bytes"] += cohort_alloc_idx
        if cohort_alloc_drf > 0.0:
            comp_per_req["dcp_dp_cohort_draft"] = comp_per_req.get("dcp_dp_cohort_draft", 0.0) + cohort_alloc_drf
            alloc_pools["draft_kv_bytes"] += cohort_alloc_drf
        valid_pools["target_kv_bytes"] += float(cohort_valid.get("kv", 0.0))
        valid_pools["indexer_k_bytes"] += float(cohort_valid.get("index", 0.0))

        if hybrid_b is not None and hybrid_b.contract.subsumed_draft_kv:
            comp_per_req.pop("draft_kv", None)
        unscaled_draft_kv = comp_per_req.get("draft_kv", 0.0)
        unscaled_draft_state = comp_per_req.get("draft_state", 0.0)
        for name, val in list(comp_per_req.items()):
            scaled = val * hbm_ratio
            comp_per_req[name] = scaled
            comp_batch[name] = int(round(b_int * scaled))

        if hybrid_b is not None:
            stride_res_b = int(round(int(hybrid_b.stride_reserve_by_stage[stage]) * hbm_ratio))
            stride_res_1 = (
                float(hybrid_1.stride_reserve_by_stage[stage]) * hbm_ratio
                if hybrid_1 is not None else 0.0
            )
            if stride_res_b > 0:
                comp_batch["page_group_reserve"] = comp_batch.get("page_group_reserve", 0) + stride_res_b
            if stride_res_1 > 0.0:
                comp_per_req["page_group_reserve"] = comp_per_req.get("page_group_reserve", 0.0) + stride_res_1
            outside_subsumed = (
                int(hybrid_b.total_pool_bytes_by_stage[stage])
                + int(hybrid_b.outside_replay_bytes_by_stage[stage])
            )
            outside_components = ("draft_kv", "draft_state", "dcp_dp_cohort_kv",
                                  "dcp_dp_cohort_index", "dcp_dp_cohort_draft")
            expected_non_c8 = int(round(outside_subsumed * hbm_ratio)) + sum(
                value for name, value in comp_batch.items() if name in outside_components
            )
            expected_total = expected_non_c8 + c8_static_b
            gross = outside_subsumed + b_int * (
                unscaled_draft_kv + unscaled_draft_state + cohort_alloc_kv + cohort_alloc_idx + cohort_alloc_drf
            )
            page_reserve_total = stride_res_b
        else:
            page_reserve_total = int(round(b_int * group_reserve_per_req * hbm_ratio))
            gross = b_int * rank_base_per_req_b
            expected_total = round(gross * hbm_ratio) + c8_static_b

        if c8_static_b > 0:
            comp_batch["c8_static_channel_scale"] = c8_static_b
            comp_per_req.setdefault("c8_static_channel_scale", 0.0)

        idx_a = sum(comp_batch.get(c, 0) for c, k in pool_map.items() if k == "indexer_k_bytes")
        rec_a = sum(comp_batch.get(c, 0) for c, k in pool_map.items() if k == "recurrent_state_bytes")
        drf_a = comp_batch.get("draft_kv", 0) + comp_batch.get("draft_state", 0) + comp_batch.get("dcp_dp_cohort_draft", 0)
        non_kv = idx_a + rec_a + drf_a
        residual = expected_total - sum(comp_batch.values())
        if residual != 0:
            if hybrid_b is not None or group_part is not None:
                comp_batch["page_group_reserve"] = max(0, comp_batch.get("page_group_reserve", 0) + residual)
            else:
                target_key = next((c for c in ("mla_kv", "gqa_kv", "window", "compressed_kv") if c in comp_batch), "page_group_reserve")
                comp_batch[target_key] = max(0, comp_batch.get(target_key, 0) + residual)
        kv_a = (
            expected_total - non_kv
            if expected_total >= non_kv
            else int(round(b_int * alloc_pools["target_kv_bytes"] * hbm_ratio)) + c8_static_b
        )
        return {
            "kv_alloc": kv_a,
            "kv_valid": int(round(b_int * valid_pools["target_kv_bytes"] * hbm_ratio)) + c8_static_b,
            "idx_alloc": idx_a,
            "idx_valid": int(round(b_int * valid_pools["indexer_k_bytes"] * hbm_ratio)),
            "rec": rec_a,
            "draft": drf_a,
            "page_group_reserve": page_reserve_total,
            "proj_staging": int(proj_staging_b),
            "proj_ssd": round(gross * self.offload["kvc_ssd_ratio"]),
            "components_batch": {k: v for k, v in comp_batch.items() if v > 0},
            "components_per_req": {
                k: v for k, v in comp_per_req.items() if v > 0.0 or k == "c8_static_channel_scale"
            },
        }

    def _projected_stage_cache_pools(
        self,
        sequence_tokens: int | None,
        batch_per_dp: int,
        query_tokens: int | None,
    ) -> list[dict[str, int]] | None:
        """Per-stage projected KV/Index/State/Draft bytes for ``batch_per_dp`` requests."""
        if sequence_tokens is None or int(batch_per_dp) <= 0:
            return None
        stages, _ = self._projected_die_cache_pools(
            int(sequence_tokens), int(batch_per_dp), query_tokens, rank=None,
        )
        return [
            {
                "kv_alloc": int(st["kv_alloc"]),
                "kv_valid": int(st["kv_valid"]),
                "idx_alloc": int(st["idx_alloc"]),
                "idx_valid": int(st["idx_valid"]),
                "rec": int(st["rec"]),
                "draft": int(st["draft"]),
                "page_group_reserve": int(st["page_group_reserve"]),
            }
            for st in stages
        ]

    def _extract_ragged_request_specs(
        self,
        views: Sequence[_RequestViewInput],
        *,
        default_phase: str,
    ) -> tuple[tuple[int, int, int, str, int], ...]:
        """Extract logical ``(seq_len, q_len, prefix_tokens, prefix_key, gen)`` per active view."""
        specs: list[tuple[int, int, int, str, int]] = []
        norm_default = str(default_phase or "decode").strip().lower()
        for view in views:
            if isinstance(view, (RequestView, ReplayRequestView)):
                if view.padding:
                    continue
                v_phase = (view.phase or norm_default).strip().lower()
                global_q, local_q, prop = view.global_q_len, view.q_len, view.draft_proposal_tokens
                ctx, raw_kv = view.context, view.kv_len
                p_tok, p_key, p_gen = view.prefix_tokens, view.prefix_cache_key, view.prefix_identity.generation
            else:
                if bool(view.get("padding", False)):
                    continue
                v_phase = str(view.get("phase", norm_default) or norm_default).strip().lower()
                global_q = _wire_int(view.get("global_q_len"))
                local_q = _wire_int(view.get("q_len"))
                prop = _wire_int(view.get("draft_proposal_tokens"))
                ctx = _wire_int(view.get("context"))
                raw_kv = _wire_int(view.get("kv_len"))
                p_tok = _wire_int(view.get("prefix_tokens"))
                p_key = str(view.get("prefix_cache_key") or "")
                p_gen = _wire_int(view.get("prefix_generation") or view.get("generation"))
            if v_phase == "decode":
                q_v = max(1, global_q) if global_q > 0 else max(1, (local_q or 1) + max(0, prop))
                seq_v = max(0, max(raw_kv, ctx + q_v))
            else:
                eff_q = global_q if global_q > 0 else local_q
                q_v = 1
                seq_v = max(0, max(raw_kv, ctx + max(1, eff_q)))
            specs.append((seq_v, q_v, max(0, min(p_tok, seq_v)), p_key, p_gen))
        return tuple(specs)

    def _ragged_shared_prefix_dedup(
        self,
        acc: list[_ProjectedStage],
        specs: Sequence[tuple[int, int, int, str, int]],
        *,
        rank: int | None,
        phase: str,
        include_dp_cohort_extra: bool = True,
        peer_dcp_only: bool = False,
    ) -> None:
        """Deduplicate ONLY live, window-resident, shareable physical prefix pages (never draft)."""
        if (
            self.case.runtime.prefix_cache_mode != "shared"
            or len(specs) <= 1
            or not self.case.model.layer_plans
        ):
            return
        from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE
        from mindie_agent.sim.catalog.cache_ownership import (
            SHARING_SHARED,
            _union_elementary_spans,
            cache_component_ranges,
        )
        from mindie_agent.sim.catalog.context_parallel import (
            cp_interleave,
            dcp_indexer_sharded,
            layer_dcp_factors,
        )
        from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

        from .cache import _COMPONENT_POOL_MAP, _DCP_KV_SHARDED_COMPONENTS

        model, p = self.case.model, self.case.runtime.parallel
        block = max(1, int(self.case.runtime.kv_block_size or DEFAULT_CACHE_BLOCK_SIZE))
        interleave = cp_interleave(Slot.of(self.case.runtime))
        sharded_idx = dcp_indexer_sharded(model, Slot.of(self.case.runtime))
        hbm_ratio = float(self.kvc_hbm_ratio)
        shared_spans: dict[tuple[int, str, str, int, int, str], list[tuple[int, int, float]]] = {}
        gross_shared: dict[tuple[int, str, str, int, int, str], float] = {}
        for seq_v, q_v, p_tok, p_key, p_gen in specs:
            if seq_v <= 0 or p_tok <= 0:
                continue
            ckey = canonical_prefix_cache_key("shared", p_key)
            for layer in model.layer_plans:
                _, _, layer_dp = layer_dcp_factors(layer, p)
                if peer_dcp_only and layer_dp <= 1:
                    continue
                ranges = cache_component_ranges(
                    model, layer, p, sequence_tokens=int(seq_v),
                    prefix_tokens=int(p_tok), interleave=interleave,
                    block_size=Slot.of(block), rank=Slot.of(rank) if rank is not None else EMPTY_SLOT,
                    capacity_padded=False,
                    runtime=Slot.of(self.case.runtime), query_tokens=Slot.of(int(q_v)),
                    generation=int(p_gen), phase=phase,
                )
                st = self.layer_stage[int(layer.index)]
                for item in ranges:
                    if item.sharing != SHARING_SHARED or item.valid_bytes <= 0.0:
                        continue
                    is_dcp_comp = (
                        item.component in _DCP_KV_SHARDED_COMPONENTS
                        or (item.component == "index_k" and sharded_idx)
                    )
                    if peer_dcp_only and not is_dcp_comp:
                        continue
                    dp_mult = float(layer_dp) if (include_dp_cohort_extra and not peer_dcp_only and is_dcp_comp and layer_dp > 1) else 1.0
                    span_len = max(1, item.end_token - item.start_token)
                    rate = (float(item.valid_bytes) * dp_mult) / float(span_len)
                    pool_kind = "idx" if _COMPONENT_POOL_MAP.get(item.component) == "indexer_k_bytes" else "kv"
                    grp = (int(item.layer), item.component, ckey, int(p_gen), st, pool_kind)
                    shared_spans.setdefault(grp, []).append((int(item.start_token), int(item.end_token), rate))
                    gross_shared[grp] = gross_shared.get(grp, 0.0) + float(item.valid_bytes) * dp_mult
        for (_lyr, comp, _ckey, _gen, st, pool_kind), spans in shared_spans.items():
            gross_saved = max(0.0, gross_shared[(_lyr, comp, _ckey, _gen, st, pool_kind)] - _union_elementary_spans(spans))
            ssd_saved = round(gross_saved * self.offload["kvc_ssd_ratio"])
            acc[st]["proj_ssd"] = max(0, acc[st]["proj_ssd"] - ssd_saved)
            saved = round(gross_saved * hbm_ratio)
            if saved <= 0:
                continue
            if pool_kind == "idx":
                acc[st]["idx_alloc"] = max(0, acc[st]["idx_alloc"] - saved)
                acc[st]["idx_valid"] = max(0, acc[st]["idx_valid"] - saved)
            else:
                acc[st]["kv_alloc"] = max(0, acc[st]["kv_alloc"] - saved)
                acc[st]["kv_valid"] = max(0, acc[st]["kv_valid"] - saved)
            if comp in acc[st]["components_batch"]:
                acc[st]["components_batch"][comp] = max(0, acc[st]["components_batch"][comp] - saved)

    def _empty_projected_stage_acc(self) -> list[_ProjectedStage]:
        return [
            {
                "kv_alloc": 0, "kv_valid": 0, "idx_alloc": 0, "idx_valid": 0,
                "rec": 0, "draft": 0, "page_group_reserve": 0, "proj_staging": 0, "proj_ssd": 0,
                "components_batch": {}, "components_per_req": {},
            }
            for _ in range(self.case.runtime.parallel.pp)
        ]

    def _merge_stage_acc(self, dst: list[_ProjectedStage], src: list[_ProjectedStage]) -> None:
        for st in range(self.case.runtime.parallel.pp):
            for key in ("kv_alloc", "kv_valid", "idx_alloc", "idx_valid", "rec", "draft", "page_group_reserve",
                        "proj_staging", "proj_ssd"):
                dst[st][key] += int(src[st][key])
            for comp_name, val in src[st].get("components_batch", {}).items():
                dst[st]["components_batch"][comp_name] = dst[st]["components_batch"].get(comp_name, 0) + int(val)

    def _projected_ragged_die_cache_pools(
        self,
        specs: Sequence[tuple[int, int, int, str, int]],
        *,
        rank: int | None,
        phase: str,
        include_dp_cohort_extra: bool = True,
        include_c8: bool = True,
    ) -> list[_ProjectedStage]:
        """Sum exact integer cache pools over ragged logical KV lengths (charging C8 once)."""
        p = self.case.runtime.parallel
        c8_stages = tuple(self.c8_static_channel_scale_by_stage)
        buckets: dict[tuple[int, int], int] = {}
        for seq_v, q_v, _p_tok, _p_key, _p_gen in specs:
            if seq_v <= 0:
                continue
            buckets[(int(seq_v), int(q_v))] = buckets.get((int(seq_v), int(q_v)), 0) + 1
        acc = self._empty_projected_stage_acc()
        for (seq_v, q_v), count in sorted(buckets.items()):
            stages, _ = self._projected_die_cache_pools(
                seq_v, count, q_v, rank=rank, phase=phase,
                include_dp_cohort_extra=include_dp_cohort_extra,
            )
            for st in range(p.pp):
                c8_b = int(c8_stages[st]) if st < len(c8_stages) else 0
                entry = stages[st]
                acc[st]["kv_alloc"] += max(0, int(entry["kv_alloc"]) - c8_b)
                acc[st]["kv_valid"] += max(0, int(entry["kv_valid"]) - c8_b)
                acc[st]["idx_alloc"] += int(entry["idx_alloc"])
                acc[st]["idx_valid"] += int(entry["idx_valid"])
                acc[st]["rec"] += int(entry["rec"])
                acc[st]["draft"] += int(entry["draft"])
                acc[st]["page_group_reserve"] += int(entry["page_group_reserve"])
                acc[st]["proj_staging"] += int(entry["proj_staging"])
                acc[st]["proj_ssd"] += int(entry["proj_ssd"])
                for comp_name, val in entry.get("components_batch", {}).items():
                    if comp_name == "c8_static_channel_scale":
                        continue
                    acc[st]["components_batch"][comp_name] = (
                        acc[st]["components_batch"].get(comp_name, 0) + int(val)
                    )
        self._ragged_shared_prefix_dedup(
            acc, specs, rank=rank, phase=phase,
            include_dp_cohort_extra=include_dp_cohort_extra,
        )
        if include_c8:
            for st in range(p.pp):
                c8_b = int(c8_stages[st]) if st < len(c8_stages) else 0
                if c8_b > 0:
                    acc[st]["kv_alloc"] += c8_b
                    acc[st]["kv_valid"] += c8_b
                    acc[st]["components_batch"]["c8_static_channel_scale"] = c8_b
        return acc

    def _projected_peer_dcp_specs(
        self,
        specs: Sequence[tuple[int, int, int, str, int]],
        *,
        rank: int,
        phase: str,
    ) -> list[_ProjectedStage]:
        """Per-stage DCP-sharded bytes placed on a peer die for one source replica's specs."""
        p = self.case.runtime.parallel
        hbm_ratio = float(self.kvc_hbm_ratio)
        acc = self._empty_projected_stage_acc()
        buckets: dict[tuple[int, int], int] = {}
        for seq_v, q_v, _p_tok, _p_key, _p_gen in specs:
            if seq_v > 0:
                buckets[(int(seq_v), int(q_v))] = buckets.get((int(seq_v), int(q_v)), 0) + 1
        for (seq_v, q_v), count in sorted(buckets.items()):
            a_parts = self._dp_cohort_extra_parts_by_stage(
                seq_v, padded=True, rank=rank, query_tokens=q_v,
                phase=phase, peer_count_override=1,
            )
            v_parts = self._dp_cohort_extra_parts_by_stage(
                seq_v, padded=False, rank=rank, query_tokens=q_v,
                phase=phase, peer_count_override=1,
            )
            layer_max = (
                self._rank_max_layer_cache_bytes(seq_v, rank, query_tokens=q_v, phase=phase)
                if hbm_ratio < 1.0 else (0.0,) * p.pp
            )
            for st in range(p.pp):
                kv_a = int(round(float(a_parts[st]["kv"]) * hbm_ratio * count))
                kv_v = int(round(float(v_parts[st]["kv"]) * hbm_ratio * count))
                idx_a = int(round(float(a_parts[st]["index"]) * hbm_ratio * count))
                idx_v = int(round(float(v_parts[st]["index"]) * hbm_ratio * count))
                drf_a = int(round(float(a_parts[st]["draft"]) * hbm_ratio * count))
                acc[st]["kv_alloc"] += kv_a
                acc[st]["kv_valid"] += kv_v
                acc[st]["idx_alloc"] += idx_a
                acc[st]["idx_valid"] += idx_v
                acc[st]["draft"] += drf_a
                acc[st]["proj_ssd"] += round(count * self.offload["kvc_ssd_ratio"] * sum(a_parts[st].values()))
                if hbm_ratio < 1.0:
                    acc[st]["proj_staging"] += int(round(float(layer_max[st]) * (1.0 - hbm_ratio) * count))
                if kv_a > 0:
                    acc[st]["components_batch"]["dcp_dp_cohort_kv"] = (
                        acc[st]["components_batch"].get("dcp_dp_cohort_kv", 0) + kv_a
                    )
                if idx_a > 0:
                    acc[st]["components_batch"]["dcp_dp_cohort_index"] = (
                        acc[st]["components_batch"].get("dcp_dp_cohort_index", 0) + idx_a
                    )
                if drf_a > 0:
                    acc[st]["components_batch"]["dcp_dp_cohort_draft"] = (
                        acc[st]["components_batch"].get("dcp_dp_cohort_draft", 0) + drf_a
                    )
        self._ragged_shared_prefix_dedup(
            acc, specs, rank=rank, phase=phase,
            include_dp_cohort_extra=False, peer_dcp_only=True,
        )
        return acc

    def _scatter_dp_cohort_projected(
        self,
        per_rep_specs: Mapping[int, tuple[tuple[int, int, int, str, int], ...]],
        *,
        dp_width: int,
        phase: str,
        include_c8: bool = True,
    ) -> dict[tuple[int, int], list[_ProjectedStage]]:
        """Scatter each source replica's requests onto its true destination cohort dies."""
        p = self.case.runtime.parallel
        c8_stages = tuple(self.c8_static_channel_scale_by_stage)
        resolved: dict[tuple[int, int], list[_ProjectedStage]] = {}
        for src_rep, specs in per_rep_specs.items():
            if not specs:
                continue
            cohort_start = (int(src_rep) // dp_width) * dp_width
            cohort_end = min(int(p.dp), cohort_start + dp_width)
            for dst_rep in range(cohort_start, cohort_end):
                for local_rk in range(self.width):
                    phys_rk = ((dst_rep - cohort_start) * p.pp) * self.width + local_rk
                    key = (dst_rep, local_rk)
                    if key not in resolved:
                        resolved[key] = self._empty_projected_stage_acc()
                    if dst_rep == int(src_rep):
                        part = self._projected_ragged_die_cache_pools(
                            specs, rank=phys_rk, phase=phase,
                            include_dp_cohort_extra=False, include_c8=False,
                        )
                    else:
                        part = self._projected_peer_dcp_specs(
                            specs, rank=phys_rk, phase=phase,
                        )
                    self._merge_stage_acc(resolved[key], part)
        if include_c8:
            for stages in resolved.values():
                for st in range(p.pp):
                    c8_b = int(c8_stages[st]) if st < len(c8_stages) else 0
                    if c8_b > 0:
                        stages[st]["kv_alloc"] += c8_b
                        stages[st]["kv_valid"] += c8_b
                        stages[st]["components_batch"]["c8_static_channel_scale"] = c8_b
        return resolved

    def _merge_die_non_request_and_extra_grants(
        self,
        die_backings: _DieBackings,
        dedup_grants: Sequence[ResidentGrantEntry],
        base_gids: set[str],
    ) -> tuple[int, int, set[str]]:
        """Unify live non-request ledger backings with ``extra_grants`` by physical identity."""
        all_ranges: dict[_BackingRef, list[tuple[float, float]]] = {k: list(v) for k, v in die_backings["all_ranges"].items()}
        ret_ranges: dict[_BackingRef, list[tuple[float, float]]] = {k: list(v) for k, v in die_backings["ret_ranges"].items()}
        events_map: dict[_BackingRef, set[str]] = {k: set(v) for k, v in die_backings["events"].items()}
        fixed_backings = {
            (str(g.physical_backing_id), int(g.generation), str(g.tier or "hbm").lower() or "hbm")
            for g in dedup_grants
            if g.grant_id in base_gids or g.grant_id.startswith("prepared:")
        }
        key_by_bgt: dict[tuple[str, Hashable, str], _BackingRef] = {}
        for bkey in all_ranges:
            key_by_bgt.setdefault((bkey[1], bkey[2], bkey[3]), bkey)
        timed_hbm: list[_TimedHbmGrant] = []
        for g in dedup_grants:
            if g.grant_id in base_gids or g.grant_id.startswith("prepared:"):
                continue
            tier_norm = str(g.tier or "hbm").lower() or "hbm"
            if tier_norm != "hbm" or g.lifetime == "load_peak_only":
                continue
            bgt = (str(g.physical_backing_id), int(g.generation), tier_norm)
            if bgt in fixed_backings and int(g.billed_once_bytes) <= 0:
                continue
            raw_b = float(int(g.allocated_bytes or g.runtime_bytes))
            if raw_b <= 0.0:
                continue
            bkey = key_by_bgt.get(bgt, ("", bgt[0], bgt[1], bgt[2]))
            key_by_bgt.setdefault(bgt, bkey)
            ev = str(g.release_event).strip()
            if g.acquire_ns.present and g.release_ns.present and g.release_ns.value > g.acquire_ns.value:
                timed_hbm.append((g.acquire_ns.value, g.release_ns.value, bkey, raw_b, bool(g.reclaimable and ev), ev))
                continue
            all_ranges.setdefault(bkey, []).append((0.0, raw_b))
            if g.reclaimable and ev:
                events_map.setdefault(bkey, set()).add(ev)
            else:
                ret_ranges.setdefault(bkey, []).append((0.0, raw_b))
        unb_live = float(die_backings["unbacked_live"])
        unb_ret = float(die_backings["unbacked_ret"])
        timed_live, timed_ret, timed_evs = (
            _timed_hbm_interval_peak(timed_hbm, all_ranges, ret_ranges)
            if timed_hbm else (0.0, 0.0, set())
        )
        live_total = unb_live + sum(_union_bytes(r) for r in all_ranges.values()) + timed_live
        ret_total = unb_ret + sum(_union_bytes(r) for r in ret_ranges.values()) + timed_ret
        recl_total = max(0, int(round(live_total - ret_total)))
        evs: set[str] = set()
        if unb_live > unb_ret + 1e-9:
            evs.update(die_backings["unbacked_events"])
        if timed_live > timed_ret + 1e-9:
            evs.update(timed_evs)
        for bkey, b_evs in events_map.items():
            if _union_bytes(all_ranges.get(bkey, ())) > _union_bytes(ret_ranges.get(bkey, ())) + 1e-9:
                evs.update(b_evs)
        return int(round(live_total)), recl_total, evs

    def _eval_live_phase_specs(
        self,
        phase_map: Mapping[str, Mapping[int, Sequence[tuple[int, int, int, str, int]]]],
        *,
        dp_width: int,
        spans_dp: bool,
        rank_divergent: bool,
    ) -> dict[tuple[int, int], list[_ProjectedStage]]:
        """Evaluate live request specs grouped by ``phase -> replica`` onto physical dies."""
        out: dict[tuple[int, int], list[_ProjectedStage]] = {}
        for req_phase, rep_specs in phase_map.items():
            frozen = {rep: tuple(vals) for rep, vals in rep_specs.items() if vals}
            if not frozen:
                continue
            if spans_dp:
                part = self._scatter_dp_cohort_projected(
                    frozen, dp_width=dp_width, phase=req_phase, include_c8=False,
                )
                for key, stages in part.items():
                    if key not in out:
                        out[key] = self._empty_projected_stage_acc()
                    self._merge_stage_acc(out[key], stages)
                continue
            for rep, specs in frozen.items():
                if rank_divergent:
                    for local_rk in range(self.width):
                        part_st = self._projected_ragged_die_cache_pools(
                            specs, rank=local_rk, phase=req_phase,
                            include_dp_cohort_extra=True, include_c8=False,
                        )
                        key = (rep, local_rk)
                        if key not in out:
                            out[key] = self._empty_projected_stage_acc()
                        self._merge_stage_acc(out[key], part_st)
                else:
                    part_st = self._projected_ragged_die_cache_pools(
                        specs, rank=None, phase=req_phase,
                        include_dp_cohort_extra=True, include_c8=False,
                    )
                    for local_rk in range(self.width):
                        key = (rep, local_rk)
                        if key not in out:
                            out[key] = self._empty_projected_stage_acc()
                        self._merge_stage_acc(out[key], part_st)
        return out

    def _live_die_cache_pools(
        self,
        *,
        default_phase: str,
        dp_width: int,
        spans_dp: bool,
    ) -> dict[tuple[int, int], list[_ProjectedStage]]:
        """Decompose live admitted requests (including held readers) into per-die cache pools."""
        p = self.case.runtime.parallel
        keys = set(self.owners) | set(self.owner_ranks) | set(self._cohort_owner_ranks)
        if not keys:
            return {}
        rank_divergent = self.rank_token_owners is not None or int(p.cp or 1) > 1
        alloc_by_phase: dict[str, dict[int, list[tuple[int, int, int, str, int]]]] = {}
        valid_by_phase: dict[str, dict[int, list[tuple[int, int, int, str, int]]]] = {}
        untracked = [[[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)]
        has_untracked = False
        for key in keys:
            rep, _req = key
            if key not in self.request_tokens:
                if key in self.retired_requests:
                    continue
                has_untracked = True
                cohort_rows = self._cohort_owner_ranks.get(key)
                if cohort_rows is not None:
                    for peer_rep, rows in cohort_rows.items():
                        for st in range(p.pp):
                            for rk in range(self.width):
                                untracked[peer_rep][st][rk] += float(rows[st][rk])
                else:
                    rows = self.owner_ranks.get(key) or self._replicate_ranks(self.owners[key])
                    for st in range(p.pp):
                        for rk in range(self.width):
                            untracked[rep][st][rk] += float(rows[st][rk])
                continue
            retired = key in self.retired_requests
            active_alloc = 0 if retired else int(self.request_tokens.get(key, 0))
            active_valid = 0 if retired else int(self.request_valid_tokens.get(key, active_alloc))
            active_q = int(self.request_query_tokens.get(key, 1) or 1)
            req_phase = str(self.request_phases.get(key, default_phase) or default_phase)
            holds = self._request_hold_tokens.get(key, {})
            eff_alloc = max([active_alloc, *(int(h[0]) for h in holds.values())])
            eff_valid = max([active_valid, *(int(h[1]) for h in holds.values())])
            if eff_alloc > 0:
                alloc_by_phase.setdefault(req_phase, {}).setdefault(int(rep), []).append(
                    (eff_alloc, active_q, 0, "", 0)
                )
            if eff_valid > 0:
                valid_by_phase.setdefault(req_phase, {}).setdefault(int(rep), []).append(
                    (eff_valid, active_q, 0, "", 0)
                )
        resolved = self._eval_live_phase_specs(
            alloc_by_phase, dp_width=dp_width, spans_dp=spans_dp, rank_divergent=rank_divergent,
        )
        if valid_by_phase != alloc_by_phase:
            valid_resolved = self._eval_live_phase_specs(
                valid_by_phase, dp_width=dp_width, spans_dp=spans_dp, rank_divergent=rank_divergent,
            )
            for dkey, stages in resolved.items():
                v_stages = valid_resolved.get(dkey)
                for st in range(p.pp):
                    stages[st]["kv_valid"] = int(v_stages[st]["kv_valid"]) if v_stages is not None else 0
                    stages[st]["idx_valid"] = int(v_stages[st]["idx_valid"]) if v_stages is not None else 0
        if has_untracked:
            for rep in range(p.dp):
                for rk in range(self.width):
                    if any(untracked[rep][st][rk] > 0.0 for st in range(p.pp)):
                        dkey = (rep, rk)
                        if dkey not in resolved:
                            resolved[dkey] = self._empty_projected_stage_acc()
                        for st in range(p.pp):
                            extra_b = int(round(untracked[rep][st][rk]))
                            resolved[dkey][st]["kv_alloc"] += extra_b
                            resolved[dkey][st]["kv_valid"] += extra_b
        return resolved

    def _build_die_receipt(
        self,
        *,
        replica: int,
        stage: int,
        rank: int,
        die_obj: Device,
        ckpt_b: int,
        vision_b: int,
        term_prep_b: int,
        prep_persist_b: int,
        prep_load_b: int,
        stage_prep_grants: Sequence[ResidentGrantEntry],
        extra_grants: Sequence[ResidentGrantEntry],
        projected: _ProjectedStage | None,
        live_pool: _ProjectedStage | None = None,
        dyn_live_b: int,
        dyn_peak_b: int,
        req_b: int,
        stg_b: int,
        host_b: int,
        die_backings: _DieBackings,
        req_reclaimable_b: int = 0,
        req_reclaim_events: Sequence[str] = (),
    ) -> DieResidentReceipt:
        """[Cohesive-Pipeline] Reconcile cache, grants, and peaks into one die receipt."""
        usable = _usable_hbm_bytes(die_obj.hbm_bytes, self.case.runtime.gpu_memory_utilization)
        rank_ws = self.rank_workspace
        die_ws = (
            rank_ws[replica][stage][rank]
            if (rank_ws is not None and replica < len(rank_ws)
                and stage < len(rank_ws[replica]) and rank < len(rank_ws[replica][stage]))
            else self.workspace[stage]
        )
        ws_b = int(round(die_ws + self.temporary_dequant[stage]))
        res_b = int(round(self.policy.reserved))
        c8_stages = tuple(self.c8_static_channel_scale_by_stage)
        c8_static_b = int(c8_stages[stage]) if stage < len(c8_stages) else 0
        bounce_bytes = self._bounce_peaks.get(_StoragePoolLocation(HBM, replica, stage, rank), 0)
        dyn_grant_only = max(0, dyn_live_b - req_b - stg_b - bounce_bytes)
        if projected is not None:
            kv_a = projected["kv_alloc"]
            kv_v = projected["kv_valid"]
            idx_a = projected["idx_alloc"]
            idx_v = projected["idx_valid"]
            rec_b = projected["rec"]
            drf_b = projected["draft"]
        elif live_pool is not None:
            pool_kv_a = int(live_pool["kv_alloc"])
            pool_kv_v = int(live_pool["kv_valid"])
            idx_a = int(live_pool["idx_alloc"])
            idx_v = int(live_pool["idx_valid"])
            rec_b = int(live_pool["rec"])
            drf_b = int(live_pool["draft"])
            non_kv = idx_a + rec_b + drf_b
            if req_b > pool_kv_a + non_kv:
                pool_kv_a += req_b - (pool_kv_a + non_kv)
            kv_a = pool_kv_a + c8_static_b
            kv_v = min(pool_kv_a, pool_kv_v) + c8_static_b
            idx_v = min(idx_a, idx_v)
        else:
            kv_a = req_b + c8_static_b
            kv_v = req_b + c8_static_b
            idx_a = 0
            idx_v = 0
            rec_b = 0
            drf_b = 0

        ckpt_gid = f"r{replica}:s{stage}:k{rank}:checkpoint_weights"
        vis_gid = f"r{replica}:s{stage}:k{rank}:vision_weights"
        term_gid = f"r{replica}:s{stage}:k{rank}:prepared_terms"
        c8_gid = f"r{replica}:s{stage}:k{rank}:c8_static_channel_scale"
        raw_entries: list[ResidentGrantEntry] = [
            ResidentGrantEntry(
                grant_id=ckpt_gid, category="checkpoint_weights",
                physical_backing_id=ckpt_gid, checkpoint_bytes=ckpt_b,
                runtime_bytes=ckpt_b, allocated_bytes=ckpt_b, valid_bytes=ckpt_b,
            ),
        ]
        if vision_b > 0:
            raw_entries.append(ResidentGrantEntry(
                grant_id=vis_gid, category="vision_weights",
                physical_backing_id=vis_gid, checkpoint_bytes=vision_b,
                runtime_bytes=vision_b, allocated_bytes=vision_b, valid_bytes=vision_b,
            ))
        if term_prep_b > 0:
            raw_entries.append(ResidentGrantEntry(
                grant_id=term_gid, category="prepared_weights",
                physical_backing_id=term_gid, checkpoint_bytes=0,
                runtime_bytes=term_prep_b, allocated_bytes=term_prep_b, valid_bytes=term_prep_b,
            ))
        if c8_static_b > 0:
            raw_entries.append(ResidentGrantEntry(
                grant_id=c8_gid, category="c8_static_channel_scale",
                physical_backing_id=c8_gid, checkpoint_bytes=c8_static_b,
                runtime_bytes=c8_static_b, allocated_bytes=c8_static_b, valid_bytes=c8_static_b,
            ))
        raw_entries.extend(stage_prep_grants)
        raw_entries.extend(extra_grants)
        dedup_grants, _ = _deduplicate_grant_entries(raw_entries)
        base_gids = {ckpt_gid, vis_gid, term_gid, c8_gid}
        combined_grant_live, non_req_recl, non_req_evs = (
            self._merge_die_non_request_and_extra_grants(die_backings, dedup_grants, base_gids)
        )
        extra_delta = max(0, combined_grant_live - dyn_grant_only)
        if bounce_bytes:
            bounce_key = f"bounce_buffer:hbm:{replica}:{stage}:{rank}"
            dedup_grants += (ResidentGrantEntry(
                bounce_key, "bounce_buffer", bounce_key, allocated_bytes=bounce_bytes,
                billed_once_bytes=bounce_bytes,
            ),)
            combined_grant_live += bounce_bytes
        prep_total = term_prep_b + prep_persist_b
        fixed_total = ckpt_b + vision_b + prep_total + ws_b + res_b
        if projected is not None:
            eff_stg_b = int(projected.get("proj_staging", 0)) if self.kvc_hbm_ratio < 1.0 else stg_b
            live_dyn = kv_a + idx_a + rec_b + drf_b + eff_stg_b + combined_grant_live
            total_reclaimable = min(live_dyn, max(0, int(non_req_recl)))
            combined_reclaim_events = tuple(sorted(non_req_evs)) if total_reclaimable > 0 else ()
        else:
            eff_stg_b = stg_b
            live_dyn = req_b + stg_b + c8_static_b + combined_grant_live
            total_reclaimable = min(
                live_dyn,
                max(0, int(req_reclaimable_b)) + max(0, int(non_req_recl)),
            )
            combined_reclaim_events = (
                tuple(sorted(set(req_reclaim_events) | non_req_evs))
                if total_reclaimable > 0 else ()
            )
        peak_dyn = max(live_dyn, dyn_peak_b + c8_static_b + extra_delta)
        sim_live = fixed_total + live_dyn
        sim_peak = fixed_total + peak_dyn
        load_peak = fixed_total + c8_static_b + prep_load_b
        return DieResidentReceipt(
            replica=replica,
            stage=stage,
            rank=rank,
            die_id=int(die_obj.rank),
            usable_hbm_bytes=usable,
            checkpoint_weight_bytes=ckpt_b,
            prepared_weight_bytes=prep_total,
            prepared_load_peak_bytes=prep_load_b,
            vision_weight_bytes=vision_b,
            kv_cache_allocated_bytes=kv_a,
            kv_cache_valid_bytes=kv_v,
            index_cache_allocated_bytes=idx_a,
            index_cache_valid_bytes=idx_v,
            recurrent_state_bytes=rec_b,
            draft_cache_bytes=drf_b,
            workspace_bytes=ws_b,
            reserve_bytes=res_b,
            staging_bytes=eff_stg_b,
            dynamic_grant_bytes=combined_grant_live,
            simultaneous_live_hbm_bytes=sim_live,
            simultaneous_peak_hbm_bytes=sim_peak,
            load_peak_hbm_bytes=load_peak,
            free_hbm_headroom_bytes=usable - sim_peak,
            host_dram_bytes=host_b,
            grants=dedup_grants,
            reclaimable_hbm_bytes=total_reclaimable,
            reclaimable_release_events=combined_reclaim_events,
        )

    def _resolve_receipt_projected_by_replica(
        self,
        *,
        phase: str,
        sequence_tokens: int | None,
        batch_per_dp: int | Sequence[int],
        query_tokens: int | None,
        request_views: Sequence[_RequestViewInput] | None,
        request_views_by_replica: Mapping[int, Sequence[_RequestViewInput]] | Sequence[Sequence[_RequestViewInput]] | None,
        sequence_lengths: Sequence[int] | None,
        query_lengths: Sequence[int] | None,
        dp_width: int,
        spans_dp: bool,
    ) -> dict[tuple[int, int], list[_ProjectedStage]]:
        """Resolve projected per-stage cache pools keyed by ``(replica, rank_slot)``."""
        p = self.case.runtime.parallel
        rank_divergent = (
            self.rank_token_owners is not None or int(p.cp or 1) > 1
            or bool(self.cache_state_abi is not None and self.cache_state_abi.kvpp_layer_owner_rank)
        )
        per_rep_specs: dict[int, tuple[tuple[int, int, int, str, int], ...]] = {}
        is_asymmetric_views = False
        if request_views_by_replica is not None:
            is_asymmetric_views = True
            for rep in range(p.dp):
                if isinstance(request_views_by_replica, Mapping):
                    raw_views = request_views_by_replica.get(rep, ())
                else:
                    raw_views = request_views_by_replica[rep] if rep < len(request_views_by_replica) else ()
                specs = self._extract_ragged_request_specs(raw_views, default_phase=phase)
                if specs:
                    per_rep_specs[rep] = specs
        elif request_views is not None:
            specs = self._extract_ragged_request_specs(request_views, default_phase=phase)
            if specs:
                for rep in range(p.dp):
                    per_rep_specs[rep] = specs
        elif sequence_lengths is not None:
            seq_list = [int(s) for s in sequence_lengths]
            if query_lengths is not None:
                q_list = [int(q) for q in query_lengths]
                if len(q_list) != len(seq_list):
                    raise ValueError("memory_receipt_query_lengths_mismatch")
            else:
                default_q = 1 if str(phase or "decode").strip().lower() == "prefill" else self._effective_cache_query_tokens(query_tokens)
                q_list = [default_q] * len(seq_list)
            specs = tuple((max(0, s), max(1, q), 0, "", 0) for s, q in zip(seq_list, q_list, strict=True) if s > 0)
            if specs:
                for rep in range(p.dp):
                    per_rep_specs[rep] = specs

        if per_rep_specs:
            if spans_dp and is_asymmetric_views:
                return self._scatter_dp_cohort_projected(
                    per_rep_specs, dp_width=dp_width, phase=str(phase),
                )
            resolved: dict[tuple[int, int], list[_ProjectedStage]] = {}
            ragged_cache: dict[tuple[tuple[tuple[int, int, int, str, int], ...], int | None], list[_ProjectedStage]] = {}
            for rep, specs in per_rep_specs.items():
                ckey: tuple[tuple[tuple[int, int, int, str, int], ...], int | None]
                if rank_divergent:
                    for local_rk in range(self.width):
                        phys_rk = ((rep % dp_width) * p.pp) * self.width + local_rk if spans_dp else local_rk
                        ckey = (specs, phys_rk)
                        if ckey not in ragged_cache:
                            ragged_cache[ckey] = self._projected_ragged_die_cache_pools(
                                specs, rank=phys_rk, phase=str(phase),
                            )
                        resolved[(rep, local_rk)] = ragged_cache[ckey]
                else:
                    ckey = (specs, None)
                    if ckey not in ragged_cache:
                        ragged_cache[ckey] = self._projected_ragged_die_cache_pools(
                            specs, rank=None, phase=str(phase),
                        )
                    for local_rk in range(self.width):
                        resolved[(rep, local_rk)] = ragged_cache[ckey]
            return resolved

        if sequence_tokens is None:
            return {}
        if isinstance(batch_per_dp, Sequence) and not isinstance(batch_per_dp, (str, bytes)):
            if len(batch_per_dp) != p.dp:
                raise ValueError("memory_receipt_batch_per_dp_length_mismatch")
            batches = [int(v) for v in batch_per_dp]
        else:
            batches = [int(batch_per_dp)] * p.dp
        seq_int = int(sequence_tokens)
        if spans_dp and any(
            batches[rep] != batches[(rep // dp_width) * dp_width]
            for rep in range(p.dp)
        ):
            eff_q = 1 if str(phase or "decode").strip().lower() == "prefill" else self._effective_cache_query_tokens(query_tokens)
            asym_specs = {
                rep: ((seq_int, int(eff_q), 0, "", 0),) * b_int
                for rep, b_int in enumerate(batches) if b_int > 0 and seq_int > 0
            }
            return self._scatter_dp_cohort_projected(
                asym_specs, dp_width=dp_width, phase=str(phase),
            )
        resolved = {}
        cache_by_key: dict[tuple[int, int, int | None, int | None], list[_ProjectedStage]] = {}
        for rep, b_int in enumerate(batches):
            uniform_key: tuple[int, int, int | None, int | None]
            if b_int <= 0:
                continue
            if rank_divergent:
                for local_rk in range(self.width):
                    phys_rk = ((rep % dp_width) * p.pp) * self.width + local_rk if spans_dp else local_rk
                    uniform_key = (seq_int, b_int, query_tokens, phys_rk)
                    if uniform_key not in cache_by_key:
                        cache_by_key[uniform_key] = self._projected_die_cache_pools(
                            seq_int, b_int, query_tokens, rank=phys_rk, phase=str(phase),
                        )[0]
                    resolved[(rep, local_rk)] = cache_by_key[uniform_key]
            else:
                uniform_key = (seq_int, b_int, query_tokens, None)
                if uniform_key not in cache_by_key:
                    cache_by_key[uniform_key] = self._projected_die_cache_pools(
                        seq_int, b_int, query_tokens, rank=None, phase=str(phase),
                    )[0]
                for local_rk in range(self.width):
                    resolved[(rep, local_rk)] = cache_by_key[uniform_key]
        return resolved

    def _projected_host_by_replica(
        self,
        *,
        phase: str,
        sequence_tokens: int | None,
        batch_per_dp: int | Sequence[int],
        query_tokens: int | None,
        request_views: Sequence[_RequestViewInput] | None,
        request_views_by_replica: Mapping[int, Sequence[_RequestViewInput]] | Sequence[Sequence[_RequestViewInput]] | None,
        sequence_lengths: Sequence[int] | None,
        query_lengths: Sequence[int] | None,
    ) -> dict[int, float]:
        """Projected host-DRAM cache bytes per replica when offload tiers are active."""
        if not self.sparse_offload and self.offload["kvc_ddr_ratio"] <= 0.0:
            return {}
        p = self.case.runtime.parallel
        host_map: dict[int, float] = {}
        is_prefill = str(phase or "decode").strip().lower() == "prefill"
        default_q = 1 if is_prefill else self._effective_cache_query_tokens(query_tokens)
        if request_views_by_replica is not None:
            for rep in range(p.dp):
                raw_views = (
                    request_views_by_replica.get(rep, ())
                    if isinstance(request_views_by_replica, Mapping)
                    else (request_views_by_replica[rep] if rep < len(request_views_by_replica) else ())
                )
                specs = self._extract_ragged_request_specs(raw_views, default_phase=phase)
                if specs:
                    host_map[rep] = float(sum(
                        self.host_dram_cache_bytes(s, padded=True, query_tokens=q, phase=str(phase))
                        for s, q, _pt, _pk, _pg in specs if s > 0
                    ))
            return host_map
        if request_views is not None:
            specs = self._extract_ragged_request_specs(request_views, default_phase=phase)
            if specs:
                val = float(sum(
                    self.host_dram_cache_bytes(s, padded=True, query_tokens=q, phase=str(phase))
                    for s, q, _pt, _pk, _pg in specs if s > 0
                ))
                return {rep: val for rep in range(p.dp)}
            return {}
        if sequence_lengths is not None:
            seq_list = [int(s) for s in sequence_lengths]
            q_list = (
                [int(q) for q in query_lengths] if query_lengths is not None
                else [default_q] * len(seq_list)
            )
            val = float(sum(
                self.host_dram_cache_bytes(s, padded=True, query_tokens=q, phase=str(phase))
                for s, q in zip(seq_list, q_list, strict=True) if s > 0
            ))
            return {rep: val for rep in range(p.dp)} if val > 0.0 else {}
        if sequence_tokens is None or int(sequence_tokens) <= 0:
            return {}
        batches = (
            [int(v) for v in batch_per_dp]
            if isinstance(batch_per_dp, Sequence) and not isinstance(batch_per_dp, (str, bytes))
            else [int(batch_per_dp)] * p.dp
        )
        per_req = self.host_dram_cache_bytes(
            int(sequence_tokens), padded=True, query_tokens=default_q, phase=str(phase),
        )
        for rep, b_int in enumerate(batches):
            if b_int > 0:
                host_map[rep] = float(per_req) * float(b_int)
        return host_map

    def _ngram_history_bytes(self, method: str | None = None) -> int:
        runtime = self.case.runtime
        fields = runtime.metadata
        raw_method = entry_value(fields, "spec_method").value_or("") or entry_value(fields, "draft_mode").value_or("") or method
        if raw_method == "ngram_gpu" or (raw_method == "ngram" and entry_value(fields, "model_runner_v2").value_or(True) is not False):
            return 4 * runtime.max_num_seqs * runtime.max_model_len
        return 0

    def _plan_hccl_grants(self, graph: LogicalModelGraph, plan: PhysicalKernelPlan) -> tuple[ResidentGrantEntry, ...]:
        env = (plan.hardware_env.runtime_env.value if plan.hardware_env.runtime_env.present else None)
        if env is None or graph.parallel.world_size == 1 or self._has_communication_override():
            return ()
        parallel = graph.parallel
        groups = {
            (group.group_id.partition(":")[0], rank)
            for _, kernels in plan.kernels_by_rank
            for kernel in kernels
            if (group := (kernel.hccl_group.value if kernel.hccl_group.present else None)) is not None and len(group.ranks) > 1
            for rank in group.ranks
        }
        axes = (
            ("tp", parallel.tp), ("ep", parallel.ep), ("dp", parallel.dp),
            ("pp", parallel.pp), ("pcp", parallel.pcp), ("dcp", parallel.dcp),
        )
        grants: list[ResidentGrantEntry] = []
        for axis, width in axes:
            if width <= 1:
                continue
            ranked_grants = axis == "dp" or (axis == "dcp" and parallel.dcp == parallel.tp and parallel.pcp == 1)
            ranks = tuple(sorted(rank for key, rank in groups if key == axis)) if ranked_grants else (None,)
            backing = f"hccl_comm_buffer:{axis}"
            grants.extend(
                ResidentGrantEntry(
                    backing, "hccl_comm_buffer", backing, allocated_bytes=2 * env.effective_buffsize_bytes(axis),
                    die_id=EMPTY_SLOT if rank is None else Slot.of(rank),
                )
                for rank in ranks
            )
        return tuple(grants)

    def _has_communication_override(self) -> bool:
        return bool(self.policy.communication_buffer_bytes or "communication_buffer_bytes" in self.case.runtime.memory)

    def resident_memory_ledger(
        self,
        graph: LogicalModelGraph,
        plan: PhysicalKernelPlan,
        requests_by_replica: Mapping[int, Sequence[RequestView]],
        *,
        scheduled_by_die: Mapping[int, Sequence[ScheduledLeafMemory]] | None = None,
        observed_graph_pool_bytes: Mapping[int, int] | None = None,
        speculative_policy: SpeculativeExecutionPolicy | None = None,
        resident_base_bytes: int | None = None,
        verify_node_hbm_bytes: int | None = None,
    ) -> ResidentMemoryLedger:
        """Bill the step, optionally using a measured pre-verify baseline and per-node cost."""
        speculative = speculative_policy or self.speculative_policy
        if (resident_base_bytes is None) != (verify_node_hbm_bytes is None):
            raise ValueError("mtp_verify_requires_resident_base_and_node_bytes")
        verify_bytes = 0
        verify_width = 0
        if graph.phase in {"decode", "mixed"}:
            if speculative is not None and speculative.method == "mtp":
                verify_width = speculative.verify_query_tokens
            elif graph.speculative.method == "mtp":
                verify_width = graph.speculative.verify_width
        if resident_base_bytes is not None:
            if (type(resident_base_bytes) is not int or resident_base_bytes < 0
                    or type(verify_node_hbm_bytes) is not int or verify_node_hbm_bytes < 0 or verify_width <= 1):
                raise ValueError("invalid_mtp_verify_hbm_geometry")
            verify_bytes = (verify_width - 1) * verify_node_hbm_bytes
        views_by_replica = requests_by_replica
        if resident_base_bytes is None and speculative is not None and speculative.verify_tree_non_root_nodes and verify_width:
            views_by_replica = {
                replica: tuple(
                    replace(view, global_q_len=max(view.global_q_len, verify_width))
                    if view.phase == "decode" and not view.padding and view.draft_verify else view
                    for view in views
                )
                for replica, views in requests_by_replica.items()
            }
        query = max((sum(max(view.global_q_len, view.logical_q_len + view.draft_proposal_tokens)
                         for view in views if not view.padding)
                     for views in views_by_replica.values()), default=0)
        _RECEIPT_OWNED_PERSISTENT_ROLES = frozenset({
            "model_weight", "embedding_weight", "norm_gamma", "kv_cache", "step_input",
        })
        persistent_grants = tuple(
            ResidentGrantEntry(
                buffer.buffer_id, buffer.role, buffer.buffer_id,
                allocated_bytes=buffer.layout.physical_bytes, die_id=Slot.of(buffer.rank),
            )
            for buffer in plan.persistent_buffers
            if buffer.role not in _RECEIPT_OWNED_PERSISTENT_ROLES
        )
        history = self._ngram_history_bytes(graph.speculative.method)
        if history:
            persistent_grants += (ResidentGrantEntry(
                "ngram_history", "ngram_history", "ngram_history", allocated_bytes=history,
            ),)
        receipt = self.resident_memory_receipt(
            sequence_tokens=graph.context_tokens + graph.prompt_tokens,
            batch_per_dp=graph.batch_size,
            query_tokens=max(query, verify_width) if resident_base_bytes is None else query,
            phase=graph.phase, request_views_by_replica=views_by_replica,
            extra_grants=(*persistent_grants, *self._plan_hccl_grants(graph, plan)),
        )
        captured = (
            plan.feature_plan.value.capture.capture_mode != "NONE" if plan.feature_plan.present
            else self.case.runtime.graph_capture_mode in {"full", "piecewise"}
        )
        return self.ledger_from_receipt(
            receipt, cache=graph.checkpoint_quant.cache_state_abi, hardware=plan.hardware_env,
            persistent_grants=persistent_grants, scheduled_by_die=scheduled_by_die,
            captured=captured, observed_graph_pool_bytes=observed_graph_pool_bytes,
            resident_base_bytes=resident_base_bytes, verify_bytes=verify_bytes,
        )

    def ledger_from_receipt(
        self, receipt: ResidentMemoryReceipt, *, cache: CacheDtypeBinding | None = None,
        hardware: ResolvedHardwareEnv | None = None, persistent_grants: Sequence[ResidentGrantEntry] = (),
        scheduled_by_die: Mapping[int, Sequence[ScheduledLeafMemory]] | None = None,
        captured: bool = False, observed_graph_pool_bytes: Mapping[int, int] | None = None,
        resident_base_bytes: int | None = None, verify_bytes: int = 0,
    ) -> ResidentMemoryLedger:
        """Convert physical per-die backing receipts to the common capacity ledger."""
        cache = cache or self.cache_state_abi
        engram_mode: Literal["device_hbm", "uva_gather", "pinned_staging"]
        if cache is not None and cache.engram_residency == "host_pinned":
            engram_mode = "pinned_staging"
        elif (cache is not None and cache.engram_residency == "host_uva") or self.case.runtime.engram_cpu_offload:
            engram_mode = "uva_gather"
        else:
            engram_mode = "device_hbm"
        policy = OffloadPolicySpec(
            kvc_hbm_ratio=self.kvc_hbm_ratio, kvc_ddr_ratio=self.offload["kvc_ddr_ratio"],
            kvc_ssd_ratio=self.offload["kvc_ssd_ratio"], expert_hbm_ratio=1 - self.offload["expert_ddr_ratio"],
            expert_ddr_ratio=self.offload["expert_ddr_ratio"], engram_cpu_offload=engram_mode != "device_hbm",
            engram_transfer_mode=engram_mode,
        )
        explicit_pool = "graph_pool_bytes" in self.case.runtime.memory or bool(self.policy.graph_pool_bytes)
        workspace_peaks: dict[int, tuple[Sequence[ScheduledLeafMemory], TransientWorkspacePeak]] = {}
        dies = tuple(
            self._resident_die_ledger(
                row, cache, hardware, persistent_grants, receipt.vision_accounting,
                None if scheduled_by_die is None else scheduled_by_die.get(row.die_id, ()),
                captured, explicit_pool,
                None if observed_graph_pool_bytes is None else observed_graph_pool_bytes.get(row.die_id),
                observed_graph_pool_bytes is not None,
                resident_base_bytes, verify_bytes,
                workspace_peaks,
            )
            for row in receipt.dies
        )
        def headroom(index: int) -> int:
            die = dies[index]
            return die.usable_hbm_budget_bytes - max(die.total_used_bytes, die.load_peak_bytes)

        index = min(range(len(dies)), key=headroom)
        return ResidentMemoryLedger(dies, policy, index, all(d.fits_hbm for d in dies))

    def _resident_die_ledger(
        self, row: DieResidentReceipt, cache: CacheDtypeBinding | None, hw: ResolvedHardwareEnv | None,
        persistent_grants: Sequence[ResidentGrantEntry], vision_scope: str,
        scheduled: Sequence[ScheduledLeafMemory] | None, captured: bool,
        explicit_pool: bool, observed_pool: int | None, observed_profile_supplied: bool, resident_base_bytes: int | None, verify_bytes: int,
        workspace_peaks: dict[int, tuple[Sequence[ScheduledLeafMemory], TransientWorkspacePeak]],
    ) -> DieResidentMemoryLedger:
        persistent_ids = {grant.grant_id for grant in persistent_grants}
        roles: dict[str, int] = {}
        domains = []
        known = {
            "gdn_prefill_checkpoint_workspace", "hccl_comm_buffer", "aclgraph_pool", "ngram_history",
            "megamoe_symbuf", "c8_static_channel_scale", "allocator_fragmentation", "recurrent_snapshot",
        }
        for grant in row.grants:
            category = grant.category
            if category == "hccl_comm_buffer":
                domains.append(grant.physical_backing_id.partition(":")[2])
            if category in known or grant.grant_id in persistent_ids:
                roles[category] = roles.get(category, 0) + grant.billed_once_bytes

        provenance: BufferProvenance
        configured_pool = int(round(self.policy.graph_pool_bytes))
        if explicit_pool:
            capture_pool, provenance = configured_pool, "explicit_override"
        elif observed_pool is not None:
            if type(observed_pool) is not int or observed_pool < 0:
                raise LeafCapacityError(f"aclgraph_pool_invalid:die{row.die_id}")
            capture_pool, provenance = observed_pool, "observed_profile"
        elif "aclgraph_pool" in roles:
            capture_pool, provenance = roles["aclgraph_pool"], "observed_profile"
        elif captured and observed_profile_supplied:
            raise LeafCapacityError(f"aclgraph_pool_unresolved:die{row.die_id}")
        elif captured:
            capture_pool, provenance = 0, "unresolved"
        else:
            capture_pool, provenance = 0, "disabled"

        env = (hw.runtime_env.value if hw.runtime_env.present else None) if hw is not None else None
        if scheduled is None:
            workspace = TransientWorkspacePeak(row.workspace_bytes)
        elif hw is None:
            raise LeafCapacityError("leaf_capacity_hardware_required")
        elif type(scheduled) is not tuple:
            workspace = transient_workspace_peak(hw, scheduled)
        else:
            identity = id(scheduled)
            if identity not in workspace_peaks:
                workspace_peaks[identity] = scheduled, transient_workspace_peak(hw, scheduled)
            workspace = workspace_peaks[identity][1]
        fragmentation = roles.get("allocator_fragmentation", 0)
        if scheduled is not None and hw is not None and not fragmentation:
            fragmentation = _scheduled_fragmentation(hw, scheduled, workspace)
        explicit_comm = int(round(self.policy.communication_buffer_bytes))
        static_scales = roles.get("c8_static_channel_scale", 0)
        persistent = PersistentBufferBudget(
            gdn_prefill_checkpoint_workspace_bytes=roles.get("gdn_prefill_checkpoint_workspace", 0),
            hccl_comm_buffer_bytes=roles.get("hccl_comm_buffer", 0) + explicit_comm,
            hccl_buffsize_mib_configured=env.hccl_buffsize_mib if env is not None else 0,
            hccl_active_domains=tuple(sorted(set(domains))),
            aclgraph_pool_bytes=capture_pool,
            aclgraph_pool_provenance=provenance,
            ngram_history_bytes=roles.get("ngram_history", 0),
            megamoe_symbuf_bytes=roles.get("megamoe_symbuf", 0),
            static_kv_scale_bytes=static_scales,
            runtime_overhead_bytes=row.reserve_bytes - configured_pool - explicit_comm
            + sum(amount for role, amount in roles.items() if role not in known),
            allocator_fragmentation_bytes=fragmentation,
        )
        placement = self._weights_on_die(row.replica, row.stage, row.rank, include_vision=vision_scope == "full_checkpoint")
        engram_host = sum(w.host_bytes for w in placement.allocations if w.term.category in {"engram_table", "ple_table"})
        engram_hbm = sum(w.hbm_bytes for w in placement.allocations if w.term.category in {"engram_table", "ple_table"})
        expert_host = sum(w.host_bytes for w in placement.allocations) - engram_host
        scales = sum(w.hbm_bytes - w.hbm_payload_bytes for w in placement.allocations
                     if w.term.source_owned and not w.is_vision and w.term.category not in {"engram_table", "ple_table"})
        weights = WeightResidencyBreakdown(
            row.checkpoint_weight_bytes - engram_hbm - scales, 0, scales,
            row.prepared_weight_bytes, 0, row.vision_weight_bytes, engram_hbm, engram_host,
            expert_weight_host_bytes=expert_host, load_peak_extra_bytes=row.prepared_load_peak_bytes,
        )
        model = self.case.model
        kv_plane: StatePlaneKind = "mla_latent" if any(layer.attention == "mla" for layer in model.layer_plans) else "gqa_kv"
        layer_owners = cache.kvpp_layer_owner_rank if cache is not None else ()
        owned_layer_count = sum(
            stage == row.stage and owner == row.rank
            for stage, owner in zip(self.layer_stage, layer_owners, strict=True)
        ) if layer_owners else 0
        if cache is not None:
            kv_dtype = cache.main_kv_dtype
        else:
            raw_kv_dtype = (
                model.quant.value.kv_dtype
                if model.quant.present and model.quant.value.kv_dtype
                else model.kv_dtype
            )
            kv_dtype = (
                DTypeCode.INT4
                if raw_kv_dtype.strip().lower() == "turboquant_4bit_nc"
                else parse_dtype_code(raw_kv_dtype)
            )
        idx_dtype = (cache.index_cache_dtype.value if cache.index_cache_dtype.present else None) if cache is not None else None
        ssm_dtype = (
            cache.mamba_ssm_state_dtype
            if cache is not None and isinstance(cache.mamba_ssm_state_dtype, DTypeCode)
            else DTypeCode.FP32
        )
        snapshot_bytes = roles.get("recurrent_snapshot", 0)
        ssd_backings: dict[tuple[str, int], int] = {}
        for grant in row.grants:
            if grant.tier == "ssd" and grant.lifetime != "load_peak_only":
                key = grant.physical_backing_id, grant.generation
                ssd_backings[key] = max(ssd_backings.get(key, 0), grant.allocated_bytes, grant.runtime_bytes)
        state = MultiPlaneStateBudget((
            StatePlaneResidency(
                kv_plane, kv_dtype, row.kv_cache_allocated_bytes - static_scales,
                row.kv_cache_valid_bytes - static_scales, max(0, row.host_dram_bytes - engram_host - expert_host),
                ssd_bytes=sum(ssd_backings.values()), hbm_staging_bytes=row.staging_bytes,
                page_block_tokens=cache.kv_block_size_tokens if cache is not None else self.case.runtime.kv_block_size,
                owned_layer_count=owned_layer_count,
            ),
            StatePlaneResidency("index_k", idx_dtype if idx_dtype is not None else kv_dtype,
                                row.index_cache_allocated_bytes, row.index_cache_valid_bytes),
            # The reserved checkpoint pool is the unoccupied part of the recurrent allocation.
            StatePlaneResidency("ssm_state", ssm_dtype,
                                row.recurrent_state_bytes + snapshot_bytes, row.recurrent_state_bytes),
        ), row.draft_cache_bytes)
        previous_persistent = row.reserve_bytes + sum(roles.values()) - snapshot_bytes
        previous_workspace = row.simultaneous_peak_hbm_bytes - weights.resident_hbm_total_bytes - state.total_hbm_bytes - previous_persistent
        workspace = replace(workspace, peak_hbm_bytes=workspace.peak_hbm_bytes + previous_workspace - row.workspace_bytes)
        total = weights.resident_hbm_total_bytes + state.total_hbm_bytes + persistent.total_bytes + workspace.peak_hbm_bytes
        if resident_base_bytes is not None:
            baseline_delta = resident_base_bytes - (total - snapshot_bytes)
            if baseline_delta < 0:
                raise LeafCapacityError(f"mtp_resident_base_below_known_residency:die{row.die_id}")
            persistent = replace(persistent, runtime_overhead_bytes=persistent.runtime_overhead_bytes + baseline_delta)
            kv = state.planes[0]
            state = replace(state, planes=(replace(kv, allocated_hbm_bytes=kv.allocated_hbm_bytes + verify_bytes),
                                           *state.planes[1:]))
            total += baseline_delta + verify_bytes
        load = row.load_peak_hbm_bytes
        installed = (hw.installed_hbm_bytes if hw is not None else
                     self._stage_dies(row.replica, row.stage)[row.rank].hbm_bytes)
        budget = min(int(installed * hw.usable_hbm_ratio), row.usable_hbm_bytes) if hw is not None else row.usable_hbm_bytes
        return DieResidentMemoryLedger(
            row.replica, row.stage, row.rank, row.die_id, installed, budget,
            weights, state, persistent, workspace, total, load, budget - total, max(total, load) <= budget,
        )

    def resident_memory_receipt(
        self,
        *,
        scenario: str = "",
        phase: str = "decode",
        occurrence: str = "steady",
        sequence_tokens: int | None = None,
        batch_per_dp: int | Sequence[int] = 0,
        query_tokens: int | None = None,
        request_views: Sequence[_RequestViewInput] | None = None,
        request_views_by_replica: Mapping[int, Sequence[_RequestViewInput]] | Sequence[Sequence[_RequestViewInput]] | None = None,
        sequence_lengths: Sequence[int] | None = None,
        query_lengths: Sequence[int] | None = None,
        vision_accounting: str | None = None,
        prepared_weights: Sequence[PreparedWeightSpec] = (),
        extra_grants: Sequence[ResidentGrantEntry] = (),
        allocation_context_digest: str = "",
    ) -> ResidentMemoryReceipt:
        """[Cohesive-Pipeline] Settle projected and live allocations into the per-die receipt."""
        p = self.case.runtime.parallel
        if self._has_communication_override():
            extra_grants = tuple(grant for grant in extra_grants if grant.category != "hccl_comm_buffer")
        history = self._ngram_history_bytes()
        if history and not any(grant.category == "ngram_history" for grant in extra_grants):
            extra_grants = (*extra_grants, ResidentGrantEntry(
                "ngram_history", "ngram_history", "ngram_history", allocated_bytes=history,
            ))
        vis_scope = vision_accounting or self.vision_accounting
        if vis_scope not in VISION_ACCOUNTING_SCOPES:
            raise ValueError(f"vision_accounting_invalid:{vis_scope!r}")
        combined_prepared = list(self._prepared_weights.values())
        known_ids = set(self._prepared_weights)
        for spec in prepared_weights:
            if spec.allocation_id not in known_ids:
                combined_prepared.append(spec)
                known_ids.add(spec.allocation_id)
        prep_persist, prep_load, prep_grants = self._stage_prepared_weight_totals(combined_prepared)
        hbm_live, host_live = self._state_usage()
        request_ranks = self._request_usage_ranks()
        staging_ranks = self._staging_usage_ranks()
        req_recl_ranks, req_recl_events = self._request_reclaimable_usage_and_events()
        non_req_backings = self._collect_non_request_backings()
        dp_width = max(1, int(p.dcp_dp_width or 1))
        spans_dp = bool(p.cp_spans_dp) and dp_width > 1 and self.rank_token_owners is None
        projected_map = self._resolve_receipt_projected_by_replica(
            phase=str(phase),
            sequence_tokens=sequence_tokens,
            batch_per_dp=batch_per_dp,
            query_tokens=query_tokens,
            request_views=request_views,
            request_views_by_replica=request_views_by_replica,
            sequence_lengths=sequence_lengths,
            query_lengths=query_lengths,
            dp_width=dp_width,
            spans_dp=spans_dp,
        )
        proj_host_map = self._projected_host_by_replica(
            phase=str(phase),
            sequence_tokens=sequence_tokens,
            batch_per_dp=batch_per_dp,
            query_tokens=query_tokens,
            request_views=request_views,
            request_views_by_replica=request_views_by_replica,
            sequence_lengths=sequence_lengths,
            query_lengths=query_lengths,
        )
        live_pool_map = (
            self._live_die_cache_pools(
                default_phase=str(phase), dp_width=dp_width, spans_dp=spans_dp,
            )
            if len(projected_map) < p.dp * self.width else {}
        )
        shared_grants: dict[int, list[ResidentGrantEntry]] = {}
        for row in self.storage_pool_residency():
            if row.pool == HBM:
                continue
            grants = shared_grants.setdefault(row.replica, [])
            tier = "ssd" if row.pool == SSD_NVME else row.pool.value
            if row.bounce_peak_bytes:
                key = f"bounce_buffer:{row.pool.value}:{row.replica}"
                grants.append(ResidentGrantEntry(
                    key, "bounce_buffer", key, tier=tier, allocated_bytes=row.bounce_peak_bytes,
                    billed_once_bytes=row.bounce_peak_bytes,
                ))
            if row.pool != HOST_DRAM and row.resident_bytes:
                key = f"storage_pool:{row.pool.value}:{row.replica}"
                size = round(row.resident_bytes)
                grants.append(ResidentGrantEntry(
                    key, "storage_pool", key, tier=tier, allocated_bytes=size,
                    billed_once_bytes=size,
                ))
        dies: list[DieResidentReceipt] = []
        for replica in range(p.dp):
            for stage in range(p.pp):
                stage_dies = self._stage_dies(replica, stage)
                host_req = (
                    self._memfabric_host_backing_bytes(proj_host_map[replica])
                    + self._bounce_peaks.get(_StoragePoolLocation(HOST_DRAM, replica), 0)
                    if replica in proj_host_map else host_live[replica]
                )
                for rank in range(self.width):
                    proj_stages = projected_map.get((replica, rank))
                    projected = proj_stages[stage] if proj_stages is not None else None
                    live_stages = live_pool_map.get((replica, rank)) if projected is None else None
                    live_pool = live_stages[stage] if live_stages is not None else None
                    dyn_live_b = int(round(hbm_live[replica][stage][rank]))
                    dyn_peak_b = max(
                        dyn_live_b,
                        int(round(self.peak_rank[replica][stage][rank])),
                        int(round(self._domain_peak_hbm(replica, stage, rank))),
                    )
                    weights = self._weights_on_die(replica, stage, rank, include_vision=vis_scope == "full_checkpoint")
                    vision = sum(w.hbm_bytes for w in weights.allocations if w.is_vision)
                    runtime_prepared = sum(w.hbm_bytes for w in weights.allocations if not w.term.source_owned and not w.is_vision)
                    die_obj = stage_dies[rank]
                    die_id = int(die_obj.rank)
                    snapshot_bytes = self._recurrent_snapshot_bytes(replica, stage, rank)
                    cache_pool = projected if projected is not None else live_pool
                    ssd_bytes = cache_pool["proj_ssd"] if cache_pool is not None else 0
                    die_extra = tuple(
                        g for g in extra_grants if _grant_applies_to_die(g, replica, stage, rank, die_id)
                    )
                    if stage == 0 and rank == 0:
                        die_extra += tuple(shared_grants.get(replica, ()))
                    if snapshot_bytes:
                        snapshot_id = f"recurrent_snapshot:die{die_id}"
                        die_extra += (ResidentGrantEntry(snapshot_id, "recurrent_snapshot", snapshot_id,
                                                         allocated_bytes=snapshot_bytes),)
                    if ssd_bytes:
                        ssd_id = f"kv_cache_ssd:die{die_id}"
                        die_extra += (ResidentGrantEntry(ssd_id, "kv_cache_ssd", ssd_id, tier="ssd",
                                                         allocated_bytes=ssd_bytes),)
                    dies.append(self._build_die_receipt(
                        replica=replica, stage=stage, rank=rank, die_obj=die_obj,
                        ckpt_b=weights.hbm_bytes - vision - runtime_prepared, vision_b=vision,
                        term_prep_b=runtime_prepared,
                        prep_persist_b=prep_persist[stage], prep_load_b=prep_load[stage],
                        stage_prep_grants=prep_grants[stage], extra_grants=die_extra,
                        projected=projected, live_pool=live_pool,
                        dyn_live_b=dyn_live_b, dyn_peak_b=dyn_peak_b,
                        req_b=int(round(request_ranks[replica][stage][rank])),
                        stg_b=int(round(staging_ranks[replica][stage][rank])),
                        host_b=round(host_req) + sum(w.host_bytes for w in weights.allocations),
                        die_backings=non_req_backings[replica][stage][rank],
                        req_reclaimable_b=req_recl_ranks[replica][stage][rank],
                        req_reclaim_events=req_recl_events[replica][stage][rank],
                    ))
        return ResidentMemoryReceipt(
            scenario=scenario or str(self.case.model.name),
            phase=str(phase),
            occurrence=str(occurrence),
            vision_accounting=vis_scope,
            dies=tuple(dies),
            allocation_context_digest=str(allocation_context_digest),
        )

    def _component_layer_counts_and_kinds(self) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
        """Derive per-stage active layer counts and structural kind labels per component."""
        model = self.case.model
        p = self.case.runtime.parallel
        pp = max(1, int(p.pp))
        counts: dict[str, list[int]] = {}
        kinds: dict[str, str] = {}

        def _bump(comp: str, st: int, kind: str) -> None:
            row = counts.setdefault(comp, [0] * pp)
            row[st] += 1
            kinds.setdefault(comp, kind)

        for plan in model.layer_plans:
            st = self.layer_stage[plan.index] if plan.index < len(self.layer_stage) else pp - 1
            if plan.attention == "mla" and plan.cache_kind == "dense":
                _bump("mla_kv", st, "MLA Latent KV")
            elif plan.attention in {"gqa", "projection_only"} and not (0 <= plan.kv_owner_layer_id < plan.index):
                _bump("gqa_kv", st, "GQA K/V")
            if int(plan.window or 0) > 0 and plan.attention == "mla":
                _bump("window", st, "Sliding-Window KV")
            if plan.owns_long_kv and plan.cache_kind == "window_compressed":
                _bump("compressed_kv", st, "Compressed Long KV")
            if plan.owns_index_k:
                _bump("index_k", st, "Sparse Indexer K")
                if int(plan.index_kpool or 0) > 0:
                    _bump("index_pool_tail", st, "KeyPool Ring Tail")
            if int(plan.compressor_state_rows or 0) > 0:
                _bump("compressor_state", st, "C2 Compressor Ring")
            if plan.attention in {"linear", "kda", "gdn"}:
                _bump("recurrent_state", st, "Linear Recurrent SSM")
                _bump("conv_state", st, "Causal Conv1D State")
                _bump("replay_records", st, "RecoverSSM Replay Records")
                _bump("state_transient", st, "RecoverSSM Transient")
        engram = (model.engram.value if model.engram.present else None)
        if engram is not None:
            for table in engram.tables:
                if 0 <= table.layer_id < len(self.layer_stage):
                    _bump("ple_conv_state", self.layer_stage[table.layer_id], "PLE Conv1D State")
        if self.draft_kind and model.auxiliary.present:
            from mindie_agent.sim.catalog.draft import optional_draft_spec
            draft = optional_draft_spec(model, self.draft_kind)
            for _ in range(max(1, int(draft.layers))):
                _bump("draft_kv", pp - 1, f"Draft KV ({draft.attention_kind.upper()})")
                _bump("draft_state", pp - 1, "Draft Recurrent State")
        c8_stages = tuple(self.c8_static_channel_scale_by_stage)
        for st, val in enumerate(c8_stages):
            if val > 0:
                gqa_cnt = counts.get("gqa_kv", [0] * pp)[st]
                counts.setdefault("c8_static_channel_scale", [0] * pp)[st] = gqa_cnt
                kinds.setdefault("c8_static_channel_scale", "GQA Static C8 Channel Scales (Fixed/Die)")
        kinds.setdefault("page_group_reserve", "Hybrid Pool / Page-Group Reserve")
        kinds.setdefault("page_metadata", "Page Table Metadata")
        kinds.setdefault("dcp_dp_cohort_kv", "DCP DP-Cohort Shared KV")
        kinds.setdefault("dcp_dp_cohort_index", "DCP DP-Cohort Shared Indexer K")
        kinds.setdefault("dcp_dp_cohort_draft", "DCP DP-Cohort Shared Draft KV")
        return {k: tuple(v) for k, v in counts.items()}, kinds

    def cache_ledger_projection(
        self,
        *,
        scenario: str = "",
        phase: str = "decode",
        occurrence: str = "steady",
        sequence_tokens: int,
        batch_per_dp: int,
        query_tokens: int | None = None,
        vision_accounting: str | None = None,
        prepared_weights: Sequence[PreparedWeightSpec] = (),
        extra_grants: Sequence[ResidentGrantEntry] = (),
    ) -> CacheLedgerProjection:
        """Build authoritative ``ResidentMemoryReceipt`` paired with exact per-component integers."""
        from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE

        p = self.case.runtime.parallel
        seq = max(0, int(sequence_tokens))
        b_int = max(0, int(batch_per_dp))
        receipt = self.resident_memory_receipt(
            scenario=scenario,
            phase=phase,
            occurrence=occurrence,
            sequence_tokens=seq if b_int > 0 else None,
            batch_per_dp=b_int,
            query_tokens=query_tokens,
            vision_accounting=vision_accounting,
            prepared_weights=prepared_weights,
            extra_grants=extra_grants,
        )
        rank_divergent = self.rank_token_owners is not None or int(p.cp or 1) > 1
        dp_width = max(1, int(p.dcp_dp_width or 1))
        spans_dp = bool(p.cp_spans_dp) and dp_width > 1 and self.rank_token_owners is None
        bottleneck_ranks: list[int] = []
        stage_comp_batch: list[dict[str, int]] = []
        stage_comp_per_req: list[dict[str, float]] = []
        hybrid_receipt: HybridPoolReceipt | None = None
        cached_uniform: list[_ProjectedStage] | None = None

        def pressure(die: DieResidentReceipt) -> tuple[int, int]:
            return die.simultaneous_peak_hbm_bytes, die.simultaneous_live_hbm_bytes

        for st in range(p.pp):
            st_dies = [d for d in receipt.dies if d.stage == st]
            if st_dies:
                best_die = max(st_dies, key=pressure)
                best_rk = int(best_die.rank)
                phys_rk = (
                    ((int(best_die.replica) % dp_width) * p.pp) * self.width + best_rk
                    if spans_dp else best_rk
                )
            else:
                def rank_live(rank: int, stage: int = st) -> int:
                    return receipt.die_receipt(0, stage, rank).simultaneous_live_hbm_bytes

                best_rk = max(range(self.width), key=rank_live)
                phys_rk = best_rk
            bottleneck_ranks.append(best_rk)
            if seq <= 0 or b_int <= 0:
                c8_b = int(self.c8_static_channel_scale_by_stage[st])
                stage_comp_batch.append({"c8_static_channel_scale": c8_b} if c8_b > 0 else {})
                stage_comp_per_req.append({"c8_static_channel_scale": 0.0} if c8_b > 0 else {})
                continue
            if rank_divergent:
                rank_stages, h_rec = self._projected_die_cache_pools(
                    seq, b_int, query_tokens, rank=phys_rk, phase=str(phase),
                )
                entry = rank_stages[st]
                if hybrid_receipt is None and h_rec is not None:
                    hybrid_receipt = h_rec
            else:
                if cached_uniform is None:
                    cached_uniform, hybrid_receipt = self._projected_die_cache_pools(
                        seq, b_int, query_tokens, rank=None, phase=str(phase),
                    )
                entry = cached_uniform[st]
            stage_comp_batch.append(dict(entry["components_batch"]))
            stage_comp_per_req.append(dict(entry["components_per_req"]))

        layer_counts, kinds = self._component_layer_counts_and_kinds()
        raw_block = max(1, int(self.case.runtime.kv_block_size or DEFAULT_CACHE_BLOCK_SIZE))
        norm_block = (
            int(hybrid_receipt.contract.normalized_block_size)
            if hybrid_receipt is not None else raw_block
        )
        return CacheLedgerProjection(
            receipt=receipt,
            bottleneck_rank_by_stage=tuple(bottleneck_ranks),
            per_stage_component_batch_bytes=tuple(stage_comp_batch),
            per_stage_component_per_req_bytes=tuple(stage_comp_per_req),
            active_layers_by_component=layer_counts,
            cache_kind_by_component=kinds,
            fixed_per_die_components=frozenset({"c8_static_channel_scale"}),
            normalized_block_size=norm_block,
            uses_hybrid_pool=hybrid_receipt is not None,
        )

    def evaluate_space_time_tradeoff(
        self,
        *,
        mechanism: SpaceTimeMechanism,
        delta_hbm_bytes: int,
        delta_step_ms: float = 0.0,
        delta_concurrency_per_dp: int = 0,
        delta_tps_per_die: float = 0.0,
        replica: int = 0,
        stage: int | None = None,
        rank: int | None = None,
    ) -> SpaceTimeTradeoffSpec:
        """Evaluate a space-time trade-off against the authoritative free HBM headroom."""
        headroom = self.free_hbm_headroom_bytes(replica=replica, stage=stage, rank=rank)
        direction: SpaceTimeDirection = "space_for_time" if int(delta_hbm_bytes) >= 0 else "time_for_space"
        feasible = bool(int(delta_hbm_bytes) <= headroom)
        return SpaceTimeTradeoffSpec(
            direction=direction,
            mechanism=mechanism,
            delta_hbm_bytes=int(delta_hbm_bytes),
            free_hbm_headroom_bytes=int(headroom),
            delta_step_ms=float(delta_step_ms),
            delta_concurrency_per_dp=int(delta_concurrency_per_dp),
            delta_tps_per_die=float(delta_tps_per_die),
            feasible_under_hbm_and_sla=feasible,
        )
