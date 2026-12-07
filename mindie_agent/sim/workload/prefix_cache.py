# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-instance prefix residency, physical page leases and PD handoff."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Literal

from mindie_agent.sim.ir.memory_ledger import RankKVPageLease
from mindie_agent.sim.ir.workload_distribution import (
    CacheOwnershipSpec,
    HandoffDemand,
    PrefixLineage,
    RecurrentStateSnapshot,
)

__all__ = [
    "CacheCustody", "PrefixCacheAdmission", "PrefixCacheEviction", "PrefixCacheHandoffResult",
    "PrefixCacheLeaseTable", "PrefixCacheLookup", "PrefixCacheModel", "PrefixCachePageTime",
    "RecurrentSnapshotAdmission",
]

CacheCustody = tuple[str, int, int]
_PageKey = tuple[str, str, str]
_RecurrentRequirement = tuple[str, str]
_SnapshotKey = tuple[_PageKey, _RecurrentRequirement, int]
_RecurrentRejection = Literal["recurrent_snapshot_capacity_zero", "recurrent_snapshot_missing"]


@dataclass(frozen=True, slots=True)
class PrefixCacheLookup:
    custody: CacheCustody
    generation: int
    hit_pages: int
    first_replayed_token: int
    recurrent_snapshots: tuple[RecurrentStateSnapshot, ...] = ()
    rejection_reason: _RecurrentRejection | None = None


@dataclass(frozen=True, slots=True)
class PrefixCacheEviction:
    block_hash: str
    physical_page_id: int
    generation: int


@dataclass(frozen=True, slots=True)
class PrefixCacheAdmission:
    lookup: PrefixCacheLookup
    leases: tuple[RankKVPageLease, ...] = ()
    evictions: tuple[PrefixCacheEviction, ...] = ()
    rejection_reason: Literal["insufficient_unpinned_capacity"] | None = None
    lease_generation: int | None = None


@dataclass(frozen=True, slots=True)
class RecurrentSnapshotAdmission:
    accepted: bool
    evicted_snapshot_keys: tuple[str, ...] = ()
    rejection_reason: Literal["capacity_zero", "invalid_snapshot", "prefix_not_pinned", "snapshot_exceeds_budget"] | None = None


@dataclass(frozen=True, slots=True)
class PrefixCachePageTime:
    through_ms: float
    active_page_ms_per_rank: float
    inactive_page_ms_per_rank: float

    @property
    def resident_page_ms_per_rank(self) -> float:
        return self.active_page_ms_per_rank + self.inactive_page_ms_per_rank


@dataclass(frozen=True, slots=True)
class PrefixCacheLeaseTable:
    custody: CacheCustody
    generation: int
    active_leases: tuple[tuple[str, tuple[RankKVPageLease, ...]], ...]
    inactive_shared_pages_per_rank: int
    hit_pages_per_rank: int
    requested_pages_per_rank: int
    recurrent_snapshots_per_rank: int
    recurrent_snapshot_hbm_bytes_per_rank: int
    page_time: PrefixCachePageTime

    @property
    def hit_rate(self) -> float:
        return self.hit_pages_per_rank / self.requested_pages_per_rank if self.requested_pages_per_rank else 0.0


@dataclass(frozen=True, slots=True)
class PrefixCacheHandoffResult:
    demand: HandoffDemand | None = None
    uncovered_page_spans: tuple[tuple[int, int], ...] = ()
    rejection_reason: Literal["source_not_pinned", "incompatible_rank_geometry", "terminal_state_missing"] | None = None


@dataclass(slots=True)
class _Page:
    physical_id: int
    pins: int = 1


@dataclass(frozen=True, slots=True)
class _ActiveRequest:
    lineage: PrefixLineage
    prompt_tokens: int
    page_keys: tuple[_PageKey | None, ...]
    leases: tuple[RankKVPageLease, ...]
    hybrid: bool


@dataclass(slots=True)
class _Pool:
    owner: CacheOwnershipSpec
    shared: OrderedDict[_PageKey, _Page] = field(default_factory=OrderedDict)
    snapshots: OrderedDict[_SnapshotKey, RecurrentStateSnapshot] = field(default_factory=OrderedDict)
    active: dict[str, _ActiveRequest] = field(default_factory=dict)
    free_page_ids: list[int] = field(default_factory=list)
    next_page_id: int = 0
    generation: int = 0
    private_pages: int = 0
    active_pages: int = 0
    hit_pages: int = 0
    requested_pages: int = 0
    through_ms: float = 0.0
    active_page_ms: float = 0.0
    inactive_page_ms: float = 0.0

    @property
    def custody(self) -> CacheCustody:
        return self.owner.pool_id, self.owner.instance_id, self.owner.dp_replica

    @property
    def inactive_pages(self) -> int:
        return len(self.shared) + self.private_pages - self.active_pages

    def advance_time(self, now_ms: float | None) -> None:
        if now_ms is None:
            return
        if not math.isfinite(now_ms) or now_ms < self.through_ms:
            raise ValueError("cache_time_must_be_finite_and_monotonic")
        elapsed = now_ms - self.through_ms
        self.active_page_ms += elapsed * self.active_pages
        self.inactive_page_ms += elapsed * self.inactive_pages
        self.through_ms = now_ms

    def allocate_page_id(self) -> int:
        if self.free_page_ids:
            return heappop(self.free_page_ids)
        page_id = self.next_page_id
        self.next_page_id += 1
        return page_id

    def evict(self, key: _PageKey) -> PrefixCacheEviction:
        page = self.shared.pop(key)
        heappush(self.free_page_ids, page.physical_id)
        for snapshot_key in tuple(self.snapshots):
            if snapshot_key[0] == key:
                del self.snapshots[snapshot_key]
        self.generation += 1
        return PrefixCacheEviction(key[-1], page.physical_id, self.generation)


def _lineage_keys(lineage: PrefixLineage, owner: CacheOwnershipSpec, prompt_tokens: int) -> tuple[_PageKey, ...]:
    if (lineage.page_size_tokens != owner.page_size_tokens or prompt_tokens < 0
            or lineage.page_aligned_tokens != len(lineage.block_hashes) * owner.page_size_tokens
            or lineage.page_aligned_tokens > prompt_tokens
            or len(set(lineage.block_hashes)) != len(lineage.block_hashes)
            or any(not block_hash for block_hash in lineage.block_hashes)):
        raise ValueError("invalid_prefix_lineage_geometry")
    return tuple((lineage.model_adapter_signature, lineage.position_encoding_signature, block_hash)
                 for block_hash in lineage.block_hashes)


def _page_spans(pages: Iterable[int]) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for page in sorted(pages):
        if spans and spans[-1][1] == page:
            spans[-1] = (spans[-1][0], page + 1)
        else:
            spans.append((page, page + 1))
    return tuple(spans)


class PrefixCacheModel:
    """Simulate prompt materialization and pinning at admission, with explicit release."""

    def __init__(
        self, ownership: CacheOwnershipSpec | Iterable[CacheOwnershipSpec], *, bytes_per_page: int = 1,
    ) -> None:
        self._pools: dict[CacheCustody, _Pool] = {}
        self._bytes_per_page = bytes_per_page
        if bytes_per_page <= 0:
            raise ValueError("cache_page_bytes_must_be_positive")
        for owner in (ownership,) if isinstance(ownership, CacheOwnershipSpec) else ownership:
            pool = _Pool(owner)
            if (owner.page_size_tokens <= 0 or min(owner.capacity_pages_per_rank,
                    owner.max_recurrent_snapshots_per_rank, owner.recurrent_snapshot_hbm_bytes) < 0
                    or not owner.producer_ranks or len(set(owner.producer_ranks)) != len(owner.producer_ranks)
                    or pool.custody in self._pools):
                raise ValueError("invalid_cache_ownership")
            self._pools[pool.custody] = pool
        if not self._pools:
            raise ValueError("cache_ownership_required")

    def _pool(self, custody: CacheCustody | None) -> _Pool:
        if custody is None and len(self._pools) == 1:
            return next(iter(self._pools.values()))
        if custody is None:
            raise ValueError("cache_custody_required")
        return self._pools[custody]

    def _lookup(
        self, pool: _Pool, keys: tuple[_PageKey, ...], prompt_tokens: int, final_replay_tokens: int,
        hybrid: bool, recurrent_requirements: tuple[_RecurrentRequirement, ...],
    ) -> PrefixCacheLookup:
        if final_replay_tokens < 0:
            raise ValueError("cache_final_replay_tokens_must_be_nonnegative")
        hits = next((index for index, key in enumerate(keys) if key not in pool.shared), len(keys))
        boundary = min(hits * pool.owner.page_size_tokens, max(0, prompt_tokens - final_replay_tokens))
        hits = min(hits, -(-boundary // pool.owner.page_size_tokens)) if boundary > 0 else 0
        if not hits or not hybrid:
            return PrefixCacheLookup(pool.custody, pool.generation, hits, boundary)
        if not pool.owner.max_recurrent_snapshots_per_rank:
            return PrefixCacheLookup(pool.custody, pool.generation, 0, 0,
                                     rejection_reason="recurrent_snapshot_capacity_zero")
        snapshots: list[RecurrentStateSnapshot] = []
        if recurrent_requirements and boundary:
            anchor = keys[(boundary - 1) // pool.owner.page_size_tokens]
            for requirement in recurrent_requirements:
                snapshot = pool.snapshots.get((anchor, requirement, boundary))
                if snapshot is None:
                    break
                snapshots.append(snapshot)
            else:
                return PrefixCacheLookup(pool.custody, pool.generation, hits, boundary, tuple(snapshots))
        return PrefixCacheLookup(pool.custody, pool.generation, 0, 0, rejection_reason="recurrent_snapshot_missing")

    def lookup(
        self, lineage: PrefixLineage, prompt_tokens: int, *, custody: CacheCustody | None = None,
        final_replay_tokens: int = 1, hybrid: bool = False,
        recurrent_requirements: tuple[_RecurrentRequirement, ...] = (),
    ) -> PrefixCacheLookup:
        """Inspect contiguous reuse without pinning pages or changing eviction order."""
        pool = self._pool(custody)
        keys = _lineage_keys(lineage, pool.owner, prompt_tokens)
        return self._lookup(pool, keys, prompt_tokens, final_replay_tokens,
                            hybrid or bool(recurrent_requirements), recurrent_requirements)

    def admit(
        self, request_id: str, lineage: PrefixLineage, prompt_tokens: int, *, custody: CacheCustody | None = None,
        now_ms: float | None = None, final_replay_tokens: int = 1, hybrid: bool = False,
        recurrent_requirements: tuple[_RecurrentRequirement, ...] = (),
    ) -> PrefixCacheAdmission:
        pool = self._pool(custody)
        if request_id in pool.active:
            raise ValueError("cache_request_already_pinned")
        keys = _lineage_keys(lineage, pool.owner, prompt_tokens)
        hybrid = hybrid or bool(recurrent_requirements)
        lookup = self._lookup(pool, keys, prompt_tokens, final_replay_tokens, hybrid, recurrent_requirements)
        page_count = -(-prompt_tokens // pool.owner.page_size_tokens)
        if page_count > pool.owner.capacity_pages_per_rank:
            return PrefixCacheAdmission(lookup, rejection_reason="insufficient_unpinned_capacity")
        hit_keys = keys[:lookup.hit_pages]
        reused_existing: set[_PageKey] = set()
        page_keys: list[_PageKey | None] = list(hit_keys)
        for key in keys[lookup.hit_pages:]:
            page_keys.append(key)
            if key in pool.shared:
                reused_existing.add(key)
        page_keys.extend([None] * (page_count - len(keys)))
        new_pages = page_count - lookup.hit_pages - len(reused_existing)
        excess = len(pool.shared) + pool.private_pages + new_pages - pool.owner.capacity_pages_per_rank
        protected = set(hit_keys) | reused_existing
        victims: list[_PageKey] = []
        if excess > 0:
            for key, page in pool.shared.items():
                if not page.pins and key not in protected:
                    victims.append(key)
                    if len(victims) == excess:
                        break
            if len(victims) < excess:
                return PrefixCacheAdmission(lookup, rejection_reason="insufficient_unpinned_capacity")

        pool.advance_time(now_ms)
        evictions = tuple(pool.evict(key) for key in victims)
        ids: list[int] = []
        for key in hit_keys:
            page = pool.shared[key]
            if not page.pins:
                pool.active_pages += 1
            page.pins += 1
            ids.append(page.physical_id)
            if pool.owner.eviction_policy == "lru":
                pool.shared.move_to_end(key)
        if lookup.recurrent_snapshots and pool.owner.eviction_policy == "lru":
            boundary = lookup.first_replayed_token
            anchor = keys[(boundary - 1) // pool.owner.page_size_tokens]
            for requirement in recurrent_requirements:
                pool.snapshots.move_to_end((anchor, requirement, boundary))
        for page_key in page_keys[lookup.hit_pages:]:
            if page_key is not None and page_key in reused_existing:
                page = pool.shared[page_key]
                if not page.pins:
                    pool.active_pages += 1
                page.pins += 1
                ids.append(page.physical_id)
                if pool.owner.eviction_policy == "lru":
                    pool.shared.move_to_end(page_key)
                continue
            physical_id = pool.allocate_page_id()
            ids.append(physical_id)
            pool.active_pages += 1
            pool.generation += 1
            if page_key is None:
                pool.private_pages += 1
            else:
                pool.shared[page_key] = _Page(physical_id)

        shared_count = len(page_keys) - page_keys.count(None)
        leases = tuple(RankKVPageLease(
            rank, pool.owner.pool_id, pool.owner.instance_id, pool.owner.page_size_tokens, tuple(ids),
            self._bytes_per_page, shared_count, page_count - shared_count, page_count * self._bytes_per_page,
        ) for rank in pool.owner.producer_ranks)
        pool.active[request_id] = _ActiveRequest(lineage, prompt_tokens, tuple(page_keys), leases, hybrid)
        pool.hit_pages += lookup.hit_pages
        pool.requested_pages += page_count
        return PrefixCacheAdmission(lookup, leases, evictions, lease_generation=pool.generation)

    def release(self, request_id: str, *, custody: CacheCustody | None = None, now_ms: float | None = None) -> None:
        pool = self._pool(custody)
        active = pool.active[request_id]
        pool.advance_time(now_ms)
        del pool.active[request_id]
        for key, page_id in zip(active.page_keys, active.leases[0].physical_page_ids, strict=True):
            if key is None:
                heappush(pool.free_page_ids, page_id)
                pool.private_pages -= 1
                pool.active_pages -= 1
            else:
                page = pool.shared[key]
                page.pins -= 1
                if not page.pins:
                    pool.active_pages -= 1

    def lease_table(self, *, custody: CacheCustody | None = None, now_ms: float | None = None) -> PrefixCacheLeaseTable:
        pool = self._pool(custody)
        pool.advance_time(now_ms)
        return PrefixCacheLeaseTable(
            pool.custody, pool.generation, tuple((key, request.leases) for key, request in pool.active.items()),
            pool.inactive_pages, pool.hit_pages, pool.requested_pages, len(pool.snapshots),
            pool.owner.recurrent_snapshot_hbm_bytes,
            PrefixCachePageTime(pool.through_ms, pool.active_page_ms, pool.inactive_page_ms),
        )

    def store_recurrent_snapshot(
        self, request_id: str, snapshot: RecurrentStateSnapshot, *, custody: CacheCustody | None = None,
    ) -> RecurrentSnapshotAdmission:
        """Publish a checkpoint against a shared prefix page pinned by its producer."""
        pool = self._pool(custody)
        capacity = pool.owner.max_recurrent_snapshots_per_rank
        if not capacity:
            return RecurrentSnapshotAdmission(False, rejection_reason="capacity_zero")
        if (not snapshot.snapshot_key or not snapshot.layer_group or not snapshot.parallel_signature
                or snapshot.token_boundary <= 0 or snapshot.checkpoint_policy == "none"
                or min(snapshot.conv_ring_bytes, snapshot.ssm_state_bytes) < 0
                or snapshot.ssm_state_bytes + snapshot.conv_ring_bytes <= 0):
            return RecurrentSnapshotAdmission(False, rejection_reason="invalid_snapshot")
        incoming_bytes = snapshot.ssm_state_bytes + snapshot.conv_ring_bytes
        budget_bytes = pool.owner.recurrent_snapshot_hbm_bytes
        if incoming_bytes > budget_bytes:
            return RecurrentSnapshotAdmission(False, rejection_reason="snapshot_exceeds_budget")
        active = pool.active.get(request_id)
        index = (snapshot.token_boundary - 1) // pool.owner.page_size_tokens
        anchor = active.page_keys[index] if active is not None and index < len(active.page_keys) else None
        if anchor is None:
            return RecurrentSnapshotAdmission(False, rejection_reason="prefix_not_pinned")
        key = (anchor, (snapshot.layer_group, snapshot.parallel_signature), snapshot.token_boundary)
        evicted_keys: list[str] = []
        resident_bytes = sum(
            item.ssm_state_bytes + item.conv_ring_bytes
            for existing_key, item in pool.snapshots.items()
            if existing_key != key
        )
        while pool.snapshots and (
            (key not in pool.snapshots and len(pool.snapshots) >= capacity)
            or resident_bytes + incoming_bytes > budget_bytes
        ):
            victim_key = next((k for k in pool.snapshots if k != key), None)
            if victim_key is None:
                break
            victim = pool.snapshots.pop(victim_key)
            resident_bytes -= victim.ssm_state_bytes + victim.conv_ring_bytes
            evicted_keys.append(victim.snapshot_key)
        pool.snapshots[key] = snapshot
        if pool.owner.eviction_policy == "lru":
            pool.snapshots.move_to_end(key)
        return RecurrentSnapshotAdmission(True, tuple(evicted_keys))

    def handoff(
        self, request_id: str, *, source_custody: CacheCustody, destination_custody: CacheCustody,
        required_pages: int | None = None, ssm_state_bytes: int = 0, conv_ring_bytes: int = 0,
    ) -> PrefixCacheHandoffResult:
        """Compare logical prompt page coverage across matching rank geometries."""
        source, dest = self._pool(source_custody), self._pool(destination_custody)
        active = source.active.get(request_id)
        if active is None:
            return PrefixCacheHandoffResult(rejection_reason="source_not_pinned")
        if (source.owner.page_size_tokens != dest.owner.page_size_tokens
                or source.owner.head_range != dest.owner.head_range
                or source.owner.token_ownership_axis != dest.owner.token_ownership_axis
                or len(source.owner.producer_ranks) != len(dest.owner.producer_ranks)):
            return PrefixCacheHandoffResult(rejection_reason="incompatible_rank_geometry")
        pinned_pages = len(active.page_keys)
        required = pinned_pages if required_pages is None else required_pages
        if min(required, ssm_state_bytes, conv_ring_bytes) < 0:
            raise ValueError("invalid_handoff_geometry_or_state_size")
        destination = dest.active.get(request_id)
        dest_has_request = (destination is not None and destination.prompt_tokens == active.prompt_tokens
                            and destination.lineage == active.lineage)
        keys = _lineage_keys(active.lineage, source.owner, active.prompt_tokens)
        materialized = set(range(pinned_pages)) if dest_has_request else {
            index for index, key in enumerate(keys) if key in dest.shared
        }
        if required > pinned_pages:
            return PrefixCacheHandoffResult(uncovered_page_spans=((pinned_pages, required),),
                                            rejection_reason="source_not_pinned")
        terminal_bytes = ssm_state_bytes + conv_ring_bytes
        if active.hybrid and not terminal_bytes:
            return PrefixCacheHandoffResult(rejection_reason="terminal_state_missing")
        missing = set(range(required)) - materialized
        source_spans = ((0, pinned_pages),) if pinned_pages else ()
        dest_spans = _page_spans(materialized)
        return PrefixCacheHandoffResult(HandoffDemand(
            request_id, _page_spans(missing), len(missing) * self._bytes_per_page * len(dest.owner.producer_ranks),
            terminal_bytes, source.owner.instance_id, dest.owner.instance_id,
            tuple((source.owner.pool_id, rank, start, end)
                  for rank in source.owner.producer_ranks for start, end in source_spans),
            tuple((dest.owner.pool_id, rank, start, end)
                  for rank in dest.owner.producer_ranks for start, end in dest_spans),
            source.generation, dest.owner.receive_storage,
        ))
