# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transactional physical capacity, range and reader ledger.

[Role] The only implementation of byte-range union accounting, grants,
  reader leases and deferred releases.  Mutable payload lives exclusively in
  ``RuntimeState.capacity_domains``; this module holds no live allocation.
[Invariants] A grant batch commits every component or none.  Physical usage
  is the cardinality of the union of live half-open integer ranges per
  distinct BackingKey (pool slices never add bytes atop a parent reservation).
  Generations are validated on every reader/release.  Rejected transactions
  do not change grants, readers, capacities, current, peaks or the epoch.
[Timeouts & Locks] No I/O, locks or clocks.  Ordered interval lists are
  O(L + q); this bound is exposed through ``usage``/``coverage``.
[Side-Effect Policy] Mutates only the supplied domain's ledger records.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, TypedDict, Unpack

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .contracts import (
    AllocationBinding,
    AllocationKey,
    BackingKey,
    CapacityDomainState,
    EventKey,
    GrantResult,
    LocalBoundaryToken,
    OccurrenceKey,
    PoolKey,
    ReaderKey,
    ReleaseResult,
    _ByteRange,
    _Grant,
)
from .contracts import (
    BackingRecord as BackingRecord,
)
from .contracts import (
    LedgerError as LedgerError,
)
from .contracts import (
    ReaderLease as ReaderLease,
)
from .contracts import (
    normalise_ranges as normalise_ranges,
)
from .contracts import (
    ranges_bytes as ranges_bytes,
)
from .contracts import (
    union_ranges as union_ranges,
)
from .engine_types import Event

if TYPE_CHECKING:
    from .state import RuntimeState

_LedgerEvent = Event | EventKey | LocalBoundaryToken


class _ReaderOptions(TypedDict, total=False):
    expected_generation: int


class _ReleaseOptions(_ReaderOptions, total=False):
    after: _LedgerEvent
    after_all: Iterable[_LedgerEvent]


__all__ = [
    "BackingRecord",
    "Ledger",
    "LedgerError",
    "ReaderLease",
    "normalise_ranges",
    "ranges_bytes",
    "union_ranges",
]


def _event_key(state: RuntimeState, event: _LedgerEvent) -> EventKey:
    if isinstance(event, EventKey):
        return event
    sequence = event.sequence
    if isinstance(sequence, bool):
        raise LedgerError("event_sequence_invalid")
    event_uid = event.runtime_uid
    if not event_uid:
        if isinstance(event, LocalBoundaryToken) and state.uid:
            event_uid = f"local_boundary:{state.uid}"
        else:
            raise LedgerError("event_runtime_uid_missing")
    return EventKey(runtime_uid=event_uid, sequence=sequence)


def _event_done(event: _LedgerEvent) -> bool:
    return isinstance(event, (Event, LocalBoundaryToken)) and event.done


def _finite2(value: float, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LedgerError(reason)
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise LedgerError(reason)
    return number


class Ledger:
    """Canonical ledger algorithms operating on ``RuntimeState``.

    Public methods are intentionally narrow: ``try_acquire``, ``retain_reader``
    and ``release`` are the frozen T04 signatures.  ``retire_reader`` and
    ``settle`` complete the reader/deferred lifecycle without another root.
    """

    # ------------------------------------------------------------- domains
    @staticmethod
    def domains(state: RuntimeState) -> dict[str, CapacityDomainState]:
        return state.capacity_domains

    @classmethod
    def ensure_domain(
        cls,
        state: RuntimeState,
        domain_id: str,
        *,
        capacities: Mapping[PoolKey, float] = MappingProxyType({}),
        adopt: bool = True,
    ) -> CapacityDomainState:
        """Create/return the one domain owned by this runtime or a detached one.

        A domain already owned by another runtime is rejected: a live ledger may
        never be bound to two runtimes.
        """
        if not isinstance(domain_id, str) or not domain_id:
            raise LedgerError("domain_id_invalid")
        domains = cls.domains(state)
        runtime_uid = state.uid
        domain = domains.get(domain_id)
        if domain is None:
            domain = CapacityDomainState(domain_id=domain_id)
            domains[domain_id] = domain
        owner = domain.owner_runtime_uid
        if adopt and owner and runtime_uid and owner != runtime_uid:
            raise LedgerError("memory_runtime_conflict")
        if adopt and runtime_uid:
            domain.owner_runtime_uid = runtime_uid
        for pool, capacity in dict(capacities or {}).items():
            if not isinstance(pool, PoolKey):
                raise LedgerError("pool_key_required")
            value = _finite2(capacity, "pool_capacity_invalid")
            existing = domain.capacities.get(pool)
            if existing is not None and float(existing) != value:
                raise LedgerError("pool_capacity_conflict")
            domain.capacities[pool] = value
        return domain

    @classmethod
    def adopt(cls, state: RuntimeState, domain: CapacityDomainState) -> CapacityDomainState:
        """Adopt a detached Memory domain once, without copying its payload."""
        if not isinstance(domain, CapacityDomainState):
            raise LedgerError("capacity_domain_required")
        domains = cls.domains(state)
        runtime_uid = state.uid
        owner = domain.owner_runtime_uid
        if owner and runtime_uid and owner != runtime_uid:
            raise LedgerError("memory_runtime_conflict")
        existing = domains.get(domain.domain_id)
        if existing is not None and existing is not domain:
            raise LedgerError("memory_domain_conflict")
        domains[domain.domain_id] = domain
        if runtime_uid:
            domain.owner_runtime_uid = runtime_uid
        return domain

    @staticmethod
    def _domain_for_pool(state: RuntimeState, pool: PoolKey) -> CapacityDomainState:
        domains = Ledger.domains(state)
        exact = domains.get(pool.physical_domain)
        if exact is not None:
            return exact
        raise LedgerError("capacity_domain_missing")

    @staticmethod
    def _find_grant(state: RuntimeState, allocation: AllocationKey) -> Slot[tuple[CapacityDomainState, _Grant]]:
        for domain in Ledger.domains(state).values():
            grant = domain.grants.get(allocation)
            if grant is not None:
                return Slot.of((domain, grant))
        return EMPTY_SLOT

    @staticmethod
    def _stage_backing_delta(
        domain: CapacityDomainState,
        item: AllocationBinding,
        grant: _Grant,
        ranges: tuple[tuple[int, int], ...],
        amount: float,
        backings: dict[BackingKey, BackingRecord],
        deltas: dict[tuple[str, PoolKey], float],
        prepared: Sequence[tuple[CapacityDomainState, _Grant]] = (),
    ) -> None:
        if not item.backing.present:
            if item.reservation_parent.present:
                raise LedgerError("reservation_parent_requires_backing")
            delta = amount if item.acquire else 0.0
            slot = (domain.domain_id, item.pool)
            deltas[slot] = deltas.get(slot, 0.0) + float(delta)
            return
        if item.backing.value.generation != grant.key.generation:
            raise LedgerError("backing_generation_mismatch")
        record = backings.get(item.backing.value)
        if record is None:
            live = domain.backings.get(item.backing.value)
            if live is None:
                record = BackingRecord(key=item.backing.value, pool=item.pool,
                                       parent=grant.reservation_parent)
            else:
                if live.pool != item.pool:
                    raise LedgerError("backing_pool_mismatch")
                record = BackingRecord(
                    key=live.key, pool=live.pool,
                    holders=dict(live.holders),
                    reader_pins=dict(live.reader_pins),
                    segments=live.segments, parent=live.parent)
            backings[item.backing.value] = record
        elif record.pool != item.pool:
            raise LedgerError("backing_pool_mismatch")
        if record.parent.present and grant.reservation_parent != record.parent:
            raise LedgerError("backing_parent_mismatch")
        if item.reservation_parent.present:
            parent = domain.grants.get(item.reservation_parent.value)
            if parent is None:
                parent = next(
                    (g for d, g in prepared if d is domain and g.key == item.reservation_parent.value),
                    None,
                )
            if parent is None or parent.backing != grant.backing:
                raise LedgerError("reservation_parent_invalid")
            if not ranges:
                raise LedgerError("reservation_slice_empty")
            if union_ranges((*parent.ranges, *ranges)) != parent.ranges:
                raise LedgerError("reservation_not_backed")
            record.holders[grant.key] = ranges
            if record.rebuild():
                # A slice inside its parent must never add pool bytes.
                raise LedgerError("reservation_not_backed")
            grant.ranges = ranges
        elif grant.acquire:
            if not ranges and amount > 0:
                raise LedgerError("backing_ranges_required")
            record.holders[grant.key] = ranges
            delta = record.rebuild()
            slot = (domain.domain_id, item.pool)
            deltas[slot] = deltas.get(slot, 0.0) + float(delta)

    # -------------------------------------------------------------- grants
    @classmethod
    def try_acquire(
        cls,
        state: RuntimeState,
        batch: Sequence[AllocationBinding],
        *,
        holder: str | OccurrenceKey,
        at: _LedgerEvent,
        exclusive_generations: bool = False,
    ) -> GrantResult:
        """Atomically acquire a complete batch or change nothing.

        Preparation computes every backing-union delta and pool envelope on
        local overlays.  Commit installs holders, usage and peaks and advances
        the domain epoch exactly once.
        """
        items = tuple(batch)
        if not items:
            return GrantResult(granted=True, allocations=())
        allocation_key = _event_key(state, at)
        holder_id = str(holder)
        keys: set[AllocationKey] = set()
        domains: list[CapacityDomainState] = []
        prepared: list[tuple[CapacityDomainState, _Grant]] = []
        backings: dict[BackingKey, BackingRecord] = {}
        deltas: dict[tuple[str, PoolKey], float] = {}
        blocked: list[PoolKey] = []
        generations: dict[tuple[PoolKey, str], set[int]] = {}
        reuse_blocked = False

        for item in items:
            if not isinstance(item, AllocationBinding):
                raise LedgerError("allocation_binding_required")
            key = item.key
            if not isinstance(key, AllocationKey):
                raise LedgerError("allocation_key_required")
            if key in keys:
                raise LedgerError("allocation_duplicate")
            keys.add(key)
            if not isinstance(item.pool, PoolKey):
                raise LedgerError("pool_key_required")
            domain = cls._domain_for_pool(state, item.pool)
            if domain not in domains:
                domains.append(domain)
                if exclusive_generations:
                    for live in domain.grants.values():
                        generations.setdefault((live.pool, live.storage), set()).add(live.key.generation)
            if key in domain.grants:
                raise LedgerError("allocation_already_granted")
            if exclusive_generations:
                matching = generations.setdefault((item.pool, item.storage), set())
                if matching and matching != {key.generation}:
                    reuse_blocked = True
                    if item.pool not in blocked:
                        blocked.append(item.pool)
                matching.add(key.generation)
            amount = _finite2(item.amount, "allocation_amount_invalid")
            ranges = normalise_ranges(item.byte_ranges, extent=amount)
            if item.backing.present and not isinstance(
                    item.backing.value, BackingKey):
                raise LedgerError("backing_key_required")
            last_use_key = Slot.of(_event_key(state, item.last_use.value)) if item.last_use.present else EMPTY_SLOT
            last_use_done = (_event_done(item.last_use.value)
                             if item.last_use.present else False)
            pending_uses = (
                {last_use_key.value} if last_use_key.present and not last_use_done else set()
            )
            grant = _Grant(
                key=key,
                pool=item.pool,
                amount=amount,
                backing=item.backing,
                ranges=ranges,
                holder=str(item.owner or holder_id),
                access=str(item.access),
                storage=str(item.storage),
                acquired_generation=int(key.generation),
                acquire=bool(item.acquire),
                reservation_parent=item.reservation_parent,
                acquired_at=allocation_key,
                last_use=last_use_key,
                last_use_done=last_use_done,
                pending_uses=pending_uses,
            )
            cls._stage_backing_delta(
                domain, item, grant, ranges, amount, backings, deltas, prepared,
            )
            prepared.append((domain, grant))

        # Validate complete envelope on transaction-local deltas.
        for (domain_id, pool), delta in deltas.items():
            domain = next(item for item in domains if item.domain_id == domain_id)
            capacity = domain.capacities.get(pool)
            current = float(domain.current.get(pool, 0.0))
            if capacity is None:
                capacity = math.inf
            if current + delta > float(capacity) + max(
                    1e-9, abs(float(capacity)) * 1e-12) and pool not in blocked:
                blocked.append(pool)
        if blocked:
            return GrantResult(
                granted=False,
                blocked_pools=tuple(blocked),
                epoch=min(domain.epoch for domain in domains),
                reason=Slot.of("generation_still_live" if reuse_blocked else "capacity_exceeded"),
            )

        # Commit all components.
        for backing, record in backings.items():
            if not record.holders and not record.reader_pins:
                continue
            domain = cls._domain_for_pool(state, record.pool)
            domain.backings[backing] = record
        for domain, grant in prepared:
            domain.grants[grant.key] = grant
            if grant.reservation_parent.present:
                parent = domain.grants.get(grant.reservation_parent.value)
                if parent is not None:
                    parent.children.add(grant.key)
        by_domain: dict[str, CapacityDomainState] = {
            domain.domain_id: domain for domain in domains}
        for (domain_id, pool), delta in deltas.items():
            domain = by_domain[domain_id]
            value = float(domain.current.get(pool, 0.0)) + delta
            domain.current[pool] = value
            peak = float(domain.peaks.get(pool, 0.0))
            if value > peak:
                domain.peaks[pool] = value
        for domain in domains:
            domain.epoch += 1
        return GrantResult(
            granted=True,
            allocations=tuple(item.key for item in items),
            epoch=min(domain.epoch for domain in domains),
            reason=Slot.of("granted"),
        )

    # ------------------------------------------------------------- readers
    @classmethod
    def retain_reader(
        cls,
        state: RuntimeState,
        allocation: AllocationKey,
        *,
        reader: _LedgerEvent,
        ranges: Iterable[_ByteRange] = (),
        **options: Unpack[_ReaderOptions],
    ) -> ReaderKey:
        """Register a real reader lease before the consumer can start."""
        location = cls._find_grant(state, allocation)
        if not location.present:
            raise LedgerError("allocation_not_live")
        domain, grant = location.value
        if grant.released:
            raise LedgerError("allocation_not_live")
        expected_generation = options.get("expected_generation")
        if (expected_generation is not None
                and int(expected_generation) != int(allocation.generation)):
            raise LedgerError("generation_mismatch")
        event_key = _event_key(state, reader)
        extent = grant.amount if not grant.backing.present else 0.0
        requested = normalise_ranges(ranges, extent=extent)
        if requested:
            if grant.ranges:
                if not all(any(start >= lo and end <= hi
                               for lo, hi in grant.ranges)
                           for start, end in requested):
                    raise LedgerError("reader_ranges_outside_allocation")
            elif sum(end - start for start, end in requested) > grant.amount:
                raise LedgerError("reader_ranges_outside_allocation")
        else:
            requested = grant.ranges
        if grant.backing.present and requested:
            record = domain.backings.get(grant.backing.value)
            if record is None:
                raise LedgerError("backing_not_live")
            if not record.contains(requested):
                raise LedgerError("reader_ranges_not_backed")
        ordinal = len(grant.readers)
        key = ReaderKey(allocation=allocation, event=event_key, ordinal=ordinal)
        while key in domain.readers:
            ordinal += 1
            key = ReaderKey(allocation=allocation, event=event_key,
                            ordinal=ordinal)
        domain.readers[key] = ReaderLease(
            key=key, allocation=allocation, backing=grant.backing,
            ranges=requested)
        grant.readers.add(key)
        if grant.backing.present and requested:
            record = domain.backings[grant.backing.value]
            record.reader_pins[key] = requested
            record.rebuild()
        domain.epoch += 1
        return key

    @staticmethod
    def _ready_to_complete(grant: _Grant) -> bool:
        return (
            grant.deferred and not grant.released
            and not grant.readers and not grant.children and not grant.pending_uses
        )

    @staticmethod
    def _merge_freed(
        left: Sequence[tuple[PoolKey, float]], right: Sequence[tuple[PoolKey, float]],
    ) -> tuple[tuple[PoolKey, float], ...]:
        if not left:
            return tuple(right)
        if not right:
            return tuple(left)
        totals: dict[PoolKey, float] = {}
        for pool, amount in (*left, *right):
            if amount > 0.0:
                totals[pool] = totals.get(pool, 0.0) + float(amount)
        return tuple(totals.items())

    @classmethod
    def retire_reader(cls, state: RuntimeState, reader: ReaderKey) -> ReleaseResult:
        """End a real reader lease and complete any unblocked deferred release."""
        location = cls._find_grant(state, reader.allocation)
        if not location.present:
            raise LedgerError("allocation_not_live")
        domain, grant = location.value
        lease = domain.readers.get(reader)
        if lease is None or not lease.active:
            raise LedgerError("reader_not_live")
        lease.active = False
        del domain.readers[reader]
        grant.readers.discard(reader)
        freed: list[tuple[PoolKey, float]] = []
        if lease.backing.present:
            record = domain.backings.get(lease.backing.value)
            if record is not None and reader in record.reader_pins:
                record.reader_pins.pop(reader, None)
                freed_bytes = -record.rebuild()
                if not record.holders and not record.reader_pins:
                    domain.backings.pop(lease.backing.value, None)
                if freed_bytes > 0:
                    current = float(domain.current.get(record.pool, 0.0))
                    domain.current[record.pool] = max(0.0, current - float(freed_bytes))
                    freed.append((record.pool, float(freed_bytes)))
                    domain.epoch += 1
        result = ReleaseResult(
            released=False, epoch=domain.epoch, freed_by_pool=tuple(freed),
        )
        if cls._ready_to_complete(grant):
            completed = cls._complete_release(state, domain, grant)
            result = ReleaseResult(
                released=completed.released,
                deferred=completed.deferred,
                epoch=completed.epoch,
                freed_by_pool=cls._merge_freed(freed, completed.freed_by_pool),
            )
        return result

    @classmethod
    def settle(cls, state: RuntimeState, completed: Iterable[_LedgerEvent] = ()) -> tuple[ReleaseResult, ...]:
        """Complete deferred releases whose last-use events are really done."""
        done = set()
        for event in completed:
            if not isinstance(event, EventKey) and not _event_done(event):
                raise LedgerError("settle_event_not_complete")
            done.add(_event_key(state, event))
        results: list[ReleaseResult] = []
        for domain in cls.domains(state).values():
            for grant in tuple(domain.grants.values()):
                if grant.pending_uses and done:
                    grant.pending_uses.difference_update(done)
                if not grant.pending_uses and grant.last_use.present:
                    grant.last_use_done = True
            progressed = True
            while progressed:
                progressed = False
                for grant in tuple(domain.grants.values()):
                    if not cls._ready_to_complete(grant):
                        continue
                    results.append(cls._complete_release(state, domain, grant))
                    progressed = True
        return tuple(results)

    # -------------------------------------------------------------- release
    @classmethod
    def release(
        cls,
        state: RuntimeState,
        allocation: AllocationKey,
        **options: Unpack[_ReleaseOptions],
    ) -> ReleaseResult:
        """Release one allocation exactly once; stale generations are rejected."""
        if not isinstance(allocation, AllocationKey):
            raise LedgerError("allocation_key_required")
        location = cls._find_grant(state, allocation)
        if not location.present:
            return ReleaseResult(released=False, epoch=0)
        domain, grant = location.value
        expected_generation = options.get("expected_generation")
        if (expected_generation is not None
                and int(expected_generation) != int(allocation.generation)):
            raise LedgerError("generation_mismatch")
        if grant.released:
            return ReleaseResult(released=False, epoch=domain.epoch)
        single = options.get("after")
        fences = tuple(options["after_all"]) if "after_all" in options else ()
        if single is not None:
            fences = (*fences, single)
        ordered = tuple((_event_key(state, event), _event_done(event)) for event in fences)
        for event_key, done in ordered:
            if done:
                grant.pending_uses.discard(event_key)
                if not grant.pending_uses:
                    grant.last_use = Slot.of(event_key)
            else:
                grant.pending_uses.add(event_key)
                grant.last_use = Slot.of(event_key)
        if ordered:
            grant.last_use_done = not grant.pending_uses
        if grant.children or grant.readers or grant.pending_uses:
            grant.deferred = True
            return ReleaseResult(released=False, deferred=True,
                                 epoch=domain.epoch)
        return cls._complete_release(state, domain, grant)

    @classmethod
    def _complete_release(cls, state: RuntimeState, domain: CapacityDomainState, grant: _Grant) -> ReleaseResult:
        if grant.released:
            return ReleaseResult(released=False, epoch=domain.epoch)
        freed: list[tuple[PoolKey, float]] = []
        if grant.reservation_parent.present:
            parent = domain.grants.get(grant.reservation_parent.value)
            if parent is not None:
                parent.children.discard(grant.key)
            if grant.backing.present:
                record = domain.backings.get(grant.backing.value)
                if record is not None:
                    record.holders.pop(grant.key, None)
                    freed_bytes = -record.rebuild()
                    if not record.holders and not record.reader_pins:
                        domain.backings.pop(grant.backing.value, None)
                    if freed_bytes > 0:
                        current = float(domain.current.get(grant.pool, 0.0))
                        domain.current[grant.pool] = max(0.0, current - float(freed_bytes))
                        freed.append((grant.pool, float(freed_bytes)))
            grant.released = True
            domain.grants.pop(grant.key, None)
            domain.epoch += 1
            if parent is not None and cls._ready_to_complete(parent):
                parent_result = cls._complete_release(state, domain, parent)
                freed = list(cls._merge_freed(freed, parent_result.freed_by_pool))
            return ReleaseResult(released=True, epoch=domain.epoch,
                                 freed_by_pool=tuple(freed))
        if grant.backing.present:
            record = domain.backings.get(grant.backing.value)
            if record is not None:
                record.holders.pop(grant.key, None)
                freed_bytes = -record.rebuild()
                if not record.holders and not record.reader_pins:
                    domain.backings.pop(grant.backing.value, None)
                current = float(domain.current.get(grant.pool, 0.0))
                current = max(0.0, current - max(0.0, freed_bytes))
                domain.current[grant.pool] = current
                if freed_bytes > 0:
                    freed.append((grant.pool, float(freed_bytes)))
            grant.released = True
            domain.grants.pop(grant.key, None)
            domain.epoch += 1
            return ReleaseResult(released=True, epoch=domain.epoch,
                                 freed_by_pool=tuple(freed))
        if grant.acquire:
            current = float(domain.current.get(grant.pool, 0.0))
            current = max(0.0, current - grant.amount)
            domain.current[grant.pool] = current
            if grant.amount:
                freed.append((grant.pool, grant.amount))
        grant.released = True
        domain.grants.pop(grant.key, None)
        domain.epoch += 1
        return ReleaseResult(released=True, epoch=domain.epoch,
                             freed_by_pool=tuple(freed))

    # ---------------------------------------------------------------- views
    @staticmethod
    def usage(state: RuntimeState) -> Mapping[str, Mapping[PoolKey, float]]:
        """Immutable public numeric snapshot; never exposes mutable maps."""
        return MappingProxyType({
            domain_id: MappingProxyType(dict(domain.current))
            for domain_id, domain in Ledger.domains(state).items()
        })

    @staticmethod
    def peaks(state: RuntimeState) -> Mapping[str, Mapping[PoolKey, float]]:
        return MappingProxyType({
            domain_id: MappingProxyType(dict(domain.peaks))
            for domain_id, domain in Ledger.domains(state).items()
        })

    @staticmethod
    def live(state: RuntimeState, domain_id: str = "") -> Mapping[AllocationKey, str]:
        domains = Ledger.domains(state)
        selected = ([domains[domain_id]] if domain_id in domains
                    else list(domains.values()))
        return MappingProxyType({
            key: grant.holder
            for domain in selected
            for key, grant in domain.grants.items()
            if not grant.released
        })
