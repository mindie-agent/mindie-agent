# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Candidate admission and lifetime tracking for memory grants.

[Role] Preflight, commit and release named allocation grants.
[Invariants] Failed requests leave the ledger intact. A batch is committed only
  when its entire physical allocation union fits the budget.
[Timeouts & Locks] Bounded by the candidate batch and live grants. No locks or I/O.
[Side-Effect Policy] Updates grant holders and release events on the prediction ledger.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypeAlias, TypedDict

from mindie_agent.sim.ir.bindings import HBM, StoragePoolId
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from ..runtime.contracts import AllocationBinding, AllocationKey, Event, LocalBoundaryToken
from ..runtime.engine_types import _MemoryField
from .contracts import _half_open_ranges, _HoldBinding, _slot_value
from .residency import (
    _ConsumerRelease,
    _GrantEvent,
    _GrantField,
    _GrantRecord,
    _HbmUsage,
    _HoldEvent,
    _HostUsage,
    _MemoryState,
    _RangesInput,
    _RankRows,
    _ReaderRelease,
    _Release,
    _ReleaseField,
    _RequestRelease,
    _SelectedRelease,
    _SharedRelease,
    _storage_pool_id,
)
from .selections import _event_report, _shared_report, _shared_report_sort_key

if TYPE_CHECKING:
    from ..evaluation import ReportValue

_GrantEventView: TypeAlias = "Mapping[str, Event | ReportValue]"
_GrantInput: TypeAlias = Mapping[str, _GrantField] | tuple[str, float]
_HolderField: TypeAlias = (
    "_GrantField | ReportValue | _RankRows | tuple[_HoldBinding, ...]"
)


class _WakeEvent(TypedDict):
    kind: str
    event: _GrantEvent | _HoldEvent
    name: NotRequired[str]
    stage: NotRequired[int]
    rank: NotRequired[int | None]
    grant: NotRequired[str]
    consumer: NotRequired[str]
    request: NotRequired[str]


class _GrantDecision(TypedDict):
    ok: bool
    reason: str
    replica: int
    budget_version: int
    requested: tuple[str, ...]
    wakeable: bool
    permanent: bool
    shortfall_bytes_per_stage_rank: list[list[float]]
    releasable_bytes_per_stage_rank: list[list[float]]
    host_shortfall_bytes: float
    host_releasable_bytes: float
    wake_events: tuple[_WakeEvent, ...]
    error: NotRequired[str]
    storage_pool_shortfalls: NotRequired[tuple[tuple[str, int, float], ...]]
    request: NotRequired[str]
    tokens: NotRequired[int]
    query_tokens: NotRequired[int]
    physical_ranks: NotRequired[_RankRows]


_DecisionReason = Literal["admitted", "empty", "invalid_or_duplicate", "waitable_release", "permanent_budget"]


@dataclass(frozen=True, slots=True)
class _WakeGrant:
    name: str
    stage: int
    rank: Slot[int]
    event: _HoldEvent | str | int | float

    def to_wire(self) -> _WakeEvent:
        return {
            "kind": "grant", "name": self.name, "stage": self.stage,
            "rank": _slot_value(self.rank), "event": self.event,
        }


@dataclass(frozen=True, slots=True)
class _WakeReader:
    grant: str
    consumer: str
    event: _HoldEvent

    def to_wire(self) -> _WakeEvent:
        return {"kind": "grant_reader", "grant": self.grant, "consumer": self.consumer, "event": self.event}


@dataclass(frozen=True, slots=True)
class _WakeConsumer:
    request: str
    consumer: str
    event: _HoldEvent

    def to_wire(self) -> _WakeEvent:
        return {"kind": "async_consumer", "request": self.request, "consumer": self.consumer, "event": self.event}


@dataclass(frozen=True, slots=True)
class _Decision:
    reason: _DecisionReason
    replica: int
    budget_version: int
    requested_names: tuple[str, ...] = ()
    shortfall: _RankRows = ()
    releasable: _RankRows = ()
    host_shortfall: float = 0.0
    host_releasable: float = 0.0
    wake_events: tuple[_WakeGrant | _WakeReader | _WakeConsumer, ...] = ()
    error: str = ""
    pool_shortfalls: tuple[tuple[str, int, float], ...] = ()

    @property
    def ok(self) -> bool:
        return self.reason in ("admitted", "empty")

    def to_wire(self) -> _GrantDecision:
        result: _GrantDecision = {
            "ok": self.ok, "reason": self.reason, "replica": self.replica,
            "budget_version": self.budget_version, "requested": self.requested_names,
            "wakeable": self.reason == "waitable_release",
            "permanent": self.reason == "permanent_budget",
            "shortfall_bytes_per_stage_rank": [list(row) for row in self.shortfall],
            "releasable_bytes_per_stage_rank": [list(row) for row in self.releasable],
            "host_shortfall_bytes": self.host_shortfall, "host_releasable_bytes": self.host_releasable,
            "wake_events": tuple(event.to_wire() for event in self.wake_events),
        }
        if self.error:
            result["error"] = self.error
        if self.pool_shortfalls:
            result["storage_pool_shortfalls"] = self.pool_shortfalls
        return result


def _grant_ranges(raw: _GrantField) -> tuple[float | tuple[float, ...], ...] | None:
    match raw:
        case None:
            return None
        case int() | float():
            return (raw,)
        case str() | Mapping():
            raise ValueError("memory_grant_ranges_invalid")
        case Iterable():
            pass
        case _:
            raise ValueError("memory_grant_ranges_invalid")
    ranges: list[float | tuple[float, ...]] = []
    for item in raw:
        if isinstance(item, (int, float)):
            ranges.append(item)
        elif isinstance(item, (tuple, list)):
            bounds = tuple(bound for bound in item if isinstance(bound, (int, float)))
            if len(bounds) != len(item):
                raise ValueError("memory_grant_ranges_invalid")
            ranges.append(bounds)
        else:
            raise ValueError("memory_grant_ranges_invalid")
    return tuple(ranges)


def _grant_binding_fields(binding: _GrantRecord) -> dict[str, _GrantField]:
    return {
        "owner": _slot_value(binding.owner), "storage": _slot_value(binding.storage), "tier": binding.tier,
        "rank": _slot_value(binding.rank), "stage": binding.stage, "generation": _slot_value(binding.generation),
        "ranges": _slot_value(binding.ranges), "event": _slot_value(binding.event),
        "host_bytes": binding.host_bytes, "physical_key": binding.physical_key,
    }


def _wake_grant_fields(binding: _GrantRecord) -> dict[str, Event | ReportValue]:
    event = _slot_value(binding.event)
    return {
        "owner": _slot_value(binding.owner), "storage": _slot_value(binding.storage), "tier": binding.tier,
        "rank": _slot_value(binding.rank), "stage": binding.stage, "generation": _slot_value(binding.generation),
        "ranges": _slot_value(binding.ranges), "event": event if isinstance(event, Event) else _event_report(event),
        "host_bytes": binding.host_bytes, "physical_key": binding.physical_key,
    }


def _release_wire(event: _Release) -> dict[str, _ReleaseField]:
    row: dict[str, _ReleaseField] = {"replica": event.replica, "released_bytes": event.released_bytes}
    holder = event.holder
    match holder:
        case _GrantRecord():
            row.update(kind="grant", name=holder.name)
            row.update(_grant_binding_fields(holder))
        case _RequestRelease():
            row.update(kind="request", request=holder.request, stages=holder.stages)
        case _ConsumerRelease():
            snapshot = holder.snapshot
            row.update(
                kind="async_consumer", request=holder.request, consumer=holder.consumer,
                stages=snapshot.stages, host_dram=snapshot.host_dram,
                staging=snapshot.staging, version=snapshot.version,
                binding=dict(snapshot.binding),
            )
        case _ReaderRelease():
            row.update(kind="grant_reader", grant=holder.grant, consumer=holder.consumer, binding=holder.reader.to_wire())
        case _SelectedRelease():
            row.update(kind="selected", stage=holder.stage, name=holder.name)
        case _SharedRelease():
            row.update(kind="shared", owner=holder.owner, physical_key=holder.physical_key)
            row.update(_shared_report(holder.record))
    return row


class _MemoryGrantsMixin(_MemoryState, Protocol):
    @property
    def grant_records(self) -> Mapping[tuple[int, str], _GrantEventView]:
        """Expose current grants with live runtime events for admission waiters."""
        return {
            key: {
                **_wake_grant_fields(record),
                "replica": record.replica, "name": record.name, "bytes": record.bytes,
                "_ranges": record.ref_ranges,
            }
            for key, record in self._grant_records.items()
        }

    @property
    def grant_bindings(self) -> Mapping[tuple[int, str], _GrantEventView]:
        return {key: _wake_grant_fields(binding) for key, binding in self._grant_records.items()}

    @property
    def grant_readers(self) -> Mapping[tuple[int, str], Mapping[str, _GrantEventView]]:
        return {
            key: {
                consumer: {
                    "event": event if isinstance(event := _slot_value(reader.event), Event) else _event_report(event),
                    "generation": _slot_value(reader.generation), "storage": _slot_value(reader.storage),
                    "ranges": reader.ranges, "rank": reader.ref.rank,
                }
                for consumer, reader in readers.items()
            }
            for key, readers in self._grant_readers.items()
        }

    def _grant_item(
        self, replica: int, /, *, name: _GrantField = None, bytes: _GrantField = None,
        size: _GrantField = None, ranges: _GrantField = None, host_bytes: _GrantField = 0.0,
        rank: _GrantField = None, stage: _GrantField = 0, tier: _GrantField = HBM,
        owner: _GrantField = None, storage: _GrantField = None,
        generation: _GrantField = None, event: _GrantField = None,
        alias_of: _GrantField = None, physical_backing_id: _GrantField = None,
        physical_key: _GrantField = None, **_metadata: _GrantField,
    ) -> _GrantRecord | None:
        """Decode the public grant vocabulary once, before computing any references."""
        amount = size if bytes is None else bytes
        if not isinstance(name, str) or not name or isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return None
        value = float(amount)
        if not math.isfinite(value) or value < 0.0:
            return None
        raw_ranges = _grant_ranges(ranges)
        ref_ranges = _half_open_ranges(raw_ranges, value)
        if isinstance(host_bytes, bool) or not isinstance(host_bytes, (int, float)):
            return None
        host = float(host_bytes)
        if not math.isfinite(host) or host < 0.0:
            return None
        if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 0):
            return None
        if not isinstance(stage, (str, int, float)) or isinstance(stage, bool):
            return None
        stage_index = int(stage)
        if not 0 <= stage_index < self.case.runtime.parallel.pp:
            return None
        if not isinstance(tier, (str, StoragePoolId)) or _storage_pool_id(tier) not in self.policy.storage_pools:
            return None
        if (owner is not None and not isinstance(owner, str)
                or storage is not None and not isinstance(storage, str)
                or generation is not None and not isinstance(generation, int)
                or event is not None and not isinstance(event, (Event, LocalBoundaryToken, str, int, float))):
            return None
        # Aliases identify the backing, even if the handle has its own physical key.
        backing = next((key for key in (alias_of, physical_backing_id, physical_key) if key is not None), name)
        if not isinstance(backing, (int, str)) or isinstance(backing, bool) or backing == "":
            return None
        return _GrantRecord(
            replica=replica, name=name, bytes=value,
            owner=Slot.of(owner) if owner is not None else EMPTY_SLOT,
            storage=Slot.of(storage) if storage is not None else EMPTY_SLOT,
            tier=tier.value if isinstance(tier, StoragePoolId) else tier,
            rank=Slot.of(rank) if rank is not None else EMPTY_SLOT,
            stage=stage_index,
            generation=Slot.of(generation) if generation is not None else EMPTY_SLOT,
            ranges=Slot.of(raw_ranges) if raw_ranges is not None else EMPTY_SLOT,
            event=Slot.of(event) if event is not None else EMPTY_SLOT,
            host_bytes=host, physical_key=str(backing), ref_ranges=ref_ranges,
        )

    def _grant_candidate(
        self, replica: int, grants: Iterable[_GrantInput], *, stage: int = 0,
        owner: str | None = None, storage: str | None = None,
        ranges: _RangesInput | None = None, generation: int | None = None, event: _GrantEvent = None,
        host_bytes: float = 0.0,
    ) -> tuple[list[_GrantRecord], _Decision]:
        """Resolve one batch into a pure decision plus the parsed holders."""
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp:
            raise ValueError("memory_grant_index_out_of_range")
        defaults: dict[str, _GrantField] = {
            "owner": owner, "storage": storage,
            "stage": int(stage),
            "generation": generation,
            "ranges": tuple(ranges) if ranges is not None else (),
            "event": event, "host_bytes": host_bytes,
        }
        parsed = []
        names = set()
        for item in grants:
            try:
                if isinstance(item, tuple):
                    if len(item) != 2:
                        raise ValueError("memory_grant_name_and_bytes_required")
                    spec = self._grant_item(replica, name=item[0], bytes=item[1], **defaults)
                else:
                    spec = self._grant_item(replica, **{**defaults, **item})
            except ValueError as exc:
                return [], _Decision("invalid_or_duplicate", replica, self.budget_version, error=str(exc))
            if (spec is None or (replica, spec.name) in self.grants
                    or spec.name in names):
                return [], _Decision("invalid_or_duplicate", replica, self.budget_version)
            names.add(spec.name)
            parsed.append(spec)
        if not parsed:
            zeros = ((0.0,) * self.width,) * p.pp
            return [], _Decision("empty", replica, self.budget_version, shortfall=zeros, releasable=zeros)
        new_holders = [
            ((replica, "grant", spec.name), (self._grant_ref(spec),))
            for spec in parsed
        ]
        shortfalls = self._additional_pool_shortfalls(new_holders)
        if shortfalls:
            return parsed, _Decision(
                "permanent_budget", replica, self.budget_version, tuple(spec.name for spec in parsed),
                pool_shortfalls=tuple(
                    (location.pool.value, location.replica, shortfall)
                    for location, shortfall in shortfalls.items()
                ),
            )
        hbm, host = self._state_usage(extra_holders=new_holders)
        current_hbm, current_host = self._state_usage()
        cand_hbm, cand_host = self._candidate_only_usage(new_holders)
        releasable_hbm = [
            [
                [
                    max(0.0, float(hbm[rep][st][rk]) - float(cand_hbm[rep][st][rk]))
                    for rk in range(self.width)
                ]
                for st in range(p.pp)
            ]
            for rep in range(p.dp)
        ]
        releasable_host = [
            max(0.0, float(host[rep]) - float(cand_host[rep]))
            for rep in range(p.dp)
        ]
        return parsed, self._grant_decision_payload(
            replica, hbm, host, current_hbm, current_host, parsed,
            releasable_hbm=releasable_hbm, releasable_host=releasable_host)

    def _grant_decision_payload(
        self, replica: int, hbm: _HbmUsage, host: _HostUsage,
        current_hbm: _HbmUsage, current_host: _HostUsage,
        parsed: Sequence[_GrantRecord], *, exclude_request: tuple[int, str] | None = None,
        releasable_hbm: _HbmUsage | None = None, releasable_host: _HostUsage | None = None,
    ) -> _Decision:
        """Explain an atomic grant decision without mutating the ledger."""
        p = self.case.runtime.parallel
        ok = self._usage_budget_ok(hbm, host)
        rel_hbm = current_hbm if releasable_hbm is None else releasable_hbm
        rel_host = current_host if releasable_host is None else releasable_host
        shortfall = [[0.0] * self.width for _ in range(p.pp)]
        releasable = [[0.0] * self.width for _ in range(p.pp)]
        recoverable = True
        affected_replicas: set[int] = {replica}
        for rep in range(p.dp):
            for stage in range(p.pp):
                capacities = self.rank_capacity[rep][stage]
                for rank in range(self.width):
                    cap = capacities[rank]
                    used = float(hbm[rep][stage][rank])
                    base = max(0.0, float(rel_hbm[rep][stage][rank]))
                    if used > cap + max(1e-9, abs(cap) * 1e-12):
                        affected_replicas.add(rep)
                        diff = used - cap
                        if rep == replica or diff > shortfall[stage][rank]:
                            shortfall[stage][rank] = diff
                            releasable[stage][rank] = base
                        if diff > base + max(1e-9, abs(cap) * 1e-12):
                            recoverable = False
            rep_host_cap = self.host_dram_capacity[rep]
            rep_host_used = float(host[rep])
            rep_host_base = max(0.0, float(rel_host[rep]))
            if rep_host_used > rep_host_cap + max(1e-9, abs(rep_host_cap) * 1e-12):
                affected_replicas.add(rep)
                if rep_host_used - rep_host_cap > rep_host_base + max(
                        1e-9, abs(rep_host_cap) * 1e-12):
                    recoverable = False
        host_shortfall = 0.0
        host_releasable = 0.0
        for rep in range(p.dp):
            rep_host_cap = self.host_dram_capacity[rep]
            rep_host_used = float(host[rep])
            rep_host_base = max(0.0, float(rel_host[rep]))
            if rep_host_used > rep_host_cap + max(1e-9, abs(rep_host_cap) * 1e-12):
                rep_diff = rep_host_used - rep_host_cap
                if rep == replica or rep_diff > host_shortfall:
                    host_shortfall = rep_diff
                    host_releasable = rep_host_base
        wakeable = (not ok) and recoverable
        wake_events: list[_WakeGrant | _WakeReader | _WakeConsumer] = []
        if not ok:
            for (rep, name), binding in sorted(self._grant_records.items()):
                if rep in affected_replicas and binding.event.present:
                    wake_events.append(_WakeGrant(name, binding.stage, binding.rank, binding.event.value))
            for (rep, grant), readers in sorted(self._grant_readers.items()):
                if rep not in affected_replicas:
                    continue
                for consumer, snapshot in sorted(readers.items()):
                    if snapshot.event.present:
                        wake_events.append(_WakeReader(grant, consumer, snapshot.event.value))
            cohort_map = self._cohort_owner_ranks
            for (rep, request), holds in sorted(
                    self.async_consumer_holds.items()):
                held_reps = set(cohort_map.get((rep, request), ())) | {rep}
                if not (held_reps & affected_replicas) or (rep, request) == exclude_request:
                    continue
                for consumer, hold in sorted(holds.items()):
                    if hold.event.present:
                        wake_events.append(_WakeConsumer(request, consumer, hold.event.value))
        return _Decision(
            "admitted" if ok else "waitable_release" if wakeable else "permanent_budget",
            replica, self.budget_version, tuple(spec.name for spec in parsed),
            tuple(tuple(row) for row in shortfall), tuple(tuple(row) for row in releasable),
            host_shortfall, host_releasable, tuple(wake_events),
        )

    def grant_decision(
        self, replica: int, grants: Iterable[_GrantInput], *, stage: int = 0,
        owner: str | None = None, storage: str | None = None,
        ranges: _RangesInput | None = None, generation: int | None = None, event: _GrantEvent = None,
        host_bytes: float = 0.0,
    ) -> _GrantDecision:
        """Pure admission decision for ``grant_batch``.

        The result separates a refusal that a real holder release can repair
        from a permanent demand/available deficit.  Known holder Events are
        returned so a scheduler can wait on the actual completion instead of a
        timer.  This method never changes refs, peaks, version or callbacks.
        """
        _parsed, decision = self._grant_candidate(
            replica, grants, stage=stage, owner=owner, storage=storage,
            ranges=ranges, generation=generation, event=event,
            host_bytes=host_bytes)
        return decision.to_wire()

    def grant_batch(
        self, replica: int, grants: Iterable[_GrantInput], *, stage: int = 0,
        owner: str | None = None, storage: str | None = None,
        ranges: _RangesInput | None = None, generation: int | None = None, event: _GrantEvent = None,
        host_bytes: float = 0.0,
    ) -> bool:
        """Atomically grant per-item physical references in one budget.

        Each item may be the legacy ``(name, bytes)`` tuple or a mapping with
        ``name/bytes/owner/storage/tier/rank/stage/generation/ranges/event/
        host_bytes/physical_key``.  Uniform keyword defaults preserve old
        calls.  All holders in the call are resolved into one candidate:
        same-backing ranges are unioned, distinct live generations or keys are
        charged separately, and every physical rank/stage plus host is checked
        before one commit.  Failure changes no ledger, peak, version or
        callback.  ``grant_decision`` exposes the same candidate decision.
        """
        p = self.case.runtime.parallel
        parsed, decision = self._grant_candidate(
            replica, grants, stage=stage, owner=owner, storage=storage,
            ranges=ranges, generation=generation, event=event,
            host_bytes=host_bytes)
        if not decision.ok:
            return False
        typed: dict[tuple[int, str], tuple[AllocationKey, ...]] = {}
        if self.ledger_domain is not None:
            from ..runtime.ledger import Ledger as _Ledger
            plan: list[tuple[str, tuple[AllocationBinding, ...]]] = []
            for spec in parsed:
                bindings = self._typed_spec_bindings(replica, spec)
                if bindings:
                    plan.append((spec.name, bindings))
            flat = tuple(
                binding for _name, bindings in plan for binding in bindings)
            if flat:
                grant = _Ledger.try_acquire(
                    self.runtime_state.value, flat,
                    holder=self._ledger_occurrence(
                        replica, parsed[0].stage, parsed[0].rank.value_or(0)),
                    at=self._ledger_boundary())
                if not grant.granted:
                    return False
                granted = set(grant.allocations)
                for name, bindings in plan:
                    typed[(replica, name)] = tuple(
                        binding.key for binding in bindings
                        if binding.key in granted)
        for spec in parsed:
            spec_ref = self._grant_ref(spec)
            self._set_ref((replica, "grant", spec.name), (spec_ref,))
            self.grants[(replica, spec.name)] = tuple(
                spec.bytes if index == spec.stage else 0.0
                for index in range(p.pp))
            self._grant_records[(replica, spec.name)] = spec
        self._typed_grants.update(typed)
        if parsed:
            self._sync_usage()
            self.budget_version += 1
        return True

    def _remove_grant(
        self, replica: int, name: str, binding: _GrantRecord, *,
        sync: bool = True,
    ) -> float:
        before_hbm, before_host = self._state_usage()
        before_other = self._additional_pool_usage()
        typed = self._typed_grants.pop((replica, str(name)), ())
        if typed and self.ledger_domain is not None:
            from ..runtime.ledger import Ledger as _Ledger
            for allocation in typed:
                _Ledger.release(self.runtime_state.value, allocation,
                                after=self._ledger_boundary())
        self._set_ref((replica, "grant", name), ())
        self._grant_records.pop((replica, name), None)
        self.grants.pop((replica, name), None)
        after_hbm, after_host = self._state_usage()
        released = self._freed_replica_hbm(replica, before_hbm, after_hbm)
        released_total = released + max(
            0.0, float(before_host[replica]) - float(after_host[replica]),
        )
        after_other = self._additional_pool_usage()
        released_total += sum(
            max(0.0, amount - after_other.get(location, 0.0))
            for location, amount in before_other.items() if location.replica == replica
        )
        if sync:
            self._sync_usage()
            self.budget_version += 1
        else:
            self._rebuild_grant_backings()
        self.release_events.append(_Release(replica, released_total, binding))
        return released

    def release_grant(
        self, replica: int, name: str, *, generation: Slot[int] = EMPTY_SLOT,
        event: Slot[_MemoryField] = EMPTY_SLOT, rank: int | None = None,
    ) -> bool:
        key = (replica, str(name))
        record = self._grant_records.get(key)
        if record is None:
            return False
        if generation.present:
            record_generation = _slot_value(record.generation)
            if (record_generation is None
                    or generation.value != int(record_generation)):
                return False
        if rank is not None:
            record_rank = _slot_value(record.rank)
            if record_rank is None or int(rank) != int(record_rank):
                return False
        if (event.present and event.value != _slot_value(record.event)):
            return False
        self._remove_grant(replica, str(name), record)
        return True

    def release_grants(self, replica: int, names: Iterable[str]) -> float:
        """Release named grants; returns the summed physical released bytes."""
        released = 0.0
        changed = False
        for name in names:
            key = (replica, str(name))
            if key not in self._grant_records:
                continue
            released += self._remove_grant(
                replica, str(name), self._grant_records[key],
                sync=False)
            changed = True
        if changed:
            self._sync_usage()
            self.budget_version += 1
        return released

    def outstanding_holders(self) -> dict[str, int | list[dict[str, _HolderField]]]:
        """Known live grants/selected/shared/async holders for T14 wakeup."""
        grants: list[dict[str, _HolderField]] = []
        for replica, name in sorted(self._grant_records):
            grants.append({"replica": replica, "name": name,
                           **_grant_binding_fields(self._grant_records[(replica, name)])})
        return {
            "budget_version": self.budget_version,
            "grants": grants,
            "selected": [
                {"replica": replica, "stage": stage,
                 "bytes": self.selected_reserved[replica][stage]}
                for replica in range(self.case.runtime.parallel.dp)
                for stage in range(self.case.runtime.parallel.pp)
                if self.selected_reserved[replica][stage]
            ],
            "shared": [
                {"replica": key[0], "owner": key[1], **_shared_report(record)}
                for key, record in sorted(
                    self.shared_pages.items(),
                    key=_shared_report_sort_key,
                )
            ],
            "async_consumers": [
                {"replica": key[0], "request": key[1], "consumer": consumer,
                 "stages": snapshot.stages, "host_dram": snapshot.host_dram,
                 "version": snapshot.version, "staging": snapshot.staging,
                 "binding_fields": snapshot.binding_fields,
                 "rank_stages": snapshot.rank_stages, "rank_staging": snapshot.rank_staging}
                for key, holds in sorted(self.async_consumer_holds.items())
                for consumer, snapshot in sorted(holds.items())
            ],
            "grant_readers": [
                {"replica": key[0], "grant": key[1], "consumer": consumer,
                 "storage": _slot_value(snapshot.storage),
                 "generation": _slot_value(snapshot.generation),
                 "event": _event_report(_slot_value(snapshot.event)),
                 "ranges": snapshot.ranges}
                for key, readers in sorted(self._grant_readers.items())
                for consumer, snapshot in sorted(readers.items())
            ],
        }

    def drain_release_events(self) -> tuple[dict[str, _ReleaseField], ...]:
        """Only real byte releases can wake another waiter."""
        events = tuple(_release_wire(event) for event in self.release_events if event.released_bytes > 0.0)
        self.release_events.clear()
        return events

    def live_grants(self, replica: int, stage: int) -> float:
        return float(self.granted[replica][stage])
