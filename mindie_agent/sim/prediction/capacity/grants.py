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
from typing import TYPE_CHECKING, NotRequired, Protocol, TypeAlias, TypedDict

from mindie_agent.sim.ir.bindings import HBM, StoragePoolId
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from ..runtime.contracts import AllocationBinding, AllocationKey, Event, LocalBoundaryToken
from ..runtime.engine_types import _MemoryField
from .contracts import _half_open_ranges, _HoldBinding
from .residency import (
    _GrantBinding,
    _GrantEvent,
    _GrantField,
    _GrantRecord,
    _HbmUsage,
    _HoldEvent,
    _HostUsage,
    _MemoryState,
    _RangesInput,
    _RankRows,
    _ReleaseField,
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


class _GrantDefaults(TypedDict):
    owner: str | None
    storage: str | None
    stage: int
    generation: int | None
    ranges: _RangesInput | None
    event: _GrantEvent
    host_bytes: float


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


def _grant_binding_fields(binding: _GrantBinding) -> dict[str, _GrantField]:
    return {
        "owner": binding["owner"], "storage": binding["storage"], "tier": binding["tier"],
        "rank": binding["rank"], "stage": binding["stage"], "generation": binding["generation"],
        "ranges": binding["ranges"], "event": binding["event"],
        "host_bytes": binding["host_bytes"], "physical_key": binding["physical_key"],
    }


def _wake_grant_fields(binding: _GrantBinding) -> dict[str, Event | ReportValue]:
    event = binding["event"]
    return {
        "owner": binding["owner"], "storage": binding["storage"], "tier": binding["tier"],
        "rank": binding["rank"], "stage": binding["stage"], "generation": binding["generation"],
        "ranges": binding["ranges"], "event": event if isinstance(event, Event) else _event_report(event),
        "host_bytes": binding["host_bytes"], "physical_key": binding["physical_key"],
    }


class _MemoryGrantsMixin(_MemoryState, Protocol):
    @property
    def grant_records(self) -> Mapping[tuple[int, str], _GrantEventView]:
        """Expose current grants with live runtime events for admission waiters."""
        return {
            key: {
                **_wake_grant_fields(record),
                "replica": record["replica"], "name": record["name"], "bytes": record["bytes"],
                "_ranges": record["_ranges"],
            }
            for key, record in self._grant_records.items()
        }

    @property
    def grant_bindings(self) -> Mapping[tuple[int, str], _GrantEventView]:
        return {key: _wake_grant_fields(binding) for key, binding in self._grant_bindings.items()}

    @property
    def grant_readers(self) -> Mapping[tuple[int, str], Mapping[str, _GrantEventView]]:
        return {
            key: {
                consumer: {
                    "event": event if isinstance(event := reader["event"], Event) else _event_report(event),
                    "generation": reader["generation"], "storage": reader["storage"],
                    "ranges": reader["ranges"], "rank": reader["rank"],
                }
                for consumer, reader in readers.items()
            }
            for key, readers in self._grant_readers.items()
        }

    def _grant_item(self, replica: int, item: _GrantInput, defaults: _GrantDefaults) -> _GrantRecord | None:
        if not isinstance(item, tuple):
            raw: dict[str, _GrantField] = dict(item)
            name = raw.pop("name", None)
            amount = raw.pop("bytes", raw.pop("size", None))
        else:
            try:
                name, amount = item
            except (TypeError, ValueError) as exc:
                raise ValueError("memory_grant_name_and_bytes_required") from exc
            raw = {}
        name = str(name or "")
        if not name or isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return None
        value = float(amount)
        if not math.isfinite(value) or value < 0.0:
            return None
        ranges = raw.get("ranges", defaults["ranges"])
        raw_ranges = _grant_ranges(ranges)
        ref_ranges = _half_open_ranges(raw_ranges, value)
        host = raw.get("host_bytes", defaults["host_bytes"])
        if isinstance(host, bool) or not isinstance(host, (int, float)):
            return None
        host = float(host)
        if not math.isfinite(host) or host < 0.0:
            return None
        rank = raw.get("rank")
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, int):
                return None
            if rank < 0:
                return None
        stage_raw = raw.get("stage", defaults["stage"])
        if not isinstance(stage_raw, (str, int, float)):
            return None
        stage = int(stage_raw)
        if not 0 <= stage < self.case.runtime.parallel.pp:
            return None
        tier = raw.get("tier") or HBM
        if not isinstance(tier, (str, StoragePoolId)) or _storage_pool_id(tier) not in self.policy.storage_pools:
            return None
        owner = raw.get("owner", defaults["owner"])
        storage = raw.get("storage", defaults["storage"])
        generation = raw.get("generation", defaults["generation"])
        event = raw.get("event", defaults["event"])
        if (owner is not None and not isinstance(owner, str)
                or storage is not None and not isinstance(storage, str)
                or generation is not None and not isinstance(generation, int)
                or event is not None and not isinstance(event, (Event, LocalBoundaryToken, str, int, float))):
            return None
        return {
            "replica": replica, "name": name, "bytes": value,
            "owner": owner, "storage": storage,
            "tier": tier.value if isinstance(tier, StoragePoolId) else tier,
            "rank": rank,
            "stage": stage,
            "generation": generation,
            "ranges": raw_ranges,
            "event": event,
            "host_bytes": host,
            "physical_key": str(
                raw.get("alias_of")
                or raw.get("physical_backing_id")
                or raw.get("physical_key", name)
                or name
            ),
            "_ranges": ref_ranges,
        }

    def _invalid_grant_decision(self, replica: int, *, error: str = "") -> _GrantDecision:
        decision: _GrantDecision = {
            "ok": False, "reason": "invalid_or_duplicate",
            "replica": replica,
            "budget_version": self.budget_version,
            "requested": (), "wakeable": False, "permanent": False,
            "shortfall_bytes_per_stage_rank": [],
            "releasable_bytes_per_stage_rank": [],
            "host_shortfall_bytes": 0.0,
            "host_releasable_bytes": 0.0,
            "wake_events": (),
        }
        if error:
            decision["error"] = error
        return decision

    def _grant_candidate(
        self, replica: int, grants: Iterable[_GrantInput], *, stage: int = 0,
        owner: str | None = None, storage: str | None = None,
        ranges: _RangesInput | None = None, generation: int | None = None, event: _GrantEvent = None,
        host_bytes: float = 0.0,
    ) -> tuple[list[_GrantRecord], _GrantDecision]:
        """Resolve one batch into a pure decision plus the parsed holders."""
        p = self.case.runtime.parallel
        if not 0 <= replica < p.dp:
            raise ValueError("memory_grant_index_out_of_range")
        defaults: _GrantDefaults = {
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
                spec = self._grant_item(replica, item, defaults)
            except ValueError as exc:
                return [], self._invalid_grant_decision(replica, error=str(exc))
            if (spec is None or (replica, spec["name"]) in self.grants
                    or spec["name"] in names):
                return [], self._invalid_grant_decision(replica)
            names.add(spec["name"])
            parsed.append(spec)
        if not parsed:
            return [], {
                "ok": True, "reason": "empty", "replica": replica,
                "budget_version": self.budget_version,
                "requested": (), "wakeable": False, "permanent": False,
                "shortfall_bytes_per_stage_rank": [
                    [0.0] * self.width for _ in range(p.pp)],
                "releasable_bytes_per_stage_rank": [
                    [0.0] * self.width for _ in range(p.pp)],
                "host_shortfall_bytes": 0.0,
                "host_releasable_bytes": 0.0,
                "wake_events": (),
            }
        new_holders = [
            ((replica, "grant", spec["name"]), (self._grant_ref(spec),))
            for spec in parsed
        ]
        shortfalls = self._additional_pool_shortfalls(new_holders)
        if shortfalls:
            decision = self._invalid_grant_decision(replica)
            decision["reason"] = "permanent_budget"
            decision["permanent"] = True
            decision["requested"] = tuple(spec["name"] for spec in parsed)
            decision["storage_pool_shortfalls"] = tuple(
                    (location.pool.value, location.replica, shortfall)
                    for location, shortfall in shortfalls.items()
            )
            return parsed, decision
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
    ) -> _GrantDecision:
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
        permanent = (not ok) and not recoverable
        wake_events: list[_WakeEvent] = []
        if not ok:
            for (rep, name), binding in sorted(self._grant_bindings.items()):
                if rep not in affected_replicas or binding.get("event") is None:
                    continue
                wake_events.append({
                    "kind": "grant", "name": name,
                    "stage": binding["stage"],
                    "rank": binding.get("rank"),
                    "event": binding["event"],
                })
            for (rep, grant), readers in sorted(self._grant_readers.items()):
                if rep not in affected_replicas:
                    continue
                for consumer, snapshot in sorted(readers.items()):
                    if snapshot.get("event") is None:
                        continue
                    wake_events.append({
                        "kind": "grant_reader", "grant": grant,
                        "consumer": consumer,
                        "event": snapshot["event"],
                    })
            cohort_map = self._cohort_owner_ranks
            for (rep, request), holds in sorted(
                    self.async_consumer_holds.items()):
                held_reps = set(cohort_map.get((rep, request), ())) | {rep}
                if not (held_reps & affected_replicas) or (rep, request) == exclude_request:
                    continue
                for consumer, hold in sorted(holds.items()):
                    event = next((row.value for row in hold.binding_fields if row.name == "event"), None)
                    if not isinstance(event, (Event, LocalBoundaryToken, str, int, float)):
                        continue
                    wake_events.append({
                        "kind": "async_consumer", "request": request,
                        "consumer": consumer, "event": event,
                    })
        return {
            "ok": ok,
            "reason": ("admitted" if ok else
                       "waitable_release" if wakeable else
                       "permanent_budget"),
            "replica": replica,
            "budget_version": self.budget_version,
            "requested": tuple(spec["name"] for spec in parsed),
            "wakeable": wakeable,
            "permanent": permanent,
            "shortfall_bytes_per_stage_rank": shortfall,
            "releasable_bytes_per_stage_rank": releasable,
            "host_shortfall_bytes": host_shortfall,
            "host_releasable_bytes": host_releasable,
            "wake_events": tuple(wake_events),
        }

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
        return decision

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
        if not decision["ok"]:
            return False
        typed: dict[tuple[int, str], tuple[AllocationKey, ...]] = {}
        if self.ledger_domain is not None:
            from ..runtime.ledger import Ledger as _Ledger
            plan: list[tuple[str, tuple[AllocationBinding, ...]]] = []
            for spec in parsed:
                bindings = self._typed_spec_bindings(replica, spec)
                if bindings:
                    plan.append((spec["name"], bindings))
            flat = tuple(
                binding for _name, bindings in plan for binding in bindings)
            if flat:
                grant = _Ledger.try_acquire(
                    self.runtime_state.value, flat,
                    holder=self._ledger_occurrence(
                        replica, int(parsed[0]["stage"]),
                        int(parsed[0].get("rank") or 0)),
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
            self._set_ref((replica, "grant", spec["name"]), (spec_ref,))
            self.grants[(replica, spec["name"])] = tuple(
                spec["bytes"] if index == spec["stage"] else 0.0
                for index in range(p.pp))
            self.grant_hosts[(replica, spec["name"])] = spec["host_bytes"]
            self._grant_bindings[(replica, spec["name"])] = {
                "owner": spec["owner"], "storage": spec["storage"],
                "tier": spec["tier"], "rank": spec["rank"],
                "stage": spec["stage"], "ranges": spec["ranges"],
                "generation": spec["generation"], "event": spec["event"],
                "host_bytes": spec["host_bytes"],
                "physical_key": spec["physical_key"],
            }
            self._grant_records[(replica, spec["name"])] = spec
        self._typed_grants.update(typed)
        if parsed:
            self._sync_usage()
            self.budget_version += 1
        return True

    def _remove_grant(
        self, replica: int, name: str, binding: _GrantBinding, *,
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
        self._grant_bindings.pop((replica, name), None)
        self.grant_hosts.pop((replica, name), None)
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
        self.release_events.append({
            "kind": "grant", "replica": replica, "name": name,
            **_grant_binding_fields(binding), "released_bytes": released_total,
        })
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
            record_generation = record.get("generation")
            if (record_generation is None
                    or generation.value != int(record_generation)):
                return False
        if rank is not None:
            record_rank = record.get("rank")
            if record_rank is None or int(rank) != int(record_rank):
                return False
        if (event.present and event.value != record.get("event")):
            return False
        self._remove_grant(replica, str(name), self._grant_bindings[key])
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
                replica, str(name), self._grant_bindings[key],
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
                           **_grant_binding_fields(self._grant_bindings[(replica, name)])})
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
                 "storage": snapshot.get("storage"),
                 "generation": snapshot.get("generation"),
                 "event": _event_report(snapshot["event"]),
                 "ranges": snapshot.get("ranges")}
                for key, readers in sorted(self._grant_readers.items())
                for consumer, snapshot in sorted(readers.items())
            ],
        }

    def drain_release_events(self) -> tuple[dict[str, _ReleaseField], ...]:
        """Only real byte releases can wake another waiter."""
        events = tuple(
            event for event in self.release_events
            if isinstance(size := event.get("released_bytes"), (int, float)) and size > 0.0)
        self.release_events.clear()
        return events

    def live_grants(self, replica: int, stage: int) -> float:
        return float(self.granted[replica][stage])
