# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Request cache admission, resizing and asynchronous lifetimes.

[Role] Manage the logical request demand and its live reader holds.
[Invariants] Retired requests keep physical backing until the corresponding
  consumers release it. Admission includes every retained range.
[Timeouts & Locks] Bounded by active requests, ranks and reader holds. No locks or I/O.
[Side-Effect Policy] Updates request ownership and queues for delayed release.
"""
from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import NotRequired, Protocol, TypedDict

from ..runtime.contracts import Event, EventKey, LocalBoundaryToken, ReaderKey
from .cache import _MemoryCacheMixin
from .contracts import _half_open_ranges, _HoldBindingValue, _HoldSnapshot
from .grants import _GrantDecision, _MemoryGrantsMixin
from .residency import _CohortRows, _HbmUsage, _HoldEvent, _HostUsage, _RangesInput, _RankRows

_Boundary = Event | EventKey | LocalBoundaryToken


class _Admission(TypedDict):
    demand: tuple[float, ...]
    physical: tuple[float, ...]
    physical_ranks: _RankRows
    demand_ranks: _RankRows
    demand_staging: tuple[float, ...]
    demand_staging_ranks: _RankRows
    physical_staging: tuple[float, ...]
    physical_staging_ranks: _RankRows
    cohort_owner_ranks: NotRequired[_CohortRows]
    cohort_staging_ranks: NotRequired[_CohortRows]
    cohort_logical_owner_ranks: NotRequired[_CohortRows]
    cohort_logical_staging_ranks: NotRequired[_CohortRows]
    host_demand: float
    host_physical: float
    query_tokens: int
    candidate_hbm: _HbmUsage
    candidate_host: _HostUsage
    ok: bool


class _MemoryRequestsMixin(_MemoryCacheMixin, _MemoryGrantsMixin, Protocol):
    def _replicate_ranks(self, values: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(float(values[stage]) for _ in range(self.width))
            for stage in range(self.case.runtime.parallel.pp)
        )

    def _physical_union(
        self, key: tuple[int, str], demand: tuple[float, ...], host_demand: float,
        staging_demand: tuple[float, ...],
        demand_ranks: Sequence[Sequence[float]] | None = None, staging_ranks: Sequence[Sequence[float]] | None = None,
    ) -> tuple[tuple[float, ...], float, tuple[float, ...], _RankRows, _RankRows]:
        """Physical backing/staging union across ranks, host and stages."""
        p = self.case.runtime.parallel
        if demand_ranks is None:
            demand_ranks = self._replicate_ranks(demand)
        if staging_ranks is None:
            staging_ranks = self._replicate_ranks(staging_demand)
        holds = self.async_consumer_holds.get(key)
        physical_ranks = [
            [float(demand_ranks[stage][rank]) for rank in range(self.width)]
            for stage in range(p.pp)
        ]
        physical_staging_ranks = [
            [float(staging_ranks[stage][rank]) for rank in range(self.width)]
            for stage in range(p.pp)
        ]
        hosts = [float(host_demand)]
        if holds:
            for snapshot in holds.values():
                rank_stages = snapshot.rank_stages or self._replicate_ranks(
                    snapshot.stages)
                rank_staging = snapshot.rank_staging or self._replicate_ranks(
                    snapshot.staging)
                for stage in range(p.pp):
                    for rank in range(self.width):
                        physical_ranks[stage][rank] = max(
                            physical_ranks[stage][rank],
                            float(rank_stages[stage][rank]))
                        physical_staging_ranks[stage][rank] = max(
                            physical_staging_ranks[stage][rank],
                            float(rank_staging[stage][rank]))
                hosts.append(float(snapshot.host_dram))
        physical = tuple(max(row) for row in physical_ranks)
        host_physical = max(hosts)
        physical_staging = tuple(max(row) for row in physical_staging_ranks)
        return (physical, host_physical, physical_staging,
                tuple(tuple(row) for row in physical_ranks),
                tuple(tuple(row) for row in physical_staging_ranks))

    def _set_physical(
        self, replica: int, key: tuple[int, str], physical: tuple[float, ...],
        host_physical: float, staging_physical: tuple[float, ...] | None = None,
        *, physical_ranks: Sequence[Sequence[float]] | None = None, staging_ranks: Sequence[Sequence[float]] | None = None,
    ) -> None:
        changed = self.owners.get(key) != tuple(physical)
        self.owners[key] = tuple(physical)
        self.owner_ranks[key] = (
            tuple(tuple(row) for row in physical_ranks)
            if physical_ranks is not None else self._replicate_ranks(physical))
        host_before = self.host_dram_owners.get(key, 0.0)
        self.host_dram_owners[key] = float(host_physical)
        changed = changed or float(host_before) != float(host_physical)
        if staging_physical is not None:
            before = self.staging_owners.get(key)
            self.staging_owners[key] = tuple(staging_physical)
            self.staging_owner_ranks[key] = (
                tuple(tuple(row) for row in staging_ranks)
                if staging_ranks is not None else
                self._replicate_ranks(staging_physical))
            changed = changed or before != tuple(staging_physical)
        self._sync_usage()

    def _resolve_request_query_tokens(
        self,
        key: tuple[int, str],
        *,
        query_tokens: int | None = None,
        proposal_tokens: int | None = None,
    ) -> int | None:
        if query_tokens is not None:
            if isinstance(query_tokens, bool) or not isinstance(query_tokens, int) or query_tokens < 1:
                raise ValueError("memory_admission_query_tokens_requires_positive_integer")
            return int(query_tokens)
        if proposal_tokens is not None:
            if isinstance(proposal_tokens, bool) or not isinstance(proposal_tokens, int) or proposal_tokens < 0:
                raise ValueError("memory_admission_proposal_tokens_requires_nonnegative_integer")
            return int(proposal_tokens) + 1
        return self.request_query_tokens.get(key)

    def _resident_admission(
        self, replica: int, request: str, tokens: int,
        *, query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode",
    ) -> _Admission:
        key = replica, request
        eff_q = self._resolve_request_query_tokens(
            key, query_tokens=query_tokens, proposal_tokens=proposal_tokens,
        )
        resident_ranks, staging_ranks = self._kv_residency_ranks(
            tokens, query_tokens=eff_q, phase=phase,
        )
        demand = tuple(max(row) for row in resident_ranks)
        demand_staging = tuple(max(row) for row in staging_ranks)
        host_demand = self.host_dram_cache_bytes(tokens, query_tokens=eff_q, phase=phase)
        (physical, host_physical, physical_staging,
         physical_ranks, physical_staging_ranks) = self._physical_union(
            key, demand, host_demand, demand_staging,
            demand_ranks=resident_ranks, staging_ranks=staging_ranks)
        p = self.case.runtime.parallel
        request_usage = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        staging_usage = [
            [[0.0] * self.width for _ in range(p.pp)] for _ in range(p.dp)
        ]
        for stage in range(p.pp):
            for rank in range(self.width):
                request_usage[replica][stage][rank] = float(
                    physical_ranks[stage][rank])
                staging_usage[replica][stage][rank] = float(
                    physical_staging_ranks[stage][rank])
        host_request = [0.0] * p.dp
        host_request[replica] = float(host_physical)
        hbm, host = self._state_usage(
            exclude_request=key, request_usage=request_usage,
            staging_usage=staging_usage, host_request=host_request)
        resolved_q = self._effective_cache_query_tokens(eff_q)
        return {
            "demand": demand, "physical": physical,
            "physical_ranks": physical_ranks,
            "demand_ranks": tuple(tuple(row) for row in resident_ranks),
            "demand_staging": demand_staging,
            "demand_staging_ranks": tuple(tuple(row) for row in staging_ranks),
            "physical_staging": physical_staging,
            "physical_staging_ranks": physical_staging_ranks,
            "host_demand": float(host_demand),
            "host_physical": float(host_physical),
            "query_tokens": int(resolved_q),
            "candidate_hbm": hbm, "candidate_host": host,
            "ok": self._usage_budget_ok(hbm, host),
        }

    def admissible_tokens(
        self, replica: int, request: str, tokens: int, *, granularity: int = 1,
        query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode",
    ) -> int:
        """Largest requested KV span that fits without changing the ledger.

        This is a capacity feedback query, not a dispatch decision.  The
        Scheduler/Engine owner decides whether to use a smaller chunk and must
        record the actual chosen span.  A fixed infeasible plan is never
        rewritten to a different dtype/algorithm.  HBM and host DRAM use the
        same candidate calculation as ``resize``, including every physical
        rank's own budget.
        """
        if not 0 <= replica < self.case.runtime.parallel.dp:
            raise ValueError("memory_admission_replica_out_of_range")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError("memory_admission_tokens_requires_nonnegative_integer")
        if isinstance(granularity, bool) or not isinstance(granularity, int) or granularity < 1:
            raise ValueError("memory_admission_granularity_requires_positive_integer")
        lo, hi, best = 0, int(tokens), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if mid % granularity:
                mid -= mid % granularity
            if mid < lo:
                break
            candidate = self._resident_admission(
                replica, request, mid,
                query_tokens=query_tokens, proposal_tokens=proposal_tokens,
                phase=phase,
            )
            if candidate["ok"]:
                best = max(best, mid)
                lo = mid + granularity
            else:
                hi = mid - granularity
        return int(best)

    def admission_decision(
        self, replica: int, request: str, tokens: int,
        *, query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode",
    ) -> _GrantDecision:
        """Pure request-admission decision with the same refusal vocabulary.

        ``admissible_tokens`` answers "how much fits"; this answer separates a
        shortfall that another live holder's real release can repair from a
        demand that can never fit in this replica.  It consumes the identical
        ``_resident_admission`` candidate used by ``resize``.
        """
        if not 0 <= replica < self.case.runtime.parallel.dp:
            raise ValueError("memory_admission_replica_out_of_range")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError("memory_admission_tokens_requires_nonnegative_integer")
        key = (replica, request)
        candidate = self._resident_admission(
            replica, request, tokens,
            query_tokens=query_tokens, proposal_tokens=proposal_tokens,
            phase=phase,
        )
        base_hbm, base_host = self._state_usage(exclude_request=key)
        decision = self._grant_decision_payload(
            replica, candidate["candidate_hbm"], candidate["candidate_host"],
            base_hbm, base_host, [], exclude_request=key)
        decision.update({
            "request": request, "tokens": int(tokens),
            "query_tokens": int(candidate["query_tokens"]),
            "physical_ranks": candidate["physical_ranks"],
        })
        return decision

    def resize(
        self, replica: int, request: str, tokens: int,
        *, query_tokens: int | None = None, proposal_tokens: int | None = None,
        phase: str = "decode", valid_tokens: int | None = None,
    ) -> bool:
        key = replica, request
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
            or self.logical_owners.get(key) != candidate["demand"]
            or self.host_dram_owners.get(key) != candidate["host_physical"]
            or self.staging_owners.get(key) != candidate["physical_staging"]
            or self.request_query_tokens.get(key) != candidate["query_tokens"]
        )
        self._set_physical(
            replica, key, candidate["physical"], candidate["host_physical"],
            candidate["physical_staging"],
            physical_ranks=candidate["physical_ranks"],
            staging_ranks=candidate["physical_staging_ranks"])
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

    def active_verify_token_width(self, replica: int) -> int:
        """Exact active verify width ``sum(1 + k_i)`` across live requests on ``replica``."""
        return int(sum(
            width for (rep, req), width in self.request_query_tokens.items()
            if rep == int(replica) and (rep, req) not in self.retired_requests
        ))

    def _free_request(self, replica: int, request: str) -> None:
        """Remove the request's physical cache once it is safe to do so."""
        key = (replica, request)
        before = self._replica_occupied(replica)
        self.async_consumer_holds.pop(key, None)
        self._request_hold_tokens.pop(key, None)
        self.logical_owners.pop(key, None)
        self.logical_owner_ranks.pop(key, None)
        self.logical_host_owners.pop(key, None)
        self.logical_staging_owners.pop(key, None)
        self.logical_staging_rank.pop(key, None)
        self.staging_owners.pop(key, None)
        self.staging_owner_ranks.pop(key, None)
        self.request_tokens.pop(key, None)
        self.request_valid_tokens.pop(key, None)
        self.request_phases.pop(key, None)
        self.request_query_tokens.pop(key, None)
        self.request_versions.pop(key, None)
        self.retired_requests.discard(key)
        self.delayed_owners.pop(key, None)
        sizes = self.owners.pop(key, (0.0,) * len(self.weights))
        self.owner_ranks.pop(key, None)
        self.host_dram_owners.pop(key, None)
        self._sync_usage()
        released = max(0.0, before - self._replica_occupied(replica))
        if any(size > 0.0 for size in sizes):
            self.budget_version += 1
            self.release_events.append({
                "kind": "request", "replica": replica, "request": request,
                "stages": sizes, "released_bytes": released,
            })

    def release(self, replica: int, request: str) -> None:
        """Retire a request without clearing unfinished async consumers.

        A live request's current consumer completing does not retire the
        request; a retired request's final consumer is the actual free point.
        Retirement immediately recomputes the physical union of the remaining
        readers, so an unreferenced old tail is not retained.
        """
        key = (replica, request)
        if key in self.async_consumer_holds and self.async_consumer_holds[key]:
            self.retired_requests.add(key)
            self.request_tokens[key] = 0
            self.request_valid_tokens[key] = 0
            self.logical_owners[key] = (0.0,) * len(self.weights)
            self.logical_owner_ranks[key] = tuple(
                (0.0,) * self.width for _ in range(self.case.runtime.parallel.pp))
            self.logical_host_owners[key] = 0.0
            self.logical_staging_owners[key] = (0.0,) * len(self.weights)
            self.logical_staging_rank[key] = tuple(
                (0.0,) * self.width for _ in range(self.case.runtime.parallel.pp))
            self.delayed_owners.pop(key, None)
            zeros = (0.0,) * len(self.weights)
            (physical, host_physical, physical_staging,
             physical_ranks, staging_ranks) = self._physical_union(
                key, zeros, 0.0, zeros)
            self._set_physical(
                replica, key, physical, host_physical, physical_staging,
                physical_ranks=physical_ranks,
                staging_ranks=staging_ranks)
            self.budget_version += 1
            return
        self._free_request(replica, request)

    def force_release(self, replica: int, request: str) -> None:
        """Cancel/rollback escape hatch: drop holds and free immediately."""
        key = (replica, request)
        self.async_consumer_holds.pop(key, None)
        self.retired_requests.discard(key)
        self._free_request(replica, request)

    def _hold_binding(self, storage: str | None, ranges: _RangesInput | None, generation: int | None, event: _HoldEvent | None) -> tuple[tuple[str, _HoldBindingValue], ...]:
        return (
            ("event", event), ("generation", generation),
            ("ranges", tuple(row if isinstance(row, (int, float)) else tuple(row) for row in ranges or ())),
            ("storage", storage),
        )

    def _retain_typed_readers(self, replica: int, grant: str, consumer: str,
                              event: _HoldEvent | None) -> tuple[ReaderKey, ...] | None:
        """Register the canonical reader lease for one named grant reader.

        Returns an empty tuple when no runtime ledger is adopted, or the real
        ReaderKey tuple.  Returns ``None`` if a lease cannot be registered so
        the caller leaves its own holder projection unchanged.
        """
        if self.ledger_domain is None:
            return ()
        keys = self._typed_grants.get((replica, grant), ())
        if not keys:
            return ()
        from ..runtime.ledger import Ledger as _Ledger
        from ..runtime.ledger import LedgerError
        reader = event if event is not None else self._ledger_boundary()
        retained = []
        try:
            for allocation in keys:
                retained.append(_Ledger.retain_reader(
                    self.runtime_state.value, allocation, reader=reader))
        except LedgerError:
            for reader_key in retained:
                with contextlib.suppress(LedgerError):
                    _Ledger.retire_reader(self.runtime_state.value, reader_key)
            return None
        return tuple(retained)

    @staticmethod
    def _grant_reader_holder(
        replica: int, grant: str, consumer: str,
    ) -> tuple[int, str, str, str]:
        return (replica, "grant_reader", str(grant), str(consumer))

    def hold_for_async_consumer(
        self, replica: int, request: str, consumer: str, *,
        storage: str | None = None, ranges: _RangesInput | None = None, generation: int | None = None,
        event: _HoldEvent | None = None, grant: str | None = None, rank: int | None = None,
    ) -> bool:
        """Register one async consumer that still reads a real holder.

        With ``grant`` the reader references that grant's physical backing, so
        releasing the grant handle does not free bytes before this reader's
        last-use event.  Without it the legacy request-cache hold is unchanged.
        Repeating the same handle/binding is idempotent; a different binding
        under the same consumer name is refused and leaves the first reader
        untouched.
        """
        if not consumer:
            raise ValueError("memory_async_consumer_name_required")
        if grant is not None:
            record = self._grant_records.get((replica, str(grant)))
            if record is None:
                return False
            if rank is not None:
                record_rank = record.get("rank")
                if record_rank is None or int(rank) != int(record_rank):
                    return False
            record_generation = record["generation"]
            if generation is not None and record_generation is not None and generation != record_generation:
                return False
            ref_ranges = (
                _half_open_ranges(ranges, record["bytes"])
                if ranges is not None else record.get("_ranges"))
            ref = self._make_ref(
                replica, rank=record.get("rank"), stage=record["stage"],
                storage=record.get("storage"), tier=record.get("tier", "hbm"),
                physical_key=record.get("physical_key"),
                generation=record.get("generation"),
                size=record["bytes"], ranges=ref_ranges,
                host_bytes=record.get("host_bytes", 0.0))
            readers = self._grant_readers.get((replica, str(grant)))
            existing = readers.get(consumer) if readers else None
            if existing is not None:
                return (
                    existing.get("ref") == ref
                    and existing.get("generation") == generation
                    and existing.get("event") == event
                    and existing.get("storage") == storage
                    and tuple(existing.get("ranges") or ())
                    == tuple(ref_ranges or ()))
            holder = self._grant_reader_holder(replica, str(grant), consumer)
            hbm, candidate_host = self._state_usage(extra_holders=[(holder, (ref,))])
            if not self._usage_budget_ok(hbm, candidate_host) or self._additional_pool_shortfalls([(holder, (ref,))]):
                return False
            typed_readers = self._retain_typed_readers(
                replica, str(grant), consumer, event)
            if typed_readers is None:
                return False
            self._set_ref(holder, (ref,))
            self._grant_readers.setdefault(
                (replica, str(grant)), {})[consumer] = {
                "ref": ref, "generation": generation, "event": event,
                "storage": storage, "ranges": tuple(ref_ranges or ()),
                "rank": ref.rank, "readers": typed_readers,
            }
            self._sync_usage()
            self.budget_version += 1
            return True
        key = (replica, request)
        if key not in self.owners:
            return False
        stages = self.logical_owners.get(
            key, self.owners.get(key, (0.0,) * len(self.weights)))
        rank_stages = self.logical_owner_ranks.get(key)
        if rank_stages is None:
            rank_stages = self._replicate_ranks(stages)
        host = self.logical_host_owners.get(
            key, self.host_dram_owners.get(key, 0.0))
        staging = self.logical_staging_owners.get(
            key, (0.0,) * len(self.weights))
        rank_staging = self.logical_staging_rank.get(key)
        if rank_staging is None:
            rank_staging = self._replicate_ranks(staging)
        binding = self._hold_binding(storage, ranges, generation, event)
        snapshot = _HoldSnapshot(
            tuple(stages), float(host), self.request_versions.get(key, 0),
            tuple(staging), binding,
            tuple(tuple(row) for row in rank_stages),
            tuple(tuple(row) for row in rank_staging),
        )
        holds = self.async_consumer_holds.get(key)
        existing_hold = holds.get(consumer) if holds else None
        if existing_hold is not None:
            return existing_hold == snapshot
        self.async_consumer_holds.setdefault(key, {})[consumer] = snapshot
        if key in self.request_tokens:
            held_alloc = int(self.request_tokens.get(key, 0))
            held_valid = int(self.request_valid_tokens.get(key, held_alloc))
            held_phase = str(self.request_phases.get(key, "decode") or "decode")
            self._request_hold_tokens.setdefault(key, {})[consumer] = (
                held_alloc, held_valid, held_phase,
            )
        self.budget_version += 1
        return True

    def release_async_consumer(
        self, replica: int, request: str, consumer: str, *,
        generation: int | None = None, event: _HoldEvent | None = None, rank: int | None = None,
    ) -> bool:
        """Complete one consumer; only the real last reference frees bytes."""
        key = (replica, request)
        holds = self.async_consumer_holds.get(key)
        if holds and consumer in holds:
            if rank is not None:
                # A request-cache hold has no single physical rank; a
                # rank-qualified completion belongs to an explicit reader.
                return False
            snapshot = holds[consumer]
            binding = dict(snapshot.binding)
            bound_generation = binding.get("generation")
            if generation is not None and isinstance(bound_generation, int) and generation != bound_generation:
                return False
            bound_event = binding.get("event")
            if event is not None and event != bound_event:
                return False
            before = self._replica_occupied(replica)
            del holds[consumer]
            if not holds:
                del self.async_consumer_holds[key]
            held_map = self._request_hold_tokens.get(key)
            if held_map is not None:
                held_map.pop(consumer, None)
                if not held_map:
                    del self._request_hold_tokens[key]
            if key in self.retired_requests and not holds:
                self._free_request(replica, request)
            elif key in self.owners:
                demand = self.logical_owners.get(key, (0.0,) * len(self.weights))
                demand_ranks = self.logical_owner_ranks.get(key)
                host_demand = self.logical_host_owners.get(key, 0.0)
                staging_demand = self.logical_staging_owners.get(
                    key, (0.0,) * len(self.weights))
                staging_rank = self.logical_staging_rank.get(key)
                (physical, host_physical, physical_staging,
                 physical_ranks, staging_ranks) = self._physical_union(
                    key, demand, host_demand, staging_demand,
                    demand_ranks=demand_ranks, staging_ranks=staging_rank)
                self._set_physical(
                    replica, key, physical, host_physical, physical_staging,
                    physical_ranks=physical_ranks,
                    staging_ranks=staging_ranks)
                self.budget_version += 1
            self.release_events.append({
                "kind": "async_consumer", "replica": replica,
                "request": request, "consumer": consumer,
                "stages": snapshot.stages, "host_dram": snapshot.host_dram,
                "staging": snapshot.staging, "version": snapshot.version,
                "binding": dict(snapshot.binding),
                "released_bytes": max(
                    0.0, before - self._replica_occupied(replica)),
            })
            return True
        return self.release_grant_reader(
            replica, request, consumer, generation=generation, event=event,
            rank=rank)

    def release_grant_reader(
        self, replica: int, grant: str, consumer: str, *,
        generation: int | None = None, event: _HoldEvent | None = None, rank: int | None = None,
    ) -> bool:
        """Complete one explicit grant reader without disturbing request holds."""
        readers = self._grant_readers.get((replica, str(grant)))
        if not readers or consumer not in readers:
            return False
        snapshot = readers[consumer]
        if rank is not None and int(snapshot["ref"].rank) != int(rank):
            return False
        bound_generation = snapshot.get("generation")
        if (generation is not None and bound_generation is not None
                and int(generation) != int(bound_generation)):
            return False
        bound_event = snapshot.get("event")
        if event is not None and event != bound_event:
            return False
        if self.ledger_domain is not None:
            from ..runtime.ledger import Ledger as _Ledger
            from ..runtime.ledger import LedgerError
            for reader_key in snapshot.get("readers", ()):
                with contextlib.suppress(LedgerError):
                    _Ledger.retire_reader(self.runtime_state.value, reader_key)
        before_hbm, before_host = self._state_usage()
        self._set_ref(self._grant_reader_holder(replica, str(grant), consumer), ())
        del readers[consumer]
        if not readers:
            del self._grant_readers[(replica, str(grant))]
        self._sync_usage()
        after_hbm, after_host = self._state_usage()
        released_bytes = self._freed_total_bytes(before_hbm, before_host, after_hbm, after_host)
        self.release_events.append({
            "kind": "grant_reader", "replica": replica,
            "grant": grant, "consumer": consumer,
            "binding": snapshot,
            "released_bytes": released_bytes,
        })
        self.budget_version += 1
        return True

    def is_retired(self, replica: int, request: str) -> bool:
        return (replica, request) in self.retired_requests

    def pending_async_consumers(self, replica: int, request: str) -> tuple[str, ...]:
        return tuple(sorted(self.async_consumer_holds.get((replica, request), ())))

    def defer_release(self, replica: int, request: str, steps: int | None = None) -> None:
        """Retain KV ownership for finished requests across async scheduling lookahead steps."""
        delay = self.async_delayed_release_steps if steps is None else max(0, int(steps))
        if delay <= 0 or (replica, request) not in self.owners:
            self.release(replica, request)
            return
        self.delayed_owners[replica, request] = (delay, self.owners[replica, request])
        pinned = [0.0] * len(self.weights)
        for (rep, _), (_, sizes) in self.delayed_owners.items():
            if rep == replica:
                pinned = [cur + sz for cur, sz in zip(pinned, sizes, strict=True)]
        self.peak_delayed_release[replica] = [
            max(old, new) for old, new in zip(self.peak_delayed_release[replica], pinned, strict=True)
        ]

    def has_delayed_releases(self, replica: int) -> bool:
        return any(rep == replica for rep, _ in self.delayed_owners)

    def step_delayed_releases(self, replica: int) -> None:
        for (rep, req), (rem, sizes) in list(self.delayed_owners.items()):
            if rep != replica:
                continue
            if rem <= 1:
                self.release(replica, req)
            else:
                self.delayed_owners[rep, req] = (rem - 1, sizes)

    def flush_delayed_releases(self, replica: int | None = None) -> None:
        for rep, req in list(self.delayed_owners):
            if replica is None or rep == replica:
                self.release(rep, req)
