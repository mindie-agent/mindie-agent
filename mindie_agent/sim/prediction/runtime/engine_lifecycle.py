# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Buffer admission, memory-grant lifecycle, task start/completion and settle.

[Role] Admit ready tasks against per-unit pool capacities and attached memory
  ledgers, publish task starts/completions and drain zero-time settle rounds.
[Invariants] Grants release only at the declared free boundary (or after any
  live ``last_use`` event); settle rounds are bounded by ``zero_progress_limit``.
[Timeouts & Locks] Bounded virtual settle loop; no threads, sleeps, locks or I/O.
[Side-Effect Policy] Mutates Engine allocations, grants, traces and frontier heaps.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from . import frontier
from ._engine_hbm_bus import (
    _HbmTaskRuntime,
    _split_uncoupled_hbm_bus_task,
    _task_needs_hbm_bus_split,
)
from .accel_runtime import NativeRuntime
from .contracts import EngineObserver, OccurrenceKey
from .engine_prepare import _STAGE_PREPARATION_CACHE_LIMIT
from .engine_solo_step import _LiveStepRecord
from .engine_types import (
    Allocation,
    Event,
    EventCallback,
    ExecutionError,
    _binding_for,
    _memory_binding,
    _MemoryField,
    _MemoryGrant,
    _Task,
    _units_to_mask,
)
from .execution_trace import ExecutionRecorder
from .state import RuntimeState, _OccurrenceMetrics

_GRAPH_PERIODIC_OPAQUE_TASK_LIMIT = 256


if TYPE_CHECKING:
    from .accel_bridge import NativeBackend


@runtime_checkable
class _ReleaseByGeneration(Protocol):
    def release_grant(
        self, replica: int, name: str, *, generation: Slot[int], event: Slot[_MemoryField],
    ) -> bool: ...


@runtime_checkable
class _LifecycleRuntime(NativeRuntime, _HbmTaskRuntime, Protocol):
    """Live frontier and service callbacks required during task lifecycle changes."""


class _EngineLifecycleMixin(RuntimeState):
    if TYPE_CHECKING:
        _accel: Slot[NativeBackend]
        _wave_recorder: Slot[EngineObserver]
        _live_read_step_rec: Slot[_LiveStepRecord]
        _native_slots: dict[int, int]
        _native_seqs: set[int]
        _native_active: int
        _hbm_accounting_serviced: dict[str, float]
        _hbm_acct_live: int
        _fifo_live: int
        _inline_blocked: int
        _partial_placed_live: dict[str, int]
        _seen_floor_peaks: set[int]

        def _is_live_fold_task(self, key: int, task: _Task) -> bool: ...
        def task_uses_fifo(self, task: _Task) -> bool: ...
        def task_blocks_native(self, task: _Task) -> bool: ...
        def fifo_resource_names(self) -> frozenset[str]: ...
        def _wake(self, event: Event, *, native: bool = False) -> None: ...
        def _push_ready(self, key: int) -> None: ...
        def resolve(self, event: Event) -> None: ...
        def submit(
            self, name: str, *, after: tuple[Event, ...], on_complete: EventCallback,
        ) -> Event: ...

    _limit_periodic_graph_snapshots = False

    def _periodic_graph_snapshot_blocked(self) -> bool:
        # Pending host and graph tasks carry absolute occurrence identities.
        # Capturing a large tail at each tile boundary costs more than replay.
        return (self._limit_periodic_graph_snapshots
                and len(self._tasks) - len(self._periodic_tasks) > _GRAPH_PERIODIC_OPAQUE_TASK_LIMIT)

    def _can_allocate(self, task: _Task) -> bool:
        if not task.acquire and not task.allocation_demands:
            # No live buffer, no pool demand and no grant: admission is exact.
            return True
        allocs = self.allocations
        if allocs:
            for item in task.acquire:
                if item.name in allocs:
                    raise ExecutionError(f"allocation_already_live:{item.name}")
        ledger = task.memory_ledger.value if task.memory_ledger.present else None
        pools = task.memory_pools or self.memory_pools
        prep = task.prepared.value if task.prepared.present else None
        if (prep is not None
                and (ledger is None or prep.acquire_pools.isdisjoint(pools))):
            p_masks = prep.pool_unit_masks
            if p_masks.present:
                pool_masks = self._pool_unit_masks
                disjoint = True
                for p_name, p_m in p_masks.value:
                    if pool_masks.get(p_name, 0) & p_m:
                        disjoint = False
                        break
                if disjoint:
                    return prep.fits_empty_pools
            else:
                unit_alloc_fast = self._sync_unit_allocated()
                if (not unit_alloc_fast
                        or prep.demand_keys.isdisjoint(unit_alloc_fast)):
                    return prep.fits_empty_pools
        replica = task.memory_replica
        stage = task.memory_stage
        unit_alloc = self._sync_unit_allocated()
        engine_pools = self.pools
        # Static amounts belong to the prepared stage; only current occupancy
        # is reevaluated as other streams acquire and release the same units.
        for key, amount in task.allocation_demands:
            # The T08 Memory ledger owns the attached HBM/host pools; do not
            # count the same bytes in both Engine and Memory.
            if ledger is not None and key[0] in pools:
                continue
            if unit_alloc.get(key, 0) + amount > engine_pools[key[0]]:
                return False
        if (ledger is not None and not task.memory_granted
                and any(item.pool in pools for item in task.acquire)):
            defaults = _memory_binding(task.metadata)
            bindings = task.memory_bindings.value_or({})
            grants: list[dict[str, _MemoryField]] = []
            for item in task.acquire:
                if item.pool not in pools:
                    continue
                spec: dict[str, _MemoryField] = {"name": item.name, "bytes": float(item.size)}
                spec.update(defaults)
                override = _binding_for(item.name, bindings)
                if override:
                    spec.update(override)
                stage_value = spec.get("stage", stage)
                if not isinstance(stage_value, (int, float, str)):
                    raise ExecutionError(f"memory_grant_stage_invalid:{item.name}")
                spec["stage"] = int(stage_value)
                # A binding may declare the range/bytes in its own physical
                # unit. Engine keeps the declared unit for T08 range checks and
                # never silently rescales a caller's bytes.
                spec.setdefault("replica", replica)
                grants.append(spec)
            if grants:
                granted = ledger.grant_batch(replica, grants, stage=stage)
                if not granted:
                    return False
                task.memory_granted = True
                task.memory_grant_names = tuple(
                    str(spec["name"]) for spec in grants)
                for spec in grants:
                    name = str(spec["name"])
                    grant_stage = spec["stage"]
                    assert isinstance(grant_stage, int)
                    record: _MemoryGrant = {
                        "replica": replica, "ledger": ledger,
                        "binding": dict(spec),
                        "stage": grant_stage,
                    }
                    self._memory_grants[name] = record
                self._alloc_state_version += 1
        return True

    def _release_memory_grant(self, name: str) -> None:
        name = str(name)
        record = self._memory_grants.get(name)
        if record is None:
            self._memory_pending.discard(name)
            return
        last_use = record["binding"].get("last_use")
        if isinstance(last_use, Event) and not last_use.done:
            # The logical free happened, but the real last reader/copy is
            # still running. Keep the physical grant and release exactly at
            # that event instead of reusing the block for another request.
            if name not in self._memory_pending:
                self._memory_pending.add(name)
                def release(_event: Event) -> None:
                    self._release_memory_grant(name)

                self.submit(
                    f"memory_last_use:{name}", after=(last_use,),
                    on_complete=release)
            return
        self._memory_pending.discard(name)
        record = self._memory_grants.pop(name)
        self._alloc_state_version += 1
        ledger = record["ledger"]
        binding = record["binding"]
        if isinstance(ledger, _ReleaseByGeneration):
            generation = binding.get("generation")
            released = ledger.release_grant(
                record["replica"], name,
                generation=Slot.of(int(generation)) if isinstance(generation, (int, float, str)) else EMPTY_SLOT,
                event=Slot.of(bound_event) if (bound_event := binding.get("event")) is not None else EMPTY_SLOT)
        else:
            # Routing ledger used by PD endpoints: it dispatches a real
            # endpoint release by name and has no per-generation overload.
            released = bool(ledger.release_grants(record["replica"], [name]))
        if not released:
            # Re-insert so the real holder is not silently forgotten, then
            # surface the mismatch instead of freeing a younger generation.
            self._memory_grants[name] = record
            self._alloc_state_version += 1
            raise ExecutionError(f"memory_release_binding_mismatch:{name}")

    def _complete(self, task: _Task, moment: Slot[float] = EMPTY_SLOT, native: bool = False) -> None:
        key = task.event.sequence
        now = moment.value_or(self.now)
        task.event.time = now
        if self._periodic_runs:
            if key not in self._periodic_tasks and not self._is_live_fold_task(key, task):
                self._external_completions += 1
            self._periodic_tasks.pop(key, None)
        elif self._periodic_tasks:
            self._periodic_tasks.pop(key, None)
        if task.free:
            self._release_task_allocations(task, now)
        live_rec = self._live_read_step_rec.value if self._live_read_step_rec.present else None
        if task.deliveries:
            deliv = self.delivered
            acc = task.delivered_acc
            totals: defaultdict[str, float] = defaultdict(float)
            for ctr_id, amt in task.deliveries:
                if amt > 0.0:
                    totals[ctr_id] += amt
            for ctr_id, total_amt in totals.items():
                previous = acc.value.get(ctr_id) if acc.present else None
                prev = 0.0 if previous is None else previous
                rem_amt = total_amt - prev
                if rem_amt > 0.0:
                    if ctr_id in deliv:
                        deliv[ctr_id] += rem_amt
                    else:
                        deliv[ctr_id] = rem_amt
                    if live_rec is not None:
                        live_rec["delivered"].setdefault(ctr_id, []).append(rem_amt)
                    if acc.present:
                        acc.value[ctr_id] = total_amt
            if self._delivery_live > 0:
                self._delivery_live -= 1
        if task.hbm_accounting:
            acct_serviced = self._hbm_accounting_serviced
            credited = task.hbm_credited.value_or({})
            for entry in task.hbm_accounting:
                base = entry[0]
                rem_at_bind = entry[2] + entry[3]
                delta = rem_at_bind - credited.get(base, 0.0)
                if delta > 0.0:
                    task.service[base] = task.service.get(base, 0.0) + delta
                    self.serviced[base] = self.serviced.get(base, 0.0) + delta
                    acct_serviced[base] = acct_serviced.get(base, 0.0) + delta
                    if live_rec is not None:
                        live_rec["serviced"].setdefault(base, []).append(delta)
                        live_rec["hbm_accounting"].setdefault(base, []).append(delta)
            if self._hbm_acct_live > 0:
                self._hbm_acct_live -= 1
        if not task.is_split_child and task.metadata:
            occurrence = (task.occurrence.value if task.occurrence.present else None)
            if isinstance(occurrence, OccurrenceKey):
                metrics = self.occurrence_metrics.setdefault(
                    str(occurrence.launch), _OccurrenceMetrics(occurrence),
                )
                metrics.completed += 1
                for resource, amount in task.service.items():
                    prior = metrics.service.get(resource)
                    metrics.service[resource] = amount if prior is None else prior + amount
        if key in self._active:
            self._active.discard(key)
            if task.latency > 0.0 and self._latency_active:
                self._latency_active.discard(key)
            if task.coupled:
                self._coupled_active -= 1
            if task.placement:
                self._placed_active -= 1
        if self._completable_seen:
            self._completable_seen.discard(key)
        if self._fifo_live and self.task_uses_fifo(task):
            self._fifo_live -= 1
        if self._inline_blocked and self.task_blocks_native(task):
            self._inline_blocked -= 1
        prep = task.prepared.value if task.prepared.present else None
        if prep is not None and prep.partial_placed_resources:
            live_partial = self._partial_placed_live
            for rname in prep.partial_placed_resources:
                rem_cnt = live_partial.get(rname, 0) - 1
                if rem_cnt > 0:
                    live_partial[rname] = rem_cnt
                else:
                    live_partial.pop(rname, None)
        del self._tasks[key]
        if not task.is_split_child:
            self.completed_count += 1
            t_ml = self._trace_maxlen
            if t_ml:
                tdq = self._trace_dq
                if t_ml > 0 and len(tdq) == t_ml:
                    self.trace_dropped += 1
                    evicted = tdq[0]
                    if isinstance(evicted, dict):
                        ev_svc = evicted.get("serviced")
                        ev_s_raw, ev_e_raw = evicted.get("start_ms"), evicted.get("end_ms")
                        ev_name_raw = evicted.get("task")
                    else:
                        ev_name_raw, _, start, ev_e_raw, _, ev_svc, _, _, _ = evicted
                        ev_s_raw = start.value if start.present else None
                    if (isinstance(ev_svc, dict) and isinstance(ev_s_raw, (int, float))
                            and isinstance(ev_e_raw, (int, float)) and ev_e_raw > ev_s_raw):
                        ev_name = str(ev_name_raw)
                        parts = ev_name.split(":")
                        ev_key = ":".join(parts[:3]) if len(parts) >= 3 else ev_name
                        spans = self._evicted_service_spans.setdefault(ev_key, [])
                        ev_s, ev_e = float(ev_s_raw), float(ev_e_raw)
                        if spans and ev_s <= spans[-1][1]:
                            spans[-1] = (min(spans[-1][0], ev_s), max(spans[-1][1], ev_e))
                        else:
                            spans.append((ev_s, ev_e))
                tdq.append((
                    task.event.name, task.owner,
                    Slot.of(task.event.started) if task.event.started is not None else EMPTY_SLOT, now,
                    task.demand, task.service, task.metadata,
                    task.placement, task.coupled,
                ))
                self._trace_appends += 1
        if native:
            self._native_slots.pop(key, None)
            self._native_seqs.discard(key)
            if self._native_active > 0:
                self._native_active -= 1
        waiters = task.event._waiters
        ledger_state = self.state_ledger.value if self.state_ledger.present else None
        saved_waiters = (
            tuple(waiters)
            if (ledger_state is not None and waiters
                and (ledger_state._event_commits or ledger_state._causal_stack
                     or task.callback.present))
            else ()
        )
        if native or self._native_seqs:
            if waiters:
                self._wake(task.event, native=native)
        elif waiters:
            self._wake_python_task_waiters(task, now, waiters)
        if task.callback.present:
            if self._wave_recorder.present and isinstance(self._wave_recorder.value, ExecutionRecorder):
                self._wave_recorder.value.invoke(task.callback.value, task.event)
            else:
                task.callback.value(task.event)
        if (ledger_state is not None
                and (ledger_state._event_commits or ledger_state._causal_stack)):
            ledger_state._propagate_to_waiters(key, saved_waiters, at=now)

    def _release_task_allocations(self, task: _Task, now: float) -> None:
        # A grant belongs to the live allocation and its real last use, not to
        # the task that happened to acquire it. Release exactly at the free
        # boundary; an acquire-only task keeps its grant until a later free.
        allocs = self.allocations
        allocated = self.allocated
        mem_grants = self._memory_grants
        mem_pending = self._memory_pending
        has_mem = bool(mem_grants or mem_pending)
        alloc_dq = (self._alloc_trace_dq
                    if self._alloc_trace_maxlen else None)
        tname = task.event.name
        popped_pools = []
        for item in task.free:
            iname = item.name
            if has_mem and (iname in mem_grants or iname in mem_pending):
                self._release_memory_grant(iname)
            live = allocs.pop(iname, None)
            if live is None:
                raise ExecutionError(f"release_without_live_allocation:{iname}")
            allocated[live.pool] -= live.size * len(live.units)
            popped_pools.append(live)
            if alloc_dq is not None:
                alloc_dq.append((now, False, live, tname))
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        if wave_rec is not None:
            for live in popped_pools:
                for unit in live.units:
                    slot_id, gen = wave_rec.release_slot_generation(
                        live.pool, int(unit), live.name,
                    )
                    wave_rec.on_allocation(
                        live.pool, int(unit), slot_id, gen, int(round(live.size)),
                        now, "release",
                    )
        n_free = len(task.free)
        self.allocation_event_count += n_free
        self._alloc_state_version += n_free
        pool_masks = self._pool_unit_masks
        if not allocs:
            for live in popped_pools:
                lpool = live.pool
                allocated[lpool] = 0
                pool_masks[lpool] = 0
            if self._unit_allocated:
                self._unit_allocated.clear()
            self._unit_alloc_dirty = False
        elif self._unit_alloc_dirty:
            for live in popped_pools:
                pool_masks[live.pool] = 0
            for rem_a in allocs.values():
                if rem_a.size > 0:
                    rpool = rem_a.pool
                    pool_masks[rpool] = (
                        pool_masks.get(rpool, 0) | _units_to_mask(rem_a.units)
                    )
            for live in popped_pools:
                lpool = live.pool
                if not pool_masks.get(lpool, 0):
                    allocated[lpool] = 0
        elif (len(allocs) <= 4
              and sum(len(a.units) for a in allocs.values()) <= 8):
            for live in popped_pools:
                pool_masks[live.pool] = 0
            unit_alloc = self._unit_allocated
            unit_alloc.clear()
            for rem_a in allocs.values():
                rpool = rem_a.pool
                rsize = rem_a.size
                if rsize > 0:
                    pool_masks[rpool] = (
                        pool_masks.get(rpool, 0) | _units_to_mask(rem_a.units)
                    )
                for u in rem_a.units:
                    pair = (rpool, u)
                    unit_alloc[pair] = unit_alloc.get(pair, 0) + rsize
            for live in popped_pools:
                lpool = live.pool
                if not pool_masks.get(lpool, 0):
                    allocated[lpool] = 0
        else:
            unit_alloc = self._unit_allocated
            for live in popped_pools:
                lpool = live.pool
                lsize = live.size
                clear_mask = 0
                for unit in live.units:
                    pair = (lpool, unit)
                    new_val = unit_alloc[pair] - lsize
                    if new_val:
                        unit_alloc[pair] = new_val
                    else:
                        del unit_alloc[pair]
                        clear_mask |= 1 << unit
                if clear_mask:
                    new_m = pool_masks.get(lpool, 0) & ~clear_mask
                    pool_masks[lpool] = new_m
                    if not new_m:
                        allocated[lpool] = 0

    def _wake_python_task_waiters(self, task: _Task, now: float, waiters: list[int]) -> None:
        tasks = self._tasks
        ready_seen = self._ready_seen
        ready_heap = self._ready_heap
        releases = self._releases
        if len(waiters) == 1:
            successor = waiters.pop()
            dependent = tasks.get(successor)
            if dependent is not None:
                if dependent.pending_preds.present:
                    dependent.pending_preds.value.remove(task.event)
                    if len(dependent.pending_preds.value) == 1:
                        sole = dependent.pending_preds.value[0]
                        dependent.blocker_event = sole.name
                        dependent.blocker_reason = "publish"
                        dependent.ready_at = Slot.of(now if now >= dependent.release else dependent.release)
                w = dependent.waiting - 1
                dependent.waiting = w
                if not w:
                    if not dependent.blocker_event:
                        dependent.blocker_event = task.event.name
                        dependent.blocker_reason = "publish"
                    if not dependent.ready_at.present:
                        dependent.ready_at = Slot.of(now)
                    if dependent.release <= now:
                        if successor not in ready_seen:
                            ready_seen.add(successor)
                            heapq.heappush(ready_heap, (dependent.priority, successor))
                    else:
                        heapq.heappush(releases, (dependent.release, successor))
        else:
            for successor in waiters:
                dependent = tasks.get(successor)
                if dependent is None:
                    continue
                if dependent.pending_preds.present:
                    dependent.pending_preds.value.remove(task.event)
                    if len(dependent.pending_preds.value) == 1:
                        sole = dependent.pending_preds.value[0]
                        dependent.blocker_event = sole.name
                        dependent.blocker_reason = "publish"
                        dependent.ready_at = Slot.of(now if now >= dependent.release else dependent.release)
                dependent.waiting -= 1
                if not dependent.waiting:
                    if not dependent.blocker_event:
                        dependent.blocker_event = task.event.name
                        dependent.blocker_reason = "publish"
                    if not dependent.ready_at.present:
                        dependent.ready_at = Slot.of(now)
                    if dependent.release <= now:
                        if successor not in ready_seen:
                            ready_seen.add(successor)
                            heapq.heappush(ready_heap, (dependent.priority, successor))
                    else:
                        heapq.heappush(releases, (dependent.release, successor))
            waiters.clear()

    def _note_allocation(self, action: str, item: Allocation, task: str) -> None:
        self.allocation_event_count += 1
        # Every acquire/release of a live buffer invalidates the cached
        # allocation/grant frontier exactly once.
        self._alloc_state_version += 1
        if self._alloc_trace_maxlen:
            self._alloc_trace_dq.append((
                self.now, action == "acquire", item, task,
            ))

    def _start_ready(self, key: int) -> None:
        if TYPE_CHECKING:
            assert isinstance(self, _LifecycleRuntime)
        task = self._tasks[key]
        now = self.now
        task.event.started = now
        if task.metadata:
            occurrence = (task.occurrence.value if task.occurrence.present else None)
            if isinstance(occurrence, OccurrenceKey):
                record = self.occurrence_metrics.setdefault(
                    str(occurrence.launch),
                    _OccurrenceMetrics(occurrence))
                record.started += 1
        if task.start_observer.present or self._start_waiters or task.start_callback.present:
            self._notify_task_start(task, key, now)
        if task.acquire:
            prep = task.prepared.value if task.prepared.present else None
            sid = prep.static_id if prep is not None else 0
            pool_masks = self._pool_unit_masks
            p_masks = prep.pool_unit_masks if prep is not None else EMPTY_SLOT
            if sid != 0 and p_masks.present:
                empty_pools = True
                for p_name, p_m in p_masks.value:
                    if pool_masks.get(p_name, 0) & p_m:
                        empty_pools = False
                        break
            elif prep is not None and sid != 0:
                unit_alloc_chk = self._sync_unit_allocated()
                empty_pools = (
                    not unit_alloc_chk
                    or prep.demand_keys.isdisjoint(unit_alloc_chk)
                )
            else:
                empty_pools = False
            alloc_dq = (self._alloc_trace_dq
                        if self._alloc_trace_maxlen else None)
            tname = task.event.name
            n_acq = len(task.acquire)
            if empty_pools and p_masks.present and sid in self._seen_floor_peaks:
                allocs = self.allocations
                allocated = self.allocated
                for item in task.acquire:
                    allocs[item.name] = item
                    allocated[item.pool] += item.size * len(item.units)
                    if alloc_dq is not None:
                        alloc_dq.append((now, True, item, tname))
                for p_name, p_m in p_masks.value:
                    pool_masks[p_name] = pool_masks.get(p_name, 0) | p_m
                self._unit_alloc_dirty = True
                self.allocation_event_count += n_acq
                self._alloc_state_version += n_acq
            else:
                allocs = self.allocations
                allocated = self.allocated
                unit_alloc = self._sync_unit_allocated()
                peak_unit = self.peak_unit_allocated
                peak_pool = self.peak_allocated
                for item in task.acquire:
                    allocs[item.name] = item
                    ipool = item.pool
                    isize = item.size
                    allocated[ipool] += isize * len(item.units)
                    if isize > 0:
                        pool_masks[ipool] = (
                            pool_masks.get(ipool, 0) | _units_to_mask(item.units)
                        )
                    p_max = peak_pool[ipool]
                    for unit in item.units:
                        pair = (ipool, unit)
                        val = unit_alloc.get(pair, 0) + isize
                        unit_alloc[pair] = val
                        prev_pu = peak_unit.get(pair)
                        if prev_pu is None or val > prev_pu:
                            peak_unit[pair] = val
                        if val > p_max:
                            p_max = val
                    peak_pool[ipool] = p_max
                    if alloc_dq is not None:
                        alloc_dq.append((now, True, item, tname))
                self.allocation_event_count += n_acq
                self._alloc_state_version += n_acq
                if empty_pools:
                    if len(self._seen_floor_peaks) >= _STAGE_PREPARATION_CACHE_LIMIT:
                        self._seen_floor_peaks.clear()
                    self._seen_floor_peaks.add(sid)
            admit_gen = 0
            wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
            if wave_rec is not None:
                first_gen = True
                for item in task.acquire:
                    for unit in item.units:
                        slot_id, gen = wave_rec.allocate_slot_generation(
                            item.pool, int(unit), item.name,
                        )
                        if first_gen:
                            admit_gen = gen
                            first_gen = False
                        wave_rec.on_allocation(
                            item.pool, int(unit), slot_id, gen, int(round(item.size)),
                            now, "grant", task_id=key,
                        )
        else:
            admit_gen = 0
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        if wave_rec is not None:
            owners = tuple(
                sorted({u for units in (task.placement or {}).values() for u in units})
            ) or (0,)
            admit_gen = task.admission_generation.value_or(admit_gen)
            blockers: tuple[tuple[str, str, float, str], ...] = ()
            if task.blocker_event:
                p_pipe = next(iter(task.demand), "")
                if p_pipe:
                    r_ms = task.ready_at.value_or(now)
                    blockers = ((p_pipe, task.blocker_event, r_ms, task.blocker_reason or "publish"),)
            wave_rec.on_admit(
                key, now, owners=owners, generation=admit_gen, blockers=blockers,
            )
        if _task_needs_hbm_bus_split(task):
            if self._accel.present and self._accel.value.enabled and self._native_slots:
                self._accel.value.disable(self, "hbm_bus_split")
            _split_uncoupled_hbm_bus_task(self, task, admit_gen=admit_gen)
            return
        if task.latency_from_first_service and not task.demand:
            task.first_service = Slot.of(now)
        if self._accel.present and key in self._native_seqs:
            self._accel.value.activate(self, key)
        if task.demand or task.latency > 0.0:
            self._active.add(key)
            if task.latency > 0.0 and (
                    not self._accel.present or key not in self._native_seqs):
                self._latency_active.add(key)
            if task.coupled:
                self._coupled_active += 1
            if task.placement:
                self._placed_active += 1
            if not task.remaining and now >= now + task.latency and key not in self._completable_seen:
                self._completable_seen.add(key)
                heapq.heappush(self._completable, key)
        else:
            if key not in self._completable_seen:
                self._completable_seen.add(key)
                heapq.heappush(self._completable, key)

    def _notify_task_start(self, task: _Task, key: int, now: float) -> None:
        obs1 = task.start_observer.value if task.start_observer.present else None
        if obs1 is not None:
            task.start_observer = EMPTY_SLOT
            if not obs1._waiters and not obs1._callbacks:
                del self._promises[obs1.sequence]
                obs1.started = obs1.time = now
            else:
                obs1.started = now
                self.resolve(obs1)
        if self._start_waiters:
            for observer in self._start_waiters.pop(key, ()):
                observer.started = now
                self.resolve(observer)
        if task.start_callback.present:
            # The callback runs before grants so a visibility/contract failure
            # cannot leak a buffer into the caller's engine.
            task.start_callback.value(task.event)

    def _settle(self) -> None:
        if TYPE_CHECKING:
            assert isinstance(self, _LifecycleRuntime)
        self._settle_rounds = 0
        accel = self._accel.value if self._accel.present else None
        if accel is not None:
            pending: Sequence[tuple[Event, _Task, tuple[Event, ...]]] = accel.pending
            if pending:
                accel.admit(self)
        if self._releases and self._releases[0][0] <= self.now:
            for key in frontier.pop_due_releases(self):
                self._push_ready(key)
        latency_active = self._latency_active
        if latency_active:
            # Only a task that still owes a declared latency can be waiting for
            # the clock here; every zero-latency task is pushed when its work
            # empties, so no full active-set scan is needed.
            now = self.now
            tasks_map = self._tasks
            if len(latency_active) == 1:
                lkey = next(iter(latency_active))
                ltask = tasks_map[lkey]
                anchor = (ltask.first_service.value if ltask.first_service.present else None) if ltask.latency_from_first_service else ltask.event.started
                if (
                    not ltask.remaining and anchor is not None and now >= anchor + ltask.latency
                    and lkey not in self._completable_seen
                ):
                    self._completable_seen.add(lkey)
                    heapq.heappush(self._completable, lkey)
            else:
                for key in latency_active:
                    delayed = tasks_map[key]
                    anchor = (delayed.first_service.value if delayed.first_service.present else None) if delayed.latency_from_first_service else delayed.event.started
                    if (
                        not delayed.remaining and anchor is not None and now >= anchor + delayed.latency
                        and key not in self._completable_seen
                    ):
                        self._completable_seen.add(key)
                        heapq.heappush(self._completable, key)
        ready_heap = self._ready_heap
        ready_seen = self._ready_seen
        tasks = self._tasks
        completable = self._completable
        completable_seen = self._completable_seen
        _start_ready = self._start_ready
        _complete = self._complete
        _heappop = heapq.heappop
        while True:
            deferred: list[int] = []
            while ready_heap:
                if len(ready_heap) == 1:
                    _, key = ready_heap.pop()
                else:
                    _, key = _heappop(ready_heap)
                task = tasks.get(key)
                ready_seen.discard(key)
                if task is None or task.event.started is not None:
                    continue
                if ((task.acquire or task.allocation_demands)
                        and not self._can_allocate(task)):
                    if task.blocker_reason != "credit":
                        task.ready_at = Slot.of(self.now)
                        task.blocker_reason = "credit"
                        if task.acquire:
                            task.blocker_event = task.acquire[0].name
                        elif task.allocation_demands:
                            task.blocker_event = f"pool:{task.allocation_demands[0][0][0]}"
                    deferred.append(key)
                    continue
                _start_ready(key)
            for key in deferred:
                self._push_ready(key)
            if not completable:
                return
            # Drain the snapshot before starting tasks woken by these callbacks.
            # Lower sequence numbers still complete first, matching sorted order.
            if len(completable) == 1:
                key = completable.pop()
                completable_seen.discard(key)
                task = tasks.get(key)
                if task is not None and not task.remaining:
                    anchor = (task.first_service.value if task.first_service.present else None) if task.latency_from_first_service else task.event.started
                    if anchor is not None and self.now >= anchor + task.latency:
                        _complete(task)
            else:
                for key in frontier.take_completable(self):
                    task = tasks.get(key)
                    if task is None or task.remaining:
                        continue
                    anchor = (task.first_service.value if task.first_service.present else None) if task.latency_from_first_service else task.event.started
                    if anchor is None or self.now < anchor + task.latency:
                        continue
                    _complete(task)
            # A completion callback may submit another zero-work successor at
            # the same timestamp. Count rounds, not just time steps, so such a
            # chain cannot spin forever without advancing the clock.
            self._settle_rounds += 1
            if self._settle_rounds > self.zero_progress_limit:
                raise ExecutionError("execution_zero_progress")

    def _settle_asymmetric_cohorts(self) -> None:
        # Each successful pass replaces at least one active cohort with
        # singleton members. No pass creates a new cohort.
        remaining = len(self._tasks)
        while self._split_asymmetric_cohorts():
            remaining -= 1
            if remaining < 0:
                raise ExecutionError("asymmetric_cohort_split_did_not_converge")

    def _split_asymmetric_cohorts(self) -> bool:
        """Split active cohorts on FIFO resources or asymmetric peer unit overlap."""
        if TYPE_CHECKING:
            assert isinstance(self, _LifecycleRuntime)
        if not self._active or (self._placed_active == 0 and self._fifo_live == 0):
            return False
        from .engine_types import _EMPTY_FROZENSET
        fifo_names = self.fifo_resource_names() if self._fifo_live else _EMPTY_FROZENSET
        to_split: list[int] = []
        tasks = self._tasks
        active = self._active
        for key in active:
            task = tasks[key]
            if task.cohort_size <= 1 or not task.remaining:
                continue
            if fifo_names and any(r in fifo_names for r in task.remaining):
                to_split.append(key)
                continue
            if not task.cohort_members or len(active) < 2:
                continue
            broken = False
            for peer_key in active:
                if peer_key == key:
                    continue
                peer = tasks[peer_key]
                if not peer.placement or not peer.remaining:
                    continue
                for rname, members in task.cohort_members:
                    if rname not in task.remaining or peer.remaining.get(rname, 0.0) <= 0.0:
                        continue
                    peer_units = peer.placement.get(rname)
                    if peer_units is None:
                        continue
                    task_units = task.placement.get(rname)
                    if task_units is not None:
                        if peer_units == task_units:
                            continue
                        if not (_units_to_mask(peer_units) & _units_to_mask(task_units)):
                            continue
                    peer_set = set(peer_units)
                    if len({len(peer_set.intersection(m)) for m in members}) > 1:
                        broken = True
                        break
                if broken:
                    break
            if broken:
                to_split.append(key)
        if not to_split:
            return False
        if self._accel.present and any(k in self._native_slots for k in to_split):
            self._accel.value.disable(self, "asymmetric_cohort_split")
            to_split = [k for k in to_split if k in active and tasks[k].remaining]
            if not to_split:
                return False
        from ._engine_hbm_bus import _execute_asymmetric_cohort_splits
        return _execute_asymmetric_cohort_splits(self, to_split)
