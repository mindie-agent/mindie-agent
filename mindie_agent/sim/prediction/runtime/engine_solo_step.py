# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-active-task fast-path step integration for the causal Engine.

[Role] Integrate one eligible active consumer (uncoupled single/multi-resource
  or all-fair coupled) without allocating intermediate rate dictionaries.
[Invariants] Zero allocated service rates raise ``service_rate_underflow``
  before any state mutation; falls back cleanly (returns ``None``) when FIFO
  or multi-tier coupled constraints require the general arbiter.
[Timeouts & Locks] O(task resources) arithmetic; no locks, sleeps or I/O.
[Side-Effect Policy] Mutates live task remaining/service maps and Engine counters.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, TypedDict

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from ..runtime.coupled import _coupled_demand_and_cap_limit
from ._engine_hbm_bus import _hbm_delivery_fraction, _sync_task_hbm_accounting
from .contracts import EngineObserver
from .engine_types import ExecutionError, Resource, _Task
from .execution_trace import ExecutionRecorder
from .prepared_terms import RESIDUAL_SNAP_ULPS
from .state import RuntimeState

_DemandAndLimit = Callable[[Mapping[str, Resource], _Task], tuple[dict[str, float], float]]
_demand_and_limit: _DemandAndLimit = _coupled_demand_and_cap_limit


class _ServiceObserver(Protocol):
    def on_service(
        self, task_id: int, physical_row: str, owner: int,
        t0_ms: float, t1_ms: float, delivered: float, /,
    ) -> None: ...


class _LiveStepRecord(TypedDict):
    clock: list[float]
    serviced: dict[str, list[float]]
    busy_ms: dict[str, list[float]]
    delivered: dict[str, list[float]]
    hbm_accounting: dict[str, list[float]]


def _emit_wave_service(
    wave_rec: _ServiceObserver, key: int, rname: str, placement: Mapping[str, tuple[int, ...]],
    t0_ms: float, t1_ms: float, used: float,
    *, units: int = 1,
    owner_weights: tuple[tuple[int, float], ...] = (),
) -> None:
    """Publish service across exact per-owner weights or uniform owners with conservation."""
    if isinstance(wave_rec, ExecutionRecorder):
        wave_rec.on_service(key, rname, 0, t0_ms, t1_ms, used)
        return
    if owner_weights:
        n_w = len(owner_weights)
        if n_w == 1:
            wave_rec.on_service(key, rname, owner_weights[0][0], t0_ms, t1_ms, used)
            return
        total_w = math.fsum(w for _, w in owner_weights)
        if total_w > 0.0:
            prev = 0.0
            cum_w = 0.0
            for idx, (owner_u, weight) in enumerate(owner_weights, 1):
                cum_w += weight
                cur = used if idx == n_w else used * (cum_w / total_w)
                share = cur - prev
                prev = cur
                if share > 0.0:
                    wave_rec.on_service(key, rname, owner_u, t0_ms, t1_ms, share)
            return
    pl_u = placement.get(rname) if placement else None
    if not pl_u:
        n_u = int(units)
        if n_u <= 1:
            wave_rec.on_service(key, rname, 0, t0_ms, t1_ms, used)
            return
        prev = 0.0
        denom = float(n_u)
        for idx in range(1, n_u + 1):
            cur = used if idx == n_u else used * (float(idx) / denom)
            share = cur - prev
            prev = cur
            wave_rec.on_service(key, rname, idx - 1, t0_ms, t1_ms, share)
        return
    n_u = len(pl_u)
    if n_u == 1:
        wave_rec.on_service(key, rname, pl_u[0], t0_ms, t1_ms, used)
        return
    prev = 0.0
    denom = float(n_u)
    for idx, owner_u in enumerate(pl_u, 1):
        cur = used if idx == n_u else used * (float(idx) / denom)
        share = cur - prev
        prev = cur
        wave_rec.on_service(key, rname, owner_u, t0_ms, t1_ms, share)


class _EngineSoloStepMixin(RuntimeState):
    _hbm_accounting_serviced: dict[str, float]
    _wave_recorder: Slot[EngineObserver]
    _live_read_step_rec: Slot[_LiveStepRecord]

    def _step_solo_fast(
        self, key: int, task: _Task, now: float, horizon: float,
    ) -> Slot[float]:
        rem = task.remaining
        releases = self._releases
        latency_active = self._latency_active
        tasks = self._tasks
        _isfinite = math.isfinite
        _nextafter = math.nextafter
        _inf = math.inf
        stop_dt = horizon - now
        if releases:
            rel_dt = releases[0][0] - now
            if rel_dt < stop_dt:
                stop_dt = rel_dt
        if latency_active:
            if len(latency_active) == 1:
                ltask = tasks[next(iter(latency_active))]
                anchor = (ltask.first_service.value if ltask.first_service.present else None) if ltask.latency_from_first_service else ltask.event.started
                if anchor is not None and anchor + ltask.latency > now:
                    lat_dt = anchor + ltask.latency - now
                    if lat_dt < stop_dt:
                        stop_dt = lat_dt
            else:
                for lkey in latency_active:
                    ltask = tasks[lkey]
                    anchor = (ltask.first_service.value if ltask.first_service.present else None) if ltask.latency_from_first_service else ltask.event.started
                    if anchor is not None and anchor + ltask.latency > now:
                        lat_dt = anchor + ltask.latency - now
                        if lat_dt < stop_dt:
                            stop_dt = lat_dt
        if not rem:
            if not _isfinite(stop_dt):
                names = ",".join(t.event.name for t in tasks.values())
                raise ExecutionError(f"execution_stalled:{names[:300]}")
            next_time = now + stop_dt
            if stop_dt > 0 and next_time == now:
                next_time = _nextafter(now, _inf)
            return Slot.of(next_time)
        if task.coupled:
            return self._step_solo_coupled(key, task, now, stop_dt)
        prep = task.prepared.value if task.prepared.present else None
        s_rates = (prep.solo_rates or {}) if prep is not None else {}
        if len(rem) == 1:
            return Slot.of(self._step_solo_resource(key, task, now, stop_dt, s_rates))
        return Slot.of(self._step_solo_uncoupled(key, task, now, stop_dt, s_rates))

    def _step_solo_resource(
        self, key: int, task: _Task, now: float, stop_dt: float,
        s_rates: Mapping[str, float],
    ) -> float:
        rem = task.remaining
        tasks = self._tasks
        resources = self.resources
        busy_ms = self.busy_ms
        serviced = self.serviced
        completable = self._completable
        completable_seen = self._completable_seen
        _isfinite = math.isfinite
        _ulp = math.ulp
        _nextafter = math.nextafter
        _heappush = heapq.heappush
        _inf = math.inf
        rname, remaining = next(iter(rem.items()))
        if s_rates:
            rate = s_rates[rname]
        else:
            res = resources[rname]
            if res.policy == "fifo":
                rate = res.rate
            elif task.placement and rname in task.placement:
                rate = res.rate / res.units * len(task.placement[rname])
            else:
                rate = res.rate
            if task.caps and rname in task.caps:
                cap = task.caps[rname]
                if cap < rate:
                    rate = cap
        if rate == 0.0:
            raise ExecutionError(f"service_rate_underflow:{rname}")
        work_dt = remaining / rate
        dt = work_dt if work_dt < stop_dt else stop_dt
        if not _isfinite(dt):
            names = ",".join(t.event.name for t in tasks.values())
            raise ExecutionError(f"execution_stalled:{names[:300]}")
        next_time = now + dt
        if dt > 0 and next_time == now:
            next_time = _nextafter(now, _inf)
        busy_ms[rname] += dt
        scaled = dt * rate
        if scaled >= remaining:
            used, residual = remaining, 0.0
        else:
            residual = remaining - scaled
            if residual <= RESIDUAL_SNAP_ULPS * _ulp(remaining):
                used, residual = remaining, 0.0
            else:
                used = scaled
        service = task.service
        service[rname] = service.get(rname, 0.0) + used
        serviced[rname] += used
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        if wave_rec is not None and dt > 0.0:
            _emit_wave_service(
                wave_rec, key, rname, task.placement, now, next_time, used,
                units=resources[rname].units,
            )
        if residual:
            rem[rname] = residual
        else:
            del rem[rname]
            if task.latency <= 0.0:
                completable_seen.add(key)
                _heappush(completable, key)
        return next_time

    def _step_solo_uncoupled(
        self, key: int, task: _Task, now: float, stop_dt: float,
        s_rates: Mapping[str, float],
    ) -> float:
        rem = task.remaining
        tasks = self._tasks
        resources = self.resources
        busy_ms = self.busy_ms
        serviced = self.serviced
        completable = self._completable
        completable_seen = self._completable_seen
        _isfinite = math.isfinite
        _ulp = math.ulp
        _nextafter = math.nextafter
        _heappush = heapq.heappush
        _inf = math.inf
        entries = []
        min_wdt = stop_dt
        t_place = task.placement
        t_caps = task.caps
        for rname, remaining in rem.items():
            if s_rates:
                rate = s_rates[rname]
            else:
                res = resources[rname]
                if res.policy == "fifo":
                    rate = res.rate
                elif t_place and rname in t_place:
                    rate = res.rate / res.units * len(t_place[rname])
                else:
                    rate = res.rate
                if t_caps and rname in t_caps:
                    cap = t_caps[rname]
                    if cap < rate:
                        rate = cap
            if rate == 0.0:
                raise ExecutionError(f"service_rate_underflow:{rname}")
            wdt = remaining / rate
            if wdt < min_wdt:
                min_wdt = wdt
            entries.append((rname, remaining, rate))
        dt = min_wdt
        if not _isfinite(dt):
            names = ",".join(t.event.name for t in tasks.values())
            raise ExecutionError(f"execution_stalled:{names[:300]}")
        next_time = now + dt
        if dt > 0 and next_time == now:
            next_time = _nextafter(now, _inf)
        service = task.service
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        for rname, remaining, rate in entries:
            busy_ms[rname] += dt
            scaled = dt * rate
            if scaled >= remaining:
                used, residual = remaining, 0.0
            else:
                residual = remaining - scaled
                if residual <= RESIDUAL_SNAP_ULPS * _ulp(remaining):
                    used, residual = remaining, 0.0
                else:
                    used = scaled
            service[rname] = service.get(rname, 0.0) + used
            serviced[rname] += used
            if wave_rec is not None and dt > 0.0:
                _emit_wave_service(
                    wave_rec, key, rname, task.placement, now, next_time, used,
                    units=resources[rname].units,
                )
            if residual:
                rem[rname] = residual
            else:
                del rem[rname]
        if not rem and task.latency <= 0.0:
            completable_seen.add(key)
            _heappush(completable, key)
        return next_time

    def _step_solo_coupled(self, key: int, task: _Task, now: float, stop_dt: float) -> Slot[float]:
        rem = task.remaining
        tasks = self._tasks
        resources = self.resources
        busy_ms = self.busy_ms
        serviced = self.serviced
        completable = self._completable
        completable_seen = self._completable_seen
        _isfinite = math.isfinite
        _ulp = math.ulp
        _nextafter = math.nextafter
        _heappush = heapq.heappush
        _inf = math.inf
        prep = task.prepared.value if task.prepared.present else None
        c_rates: Sequence[tuple[str, float]] = (prep.coupled_solo_rates
                   if (prep is not None
                       and not task.service
                       and prep.coupled_solo_rates
                       and len(rem) == len(prep.coupled_solo_rates))
                   else ())
        if c_rates:
            dt = stop_dt
            for rname, rate in c_rates:
                if rate == 0.0:
                    raise ExecutionError(f"service_rate_underflow:{rname}")
                wdt = rem[rname] / rate
                if wdt < dt:
                    dt = wdt
        elif all(resources[rname].policy != "fifo" for rname in rem):
            c_demand, c_limit = _demand_and_limit(resources, task)
            t_place = task.placement
            for rname, amount in c_demand.items():
                if amount:
                    res = resources[rname]
                    u_cnt = (len(t_place[rname])
                             if t_place and rname in t_place else res.units)
                    per_unit = amount if u_cnt == 1 else amount / u_cnt
                    if per_unit:
                        cap_lim = (res.rate / res.units) / per_unit
                        if cap_lim < c_limit:
                            c_limit = cap_lim
            if 0.0 < c_limit < _inf:
                dt = stop_dt
                c_rates_list = []
                for rname, amount in c_demand.items():
                    rate = amount * c_limit
                    if rate == 0.0:
                        raise ExecutionError(f"service_rate_underflow:{rname}")
                    wdt = rem[rname] / rate
                    if wdt < dt:
                        dt = wdt
                    c_rates_list.append((rname, rate))
                c_rates = c_rates_list
        if not c_rates:
            return EMPTY_SLOT
        if not _isfinite(dt):
            names = ",".join(t.event.name for t in tasks.values())
            raise ExecutionError(f"execution_stalled:{names[:300]}")
        next_time = now + dt
        if dt > 0 and next_time == now:
            next_time = _nextafter(now, _inf)
        service = task.service
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        for rname, rate in c_rates:
            busy_ms[rname] += dt
            remaining = rem[rname]
            scaled = dt * rate
            if scaled >= remaining:
                used, residual = remaining, 0.0
            else:
                residual = remaining - scaled
                if residual <= RESIDUAL_SNAP_ULPS * _ulp(remaining):
                    used, residual = remaining, 0.0
                else:
                    used = scaled
            service[rname] = service.get(rname, 0.0) + used
            serviced[rname] += used
            if wave_rec is not None and dt > 0.0:
                _emit_wave_service(
                    wave_rec, key, rname, task.placement, now, next_time, used,
                    units=resources[rname].units,
                )
            if residual:
                rem[rname] = residual
            else:
                del rem[rname]
        if not rem and task.latency <= 0.0:
            completable_seen.add(key)
            _heappush(completable, key)
        return Slot.of(next_time)

    def _update_task_deliveries(self, task: _Task) -> None:
        if not task.deliveries:
            return
        hbm_frac = _hbm_delivery_fraction(task)
        if hbm_frac.present:
            frac = hbm_frac.value
        else:
            ref_r = next(iter(task.demand), None)
            if ref_r is None:
                return
            ref_d = task.demand[ref_r]
            frac = min(1.0, task.service.get(ref_r, 0.0) / ref_d) if ref_d > 0.0 else 1.0
        deliv = self.delivered
        acc = task.delivered_acc
        live_rec = self._live_read_step_rec.value if self._live_read_step_rec.present else None
        for ctr_id, total_amt in task.deliveries:
            previous = acc.value.get(ctr_id) if acc.present else None
            prev = 0.0 if previous is None else previous
            target = total_amt * frac
            delta = target - prev
            if delta > 0.0:
                if ctr_id in deliv:
                    deliv[ctr_id] += delta
                else:
                    deliv[ctr_id] = delta
                if live_rec is not None:
                    live_rec["delivered"].setdefault(ctr_id, []).append(delta)
                if acc.present:
                    acc.value[ctr_id] = target

    def _emit_fast_step_observers(
        self, wave_rec: Slot[_ServiceObserver], watched: Sequence[tuple[int, _Task, dict[str, float]]],
        now: float, next_time: float,
    ) -> None:
        for k, t, prev_svc in watched:
            if wave_rec.present and next_time > now:
                resources = self.resources
                for rn, post in t.service.items():
                    delta = post - prev_svc.get(rn, 0.0)
                    if delta > 0.0:
                        res = resources.get(rn)
                        _emit_wave_service(
                            wave_rec.value, k, rn, t.placement, now, next_time, delta,
                            units=res.units if res is not None else 1,
                        )
            if t.hbm_accounting:
                _sync_task_hbm_accounting(self, t)
            if t.deliveries:
                self._update_task_deliveries(t)
