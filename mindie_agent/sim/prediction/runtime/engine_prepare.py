# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Task preparation, static stage caching and public submission entrypoints.

[Role] Validate task work, latency, supply caps, placement and buffer demands
  against an Engine's declared resources and pools, caching immutable Stage
  templates across repeated tiles.
[Invariants] Every invalid resource, unit, rate, priority, cohort or pool
  demand raises ``ExecutionError`` before any task enters the frontier.
[Timeouts & Locks] Bounded structural/weak-identity caches; no locks or I/O.
[Side-Effect Policy] Populates per-Engine stage preparation caches only.
"""
from __future__ import annotations

import math
import weakref
from collections.abc import Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, Unpack, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from ._engine_hbm_bus import (
    HbmAccountingEntry,
    _classify_hbm_split,
    _expand_hbm_bus_work,
    _is_pure_coupled_hbm_work,
)
from .engine_types import (
    _EMPTY_FROZENSET,
    _EMPTY_TASK,
    _NO_POOL_MASKS,
    Allocation,
    Event,
    ExecutionError,
    _compute_pool_unit_masks,
    _CoupledRows,
    _PreparationOptions,
    _PreparedOptions,
    _PreparedTask,
    _SubmissionOptions,
    _UncoupledRows,
    _units_to_mask,
)
from .memory_physics import HbmBusSpec
from .stage import Stage
from .state import RuntimeState, _CoupledService

_Work = Mapping[str, float]
_Placement = Mapping[str, Sequence[int]]
_CohortMembers = Mapping[str, Sequence[Sequence[int]]] | Sequence[tuple[str, Sequence[Sequence[int]]]]
_NoWork: _Work = MappingProxyType({})
_NoPlacement: _Placement = MappingProxyType({})


@runtime_checkable
class _PreparedTaskSink(Protocol):
    def _submit_prepared(self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions]) -> Event: ...


_STAGE_PREPARATION_CACHE_LIMIT = 32768
_VALIDATED_PLACEMENT_CACHE_LIMIT = 8192


def _normalize_cohort_symmetry(
    name: str,
    placement: dict[str, tuple[int, ...]],
    cohort_size: int,
    cohort_widened: Sequence[str],
    cohort_members: _CohortMembers,
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]]:
    """Validate explicit cohort widening and per-member unit tuples."""
    if not cohort_widened and not cohort_members:
        return (), ()
    if cohort_size <= 1:
        raise ExecutionError(f"cohort_widened_requires_cohort:{name}")
    widened_set: set[str] = set()
    members_map: dict[str, tuple[tuple[int, ...], ...]] = {}
    if cohort_members:
        items = (
            cohort_members.items()
            if isinstance(cohort_members, Mapping)
            else cohort_members
        )
        for key, raw_rows in items:
            if type(key) is not str or key not in placement:
                raise ExecutionError(f"cohort_members_resource_missing:{name}:{key}")
            rows = tuple(tuple(int(u) for u in row) for row in raw_rows)
            if len(rows) != cohort_size or any(not row for row in rows):
                raise ExecutionError(f"cohort_members_count_invalid:{name}:{key}")
            members_map[key] = rows
            if len(set(rows)) > 1:
                if len({len(r) for r in rows}) != 1:
                    raise ExecutionError(f"cohort_members_asymmetric:{name}:{key}")
                flat = tuple(u for row in rows for u in row)
                if len(set(flat)) != len(flat) or set(flat) != set(placement[key]):
                    raise ExecutionError(f"cohort_members_not_disjoint_union:{name}:{key}")
                widened_set.add(key)
    if cohort_widened:
        for key in cohort_widened:
            if type(key) is not str or key not in placement:
                raise ExecutionError(f"cohort_widened_resource_missing:{name}:{key}")
            units = placement[key]
            if len(units) < cohort_size or len(units) % cohort_size != 0:
                raise ExecutionError(f"cohort_widened_width_invalid:{name}:{key}")
            if key in members_map and key not in widened_set:
                raise ExecutionError(f"cohort_widened_conflicts_with_shared_members:{name}:{key}")
            widened_set.add(key)
            if key not in members_map:
                stride = len(units) // cohort_size
                members_map[key] = tuple(
                    units[i * stride:(i + 1) * stride] for i in range(cohort_size)
                )
    widened_tuple = tuple(sorted(widened_set))
    members_tuple = tuple(sorted(members_map.items()))
    return widened_tuple, members_tuple


class _EnginePrepareMixin(RuntimeState):
    pools: dict[str, float]
    pool_units: dict[str, int]
    _hbm_bus_epoch: int
    _hbm_bus_aliases: dict[str, HbmBusSpec]
    _next_static_id: int
    _stage_proto_prepared: dict[tuple[Hashable, ...], tuple[_Work, _Work, _Placement, _PreparedTask]]
    _seen_floor_peaks: set[int]
    _stage_prepared: dict[tuple[Hashable, ...], _PreparedTask]
    _coupled_service_prepared: dict[tuple[Hashable, ...], _CoupledService]
    _stage_id_prepared: dict[int, tuple[weakref.ReferenceType[Stage], _PreparedTask]]
    _validated_placements: dict[int, tuple[_Placement, dict[str, tuple[int, ...]], bool]]

    def submit(
        self, name: str, work: _Work = _NoWork, *,
        latency: float = 0.0, caps: _Work = _NoWork, acquire: Sequence[Allocation] = (),
        free: Sequence[Allocation] = (), placement: _Placement = _NoPlacement,
        coupled: bool = False, priority: int = 0, cohort_size: int = 1,
        cohort_widened: Sequence[str] = (), cohort_members: _CohortMembers = (),
        latency_from_first_service: bool = False,
        **options: Unpack[_SubmissionOptions],
    ) -> Event:
        if TYPE_CHECKING:
            assert isinstance(self, _PreparedTaskSink)
        if ((work is _NoWork or work is None) and latency == 0.0 and (caps is _NoWork or caps is None) and not acquire
                and not free and (placement is _NoPlacement or placement is None) and not coupled
                and cohort_size == 1 and not cohort_widened and not cohort_members
                and not latency_from_first_service):
            prepared = _EMPTY_TASK
        else:
            prepared = self._prepare_uncoupled_cached(
                name, work, latency=latency, caps=caps, acquire=acquire,
                free=free, placement=placement, coupled=coupled,
                priority=priority, cohort_size=cohort_size,
                cohort_widened=cohort_widened, cohort_members=cohort_members,
                latency_from_first_service=latency_from_first_service,
            )
        return self._submit_prepared(prepared, name, **options)

    def _work_placement_fast_key(
        self, tag: str, work: _Work, placement: _Placement,
    ) -> Slot[tuple[Hashable, ...]]:
        """Return a hashable cache key for exact-typed work/placement, or None."""
        wcls = work.__class__
        if wcls is not dict and wcls is not MappingProxyType:
            return EMPTY_SLOT
        w_items = []
        for k, v in work.items():
            vt = type(v)
            if type(k) is not str or (vt is not float and vt is not int):
                return EMPTY_SLOT
            if v:
                fv = float(v)
                if fv < 0.0 or not math.isfinite(fv):
                    return EMPTY_SLOT
                w_items.append((k, fv))
        if not placement:
            return Slot.of((tag, tuple(w_items), ()))
        pcls = placement.__class__
        if pcls is not dict and pcls is not MappingProxyType:
            return EMPTY_SLOT
        p_items: list[tuple[str, tuple[int, ...]]] = []
        for k, units in placement.items():
            exact_tuple = type(units) is tuple
            if type(k) is not str or not exact_tuple:
                return EMPTY_SLOT
            for u in units:
                if type(u) is not int:
                    return EMPTY_SLOT
            p_items.append((k, tuple(units)))
        return Slot.of((tag, tuple(w_items), tuple(p_items)))

    def _uncoupled_fast_key(self, work: _Work, placement: _Placement) -> Slot[tuple[Hashable, ...]]:
        """Return a hashable cache key for exact-typed uncoupled work/placement, or None."""
        return self._work_placement_fast_key("_u", work, placement)

    def _prepare_cached_latency_only(self, name: str, latency: float, free: Sequence[Allocation]) -> Slot[_PreparedTask]:
        if latency < 0.0 or not math.isfinite(latency):
            return EMPTY_SLOT
        lkey = ("_lat", type(latency) is float, latency)
        cache = self._stage_prepared
        static = cache.get(lkey)
        if static is None:
            static = self._prepare(name, latency=latency)
            if len(cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                cache.clear()
                self._seen_floor_peaks.clear()
            cache[lkey] = static
        if not free:
            return Slot.of(static)
        free_t = tuple(free)
        return Slot.of(self.clone_prepared_scoped(static, (), free_t))

    def _prepare_cached_work_task(
        self, name: str, work: _Work, placement: _Placement, coupled: bool, acquire: Sequence[Allocation],
    ) -> Slot[_PreparedTask]:
        if acquire and not (type(acquire) in (tuple, list) and len(acquire) == 1):
            return EMPTY_SLOT
        aliases = self._hbm_bus_aliases
        if aliases and work.__class__ in (dict, MappingProxyType) and any(base in work for base in aliases):
            return EMPTY_SLOT
        wkey = self._work_placement_fast_key("_c" if coupled else "_u", work, placement)
        if not wkey.present:
            return EMPTY_SLOT
        cache = self._stage_prepared
        static = cache.get(wkey.value)
        if static is None:
            if coupled:
                static = self._prepare(name, work, placement=placement, coupled=True)
            elif not placement:
                static = self._prepare_plain_work(name, work, ())
            else:
                static = self._prepare_placed_uncoupled(name, work, placement, ())
            if len(cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                cache.clear()
                self._seen_floor_peaks.clear()
            cache[wkey.value] = static
        if not acquire:
            return Slot.of(static)
        acq_t = tuple(acquire)
        return Slot.of(self._prepare_stage_single_allocation(static, acq_t, ()))

    def _prepare_uncoupled_cached(
        self, name: str, work: _Work = _NoWork, *, latency: float = 0.0, caps: _Work = _NoWork,
        acquire: Sequence[Allocation] = (), free: Sequence[Allocation] = (),
        placement: _Placement = _NoPlacement, coupled: bool = False, priority: int = 0,
        cohort_size: int = 1, cohort_widened: Sequence[str] = (), cohort_members: _CohortMembers = (),
        latency_from_first_service: bool = False,
    ) -> _PreparedTask:
        if (not caps and not priority and cohort_size == 1
                and not cohort_widened and not cohort_members
                and not latency_from_first_service
                and type(coupled) is bool
                and type(latency) in (float, int)
                and type(priority) is int and type(cohort_size) is int):
            if work is _NoWork and not acquire and not placement and not coupled:
                cached = self._prepare_cached_latency_only(name, latency, free)
                if cached.present:
                    return cached.value
            elif work is not _NoWork and not free and latency == 0.0:
                cached = self._prepare_cached_work_task(
                    name, work, placement, coupled, acquire,
                )
                if cached.present:
                    return cached.value
        return self._prepare(
            name, work, latency=latency, caps=caps, acquire=acquire, free=free,
            placement=placement, coupled=coupled, priority=priority,
            cohort_size=cohort_size, cohort_widened=cohort_widened,
            cohort_members=cohort_members,
            latency_from_first_service=latency_from_first_service,
        )

    def _prepare(
        self, name: str, work: _Work = _NoWork, *, latency: float = 0.0, caps: _Work = _NoWork,
        acquire: Sequence[Allocation] = (), free: Sequence[Allocation] = (),
        placement: _Placement = _NoPlacement, coupled: bool = False, priority: int = 0,
        cohort_size: int = 1, cohort_widened: Sequence[str] = (), cohort_members: _CohortMembers = (),
        latency_from_first_service: bool = False, static_id: int = 0,
    ) -> _PreparedTask:
        """Validate a template against this engine's physical resource binding."""
        if ((work is _NoWork or work is None) and latency == 0 and (caps is _NoWork or caps is None) and acquire == ()
                and free == () and (placement is _NoPlacement or placement is None) and not coupled
                and cohort_size == 1 and not cohort_widened and not cohort_members
                and not latency_from_first_service):
            return _EMPTY_TASK
        if work and self._hbm_bus_aliases:
            work, expanded_caps, hbm_accounting = _expand_hbm_bus_work(
                self._hbm_bus_aliases, name, work, caps,
            )
            caps = expanded_caps or _NoWork
            if not coupled and hbm_accounting and _is_pure_coupled_hbm_work(work, hbm_accounting):
                coupled = True
        else:
            hbm_accounting = ()
        if (work is not None and not caps
                and not acquire and not free
                and not coupled and latency == 0.0 and not priority
                and cohort_size == 1 and not cohort_widened and not cohort_members
                and not latency_from_first_service):
            if (placement is _NoPlacement or placement is None) and work.__class__ is dict:
                return self._prepare_plain_work(name, work, hbm_accounting)
            if (placement is not _NoPlacement and placement is not None and type(latency) in (float, int)
                    and type(priority) is int and type(cohort_size) is int):
                return self._prepare_placed_uncoupled(
                    name, work, placement, hbm_accounting, static_id=static_id,
                )
        demands = {key: float(value) for key, value in (work or {}).items() if value}
        for key, value in demands.items():
            if key not in self.resources:
                raise ExecutionError(f"resource_missing:{key}")
            if value < 0 or not math.isfinite(value):
                raise ExecutionError(f"invalid_work:{name}:{key}")
        if latency < 0 or not math.isfinite(latency):
            raise ExecutionError(f"invalid_latency:{name}")
        if not isinstance(priority, int) or isinstance(priority, bool) or priority < 0:
            raise ExecutionError(f"invalid_task_priority:{name}")
        if not isinstance(cohort_size, int) or isinstance(cohort_size, bool) or cohort_size < 1:
            raise ExecutionError(f"invalid_cohort_size:{name}")
        limits = dict(caps or {})
        if any(value <= 0 or not math.isfinite(value) for value in limits.values()):
            raise ExecutionError(f"invalid_supply_rate:{name}")
        placement, placement_stable = self._validate_placement(placement)
        norm_widened, norm_members = _normalize_cohort_symmetry(
            name, placement, cohort_size, cohort_widened or (), cohort_members or (),
        )
        allocation_demands: dict[tuple[str, int], float] = {}
        seen_acquire: set[str] = set()
        for allocation in acquire:
            if allocation.name in seen_acquire:
                raise ExecutionError(f"allocation_duplicate:{allocation.name}")
            seen_acquire.add(allocation.name)
            if allocation.size < 0 or not math.isfinite(allocation.size):
                raise ExecutionError(f"invalid_allocation:{allocation.name}")
            if allocation.pool not in self.pools:
                raise ExecutionError(f"pool_missing:{allocation.pool}")
            if allocation.size > self.pools[allocation.pool]:
                raise ExecutionError(f"allocation_exceeds_capacity:{allocation.name}")
            if not allocation.units or len(set(allocation.units)) != len(allocation.units) or any(
                unit < 0 or unit >= self.pool_units[allocation.pool] for unit in allocation.units
            ):
                raise ExecutionError(f"buffer_unit_out_of_range:{allocation.pool}")
            for unit in allocation.units:
                pool_unit = allocation.pool, unit
                allocation_demands[pool_unit] = allocation_demands.get(pool_unit, 0.0) + allocation.size
        acq_t = tuple(acquire)
        free_t = tuple(free)
        demands_t = tuple(allocation_demands.items())
        demand_keys = (frozenset(allocation_demands)
                       if allocation_demands else _EMPTY_FROZENSET)
        acq_pools = (frozenset(a.pool for a in acq_t)
                     if acq_t else _EMPTY_FROZENSET)
        fits_empty = (all(amt <= self.pools[k[0]] for k, amt in demands_t)
                      if demands_t else True)
        c_demand: dict[str, float] = {}
        c_cap_limit = math.inf
        c_solo_rates: tuple[tuple[str, float], ...] = ()
        c_res_info: Slot[_CoupledRows] = EMPTY_SLOT
        s_rates: dict[str, float] = {}
        u_res_info: Slot[_UncoupledRows] = EMPTY_SLOT
        if (coupled and demands
                and all(self.resources[k].policy != "fifo" for k in demands)):
            coupled_service = self._prepare_coupled_service(
                demands, placement, limits, cohort_size, norm_widened)
            c_demand = coupled_service.demand
            c_cap_limit = coupled_service.cap_limit
            c_solo_rates = coupled_service.solo_rates
            c_res_info = coupled_service.rows
        elif not coupled and demands:
            s_rates = {}
            u_res_info = Slot.of({})
            for k, d_val in demands.items():
                res = self.resources[k]
                r_rate = res.rate
                uk = placement.get(k) if placement else None
                if res.policy == "fifo":
                    s_rate = (r_rate / res.units * len(uk)) if uk is not None else r_rate
                elif uk is not None:
                    s_rate = r_rate / res.units * len(uk)
                else:
                    s_rate = r_rate
                cap_val = limits.get(k) if limits else None
                if cap_val is not None and cap_val < s_rate:
                    s_rate = cap_val
                s_rates[k] = s_rate
                u_cap = r_rate / res.units
                uc_u = res.units if uk is None else len(uk)
                denom_u = u_cap * uc_u
                scale_u = d_val / denom_u if denom_u > 0.0 else 0.0
                if u_res_info.present and scale_u > 0.0 and math.isfinite(scale_u):
                    amt_u = d_val / scale_u
                    pu_u = amt_u if uc_u == 1 else amt_u / uc_u
                    lim_u = math.inf
                    if cap_val is not None and amt_u:
                        cl_u = cap_val / amt_u
                        if cl_u < lim_u:
                            lim_u = cl_u
                    solo_lim = lim_u
                    if pu_u:
                        c_lim_u = u_cap / pu_u
                        if c_lim_u < solo_lim:
                            solo_lim = c_lim_u
                    fu_u = solo_lim if 0.0 < solo_lim < math.inf else 0.0
                    u_res_info.value[k] = (d_val, amt_u, pu_u, lim_u, amt_u * fu_u, uk or ())
                else:
                    u_res_info = EMPTY_SLOT
        partial_placed_res = (
            frozenset(
                key for key, units in placement.items()
                if key in demands and len(units) < self.resources[key].units
            )
            if placement else _EMPTY_FROZENSET
        )
        static_stable = (
            placement_stable
            and type(latency) in (float, int)
            and type(coupled) is bool
            and type(priority) is int
            and type(cohort_size) is int
            and all(type(k) is str for k in demands)
            and all(type(k) is str and type(v) in (float, int) for k, v in limits.items())
            and all(type(w) is str for w in norm_widened)
        )
        exp_units = 0
        eff_units = 0
        for key in demands:
            uk = placement.get(key) if placement else None
            if uk is not None:
                nu = len(uk)
                exp_units += nu
                eff_units += nu
            else:
                eff_units += self.resources[key].units
        return _PreparedTask(
            demands, latency, limits, acq_t, free_t,
            placement, coupled, demands_t,
            priority, cohort_size, (), (), acq_pools, static_id, fits_empty,
            c_demand, c_cap_limit, c_solo_rates, demand_keys,
            s_rates, c_res_info, u_res_info.value_or({}),
            _compute_pool_unit_masks(acq_t), norm_widened, norm_members,
            bool(latency_from_first_service), self._hbm_bus_epoch, hbm_accounting,
            partial_placed_res, static_stable, exp_units, eff_units)

    def _validate_placement(self, raw_placement: _Placement) -> tuple[dict[str, tuple[int, ...]], bool]:
        if not raw_placement:
            return {}, True
        is_proxy = raw_placement.__class__ is MappingProxyType
        if is_proxy:
            hit = self._validated_placements.get(id(raw_placement))
            if hit is not None and hit[0] is raw_placement:
                return hit[1], hit[2]
        resources = self.resources
        validated: dict[str, tuple[int, ...]] = {}
        stable = True
        for key, raw_units in raw_placement.items():
            res = resources.get(key)
            if res is None:
                raise ExecutionError(f"resource_missing:{key}")
            if type(key) is not str:
                stable = False
            units = tuple(raw_units)
            n_u = len(units)
            if n_u == 1:
                u0 = units[0]
                if u0 < 0 or u0 >= res.units:
                    raise ExecutionError(f"resource_unit_out_of_range:{key}")
                if type(u0) is not int:
                    stable = False
                validated[key] = units
            else:
                if not n_u or len(set(units)) != n_u or any(
                    unit < 0 or unit >= res.units for unit in units
                ):
                    raise ExecutionError(f"resource_unit_out_of_range:{key}")
                if any(type(unit) is not int for unit in units):
                    stable = False
                validated[key] = tuple(sorted(units))
        if is_proxy:
            cache = self._validated_placements
            if len(cache) >= _VALIDATED_PLACEMENT_CACHE_LIMIT:
                cache.clear()
            cache[id(raw_placement)] = (raw_placement, validated, stable)
        return validated, stable

    def _prepare_placed_uncoupled(
        self, name: str, work: _Work, raw_placement: _Placement,
        hbm_accounting: tuple[HbmAccountingEntry, ...], *, static_id: int = 0,
    ) -> _PreparedTask:
        placement, placement_stable = self._validate_placement(raw_placement)
        resources = self.resources
        demands: dict[str, float] = {}
        s_rates: dict[str, float] = {}
        u_res_info: Slot[_UncoupledRows] = Slot.of({})
        partial_list: list[str] = []
        keys_str = True
        exp_units = 0
        eff_units = 0
        for key, value in work.items():
            if not value:
                continue
            val = float(value)
            res = resources.get(key)
            if res is None:
                raise ExecutionError(f"resource_missing:{key}")
            if val < 0 or not math.isfinite(val):
                raise ExecutionError(f"invalid_work:{name}:{key}")
            if type(key) is not str:
                keys_str = False
            demands[key] = val
            r_rate = res.rate
            r_units = res.units
            uk = placement.get(key)
            if uk is not None:
                uc_u = len(uk)
                exp_units += uc_u
                eff_units += uc_u
                s_rate = r_rate / r_units * uc_u
                if uc_u < r_units:
                    partial_list.append(key)
            else:
                uc_u = r_units
                eff_units += r_units
                s_rate = r_rate
            s_rates[key] = s_rate
            u_cap = r_rate / r_units
            denom_u = u_cap * uc_u
            scale_u = val / denom_u if denom_u > 0.0 else 0.0
            if u_res_info.present and scale_u > 0.0 and math.isfinite(scale_u):
                amt_u = val / scale_u
                pu_u = amt_u if uc_u == 1 else amt_u / uc_u
                c_lim_u = (u_cap / pu_u) if pu_u else math.inf
                fu_u = c_lim_u if 0.0 < c_lim_u < math.inf else 0.0
                u_res_info.value[key] = (val, amt_u, pu_u, math.inf, amt_u * fu_u, uk or ())
            else:
                u_res_info = EMPTY_SLOT
        partial_res = frozenset(partial_list) if partial_list else _EMPTY_FROZENSET
        return _PreparedTask(
            demands, 0.0, {}, (), (),
            placement, False, (), 0, 1, (), (), _EMPTY_FROZENSET, static_id, True,
            {}, math.inf, (), _EMPTY_FROZENSET,
            s_rates, EMPTY_SLOT, u_res_info.value_or({}),
            _NO_POOL_MASKS, (), (), False, self._hbm_bus_epoch, hbm_accounting,
            partial_res, placement_stable and keys_str, exp_units, eff_units,
        )

    def _prepare_plain_work(
        self, name: str, work: _Work, hbm_accounting: tuple[HbmAccountingEntry, ...],
    ) -> _PreparedTask:
        # Ordinary finite work on declared resources: the same checks as
        # the general path, without building the four unused structures.
        resources = self.resources
        demands = {}
        s_rates = {}
        u_res_info: Slot[_UncoupledRows] = Slot.of({})
        eff_units = 0
        for key, value in work.items():
            if not value:
                continue
            value = float(value)
            res = resources.get(key)
            if res is None:
                raise ExecutionError(f"resource_missing:{key}")
            if value < 0 or not math.isfinite(value):
                raise ExecutionError(f"invalid_work:{name}:{key}")
            demands[key] = value
            r_rate = res.rate
            eff_units += res.units
            s_rates[key] = r_rate
            u_cap = r_rate / res.units
            scale_u = value / r_rate
            if scale_u > 0.0 and math.isfinite(scale_u):
                amt_u = value / scale_u
                pu_u = amt_u if res.units == 1 else amt_u / res.units
                c_lim_u = (u_cap / pu_u) if pu_u else math.inf
                fu_u = c_lim_u if 0.0 < c_lim_u < math.inf else 0.0
                if u_res_info.present:
                    u_res_info.value[key] = (
                        value, amt_u, pu_u, math.inf, amt_u * fu_u, (),
                    )
            else:
                u_res_info = EMPTY_SLOT
        return _PreparedTask(
            demands, 0.0, {}, (), (),
            {}, False, (), 0, 1,
            solo_rates=s_rates,
            uncoupled_res_info=u_res_info.value_or({}),
            hbm_bus_epoch=self._hbm_bus_epoch,
            hbm_accounting=hbm_accounting,
            static_stable=all(type(k) is str for k in demands),
            explicit_units=0,
            effective_units=eff_units)

    @staticmethod
    def _coupled_service_cache_key(
        demands: _Work, placement: _Placement, limits: _Work, cohort_size: int,
        norm_widened: tuple[str, ...],
    ) -> Slot[tuple[Hashable, ...]]:
        exact_tuple = type(norm_widened) is tuple
        if type(cohort_size) is not int or not exact_tuple:
            return EMPTY_SLOT
        d_items = []
        for k, v in demands.items():
            if type(k) is not str or type(v) is not float:
                return EMPTY_SLOT
            d_items.append((k, v))
        if placement:
            p_items: list[tuple[str, tuple[int, ...]]] = []
            for k, units in placement.items():
                exact_tuple = type(units) is tuple
                if type(k) is not str or not exact_tuple:
                    return EMPTY_SLOT
                if any(type(u) is not int for u in units):
                    return EMPTY_SLOT
                p_items.append((k, tuple(units)))
            p_key: tuple[tuple[str, tuple[int, ...]], ...] = tuple(p_items)
        else:
            p_key = ()
        if limits:
            l_items = []
            for k, v in limits.items():
                vt = type(v)
                if type(k) is not str or (vt is not float and vt is not int):
                    return EMPTY_SLOT
                l_items.append((k, float(v)))
            l_key: tuple[tuple[str, float], ...] = tuple(l_items)
        else:
            l_key = ()
        if any(type(w) is not str for w in norm_widened):
            return EMPTY_SLOT
        return Slot.of(("_cs", tuple(d_items), p_key, l_key, cohort_size, norm_widened))

    def _prepare_coupled_service(
        self, demands: _Work, placement: _Placement, limits: _Work,
        cohort_size: int, norm_widened: tuple[str, ...],
    ) -> _CoupledService:
        cs_key = self._coupled_service_cache_key(
            demands, placement, limits, cohort_size, norm_widened,
        )
        cache = self._coupled_service_prepared
        if cs_key.present:
            hit = cache.get(cs_key.value)
            if hit is not None:
                return hit
        c_demand: dict[str, float] = {}
        c_cap_limit = math.inf
        c_solo_rates: tuple[tuple[str, float], ...] = ()
        c_res_info: Slot[_CoupledRows] = EMPTY_SLOT
        resources = self.resources
        scale0 = 0.0
        entries = []
        for k, d in demands.items():
            res = resources[k]
            decl = placement.get(k) if placement else None
            n_u = res.units if decl is None else len(decl)
            u_cap = res.rate / res.units
            denom = u_cap * n_u
            if cohort_size > 1 and k not in norm_widened:
                denom *= cohort_size
            s_k = d / denom if denom > 0.0 else math.inf
            if s_k > scale0:
                scale0 = s_k
            entries.append((k, d, u_cap, n_u, tuple(decl) if decl is not None else ()))
        if scale0 > 0.0 and math.isfinite(scale0):
            c_demand = {k: d / scale0 for k, d, _, _, _ in entries}
            if limits:
                for k, amt in c_demand.items():
                    cap_val = limits.get(k)
                    if cap_val is not None and amt:
                        cl = cap_val / amt
                        if cl < c_cap_limit:
                            c_cap_limit = cl
            c_info_dict = {}
            min1 = c_cap_limit
            min1_k = None
            min2 = c_cap_limit
            for k, _, u_cap, u_cnt, uk in entries:
                amt = c_demand[k]
                pu = amt if u_cnt == 1 else amt / u_cnt
                cl = (u_cap / pu) if pu else math.inf
                c_info_dict[k] = (amt, u_cap, pu, cl, uk)
                if cl < min1:
                    min2 = min1
                    min1 = cl
                    min1_k = k
                elif cl < min2:
                    min2 = cl
            c_solo_limit = min1
            c_items_tuple = tuple(c_demand.items())
            if min1_k is None:
                c_excl_dict = dict.fromkeys(c_demand, min1)
            else:
                c_excl_dict = {
                    s_k: (min2 if s_k == min1_k else min1)
                    for s_k in c_demand
                }
            c_res_info = Slot.of((c_info_dict, c_items_tuple, c_excl_dict))
            if 0.0 < c_solo_limit < math.inf:
                c_solo_rates = tuple(
                    (k, amt * c_solo_limit) for k, amt in c_items_tuple
                )
        result = _CoupledService(c_demand, c_cap_limit, c_solo_rates, c_res_info)
        if cs_key.present:
            if len(cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                cache.clear()
                self._seen_floor_peaks.clear()
            cache[cs_key.value] = result
        return result

    @staticmethod
    def clone_prepared_scoped(static: _PreparedTask,
                              acquire: tuple[Allocation, ...],
                              free: tuple[Allocation, ...]) -> _PreparedTask:
        """Clone a validated static Stage plan with freshly scoped buffer names."""
        return _PreparedTask(
            static.demand, static.latency, static.caps, acquire, free,
            static.placement, static.coupled, static.allocation_demands,
            static.priority, static.cohort_size, static.acquire_assigns,
            static.free_pairs, static.acquire_pools, static.static_id,
            static.fits_empty_pools, static.coupled_demand,
            static.coupled_cap_limit, static.coupled_solo_rates,
            static.demand_keys, static.solo_rates,
            static.coupled_res_info, static.uncoupled_res_info,
            static.pool_unit_masks, static.cohort_widened, static.cohort_members,
            static.latency_from_first_service, static.hbm_bus_epoch,
            static.hbm_accounting, static.partial_placed_resources,
            static.static_stable, static.explicit_units, static.effective_units)

    def prepared_stage(
        self, stage: Stage, acquire: tuple[Allocation, ...] = (), free: tuple[Allocation, ...] = (),
    ) -> _PreparedTask:
        """Validate one immutable Stage declaration, caching its static part.

        A repeated tile re-declares the same work/caps/placement geometry under
        a new task name; only the scoped allocation identities change. The
        static declaration is therefore cached by its structural signature and
        each occurrence validates its own buffers against the live pool.
        """
        id_cache = self._stage_id_prepared
        lookup_stage = stage.prototype
        hit = id_cache.get(id(lookup_stage))
        # The identity cache is a weak map: a completed tile must not stay
        # alive just because its Stage address was remembered.  A dead weakref
        # also distinguishes a genuine hit from a recycled ``id``.
        if hit is not None and hit[0]() is lookup_stage:
            static = hit[1]
        else:
            static = self._prepare_static_stage(lookup_stage)
        if acquire is static.acquire and free is static.free:
            return static
        if not acquire and not free:
            if not static.acquire and not static.free:
                return static
            return _PreparedTask(
                static.demand, static.latency, static.caps, (), (),
                static.placement, static.coupled, (),
                static.priority, static.cohort_size, (), (),
                _EMPTY_FROZENSET, 0, True, static.coupled_demand,
                static.coupled_cap_limit, static.coupled_solo_rates,
                _EMPTY_FROZENSET, static.solo_rates,
                static.coupled_res_info, static.uncoupled_res_info, _NO_POOL_MASKS,
                static.cohort_widened, static.cohort_members,
                static.latency_from_first_service,
                static.hbm_bus_epoch, static.hbm_accounting,
                static.partial_placed_resources, static.static_stable,
                static.explicit_units, static.effective_units)
        acquire = tuple(acquire)
        free = tuple(free)
        if not acquire:
            return _PreparedTask(
                static.demand, static.latency, static.caps, (), free,
                static.placement, static.coupled, (),
                static.priority, static.cohort_size, (), (),
                _EMPTY_FROZENSET, 0, True, static.coupled_demand,
                static.coupled_cap_limit, static.coupled_solo_rates,
                _EMPTY_FROZENSET, static.solo_rates,
                static.coupled_res_info, static.uncoupled_res_info, _NO_POOL_MASKS,
                static.cohort_widened, static.cohort_members,
                static.latency_from_first_service,
                static.hbm_bus_epoch, static.hbm_accounting,
                static.partial_placed_resources, static.static_stable,
                static.explicit_units, static.effective_units)
        static_acq = static.acquire
        n_acq = len(acquire)
        if n_acq == len(static_acq):
            if n_acq == 1:
                a0 = acquire[0]
                s0 = static_acq[0]
                if (a0.size == s0.size and a0.pool == s0.pool
                        and (a0.units is s0.units or a0.units == s0.units)):
                    return self.clone_prepared_scoped(static, acquire, free)
            elif n_acq == 2:
                a0, a1 = acquire
                s0, s1 = static_acq
                if (a0.name != a1.name
                        and a0.size == s0.size and a0.pool == s0.pool
                        and (a0.units is s0.units or a0.units == s0.units)
                        and a1.size == s1.size and a1.pool == s1.pool
                        and (a1.units is s1.units or a1.units == s1.units)):
                    return self.clone_prepared_scoped(static, acquire, free)
            else:
                same_shape = True
                for a_item, s_item in zip(acquire, static_acq, strict=True):
                    if (a_item.size != s_item.size or a_item.pool != s_item.pool
                            or (a_item.units is not s_item.units
                                and a_item.units != s_item.units)):
                        same_shape = False
                        break
                if same_shape and len({a.name for a in acquire}) == n_acq:
                    return self.clone_prepared_scoped(static, acquire, free)
        if n_acq == 1:
            return self._prepare_stage_single_allocation(static, acquire, free)
        pools = self.pools
        pool_units = self.pool_units
        demands: dict[tuple[str, int], float] = {}
        seen: set[str] = set()
        for allocation in acquire:
            name = allocation.name
            if name in seen:
                raise ExecutionError(f"allocation_duplicate:{name}")
            seen.add(name)
            size = allocation.size
            if size < 0 or not math.isfinite(size):
                raise ExecutionError(f"invalid_allocation:{name}")
            pool = allocation.pool
            if pool not in pools:
                raise ExecutionError(f"pool_missing:{pool}")
            if size > pools[pool]:
                raise ExecutionError(f"allocation_exceeds_capacity:{name}")
            units = allocation.units
            if (not units or len(set(units)) != len(units)
                    or any(unit < 0 or unit >= pool_units[pool]
                           for unit in units)):
                raise ExecutionError(f"buffer_unit_out_of_range:{pool}")
            for unit in units:
                pair = (pool, unit)
                demands[pair] = demands.get(pair, 0.0) + size
        demands_t = tuple(demands.items())
        acq_pools = frozenset(a.pool for a in acquire)
        fits_empty = all(amt <= pools[k[0]] for k, amt in demands_t)
        return _PreparedTask(
            static.demand, static.latency, static.caps, acquire, free,
            static.placement, static.coupled, demands_t,
            static.priority, static.cohort_size, (), (),
            acq_pools, 0, fits_empty, static.coupled_demand,
            static.coupled_cap_limit, static.coupled_solo_rates,
            frozenset(demands), static.solo_rates,
            static.coupled_res_info, static.uncoupled_res_info,
            _compute_pool_unit_masks(acquire),
            static.cohort_widened, static.cohort_members,
            static.latency_from_first_service,
            hbm_bus_epoch=static.hbm_bus_epoch,
            hbm_accounting=static.hbm_accounting,
            partial_placed_resources=static.partial_placed_resources,
            static_stable=static.static_stable,
            explicit_units=static.explicit_units,
            effective_units=static.effective_units)

    def _prepare_stage_single_allocation(
        self, static: _PreparedTask, acquire: tuple[Allocation, ...], free: tuple[Allocation, ...],
    ) -> _PreparedTask:
        allocation = acquire[0]
        size = allocation.size
        if size < 0 or not math.isfinite(size):
            raise ExecutionError(f"invalid_allocation:{allocation.name}")
        pool = allocation.pool
        pools = self.pools
        if pool not in pools:
            raise ExecutionError(f"pool_missing:{pool}")
        if size > pools[pool]:
            raise ExecutionError(f"allocation_exceeds_capacity:{allocation.name}")
        units = allocation.units
        pu = self.pool_units[pool]
        demands_tuple: tuple[tuple[tuple[str, int], float], ...]
        if len(units) == 1:
            u0 = units[0]
            if u0 < 0 or u0 >= pu:
                raise ExecutionError(f"buffer_unit_out_of_range:{pool}")
            demands_tuple = (((pool, u0), size),)
        else:
            if (not units or len(set(units)) != len(units)
                    or any(unit < 0 or unit >= pu for unit in units)):
                raise ExecutionError(f"buffer_unit_out_of_range:{pool}")
            demands_tuple = tuple(((pool, unit), size) for unit in units)
        p_masks_1 = Slot.of(((pool, _units_to_mask(units)),)) if size > 0 else EMPTY_SLOT
        return _PreparedTask(
            static.demand, static.latency, static.caps, acquire, free,
            static.placement, static.coupled, demands_tuple,
            static.priority, static.cohort_size, (), (),
            frozenset((pool,)), 0, True, static.coupled_demand,
            static.coupled_cap_limit, static.coupled_solo_rates,
            frozenset(k for k, _ in demands_tuple), static.solo_rates,
            static.coupled_res_info, static.uncoupled_res_info,
            p_masks_1, static.cohort_widened, static.cohort_members,
            static.latency_from_first_service,
            hbm_bus_epoch=static.hbm_bus_epoch,
            hbm_accounting=static.hbm_accounting,
            partial_placed_resources=static.partial_placed_resources,
            static_stable=static.static_stable,
            explicit_units=static.explicit_units,
            effective_units=static.effective_units)

    def _prepare_static_stage(self, lookup_stage: Stage) -> _PreparedTask:
        id_cache = self._stage_id_prepared
        stg_acq = lookup_stage.acquire
        stg_free = lookup_stage.free
        cohort_size = lookup_stage.cohort_size
        cohort_widened = lookup_stage.cohort_widened
        raw_members = lookup_stage.cohort_members
        lffs = bool(lookup_stage.latency_from_first_service)
        if (not stg_acq and not stg_free and not lookup_stage.caps
                and lookup_stage.latency == 0.0 and not lookup_stage.coupled
                and lookup_stage.priority == 0 and cohort_size == 1
                and not cohort_widened and not raw_members and not lffs
                and not self._hbm_bus_aliases
                and type(lookup_stage.latency) in (float, int)
                and type(lookup_stage.priority) is int
                and type(cohort_size) is int):
            ukey = self._uncoupled_fast_key(lookup_stage.work, lookup_stage.placement)
            if ukey.present:
                cache = self._stage_prepared
                static = cache.get(ukey.value)
                if static is None:
                    static = (
                        self._prepare_plain_work(lookup_stage.name, lookup_stage.work, ())
                        if not lookup_stage.placement
                        else self._prepare_placed_uncoupled(
                            lookup_stage.name, lookup_stage.work,
                            lookup_stage.placement, (),
                        )
                    )
                    if len(cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                        cache.clear()
                        self._seen_floor_peaks.clear()
                    cache[ukey.value] = static
                if len(id_cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                    id_cache.clear()
                id_cache[id(lookup_stage)] = (weakref.ref(lookup_stage), static)
                return static
        members_sig = tuple(sorted(raw_members.items()))
        acq_sig: tuple[tuple[str, float, tuple[int, ...]] | tuple[str, str, float, tuple[int, ...]], ...]
        if not stg_acq:
            acq_sig = ()
        elif len(stg_acq) == 1:
            a0 = stg_acq[0]
            acq_sig = ((a0.pool, a0.size, a0.units),)
        elif len({a.name for a in stg_acq}) == len(stg_acq):
            acq_sig = tuple((a.pool, a.size, a.units) for a in stg_acq)
        else:
            acq_sig = tuple((a.name, a.pool, a.size, a.units)
                            for a in stg_acq)
        free_sig = (tuple((a.pool, a.size, a.units) for a in stg_free)
                    if stg_free else ())
        hbm_sig: tuple[tuple[str, str], ...] = ()
        if lookup_stage.work and self._hbm_bus_aliases:
            hbm_sig = tuple(
                (base, _classify_hbm_split(base, lookup_stage.name, lookup_stage.work, float(amt))[0])
                for base, bus in self._hbm_bus_aliases.items()
                if (amt := lookup_stage.work.get(base))
                and bus.row_r not in lookup_stage.work
                and bus.row_w not in lookup_stage.work
            )
        proto_cache = self._stage_proto_prepared
        proto_key = (id(lookup_stage.work), id(lookup_stage.caps),
                     id(lookup_stage.placement),
                     lookup_stage.latency,
                     lookup_stage.coupled, lookup_stage.priority,
                     cohort_size, cohort_widened, members_sig,
                     acq_sig, free_sig, lffs, hbm_sig)
        phit = proto_cache.get(proto_key)
        if (phit is not None and phit[0] is lookup_stage.work
                and phit[1] is lookup_stage.caps
                and phit[2] is lookup_stage.placement):
            static_base = phit[3]
        else:
            key = (tuple(lookup_stage.work.items()),
                   lookup_stage.latency, tuple(lookup_stage.caps.items()),
                   tuple((name, units)
                         for name, units in lookup_stage.placement.items()),
                   lookup_stage.coupled, lookup_stage.priority, cohort_size,
                   cohort_widened, members_sig, acq_sig, free_sig, lffs, hbm_sig)
            cache = self._stage_prepared
            cached_base = cache.get(key)
            if cached_base is None:
                self._next_static_id += 1
                static_base = self._prepare(
                    lookup_stage.name, lookup_stage.work,
                    latency=lookup_stage.latency, caps=lookup_stage.caps,
                    acquire=stg_acq, free=stg_free,
                    placement=lookup_stage.placement,
                    coupled=lookup_stage.coupled,
                    priority=lookup_stage.priority,
                    cohort_size=cohort_size,
                    cohort_widened=cohort_widened,
                    cohort_members=raw_members,
                    latency_from_first_service=lffs,
                    static_id=self._next_static_id)
                if len(cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                    cache.clear()
                    self._seen_floor_peaks.clear()
                cache[key] = static_base
            else:
                static_base = cached_base
            if len(proto_cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
                proto_cache.clear()
            proto_cache[proto_key] = (
                lookup_stage.work, lookup_stage.caps,
                lookup_stage.placement, static_base)
        if (stg_acq is static_base.acquire
                and stg_free is static_base.free):
            static = static_base
        else:
            static = _PreparedTask(
                static_base.demand, static_base.latency, static_base.caps,
                stg_acq, stg_free, static_base.placement,
                static_base.coupled, static_base.allocation_demands,
                static_base.priority, static_base.cohort_size,
                static_base.acquire_assigns, static_base.free_pairs,
                static_base.acquire_pools, static_base.static_id,
                static_base.fits_empty_pools, static_base.coupled_demand,
                static_base.coupled_cap_limit,
                static_base.coupled_solo_rates,
                static_base.demand_keys, static_base.solo_rates,
                static_base.coupled_res_info,
                static_base.uncoupled_res_info,
                static_base.pool_unit_masks,
                static_base.cohort_widened, static_base.cohort_members,
                static_base.latency_from_first_service,
                static_base.hbm_bus_epoch, static_base.hbm_accounting,
                static_base.partial_placed_resources,
                static_base.static_stable,
                static_base.explicit_units, static_base.effective_units)
        if len(id_cache) >= _STAGE_PREPARATION_CACHE_LIMIT:
            id_cache.clear()
        id_cache[id(lookup_stage)] = (weakref.ref(lookup_stage), static)
        return static

    def prepare_stage(
        self, name: str, work: _Work = _NoWork, **options: Unpack[_PreparationOptions],
    ) -> _PreparedTask:
        return self._prepare(name, work, **options)

    def submit_prepared(
        self, prepared: _PreparedTask, name: str, **options: Unpack[_SubmissionOptions],
    ) -> Event:
        if TYPE_CHECKING:
            assert isinstance(self, _PreparedTaskSink)
        return self._submit_prepared(prepared, name, **options)
