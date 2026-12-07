# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-tier fast per-unit progressive filling for coupled/placed tasks.

[Role] Solve the common single-priority, non-FIFO case of ``_tiered_coupled``
  without per-step dictionary/set allocations by folding private physical units
  into per-flow ``alpha`` upper bounds and running progressive filling only over
  genuinely shared physical units.
[Invariants] Bit-identical ``demand`` and ``weight`` scaling to ``_tier_flows``,
  exact ``math.fsum`` per-unit summation, 16-ULP unit saturation, 8-ULP cap
  retirement, and an independent final ``unit_service_overallocated`` guard on
  every private and shared unit. Declines the fast path whenever multiple priority
  tiers or FIFO resources are present so ``_tiered_coupled`` handles them.
[Timeouts & Locks] Bounded progressive filling; no threads, sleeps, locks or I/O.
[Side-Effect Policy] Pure arithmetic over caller-supplied task and resource views.
"""
from __future__ import annotations

import ctypes
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ownership import _full_units

if TYPE_CHECKING:
    from _ctypes import CFuncPtr

    from .engine_types import _ArbiterTask, _Resources, _Tasks

_HALF_STEP = 0.5
_CAP_ULPS = 8.0
_SAT_ULPS = 16.0
_NEXTAFTER_STEPS = 64
_MAX_ATTEMPTS = 256


_FAULT_OK = 0
_FAULT_SCALE_UNDERFLOW = 1
_FAULT_OVERALLOCATED = 2
_FAULT_CELLS = 3
_FAULT_CODE_IDX = 0
_FAULT_RES_IDX = 1
_FAULT_UNIT_IDX = 2
_INITIAL_SCRATCH_CAP = 64
_SCRATCH_GROWTH_FACTOR = 2
_MIN_UNIT_COUNT = 1
_MAX_NATIVE_COHORT = 2_147_483_647
_INT32_BYTES = ctypes.sizeof(ctypes.c_int32)
_PLACE_PACK_CACHE_MAXSIZE = 1024


def _pack_place_units(decl: tuple[int, ...]) -> tuple[ctypes.Array[ctypes.c_int32], int, int]:
    """Pack a repeated placement tuple into a contiguous ``c_int32`` buffer."""
    packed = _THREAD_SCRATCH.placements
    cached = packed.get(decl)
    if cached is not None:
        packed.move_to_end(decl)
        return cached
    count = len(decl)
    arr = (ctypes.c_int32 * count)(*(int(u) for u in decl))
    result = arr, count, count * _INT32_BYTES
    packed[decl] = result
    if len(packed) > _PLACE_PACK_CACHE_MAXSIZE:
        packed.popitem(last=False)
    return result


class _CoupledScratch:
    """Reusable growable ctypes buffers avoiding per-call heap churn."""

    __slots__ = (
        "res_cap", "res_rate", "res_units",
        "task_cap", "task_coupled", "task_cohort", "task_link_off",
        "link_cap", "link_res", "link_rem", "link_cap_arr",
        "link_widened", "link_unplaced", "link_place_off", "out_rate",
        "place_cap", "place_units", "out_fault",
    )

    def __init__(self) -> None:
        cap = _INITIAL_SCRATCH_CAP
        self.res_cap = cap
        self.res_rate = (ctypes.c_double * cap)()
        self.res_units = (ctypes.c_int32 * cap)()
        self.task_cap = cap
        self.task_coupled = (ctypes.c_uint8 * cap)()
        self.task_cohort = (ctypes.c_int32 * cap)()
        self.task_link_off = (ctypes.c_int32 * (cap + _MIN_UNIT_COUNT))()
        self.link_cap = cap
        self.link_res = (ctypes.c_int32 * cap)()
        self.link_rem = (ctypes.c_double * cap)()
        self.link_cap_arr = (ctypes.c_double * cap)()
        self.link_widened = (ctypes.c_uint8 * cap)()
        self.link_unplaced = (ctypes.c_uint8 * cap)()
        self.link_place_off = (ctypes.c_int32 * (cap + _MIN_UNIT_COUNT))()
        self.out_rate = (ctypes.c_double * cap)()
        self.place_cap = cap
        self.place_units = (ctypes.c_int32 * cap)()
        self.out_fault = (ctypes.c_int32 * _FAULT_CELLS)()

    def ensure_res(self, need: int) -> None:
        if need <= self.res_cap:
            return
        cap = max(need, self.res_cap * _SCRATCH_GROWTH_FACTOR)
        self.res_cap = cap
        self.res_rate, self.res_units = (ctypes.c_double * cap)(), (ctypes.c_int32 * cap)()

    def ensure_tasks(self, need: int) -> None:
        if need <= self.task_cap:
            return
        cap = max(need, self.task_cap * _SCRATCH_GROWTH_FACTOR)
        self.task_cap = cap
        self.task_coupled, self.task_cohort = (ctypes.c_uint8 * cap)(), (ctypes.c_int32 * cap)()
        self.task_link_off = (ctypes.c_int32 * (cap + _MIN_UNIT_COUNT))()

    def ensure_links(self, need: int) -> None:
        if need <= self.link_cap:
            return
        cap = max(need, self.link_cap * _SCRATCH_GROWTH_FACTOR)
        self.link_cap = cap
        self.link_res, self.link_rem = (ctypes.c_int32 * cap)(), (ctypes.c_double * cap)()
        self.link_cap_arr, self.out_rate = (ctypes.c_double * cap)(), (ctypes.c_double * cap)()
        self.link_widened, self.link_unplaced = (ctypes.c_uint8 * cap)(), (ctypes.c_uint8 * cap)()
        self.link_place_off = (ctypes.c_int32 * (cap + _MIN_UNIT_COUNT))()

    def ensure_place(self, need: int) -> None:
        if need <= self.place_cap:
            return
        cap = max(need, self.place_cap * _SCRATCH_GROWTH_FACTOR)
        self.place_cap, self.place_units = cap, (ctypes.c_int32 * cap)()


class _ThreadScratch(threading.local):
    def __init__(self) -> None:
        self.buf = _CoupledScratch()
        self.placements: OrderedDict[tuple[int, ...], tuple[ctypes.Array[ctypes.c_int32], int, int]] = OrderedDict()


_THREAD_SCRATCH = _ThreadScratch()


def _get_native_coupled_fn() -> Slot[CFuncPtr]:
    """Look up the validated native coupled solver."""
    from . import accel_loader, accel_sync

    if accel_sync.resolve_mode() == "python":
        return EMPTY_SLOT
    entry = accel_loader.load_prebuilt_accel()
    if not entry.present:
        return EMPTY_SLOT
    fn: CFuncPtr = entry.value[1].msim_fast_single_tier_coupled
    return Slot.of(fn)


def reset_native_coupled_cache() -> None:
    """Clear process-local attach results (tests only)."""
    from .accel_loader import reset_cached_attach

    reset_cached_attach()


def _collect_single_tier(tasks: _Tasks, active: Set[int]) -> Slot[list[int]]:
    """Return sorted active task keys if single-priority, or an empty slot."""
    first_prio = None
    tier: list[int] = []
    for key in active:
        task = tasks[key]
        if not task.remaining:
            continue
        if not task.coupled and task.cohort_size > 1:
            return EMPTY_SLOT
        prio = task.priority
        if first_prio is None:
            first_prio = prio
        elif prio != first_prio:
            return EMPTY_SLOT
        tier.append(key)
    if len(tier) > _MIN_UNIT_COUNT:
        tier.sort()
    return Slot.of(tier)


def fast_single_tier_coupled_c(
    resources: _Resources, tasks: _Tasks, active: Set[int], *, native_fn: Slot[CFuncPtr] = EMPTY_SLOT,
) -> Slot[dict[str, dict[int, float]]]:
    """Native C11 fast path for single-priority non-FIFO coupled tiers."""
    collected = _collect_single_tier(tasks, active)
    if not collected.present:
        return EMPTY_SLOT
    tier = collected.value
    if not tier:
        return Slot.of({})
    fn = native_fn if native_fn.present else _get_native_coupled_fn()
    if not fn.present:
        return fast_single_tier_coupled_py(resources, tasks, active)

    res_ids: dict[str, int] = {}
    res_names: list[str] = []
    n_links = 0
    n_place = 0
    for key in tier:
        task = tasks[key]
        pl = task.placement
        for name, amount in task.remaining.items():
            if amount <= 0.0:
                continue
            if name not in res_ids:
                res = resources[name]
                if res.policy == "fifo":
                    return EMPTY_SLOT
                res_ids[name] = len(res_names)
                res_names.append(name)
            n_links += _MIN_UNIT_COUNT
            if pl:
                decl = pl.get(name)
                if decl is not None:
                    n_place += len(decl)
    if not n_links:
        return Slot.of({})

    buf = _THREAD_SCRATCH.buf
    n_res = len(res_names)
    n_tasks = len(tier)
    buf.ensure_res(n_res)
    buf.ensure_tasks(n_tasks)
    buf.ensure_links(n_links)
    buf.ensure_place(max(_MIN_UNIT_COUNT, n_place))
    place_base = ctypes.addressof(buf.place_units)
    memmove = ctypes.memmove

    for ri, name in enumerate(res_names):
        res = resources[name]
        buf.res_rate[ri] = float(res.rate)
        buf.res_units[ri] = max(_MIN_UNIT_COUNT, int(res.units))

    link_res_names: list[str] = []
    link_task_keys: list[int] = []
    li = 0
    pi = 0
    inf = math.inf
    for ti, key in enumerate(tier):
        task = tasks[key]
        buf.task_coupled[ti] = _MIN_UNIT_COUNT if task.coupled else _FAULT_OK
        cohort = int(task.cohort_size or _MIN_UNIT_COUNT)
        if cohort > _MAX_NATIVE_COHORT:
            return fast_single_tier_coupled_py(resources, tasks, active)
        buf.task_cohort[ti] = cohort if cohort >= _MIN_UNIT_COUNT else _MIN_UNIT_COUNT
        buf.task_link_off[ti] = li
        pl = task.placement
        caps_map = task.caps
        widened = task.cohort_widened
        for name, amount in task.remaining.items():
            if amount <= 0.0:
                continue
            buf.link_res[li] = res_ids[name]
            buf.link_rem[li] = float(amount)
            cap_val = caps_map.get(name) if caps_map else None
            buf.link_cap_arr[li] = inf if cap_val is None else float(cap_val)
            buf.link_widened[li] = _MIN_UNIT_COUNT if (widened and name in widened) else _FAULT_OK
            units = pl.get(name) if pl else None
            buf.link_place_off[li] = pi
            if units is None:
                buf.link_unplaced[li] = _MIN_UNIT_COUNT
            else:
                buf.link_unplaced[li] = _FAULT_OK
                if units:
                    packed_arr, packed_cnt, packed_bytes = _pack_place_units(units)
                    memmove(place_base + pi * _INT32_BYTES, packed_arr, packed_bytes)
                    pi += packed_cnt
                else:
                    for unit in units:
                        buf.place_units[pi] = int(unit)
                        pi += _MIN_UNIT_COUNT
            link_res_names.append(name)
            link_task_keys.append(key)
            li += _MIN_UNIT_COUNT
    buf.task_link_off[n_tasks] = li
    buf.link_place_off[li] = pi

    rc: int = fn.value(
        n_res, buf.res_rate, buf.res_units,
        n_tasks, buf.task_coupled, buf.task_cohort, buf.task_link_off,
        li, buf.link_res, buf.link_rem, buf.link_cap_arr,
        buf.link_widened, buf.link_unplaced, buf.link_place_off, buf.place_units,
        buf.out_rate, buf.out_fault,
    )
    fault_code: int = buf.out_fault[_FAULT_CODE_IDX]
    if rc != _FAULT_OK:
        if fault_code == _FAULT_SCALE_UNDERFLOW:
            raise ZeroDivisionError("coupled_scale_underflow")
        if fault_code == _FAULT_OVERALLOCATED:
            r_idx: int = buf.out_fault[_FAULT_RES_IDX]
            u_idx: int = buf.out_fault[_FAULT_UNIT_IDX]
            r_name = res_names[r_idx] if 0 <= r_idx < n_res else str(r_idx)
            raise AssertionError(f"unit_service_overallocated:{r_name}:{u_idx}")
        return fast_single_tier_coupled_py(resources, tasks, active)

    result: dict[str, dict[int, float]] = {}
    out_rate = buf.out_rate
    for idx in range(li):
        rate: float = out_rate[idx]
        if rate <= 0.0:
            continue
        rname = link_res_names[idx]
        tkey = link_task_keys[idx]
        target = result.get(rname)
        if target is None:
            result[rname] = {tkey: rate}
        else:
            target[tkey] = target.get(tkey, 0.0) + rate
    return Slot.of(result)


def fast_single_tier_coupled(
    resources: _Resources, tasks: _Tasks, active: Set[int], *, allow_native: bool = True,
) -> Slot[dict[str, dict[int, float]]]:
    """Fast path for single-priority non-FIFO cohorts."""
    if allow_native:
        fn = _get_native_coupled_fn()
        if fn.present:
            return fast_single_tier_coupled_c(resources, tasks, active, native_fn=fn)
    return fast_single_tier_coupled_py(resources, tasks, active)


_Term = tuple[int, float, int]
_SlotTerms = _Term | list[_Term]
_PrivateSlot = tuple[str, int, float, int, float]
_SharedUnit = tuple[str, int, float, float, float, list[_Term], bool]
_BindingUnit = tuple[float, float, list[_Term], bool]
_RemainingUnit = tuple[float, float, list[_Term]]
_SpanColumns = tuple[list[int], list[float], list[int], list[bool], list[float], list[float]]


@dataclass(slots=True)
class _ResourceSlots:
    full: Slot[_SlotTerms] = EMPTY_SLOT
    units: dict[int, _SlotTerms] = field(default_factory=dict)
    has_unplaced: bool = False


_ResourceInfo = tuple[float, int, float, float, _ResourceSlots, tuple[int, ...]]


def _push_slot_item(
    slots: _ResourceSlots, is_full: bool, is_unplaced: bool,
    units: tuple[int, ...], item: _Term,
) -> None:
    """Append a flow contribution to full-resource or individual unit buckets."""
    if is_unplaced:
        slots.has_unplaced = True
    if is_full:
        if not slots.full.present:
            slots.full = Slot.of(item)
        else:
            terms = slots.full.value
            if isinstance(terms, tuple):
                slots.full = Slot.of([terms, item])
            else:
                terms.append(item)
        return
    for unit in units:
        current = slots.units.get(unit)
        if current is None:
            slots.units[unit] = item
        elif isinstance(current, tuple):
            slots.units[unit] = [current, item]
        else:
            current.append(item)


def _collect_coupled_flow(
    resources: _Resources, task: _ArbiterTask, key: int, res_info: dict[str, _ResourceInfo],
    flow_keys: list[int], flow_limits: list[float],
    flow_rates: list[tuple[tuple[str, float], ...]], span_meta: _SpanColumns,
) -> bool:
    res_get = res_info.get
    ulp = math.ulp
    remaining = task.remaining
    placement = task.placement
    caps_map = task.caps
    inf = math.inf
    isfinite = math.isfinite
    cohort = task.cohort_size or 1
    if cohort < 1:
        cohort = 1
    widened_set = task.cohort_widened
    spans: list[tuple[str, float, tuple[int, ...], int, float, _ResourceSlots, bool, bool]] = []
    blocked = False
    scale = 0.0
    for name, amount in remaining.items():
        if amount <= 0.0:
            continue
        info = res_get(name)
        if info is None:
            res = resources[name]
            if res.policy == "fifo":
                return False
            cnt = max(1, int(res.units))
            u_cap = float(res.rate) / cnt
            sat_tol = _SAT_ULPS * ulp(u_cap)
            bind_thresh = u_cap - _SAT_ULPS * 2.0 * ulp(u_cap)
            full_u = _full_units(cnt)
            info = res_info[name] = (u_cap, cnt, sat_tol, bind_thresh, _ResourceSlots(), full_u)
        u_cap, cnt, _sat_tol, _bind_thresh, sbox, full_u = info
        if u_cap <= 0.0:
            blocked = True
            break
        decl = placement.get(name) if placement else None
        if decl is None:
            units, n_u, is_full, is_unplaced = full_u, cnt, True, cnt > 1
        else:
            units = (decl if (decl and decl[0] >= 0 and decl[-1] < cnt
                              and (len(decl) <= 2 or all(0 <= u < cnt for u in decl)))
                     else tuple(u for u in decl if 0 <= u < cnt))
            n_u = len(units)
            if not n_u:
                blocked = True
                break
            is_full = units == full_u
            is_unplaced = False
        amt_f = float(amount)
        denom = u_cap * n_u
        if cohort > 1 and name not in widened_set:
            denom *= cohort
        if denom <= 0.0:
            scale = inf
        elif scale != inf:
            val = amt_f / denom
            if val > scale:
                scale = val
        spans.append((name, amt_f, units, n_u, u_cap, sbox, is_full, is_unplaced))
    if blocked or not spans:
        return True
    if scale == 0.0:
        raise ZeroDivisionError("coupled_scale_underflow")
    if not isfinite(scale) or scale < 0.0:
        return True
    limit = 1.0
    if caps_map:
        for name, amt_f, _u, _nu, _uc, _sb, _if, _iu in spans:
            cap = caps_map.get(name)
            if cap is not None:
                demand = amt_f / scale
                c_lim = (max(0.0, float(cap)) / demand) if demand > 0.0 else 0.0
                if c_lim < limit:
                    limit = c_lim
        if limit <= 0.0:
            return True
    f_idx = len(flow_keys)
    flow_keys.append(key)
    flow_limits.append(limit)
    flow_rates.append(tuple((name, amt_f / scale) for name, amt_f, _u, _nu, _uc, _sb, _if, _iu in spans))
    s_flow, s_dem, s_rem, s_unp, s_w, s_ba = span_meta
    for _name, amt_f, units, n_u, _u_cap, sbox, is_full, is_unplaced in spans:
        demand = amt_f / scale
        weight = demand / n_u
        s_id = len(s_flow)
        s_flow.append(f_idx)
        s_dem.append(demand)
        s_rem.append(n_u)
        s_unp.append(is_unplaced)
        s_w.append(weight)
        s_ba.append(0.0)
        _push_slot_item(sbox, is_full, is_unplaced, units, (f_idx, weight, s_id))
    return True


def _collect_independent_flows(
    resources: _Resources, task: _ArbiterTask, key: int, res_info: dict[str, _ResourceInfo],
    flow_keys: list[int], flow_limits: list[float],
    flow_rates: list[tuple[tuple[str, float], ...]], span_meta: _SpanColumns,
) -> bool:
    res_get = res_info.get
    ulp = math.ulp
    remaining = task.remaining
    placement = task.placement
    caps_map = task.caps
    s_flow, s_dem, s_rem, s_unp, s_w, s_ba = span_meta
    for name, amount in remaining.items():
        if amount <= 0.0:
            continue
        info = res_get(name)
        if info is None:
            res = resources[name]
            if res.policy == "fifo":
                return False
            cnt = max(1, int(res.units))
            u_cap = float(res.rate) / cnt
            sat_tol = _SAT_ULPS * ulp(u_cap)
            bind_thresh = u_cap - _SAT_ULPS * 2.0 * ulp(u_cap)
            full_u = _full_units(cnt)
            info = res_info[name] = (u_cap, cnt, sat_tol, bind_thresh, _ResourceSlots(), full_u)
        u_cap, cnt, _sat_tol, _bind_thresh, sbox, full_u = info
        if u_cap <= 0.0:
            continue
        decl = placement.get(name) if placement else None
        if decl is None:
            units, n_u, is_full, is_unplaced = full_u, cnt, True, cnt > 1
        else:
            units = (decl if (decl and decl[0] >= 0 and decl[-1] < cnt
                              and (len(decl) <= 2 or all(0 <= u < cnt for u in decl)))
                     else tuple(u for u in decl if 0 <= u < cnt))
            n_u = len(units)
            if not n_u:
                continue
            is_full = units == full_u
            is_unplaced = False
        demand = u_cap * n_u
        if demand <= 0.0:
            continue
        limit = 1.0
        if caps_map:
            cap = caps_map.get(name)
            if cap is not None:
                c_lim = max(0.0, float(cap)) / demand
                if c_lim < limit:
                    limit = c_lim
            if limit <= 0.0:
                continue
        f_idx = len(flow_keys)
        flow_keys.append(key)
        flow_limits.append(limit)
        flow_rates.append(((name, demand),))
        weight = demand / n_u
        s_id = len(s_flow)
        s_flow.append(f_idx)
        s_dem.append(demand)
        s_rem.append(n_u)
        s_unp.append(is_unplaced)
        s_w.append(weight)
        s_ba.append(0.0)
        _push_slot_item(sbox, is_full, is_unplaced, units, (f_idx, weight, s_id))
    return True


def _fold_private_slot(
    private_slots: list[_PrivateSlot], flow_limits: list[float],
    name: str, u: int, u_cap: float, item: _Term,
) -> None:
    f_idx, w, _sid = item
    private_slots.append((name, u, u_cap, f_idx, w))
    if w > 0.0:
        b = u_cap / w
        if b < flow_limits[f_idx]:
            flow_limits[f_idx] = b
        while flow_limits[f_idx] > 0.0 and flow_limits[f_idx] * w > u_cap:
            flow_limits[f_idx] = math.nextafter(flow_limits[f_idx], 0.0)


def _partition_capacity_slots(
    res_info: dict[str, _ResourceInfo], flow_limits: list[float], s_unp: list[bool],
) -> tuple[list[_PrivateSlot], list[_SharedUnit]]:
    shared_units: list[_SharedUnit] = []
    su_append = shared_units.append
    private_checks: list[_PrivateSlot] = []
    for name, (u_cap, cnt, sat_tol, bind_thresh, slots, full_u) in res_info.items():
        fslot = (slots.full.value if slots.full.present else None)
        umap = slots.units
        if not umap:
            if isinstance(fslot, tuple):
                s_unp[fslot[2]] = False
                _fold_private_slot(private_checks, flow_limits, name, 0, u_cap, fslot)
            elif fslot is not None:
                # Identical full-resource contenders saturate together.
                for _f_idx, _w, s_id in fslot:
                    s_unp[s_id] = False
                su_append((name, 0, u_cap, sat_tol, bind_thresh, fslot, False))
            continue
        if fslot is None:
            for unit in (sorted(umap) if len(umap) > 1 else umap):
                current = umap[unit]
                if isinstance(current, tuple):
                    _fold_private_slot(private_checks, flow_limits, name, unit, u_cap, current)
                else:
                    su_append((name, unit, u_cap, sat_tol, bind_thresh, current, False))
            continue
        f_part: Sequence[_Term] = (fslot,) if isinstance(fslot, tuple) else fslot
        if slots.has_unplaced and cnt > 1:
            for unit in range(cnt):
                placed = umap.get(unit)
                if placed is None:
                    terms = list(f_part)
                else:
                    unit_part: Sequence[_Term] = (placed,) if isinstance(placed, tuple) else placed
                    terms = sorted([*f_part, *unit_part])
                su_append((name, unit, u_cap, sat_tol, bind_thresh, terms, True))
            continue
        if len(umap) < cnt:
            unit = next(unit for unit in full_u if unit not in umap)
            if isinstance(fslot, tuple):
                _fold_private_slot(private_checks, flow_limits, name, unit, u_cap, fslot)
            else:
                su_append((name, unit, u_cap, sat_tol, bind_thresh, fslot, False))
        for unit in (sorted(umap) if len(umap) > 1 else umap):
            current = umap[unit]
            if isinstance(fslot, tuple) and isinstance(current, tuple):
                terms = [fslot, current] if fslot[0] <= current[0] else [current, fslot]
            else:
                current_terms: Sequence[_Term] = (current,) if isinstance(current, tuple) else current
                terms = sorted([*f_part, *current_terms])
            su_append((name, unit, u_cap, sat_tol, bind_thresh, terms, False))
    return private_checks, shared_units


def _binding_capacity_slots(
    shared_units: list[_SharedUnit], flow_limits: list[float],
) -> tuple[list[_BindingUnit], list[int]]:
    fsum = math.fsum
    binding_units: list[_BindingUnit] = []
    shared_to_bind: list[int] = [-1] * len(shared_units)
    seen_binding: dict[tuple[float, tuple[tuple[int, float], ...]], int] = {}
    for idx, (_name, _u, cap, sat_tol, bind_thresh, terms, force_bind) in enumerate(shared_units):
        if force_bind:
            shared_to_bind[idx] = len(binding_units)
            binding_units.append((cap, sat_tol, terms, True))
            continue
        n_t = len(terms)
        max_tot = (
            terms[0][1] * flow_limits[terms[0][0]] if n_t == 1
            else (terms[0][1] * flow_limits[terms[0][0]] + terms[1][1] * flow_limits[terms[1][0]]) if n_t == 2
            else fsum([flow_limits[f_idx] * w for f_idx, w, _sid in terms])
        )
        if max_tot > bind_thresh:
            key_u = (cap, tuple((f_idx, w) for f_idx, w, _sid in terms))
            hit = seen_binding.get(key_u)
            if hit is None:
                hit = len(binding_units)
                seen_binding[key_u] = hit
                binding_units.append((cap, sat_tol, terms, False))
            shared_to_bind[idx] = hit
    return binding_units, shared_to_bind


def _isolated_slot_delta(
    cap: float, sat_tol: float, terms: list[_Term], flow_limits: list[float],
) -> Slot[float]:
    """Solve a slot whose flows have no other binding capacity slots."""
    nextafter = math.nextafter
    fsum = math.fsum
    ulp = math.ulp
    n_t = len(terms)
    slope = (
        terms[0][1] if n_t == 1
        else (terms[0][1] + terms[1][1]) if n_t == 2
        else fsum([w for _f, w, _sid in terms])
    )
    denom = slope if n_t == 1 else nextafter(slope, math.inf)
    delta = cap / denom
    if not all(delta <= flow_limits[f_idx] for f_idx, _w, _sid in terms):
        return EMPTY_SLOT
    for attempt in range(_MAX_ATTEMPTS):
        if delta <= 0.0:
            break
        tot = (
            (delta * terms[0][1]) if n_t == 1
            else (delta * terms[0][1] + delta * terms[1][1]) if n_t == 2
            else fsum([delta * w for _f, w, _sid in terms])
        )
        if tot <= cap:
            res_v = cap - tot
            tol = (sat_tol if 0.0 <= res_v <= cap
                   else _SAT_ULPS * ulp(max(abs(cap), abs(res_v))))
            if res_v <= tol:
                return Slot.of(delta)
            break
        delta = nextafter(delta, 0.0) if attempt < _NEXTAFTER_STEPS else delta * _HALF_STEP
    return EMPTY_SLOT


def _solve_binding_slots(
    binding_units: list[_BindingUnit], flow_limits: list[float], span_meta: _SpanColumns,
) -> tuple[list[float], list[int], list[list[float]]]:
    n_flows = len(flow_limits)
    s_unp = span_meta[3]
    alphas = [0.0] * n_flows
    deg = [0] * n_flows
    for _cap, _sat_tol, terms, _fb in binding_units:
        for f_idx, _w, _sid in terms:
            deg[f_idx] += 1
    active_flags = [False] * n_flows
    for f_idx in range(n_flows):
        lim = flow_limits[f_idx]
        if deg[f_idx] == 0:
            alphas[f_idx] = lim
        elif lim > 0.0:
            active_flags[f_idx] = True
    rem_units: list[_RemainingUnit] = []
    bind_to_rem: list[int] = [-1] * len(binding_units)
    for b_idx, (cap, sat_tol, terms, force_bind) in enumerate(binding_units):
        if not force_bind and all(
            deg[f_idx] == 1 and active_flags[f_idx] and not s_unp[s_id]
            for f_idx, _w, s_id in terms
        ):
            delta = _isolated_slot_delta(cap, sat_tol, terms, flow_limits)
            if delta.present:
                for f_idx, _w, _sid in terms:
                    alphas[f_idx] = delta.value
                    active_flags[f_idx] = False
                continue
        bind_to_rem[b_idx] = len(rem_units)
        rem_units.append((cap, sat_tol, terms))
    committed = (
        _fill_shared_slots(rem_units, flow_limits, alphas, active_flags, span_meta)
        if rem_units else []
    )
    return alphas, bind_to_rem, committed


def _slot_term_val(f_idx: int, s_id: int, alpha_next: float, base_c: float, s_w: list[float], s_ba: list[float]) -> float:
    ba = s_ba[s_id]
    w = s_w[s_id]
    return (base_c + (alpha_next - ba) * w) if ba else (alpha_next * w)


def _fit_shared_step(
    delta: float, act_indices: list[int], open_shared: list[int], rem_units: list[_RemainingUnit],
    base_comm: list[list[float]], committed: list[list[float]], alphas: list[float],
    flow_limits: list[float], active_flags: list[bool], s_w: list[float], s_ba: list[float],
) -> tuple[float, list[tuple[int, float]], set[int]]:
    nextafter = math.nextafter
    fsum = math.fsum
    blocking: set[int] = set()
    for attempt in range(_MAX_ATTEMPTS):
        if delta <= 0.0:
            return 0.0, [], blocking
        c_sub: list[tuple[int, float]] = []
        failed: set[int] = set()
        cap_fail = any(alphas[f_idx] + delta > flow_limits[f_idx] for f_idx in act_indices)
        if not cap_fail:
            for s_idx in open_shared:
                cap, _sat_tol, terms = rem_units[s_idx]
                comm_s = committed[s_idx]
                bcomm_s = base_comm[s_idx]
                vals = [
                    (_slot_term_val(f_idx, s_id, alphas[f_idx] + delta, bcomm_s[j], s_w, s_ba)
                     if active_flags[f_idx] else comm_s[j])
                    for j, (f_idx, _w, s_id) in enumerate(terms)
                ]
                tot = vals[0] if len(vals) == 1 else (vals[0] + vals[1] if len(vals) == 2 else fsum(vals))
                if tot > cap:
                    failed.add(s_idx)
                else:
                    c_sub.append((s_idx, tot))
        if not cap_fail and not failed:
            return delta, c_sub, blocking
        if failed:
            blocking = failed
        delta = nextafter(delta, 0.0) if attempt < _NEXTAFTER_STEPS else delta * _HALF_STEP
    return 0.0, [], blocking


def _retire_shared_units(
    open_shared: list[int], rem_units: list[_RemainingUnit], totals: list[float], blocking: set[int],
    alphas: list[float], flow_limits: list[float], active_flags: list[bool],
    base_comm: list[list[float]], committed: list[list[float]], span_meta: _SpanColumns,
) -> tuple[list[int], bool]:
    """Freeze pinned flows and redistribute unplaced spans on saturated slots."""
    ulp = math.ulp
    s_flow, s_dem, s_rem, s_unp, s_w, s_ba = span_meta
    next_open: list[int] = []
    redist: set[int] = set()
    froze_any = False
    for s_idx in open_shared:
        cap, sat_tol, terms = rem_units[s_idx]
        res_v = cap - totals[s_idx]
        tol = sat_tol if 0.0 <= res_v <= cap else _SAT_ULPS * ulp(max(abs(cap), abs(res_v)))
        has_uncapped = any(
            active_flags[f_idx]
            and alphas[f_idx] < flow_limits[f_idx] - _CAP_ULPS * ulp(
                max(abs(flow_limits[f_idx]), abs(alphas[f_idx])))
            for f_idx, _w, _sid in terms
        )
        unit_bound = res_v <= 0.0 or ((s_idx in blocking or has_uncapped) and res_v <= tol)
        if not unit_bound:
            next_open.append(s_idx)
            continue
        for f_idx, _w, s_id in terms:
            if not active_flags[f_idx]:
                continue
            froze_any = True
            if not s_unp[s_id]:
                active_flags[f_idx] = False
                continue
            s_rem[s_id] -= 1
            if s_rem[s_id] <= 0:
                active_flags[f_idx] = False
            else:
                redist.add(s_id)
    if redist:
        for os_idx in next_open:
            comm_s = committed[os_idx]
            bcomm_s = base_comm[os_idx]
            for j, (_f_idx, _w, s_id) in enumerate(rem_units[os_idx][2]):
                if s_id in redist:
                    bcomm_s[j] = comm_s[j]
        for s_id in redist:
            f_idx = s_flow[s_id]
            if active_flags[f_idx]:
                s_ba[s_id] = alphas[f_idx]
                s_w[s_id] = s_dem[s_id] / s_rem[s_id]
    return next_open, froze_any


def _fill_shared_slots(
    rem_units: list[_RemainingUnit], flow_limits: list[float], alphas: list[float],
    active_flags: list[bool], span_meta: _SpanColumns,
) -> list[list[float]]:
    nextafter = math.nextafter
    fsum = math.fsum
    ulp = math.ulp
    inf = math.inf
    isfinite = math.isfinite
    s_w, s_ba = span_meta[4], span_meta[5]
    n_rem = len(rem_units)
    act_indices = [i for i, ok in enumerate(active_flags) if ok]
    base_comm = [[0.0] * len(rem_units[s_idx][2]) for s_idx in range(n_rem)]
    committed = [[0.0] * len(rem_units[s_idx][2]) for s_idx in range(n_rem)]
    totals = [0.0] * n_rem
    open_shared = list(range(n_rem))
    while act_indices and open_shared:
        bound_limit = inf
        still_open: list[int] = []
        for s_idx in open_shared:
            cap, _sat_tol, terms = rem_units[s_idx]
            weights = [s_w[s_id] for f_idx, _w, s_id in terms if active_flags[f_idx]]
            if not weights:
                continue
            still_open.append(s_idx)
            cnt_w = len(weights)
            slope = weights[0] if cnt_w == 1 else (weights[0] + weights[1] if cnt_w == 2 else fsum(weights))
            if slope > 0.0:
                denom = slope if cnt_w == 1 else nextafter(slope, inf)
                b = (cap - totals[s_idx]) / denom
                if b < bound_limit:
                    bound_limit = b
        open_shared = still_open
        if not open_shared:
            for f_idx in act_indices:
                alphas[f_idx] = flow_limits[f_idx]
            break
        headroom = min(flow_limits[f_idx] - alphas[f_idx] for f_idx in act_indices)
        raw_delta = bound_limit if bound_limit < headroom else headroom
        if not isfinite(raw_delta) or raw_delta < 0.0:
            break
        delta, cand_sub, blocking = _fit_shared_step(
            raw_delta, act_indices, open_shared, rem_units, base_comm, committed,
            alphas, flow_limits, active_flags, s_w, s_ba,
        )
        advanced = False
        if delta > 0.0:
            for f_idx in act_indices:
                lim_f = flow_limits[f_idx]
                raw_f = alphas[f_idx] + delta
                val = lim_f if raw_f > lim_f else raw_f
                if val != alphas[f_idx]:
                    advanced = True
                alphas[f_idx] = val
            for s_idx in open_shared:
                comm_s = committed[s_idx]
                bcomm_s = base_comm[s_idx]
                for j, (f_idx, _w, s_id) in enumerate(rem_units[s_idx][2]):
                    if active_flags[f_idx]:
                        comm_s[j] = _slot_term_val(f_idx, s_id, alphas[f_idx], bcomm_s[j], s_w, s_ba)
            for s_idx, tot in cand_sub:
                totals[s_idx] = tot
        open_shared, froze_any = _retire_shared_units(
            open_shared, rem_units, totals, blocking,
            alphas, flow_limits, active_flags, base_comm, committed, span_meta,
        )
        no_step = not advanced
        next_act: list[int] = []
        for f_idx in act_indices:
            if not active_flags[f_idx]:
                continue
            lim = flow_limits[f_idx]
            al = alphas[f_idx]
            cap_tol = _CAP_ULPS * ulp(max(abs(lim), abs(al)))
            if al >= lim - cap_tol or (no_step and (lim - al) <= headroom + cap_tol):
                active_flags[f_idx] = False
                froze_any = True
            else:
                next_act.append(f_idx)
        if not froze_any:
            break
        act_indices = next_act
    return committed


def fast_single_tier_coupled_py(resources: _Resources, tasks: _Tasks, active: Set[int]) -> Slot[dict[str, dict[int, float]]]:
    """Pure-Python reference for single-priority non-FIFO coupled tiers."""
    collected = _collect_single_tier(tasks, active)
    if not collected.present:
        return EMPTY_SLOT
    tier = collected.value
    if not tier:
        return Slot.of({})

    res_info: dict[str, _ResourceInfo] = {}
    flow_keys: list[int] = []
    flow_limits: list[float] = []
    flow_rates: list[tuple[tuple[str, float], ...]] = []
    span_meta: _SpanColumns = ([], [], [], [], [], [])
    for key in tier:
        task = tasks[key]
        collect = _collect_coupled_flow if task.coupled else _collect_independent_flows
        if not collect(resources, task, key, res_info, flow_keys, flow_limits, flow_rates, span_meta):
            return EMPTY_SLOT

    if not flow_keys:
        return Slot.of({})

    private_checks, shared_units = _partition_capacity_slots(res_info, flow_limits, span_meta[3])
    binding_units, shared_to_bind = _binding_capacity_slots(shared_units, flow_limits)
    if binding_units:
        alphas, bind_to_rem, committed = _solve_binding_slots(binding_units, flow_limits, span_meta)
    else:
        alphas, bind_to_rem, committed = flow_limits, [], []

    fsum = math.fsum
    for name, u, cap, f_idx, w in private_checks:
        if alphas[f_idx] * w > cap:
            raise AssertionError(f"unit_service_overallocated:{name}:{u}")
    for s_idx, (name, u, cap, _sat_tol, _bind_thresh, terms, fb) in enumerate(shared_units):
        b_idx = shared_to_bind[s_idx]
        r_idx = bind_to_rem[b_idx] if b_idx >= 0 else -1
        if fb and r_idx >= 0:
            vals = committed[r_idx]
            n_t = len(vals)
            tot_u = vals[0] if n_t == 1 else (vals[0] + vals[1] if n_t == 2 else fsum(vals))
        else:
            n_t = len(terms)
            tot_u = (
                alphas[terms[0][0]] * terms[0][1] if n_t == 1
                else (alphas[terms[0][0]] * terms[0][1] + alphas[terms[1][0]] * terms[1][1]) if n_t == 2
                else fsum([alphas[f_idx] * w for f_idx, w, _sid in terms])
            )
        if tot_u > cap:
            raise AssertionError(f"unit_service_overallocated:{name}:{u}")

    result: dict[str, dict[int, float]] = {}
    for f_idx, alpha in enumerate(alphas):
        if alpha <= 0.0:
            continue
        key = flow_keys[f_idx]
        for name, demand in flow_rates[f_idx]:
            rate = alpha * demand
            if rate <= 0.0:
                continue
            target = result.get(name)
            if target is None:
                result[name] = {key: rate}
            else:
                target[key] = target.get(key, 0.0) + rate
    return Slot.of(result)
