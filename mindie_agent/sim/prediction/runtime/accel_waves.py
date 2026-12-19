# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execute packed periodic waves with the native arena."""
from __future__ import annotations

import ctypes
import math
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from . import accel_loader
from .accel_abi import _OBS_TYPE, _WAVE_PLAN_TYPE, bind_terms_abi
from .accel_tables import Arena
from .accel_terms import (
    CAPTURE_MODES,
    WAVE_DEFAULT_MAX_STEPS,
    WAVE_MAX_RESOURCES,
    WAVE_MAX_UNITS,
    PackedWavePlan,
    _captures_obs_batch,
    _publish_observations,
    _WaveResult,
)

if TYPE_CHECKING:
    from _ctypes import CFuncPtr

    from .accel_bridge import NativeBackend
    from .engine import Engine


WAVE_IO_CELLS = 5
WAVE_COUNTER_CELLS = 4
WAVE_STATUS_CELLS = 8
WAVE_RES_POLICY_SHARE = 0
WAVE_RES_POLICY_FIFO = 1
def run_native_periodic_waves(
    engine: Engine,
    packed: PackedWavePlan,
    *,
    max_steps: int = WAVE_DEFAULT_MAX_STEPS,
    break_t: float = math.inf,
) -> Slot[_WaveResult]:
    """Execute a static multi-wave CATLASS schedule bit-identically in C11."""
    backend = engine._accel.value if engine._accel.present else None
    if backend is None or not math.isfinite(engine.now):
        return EMPTY_SLOT
    with backend._lock:
        if not engine._accel.present or engine._accel.value is not backend or backend.closed:
            return EMPTY_SLOT
        library = backend.library
        if not library.present:
            # A packed wave may be the first native work in a cold Python API run.
            if packed.struct.n_waves * len(packed.active_cores) >= backend.min_tasks:
                if not backend.ensure_library():
                    return EMPTY_SLOT
                library = backend.library
            else:
                entry = accel_loader.load_prebuilt_accel()
                if not entry.present:
                    return EMPTY_SLOT
                library = Slot.of(entry.value[1])
        if not backend.wave_arena.present:
            backend.wave_arena = Slot.of(Arena(library.value))
        return _run_native_periodic_waves(engine, packed, backend, max_steps, break_t)


def _run_native_periodic_waves(
    engine: Engine, packed: PackedWavePlan, backend: NativeBackend, max_steps: int, break_t: float,
) -> Slot[_WaveResult]:
    arena = backend.wave_arena.value
    lib = bind_terms_abi(arena.library)
    ctx = arena.ctx
    res_names = packed.res_names
    nres = len(res_names)
    engine_resources = engine.resources
    if nres < 1 or nres > WAVE_MAX_RESOURCES or any(rname not in engine_resources for rname in res_names):
        return EMPTY_SLOT
    hbm_aliases = engine._hbm_bus_aliases
    engine_alias_sig = tuple(sorted((str(k), v) for k, v in hbm_aliases.items()))
    if packed.hbm_bus_aliases != engine_alias_sig:
        return EMPTY_SLOT
    if packed.res_units and len(packed.res_units) != nres:
        return EMPTY_SLOT
    if packed.res_policies and len(packed.res_policies) != nres:
        return EMPTY_SLOT
    rates_list: list[float] = []
    units_list: list[int] = []
    pol_list: list[int] = []
    busy_list: list[float] = []
    serv_list: list[float] = []
    for idx, rname in enumerate(res_names):
        res_obj = engine.resources[rname]
        rate = float(res_obj.rate)
        units = int(res_obj.units)
        if not math.isfinite(rate) or rate <= 0.0 or units < 1 or units > WAVE_MAX_UNITS:
            return EMPTY_SLOT
        if packed.res_units and units != packed.res_units[idx]:
            return EMPTY_SLOT
        if packed.res_policies and str(res_obj.policy) != packed.res_policies[idx]:
            return EMPTY_SLOT
        rates_list.append(rate)
        units_list.append(units)
        pol_list.append(WAVE_RES_POLICY_FIFO if res_obj.policy == "fifo" else WAVE_RES_POLICY_SHARE)
        busy_val = float(engine.busy_ms.get(rname, 0.0))
        serv_val = float(engine.serviced.get(rname, 0.0))
        if not math.isfinite(busy_val) or not math.isfinite(serv_val):
            return EMPTY_SLOT
        busy_list.append(busy_val)
        serv_list.append(serv_val)
    reset: CFuncPtr = lib.msim_ctx_reset
    config: CFuncPtr = lib.msim_ctx_config
    seed: CFuncPtr = lib.msim_ctx_seed
    run_periodic_waves: CFuncPtr = lib.msim_ctx_run_periodic_waves
    counters: CFuncPtr = lib.msim_ctx_counters
    now_f = float(engine.now)
    break_f = float(break_t)
    deliv_in_list = [float(engine.delivered.get(k, 0.0)) for k in packed.counter_names]
    start_seq = int(engine._sequence)
    rates_arr = (ctypes.c_double * nres)(*rates_list)
    units_arr = (ctypes.c_int32 * nres)(*units_list)
    pol_arr = (ctypes.c_int32 * nres)(*pol_list)
    st_buf = (ctypes.c_int32 * WAVE_STATUS_CELLS)()
    reset_rc: int = reset(ctx)
    if reset_rc != 0:
        return EMPTY_SLOT
    config_rc: int = config(ctx, rates_arr, units_arr, pol_arr, nres, st_buf, WAVE_STATUS_CELLS)
    if config_rc != 0:
        return EMPTY_SLOT
    busy_in = (ctypes.c_double * nres)(*busy_list)
    serv_in = (ctypes.c_double * nres)(*serv_list)
    seed_rc: int = seed(ctx, busy_in, serv_in, nres)
    if seed_rc != 0:
        reset(ctx)
        return EMPTY_SLOT
    io_buf = (ctypes.c_double * WAVE_IO_CELLS)(now_f, math.inf, 0.0, 0.0, break_f)
    ctr_buf = (ctypes.c_uint64 * WAVE_COUNTER_CELLS)(start_seq, 0, 0, 0)
    n_ctrs = len(packed.counter_names)
    deliv_buf = (ctypes.c_double * n_ctrs)(*deliv_in_list) if n_ctrs > 0 else None
    plan_arg = packed.struct
    if max_steps != plan_arg.max_steps:
        plan_copy = _WAVE_PLAN_TYPE()
        ctypes.memmove(ctypes.byref(plan_copy), ctypes.byref(plan_arg), ctypes.sizeof(_WAVE_PLAN_TYPE))
        plan_copy.max_steps = int(max_steps)
        plan_arg = plan_copy
    observer = engine._wave_recorder
    captures_batch = observer.present and _captures_obs_batch(observer.value)
    if captures_batch and engine._wave_capture[0] != "off":
        mode, limit = engine._wave_capture
        limit = max(0, limit - backend.obs_emitted_count * ctypes.sizeof(_OBS_TYPE))
        cells = max(1, limit // ctypes.sizeof(_OBS_TYPE))
        arena.set_obs_buffer(Slot.of((_OBS_TYPE * cells)()), mode=CAPTURE_MODES[mode], byte_budget=limit)
    rc: int = run_periodic_waves(ctx, ctypes.byref(plan_arg), io_buf, ctr_buf, deliv_buf)
    if rc != 0:
        arena.reset()
        return EMPTY_SLOT
    busy_out = (ctypes.c_double * nres)()
    serv_out = (ctypes.c_double * nres)()
    c_rc: int = counters(ctx, busy_out, serv_out, nres)
    if c_rc == 0 and captures_batch and observer.present:
        count, overflow = _publish_observations(arena, observer.value, res_names)
        backend.obs_emitted_count += count
        backend.obs_overflow_count += overflow
    arena.reset()
    if c_rc != 0:
        return EMPTY_SLOT
    out_busy = [float(busy_out[i]) for i in range(nres)]
    out_serv = [float(serv_out[i]) for i in range(nres)]
    out_deliv = [float(deliv_buf[i]) for i in range(n_ctrs)] if deliv_buf is not None else []
    end_now = float(io_buf[0])
    first_svc = float(io_buf[2])
    last_svc = float(io_buf[3])
    steps_done = int(ctr_buf[1])
    comp_done = int(ctr_buf[2])
    end_seq = int(ctr_buf[0])
    svc_seen = bool(ctr_buf[3])
    return Slot.of((
        end_now, first_svc, last_svc, steps_done, comp_done,
        end_seq, svc_seen, out_busy, out_serv, out_deliv,
    ))
