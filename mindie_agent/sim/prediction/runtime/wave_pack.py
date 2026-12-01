# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Flatten periodic stages into the C11 wave ABI and retain their backing arrays."""

from __future__ import annotations

import ctypes
import hashlib
import math
from typing import TYPE_CHECKING, Any

from .accel_terms import WAVE_DEFAULT_MAX_STEPS, MsimWavePlan, PackedWavePlan

if TYPE_CHECKING:
    from ..program.stages import Stage


def _pack_wave_stage_tuple(
    stages: tuple[Stage, ...],
    rep_owned: dict[str, tuple[int, ...]] | None,
    rep_core: int,
    res_index: dict[str, int],
    hbm_aliases: Any,
    resources: Any,
    max_units: int,
    placed_res: set[int],
    name_ids: dict[str, int],
    ctr_ids: dict[str, int],
    arrays: dict[str, list[Any]],
) -> tuple[int, int] | None:
    """Append one phase or drain stage tuple into flat native wave arrays."""
    st_off = len(arrays["phase_stages"])
    local_pos: dict[str, int] = {}
    for pos, st in enumerate(stages):
        if (
            st.program is not None
            or st.fragment is not None
            or st.latency_from_first_service
            or st.priority != 0
            or st.previous_lags
            or not math.isfinite(st.latency)
            or st.latency < 0.0
        ):
            return None
        nid = name_ids.setdefault(st.name, len(name_ids))
        local_pos[st.name] = pos
        lnk_off = len(arrays["lnk_res"])
        for rname, raw_amt in st.work.items():
            amt = float(raw_amt)
            if amt == 0.0:
                continue
            if not math.isfinite(amt) or amt < 0.0 or rname not in res_index or rname in hbm_aliases:
                return None
            res_obj = resources[rname]
            if res_obj.policy == "fifo" or res_obj.units < 1 or res_obj.units > max_units:
                return None
            cap = float(st.caps.get(rname, math.inf))
            if math.isnan(cap) or cap <= 0.0:
                return None
            r_idx = res_index[rname]
            is_placed = bool(st.placement and rname in st.placement)
            if is_placed:
                expected = rep_owned.get(rname) if rep_owned is not None else (rep_core,)
                if expected is None or tuple(expected) != tuple(st.placement[rname]):
                    return None
                placed_res.add(r_idx)
            arrays["lnk_res"].append(r_idx)
            arrays["lnk_work"].append(amt)
            arrays["lnk_cap"].append(cap)
            arrays["lnk_placed"].append(1 if is_placed else 0)
        lnk_len = len(arrays["lnk_res"]) - lnk_off
        aft_off = len(arrays["after_local"])
        for dep in st.after:
            dep_idx = local_pos.get(dep)
            if dep_idx is None or dep_idx >= pos:
                return None
            arrays["after_local"].append(dep_idx)
        aft_len = len(arrays["after_local"]) - aft_off
        prv_off = len(arrays["prev_name_id"])
        for dep in st.previous:
            arrays["prev_name_id"].append(name_ids.setdefault(dep, len(name_ids)))
        prv_len = len(arrays["prev_name_id"]) - prv_off
        dlv_off = len(arrays["deliv_ctr"])
        if st.deliveries:
            totals: dict[str, float] = {}
            for ctr_name, raw_d in st.deliveries:
                damt = float(raw_d)
                if damt > 0.0:
                    totals[ctr_name] = totals.get(ctr_name, 0.0) + damt
            for ctr_name, damt in totals.items():
                if not math.isfinite(damt):
                    return None
                cid = ctr_ids.setdefault(ctr_name, len(ctr_ids))
                arrays["deliv_ctr"].append(cid)
                arrays["deliv_amt"].append(damt)
        dlv_len = len(arrays["deliv_ctr"]) - dlv_off
        sid = len(arrays["st_name_id"])
        arrays["st_name_id"].append(nid)
        arrays["st_coupled"].append(1 if st.coupled else 0)
        arrays["st_latency"].append(float(st.latency))
        arrays["st_link_off"].append(lnk_off)
        arrays["st_link_len"].append(lnk_len)
        arrays["st_after_off"].append(aft_off)
        arrays["st_after_len"].append(aft_len)
        arrays["st_prev_off"].append(prv_off)
        arrays["st_prev_len"].append(prv_len)
        arrays["st_deliv_off"].append(dlv_off)
        arrays["st_deliv_len"].append(dlv_len)
        arrays["phase_stages"].append(sid)
    return st_off, len(arrays["phase_stages"]) - st_off


def _make_ctypes_array(ctype: Any, values: list[Any]) -> tuple[Any, Any]:
    if not values:
        return None, ctypes.POINTER(ctype)()
    arr = (ctype * len(values))(*values)
    return arr, arr


def _build_packed_wave_plan_struct(
    n_cores: int,
    n_waves: int,
    n_wsigs: int,
    n_name_ids: int,
    res_names: tuple[str, ...],
    counter_names: tuple[str, ...],
    all_cores: tuple[int, ...],
    wave_wsig: list[int],
    core_res_off: list[int],
    core_res_units: list[int],
    arrays: dict[str, list[Any]],
    *,
    slots_depth: int = 2,
    res_units: tuple[int, ...] = (),
    res_policies: tuple[str, ...] = (),
    hbm_bus_aliases: tuple[tuple[str, Any], ...] = (),
) -> PackedWavePlan:
    """Pack flat Python wave-plan arrays into an immutable ``PackedWavePlan``."""
    c_i32, c_u8, c_dbl = ctypes.c_int32, ctypes.c_uint8, ctypes.c_double
    field_specs = (
        ("wave_wsig", c_i32, wave_wsig),
        ("core_res_off", c_i32, core_res_off),
        ("core_res_units", c_i32, core_res_units),
        ("wsig_prun_off", c_i32, arrays["wsig_prun_off"]),
        ("wsig_prun_len", c_i32, arrays["wsig_prun_len"]),
        ("wsig_drain_phase", c_i32, arrays["wsig_drain_phase"]),
        ("prun_phase", c_i32, arrays["prun_phase"]),
        ("prun_count", c_i32, arrays["prun_count"]),
        ("phase_stage_off", c_i32, arrays["phase_stage_off"]),
        ("phase_stage_len", c_i32, arrays["phase_stage_len"]),
        ("phase_stages", c_i32, arrays["phase_stages"]),
        ("st_name_id", c_i32, arrays["st_name_id"]),
        ("st_coupled", c_u8, arrays["st_coupled"]),
        ("st_latency", c_dbl, arrays["st_latency"]),
        ("st_link_off", c_i32, arrays["st_link_off"]),
        ("st_link_len", c_i32, arrays["st_link_len"]),
        ("st_after_off", c_i32, arrays["st_after_off"]),
        ("st_after_len", c_i32, arrays["st_after_len"]),
        ("st_prev_off", c_i32, arrays["st_prev_off"]),
        ("st_prev_len", c_i32, arrays["st_prev_len"]),
        ("st_deliv_off", c_i32, arrays["st_deliv_off"]),
        ("st_deliv_len", c_i32, arrays["st_deliv_len"]),
        ("lnk_res", c_i32, arrays["lnk_res"]),
        ("lnk_work", c_dbl, arrays["lnk_work"]),
        ("lnk_cap", c_dbl, arrays["lnk_cap"]),
        ("lnk_placed", c_u8, arrays["lnk_placed"]),
        ("after_local", c_i32, arrays["after_local"]),
        ("prev_name_id", c_i32, arrays["prev_name_id"]),
        ("deliv_ctr", c_i32, arrays["deliv_ctr"]),
        ("deliv_amt", c_dbl, arrays["deliv_amt"]),
    )
    bufs: list[Any] = []
    ptrs: dict[str, Any] = {}
    hasher = hashlib.sha256()
    hasher.update(
        f"{n_cores}:{n_waves}:{n_wsigs}:{n_name_ids}:{slots_depth}:".encode("ascii"),
    )
    hasher.update("\x00".join(res_names).encode("utf-8"))
    hasher.update(b"\x01")
    hasher.update("\x00".join(counter_names).encode("utf-8"))
    for fname, ctype, vals in field_specs:
        arr, ptr = _make_ctypes_array(ctype, vals)
        hasher.update(f":{len(vals)}:".encode("ascii"))
        if arr is not None:
            bufs.append(arr)
            hasher.update(memoryview(arr).cast("B"))
        ptrs[fname] = ptr
    plan_struct = MsimWavePlan(
        n_cores=n_cores,
        n_waves=n_waves,
        n_wsigs=n_wsigs,
        n_phases=len(arrays["phase_stage_off"]),
        n_stages=len(arrays["st_name_id"]),
        n_name_ids=n_name_ids,
        n_counters=len(counter_names),
        slots_depth=slots_depth,
        max_steps=WAVE_DEFAULT_MAX_STEPS,
        n_pruns=len(arrays["prun_phase"]),
        n_phase_stages=len(arrays["phase_stages"]),
        n_plinks=len(arrays["lnk_res"]),
        n_pafter=len(arrays["after_local"]),
        n_pprev=len(arrays["prev_name_id"]),
        n_pdelivs=len(arrays["deliv_ctr"]),
        n_core_units=len(core_res_units),
        **ptrs,
    )
    hasher.update(b"\x02")
    hasher.update(",".join(str(u) for u in res_units).encode("ascii"))
    hasher.update(b"\x03")
    hasher.update("\x00".join(res_policies).encode("utf-8"))
    hasher.update(b"\x04")
    hasher.update("\x00".join(f"{k}={v!r}" for k, v in hbm_bus_aliases).encode("utf-8"))
    return PackedWavePlan(
        struct=plan_struct,
        buffers=tuple(bufs),
        res_names=res_names,
        counter_names=counter_names,
        active_cores=all_cores,
        digest=hasher.digest(),
        res_units=res_units,
        res_policies=res_policies,
        hbm_bus_aliases=hbm_bus_aliases,
    )
