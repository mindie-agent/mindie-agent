# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C11 bindings for prepared-row terms, 2-row HBM bus, and WaveRecorder obs buffer.

[Role] Expose typed ``ctypes`` bindings for ``_engine_accel_terms.h``
  (``msim_hbm_bus``, ``msim_access``, ``msim_term``, ``msim_delivery``,
  ``msim_progress``, ``msim_capacity_row``, ``msim_obs``, ``msim_slot_gen``,
  ``msim_dep``) and the zero-overhead ``ObsBridge`` connecting native C11 runs
  to ``WaveRecorder`` plus asymmetric-cohort hand-back detection.
[Invariants] Struct layouts match ``_engine_accel_terms.h`` and
  ``_engine_accel_core.h`` exactly. Caller-owned ``msim_obs`` arrays are never
  retained past detach, and ``has_asymmetric_cohort`` only triggers hand-back
  when a live peer actually breaks a cohort's per-member placement symmetry.
[Timeouts & Locks] Pure C-ABI calls with caller-bounded buffers; no threads or I/O.
[Side-Effect Policy] Mutates only caller-owned C11 contexts and attached
  ``WaveRecorder`` instances.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import math
import threading
from typing import Any
import weakref

from mindie_agent.sim.schema.common import ModelingError

DEFAULT_OBS_BUFFER_CAP = 4096
NS_PER_MS = 1_000_000.0
TERMS_ABI_VERSION = 4
TERMS_ABI_PROBE_CELLS = 16
WAVE_IO_CELLS = 5
WAVE_COUNTER_CELLS = 4
WAVE_STATUS_CELLS = 8
WAVE_DEFAULT_MAX_STEPS = 50_000_000
WAVE_MAX_RESOURCES = 65536
WAVE_MAX_UNITS = 128
WAVE_RES_POLICY_SHARE = 0
WAVE_RES_POLICY_FIFO = 1
WAVE_RUN_MEMO_MAX = 16
_PAD_BYTES_CAPACITY_ROW = 2
_WAVE_CTXS: weakref.WeakKeyDictionary[Any, tuple[Any, Any, Any]] = (
    weakref.WeakKeyDictionary()
)
_WAVE_RUN_MEMO: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_WAVE_RUN_MEMO_LOCK = threading.Lock()


class MsimHbmBus(ctypes.Structure):
    _fields_ = [
        ("die", ctypes.c_uint32),
        ("row_r", ctypes.c_uint32),
        ("row_w", ctypes.c_uint32),
        ("ctr_r", ctypes.c_uint32),
        ("ctr_w", ctypes.c_uint32),
        ("bw_r_bytes_per_ms", ctypes.c_double),
        ("bw_w_bytes_per_ms", ctypes.c_double),
        ("alpha_rw", ctypes.c_double),
    ]


class MsimAccess(ctypes.Structure):
    _fields_ = [
        ("logical_bytes", ctypes.c_uint64),
        ("aligned_bytes", ctypes.c_uint64),
        ("hit_bytes", ctypes.c_uint64),
        ("miss_bytes", ctypes.c_uint64),
        ("sector_bytes", ctypes.c_uint64),
        ("dram_service_bytes", ctypes.c_double),
        ("copy_pipe_row", ctypes.c_uint32),
        ("l2_row", ctypes.c_uint32),
        ("die", ctypes.c_uint16),
        ("direction", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
    ]


class MsimTerm(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_uint32),
        ("flow", ctypes.c_uint32),
        ("ms_per_z", ctypes.c_double),
    ]


class MsimDelivery(ctypes.Structure):
    _fields_ = [
        ("counter", ctypes.c_uint32),
        ("flow", ctypes.c_uint32),
        ("work_per_z", ctypes.c_double),
    ]


class MsimProgress(ctypes.Structure):
    _fields_ = [
        ("sequence", ctypes.c_uint64),
        ("priority", ctypes.c_int64),
        ("task", ctypes.c_uint32),
        ("placement_id", ctypes.c_uint32),
        ("member_map", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("z_left", ctypes.c_double),
        ("weight", ctypes.c_double),
        ("max_dz_ms", ctypes.c_double),
    ]


class MsimCapacityRow(ctypes.Structure):
    _fields_ = [
        ("row_id", ctypes.c_uint32),
        ("scope", ctypes.c_uint32),
        ("unit", ctypes.c_uint32),
        ("policy", ctypes.c_uint8),
        ("has_fifo_owner", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * _PAD_BYTES_CAPACITY_ROW),
        ("capacity", ctypes.c_double),
        ("fifo_owner_seq", ctypes.c_uint64),
    ]


class MsimObs(ctypes.Structure):
    _fields_ = [
        ("t_start_ns", ctypes.c_uint64),
        ("t_end_ns", ctypes.c_uint64),
        ("task_id", ctypes.c_uint64),
        ("pipe_id", ctypes.c_uint32),
        ("owner_id", ctypes.c_uint32),
        ("kind", ctypes.c_uint16),
        ("reason_code", ctypes.c_uint16),
        ("work_done", ctypes.c_double),
    ]


class MsimSlotGen(ctypes.Structure):
    _fields_ = [
        ("occurrence", ctypes.c_uint64),
        ("generation", ctypes.c_uint64),
        ("allocation_id", ctypes.c_uint64),
        ("die", ctypes.c_uint32),
        ("owner", ctypes.c_uint32),
        ("pool_id", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("producer_node", ctypes.c_uint32),
        ("publish_node", ctypes.c_uint32),
        ("last_use_node", ctypes.c_uint32),
        ("consumer_count", ctypes.c_uint32),
    ]


class MsimDep(ctypes.Structure):
    _fields_ = [
        ("src_node", ctypes.c_uint32),
        ("dst_node", ctypes.c_uint32),
        ("kind", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("pad", ctypes.c_uint32),
    ]


class MsimWavePlan(ctypes.Structure):
    _fields_ = [
        ("n_cores", ctypes.c_int32),
        ("n_waves", ctypes.c_int32),
        ("n_wsigs", ctypes.c_int32),
        ("n_phases", ctypes.c_int32),
        ("n_stages", ctypes.c_int32),
        ("n_name_ids", ctypes.c_int32),
        ("n_counters", ctypes.c_int32),
        ("slots_depth", ctypes.c_int32),
        ("max_steps", ctypes.c_int32),
        ("n_pruns", ctypes.c_int32),
        ("n_phase_stages", ctypes.c_int32),
        ("n_plinks", ctypes.c_int32),
        ("n_pafter", ctypes.c_int32),
        ("n_pprev", ctypes.c_int32),
        ("n_pdelivs", ctypes.c_int32),
        ("n_core_units", ctypes.c_int32),
        ("wave_wsig", ctypes.POINTER(ctypes.c_int32)),
        ("core_res_off", ctypes.POINTER(ctypes.c_int32)),
        ("core_res_units", ctypes.POINTER(ctypes.c_int32)),
        ("wsig_prun_off", ctypes.POINTER(ctypes.c_int32)),
        ("wsig_prun_len", ctypes.POINTER(ctypes.c_int32)),
        ("wsig_drain_phase", ctypes.POINTER(ctypes.c_int32)),
        ("prun_phase", ctypes.POINTER(ctypes.c_int32)),
        ("prun_count", ctypes.POINTER(ctypes.c_int32)),
        ("phase_stage_off", ctypes.POINTER(ctypes.c_int32)),
        ("phase_stage_len", ctypes.POINTER(ctypes.c_int32)),
        ("phase_stages", ctypes.POINTER(ctypes.c_int32)),
        ("st_name_id", ctypes.POINTER(ctypes.c_int32)),
        ("st_coupled", ctypes.POINTER(ctypes.c_uint8)),
        ("st_latency", ctypes.POINTER(ctypes.c_double)),
        ("st_link_off", ctypes.POINTER(ctypes.c_int32)),
        ("st_link_len", ctypes.POINTER(ctypes.c_int32)),
        ("st_after_off", ctypes.POINTER(ctypes.c_int32)),
        ("st_after_len", ctypes.POINTER(ctypes.c_int32)),
        ("st_prev_off", ctypes.POINTER(ctypes.c_int32)),
        ("st_prev_len", ctypes.POINTER(ctypes.c_int32)),
        ("st_deliv_off", ctypes.POINTER(ctypes.c_int32)),
        ("st_deliv_len", ctypes.POINTER(ctypes.c_int32)),
        ("lnk_res", ctypes.POINTER(ctypes.c_int32)),
        ("lnk_work", ctypes.POINTER(ctypes.c_double)),
        ("lnk_cap", ctypes.POINTER(ctypes.c_double)),
        ("lnk_placed", ctypes.POINTER(ctypes.c_uint8)),
        ("after_local", ctypes.POINTER(ctypes.c_int32)),
        ("prev_name_id", ctypes.POINTER(ctypes.c_int32)),
        ("deliv_ctr", ctypes.POINTER(ctypes.c_int32)),
        ("deliv_amt", ctypes.POINTER(ctypes.c_double)),
    ]


@dataclass(frozen=True, slots=True)
class PackedWavePlan:
    """Immutable C11 periodic wave plan with backing ctypes buffers retained."""

    struct: MsimWavePlan
    buffers: tuple[Any, ...]
    res_names: tuple[str, ...]
    counter_names: tuple[str, ...]
    active_cores: tuple[int, ...]
    digest: bytes = b""
    res_units: tuple[int, ...] = ()
    res_policies: tuple[str, ...] = ()
    hbm_bus_aliases: tuple[tuple[str, Any], ...] = ()


def expected_terms_abi_probe() -> tuple[int, ...]:
    """Return expected 16-cell ``msim_terms_abi_probe`` size/offset vector."""
    return (
        TERMS_ABI_VERSION,
        ctypes.sizeof(MsimHbmBus),
        int(MsimHbmBus.alpha_rw.offset),
        ctypes.sizeof(MsimAccess),
        int(MsimAccess.dram_service_bytes.offset),
        ctypes.sizeof(MsimTerm),
        ctypes.sizeof(MsimDelivery),
        ctypes.sizeof(MsimProgress),
        int(MsimProgress.max_dz_ms.offset),
        ctypes.sizeof(MsimCapacityRow),
        int(MsimCapacityRow.capacity.offset),
        ctypes.sizeof(MsimObs),
        int(MsimObs.work_done.offset),
        ctypes.sizeof(MsimSlotGen),
        int(MsimSlotGen.consumer_count.offset),
        ctypes.sizeof(MsimDep),
    )


def verify_terms_abi(library: Any) -> tuple[int, ...]:
    """Verify terms ABI version (>2) and all 16 struct sizes/offsets against C11."""
    ver = int(library.msim_terms_abi_version())
    if ver != TERMS_ABI_VERSION:
        raise ModelingError(f"terms_abi_version_mismatch:{ver}!={TERMS_ABI_VERSION}")
    buf = (ctypes.c_uint64 * TERMS_ABI_PROBE_CELLS)()
    rc = int(library.msim_terms_abi_probe(buf, TERMS_ABI_PROBE_CELLS))
    if rc != 0:
        raise ModelingError(f"terms_abi_probe_failed:{rc}")
    got = tuple(int(buf[i]) for i in range(TERMS_ABI_PROBE_CELLS))
    exp = expected_terms_abi_probe()
    if got != exp:
        raise ModelingError(f"terms_abi_layout_mismatch:{got}!={exp}")
    return got


def bind_terms_abi(library: Any) -> Any:
    """Bind ``_engine_accel_terms.h`` signatures and verify layout on a CDLL."""
    if getattr(library, "_msim_terms_bound", False):
        return library
    c_void = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_u8 = ctypes.c_uint8
    c_dbl = ctypes.c_double

    library.msim_ctx_create.argtypes = []
    library.msim_ctx_create.restype = c_void
    library.msim_ctx_free.argtypes = [c_void]
    library.msim_ctx_free.restype = None

    library.msim_terms_abi_version.argtypes = []
    library.msim_terms_abi_version.restype = c_u32
    library.msim_terms_abi_probe.argtypes = [ctypes.POINTER(c_u64), ctypes.c_size_t]
    library.msim_terms_abi_probe.restype = c_i32
    library.msim_validate_ring.argtypes = [
        ctypes.POINTER(MsimSlotGen), c_u32,
        ctypes.POINTER(MsimDep), c_u32, c_u32,
    ]
    library.msim_validate_ring.restype = c_i32

    library.msim_hbm_terms.argtypes = [
        ctypes.POINTER(MsimHbmBus), c_u8, c_dbl,
        ctypes.POINTER(c_dbl), ctypes.POINTER(c_dbl),
    ]
    library.msim_hbm_terms.restype = c_i32

    library.msim_validate_access.argtypes = [ctypes.POINTER(MsimAccess)]
    library.msim_validate_access.restype = c_i32

    library.msim_set_obs_buffer.argtypes = [c_void, ctypes.POINTER(MsimObs), c_u32]
    library.msim_set_obs_buffer.restype = c_i32

    library.msim_drain_obs.argtypes = [c_void, ctypes.POINTER(c_u32)]
    library.msim_drain_obs.restype = c_u32

    library.msim_config_rows.argtypes = [c_void, ctypes.POINTER(MsimCapacityRow), c_u32]
    library.msim_config_rows.restype = c_i32

    library.msim_prepare_terms.argtypes = [
        c_void,
        ctypes.POINTER(MsimProgress), c_u32,
        ctypes.POINTER(MsimTerm), c_u32,
        ctypes.POINTER(MsimDelivery), c_u32,
        c_u32,
    ]
    library.msim_prepare_terms.restype = c_i32

    library.msim_allocate_epoch.argtypes = [c_void, ctypes.POINTER(c_dbl), c_u32]
    library.msim_allocate_epoch.restype = c_i32

    library.msim_integrate_epoch.argtypes = [
        c_void, ctypes.POINTER(c_dbl), c_u32, c_dbl, ctypes.POINTER(c_dbl),
    ]
    library.msim_integrate_epoch.restype = c_i32

    library.msim_read_term_state.argtypes = [
        c_void, ctypes.POINTER(c_dbl), c_u32, ctypes.POINTER(c_dbl), c_u32,
    ]
    library.msim_read_term_state.restype = c_i32

    if hasattr(library, "msim_ctx_run_periodic_waves"):
        library.msim_ctx_run_periodic_waves.argtypes = [
            c_void, ctypes.POINTER(MsimWavePlan),
            ctypes.POINTER(c_dbl), ctypes.POINTER(c_u64), ctypes.POINTER(c_dbl),
        ]
        library.msim_ctx_run_periodic_waves.restype = c_i32

    verify_terms_abi(library)
    library._msim_terms_bound = True
    return library


def coupled_placement_proportional(engine: Any, task: Any) -> bool:
    """True when multi-unit resources on a coupled task have proportional widths."""
    if not (task.coupled and task.placement and len(task.remaining) > 1):
        return True
    partial_live = getattr(engine, "_partial_placed_live", None)
    first_u = first_tot = 0
    for name in task.remaining:
        res_obj = engine.resources[name]
        if res_obj.units <= 1:
            continue
        units = task.placement.get(name)
        if units is None and (not partial_live or name not in partial_live):
            continue
        u_len = res_obj.units if units is None else len(units)
        if first_tot == 0:
            first_u, first_tot = u_len, res_obj.units
        elif u_len * first_tot != first_u * res_obj.units:
            return False
    return True


def _symmetric_widened_sig(task: Any, rname: str, units: Any) -> tuple[Any, ...] | None:
    """Signature for an uncoupled widened cohort whose symmetric peers preserve per-member balance."""
    cohort = getattr(task, "cohort_size", 1)
    if task.coupled or cohort <= 1 or units is None:
        return None
    widened = getattr(task, "cohort_widened", ())
    if not widened or rname not in widened or len(units) % cohort != 0:
        return None
    members_raw = getattr(task, "cohort_members", ())
    if members_raw:
        for mr, mems in members_raw:
            if mr == rname:
                if len(mems) != cohort:
                    return None
                return (cohort, units, frozenset(mems))
    return (cohort, units, None)


def _peer_breaks_cohort(task: Any, peer: Any) -> bool:
    if not peer.remaining:
        return False
    if not task.coupled and task.cohort_size > 1:
        t_place = task.placement or {}
        p_place = peer.placement or {}
        for rname in task.remaining:
            if peer.remaining.get(rname, 0.0) <= 0.0:
                continue
            t_units = t_place.get(rname)
            p_units = p_place.get(rname)
            t_wsig = _symmetric_widened_sig(task, rname, t_units)
            if t_wsig is not None and _symmetric_widened_sig(peer, rname, p_units) == t_wsig:
                continue
            if t_units is None or p_units is None or not set(p_units).isdisjoint(t_units):
                return True
    if not task.cohort_members or not peer.placement:
        return False
    for rname, members in task.cohort_members:
        if rname not in task.remaining or peer.remaining.get(rname, 0.0) <= 0.0:
            continue
        peer_units = peer.placement.get(rname)
        if peer_units is None:
            continue
        peer_set = set(peer_units)
        if len({len(peer_set.intersection(m)) for m in members}) > 1:
            return True
    return False


def _has_other_unit_overlap(
    t_units: Any,
    t_wsig: Any,
    owner_task: Any,
    peer_map: Mapping[Any, tuple[int, Any]],
    disjoint_cache: dict[tuple[Any, Any], bool] | None = None,
) -> bool:
    t_set = None
    for (p_units, p_wsig), (cnt, single) in peer_map.items():
        if cnt == 1 and single is owner_task:
            continue
        if t_wsig is not None and p_wsig == t_wsig:
            continue
        if t_units is None or p_units is None:
            return True
        if disjoint_cache is not None:
            ck = (t_units, p_units)
            disj = disjoint_cache.get(ck)
            if disj is None:
                if t_set is None:
                    t_set = set(t_units)
                disj = t_set.isdisjoint(p_units)
                disjoint_cache[ck] = disj
            if not disj:
                return True
        else:
            if t_set is None:
                t_set = set(t_units)
            if not t_set.isdisjoint(p_units):
                return True
    return False


def _has_other_member_asymmetry(
    members: tuple[frozenset[int], ...],
    owner_task: Any,
    peer_map: Mapping[Any, tuple[int, Any]],
    asym_cache: dict[tuple[Any, Any], bool] | None = None,
) -> bool:
    for (p_units, _p_wsig), (cnt, single) in peer_map.items():
        if p_units is None or (cnt == 1 and single is owner_task):
            continue
        if asym_cache is not None:
            ck = (p_units, members)
            asym = asym_cache.get(ck)
            if asym is None:
                p_set = set(p_units)
                asym = len({len(p_set.intersection(m)) for m in members}) > 1
                asym_cache[ck] = asym
            if asym:
                return True
        else:
            p_set = set(p_units)
            if len({len(p_set.intersection(m)) for m in members}) > 1:
                return True
    return False


def _record_sig_count(bucket: dict[Any, tuple[int, Any]], sig: Any, task: Any) -> None:
    prev = bucket.get(sig)
    bucket[sig] = (1, task) if prev is None else (prev[0] + 1, None)


def _build_cohort_peer_index(tasks: Mapping[int, Any], cohort_seqs: Any = None):
    """Build deduplicated resource-indexed cohort and peer placement tables."""
    if cohort_seqs is None:
        cohorts = [t for t in tasks.values() if t.remaining and t.cohort_size > 1]
    else:
        cohorts = [
            t for seq in cohort_seqs
            if (t := tasks.get(seq)) is not None and t.remaining and t.cohort_size > 1
        ]
    if not cohorts:
        return None
    cohort_res: set[str] = set()
    uncoupled_by_res: dict[str, dict[Any, tuple[int, Any]]] = {}
    members_by_res: dict[str, dict[Any, tuple[int, Any]]] = {}
    for c in cohorts:
        cohort_res.update(c.remaining)
        if not c.coupled:
            c_place = c.placement or {}
            for rname in c.remaining:
                c_u = c_place.get(rname)
                _record_sig_count(
                    uncoupled_by_res.setdefault(rname, {}),
                    (c_u, _symmetric_widened_sig(c, rname, c_u)),
                    c,
                )
        if c.cohort_members:
            for rname, members in c.cohort_members:
                if rname in c.remaining:
                    _record_sig_count(members_by_res.setdefault(rname, {}), members, c)
    peer_units_by_res: dict[str, dict[Any, tuple[int, Any]]] = {}
    for task in tasks.values():
        rem = task.remaining
        if not rem:
            continue
        p_place = task.placement or {}
        for rname, amt in rem.items():
            if amt > 0.0 and rname in cohort_res:
                p_u = p_place.get(rname)
                _record_sig_count(
                    peer_units_by_res.setdefault(rname, {}),
                    (p_u, _symmetric_widened_sig(task, rname, p_u)),
                    task,
                )
    return cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res


def _peer_breaks_indexed_cohort(
    peer: Any,
    uncoupled_by_res: Mapping[str, Mapping[Any, tuple[int, Any]]],
    members_by_res: Mapping[str, Mapping[Any, tuple[int, Any]]],
    disjoint_cache: dict[tuple[Any, Any], bool] | None = None,
    asym_cache: dict[tuple[Any, Any], bool] | None = None,
) -> bool:
    rem = peer.remaining
    if not rem:
        return False
    p_place = peer.placement or {}
    for rname, amt in rem.items():
        if amt <= 0.0:
            continue
        p_units = p_place.get(rname)
        u_map = uncoupled_by_res.get(rname)
        if u_map and _has_other_unit_overlap(
            p_units, _symmetric_widened_sig(peer, rname, p_units), peer, u_map, disjoint_cache,
        ):
            return True
        m_map = members_by_res.get(rname)
        if m_map and p_units is not None:
            p_set = None
            for members, (cnt, single) in m_map.items():
                if cnt == 1 and single is peer:
                    continue
                if asym_cache is not None:
                    ck = (p_units, members)
                    asym = asym_cache.get(ck)
                    if asym is None:
                        if p_set is None:
                            p_set = set(p_units)
                        asym = len({len(p_set.intersection(m)) for m in members}) > 1
                        asym_cache[ck] = asym
                    if asym:
                        return True
                else:
                    if p_set is None:
                        p_set = set(p_units)
                    if len({len(p_set.intersection(m)) for m in members}) > 1:
                        return True
    return False


def _cohort_needs_split_indexed(
    cohort: Any,
    peer_units_by_res: Mapping[str, Mapping[Any, tuple[int, Any]]],
    fifo_names: Any,
    disjoint_cache: dict[tuple[Any, Any], bool] | None = None,
    asym_cache: dict[tuple[Any, Any], bool] | None = None,
) -> bool:
    if fifo_names and any(r in fifo_names for r in cohort.remaining):
        return True
    if not cohort.cohort_members and cohort.coupled:
        return False
    if not cohort.coupled and cohort.cohort_size > 1:
        c_place = cohort.placement or {}
        for rname in cohort.remaining:
            p_map = peer_units_by_res.get(rname)
            c_units = c_place.get(rname)
            if p_map and _has_other_unit_overlap(
                c_units, _symmetric_widened_sig(cohort, rname, c_units), cohort, p_map, disjoint_cache,
            ):
                return True
    if cohort.cohort_members:
        for rname, members in cohort.cohort_members:
            if rname not in cohort.remaining:
                continue
            p_map = peer_units_by_res.get(rname)
            if p_map and _has_other_member_asymmetry(members, cohort, p_map, asym_cache):
                return True
    return False


def has_asymmetric_cohort(engine: Any, cohort_seqs: Any = None) -> bool:
    """True when an active/ready cohort touches FIFO or has symmetry broken now."""
    now = engine.now
    tasks = engine._tasks
    if cohort_seqs is None:
        active_cohorts = [
            t for t in tasks.values()
            if t.cohort_size > 1 and t.remaining
            and (t.start is not None or (t.waiting == 0 and t.release <= now))
        ]
    else:
        active_cohorts = [
            t for seq in cohort_seqs
            if (t := tasks.get(seq)) is not None and t.remaining
            and (t.start is not None or (t.waiting == 0 and t.release <= now))
        ]
    if not active_cohorts:
        return False
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    breakable: list[Any] = []
    cohort_res: set[str] = set()
    for task in active_cohorts:
        if fifo_names and any(r in fifo_names for r in task.remaining):
            return True
        if task.cohort_members or not task.coupled:
            breakable.append(task)
            cohort_res.update(task.remaining)
    if not breakable:
        return False
    native_slots = getattr(engine, "_native_slots", None)
    if not native_slots:
        candidate_keys: set[int] = set(engine._active)
        candidate_keys.update(engine._ready_seen)
        for rel_t, rel_key in engine._releases:
            if rel_t <= now:
                candidate_keys.add(rel_key)
        peers = (t for k in candidate_keys if (t := tasks.get(k)) is not None)
    else:
        peers = tasks.values()
    for peer in peers:
        rem = peer.remaining
        if not rem or (peer.start is None and (peer.waiting != 0 or peer.release > now)):
            continue
        if cohort_res.isdisjoint(rem):
            continue
        for task in breakable:
            if peer is not task and _peer_breaks_cohort(task, peer):
                return True
    return False


def cohort_break_horizon(engine: Any, horizon: float, cohort_seqs: Any = None) -> float:
    """Clamp epoch horizon to the earliest future peer or cohort release breaking symmetry."""
    now = engine.now
    if getattr(engine, "_max_release", math.inf) <= now:
        return horizon
    tasks = engine._tasks
    index = _build_cohort_peer_index(tasks, cohort_seqs)
    if index is None:
        return horizon
    cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res = index
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    disjoint_cache: dict[tuple[Any, Any], bool] = {}
    asym_cache: dict[tuple[Any, Any], bool] = {}
    eff = horizon
    for fut in tasks.values():
        rem = fut.remaining
        if not rem or fut.start is not None or fut.release <= now or fut.release >= eff:
            continue
        if fut.cohort_size <= 1 and cohort_res.isdisjoint(rem):
            continue
        if _peer_breaks_indexed_cohort(fut, uncoupled_by_res, members_by_res, disjoint_cache, asym_cache) or (
            fut.cohort_size > 1 and _cohort_needs_split_indexed(fut, peer_units_by_res, fifo_names, disjoint_cache, asym_cache)
        ):
            eff = fut.release
    return eff


def stop_slots_for_epoch(
    engine: Any,
    until: Sequence[Any],
    cohort_seqs: Any = None,
    backend: Any = None,
) -> list[int]:
    """Collect ``until`` slots plus predecessors waking an asymmetric peer or cohort."""
    slots = engine._native_slots
    out = [slots[e.sequence] for e in until if not e.done and e.sequence in slots]
    cache_key = None
    if backend is not None:
        cache_key = (engine._sequence, backend.epoch_tasks, id(backend.arena), bool(engine._fifo_live))
        if backend._cohort_stop_key == cache_key:
            return out
    tasks = engine._tasks
    index = _build_cohort_peer_index(tasks, cohort_seqs)
    if index is None:
        if backend is not None:
            backend._cohort_stop_key = cache_key
        return out
    cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res = index
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    disjoint_cache: dict[tuple[Any, Any], bool] = {}
    asym_cache: dict[tuple[Any, Any], bool] = {}
    waiter_cache: dict[tuple[int, tuple[str, ...]], bool] = {}
    seen = set(out)
    for seq, slot in slots.items():
        if slot in seen:
            continue
        pred = tasks.get(seq)
        if pred is None or not pred.event._waiters:
            continue
        for wseq in pred.event._waiters:
            w = tasks.get(wseq)
            if w is None or not w.remaining:
                continue
            if w.cohort_size <= 1 and cohort_res.isdisjoint(w.remaining):
                continue
            prep = w.prepared
            wkey = None
            if (
                prep is not None
                and w.placement is prep.placement
                and w.cohort_size == prep.cohort_size
                and w.cohort_members == prep.cohort_members
                and w.cohort_widened == prep.cohort_widened
            ):
                wkey = (id(prep), tuple(w.remaining))
                cached = waiter_cache.get(wkey)
                if cached is not None:
                    if cached:
                        out.append(slot)
                        seen.add(slot)
                        break
                    continue
            breaks = _peer_breaks_indexed_cohort(
                w, uncoupled_by_res, members_by_res, disjoint_cache, asym_cache,
            ) or (
                w.cohort_size > 1
                and _cohort_needs_split_indexed(
                    w, peer_units_by_res, fifo_names, disjoint_cache, asym_cache,
                )
            )
            if wkey is not None:
                waiter_cache[wkey] = breaks
            if breaks:
                out.append(slot)
                seen.add(slot)
                break
    if backend is not None:
        backend._cohort_stop_key = cache_key
    return out


def prepare_obs_bridge(backend: Any, engine: Any) -> None:
    """Attach or detach the C11 ``msim_obs`` buffer to match ``engine._wave_recorder``."""
    arena = backend.arena
    if arena is None:
        return
    if engine._wave_recorder is None:
        if arena.obs_buffer is not None:
            arena.set_obs_buffer(None)
    elif arena.obs_buffer is None:
        arena.set_obs_buffer((MsimObs * DEFAULT_OBS_BUFFER_CAP)())


def drain_obs_bridge(backend: Any, engine: Any) -> bool:
    """Drain C11 ``msim_obs`` service records into ``engine._wave_recorder``."""
    rec = engine._wave_recorder
    arena = backend.arena
    if rec is None or arena is None or arena.obs_buffer is None:
        return False
    buf = arena.obs_buffer
    lib = bind_terms_abi(arena.library)
    overflow = ctypes.c_uint32(0)
    count = int(lib.msim_drain_obs(arena.ctx, ctypes.byref(overflow)))
    res_names = backend.res_names
    for i in range(count):
        item = buf[i]
        pipe_idx = int(item.pipe_id)
        if not (0 <= pipe_idx < len(res_names)):
            continue
        rname = res_names[pipe_idx]
        seq = int(item.task_id)
        rec.on_service(
            seq,
            rname,
            int(item.owner_id),
            float(item.t_start_ns) / NS_PER_MS,
            float(item.t_end_ns) / NS_PER_MS,
            float(item.work_done),
        )
    if overflow.value > 0:
        new_cap = max(len(buf) * 2, int(overflow.value))
        arena.set_obs_buffer((MsimObs * new_cap)())
    return bool(count > 0 or overflow.value > 0)


def sync_native_hbm_accounting(backend: Any, engine: Any) -> None:
    """Credit incremental scalar HBM service from live native directional slots."""
    arena = backend.arena
    if arena is None or not engine._hbm_acct_live or not engine._native_slots:
        return
    from ._engine_hbm_bus import _sync_task_hbm_accounting
    tasks = engine._tasks
    export_fn = arena.library.msim_ctx_export
    ctx = arena.ctx
    for seq, slot in engine._native_slots.items():
        task = tasks.get(seq)
        if task is None or not task.hbm_accounting:
            continue
        rem_names = tuple(task.remaining)
        n = len(rem_names)
        if n == 0:
            _sync_task_hbm_accounting(engine, task, {})
            continue
        buf = (ctypes.c_double * (2 * n))()
        got = int(export_fn(ctx, slot, buf, 2 * n))
        if got != n:
            continue
        live_rem = {rem_names[i]: float(buf[i]) for i in range(n)}
        _sync_task_hbm_accounting(engine, task, live_rem)


def sync_native_deliveries(backend: Any, engine: Any) -> None:
    """Flush partial delivery counters for live native tasks at epoch/horizon boundaries."""
    arena = backend.arena
    if arena is None or not engine._delivery_live or not engine._native_slots:
        return
    from ._engine_hbm_bus import _hbm_delivery_fraction
    tasks = engine._tasks
    deliv = engine.delivered
    export_fn = arena.library.msim_ctx_export
    ctx = arena.ctx
    for seq, slot in engine._native_slots.items():
        task = tasks.get(seq)
        if task is None or not task.deliveries:
            continue
        ref_r = next(iter(task.demand), None)
        if ref_r is None:
            continue
        rem_names = tuple(task.remaining)
        n = len(rem_names)
        if task.hbm_accounting:
            if n == 0:
                live_rem: dict[str, float] = {}
            else:
                buf = (ctypes.c_double * (2 * n))()
                got = int(export_fn(ctx, slot, buf, 2 * n))
                if got != n:
                    continue
                live_rem = {rem_names[i]: float(buf[i]) for i in range(n)}
            hbm_frac = _hbm_delivery_fraction(task, live_rem)
            if hbm_frac is not None:
                frac = hbm_frac
            elif n == 0 or ref_r not in task.remaining:
                frac = 1.0
            else:
                idx = rem_names.index(ref_r)
                svc = task.service.get(ref_r, 0.0) + float(buf[n + idx])
                ref_d = task.demand[ref_r]
                frac = min(1.0, svc / ref_d) if ref_d > 0.0 else 1.0
        elif n == 0 or ref_r not in task.remaining:
            frac = 1.0
        else:
            buf = (ctypes.c_double * (2 * n))()
            got = int(export_fn(ctx, slot, buf, 2 * n))
            if got != n:
                continue
            idx = rem_names.index(ref_r)
            svc = task.service.get(ref_r, 0.0) + float(buf[n + idx])
            ref_d = task.demand[ref_r]
            frac = min(1.0, svc / ref_d) if ref_d > 0.0 else 1.0
        acc = task.delivered_acc
        totals: dict[str, float] = {}
        for ctr_id, total_amt in task.deliveries:
            totals[ctr_id] = totals.get(ctr_id, 0.0) + total_amt
        for ctr_id, total_amt in totals.items():
            prev = acc.get(ctr_id, 0.0) if acc is not None else 0.0
            target = total_amt * frac
            delta = target - prev
            if delta > 0.0:
                deliv[ctr_id] = deliv.get(ctr_id, 0.0) + delta
                if acc is not None:
                    acc[ctr_id] = target


def record_native_starts(backend: Any, engine: Any, nstart: int, ncomp: int = 0) -> None:
    """Mirror native C11 start records into ``engine._wave_recorder.on_admit``."""
    rec = getattr(engine, "_wave_recorder", None)
    if rec is None or nstart <= 0 or backend.arena is None:
        return
    tasks = engine._tasks
    comp_times: dict[int, float] | None = None
    for seq, moment in backend.arena.starts(nstart):
        task = tasks.get(seq)
        if task is None:
            continue
        owners = tuple(
            sorted({u for units in (task.placement or {}).values() for u in units})
        ) or (0,)
        gen = int(task.metadata["generation"]) if task.metadata and "generation" in task.metadata else 0
        blockers = ()
        p_pipe = next(iter(task.demand), "")
        if p_pipe:
            if task.pending_preds is not None and len(task.pending_preds) >= 2:
                if comp_times is None:
                    comp_times = (
                        {cseq: cmom for cseq, cmom, _ in backend.arena.completions(ncomp)}
                        if ncomp > 0 else {}
                    )
                ordered = sorted(
                    (p.time if p.time is not None else comp_times.get(p.sequence, moment), i, p)
                    for i, p in enumerate(task.pending_preds)
                )
                prev_t, _prev_i, _prev_p = ordered[len(ordered) - 2]
                _last_t, _last_i, last_p = ordered[-1]
                sole_since = task.release if task.release > prev_t else prev_t
                blockers = ((p_pipe, last_p.name, sole_since, "publish"),)
            elif task.blocker_event:
                r_ms = task.ready_at if task.ready_at is not None else moment
                blockers = ((p_pipe, task.blocker_event, r_ms, task.blocker_reason or "publish"),)
        rec.on_admit(seq, moment, owners=owners, generation=gen, blockers=blockers)


def _free_wave_ctx(library: Any, ctx: Any) -> None:
    if ctx:
        library.msim_ctx_free(ctx)


def release_wave_context(engine: Any) -> None:
    """Release any cached C11 periodic-wave arena bound to ``engine``."""
    entry = _WAVE_CTXS.pop(engine, None)
    if entry is not None:
        entry[2]()


def _acquire_wave_library(engine: Any) -> Any | None:
    accel = getattr(engine, "_accel", None)
    if accel is None or accel.mode == "python":
        return None
    lib = accel.library
    if lib is None:
        from . import accel_loader
        try:
            _, lib = accel_loader.load_accel_cdll()
        except TimeoutError:
            raise
        except (accel_loader.AccelUnavailable, OSError, RuntimeError):
            return None
    lib = bind_terms_abi(lib)
    if not hasattr(lib, "msim_ctx_run_periodic_waves"):
        return None
    return lib


def reset_wave_run_memo() -> None:
    """Clear cached C11 periodic wave execution results."""
    with _WAVE_RUN_MEMO_LOCK:
        _WAVE_RUN_MEMO.clear()


def run_native_periodic_waves(
    engine: Any,
    packed: PackedWavePlan,
    *,
    max_steps: int = WAVE_DEFAULT_MAX_STEPS,
    break_t: float = math.inf,
) -> tuple[float, float, float, int, int, int, bool, list[float], list[float], list[float]] | None:
    """Execute a static multi-wave CATLASS schedule bit-identically in C11."""
    lib = _acquire_wave_library(engine)
    if lib is None or not math.isfinite(engine.now):
        return None
    res_names = packed.res_names
    nres = len(res_names)
    if nres < 1 or nres > WAVE_MAX_RESOURCES or tuple(engine.resources) != res_names:
        return None
    hbm_aliases = getattr(engine, "_hbm_bus_aliases", None) or {}
    engine_alias_sig = tuple(sorted((str(k), v) for k, v in hbm_aliases.items()))
    if packed.hbm_bus_aliases != engine_alias_sig:
        return None
    if packed.res_units and len(packed.res_units) != nres:
        return None
    if packed.res_policies and len(packed.res_policies) != nres:
        return None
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
            return None
        if packed.res_units and units != packed.res_units[idx]:
            return None
        if packed.res_policies and str(res_obj.policy) != packed.res_policies[idx]:
            return None
        rates_list.append(rate)
        units_list.append(units)
        pol_list.append(WAVE_RES_POLICY_FIFO if res_obj.policy == "fifo" else WAVE_RES_POLICY_SHARE)
        busy_val = float(engine.busy_ms.get(rname, 0.0))
        serv_val = float(engine.serviced.get(rname, 0.0))
        if not math.isfinite(busy_val) or not math.isfinite(serv_val):
            return None
        busy_list.append(busy_val)
        serv_list.append(serv_val)
    now_f = float(engine.now)
    break_f = float(break_t)
    deliv_in_list = [float(engine.delivered.get(k, 0.0)) for k in packed.counter_names]
    start_seq = int(engine._sequence)
    memo_key: tuple[Any, ...] | None = None
    if packed.digest:
        memo_key = (
            packed.digest,
            engine_alias_sig,
            now_f.hex(),
            break_f.hex(),
            int(max_steps),
            tuple(r.hex() for r in rates_list),
            tuple(units_list),
            tuple(pol_list),
            tuple(b.hex() for b in busy_list),
            tuple(s.hex() for s in serv_list),
            tuple(d.hex() for d in deliv_in_list),
        )
        with _WAVE_RUN_MEMO_LOCK:
            cached = _WAVE_RUN_MEMO.get(memo_key)
            if cached is not None:
                _WAVE_RUN_MEMO.move_to_end(memo_key)
        if cached is not None:
            c_now, c_fsvc, c_lsvc, c_steps, c_comp, c_seq_delta, c_seen, c_busy, c_serv, c_deliv = cached
            return (
                c_now, c_fsvc, c_lsvc, c_steps, c_comp, start_seq + c_seq_delta,
                c_seen, list(c_busy), list(c_serv), list(c_deliv),
            )
    entry = _WAVE_CTXS.get(engine)
    if entry is None or entry[0] is not lib:
        if entry is not None:
            entry[2]()
        ctx = lib.msim_ctx_create()
        if not ctx:
            return None
        fin = weakref.finalize(engine, _free_wave_ctx, lib, ctx)
        _WAVE_CTXS[engine] = (lib, ctx, fin)
    else:
        ctx = entry[1]
    rates_arr = (ctypes.c_double * nres)(*rates_list)
    units_arr = (ctypes.c_int32 * nres)(*units_list)
    pol_arr = (ctypes.c_int32 * nres)(*pol_list)
    st_buf = (ctypes.c_int32 * WAVE_STATUS_CELLS)()
    if int(lib.msim_ctx_reset(ctx)) != 0:
        return None
    if int(lib.msim_ctx_config(ctx, rates_arr, units_arr, pol_arr, nres, st_buf, WAVE_STATUS_CELLS)) != 0:
        return None
    busy_in = (ctypes.c_double * nres)(*busy_list)
    serv_in = (ctypes.c_double * nres)(*serv_list)
    if int(lib.msim_ctx_seed(ctx, busy_in, serv_in, nres)) != 0:
        lib.msim_ctx_reset(ctx)
        return None
    io_buf = (ctypes.c_double * WAVE_IO_CELLS)(now_f, math.inf, 0.0, 0.0, break_f)
    ctr_buf = (ctypes.c_uint64 * WAVE_COUNTER_CELLS)(start_seq, 0, 0, 0)
    n_ctrs = len(packed.counter_names)
    deliv_buf = (ctypes.c_double * n_ctrs)(*deliv_in_list) if n_ctrs > 0 else None
    plan_arg = packed.struct
    if max_steps != plan_arg.max_steps:
        plan_copy = MsimWavePlan()
        ctypes.memmove(ctypes.byref(plan_copy), ctypes.byref(plan_arg), ctypes.sizeof(MsimWavePlan))
        plan_copy.max_steps = int(max_steps)
        plan_arg = plan_copy
    rc = int(lib.msim_ctx_run_periodic_waves(ctx, ctypes.byref(plan_arg), io_buf, ctr_buf, deliv_buf))
    if rc != 0:
        lib.msim_ctx_reset(ctx)
        return None
    busy_out = (ctypes.c_double * nres)()
    serv_out = (ctypes.c_double * nres)()
    c_rc = int(lib.msim_ctx_counters(ctx, busy_out, serv_out, nres))
    lib.msim_ctx_reset(ctx)
    if c_rc != 0:
        return None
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
    if memo_key is not None:
        memo_val = (
            end_now, first_svc, last_svc, steps_done, comp_done,
            end_seq - start_seq, svc_seen,
            tuple(out_busy), tuple(out_serv), tuple(out_deliv),
        )
        with _WAVE_RUN_MEMO_LOCK:
            _WAVE_RUN_MEMO[memo_key] = memo_val
            _WAVE_RUN_MEMO.move_to_end(memo_key)
            while len(_WAVE_RUN_MEMO) > WAVE_RUN_MEMO_MAX:
                _WAVE_RUN_MEMO.popitem(last=False)
    return (
        end_now, first_svc, last_svc, steps_done, comp_done,
        end_seq, svc_seen, out_busy, out_serv, out_deliv,
    )
