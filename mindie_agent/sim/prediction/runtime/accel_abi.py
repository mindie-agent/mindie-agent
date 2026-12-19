# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C11 engine arena ABI version, probe, and ctypes signatures."""

from __future__ import annotations

import ctypes
import math
import struct
from typing import TYPE_CHECKING, Protocol
from weakref import WeakSet

from mindie_agent.sim.schema.common import ModelingError

from .contracts import MsimObsRecord

if TYPE_CHECKING:
    from _ctypes import CFuncPtr, _Pointer

ABI_VERSION = 2
MAX_R = 65536

#: Reference ``engine-arena/2`` golden probe cells (scalar sizes + binary64).
PROBE_GOLDEN = (
    2, 8, 4, 8, ctypes.sizeof(ctypes.c_void_p), 16, 12, 6, 3, 3,
    int.from_bytes(struct.pack("<d", math.ulp(1.0)), "little"),
    int.from_bytes(struct.pack("<d", 5e-324), "little"),
    int.from_bytes(struct.pack("<d", math.nextafter(1.0, 2.0) - 1.0), "little"),
    int.from_bytes(struct.pack("<d", 1.0 / 3.0), "little"),
    1, MAX_R,
)

class MsimMatrixCandidate(ctypes.Structure):
    _fields_ = [
        ("tm", ctypes.c_uint64), ("tn", ctypes.c_uint64), ("tk", ctypes.c_uint64),
        ("split_k", ctypes.c_uint64), ("footprint", ctypes.c_uint64 * 5),
        ("bound_ms", ctypes.c_double),
    ]


_MATRIX_CANDIDATE_TYPE: type[MsimMatrixCandidate] = MsimMatrixCandidate


def install_signatures(library: ctypes.CDLL) -> None:
    """Declare every ABI symbol once for this process-local shared library."""
    ptr_int32: type[_Pointer[ctypes.c_int32]] = ctypes.POINTER(ctypes.c_int32)
    ptr_int64: type[_Pointer[ctypes.c_int64]] = ctypes.POINTER(ctypes.c_int64)
    ptr_uint8: type[_Pointer[ctypes.c_uint8]] = ctypes.POINTER(ctypes.c_uint8)
    ptr_uint32: type[_Pointer[ctypes.c_uint32]] = ctypes.POINTER(ctypes.c_uint32)
    ptr_uint64: type[_Pointer[ctypes.c_uint64]] = ctypes.POINTER(ctypes.c_uint64)
    ptr_size: type[_Pointer[ctypes.c_size_t]] = ctypes.POINTER(ctypes.c_size_t)
    ptr_double: type[_Pointer[ctypes.c_double]] = ctypes.POINTER(ctypes.c_double)
    ptr_matrix = ctypes.POINTER(_MATRIX_CANDIDATE_TYPE)
    ctx_link: CFuncPtr = library.msim_ctx_link
    ctx_link.restype = ctypes.c_int32
    ctx_link.argtypes = [
        ctypes.c_void_p, ptr_int32, ptr_int32,
        ptr_uint64, ctypes.c_size_t, ptr_int32, ctypes.c_size_t]
    abi_version: CFuncPtr = library.msim_abi_version
    abi_version.restype = ctypes.c_uint32
    abi_version.argtypes = ()
    abi_probe: CFuncPtr = library.msim_abi_probe
    abi_probe.restype = ctypes.c_int32
    abi_probe.argtypes = [ptr_uint64, ctypes.c_size_t]
    ctx_create: CFuncPtr = library.msim_ctx_create
    ctx_create.restype = ctypes.c_void_p
    ctx_create.argtypes = ()
    ctx_free: CFuncPtr = library.msim_ctx_free
    ctx_free.restype = None
    ctx_free.argtypes = [ctypes.c_void_p]
    ctx_reset: CFuncPtr = library.msim_ctx_reset
    ctx_reset.restype = ctypes.c_int32
    ctx_reset.argtypes = [ctypes.c_void_p]
    ctx_config: CFuncPtr = library.msim_ctx_config
    ctx_config.restype = ctypes.c_int32
    ctx_config.argtypes = [
        ctypes.c_void_p, ptr_double, ptr_int32,
        ptr_int32, ctypes.c_size_t, ptr_int32, ctypes.c_size_t]
    ctx_seed: CFuncPtr = library.msim_ctx_seed
    ctx_seed.restype = ctypes.c_int32
    ctx_seed.argtypes = [
        ctypes.c_void_p, ptr_double, ptr_double, ctypes.c_size_t]
    ctx_counters: CFuncPtr = library.msim_ctx_counters
    ctx_counters.restype = ctypes.c_int32
    ctx_counters.argtypes = [
        ctypes.c_void_p, ptr_double, ptr_double, ctypes.c_size_t]
    ctx_submit: CFuncPtr = library.msim_ctx_submit
    ctx_submit.restype = ctypes.c_int32
    ctx_submit.argtypes = [
        ctypes.c_void_p, ptr_uint64, ctypes.c_size_t, ctypes.c_size_t,
        ptr_uint64, ctypes.c_size_t, ctypes.c_size_t,
        ptr_uint32, ctypes.c_size_t, ptr_int32, ptr_int32,
        ctypes.c_size_t, ptr_int32, ctypes.c_size_t,
        ptr_int32, ctypes.c_size_t]
    deliver: CFuncPtr = library.msim_ctx_deliver
    drop: CFuncPtr = library.msim_ctx_drop
    mark_external: CFuncPtr = library.msim_ctx_mark_external
    mark_callback: CFuncPtr = library.msim_ctx_mark_callback
    for fn in (deliver, drop, mark_external, mark_callback):
        fn.restype = ctypes.c_int32
        fn.argtypes = [ctypes.c_void_p, ptr_int32, ctypes.c_size_t,
                       ptr_int32, ctypes.c_size_t]
    ctx_activate: CFuncPtr = library.msim_ctx_activate
    ctx_activate.restype = ctypes.c_int32
    ctx_activate.argtypes = [
        ctypes.c_void_p, ptr_int32, ctypes.c_size_t, ctypes.c_double,
        ptr_int32, ctypes.c_size_t]
    ctx_export: CFuncPtr = library.msim_ctx_export
    ctx_export.restype = ctypes.c_int32
    ctx_export.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ptr_double, ctypes.c_size_t]
    ctx_first_service: CFuncPtr = library.msim_ctx_first_service
    ctx_first_service.restype = ctypes.c_double
    ctx_first_service.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64]
    ctx_run: CFuncPtr = library.msim_ctx_run
    ctx_run.restype = ctypes.c_int32
    ctx_run.argtypes = [
        ctypes.c_void_p, ptr_uint64, ctypes.c_size_t,
        ptr_int32, ctypes.c_size_t, ptr_double, ctypes.c_size_t,
        ptr_uint64, ctypes.c_size_t, ptr_double, ctypes.c_size_t,
        ptr_uint64, ctypes.c_size_t]
    fast_single_tier_coupled: CFuncPtr = library.msim_fast_single_tier_coupled
    fast_single_tier_coupled.restype = ctypes.c_int32
    fast_single_tier_coupled.argtypes = [
        ctypes.c_int32, ptr_double, ptr_int32,
        ctypes.c_int32, ptr_uint8, ptr_int32, ptr_int32,
        ctypes.c_int32, ptr_int32, ptr_double, ptr_double,
        ptr_uint8, ptr_uint8, ptr_int32, ptr_int32,
        ptr_double, ptr_int32,
    ]
    grouped_owner_rectangles: CFuncPtr = library.msim_grouped_owner_rectangles
    grouped_owner_rectangles.restype = ctypes.c_int32
    grouped_owner_rectangles.argtypes = [
        ptr_int64, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint32, ptr_uint64, ctypes.c_size_t,
    ]
    select_matrix_mapping: CFuncPtr = library.msim_select_matrix_mapping
    select_matrix_mapping.restype = ctypes.c_int32
    select_matrix_mapping.argtypes = [
        ptr_int64, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32,
        ptr_uint64, ptr_matrix, ctypes.c_size_t, ctypes.c_size_t,
        ptr_size,
    ]
    fp_probe: CFuncPtr = library.msim_fp_probe
    fp_probe.restype = ctypes.c_int32
    fp_probe.argtypes = [ptr_uint64, ctypes.c_size_t]
    aux_abi_probe: CFuncPtr = library.msim_aux_abi_probe
    aux_abi_probe.restype = ctypes.c_int32
    aux_abi_probe.argtypes = [ptr_uint64, ctypes.c_size_t]
    trace_paths: CFuncPtr = library.msim_trace_paths
    trace_paths.restype = ctypes.c_int32
    trace_paths.argtypes = [ctypes.c_size_t, ptr_uint64, ctypes.c_size_t, ptr_uint64, ctypes.c_size_t]
    accel_capabilities: CFuncPtr = library.msim_accel_capabilities
    accel_capabilities.restype = ctypes.c_uint32
    accel_capabilities.argtypes = []

    bind_terms_abi(library)


class _FieldOffset(Protocol):
    @property
    def offset(self) -> int: ...


_TERMS_LIBRARIES: WeakSet[ctypes.CDLL] = WeakSet()

TERMS_ABI_VERSION = 5
TERMS_ABI_PROBE_CELLS = 28
_PAD_BYTES_CAPACITY_ROW = 2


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


MsimObs: type[MsimObsRecord] = MsimObsRecord


class MsimObsClock(ctypes.Structure):
    if TYPE_CHECKING:
        start: float
        end: float

    _fields_ = [("start", ctypes.c_double), ("end", ctypes.c_double)]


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
    if TYPE_CHECKING:
        n_waves: int
        max_steps: int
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


_OBS_TYPE: type[MsimObsRecord] = MsimObs
_HBM_BUS_TYPE: type[MsimHbmBus] = MsimHbmBus
_ACCESS_TYPE: type[MsimAccess] = MsimAccess
_TERM_TYPE: type[MsimTerm] = MsimTerm
_DELIVERY_TYPE: type[MsimDelivery] = MsimDelivery
_PROGRESS_TYPE: type[MsimProgress] = MsimProgress
_CAPACITY_ROW_TYPE: type[MsimCapacityRow] = MsimCapacityRow
_SLOT_GEN_TYPE: type[MsimSlotGen] = MsimSlotGen
_DEP_TYPE: type[MsimDep] = MsimDep
_OBS_CLOCK_TYPE: type[MsimObsClock] = MsimObsClock
_WAVE_PLAN_TYPE: type[MsimWavePlan] = MsimWavePlan


def expected_terms_abi_probe() -> tuple[int, ...]:
    """Return expected 16-cell ``msim_terms_abi_probe`` size/offset vector."""
    hbm_bus_alpha_rw: _FieldOffset = _HBM_BUS_TYPE.alpha_rw
    access_dram_service_bytes: _FieldOffset = _ACCESS_TYPE.dram_service_bytes
    progress_max_dz_ms: _FieldOffset = _PROGRESS_TYPE.max_dz_ms
    capacity_row_capacity: _FieldOffset = _CAPACITY_ROW_TYPE.capacity
    obs_work_done: _FieldOffset = _OBS_TYPE.work_done
    slot_gen_consumer_count: _FieldOffset = _SLOT_GEN_TYPE.consumer_count
    obs_t_start_ns: _FieldOffset = _OBS_TYPE.t_start_ns
    obs_t_end_ns: _FieldOffset = _OBS_TYPE.t_end_ns
    obs_task_id: _FieldOffset = _OBS_TYPE.task_id
    obs_occ_id: _FieldOffset = _OBS_TYPE.occ_id
    obs_pred_task_id: _FieldOffset = _OBS_TYPE.pred_task_id
    obs_pipe_id: _FieldOffset = _OBS_TYPE.pipe_id
    obs_owner_id: _FieldOffset = _OBS_TYPE.owner_id
    obs_kind: _FieldOffset = _OBS_TYPE.kind
    obs_reason_code: _FieldOffset = _OBS_TYPE.reason_code
    obs_stage_id: _FieldOffset = _OBS_TYPE.stage_id
    obs_phase: _FieldOffset = _OBS_TYPE.phase
    obs_sync_kind: _FieldOffset = _OBS_TYPE.sync_kind
    return (
        TERMS_ABI_VERSION,
        ctypes.sizeof(_HBM_BUS_TYPE),
        hbm_bus_alpha_rw.offset,
        ctypes.sizeof(_ACCESS_TYPE),
        access_dram_service_bytes.offset,
        ctypes.sizeof(_TERM_TYPE),
        ctypes.sizeof(_DELIVERY_TYPE),
        ctypes.sizeof(_PROGRESS_TYPE),
        progress_max_dz_ms.offset,
        ctypes.sizeof(_CAPACITY_ROW_TYPE),
        capacity_row_capacity.offset,
        ctypes.sizeof(_OBS_TYPE),
        obs_work_done.offset,
        ctypes.sizeof(_SLOT_GEN_TYPE),
        slot_gen_consumer_count.offset,
        ctypes.sizeof(_DEP_TYPE),
        obs_t_start_ns.offset,
        obs_t_end_ns.offset,
        obs_task_id.offset,
        obs_occ_id.offset,
        obs_pred_task_id.offset,
        obs_pipe_id.offset,
        obs_owner_id.offset,
        obs_kind.offset,
        obs_reason_code.offset,
        obs_stage_id.offset,
        obs_phase.offset,
        obs_sync_kind.offset,
    )


def verify_terms_abi(library: ctypes.CDLL) -> tuple[int, ...]:
    """Verify terms ABI version (>2) and all 16 struct sizes/offsets against C11."""
    version: CFuncPtr = library.msim_terms_abi_version
    ver: int = version()
    if ver != TERMS_ABI_VERSION:
        raise ModelingError(f"terms_abi_version_mismatch:{ver}!={TERMS_ABI_VERSION}")
    buf = (ctypes.c_uint64 * TERMS_ABI_PROBE_CELLS)()
    probe: CFuncPtr = library.msim_terms_abi_probe
    rc: int = probe(buf, TERMS_ABI_PROBE_CELLS)
    if rc != 0:
        raise ModelingError(f"terms_abi_probe_failed:{rc}")
    got = tuple(int(buf[i]) for i in range(TERMS_ABI_PROBE_CELLS))
    exp = expected_terms_abi_probe()
    if got != exp:
        raise ModelingError(f"terms_abi_layout_mismatch:{got}!={exp}")
    return got


def bind_terms_abi(library: ctypes.CDLL) -> ctypes.CDLL:
    """Bind ``_engine_accel_terms.h`` signatures and verify layout on a CDLL."""
    if library in _TERMS_LIBRARIES:
        return library
    c_void = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_u8 = ctypes.c_uint8
    c_dbl = ctypes.c_double

    ptr_c_u64: type[_Pointer[ctypes.c_uint64]] = ctypes.POINTER(c_u64)
    ptr_slot_gen: type[_Pointer[MsimSlotGen]] = ctypes.POINTER(_SLOT_GEN_TYPE)
    ptr_dep: type[_Pointer[MsimDep]] = ctypes.POINTER(_DEP_TYPE)
    ptr_hbm_bus: type[_Pointer[MsimHbmBus]] = ctypes.POINTER(_HBM_BUS_TYPE)
    ptr_c_dbl: type[_Pointer[ctypes.c_double]] = ctypes.POINTER(c_dbl)
    ptr_access: type[_Pointer[MsimAccess]] = ctypes.POINTER(_ACCESS_TYPE)
    ptr_obs: type[_Pointer[MsimObsRecord]] = ctypes.POINTER(_OBS_TYPE)
    ptr_obs_clock: type[_Pointer[MsimObsClock]] = ctypes.POINTER(_OBS_CLOCK_TYPE)
    ptr_c_u32: type[_Pointer[ctypes.c_uint32]] = ctypes.POINTER(c_u32)
    ptr_capacity_row: type[_Pointer[MsimCapacityRow]] = ctypes.POINTER(_CAPACITY_ROW_TYPE)
    ptr_progress: type[_Pointer[MsimProgress]] = ctypes.POINTER(_PROGRESS_TYPE)
    ptr_term: type[_Pointer[MsimTerm]] = ctypes.POINTER(_TERM_TYPE)
    ptr_delivery: type[_Pointer[MsimDelivery]] = ctypes.POINTER(_DELIVERY_TYPE)
    ptr_wave_plan: type[_Pointer[MsimWavePlan]] = ctypes.POINTER(_WAVE_PLAN_TYPE)

    msim_ctx_create: CFuncPtr = library.msim_ctx_create
    msim_ctx_create.argtypes = []
    msim_ctx_create.restype = c_void
    msim_ctx_free: CFuncPtr = library.msim_ctx_free
    msim_ctx_free.argtypes = [c_void]
    msim_ctx_free.restype = None

    msim_terms_abi_version: CFuncPtr = library.msim_terms_abi_version
    msim_terms_abi_version.argtypes = []
    msim_terms_abi_version.restype = c_u32
    msim_terms_abi_probe: CFuncPtr = library.msim_terms_abi_probe
    msim_terms_abi_probe.argtypes = [ptr_c_u64, ctypes.c_size_t]
    msim_terms_abi_probe.restype = c_i32
    msim_validate_ring: CFuncPtr = library.msim_validate_ring
    msim_validate_ring.argtypes = [
        ptr_slot_gen, c_u32,
        ptr_dep, c_u32, c_u32,
    ]
    msim_validate_ring.restype = c_i32

    msim_hbm_terms: CFuncPtr = library.msim_hbm_terms
    msim_hbm_terms.argtypes = [
        ptr_hbm_bus, c_u8, c_dbl,
        ptr_c_dbl, ptr_c_dbl,
    ]
    msim_hbm_terms.restype = c_i32

    msim_validate_access: CFuncPtr = library.msim_validate_access
    msim_validate_access.argtypes = [ptr_access]
    msim_validate_access.restype = c_i32

    msim_configure_obs: CFuncPtr = library.msim_configure_obs
    msim_configure_obs.argtypes = [
        c_void, ptr_obs, c_u32, c_u32, ctypes.c_size_t,
    ]
    msim_configure_obs.restype = c_i32
    msim_obs_clock_data: CFuncPtr = library.msim_obs_clock_data
    msim_obs_clock_data.argtypes = [c_void]
    msim_obs_clock_data.restype = ptr_obs_clock
    msim_set_obs_buffer: CFuncPtr = library.msim_set_obs_buffer
    msim_set_obs_buffer.argtypes = [c_void, ptr_obs, c_u32]
    msim_set_obs_buffer.restype = c_i32

    msim_drain_obs: CFuncPtr = library.msim_drain_obs
    msim_drain_obs.argtypes = [c_void, ptr_c_u32]
    msim_drain_obs.restype = c_u32

    msim_config_rows: CFuncPtr = library.msim_config_rows
    msim_config_rows.argtypes = [c_void, ptr_capacity_row, c_u32]
    msim_config_rows.restype = c_i32

    msim_prepare_terms: CFuncPtr = library.msim_prepare_terms
    msim_prepare_terms.argtypes = [
        c_void,
        ptr_progress, c_u32,
        ptr_term, c_u32,
        ptr_delivery, c_u32,
        c_u32,
    ]
    msim_prepare_terms.restype = c_i32

    msim_allocate_epoch: CFuncPtr = library.msim_allocate_epoch
    msim_allocate_epoch.argtypes = [c_void, ptr_c_dbl, c_u32]
    msim_allocate_epoch.restype = c_i32

    msim_integrate_epoch: CFuncPtr = library.msim_integrate_epoch
    msim_integrate_epoch.argtypes = [
        c_void, ptr_c_dbl, c_u32, c_dbl, ptr_c_dbl,
    ]
    msim_integrate_epoch.restype = c_i32

    msim_read_term_state: CFuncPtr = library.msim_read_term_state
    msim_read_term_state.argtypes = [
        c_void, ptr_c_dbl, c_u32, ptr_c_dbl, c_u32,
    ]
    msim_read_term_state.restype = c_i32

    msim_ctx_run_periodic_waves: CFuncPtr = library.msim_ctx_run_periodic_waves
    msim_ctx_run_periodic_waves.argtypes = [
        c_void, ptr_wave_plan,
        ptr_c_dbl, ptr_c_u64, ptr_c_dbl,
    ]
    msim_ctx_run_periodic_waves.restype = c_i32

    verify_terms_abi(library)
    _TERMS_LIBRARIES.add(library)
    return library
