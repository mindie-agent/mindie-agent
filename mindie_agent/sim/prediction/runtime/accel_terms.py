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

import ctypes
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .accel_abi import _OBS_TYPE, MsimObsClock, bind_terms_abi
from .accel_abi import MsimWavePlan as MsimWavePlan
from .accel_runtime import NativeRuntime
from .accel_tables import Arena
from .contracts import EngineObserver, MsimObsRecord
from .execution_trace import ExecutionRecorder

if TYPE_CHECKING:
    from _ctypes import CFuncPtr, _CData, _Pointer

    from .engine_types import Event, _Task
    from .memory_physics import HbmBusSpec

class NativeObservationBackend(Protocol):
    arena: Slot[Arena]
    obs_configuration: Slot[tuple[str, int]]
    obs_emitted_count: int
    obs_overflow_count: int
    _cohort_stop_key: tuple[int | bool, ...]
    epoch_tasks: int
    res_names: tuple[str, ...]


_Units = tuple[int, ...]
_MemberUnits = tuple[_Units, ...]
_SymmetricPlacement = tuple[int, _Units, frozenset[_Units]]
_PlacementKey = tuple[_Units, Slot[_SymmetricPlacement]]
_DisjointCache = dict[tuple[_Units, _Units], bool]
_AsymmetryCache = dict[tuple[_Units, _MemberUnits], bool]
_CohortSelection = Collection[int] | Literal["all"]
_Signature = TypeVar("_Signature")
_PeerCounts = Mapping[_PlacementKey, tuple[int, "_Task"]]
_NATIVE_EXPORT_SCRATCH_CAP = 16
_MemberCounts = Mapping[_MemberUnits, tuple[int, "_Task"]]
_WaveResult = tuple[float, float, float, int, int, int, bool, list[float], list[float], list[float]]


@runtime_checkable
class _OverflowObserver(Protocol):
    def record_overflow(self, count: int) -> None: ...


@runtime_checkable
class _BatchObserver(Protocol):
    def on_obs_batch(self, records: tuple[MsimObsRecord, ...]) -> None: ...


def _captures_obs_batch(observer: EngineObserver) -> bool:
    observer_type = type(observer)
    return issubclass(observer_type, _BatchObserver) and observer_type.on_obs_batch is not EngineObserver.on_obs_batch


DEFAULT_OBS_BUFFER_CAP = 4096
MAX_OBS_BYTES = 16 * 1024 * 1024
CAPTURE_MODES = {"off": 0, "archetype_rep": 1, "all_occurrences": 2}
_RESOURCE_STREAM = 3  # MSIM_OBS_RESOURCE_STREAM, reserved for ExecutionRecorder.
WAVE_DEFAULT_MAX_STEPS = 50_000_000
WAVE_MAX_RESOURCES = 65536
WAVE_MAX_UNITS = 128
@dataclass(frozen=True, slots=True)
class _HbmBusAlias:
    name: str
    bus: HbmBusSpec


@dataclass(frozen=True, slots=True)
class _PackedWavePlanFields:
    struct: MsimWavePlan
    buffers: tuple[ctypes.Array[_CData], ...]
    res_names: tuple[str, ...]
    counter_names: tuple[str, ...]
    active_cores: tuple[int, ...]
    digest: bytes = b""
    res_units: tuple[int, ...] = ()
    res_policies: tuple[str, ...] = ()
    bus_aliases: tuple[_HbmBusAlias, ...] = ()


class PackedWavePlan(_PackedWavePlanFields):
    """Immutable C11 periodic wave plan with backing ctypes buffers retained."""

    __slots__ = ()

    def __init__(
        self,
        struct: MsimWavePlan,
        buffers: tuple[ctypes.Array[_CData], ...],
        res_names: tuple[str, ...],
        counter_names: tuple[str, ...],
        active_cores: tuple[int, ...],
        digest: bytes = b'',
        res_units: tuple[int, ...] = (),
        res_policies: tuple[str, ...] = (),
        hbm_bus_aliases: tuple[tuple[str, HbmBusSpec], ...] | None = None,
        *,
        bus_aliases: tuple[_HbmBusAlias, ...] = (),
    ) -> None:
        if hbm_bus_aliases is not None:
            bus_aliases = tuple(_HbmBusAlias(name, bus) for name, bus in hbm_bus_aliases)
        _PackedWavePlanFields.__init__(
            self, struct, buffers, res_names, counter_names, active_cores, digest, res_units, res_policies,
            bus_aliases,
        )

    @property
    def hbm_bus_aliases(self) -> tuple[tuple[str, HbmBusSpec], ...]:
        return tuple((row.name, row.bus) for row in self.bus_aliases)


def _symmetric_widened_sig(task: _Task, rname: str, units: _Units) -> Slot[_SymmetricPlacement]:
    """Signature for an uncoupled widened cohort whose symmetric peers preserve per-member balance."""
    cohort = task.cohort_size
    if task.coupled or cohort <= 1 or not units:
        return EMPTY_SLOT
    widened = task.cohort_widened
    if not widened or rname not in widened or len(units) % cohort != 0:
        return EMPTY_SLOT
    members_raw = task.cohort_members
    if members_raw:
        for mr, mems in members_raw:
            if mr == rname:
                if len(mems) != cohort:
                    return EMPTY_SLOT
                return Slot.of((cohort, units, frozenset(mems)))
    return Slot.of((cohort, units, frozenset()))


def _peer_breaks_cohort(task: _Task, peer: _Task) -> bool:
    if not peer.remaining:
        return False
    if not task.coupled and task.cohort_size > 1:
        t_place = task.placement or {}
        p_place = peer.placement or {}
        for rname in task.remaining:
            if peer.remaining.get(rname, 0.0) <= 0.0:
                continue
            t_units = t_place.get(rname, ())
            p_units = p_place.get(rname, ())
            t_wsig = _symmetric_widened_sig(task, rname, t_units)
            if t_wsig.present and _symmetric_widened_sig(peer, rname, p_units) == t_wsig:
                continue
            if not t_units or not p_units or not set(p_units).isdisjoint(t_units):
                return True
    if not task.cohort_members or not peer.placement:
        return False
    for rname, members in task.cohort_members:
        if rname not in task.remaining or peer.remaining.get(rname, 0.0) <= 0.0:
            continue
        peer_units = peer.placement.get(rname, ())
        if not peer_units:
            continue
        peer_set = set(peer_units)
        if len({len(peer_set.intersection(m)) for m in members}) > 1:
            return True
    return False


def _has_other_unit_overlap(
    t_units: _Units,
    t_wsig: Slot[_SymmetricPlacement],
    owner_task: _Task,
    peer_map: _PeerCounts,
    disjoint_cache: _DisjointCache,
) -> bool:
    t_set = None
    for (p_units, p_wsig), (cnt, single) in peer_map.items():
        if cnt == 1 and single is owner_task:
            continue
        if t_wsig.present and p_wsig == t_wsig:
            continue
        if not t_units or not p_units:
            return True
        ck = (t_units, p_units)
        disj = disjoint_cache.get(ck)
        if disj is None:
            if t_set is None:
                t_set = set(t_units)
            disj = t_set.isdisjoint(p_units)
            disjoint_cache[ck] = disj
        if not disj:
            return True
    return False


def _has_other_member_asymmetry(
    members: _MemberUnits,
    owner_task: _Task,
    peer_map: _PeerCounts,
    asym_cache: _AsymmetryCache,
) -> bool:
    for (p_units, _p_wsig), (cnt, single) in peer_map.items():
        if not p_units or (cnt == 1 and single is owner_task):
            continue
        ck = (p_units, members)
        asym = asym_cache.get(ck)
        if asym is None:
            p_set = set(p_units)
            asym = len({len(p_set.intersection(m)) for m in members}) > 1
            asym_cache[ck] = asym
        if asym:
            return True
    return False


def _record_sig_count(bucket: dict[_Signature, tuple[int, _Task]], sig: _Signature, task: _Task) -> None:
    prev = bucket.get(sig)
    bucket[sig] = (1, task) if prev is None else (prev[0] + 1, prev[1])


def _build_cohort_peer_index(
    tasks: Mapping[int, _Task], cohort_seqs: _CohortSelection,
) -> Slot[tuple[set[str], dict[str, dict[_PlacementKey, tuple[int, _Task]]],
                dict[str, dict[_MemberUnits, tuple[int, _Task]]],
                dict[str, dict[_PlacementKey, tuple[int, _Task]]]]]:
    """Build deduplicated resource-indexed cohort and peer placement tables."""
    if cohort_seqs == "all":
        cohorts = [t for t in tasks.values() if t.remaining and t.cohort_size > 1]
    else:
        cohorts = [
            t for seq in cohort_seqs
            if (t := tasks.get(seq)) is not None and t.remaining and t.cohort_size > 1
        ]
    if not cohorts:
        return EMPTY_SLOT
    cohort_res: set[str] = set()
    uncoupled_by_res: dict[str, dict[_PlacementKey, tuple[int, _Task]]] = {}
    members_by_res: dict[str, dict[_MemberUnits, tuple[int, _Task]]] = {}
    for c in cohorts:
        cohort_res.update(c.remaining)
        if not c.coupled:
            c_place = c.placement or {}
            for rname in c.remaining:
                c_u = c_place.get(rname, ())
                _record_sig_count(
                    uncoupled_by_res.setdefault(rname, {}),
                    (c_u, _symmetric_widened_sig(c, rname, c_u)),
                    c,
                )
        if c.cohort_members:
            for rname, members in c.cohort_members:
                if rname in c.remaining:
                    _record_sig_count(members_by_res.setdefault(rname, {}), members, c)
    peer_units_by_res: dict[str, dict[_PlacementKey, tuple[int, _Task]]] = {}
    for task in tasks.values():
        rem = task.remaining
        if not rem:
            continue
        p_place = task.placement or {}
        for rname, amt in rem.items():
            if amt > 0.0 and rname in cohort_res:
                p_u = p_place.get(rname, ())
                _record_sig_count(
                    peer_units_by_res.setdefault(rname, {}),
                    (p_u, _symmetric_widened_sig(task, rname, p_u)),
                    task,
                )
    return Slot.of((cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res))


def _peer_breaks_indexed_cohort(
    peer: _Task,
    uncoupled_by_res: Mapping[str, _PeerCounts],
    members_by_res: Mapping[str, _MemberCounts],
    disjoint_cache: _DisjointCache,
    asym_cache: _AsymmetryCache,
) -> bool:
    rem = peer.remaining
    if not rem:
        return False
    p_place = peer.placement or {}
    for rname, amt in rem.items():
        if amt <= 0.0:
            continue
        p_units = p_place.get(rname, ())
        u_map = uncoupled_by_res.get(rname)
        if u_map and _has_other_unit_overlap(
            p_units, _symmetric_widened_sig(peer, rname, p_units), peer, u_map, disjoint_cache,
        ):
            return True
        m_map = members_by_res.get(rname)
        if m_map and p_units:
            p_set = None
            for members, (cnt, single) in m_map.items():
                if cnt == 1 and single is peer:
                    continue
                ck = (p_units, members)
                asym = asym_cache.get(ck)
                if asym is None:
                    if p_set is None:
                        p_set = set(p_units)
                    asym = len({len(p_set.intersection(m)) for m in members}) > 1
                    asym_cache[ck] = asym
                if asym:
                    return True
    return False


def _cohort_needs_split_indexed(
    cohort: _Task,
    peer_units_by_res: Mapping[str, _PeerCounts],
    fifo_names: Collection[str],
    disjoint_cache: _DisjointCache,
    asym_cache: _AsymmetryCache,
) -> bool:
    if fifo_names and any(r in fifo_names for r in cohort.remaining):
        return True
    if not cohort.cohort_members and cohort.coupled:
        return False
    if not cohort.coupled and cohort.cohort_size > 1:
        c_place = cohort.placement or {}
        for rname in cohort.remaining:
            p_map = peer_units_by_res.get(rname)
            c_units = c_place.get(rname, ())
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


def has_asymmetric_cohort(engine: NativeRuntime, cohort_seqs: _CohortSelection = "all") -> bool:
    """True when an active/ready cohort touches FIFO or has symmetry broken now."""
    now = engine.now
    tasks = engine._tasks
    if cohort_seqs == "all":
        active_cohorts = [
            t for t in tasks.values()
            if t.cohort_size > 1 and t.remaining
            and (t.event.started is not None or (t.waiting == 0 and t.release <= now))
        ]
    else:
        active_cohorts = [
            t for seq in cohort_seqs
            if (t := tasks.get(seq)) is not None and t.remaining
            and (t.event.started is not None or (t.waiting == 0 and t.release <= now))
        ]
    if not active_cohorts:
        return False
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    breakable: list[_Task] = []
    cohort_res: set[str] = set()
    for task in active_cohorts:
        if fifo_names and any(r in fifo_names for r in task.remaining):
            return True
        if task.cohort_members or not task.coupled:
            breakable.append(task)
            cohort_res.update(task.remaining)
    if not breakable:
        return False
    native_slots = engine._native_slots
    peers: Iterable[_Task]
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
        if not rem or (peer.event.started is None and (peer.waiting != 0 or peer.release > now)):
            continue
        if cohort_res.isdisjoint(rem):
            continue
        for task in breakable:
            if peer is not task and _peer_breaks_cohort(task, peer):
                return True
    return False


def cohort_break_horizon(engine: NativeRuntime, horizon: float, cohort_seqs: _CohortSelection = "all") -> float:
    """Clamp epoch horizon to the earliest future peer or cohort release breaking symmetry."""
    now = engine.now
    if engine._max_release <= now:
        return horizon
    tasks = engine._tasks
    index = _build_cohort_peer_index(tasks, cohort_seqs)
    if not index.present:
        return horizon
    cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res = index.value
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    disjoint_cache: _DisjointCache = {}
    asym_cache: _AsymmetryCache = {}
    eff = horizon
    for fut in tasks.values():
        rem = fut.remaining
        if not rem or fut.event.started is not None or fut.release <= now or fut.release >= eff:
            continue
        if fut.cohort_size <= 1 and cohort_res.isdisjoint(rem):
            continue
        if _peer_breaks_indexed_cohort(fut, uncoupled_by_res, members_by_res, disjoint_cache, asym_cache) or (
            fut.cohort_size > 1 and _cohort_needs_split_indexed(fut, peer_units_by_res, fifo_names, disjoint_cache, asym_cache)
        ):
            eff = fut.release
    return eff


def stop_slots_for_epoch(
    engine: NativeRuntime,
    until: Sequence[Event],
    *,
    cohort_seqs: _CohortSelection,
    backend: NativeObservationBackend,
) -> list[int]:
    """Collect ``until`` slots plus predecessors waking an asymmetric peer or cohort."""
    slots = engine._native_slots
    out = [slots[e.sequence] for e in until if not e.done and e.sequence in slots]
    cache_key = (engine._sequence, backend.epoch_tasks, id(backend.arena.value if backend.arena.present else None), bool(engine._fifo_live))
    if backend._cohort_stop_key == cache_key:
        return out
    tasks = engine._tasks
    index = _build_cohort_peer_index(tasks, cohort_seqs)
    if not index.present:
        backend._cohort_stop_key = cache_key
        return out
    cohort_res, uncoupled_by_res, members_by_res, peer_units_by_res = index.value
    fifo_names = engine.fifo_resource_names() if engine._fifo_live else ()
    disjoint_cache: _DisjointCache = {}
    asym_cache: _AsymmetryCache = {}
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
            prep = w.prepared.value if w.prepared.present else None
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
    backend._cohort_stop_key = cache_key
    return out


def prepare_obs_bridge(backend: NativeObservationBackend, engine: NativeRuntime) -> None:
    """Attach or detach the C11 ``msim_obs`` buffer to match ``engine._wave_recorder``."""
    if not backend.arena.present:
        return
    arena = backend.arena.value
    configuration = engine._wave_capture
    if not engine._wave_recorder.present or configuration[0] == "off":
        if arena.obs_buffer.present:
            arena.set_obs_buffer(EMPTY_SLOT)
        backend.obs_configuration = EMPTY_SLOT
        return
    recording = isinstance(engine._wave_recorder.value, ExecutionRecorder)
    if recording:
        configuration = ("execution_trace", configuration[1])
    if not arena.obs_buffer.present or backend.obs_configuration != Slot.of(configuration):
        mode, byte_budget = configuration
        if not recording:
            byte_budget = max(0, byte_budget - backend.obs_emitted_count * ctypes.sizeof(_OBS_TYPE))
        cells = min(DEFAULT_OBS_BUFFER_CAP, max(1, byte_budget // ctypes.sizeof(_OBS_TYPE)))
        native_mode = _RESOURCE_STREAM if recording else CAPTURE_MODES[mode]
        arena.set_obs_buffer(Slot.of((_OBS_TYPE * cells)()), mode=native_mode, byte_budget=byte_budget)
        backend.obs_configuration = Slot.of(configuration)


def drain_obs_bridge(backend: NativeObservationBackend, engine: NativeRuntime) -> bool:
    """Drain C11 service records without rounding legacy observers' clocks."""
    observer = engine._wave_recorder
    if not backend.arena.present or not observer.present:
        return False
    count, overflow = _publish_observations(backend.arena.value, observer.value, backend.res_names)
    backend.obs_emitted_count += count
    backend.obs_overflow_count += overflow
    return bool(count or overflow)


def _publish_observations(arena: Arena, observer: EngineObserver, res_names: Sequence[str]) -> tuple[int, int]:
    if not arena.obs_buffer.present:
        return 0, 0
    buf = arena.obs_buffer.value
    lib = bind_terms_abi(arena.library)
    overflow = ctypes.c_uint32(0)
    drain: CFuncPtr = lib.msim_drain_obs
    count: int = drain(arena.ctx, ctypes.byref(overflow))
    if _captures_obs_batch(observer):
        if count:
            observer.on_obs_batch(tuple(_OBS_TYPE.from_buffer_copy(buf[i]) for i in range(count)))
    else:
        clock_data: CFuncPtr = lib.msim_obs_clock_data
        clocks: _Pointer[MsimObsClock] = clock_data(arena.ctx)
        for i in range(count):
            item = buf[i]
            clock: MsimObsClock = clocks[i]
            task_id: int = item.task_id
            pipe_id: int = item.pipe_id
            owner_id: int = item.owner_id
            work_done: float = item.work_done
            observer.on_service(task_id, res_names[pipe_id], owner_id, clock.start, clock.end, work_done)
    if overflow.value and isinstance(observer, _OverflowObserver):
        observer.record_overflow(int(overflow.value))
    return count, overflow.value


def _active_native_sequences(
    engine: NativeRuntime, extra_seqs: Iterable[int] = (), *, full: bool = False,
) -> Iterable[int]:
    if full:
        return engine._native_slots
    if not extra_seqs:
        return engine._active
    seen = set(engine._active)
    seqs = list(seen)
    for seq in extra_seqs:
        if seq not in seen:
            seen.add(seq)
            seqs.append(seq)
    return seqs


def sync_native_hbm_accounting(
    backend: NativeObservationBackend, engine: NativeRuntime,
    *, extra_seqs: Iterable[int] = (), full: bool = False,
) -> None:
    """Credit incremental scalar HBM service from live native directional slots."""
    if not backend.arena.present or not engine._hbm_acct_live or not engine._native_slots:
        return
    arena = backend.arena.value
    from ._engine_hbm_bus import _sync_task_hbm_accounting
    tasks = engine._tasks
    slots = engine._native_slots
    export_fn = arena.library.msim_ctx_export
    ctx = arena.ctx
    scratch_cap = _NATIVE_EXPORT_SCRATCH_CAP
    scratch = (ctypes.c_double * scratch_cap)()
    for seq in _active_native_sequences(engine, extra_seqs, full=full):
        slot = slots.get(seq)
        if slot is None:
            continue
        task = tasks.get(seq)
        if task is None or not task.hbm_accounting:
            continue
        rem_names = tuple(task.remaining)
        n = len(rem_names)
        if n == 0:
            _sync_task_hbm_accounting(engine, task, Slot.of({}))
            continue
        need = 2 * n
        if need > scratch_cap:
            scratch_cap = need
            scratch = (ctypes.c_double * scratch_cap)()
        got: int = export_fn(ctx, slot, scratch, need)
        if got != n:
            continue
        live_rem = {rem_names[i]: float(scratch[i]) for i in range(n)}
        _sync_task_hbm_accounting(engine, task, Slot.of(live_rem))


def sync_native_deliveries(
    backend: NativeObservationBackend, engine: NativeRuntime,
    *, extra_seqs: Iterable[int] = (), full: bool = False,
) -> None:
    """Flush partial delivery counters for live native tasks at epoch/horizon boundaries."""
    if not backend.arena.present or not engine._delivery_live or not engine._native_slots:
        return
    arena = backend.arena.value
    from ._engine_hbm_bus import _hbm_delivery_fraction
    tasks = engine._tasks
    slots = engine._native_slots
    deliv = engine.delivered
    export_fn = arena.library.msim_ctx_export
    ctx = arena.ctx
    scratch_cap = _NATIVE_EXPORT_SCRATCH_CAP
    scratch = (ctypes.c_double * scratch_cap)()
    for seq in _active_native_sequences(engine, extra_seqs, full=full):
        slot = slots.get(seq)
        if slot is None:
            continue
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
                need = 2 * n
                if need > scratch_cap:
                    scratch_cap = need
                    scratch = (ctypes.c_double * scratch_cap)()
                got: int = export_fn(ctx, slot, scratch, need)
                if got != n:
                    continue
                live_rem = {rem_names[i]: float(scratch[i]) for i in range(n)}
            hbm_frac = _hbm_delivery_fraction(task, Slot.of(live_rem))
            if hbm_frac.present:
                frac = hbm_frac.value
            elif n == 0 or ref_r not in task.remaining:
                frac = 1.0
            else:
                idx = rem_names.index(ref_r)
                svc = task.service.get(ref_r, 0.0) + float(scratch[n + idx])
                ref_d = task.demand[ref_r]
                frac = min(1.0, svc / ref_d) if ref_d > 0.0 else 1.0
        elif n == 0 or ref_r not in task.remaining:
            frac = 1.0
        else:
            need = 2 * n
            if need > scratch_cap:
                scratch_cap = need
                scratch = (ctypes.c_double * scratch_cap)()
            got = export_fn(ctx, slot, scratch, need)
            if got != n:
                continue
            idx = rem_names.index(ref_r)
            svc = task.service.get(ref_r, 0.0) + float(scratch[n + idx])
            ref_d = task.demand[ref_r]
            frac = min(1.0, svc / ref_d) if ref_d > 0.0 else 1.0
        acc = task.delivered_acc
        totals: dict[str, float] = {}
        for ctr_id, total_amt in task.deliveries:
            totals[ctr_id] = totals[ctr_id] + total_amt if ctr_id in totals else total_amt
        for ctr_id, total_amt in totals.items():
            prev = acc.value[ctr_id] if acc.present and ctr_id in acc.value else 0.0
            target = total_amt * frac
            delta = target - prev
            if delta > 0.0:
                deliv[ctr_id] = deliv[ctr_id] + delta if ctr_id in deliv else delta
                if acc.present:
                    acc.value[ctr_id] = target


def record_native_starts(backend: NativeObservationBackend, engine: NativeRuntime, nstart: int, ncomp: int = 0) -> None:
    """Mirror native C11 start records into ``engine._wave_recorder.on_admit``."""
    rec = engine._wave_recorder.value if engine._wave_recorder.present else None
    if rec is None or nstart <= 0 or not backend.arena.present:
        return
    tasks = engine._tasks
    comp_times: Slot[dict[int, float]] = EMPTY_SLOT
    for seq, moment in backend.arena.value.starts(nstart):
        task = tasks.get(seq)
        if task is None:
            continue
        owners = tuple(
            sorted({u for units in (task.placement or {}).values() for u in units})
        ) or (0,)
        gen = task.admission_generation.value_or(0)
        blockers: tuple[tuple[str, str, float, str], ...] = ()
        p_pipe = next(iter(task.demand), "")
        if p_pipe:
            if task.pending_preds.present and len(task.pending_preds.value) >= 2:
                if not comp_times.present:
                    comp_times = Slot.of(
                        {cseq: cmom for cseq, cmom, _ in backend.arena.value.completions(ncomp)}
                        if ncomp > 0 else {}
                    )
                ordered = sorted(
                    (p.time if p.time is not None else comp_times.value.get(p.sequence, moment), i, p)
                    for i, p in enumerate(task.pending_preds.value)
                )
                prev_t, _prev_i, _prev_p = ordered[len(ordered) - 2]
                _last_t, _last_i, last_p = ordered[-1]
                sole_since = task.release if task.release > prev_t else prev_t
                blockers = ((p_pipe, last_p.name, sole_since, "publish"),)
            elif task.blocker_event:
                r_ms = task.ready_at.value_or(moment)
                blockers = ((p_pipe, task.blocker_event, r_ms, task.blocker_reason or "publish"),)
        rec.on_admit(seq, moment, owners=owners, generation=gen, blockers=blockers)
