# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ctypes ABI layer for the client-compiled C11 engine kernel (engine-arena/2).

[Role] Mirror the ``_engine_accel_core.h`` wire layout exactly, own one
  ``msim_ctx`` per Engine, batch pure-DAG task submission and translate epoch
  results into the canonical Engine.
[Invariants] One ABI version.  Only u32/u64/i32/binary64 cells and documented
  offsets cross the ABI; no Python object or movable pointer is handed to C.
  Packing preserves the canonical order (resource declaration order, ascending
  task sequence, resource order inside a task's remaining map).  Eligibility is
  conservative and *decided before* the call: an unsupported shape never enters
  C, and a non-zero C status is a fatal ``ExecutionError`` (never a replay).
[Timeouts & Locks] No locks, threads, sleeps or I/O.  Calls are bounded by the
  caller's step budget; buffers are fixed and validated by the kernel.
[Side-Effect Policy] Writes only this arena's ctypes buffers and the Engine
  cells the reference integration block would have written.
"""
from __future__ import annotations

import ctypes
from _thread import RLock
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Concatenate, Literal, ParamSpec, Protocol, TypeAlias, TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot

if TYPE_CHECKING:
    from _ctypes import CFuncPtr

    from .engine_types import Event, TaskSubmissionFields, _SubmissionValue, _Task
    from .state import _TaskTraceEntry

import math
import struct
import sys
import threading
import weakref
from functools import wraps

from .accel_abi import ABI_VERSION as ABI_VERSION
from .accel_abi import MAX_R as MAX_R
from .accel_abi import PROBE_GOLDEN as PROBE_GOLDEN
from .accel_abi import bind_terms_abi
from .accel_abi import install_signatures as install_signatures
from .accel_runtime import NativeRuntime, coupled_placement_proportional
from .contracts import MsimObsRecord
from .engine_types import _EMPTY_FROZENSET as _ENGINE_EMPTY_FROZENSET
from .engine_types import _EMPTY_METADATA as _ENGINE_EMPTY_METADATA

HDR_CELLS = 16
ST_CELLS = 8
IO_CELLS = 8
TASK_STRIDE = 12
LINK_STRIDE = 6
LINK_WIDENED_BIT_SHIFT = 32
_TASK_ROW = struct.Struct("=5Q4d3Q")
_LINK_ROW = struct.Struct("=2Q2d2Q")
COMP_STRIDE = 3
SVC_STRIDE = 3
_SUBMIT_REASONS = MappingProxyType({1: "bad_time", 2: "bad_rem", 3: "bad_cap", 4: "unit_oob",
                   5: "bad_res", 6: "bad_flags"})
MAX_T = 65536
MAX_U = 128
MAX_L = 262144
MAX_F = 65536
MAX_COEF = 262144
MAX_MROW = 65536
MAX_SLOT = 2097152  # MSIM_MAX_SLOT in _engine_accel_core.h
MAX_SENT = 2097152
MAX_UENT = 2097152
MAX_OWN = 262144
INT64_MAX = (1 << 63) - 1
INT32_MAX = (1 << 31) - 1
UINT64_MAX = (1 << 64) - 1


def wide_integer(task: _Task) -> bool:
    """True when a legal Python integer has no exact C ABI cell.

    Non-exact integer subclasses are conservatively wide (and declined) before
    any comparison can dispatch user ``__lt__``/``__eq__`` code.
    """
    priority, cohort = task.priority, task.cohort_size
    sequence = task.event.sequence
    if (type(priority) is not int or type(cohort) is not int
            or type(sequence) is not int):
        return True
    return (priority < 0 or priority > INT64_MAX
            or cohort < 1 or cohort > UINT64_MAX - 1
            or sequence < 0 or sequence > UINT64_MAX)


#: Exact non-weakrefable CPython built-ins checked by type identity (`tp_weaklistoffset == 0`).
_NONE_TYPE = type(None)
_ROOT_DEPTH = 0
_INERT_MAX_DEPTH = 8


_InertValue: TypeAlias = (
    "_SubmissionValue | Mapping[str, _InertValue] | tuple[_InertValue, ...]"
    " | list[_InertValue] | bytes | bytearray | set[str] | frozenset[str]"
)


def _is_inert_builtin(obj: _InertValue, depth: int = _ROOT_DEPTH) -> bool:
    """Exact immutable built-in (identity-only types).

    The depth budget is checked first: an exhausted traversal is unproven and
    fails closed even for a scalar leaf.  Only exact ``tuple`` recurses; an
    exact ``frozenset`` is weakrefable and is never certified inert.
    """
    if depth >= _INERT_MAX_DEPTH:
        return False
    if obj is JsonNull.NULL or type(obj) in (_NONE_TYPE, bool, int, float, str, bytes):
        return True
    if isinstance(obj, tuple) and type(obj) is tuple:
        nxt = depth + 1
        return all(_is_inert_builtin(item, nxt) for item in obj)
    return False


def _inert_mapping(mapping: Mapping[str, _InertValue]) -> bool:
    """One exact private ``dict`` whose keys and values are inert built-ins."""
    if mapping.__class__ is not dict:
        return False
    if not mapping:
        return True
    for key, value in mapping.items():
        if not (_is_inert_builtin(key) and _is_inert_builtin(value)):
            return False
    return True


def _eligible_metadata(metadata: TaskSubmissionFields) -> bool:
    """True when native metadata is an all-inert exact dict."""
    if metadata is _ENGINE_EMPTY_METADATA and not metadata:
        return True
    return _inert_mapping(metadata.values_by_key)


def _inert_scalar_mapping(mapping: Mapping[str, float]) -> bool:
    """Exact private ``str`` -> exact ``int``/``float`` dictionary."""
    if mapping.__class__ is not dict:
        return False
    if not mapping:
        return True
    for key, value in mapping.items():
        if type(key) is not str:
            return False
        vt = type(value)
        if vt is not float and vt is not int:
            return False
    return True


def _exact_number(value: float) -> bool:
    """No numeric subclass may own a finalizer behind a task cell."""
    return type(value) in (float, int)


def _inert_pool_set(pools: frozenset[str], engine: NativeRuntime) -> bool:
    """Only an Engine-retained exact ``frozenset[str]`` is inert.

    ``Engine.submit`` keeps the caller's exact frozenset identity for
    ``memory_pools=payload`` (``engine.py:630``), so a caller-owned set is
    weakrefable and can gain ``weakref.finalize``.  Only the Engine's own
    ``_memory_pools_frozen`` snapshot, or the module empty sentinel with no
    attached weakref, is provable; without an Engine, just that sentinel.
    """
    if type(pools) is not frozenset:
        return False
    if pools is not _ENGINE_EMPTY_FROZENSET and not (
            engine is not None and (
                pools is engine._memory_pools_frozen
                or id(pools) in engine._engine_pool_set_ids
            )):
        return False
    if weakref.getweakrefcount(pools) != 0:
        return False
    return all(type(pool) is str for pool in pools)


def _inert_str_tuple(value: Sequence[str]) -> bool:
    """An engine-owned tuple of exact allocation names."""
    if type(value) is not tuple:
        return False
    return all(type(item) is str for item in value)


def _event_is_stable(event: Event) -> bool:
    """The owned Event cells carry no user subclass or pending callback."""
    if type(event.name) is not str or type(event.sequence) is not int:
        return False
    if event.time is not None and type(event.time) is not float:
        return False
    if event.started is not None and type(event.started) is not float:
        return False
    if event._callbacks or type(event._waiters) is not list:
        return False
    return all(type(key) is int for key in event._waiters)


def _contains_mutable_container(obj: _InertValue, depth: int = _ROOT_DEPTH) -> bool:
    """A caller-aliased container can gain a finalizer after admission.

    Reaching the depth budget is unproven, so it fails closed.  Nine
    exact tuple wrappers around a mutable leaf therefore stay in Python.
    """
    kind = type(obj)
    if kind is list or kind is dict or kind is set or kind is bytearray:
        return True
    if depth >= _INERT_MAX_DEPTH:
        return True
    if isinstance(obj, (tuple, frozenset)) and kind in (tuple, frozenset):
        return any(_contains_mutable_container(item, depth + 1) for item in obj)
    return False


def metadata_is_stable(payload: Mapping[str, _InertValue]) -> bool:
    """The private top-level copy has no caller-aliased mutable value.

    ``Engine.submit`` copies the top-level mapping, so its keys are stable.  A
    nested ``list``/``dict``/``set``/``bytearray`` is still the caller's object
    and may acquire a weakrefable value between two ``advance`` calls; an
    exhausted traversal budget is unproven.  Both stay in Python.
    ``_stable_task_payloads`` enforces stricter recursive inertness on metadata.
    """
    if payload.__class__ is not dict:
        return False
    for key, value in payload.items():
        if not _is_inert_builtin(key):
            return False
        if _contains_mutable_container(value):
            return False
    return True


def _prepared_static_match(task: _Task) -> bool:
    """True when ``task`` still carries its pre-validated inert ``_PreparedTask`` fields."""
    prep = task.prepared.value if task.prepared.present else None
    if prep is None or not prep.static_stable or task.service:
        return False
    return (
        task.demand is prep.demand
        and task.caps is prep.caps
        and task.placement is prep.placement
        and task.acquire is prep.acquire
        and task.free is prep.free
        and task.allocation_demands is prep.allocation_demands
        and task.cohort_widened is prep.cohort_widened
        and task.cohort_members is prep.cohort_members
        and task.coupled is prep.coupled
        and type(task.latency) in (float, int)
        and type(task.priority) is int
        and type(task.cohort_size) is int
    )


def _stable_task_payloads(task: _Task, engine: NativeRuntime) -> bool:
    """Audit *every* retained ``_Task`` payload for exact built-in types.

    A custom subclass in any field can own a finalizer and is retained by a
    Python dict/list or the stage cache at a different instant than the native
    row.  Every test is an identity check, so no user ``__eq__``/``__lt__``
    runs.  Admits metadata only when it is ``None`` or one exact private
    dict of recursively inert built-ins, and admits pools only through
    ``_inert_pool_set`` (Engine-retained sentinels).  Declining keeps every
    release instant exactly the Python reference's.
    """
    if not _event_is_stable(task.event) or not _eligible_metadata(task.metadata):
        return False
    if type(task.owner) is not str:
        return False
    if type(task.waiting) is not int or task.waiting < 0:
        return False
    if not _exact_number(task.release):
        return False
    if task.event.started is not None and type(task.event.started) is not float:
        return False
    if type(task.memory_granted) not in (bool,):
        return False
    # A ledger is an arbitrary user object; declining keeps its reference
    # lifetime exactly the Python ``_Task`` lifetime.
    if task.memory_ledger.present:
        return False
    if type(task.memory_replica) is not int or type(task.memory_stage) is not int:
        return False
    if not _inert_pool_set(task.memory_pools, engine):
        return False
    if task.memory_bindings.present:
        return False
    if task.memory_grant_names and not _inert_str_tuple(task.memory_grant_names):
        return False
    if not _inert_scalar_mapping(task.remaining):
        return False
    if _prepared_static_match(task):
        return True
    if type(task.priority) is not int or type(task.cohort_size) is not int:
        return False
    if not _inert_scalar_mapping(task.demand):
        return False
    if not _inert_scalar_mapping(task.caps):
        return False
    if not _inert_scalar_mapping(task.service):
        return False
    if not _exact_number(task.latency):
        return False
    if type(task.coupled) not in (bool,):
        return False
    if type(task.acquire) is not tuple or type(task.free) is not tuple:
        return False
    if type(task.allocation_demands) is not tuple:
        return False
    if type(task.placement) is not dict:
        return False
    for name, units in task.placement.items():
        if type(name) is not str or type(units) is not tuple:
            return False
        if any(type(unit) is not int for unit in units):
            return False
    return _inert_str_tuple(task.cohort_widened) and type(task.cohort_members) is tuple


def callback_capable(task: _Task, engine: NativeRuntime) -> bool:
    """True when releasing this row may run user-controlled finalization."""
    prep = task.prepared.value if task.prepared.present else None
    if (prep is not None and prep.static_stable and task.event.started is None
            and not task.service
            and task.metadata is _ENGINE_EMPTY_METADATA and not task.metadata
            and task.memory_pools is _ENGINE_EMPTY_FROZENSET
            and weakref.getweakrefcount(_ENGINE_EMPTY_FROZENSET) == 0
            and not task.memory_ledger.present and not task.memory_bindings.present
            and not task.memory_grant_names
            and type(task.owner) is str
            and type(task.waiting) is int
            and (type(task.release) is float or type(task.release) is int)
            and type(task.memory_granted) is bool
            and type(task.memory_replica) is int
            and type(task.memory_stage) is int
            and task.demand is prep.demand and task.caps is prep.caps
            and task.placement is prep.placement
            and task.acquire is prep.acquire and task.free is prep.free
            and task.allocation_demands is prep.allocation_demands
            and task.cohort_widened is prep.cohort_widened
            and task.cohort_members is prep.cohort_members
            and task.coupled is prep.coupled
            and (type(task.latency) is float or type(task.latency) is int)
            and type(task.priority) is int
            and type(task.cohort_size) is int):
        ev = task.event
        if (type(ev.name) is str and type(ev.sequence) is int
                and ev.time is None and ev.started is None
                and not ev._callbacks and type(ev._waiters) is list):
            waiters_ok = True
            for wk in ev._waiters:
                if type(wk) is not int:
                    waiters_ok = False
                    break
            if waiters_ok:
                rem = task.remaining
                if type(rem) is dict:
                    rem_ok = True
                    for rk, rv in rem.items():
                        rt = type(rv)
                        if type(rk) is not str or (rt is not float and rt is not int):
                            rem_ok = False
                            break
                    if rem_ok:
                        return False
    if _prepared_static_match(task):
        return not (
            _event_is_stable(task.event)
            and _eligible_metadata(task.metadata)
            and type(task.owner) is str
            and type(task.waiting) is int
            and _exact_number(task.release)
            and (task.event.started is None or type(task.event.started) is float)
            and type(task.memory_granted) is bool
            and not task.memory_ledger.present
            and type(task.memory_replica) is int
            and type(task.memory_stage) is int
            and _inert_pool_set(task.memory_pools, engine)
            and not task.memory_bindings.present
            and (not task.memory_grant_names or _inert_str_tuple(task.memory_grant_names))
            and _inert_scalar_mapping(task.remaining)
        )
    return not (
        _event_is_stable(task.event)
        and _eligible_metadata(task.metadata)
        and _is_inert_builtin(task.owner)
        and _is_inert_builtin(task.priority)
        and _is_inert_builtin(task.cohort_size)
        and _is_inert_builtin(task.waiting)
        and _inert_mapping(task.remaining)
        and _inert_mapping(task.demand)
        and _inert_mapping(task.caps)
        and _inert_mapping(task.service)
        and _exact_number(task.release)
        and _exact_number(task.latency)
        and type(task.coupled) is bool
        and (task.event.started is None or _is_inert_builtin(task.event.started))
        and _is_inert_builtin(task.memory_granted)
        and not task.memory_ledger.present
        and _is_inert_builtin(task.memory_replica)
        and _is_inert_builtin(task.memory_stage)
        and _inert_pool_set(task.memory_pools, engine)
        and not task.memory_bindings.present
        and _inert_str_tuple(task.memory_grant_names)
        and _inert_mapping(task.placement))


def is_inert_trace_entry(record: _TaskTraceEntry) -> bool:
    """True when one bounded-trace row retains no release-sensitive object."""
    if isinstance(record, tuple):
        return (
            type(record) is tuple
            and _is_inert_builtin(record[0]) and _is_inert_builtin(record[1])
            and (not record[2].present or _is_inert_builtin(record[2].value))
            and _is_inert_builtin(record[3])
            and _inert_mapping(record[4]) and _inert_mapping(record[5])
            and _eligible_metadata(record[6]) and _inert_mapping(record[7])
            and _is_inert_builtin(record[8])
        )
    for key in ("task", "owner", "start_ms", "end_ms", "coupled"):
        value = record.get(key)
        if value is not None and not _is_inert_builtin(value):
            return False
    for key in ("demand", "serviced", "metadata", "placement"):
        mapping = record.get(key)
        if not isinstance(mapping, Mapping) or not _inert_mapping(mapping):
            return False
    return True


def pure_task(engine: NativeRuntime, task: _Task) -> bool:
    """Kernel-eligible callback-free numeric row (no scheduler hooks)."""
    if engine._periodic_runs:
        return False
    if (task.start_callback.present or task.acquire or task.free
            or task.allocation_demands):
        return False
    if task.cohort_widened and len(task.remaining) > MAX_R:
        return False
    # An ordinary callback stays Python.  A declared native boundary hook is
    # marked ``MSIM_F_CALLBACK``, so the kernel halts at that exact instant.
    if task.callback.present and not task.native_hook:
        return False
    if not _stable_task_payloads(task, engine):
        return False
    if task.occurrence.present:
        return False
    release, latency = task.release, task.latency
    if (release is None or latency is None
            or not -sys.float_info.max <= release <= sys.float_info.max
            or not 0.0 <= latency <= sys.float_info.max):
        return False
    if wide_integer(task):
        return False
    for name in task.remaining:
        if name not in engine.resources:
            return False
        work = task.remaining[name]
        if not math.isfinite(work) or work <= 0.0:
            return False
        cap = task.caps.get(name, math.inf)
        if math.isnan(cap) or cap <= 0.0:
            return False
        units = task.placement.get(name) if task.placement else None
        if units is not None:
            if len(units) < 1 or len(units) > MAX_U:
                return False
            res_obj = engine.resources[name]
            limit = res_obj.units
            if res_obj.policy == "fifo" and len(units) < limit:
                return False
            for unit in units:
                if type(unit) is not int or unit < 0 or unit >= limit:
                    return False
    return coupled_placement_proportional(engine, task)

#: Boundary kinds returned by ``msim_ctx_run``.
B_NONE, B_CALLBACK, B_HORIZON, B_LATENCY, B_BUDGET, B_IDLE, B_RELEASE, B_STOP = range(8)
B_OUTPUT = 8

E_RANGE, E_STALL, E_VALUE, E_ARITH, E_FULL, E_STATE, E_ABI = range(1, 8)

#: ``st[0]`` status bits: failure (1) and accepted prefix (2).
ST_FAILED, ST_PREFIX = 1, 2

F_COUPLED, F_LATENCY, F_CALLBACK, F_STOP, F_OCCURRENCE = 1, 2, 4, 8, 16
F_EXT_START = 32
F_FIRST_SERVICE = 64


def needs_external_start(task: _Task) -> bool:
    return bool(task.acquire or task.free or task.allocation_demands)


def task_flags(task: _Task, engine: NativeRuntime) -> int:
    """Kernel flags for one mirrored task (Python keeps every hook)."""
    flags = 0
    if task.coupled:
        flags |= F_COUPLED
    if task.latency > 0.0:
        flags |= F_LATENCY
    if task.latency_from_first_service:
        flags |= F_FIRST_SERVICE
    if task.acquire or task.free or task.allocation_demands:
        flags |= F_EXT_START | F_CALLBACK
    if (task.callback.present
            or task.occurrence.present
            or callback_capable(task, engine)):
        # A finalizer-capable row ends *time* integration at its own
        # completion instant, so any observer registered by that release is
        # causal before later numeric work is irrevocably accepted.
        flags |= F_CALLBACK
    return flags


def resource_signature(engine: NativeRuntime) -> tuple[tuple[str, float, int, str], ...]:
    return tuple((name, resource.rate, resource.units, resource.policy)
                 for name, resource in engine.resources.items())


def resource_table(engine: NativeRuntime) -> tuple[list[float], list[int], list[int]]:
    """Declared rates/units/policies in deterministic resource order."""
    rates, units, policy = [], [], []
    for _, rate, count, mode in resource_signature(engine):
        rates.append(float(rate))
        units.append(int(count))
        policy.append(1 if mode == "fifo" else 0)
    return rates, units, policy

U32_T = ctypes.c_uint32
U64_T = ctypes.c_uint64
I32_T = ctypes.c_int32
F64_T = ctypes.c_double


_EpochPrefix = tuple[float, int, int, int, int]
_SlotOperation = Literal[
    "msim_ctx_deliver", "msim_ctx_drop", "msim_ctx_mark_external", "msim_ctx_mark_callback",
]


class KernelFault(RuntimeError):
    """A C-side contract/arithmetic failure: fatal, never replayed in Python."""

    def __init__(self, code: int, boundary: str, detail: str = "",
                 prefix: Slot[_EpochPrefix] = EMPTY_SLOT) -> None:
        message = f"accel_kernel_error:{boundary}:{code}"
        super().__init__(f"{message}:{detail}" if detail else message)
        self.code = int(code)
        self.boundary = boundary
        self.detail = detail
        #: ``(now, boundary, steps, ncomp, nstart)`` accepted by the
        #: kernel before a failure. The kernel's own status bit gates publication.
        self.prefix = prefix


_U64_MASK = 0xFFFFFFFFFFFFFFFF


def bits(value: float) -> int:
    raw = ctypes.c_double(value)
    return int.from_bytes(ctypes.string_at(ctypes.byref(raw), ctypes.sizeof(raw)), sys.byteorder)


def from_bits(value: int) -> float:
    data = (value & _U64_MASK).to_bytes(ctypes.sizeof(ctypes.c_double), sys.byteorder)
    return ctypes.c_double.from_buffer_copy(data).value


_Cell = TypeVar("_Cell", ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_double)
_LinkRow = tuple[int, float, float, Sequence[int]] | tuple[int, float, float, Sequence[int], bool]
_TaskWireFields = tuple[int, int, int, int, int, float, float, float, Sequence[_LinkRow]]
_TaskWire = _TaskWireFields | tuple[int, int, int, int, int, float, float, float, Sequence[_LinkRow], float]


def _grow(array: ctypes.Array[_Cell], needed: int, elem: type[_Cell]) -> ctypes.Array[_Cell]:
    if needed <= len(array):
        return array
    size = max(needed, len(array) * 2 + 64)
    result: ctypes.Array[_Cell] = (elem * size)()
    return result


def _free_ctx_box(library: ctypes.CDLL, box: list[ctypes.c_void_p], lock: RLock) -> None:
    """Free the shared handle once, including when an Engine is finalized."""
    with lock:
        ctx = box[0]
        if ctx:
            box[0] = ctypes.c_void_p()
            clear_observer: CFuncPtr = library.msim_set_obs_buffer
            free: CFuncPtr = library.msim_ctx_free
            clear_observer(ctx, None, 0)
            free(ctx)


_BITS_ZERO = bits(0.0)
_BITS_INF = bits(math.inf)


class _Locked(Protocol):
    @property
    def _lock(self) -> RLock: ...


_Owner = TypeVar("_Owner", bound=_Locked)
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def _serialized(
    method: Callable[Concatenate[_Owner, _Params], _Result],
) -> Callable[Concatenate[_Owner, _Params], _Result]:
    @wraps(method)
    def call(self: _Owner, /, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class Arena:
    """One Engine's context handle plus the bounded wire buffers."""

    __slots__ = (
        "library", "ctx_box", "rows", "links", "place", "hdr", "st",
        "io", "comp", "svc", "started", "out_slots", "res_names", "closed",
        "nres", "last_held", "obs_buffer", "publishing", "_busy_buf", "_serv_buf",
        "_finalizer", "_lock", "_submitted_rows", "_submitted_links", "__weakref__",
    )

    def __init__(self, library: ctypes.CDLL) -> None:
        self.library = library
        self._lock = threading.RLock()
        create: CFuncPtr = library.msim_ctx_create
        handle: int = create()
        if not handle:
            raise MemoryError("accel_ctx_create_failed")
        self.ctx_box = [ctypes.c_void_p(handle)]
        self._finalizer = weakref.finalize(
            self, _free_ctx_box, library, self.ctx_box, self._lock)
        self.rows = (U64_T * (TASK_STRIDE * 64))()
        self.links = (U64_T * (LINK_STRIDE * 128))()
        self.place = (U32_T * 256)()
        self.hdr = (U64_T * HDR_CELLS)()
        self.st = (I32_T * ST_CELLS)()
        self.io = (F64_T * IO_CELLS)()
        self.comp = (U64_T * (COMP_STRIDE * 256))()
        self.svc = (F64_T * (SVC_STRIDE * 512))()
        self.started = (U64_T * (2 * 256))()
        self.out_slots = (I32_T * 256)()
        self.res_names: tuple[str, ...] = ()
        self.closed = False
        self.obs_buffer: Slot[ctypes.Array[MsimObsRecord]] = EMPTY_SLOT
        self.publishing = False
        self.nres = 0
        self.last_held = False
        self._submitted_rows = self._submitted_links = 0
        self._busy_buf = (F64_T * 1)()
        self._serv_buf = (F64_T * 1)()

    @property
    def ctx(self) -> ctypes.c_void_p:
        handle = self.ctx_box[0]
        if not handle:
            raise KernelFault(E_STATE, "ctx_closed")
        return handle

    @_serialized
    def set_obs_buffer(self, buffer: Slot[ctypes.Array[MsimObsRecord]], *, mode: int = 2, byte_budget: int = 16 * 1024 * 1024) -> None:
        configure_observer: CFuncPtr = bind_terms_abi(self.library).msim_configure_obs
        size = len(buffer.value) if buffer.present else 0
        rc: int = configure_observer(
            self.ctx, (buffer.value if buffer.present else None), size, mode if buffer.present else 0, byte_budget,
        )
        if rc:
            raise KernelFault(E_STATE, "obs_buffer")
        self.obs_buffer = buffer

    # -- lifecycle -----------------------------------------------------
    @_serialized
    def close(self) -> None:
        self._finalizer()
        self.obs_buffer = EMPTY_SLOT
        self.closed = True

    @_serialized
    def reset(self) -> None:
        """Drop every kernel row (a fresh attachment owns no stale task)."""
        if self.obs_buffer.present:
            self.set_obs_buffer(EMPTY_SLOT)
        reset: CFuncPtr = self.library.msim_ctx_reset
        rc: int = reset(self.ctx)
        if rc != 0:
            raise KernelFault(E_STATE, "reset")

        self._submitted_rows = self._submitted_links = 0

    @_serialized
    def configure(self, rates: Sequence[float], units: Sequence[int], policy: Sequence[int]) -> None:
        n = len(rates)
        rr = (F64_T * n)(*[float(x) for x in rates])
        uu = (I32_T * n)(*[int(x) for x in units])
        pp = (I32_T * n)(*[int(x) for x in policy])
        configure: CFuncPtr = self.library.msim_ctx_config
        rc: int = configure(self.ctx, rr, uu, pp, n, self.st, ST_CELLS)
        if rc != 0:
            raise KernelFault(int(self.st[1]), "configure", f"nres={n}")
        self.nres = n
        self._busy_buf = (F64_T * n)()
        self._serv_buf = (F64_T * n)()

    @_serialized
    def seed(self, busy: Sequence[float], serv: Sequence[float]) -> None:
        n = self.nres
        b = self._busy_buf
        s = self._serv_buf
        for i in range(n):
            b[i] = float(busy[i])
            s[i] = float(serv[i])
        seed: CFuncPtr = self.library.msim_ctx_seed
        rc: int = seed(self.ctx, b, s, n)
        if rc != 0:
            raise KernelFault(E_VALUE, "seed")

    def counters_raw(self) -> tuple[ctypes.Array[ctypes.c_double], ctypes.Array[ctypes.c_double]]:
        n = self.nres
        read_counters: CFuncPtr = self.library.msim_ctx_counters
        rc: int = read_counters(self.ctx, self._busy_buf, self._serv_buf, n)
        if rc != 0:
            raise KernelFault(E_VALUE, "counters")
        return self._busy_buf, self._serv_buf

    @_serialized
    def counters(self) -> tuple[list[float], list[float]]:
        b, s = self.counters_raw()
        return list(b), list(s)

    # -- submission ----------------------------------------------------
    @_serialized
    def submit(self, tasks: Sequence[_TaskWire], deps: Sequence[int] = ()) -> list[int]:
        """``tasks`` is a list of ``(seq, flags, prio, cohort, waiting, start,
        latency, release, links, first_service)`` tuples."""
        if self.publishing:
            raise KernelFault(E_STATE, "reentrant_native_call")
        nrows = len(tasks)
        if not nrows:
            return []
        nlinks = 0
        nplace = 0
        for row in tasks:
            rlinks = row[8]
            nlinks += len(rlinks)
            for link in rlinks:
                nplace += len(link[3])
        rows_buf = self.rows = _grow(self.rows, nrows * TASK_STRIDE, U64_T)
        links_buf = self.links = _grow(self.links, nlinks * LINK_STRIDE, U64_T)
        place_buf = self.place = _grow(self.place, nplace + 1, U32_T)
        out_slots = self.out_slots = _grow(self.out_slots, nrows, I32_T)
        row_bytes = memoryview(rows_buf).cast("B")
        link_bytes = memoryview(links_buf).cast("B")
        place_cells = memoryview(place_buf).cast("B").cast("I")
        place = li = 0
        for i, row in enumerate(tasks):
            seq, flags, prio, cohort, waiting = row[0], row[1], row[2], row[3], row[4]
            start, latency, release, links = row[5], row[6], row[7], row[8]
            if type(prio) is not int or prio < 0 or prio > INT64_MAX:
                raise KernelFault(E_RANGE, "submit", "priority_out_of_range")
            if type(cohort) is not int or cohort < 1 or cohort > UINT64_MAX - 1:
                raise KernelFault(E_RANGE, "submit", "cohort_out_of_range")
            if type(seq) is not int or seq < 0 or seq > UINT64_MAX:
                raise KernelFault(E_RANGE, "submit", "sequence_out_of_range")
            last = row[-1]
            first_service = last if isinstance(last, (int, float)) else math.nan
            _TASK_ROW.pack_into(row_bytes, i * _TASK_ROW.size, seq, flags, prio,
                                cohort, waiting, first_service,
                                start, latency,
                                release, len(links), li, 0)
            for link in links:
                res, remaining, cap, units = link[0], link[1], link[2], link[3]
                wid = int(len(link) > 4 and bool(link[4]))
                _LINK_ROW.pack_into(link_bytes, li * _LINK_ROW.size, i, res, remaining,
                                    cap, place, len(units) | (wid << LINK_WIDENED_BIT_SHIFT))
                for unit in units:
                    place_cells[place] = unit & 0xFFFFFFFF
                    place += 1
                li += 1
        submit: CFuncPtr = self.library.msim_ctx_submit
        rc: int = submit(
            self.ctx, rows_buf, nrows, TASK_STRIDE, links_buf, nlinks,
            LINK_STRIDE, place_buf, place, None, None, 0,
            out_slots, nrows, self.st, ST_CELLS)
        if rc != 0:
            reason = _SUBMIT_REASONS.get(self.st[3])
            detail = f"row={self.st[2]}:{reason}" if reason is not None else f"nrows={nrows}"
            raise KernelFault(int(self.st[1]), "submit", detail)
        self._submitted_rows += nrows
        self._submitted_links += nlinks
        self.comp = _grow(self.comp, COMP_STRIDE * min(4096, self._submitted_rows), U64_T)
        self.svc = _grow(self.svc, SVC_STRIDE * min(32768, self._submitted_links), F64_T)
        self.started = _grow(self.started, 2 * min(4096, self._submitted_rows), U64_T)
        return [int(out_slots[i]) for i in range(nrows)]

    def first_service(self, slot: int, sequence: int) -> Slot[float]:
        first_service: CFuncPtr = self.library.msim_ctx_first_service
        moment: float = first_service(self.ctx, slot, sequence)
        return EMPTY_SLOT if math.isnan(moment) else Slot.of(moment)

    @_serialized
    def link(self, edges: Sequence[tuple[int, int, int]]) -> None:
        """``edges`` is a list of ``(pred_slot, succ_slot, succ_seq)`` triples."""
        if not edges:
            return
        n = len(edges)
        pred = (I32_T * n)(*[int(e[0]) for e in edges])
        succ = (I32_T * n)(*[int(e[1]) for e in edges])
        seqs = (ctypes.c_uint64 * n)(*[int(e[2]) for e in edges])
        link: CFuncPtr = self.library.msim_ctx_link
        rc: int = link(self.ctx, pred, succ, seqs, n,
                                        self.st, ST_CELLS)
        if rc != 0:
            raise KernelFault(int(self.st[1]), "link")

    @_serialized
    def call(self, name: _SlotOperation, slots: Sequence[int]) -> None:
        if not slots:
            return
        buf = (I32_T * len(slots))(*[int(x) for x in slots])
        operation: CFuncPtr
        if name == "msim_ctx_deliver":
            operation = self.library.msim_ctx_deliver
        elif name == "msim_ctx_drop":
            operation = self.library.msim_ctx_drop
        elif name == "msim_ctx_mark_external":
            operation = self.library.msim_ctx_mark_external
        elif name == "msim_ctx_mark_callback":
            operation = self.library.msim_ctx_mark_callback
        else:
            raise ValueError(f"accel_slot_operation_invalid:{name}")
        rc: int = operation(self.ctx, buf, len(slots), self.st, ST_CELLS)
        if rc != 0:
            raise KernelFault(int(self.st[1]), name)

    # -- epoch ---------------------------------------------------------
    @_serialized
    def run(self, now: float, horizon: float, next_release: float, budget: int) -> _EpochPrefix:
        if self.publishing:
            raise KernelFault(E_STATE, "reentrant_native_call")
        self.hdr[0] = ABI_VERSION
        self.hdr[1] = 0
        self.hdr[2] = int(budget)
        self.io[0] = now
        self.io[1] = horizon
        self.io[2] = 0.0
        self.io[3] = next_release
        run: CFuncPtr = self.library.msim_ctx_run
        rc: int = run(
            self.ctx, self.hdr, HDR_CELLS, self.st, ST_CELLS, self.io, IO_CELLS,
            self.comp, min(len(self.comp), COMP_STRIDE * 4096),
            self.svc, min(len(self.svc), SVC_STRIDE * 32768),
            self.started, min(len(self.started), 2 * 4096))
        if rc != 0:
            code = int(self.st[1])
            # the kernel publishes an accepted prefix (clock, counts and
            # records) only when status bit ``ST_PREFIX`` is set.  A preflight
            # or step-0 failure must not fabricate one from stale buffers.
            prefix: Slot[_EpochPrefix] = EMPTY_SLOT
            if int(self.st[0]) & ST_PREFIX:
                prefix = Slot.of((
                    float(self.io[0]), int(self.st[2]), int(self.st[3]),
                    int(self.st[4]), int(self.st[6]),
                ))
            raise KernelFault(code, "run", prefix=prefix)
        # hdr[3] reports that a callback-capable completion ended this
        # call before the awakened ready rows were admitted.
        self.last_held = bool(int(self.hdr[3]))
        return (
            float(self.io[0]), int(self.st[2]), int(self.st[3]),
            int(self.st[4]), int(self.st[6]),
        )

    @_serialized
    def export(self, slot: int, buffer: ctypes.Array[ctypes.c_double], size: int) -> int:
        export: CFuncPtr = self.library.msim_ctx_export
        count: int = export(self.ctx, slot, buffer, size)
        return count

    def completions(self, count: int) -> list[tuple[int, float, int]]:
        out = []
        for i in range(count):
            base = i * COMP_STRIDE
            out.append((
                int(self.comp[base + 0]),
                from_bits(int(self.comp[base + 1])),
                int(self.comp[base + 2]),
            ))
        return out

    def services(self, start: int, count: int) -> list[tuple[int, float]]:
        out = []
        for i in range(count):
            base = (start + i) * SVC_STRIDE
            out.append((
                int(self.svc[base + 0]),
                float(self.svc[base + 1]),
            ))
        return out

    def starts(self, count: int) -> list[tuple[int, float]]:
        return [
            (int(self.started[i * 2]), from_bits(int(self.started[i * 2 + 1])))
            for i in range(count)
        ]
