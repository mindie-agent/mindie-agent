# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical continuous-time resource-sharing Engine.

[Role] Single canonical Engine owning continuous-time resource arbitration,
  periodic-stream execution, and C11 fast-coupled dispatch.
[Invariants] Monotone event clock, exact resource conservation, and zero
  divergent shadow simulation tracks.
[Timeouts & Locks] Honors step deadlines; single-threaded event loop.
[Side-Effect Policy] Pure in-memory simulation."""
from __future__ import annotations

import ctypes
import heapq
import math
import time
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, runtime_checkable

from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.ir.bindings import OccurrenceKey as PhysicalOccurrenceKey
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import SimulationDeadlineExceeded

from ..ownership import unit_rates
from ..runtime.coupled import _coupled_pair, _coupled_pair_fast, _coupled_single, coupled_rates
from ._engine_hbm_bus import _hbm_entry_done_since_bind, _sync_task_hbm_accounting
from .arbiter import (
    _CoupledRates,
    _fast_eligible_task,
    _OwnerRates,
    _SingleRate,
    component_rates,
)
from .contracts import (
    AllocationBinding,
    AllocationKey,
    BindingFrame,
    CapacityDomainState,
    EngineObserver,
    EventKey,
    OccurrenceKey,
    PortBinding,
    Submission,
)
from .engine_catalog import _EngineCatalogMixin
from .engine_lifecycle import _EngineLifecycleMixin
from .engine_pair_cached import _EnginePairCachedMixin
from .engine_pair_fast import _EnginePairFastMixin
from .engine_prepare import _EnginePrepareMixin
from .engine_solo_step import _emit_wave_service, _EngineSoloStepMixin, _LiveStepRecord
from .engine_submit import _EngineSubmitMixin
from .engine_types import (
    _EMPTY_CAPS,
    _EMPTY_FROZENSET,
    _EMPTY_METADATA,
    _EMPTY_PLACEMENT,
    _EMPTY_TASK,
    _FULL_FINITE_PREFLIGHT,
    Allocation,
    Event,
    ExecutionError,
    PreparedStage,
    Resource,
    _ArbiterTask,
    _binding_for,
    _chain_callbacks,
    _compute_pool_unit_masks,
    _memory_binding,
    _MemoryBindings,
    _MemoryContext,
    _MemoryField,
    _MemoryLedger,
    _MemoryTracker,
    _PairCacheEntry,
    _PairPlanMiss,
    _PreparedTask,
    _Resources,
    _structural_value,
    _Task,
    _units_to_mask,
)
from .execution_trace import ExecutionRecorder, ExecutionTrace, RecordedLeaf
from .memory_physics import HbmBusSpec, MemoryAccessPattern, StageLimit
from .state import (
    RuntimeState,
    _AllocationFrontier,
    _LiveFoldBaseline,
    _PeriodicEpoch,
    _PeriodicLandmark,
    _PeriodicObservation,
    _PeriodicRun,
    _PeriodicTask,
    _RunId,
    _WaveHook,
)

if TYPE_CHECKING:
    from ..engine_periodic.detector import CycleDetector
    from ..engine_periodic.frontier import CycleSkip
    from .l2_residency import AdmissionMemoryView
    from .stage import Program

_PERIODIC_EPOCH_MISS_MULTIPLIER = 2
_PERIODIC_COLD_ISSUE_MULTIPLIER = 2
_PERIODIC_BASE_MAX_LAG = 24
_PERIODIC_LAG_MULTIPLIER = 2
_MAX_PERIODIC_DETECTOR_LAG = 128
_PERIODIC_NO_ISSUE_STEPS_PER_RUN = 8
_MAX_PERIODIC_NO_ISSUE_STEPS = 256
_PERIODIC_CLOCK_STEPS_PER_RUN = 16
_MAX_PERIODIC_CLOCK_STEPS = 512
_PERIODIC_BASE_HISTORY_BYTES = 8 * 1024 * 1024
_PERIODIC_HISTORY_BYTES_PER_RUN = 512 * 1024
_MAX_PERIODIC_HISTORY_BYTES = 16 * 1024 * 1024
_MAX_PERIODIC_LIVE_TASKS = 4096
_MAX_PERIODIC_RUNS = 64
_MAX_PERIODIC_LIVE_SLOTS = 128
_BINARY64_EXACT_INT_LIMIT = 1 << 53
_BINARY64_DYADIC_DEN_LIMIT = 1 << 500
_TIME_ROUND_DIGITS = 12
_ENGINE_POOL_SET_CACHE_LIMIT = 256


def _advance_periodic_clock_single_step(now: float, dt: float, cycles: int) -> float:
    """Exact binary64 repeated addition ``now + dt`` (with nextafter on underflow) in O(log cycles)."""
    if dt <= 0.0 or cycles <= 0:
        return now
    rem = int(cycles)
    while rem > 0:
        if now == 0.0:
            now = dt
            rem -= 1
            continue
        _, exp = math.frexp(now)
        next_binade = math.ldexp(1.0, exp)
        one = now + dt
        if one == now:
            one = math.nextafter(now, math.inf)
        if one >= next_binade or rem == 1:
            now = one
            rem -= 1
            continue
        two = one + dt
        if two == one:
            two = math.nextafter(one, math.inf)
        d1 = one - now
        d2 = two - one
        if d1 <= 0.0 or d1 != d2 or two >= next_binade:
            now = one
            rem -= 1
            continue
        jump = min(rem, int((next_binade - now) // d1))
        while jump > 1 and now + jump * d1 >= next_binade:
            jump -= 1
        if jump <= 1:
            now = one
            rem -= 1
        else:
            now = now + jump * d1
            rem -= jump
    return now


def _advance_periodic_clock_exact(now: float, steps: tuple[float, ...], cycles: int) -> float:
    """Bit-exact periodic clock advance avoiding O(cycles) loops for large skip counts."""
    if cycles <= 0 or not steps:
        return now
    if all(dt >= 0.0 and math.isfinite(dt) for dt in steps) and now >= 0.0 and math.isfinite(now):
        now_num, now_den = now.as_integer_ratio()
        ratios = [dt.as_integer_ratio() for dt in steps]
        max_den = max(now_den, *(den for _, den in ratios))
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_now = now_num * (max_den // now_den)
            i_sum = sum(num * (max_den // den) for num, den in ratios)
            i_end = i_now + i_sum * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
        if len(steps) == 1:
            return _advance_periodic_clock_single_step(now, steps[0], cycles)
    from ..engine_periodic.frontier import _advance_periodic_clock
    return _advance_periodic_clock(now, steps, cycles)


def _add_binary64_repeated(acc: float, step: float, cycles: int) -> float:
    """Exact binary64 sequential addition ``for _ in range(cycles): acc += step`` in O(log cycles)."""
    if step == 0.0 or cycles <= 0:
        return acc
    if not (math.isfinite(acc) and math.isfinite(step)):
        return acc + step * cycles
    if acc >= 0.0 and step > 0.0:
        acc_num, acc_den = acc.as_integer_ratio()
        step_num, step_den = step.as_integer_ratio()
        max_den = acc_den if acc_den >= step_den else step_den
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_end = acc_num * (max_den // acc_den) + step_num * (max_den // step_den) * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
        rem = int(cycles)
        while rem > 0:
            if acc == 0.0:
                acc = step
                rem -= 1
                continue
            _, exp = math.frexp(acc)
            next_binade = math.ldexp(1.0, exp)
            one = acc + step
            if one == acc:
                return acc
            if one >= next_binade or rem == 1:
                acc = one
                rem -= 1
                continue
            two = one + step
            d1 = one - acc
            d2 = two - one
            if d1 <= 0.0 or d1 != d2 or two >= next_binade:
                acc = one
                rem -= 1
                continue
            jump = min(rem, int((next_binade - acc) // d1))
            while jump > 1 and acc + jump * d1 >= next_binade:
                jump -= 1
            if jump <= 1:
                acc = one
                rem -= 1
            else:
                acc = acc + jump * d1
                rem -= jump
        return acc
    for _ in range(cycles):
        acc += step
    return acc


def _add_binary64_step_sequence(acc: float, steps: tuple[float, ...], cycles: int) -> float:
    """Exact binary64 sequential addition of ``steps`` repeated ``cycles`` times."""
    if cycles <= 0 or not steps:
        return acc
    if len(steps) == 1:
        return _add_binary64_repeated(acc, steps[0], cycles)
    if acc >= 0.0 and math.isfinite(acc) and all(v >= 0.0 and math.isfinite(v) for v in steps):
        acc_num, acc_den = acc.as_integer_ratio()
        ratios = [v.as_integer_ratio() for v in steps]
        max_den = max(acc_den, *(den for _, den in ratios))
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_acc = acc_num * (max_den // acc_den)
            i_sum = sum(num * (max_den // den) for num, den in ratios)
            i_end = i_acc + i_sum * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
    for _ in range(cycles):
        for v in steps:
            acc += v
    return acc


def _max_cycles_within_stop(now: float, steps: tuple[float, ...], period: float, max_cycles: int, stop_at: float) -> int:
    """Largest ``c in 0..max_cycles`` whose exact binary64 clock advance stays ``<= stop_at``."""
    if max_cycles <= 0 or stop_at <= now:
        return 0
    if math.isinf(stop_at):
        return max_cycles

    def _clock_after(c: int) -> float:
        return _advance_periodic_clock_exact(now, steps, c) if steps else _add_binary64_repeated(now, period, c)

    if _clock_after(max_cycles) <= stop_at:
        return max_cycles
    lo, hi = 0, max_cycles
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _clock_after(mid) <= stop_at:
            lo = mid
        else:
            hi = mid - 1
    return lo


@runtime_checkable
class _BoundMemory(Protocol):
    @property
    def runtime_state(self) -> Slot[RuntimeState]: ...


@runtime_checkable
class _RuntimeMemory(Protocol):
    def bind_runtime(self, runtime: RuntimeState, /) -> CapacityDomainState: ...


class _MemoryGrantReceipt(TypedDict):
    name: str
    replica: int
    ledger: _MemoryLedger
    binding: dict[str, _MemoryField]


def _counter_delta(current: Mapping[str, float], previous: Mapping[str, float]) -> dict[str, float]:
    return {key: delta for key, value in current.items() if (delta := value - previous.get(key, 0.0))}


_CoupledPair = Callable[[_Resources, int, _ArbiterTask, int, _ArbiterTask], Slot[dict[str, dict[int, float]]]]
_solve_coupled_pair: _CoupledPair = _coupled_pair
_solve_coupled_single: _SingleRate = _coupled_single
_solve_coupled: _CoupledRates = coupled_rates


def _component_pair_rates(
    resources: _Resources, first_id: int, first: _ArbiterTask,
    second_id: int, second: _ArbiterTask,
) -> Slot[dict[str, dict[int, float]]]:
    return _solve_coupled_pair(resources, first_id, first, second_id, second)


@dataclass(frozen=True, slots=True)
class _ServiceAnchor:
    start: float
    frontier: float
    active: frozenset[int]
    resource_version: int
    rates: dict[str, dict[int, float]]
    owner_rates: Slot[_OwnerRates]
    links: dict[tuple[str, int], tuple[float, float]]
    counters: dict[str, tuple[float, float]]


_ActiveRuns = list[tuple[_RunId, _PeriodicRun, tuple[int, ...]]]


def _active_run_sort_key(run: tuple[_RunId, _PeriodicRun, tuple[int, ...]]) -> tuple[bool, _RunId]:
    run_id = run[0]
    return isinstance(run_id, str), run_id


def _stop_window(
    now: float, horizon: float, releases: Sequence[tuple[float, int]],
    latency_active: set[int], tasks: Mapping[int, _Task],
) -> float:
    dt = horizon - now
    if releases:
        rel_dt = releases[0][0] - now
        if rel_dt < dt:
            dt = rel_dt
    if latency_active:
        if len(latency_active) == 1:
            ltask = tasks[next(iter(latency_active))]
            anchor = (ltask.first_service.value if ltask.first_service.present else None) if ltask.latency_from_first_service else ltask.event.started
            if anchor is not None and anchor + ltask.latency > now:
                lat_dt = anchor + ltask.latency - now
                if lat_dt < dt:
                    dt = lat_dt
        else:
            for lkey in latency_active:
                ltask = tasks[lkey]
                anchor = (ltask.first_service.value if ltask.first_service.present else None) if ltask.latency_from_first_service else ltask.event.started
                if anchor is not None and anchor + ltask.latency > now:
                    lat_dt = anchor + ltask.latency - now
                    if lat_dt < dt:
                        dt = lat_dt
    return dt


def _completed_targets(
    until_tuple: tuple[Event, ...], pair: Slot[tuple[Event, Event]], first: bool,
) -> tuple[tuple[Event, ...], bool]:
    complete: tuple[Event, ...]
    if pair.present:
        until_two_0, until_two_1 = pair.value
        d0 = until_two_0.done
        d1 = until_two_1.done
        if d0 and d1:
            return until_tuple, True
        if d0 or d1:
            complete = (until_two_0,) if d0 else (until_two_1,)
            if first:
                return complete, True
        else:
            complete = ()
    elif first:
        complete = ()
        for event in until_tuple:
            if event.time is not None:
                return tuple(ev for ev in until_tuple if ev.time is not None), True
    else:
        complete = tuple(ev for ev in until_tuple if ev.time is not None)
        if len(complete) == len(until_tuple):
            return complete, True
    return complete, False


DEADLINE_POLL_MASK = 255
#: Cooperative per-candidate/outer sweep deadline.  Every pricing loop polls
#: this value; no signal handler, thread or subprocess is involved.
ACTIVE_DEADLINE_MONO: ContextVar[Slot[float]] = ContextVar(
    "mindie_sim_deadline_mono", default=EMPTY_SLOT)


def check_active_deadline() -> None:
    deadline = ACTIVE_DEADLINE_MONO.get()
    if deadline.present and time.monotonic() > deadline.value:
        raise SimulationDeadlineExceeded("simulation_deadline_exceeded")


_CACHED_MIXED_PLAN_KIND: Literal[3] = 3
_TRIPLE_ACTIVE_COUNT = 3

_PairCache = Mapping[tuple[int, int], _PairCacheEntry]
_TaskService = tuple[int, _Task, dict[str, float]]
_solve_fast_pair = _coupled_pair_fast

_COHORT_PRUNE_FACTOR = 2
_NATIVE_EPOCH_STEP_LIMIT = 1 << 20
_STALL_NAME_LIMIT = 300
_SERVICE_ROUNDING_ULPS = 4

#: Default no-progress guard of one Engine advance (structural, not physics).
DEFAULT_ZERO_PROGRESS_LIMIT = 100_000


class PipelineCatalogSubmitter(Protocol):
    def __call__(self, engine: Engine, program: Program, *, name: str, ready: Event, owner: str) -> Event: ...


class SubmissionState(Protocol):
    def clear(self) -> None: ...


class Engine(
    _EnginePrepareMixin, _EngineSubmitMixin, _EngineLifecycleMixin,
    _EnginePairCachedMixin, _EnginePairFastMixin,
    _EngineSoloStepMixin, _EngineCatalogMixin, RuntimeState,
):
    """One clock and one mutable causal root; see module invariants."""

    submission_state: Slot[SubmissionState]
    _sequence: int
    _max_release: float
    _next_launch: int
    peak_tasks: int

    def __init__(
        self, resources: Sequence[Resource], *,
        pools: Mapping[str, float] = MappingProxyType({}), trace_limit: int = 0,
        pool_units: Mapping[str, int] = MappingProxyType({}),
        zero_progress_limit: int = DEFAULT_ZERO_PROGRESS_LIMIT,
        backend: Slot[str] = EMPTY_SLOT, accel_eager_attach: bool = False,
        read_only: bool = False, record_execution: bool = False,
        pipeline_catalog_submitter: Slot[PipelineCatalogSubmitter] = EMPTY_SLOT,
    ) -> None:
        if not isinstance(zero_progress_limit, int) or isinstance(
                zero_progress_limit, bool) or zero_progress_limit < 1:
            raise ExecutionError("zero_progress_limit_invalid")
        resource_map = {}
        for resource in resources:
            if not isinstance(resource, Resource):
                raise ExecutionError("resource_requires_Resource")
            if resource.name in resource_map:
                raise ExecutionError(f"resource_already_declared:{resource.name}")
            resource_map[resource.name] = resource
        self.submission_state = EMPTY_SLOT
        super().__init__(
            resources=resource_map, pools=pools or {}, trace_limit=trace_limit,
            pool_units=pool_units or {}, zero_progress_limit=zero_progress_limit)
        self.pipeline_catalog_submitter = pipeline_catalog_submitter
        self._memory_context: Slot[_MemoryContext] = EMPTY_SLOT
        self._stage_id_prepared = {}
        self._stage_proto_prepared = {}
        self._compiled_programs: dict[int, tuple[Program, Program]] = {}
        self._seen_floor_peaks: set[int] = set()
        self._next_static_id: int = 0
        self._partial_placed_live: dict[str, int] = {}
        self._validated_placements: dict[int, tuple[Mapping[str, Sequence[int]], dict[str, tuple[int, ...]], bool]] = {}
        self._empty_task: _PreparedTask = _EMPTY_TASK
        self.memory_ledger_error: Slot[str] = EMPTY_SLOT
        from .accel_bridge import make_backend
        acceleration, self._accel_telemetry = make_backend(
            backend, eager_attach=bool(accel_eager_attach), read_only=read_only)
        self._accel = acceleration
        self._fifo_live = 0
        self._inline_blocked = 0
        self._fifo_names: frozenset[str] = frozenset()
        self._fifo_resource_version = -1
        self._native_slots: dict[int, int] = {}
        self._native_seqs: set[int] = set()
        self._native_active = 0
        self._native_seeded = False
        self._wave_recorder = EMPTY_SLOT
        self._observers: list[EngineObserver] = []
        self._inflight_l2_fills = {}
        self._inflight_writebacks = {}
        self._stage_limits_in_use: set[str] = set()
        self._wave_capture = ("all_occurrences", 16 * 1024 * 1024)
        self._admission_memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT
        self._allocation_versions: dict[str, int] = {}
        self._hbm_bus_aliases: dict[str, HbmBusSpec] = {}
        self._declared_hbm_buses: dict[tuple[str, str], tuple[HbmBusSpec, Slot[str]]] = {}
        self._explicit_hbm_bases: set[str] = set()
        self._hbm_bus_epoch: int = 0
        self._hbm_acct_live: int = 0
        self._hbm_accounting_serviced: dict[str, float] = {}
        self._service_anchor: Slot[_ServiceAnchor] = EMPTY_SLOT
        self._periodic_runs: dict[_RunId, _PeriodicRun] = {}
        self._periodic_tasks: dict[int, _PeriodicTask] = {}
        self._periodic_last: Slot[_PeriodicObservation] = EMPTY_SLOT
        self._periodic_detector: Slot[CycleDetector] = EMPTY_SLOT
        self._periodic_stall_epoch: _PeriodicEpoch = ()
        self._periodic_clock_step: Slot[tuple[int, float]] = EMPTY_SLOT
        self._periodic_epoch_is_stalled: bool = False
        self._periodic_stalled_seq: int = -1
        self._periodic_stalled_completed: int = -1
        self._periodic_stalled_runs_len: int = -1
        self._periodic_stalled_detector: Slot[CycleDetector] = EMPTY_SLOT
        self._periodic_detector_auto = False
        self._periodic_stall_ext: int = 0
        self._active_until: tuple[Event, ...] = ()
        self._active_horizon: float = math.inf
        self._deferred_wave_hooks: list[_WaveHook] = []
        self._live_skip_safe_targets: set[int] = set()
        self._live_read_step_rec: Slot[_LiveStepRecord] = EMPTY_SLOT
        self._live_skip_step_vectors: dict[str, dict[str, tuple[float, ...]]] = {}
        self._live_read_skips_applied: int = 0
        self._live_read_skip_last_cycles: int = 0
        self._cohort_active: int = 0
        self._cohort_live_seqs: set[int] = set()
        self._cohort_checked_seq: int = 0
        self._pending_hbm_retrofits: dict[str, tuple[HbmBusSpec, bool]] = {}
        self._discover_hbm_bus_aliases()
        if self._accel.present and self._accel.value.mode == "c":
            self._accel.value.try_attach(self)

        if record_execution:
            self.enable_execution_recording()

    def enable_execution_recording(self, *, primitive_table_sha256: str = "") -> None:
        """Retain an exact causal trace from the first submission until settlement."""
        if self._sequence or self._wave_recorder.present:
            raise ExecutionError("execution_recording_requires_fresh_engine")
        self.attach_wave_recorder(ExecutionRecorder(primitive_table_sha256))

    @property
    def recording_execution(self) -> bool:
        return self._wave_recorder.present and isinstance(self._wave_recorder.value, ExecutionRecorder)

    def bind_execution_owners(self, owners: Iterable[tuple[str, PhysicalOccurrenceKey]]) -> None:
        """Register kernel owner tokens before the recorded plan submits work."""
        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        if not isinstance(recorder, ExecutionRecorder):
            raise ExecutionError("execution_recording_required")
        recorder.register_owners(owners)

    def set_execution_terminals(
        self, events: Iterable[Event], *, physical_plan_sha256: str = "", leaves: tuple[RecordedLeaf, ...] = (),
    ) -> None:
        """Bind the same terminal frontier as the evaluation receipt."""
        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        if not isinstance(recorder, ExecutionRecorder):
            raise ExecutionError("execution_recording_required")
        recorder.set_terminals(events, physical_plan_sha256, leaves)

    def bind_recorded_origin(
        self, physical_plan_sha256: str, receipt_sha256: str, *, hardware_env: Slot[ResolvedHardwareEnv] = EMPTY_SLOT,
    ) -> None:
        """Seal the recorded frontier with the identity of its settled receipt."""
        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        if not isinstance(recorder, ExecutionRecorder) or self._tasks or self._promises:
            raise ExecutionError("execution_trace_unsettled")
        recorder.bind_origin(physical_plan_sha256, receipt_sha256, hardware_env)

    def execution_trace(self) -> ExecutionTrace:
        """Freeze the observations of a settled step."""

        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        if not isinstance(recorder, ExecutionRecorder):
            raise ExecutionError("execution_recording_required")
        if self._tasks or self._promises:
            raise ExecutionError("execution_trace_unsettled")
        return recorder.freeze(
            self.resources.values(), (bus for bus, _ in self._declared_hbm_buses.values()),
            self.now, self.completed_count,
        )

    def attach_wave_recorder(
        self, recorder: EngineObserver, *,
        capture_mode: str = "all_occurrences", byte_budget: int = 16 * 1024 * 1024,
    ) -> None:
        """Attach a read-only observer without altering simulation schedules."""
        from .accel_terms import CAPTURE_MODES, MAX_OBS_BYTES

        if (capture_mode not in CAPTURE_MODES or type(byte_budget) is not int
                or not 0 <= byte_budget <= MAX_OBS_BYTES):
            raise ValueError("invalid_wave_capture_options")
        self._wave_capture = (capture_mode, byte_budget)
        self._wave_recorder = Slot.of(recorder) if capture_mode != "off" else EMPTY_SLOT
        for rname in self.resources:
            recorder.register_pipe(rname)

    def detach_wave_recorder(self) -> Slot[EngineObserver]:
        """Detach and return any active ``WaveRecorder`` observer."""
        recorder = self._wave_recorder
        self._wave_recorder = EMPTY_SLOT
        return recorder

    @property
    def admission_memory_view(self) -> Slot[AdmissionMemoryView]:
        """Return the canonical per-die ``AdmissionMemoryView`` attached to this Engine."""
        return self._admission_memory_view

    def attach_admission_memory_view(self, view: AdmissionMemoryView) -> None:
        """Attach the canonical per-die ``AdmissionMemoryView`` for L2 state tracking."""
        self._admission_memory_view = Slot.of(view)

    def bump_allocation_version(self, allocation_id: str) -> int:
        """Advance and return the monotonic version counter for ``allocation_id``."""
        key = str(allocation_id)
        ver = self._allocation_versions.get(key, 0) + 1
        self._allocation_versions[key] = ver
        return ver

    @property
    def accel_backend(self) -> str:
        status = self._accel_telemetry if not self._accel.present else self._accel.value.status()
        backend = status["accel_backend"]
        if not isinstance(backend, str):
            raise ExecutionError("accel_backend_invalid")
        return backend

    @property
    def accel_reason(self) -> JsonValue:
        status = self._accel_telemetry if not self._accel.present else self._accel.value.status()
        return status.get("backend_reason", JsonNull.NULL)

    def accel_status(self) -> JsonObject:
        status = dict(self._accel_telemetry)
        if self._accel.present:
            status.update(self._accel.value.status())
        status["accel_backend"] = self.accel_backend
        status["backend_reason"] = self.accel_reason
        status.setdefault("fallback_reason", self.accel_reason)
        # Derive Python coverage by subtracting actual native integration steps.
        native = status.get("native_steps", 0)
        if type(native) is not int:
            raise ExecutionError("accel_native_step_count_invalid")
        status["native_steps"] = native
        status["python_steps"] = max(0, self.advance_steps - native)
        return status

    def close(self) -> None:
        """Release the native accelerator arena and transient scheduler caches immediately."""
        if self._accel.present:
            self._accel_telemetry = self.accel_status()
            self._accel.value.close()
            self._accel = EMPTY_SLOT
        self._service_anchor = EMPTY_SLOT
        self.submission_state = EMPTY_SLOT
        self._clear_prepared_caches()

    def _frontier_next_release(self) -> float:
        return self._releases[0][0] if self._releases else math.inf

    def _native_deliver(self, sequence: int) -> None:
        if self._accel.present and sequence in self._native_slots:
            self._accel.value.deliver.append(sequence)

    def _complete_native(self, task: _Task, moment: float) -> None:
        self._complete(task, moment=Slot.of(moment), native=True)

    def fifo_resource_names(self) -> frozenset[str]:
        """Declared ``fifo`` resource names, memoized on the resource version."""
        version = self._resource_version
        if version != self._fifo_resource_version:
            self._fifo_names = frozenset(
                name for name, resource in self.resources.items()
                if resource.policy == "fifo")
            self._fifo_resource_version = version
        return self._fifo_names

    def task_blocks_native(self, task: _Task) -> bool:
        """True when one live row can never be mirrored by the kernel.

        A cheap, exact-at-submission predicate: allocation bookkeeping needs a
        Python start boundary, an ordinary completion callback needs a Python
        completion, and an occurrence row owns Python metrics.  A zero count is
        the necessary condition for adopting a frontier, so a positive one lets
        every later re-adoption attempt return in constant time instead of
        auditing thousands of rows.
        """
        if (task.acquire or task.free or task.allocation_demands
                or task.start_callback.present):
            return True
        if task.callback.present and not task.native_hook:
            return True
        return bool(task.metadata) and "occurrence" in task.metadata

    def task_uses_fifo(self, task: _Task) -> bool:
        """True when this row can be ordered by a FIFO resource."""
        names = self.fifo_resource_names()
        if not names:
            return False
        demand = task.demand
        if not demand:
            return False
        return not names.isdisjoint(demand)

    def reserve_stage_limits(self, rows: tuple[str, ...]) -> tuple[StageLimit, ...]:
        """Lease independent normalized rate constraints until one stage joins.

        Reusing rows bounds the resource table by overlapping grants. These
        constraints consume time, never payload bytes or physical deliveries.
        """
        limits: list[StageLimit] = []
        new: list[Resource] = []
        for source in dict.fromkeys(rows, False):
            index = 0
            while (name := f"{source}@stage_limit:{index}") in self._stage_limits_in_use:
                index += 1
            if source not in self.resources:
                raise ExecutionError(f"stage_limit_unknown_source:{source}")
            expected = Resource(name, 1.0, "stage_fraction")
            if name not in self.resources:
                new.append(expected)
            elif self.resources[name] != expected:
                raise ExecutionError(f"stage_limit_resource_conflict:{name}")
            limits.append(StageLimit(source, name))
        if new:
            self.extend(new, _discover_hbm=False)
            if self._wave_recorder.present:
                for resource in new:
                    self._wave_recorder.value.register_pipe(resource.name)
        self._stage_limits_in_use.update(name for _, name in limits)
        return tuple(limits)

    def release_stage_limits(self, limits: tuple[StageLimit, ...], done: Event) -> None:
        def release(_event: Event) -> None:
            for _, name in limits:
                self._stage_limits_in_use.remove(name)

        self.on_complete(done, release, native_hook=True)

    def extend(
        self, resources: Sequence[Resource] = (), pools: Mapping[str, float] = MappingProxyType({}),
        pool_units: Mapping[str, int] = MappingProxyType({}), *, _discover_hbm: bool = True,
    ) -> None:
        """Add a disjoint physical pool to the same virtual clock.

        A second ``Execution``/``Memory`` binding may re-declare the exact
        resources and pools an adopted Engine already owns.  Re-declaration is
        accepted only when the declaration is identical; a different rate,
        policy, unit count or capacity is still a real conflict and raises.
        """
        added_resource = False
        for resource in resources:
            existing = self.resources.get(resource.name)
            if existing is not None:
                if existing != resource:
                    raise ExecutionError(
                        f"resource_redeclared_differently:{resource.name}")
                continue
            self.resources[resource.name] = resource
            self.serviced[resource.name] = self.busy_ms[resource.name] = 0
            added_resource = True
        for name, capacity in (pools or {}).items():
            units = (pool_units or {}).get(name, 1)
            if name in self.pools:
                if self.pools[name] != capacity or self.pool_units[name] != units:
                    raise ExecutionError(f"pool_redeclared_differently:{name}")
                continue
            self.pools[name] = capacity
            self.pool_units[name] = units
            self.allocated[name] = self.peak_allocated[name] = 0
            self._pool_unit_masks[name] = 0
            self._alloc_state_version += 1
        self._seen_floor_peaks.clear()
        self._clear_prepared_caches()
        if added_resource and _discover_hbm:
            self._discover_hbm_bus_aliases()
        if (added_resource and self._accel.present
                and self._accel.value.enabled
                and not self._tasks and not self._native_slots):
            self._accel.value.enabled = False
            self._accel.value.try_attach(self)

    def bind_memory(self, memory: _MemoryTracker, *, pools: Sequence[str] = ("hbm",)) -> bool:
        """Idempotently bind the single default ledger for this Engine.

        A different already-bound ledger is never overwritten; callers that
        need PD endpoints on one Engine must submit with ``memory=`` so each
        real task carries its own ledger. Returns True only when this Engine
        now exposes ``memory`` as the default.
        """
        if self.memory.present and self.memory.value is not memory:
            return False
        already = (
            self.memory.present and isinstance(memory, _BoundMemory)
            and memory.runtime_state.present and memory.runtime_state.value is self
        )
        self.memory = Slot.of(memory)
        self.memory_pools.update(str(pool) for pool in pools)
        if self.memory_pools:
            self._memory_pools_frozen = self._intern_pool_set(self.memory_pools)
        self._memory_ledgers[id(memory)] = memory
        if already:
            # Re-binding the same ledger to the same root is a no-op: the
            # capacity domain is already adopted and claimed here.
            return True
        if isinstance(memory, _RuntimeMemory):
            try:
                memory.bind_runtime(self)
            except ValueError as error:
                # A declared envelope whose fixed allocations exceed the
                # physical die is over-subscribed, not an invalid runtime.
                # Memory keeps its own real oom accounting; skip only the
                # capacity domain so construction is not turned into a ledger
                # failure. Any other binding conflict is still raised.
                if "pool_capacity_invalid" not in str(error):
                    raise
                self.memory_ledger_error = Slot.of(str(error))
        return True

    def _intern_pool_set(self, pools: Iterable[str]) -> frozenset[str]:
        """Return an Engine-owned exact ``frozenset[str]`` safe for native admission."""
        raw_items = (pools,) if isinstance(pools, str) else tuple(pools)
        if not raw_items:
            return _EMPTY_FROZENSET
        if any(type(pool) is not str for pool in raw_items):
            return frozenset(str(pool) for pool in raw_items)
        pool_key = tuple(sorted(set(raw_items)))
        pools_frozen = self._engine_pool_sets.get(pool_key)
        if pools_frozen is None:
            pools_frozen = frozenset(pool_key)
            if len(self._engine_pool_sets) < _ENGINE_POOL_SET_CACHE_LIMIT:
                self._engine_pool_sets[pool_key] = pools_frozen
                self._engine_pool_set_ids.add(id(pools_frozen))
        return pools_frozen

    @contextmanager
    def memory_scope(
        self, memory: Slot[_MemoryTracker] = EMPTY_SLOT, *, replica: int = 0, stage: int = 0,
        pools: Iterable[str] = ("hbm",), bindings: _MemoryBindings = MappingProxyType({}),
    ) -> Iterator[_MemoryContext]:
        """Attach a real ledger and its bindings to tasks submitted inside this block."""
        previous = self._memory_context
        ledger = memory if memory.present else self.memory
        if ledger.present:
            self._memory_ledgers[id(ledger.value)] = ledger.value
        pools_frozen: frozenset[str] = pools if type(pools) is frozenset else self._intern_pool_set(pools)
        context = _MemoryContext(
            ledger, pools_frozen, int(replica), int(stage), dict(bindings),
        )
        self._memory_context = Slot.of(context)
        try:
            yield context
        finally:
            self._memory_context = previous

    def memory_grant(self, name: str) -> Slot[_MemoryGrantReceipt]:
        """Return the live T08 binding for one granted allocation name."""
        record = self._memory_grants.get(str(name))
        if record is None:
            return EMPTY_SLOT
        receipt: _MemoryGrantReceipt = {
            "name": str(name), "replica": record["replica"],
            "ledger": record["ledger"], "binding": dict(record["binding"]),
        }
        return Slot.of(receipt)

    def _allocation_frontier(self) -> _AllocationFrontier:
        """Cached ``(allocations, pools, grants)`` structural residue.

        Allocation occupancy and the persistent grant map only change when a
        task acquires/releases a buffer or a memory grant is taken/returned;
        ``_alloc_state_version`` is bumped at exactly those boundaries.  The
        previous view is reused otherwise, so the periodic observer no longer
        re-walks every persistent model weight/KV grant on every micro-step.
        """
        cached = self._periodic_alloc_cache
        version = self._alloc_state_version
        if cached is not None and cached[0] == version:
            return cached[1], cached[2], cached[3]
        allocation_shapes: dict[tuple[str, float, tuple[int, ...]], int] = {}
        for item in self.allocations.values():
            allocation_shapes[(item.pool, item.size, item.units)] = (
                allocation_shapes.get((item.pool, item.size, item.units), 0) + 1)
        allocations = tuple(sorted(
            (pool, size, units, count)
            for (pool, size, units), count in allocation_shapes.items()))
        unit_usage: dict[str, list[tuple[int, float]]] = {}
        for (pool, unit), amount in self.unit_allocated.items():
            unit_usage.setdefault(pool, []).append((unit, round(amount, 12)))
        pools = tuple(sorted(
            (name, round(self.allocated.get(name, 0.0), 12),
             tuple(sorted(unit_usage.get(name, ()))))
            for name in self.pools))
        grants = tuple(sorted(
            (name, record["replica"],
             tuple(sorted((str(key), _structural_value(value))
                          for key, value in record["binding"].items()
                          if str(key) != "last_use")))
            for name, record in self._memory_grants.items()))
        self._periodic_alloc_cache = (version, allocations, pools, grants)
        return allocations, pools, grants

    def _periodic_state(self, epoch: str) -> tuple[Hashable, ...]:
        """Tile-index-independent exact structural view for the detector."""
        periodic_tasks = self._periodic_tasks
        periodic_runs = self._periodic_runs
        now = self.now
        round_ = round
        digits = _TIME_ROUND_DIGITS
        task_entries = []
        for task in self._tasks.values():
            tkey: tuple[Hashable, ...]
            rem_tuple: tuple[tuple[str, float], ...]
            caps_tuple: tuple[tuple[str, float], ...]
            pl_tuple: tuple[tuple[str, tuple[int, ...]], ...]
            metadata = periodic_tasks.get(task.event.sequence)
            if metadata is not None:
                run_id, tile, ordinal, kind = metadata
                run = periodic_runs.get(run_id)
                finished = run.get("finished", 0) if run is not None else 0
                tkey = ("periodic", run_id, tile - finished, ordinal, kind)
            else:
                tkey = ("opaque", task.event.name)
            rem = task.remaining
            if not rem:
                rem_tuple = ()
            elif len(rem) == 1:
                rk, rv = next(iter(rem.items()))
                rem_tuple = ((rk, rv),) if rv > 0 else ()
            else:
                rem_tuple = tuple(sorted((rk, rv) for rk, rv in rem.items() if rv > 0))
            caps = task.caps
            if not caps:
                caps_tuple = ()
            elif len(caps) == 1:
                caps_tuple = (next(iter(caps.items())),)
            else:
                caps_tuple = tuple(sorted(caps.items()))
            pl = task.placement
            if not pl:
                pl_tuple = ()
            elif len(pl) == 1:
                pl_tuple = (next(iter(pl.items())),)
            else:
                pl_tuple = tuple(sorted(pl.items()))
            rel_dt = task.release - now
            rel_val = round_(rel_dt, digits) if rel_dt > 0.0 else 0.0
            if task.latency_from_first_service:
                if not task.first_service.present:
                    lat_val = (
                        round_(task.latency, digits)
                        if task.latency > 0.0
                        else (None if task.event.started is None else 0.0)
                    )
                else:
                    lat_dt = task.first_service.value + task.latency - now
                    lat_val = round_(lat_dt, digits) if lat_dt > 0.0 else 0.0
            elif task.event.started is None:
                lat_val = None
            else:
                lat_dt = task.event.started + task.latency - now
                lat_val = round_(lat_dt, digits) if lat_dt > 0.0 else 0.0
            task_entries.append((
                tkey, rem_tuple, task.waiting, rel_val, lat_val,
                task.priority, caps_tuple, pl_tuple, task.coupled, task.owner,
            ))
        task_entries.sort()
        tasks = tuple(task_entries)
        runs = tuple(sorted(
            (run_id, run.get("phase_ordinal", 0), run.get("phase_end", 0),
             run.get("slots", ()),
             tuple(sorted((a.pool, a.size, a.units)
                          for a in run.get("persistent_allocations", ()))))
            for run_id, run in periodic_runs.items()))
        allocations, pools, grants = self._allocation_frontier()
        releases = tuple(
            (round_(when - now, digits), key) for when, key in self._releases)
        # Keep the frozen 5-tuple adapter shape so engine_periodic can intern
        # the static task template. Memory budget/grants are structural too,
        # so they ride in the pool part rather than changing the outer arity.
        pools_with_epoch = (*pools, ("@memory", 0.0, ((epoch, 0.0, (("grants", grants),)),)))
        return (tasks, runs, allocations, pools_with_epoch, releases)

    def _memory_epoch(self) -> str:
        """Exact shared-budget generation for one settled frontier.

        A real grant/release/hold/retire changes ``budget_version``. Using the
        live version (instead of a constant 0) makes an externally changed
        admission frontier invalidate the previous periodic proof.
        """
        ledgers = dict(self._memory_ledgers)
        if self.memory.present:
            ledgers[id(self.memory.value)] = self.memory.value

        parts = [str(ledger.budget_version) for ledger in ledgers.values()]
        base = "mem:" + ":".join(sorted(parts) or ("0",))
        view = self._admission_memory_view.value if self._admission_memory_view.present else None
        return f"{base}|l2:{view.residency_fingerprint()}" if view is not None else base

    def _progressable_periodic_run(self, periods: int) -> bool:
        """Cheap necessary condition for any further periodic evidence.

        A skip needs ``evidence_periods`` repeated periods *after* the current
        landmark, and each period advances the live window by its slot count
        (one retired and one issued tile per slot step).  A run that can no
        longer issue that many tiles cannot produce one more comparison, so
        the observer must not pay a full structural validation for it.
        """
        for run in self._periodic_runs.values():
            slots = run.get("slots", ())
            if not slots:
                continue
            end = int(run.get("phase_end", run.get("total", 0)))
            if end - int(run.get("next", 0)) > periods * len(slots):
                return True
        return False

    def _crossed_external_or_opaque(self, previous: _PeriodicObservation, stop_at: float) -> bool:
        """Did a real external task act inside the observed interval?

        Blocked downstream tasks (``waiting > 0``) and passive lease holders
        (started, zero remaining work, a release beyond ``stop_at``) consume no
        pipe rate and cannot change the next interval, so they are never
        mistaken for interference.  A non-periodic task that actually completed
        in ``(previous_now, now]`` is tracked by a plain counter and always
        sets the flag.
        """
        if self._external_completions > previous.external_completions:
            return True
        if self._releases:
            stop_at = min(stop_at, self._releases[0][0])
        periodic_tasks = self._periodic_tasks
        tasks = self._tasks
        now = self.now
        for pool_keys in (
            self._active,
            self._ready_seen,
            self._completable_seen,
            self._latency_active,
        ):
            for key in pool_keys:
                if key in periodic_tasks:
                    continue
                task = tasks.get(key)
                if task is None or task.waiting > 0:
                    continue
                if (task.event.started is not None and not task.remaining
                        and task.release > stop_at
                        and (now >= task.event.started + task.latency
                             or task.event.started + task.latency > stop_at)):
                    continue
                if bool(task.remaining) or bool(task.acquire) or bool(task.free):
                    return True
        for _, key in self._releases:
            if key in periodic_tasks:
                continue
            task = tasks.get(key)
            if task is None or task.waiting > 0:
                continue
            if (task.event.started is not None and not task.remaining
                    and task.release > stop_at
                    and (now >= task.event.started + task.latency
                         or task.event.started + task.latency > stop_at)):
                continue
            if bool(task.remaining) or bool(task.acquire) or bool(task.free):
                return True
        return False

    def _periodic_stop(self, horizon: float) -> float:
        if self._releases:
            horizon = min(horizon, self._releases[0][0])
        periodic_tasks = self._periodic_tasks
        periodic_runs = self._periodic_runs
        for key in self._latency_active:
            meta = periodic_tasks.get(key)
            if meta is not None:
                run_id, _, _, _ = meta
                run = periodic_runs.get(run_id)
                if run is not None and int(run.get("next", 0)) < int(run.get("phase_end", run.get("total", 0))):
                    continue
            task = self._tasks[key]
            anchor = (task.first_service.value if task.first_service.present else None) if task.latency_from_first_service else task.event.started
            if anchor is not None and anchor + task.latency > self.now:
                horizon = min(horizon, anchor + task.latency)
        return horizon

    def _periodic_runs_snapshot(self) -> tuple[bool, int, _ActiveRuns]:
        """Single-pass summary over ``_periodic_runs`` avoiding repeated scans."""
        indexed = False
        total_slots = 0
        active_items: _ActiveRuns = []
        for run_id, run in self._periodic_runs.items():
            if run.get("indexed") or run.get("live_read_fold"):
                indexed = True
                break
            slots = run.get("slots")
            if slots:
                total_slots += len(slots)
                active_items.append((run_id, run, slots))
        if len(active_items) > 1:
            active_items.sort(key=_active_run_sort_key)
        return indexed, total_slots, active_items

    def _mark_periodic_epoch_stalled(self, detector: CycleDetector) -> None:
        """Record an O(1) stall latch for the current active periodic epoch."""
        self._periodic_epoch_is_stalled = True
        self._periodic_stalled_seq = self._sequence
        self._periodic_stalled_completed = self.completed_count
        self._periodic_stalled_runs_len = len(self._periodic_runs)
        self._periodic_stalled_detector = Slot.of(detector)
        self._periodic_stall_ext = self._external_completions
        self._periodic_last = EMPTY_SLOT
        self._periodic_clock_step = EMPTY_SLOT

    def _periodic_epoch_still_stalled(self) -> bool:
        """Return True in O(1) while the stalled periodic epoch has not transitioned."""
        if not self._periodic_epoch_is_stalled:
            return False
        runs = self._periodic_runs
        previous_detector = self._periodic_stalled_detector
        active_detector = self._periodic_detector
        same_detector = (
            previous_detector.value is active_detector.value
            if previous_detector.present and active_detector.present
            else previous_detector.present == active_detector.present
        )
        if not same_detector or self._external_completions != self._periodic_stall_ext:
            self._periodic_epoch_is_stalled = False
            return False
        if (self._sequence == self._periodic_stalled_seq
                and self.completed_count == self._periodic_stalled_completed
                and len(runs) == self._periodic_stalled_runs_len):
            return True
        epoch = self._periodic_stall_epoch
        if not epoch:
            self._periodic_epoch_is_stalled = False
            return False
        active_count = 0
        for run_id, p_ord, p_end in epoch:
            run = runs.get(run_id)
            if (run is None or not run.get("slots")
                    or run.get("phase_ordinal", 0) != p_ord
                    or run.get("phase_end", 0) != p_end):
                self._periodic_epoch_is_stalled = False
                return False
            active_count += 1
        if len(runs) != active_count:
            real_active = sum(1 for run in runs.values() if run.get("slots"))
            if real_active != active_count:
                self._periodic_epoch_is_stalled = False
                return False
        self._periodic_stalled_seq = self._sequence
        self._periodic_stalled_completed = self.completed_count
        self._periodic_stalled_runs_len = len(runs)
        return True

    def _periodic_epoch_stalled(self, detector: CycleDetector, active_items: _ActiveRuns) -> bool:
        """Return True once the active periodic epoch cannot match within ``max_lag``."""
        epoch_key = tuple(
            (run_id, run.get("phase_ordinal", 0), run.get("phase_end", 0))
            for run_id, run, _ in active_items
        )
        active_runs = max(1, len(epoch_key))
        miss_budget = _PERIODIC_EPOCH_MISS_MULTIPLIER * detector.history_limit
        any_retired = False
        next_sum = 0
        for _, run, _ in active_items:
            if int(run.get("finished", 0)) > 0:
                any_retired = True
            next_sum += int(run.get("next", 0))
        base_issue_limit = min(
            _MAX_PERIODIC_NO_ISSUE_STEPS,
            max(detector.max_lag, active_runs * _PERIODIC_NO_ISSUE_STEPS_PER_RUN),
        )
        issue_limit = (
            base_issue_limit
            if any_retired
            else _PERIODIC_COLD_ISSUE_MULTIPLIER * base_issue_limit
        )
        if (epoch_key != self._periodic_stall_epoch
                or self._external_completions != self._periodic_stall_ext):
            if (self._periodic_epoch_is_stalled
                    or self._periodic_stall_obs >= miss_budget
                    or self._periodic_no_issue_streak > issue_limit):
                self._periodic_last = EMPTY_SLOT
                self._periodic_clock_step = EMPTY_SLOT
            self._periodic_epoch_is_stalled = False
            self._periodic_stall_epoch = epoch_key
            self._periodic_stall_ext = self._external_completions
            self._periodic_stall_obs = 0
            self._periodic_last_next_sum = -1
            self._periodic_no_issue_streak = 0
        if (self._periodic_stall_obs >= miss_budget
                or self._periodic_no_issue_streak > issue_limit):
            self._mark_periodic_epoch_stalled(detector)
            return True
        if next_sum == self._periodic_last_next_sum:
            self._periodic_no_issue_streak += 1
            if self._periodic_no_issue_streak > issue_limit:
                self._mark_periodic_epoch_stalled(detector)
                return True
            return False
        self._periodic_last_next_sum = next_sum
        self._periodic_no_issue_streak = 0
        return False

    def _ensure_periodic_detector(self, active_runs: int) -> CycleDetector:
        """Return (or auto-size) the CycleDetector for the current active periodic run count."""
        active_runs = max(1, active_runs)
        required_lag = min(
            _MAX_PERIODIC_DETECTOR_LAG,
            max(_PERIODIC_BASE_MAX_LAG, active_runs * _PERIODIC_LAG_MULTIPLIER),
        )
        required_bytes = min(
            _MAX_PERIODIC_HISTORY_BYTES,
            max(
                _PERIODIC_BASE_HISTORY_BYTES,
                active_runs * _PERIODIC_HISTORY_BYTES_PER_RUN,
            ),
        )
        detector = (self._periodic_detector.value if self._periodic_detector.present else None)
        if detector is None:
            from ..engine_periodic.detector import CycleDetector

            detector = CycleDetector(
                max_lag=required_lag,
                history_bytes_limit=required_bytes,
            )
            self._periodic_detector = Slot.of(detector)
            self._periodic_detector_auto = True
        elif self._periodic_detector_auto and (
            detector.max_lag < required_lag
            or detector.history_bytes_limit < required_bytes
        ):
            from ..engine_periodic.detector import CycleDetector
            detector = CycleDetector(
                max_lag=max(detector.max_lag, required_lag),
                history_bytes_limit=max(detector.history_bytes_limit, required_bytes),
            )
            self._periodic_detector = Slot.of(detector)
            self._periodic_last = EMPTY_SLOT
        return detector

    def _periodic_wave_landmark(self, active_items: _ActiveRuns) -> _PeriodicLandmark:
        """Compute the issue-wave landmark (per-tile for 1 run; wave-aligned for >1 runs)."""
        stall_runs = max(1, len(self._periodic_stall_epoch))
        if stall_runs <= 1:
            return (self._periodic_stall_epoch, self._periodic_last_next_sum)
        wave_cursor: int | None = None
        for _, run, _ in active_items:
            nxt = int(run.get("next", 0))
            if (nxt < int(run.get("phase_end", run.get("total", 0)))
                    and (wave_cursor is None or nxt < wave_cursor)):
                wave_cursor = nxt
        if wave_cursor is None:
            wave_cursor = self._periodic_last_next_sum
        wave_bucket = self._periodic_last_next_sum // stall_runs
        return (self._periodic_stall_epoch, wave_cursor, wave_bucket)

    def _periodic_observe(self, stop_at: float) -> Slot[CycleSkip]:
        """Read-only periodic frontier observation on the settled Engine."""
        # A repeated service pattern cannot preserve individual event predecessors.
        if self.recording_execution:
            return EMPTY_SLOT
        if self._periodic_graph_snapshot_blocked():
            self._periodic_last = EMPTY_SLOT
            return EMPTY_SLOT
        if not self._periodic_runs:
            return EMPTY_SLOT
        if len(self._tasks) > _MAX_PERIODIC_LIVE_TASKS:
            return EMPTY_SLOT
        if len(self._periodic_runs) > _MAX_PERIODIC_RUNS:
            return EMPTY_SLOT
        indexed, total_slots, active_items = self._periodic_runs_snapshot()
        if indexed:
            # G1 selects an indexed catalog by absolute panel. The ordered
            # phase cursor and cycle correspondence are only proven for the
            # legacy ordered template; G3 owns an exact indexed preflight.
            # Until then the ordinary exact Engine advance is authoritative.
            self._periodic_last = EMPTY_SLOT
            self._periodic_detector = EMPTY_SLOT
            return EMPTY_SLOT
        # The detector validates the whole structural tuple recursively. Keep
        # this observation bounded to an active cohort that can actually be
        # compared; an oversized ordinary graph keeps the detailed Engine path
        # instead of paying O(live tasks) validation on every step.
        if total_slots > _MAX_PERIODIC_LIVE_SLOTS:
            return EMPTY_SLOT
        detector = self._ensure_periodic_detector(len(active_items))
        periods = detector.evidence_periods
        progressable = False
        for _, run, slots in active_items:
            end = int(run.get("phase_end", run.get("total", 0)))
            if end - int(run.get("next", 0)) > periods * len(slots):
                progressable = True
                break
        if not progressable:
            # No run can reach the next comparable period, so no skip is
            # possible here.  Keep the measured interval baseline: the next
            # real observation then aggregates this whole span exactly.
            return EMPTY_SLOT
        if self._periodic_epoch_stalled(detector, active_items):
            return EMPTY_SLOT
        previous = self._periodic_last
        if previous.present and self._external_completions > previous.value.external_completions:
            # Discard the crossed interval so the next observation can start
            # fresh once external completions settle.
            self._periodic_last = EMPTY_SLOT
            return EMPTY_SLOT
        stop_at = self._periodic_stop(stop_at)
        landmark = self._periodic_wave_landmark(active_items)
        clock_steps: Slot[list[float]] = EMPTY_SLOT
        if previous.present:
            clock_steps = previous.value.clock_steps
            clock = self._periodic_clock_step
            active_runs = max(1, len(self._periodic_stall_epoch))
            clock_step_limit = min(
                _MAX_PERIODIC_CLOCK_STEPS,
                max(detector.max_lag, active_runs * _PERIODIC_CLOCK_STEPS_PER_RUN),
            )
            if (clock_steps.present and len(clock_steps.value) < clock_step_limit
                    and clock.present and clock.value[0] == self.advance_steps == previous.value.advance_steps + 1
                    and not self._crossed_external_or_opaque(previous.value, stop_at)):
                clock_steps.value.append(clock.value[1])
            else:
                clock_steps = EMPTY_SLOT
            # A valid cycle must issue tiles. Observe full structural evidence
            # at issue landmarks and retain the arithmetic of intermediate steps.
            if landmark == previous.value.landmark:
                previous.value.clock_steps = clock_steps
                previous.value.advance_steps = self.advance_steps
                return EMPTY_SLOT
        from ..engine_periodic.frontier import Cursor, IntervalDelta, SettledFrontier
        epoch = self._memory_epoch()
        state = self._periodic_state(epoch)
        cursors = tuple(
            Cursor(run_id, run.get("phase_ordinal", 0),
                   run.get("phase_end", 0), run.get("next", 0),
                   run.get("finished", 0), run.get("slots", ()))
            for run_id, run in sorted(self._periodic_runs.items()))
        interval = None
        if previous.present and clock_steps.present and clock_steps.value:
            last = previous.value
            issued: dict[Hashable, tuple[int, int]] = {
                run_id: (run.get("next", 0) - last.runs.get(
                    run_id, (0, 0))[0],
                    run.get("finished", 0) - last.runs.get(
                    run_id, (0, 0))[1])
                for run_id, run in self._periodic_runs.items()
            }
            interval = IntervalDelta(
                dt=max(0.0, self.now - last.now),
                issued_retired_by_run=issued,
                sequence_count=max(0, self._sequence - last.sequence),
                service_by_resource=_counter_delta(self.serviced, last.serviced),
                busy_by_resource=_counter_delta(self.busy_ms, last.busy),
                deliveries_by_counter=_counter_delta(self.delivered, last.delivered),
                hbm_accounting=_counter_delta(self._hbm_accounting_serviced, last.hbm_accounting),
                clock_steps=tuple(clock_steps.value),
                allocation_event_count=max(
                    0, self.allocation_event_count
                    - last.allocation_event_count),
                per_unit_peaks={pool: amount for pool, amount in self.peak_allocated.items()},
                logical_completions=max(
                    0, self.completed_count - last.completed),
                crossed_external_or_opaque=False,
            )
        frame = SettledFrontier(
            now=self.now, epoch=epoch, normalized_state=state,
            cursors=cursors, sequence=self._sequence)
        skip = detector.observe(
            frame, interval, stop_at=stop_at)
        if skip is not None:
            self._periodic_epoch_is_stalled = False
            self._periodic_stall_obs = 0
            self._periodic_last_next_sum = -1
            self._periodic_no_issue_streak = 0
        else:
            self._periodic_stall_obs += 1
        self._periodic_last = Slot.of(_PeriodicObservation(
            now=self.now,
            sequence=self._sequence,
            serviced=dict(self.serviced),
            busy=dict(self.busy_ms),
            delivered=dict(self.delivered),
            hbm_accounting=dict(self._hbm_accounting_serviced),
            advance_steps=self.advance_steps,
            clock_steps=Slot.of([]),
            landmark=landmark,
            allocation_event_count=self.allocation_event_count,
            completed=self.completed_count,
            external_completions=self._external_completions,
            runs={run_id: (run.get("next", 0), run.get("finished", 0))
                  for run_id, run in self._periodic_runs.items()},
        ))
        return EMPTY_SLOT if skip is None else Slot.of(skip)

    def _apply_periodic_skip(self, skip: CycleSkip) -> None:
        """Apply one helper-approved skip to this Engine's live window.

        The helper's ``delta`` is per period; ``total_delta`` applies the exact
        cycle count. Public Event objects/sequences stay identical. Live tasks
        keep their remaining work (the frontier is homogeneous over the skipped
        cycles) but their start/release times advance by the skipped span;
        already completed predecessors keep their original completion time.
        """
        total = skip.total_delta()
        dt = float(total.dt)
        if dt < 0 or not math.isfinite(dt):
            raise ExecutionError("periodic_skip_period_invalid")
        start_before = self.now
        if skip.delta.clock_steps:
            next_now = _advance_periodic_clock_exact(self.now, skip.delta.clock_steps, skip.cycles)
            dt = next_now - start_before
        else:
            next_now = start_before + dt
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        wave_period_args = None
        if wave_rec is not None:
            per_cycle = skip.delta
            cycle_dt = per_cycle.dt
            cycle_count = skip.cycles
            svc_pat, ho_pat = wave_rec.extract_cycle_pattern(
                start_before - cycle_dt, start_before,
            )
            if svc_pat or ho_pat:
                wave_period_args = (start_before, cycle_dt, cycle_count, svc_pat, ho_pat)
            elif any(
                float(amt) > 0.0
                for amt in per_cycle.busy_by_resource.values()
            ):
                raise ExecutionError("periodic_skip_missing_proved_cycle_pattern")
        self.now = next_now
        if wave_rec is not None and wave_period_args is not None:
            a_ms, c_dt, c_cnt, svc_pat, ho_pat = wave_period_args
            wave_rec.on_period(
                a_ms, c_dt, c_cnt,
                template_id="periodic_skip", state_digest="skip",
                service_pattern=svc_pat, handoff_pattern=ho_pat,
            )
        seq_before = self._sequence
        self._sequence += int(total.sequence_count)
        if self._cohort_checked_seq == seq_before:
            self._cohort_checked_seq = self._sequence
        self.allocation_event_count += int(total.allocation_event_count)
        skipped_completions = int(total.logical_completions)
        self.completed_count += skipped_completions
        if self._trace_maxlen != 0 and skipped_completions > 0:
            self.trace_dropped += skipped_completions
        for resource, amount in dict(skip.delta.service_by_resource).items():
            if resource in self.serviced:
                self.serviced[resource] = _add_binary64_repeated(
                    self.serviced[resource], float(amount), skip.cycles,
                )
        for resource, amount in dict(skip.delta.busy_by_resource).items():
            if resource in self.busy_ms:
                self.busy_ms[resource] = _add_binary64_repeated(
                    self.busy_ms[resource], float(amount), skip.cycles,
                )
        for counters, delta in ((self.delivered, skip.delta.deliveries_by_counter),
                                (self._hbm_accounting_serviced, skip.delta.hbm_accounting)):
            for name, amount in delta.items():
                counters[name] = _add_binary64_repeated(
                    counters.get(name, 0.0), float(amount), skip.cycles,
                )
        for pool, peak in total.per_unit_peaks.items():
            if not isinstance(pool, str):
                raise ExecutionError(f"periodic_skip_pool_invalid:{pool!r}")
            self.peak_allocated[pool] = max(self.peak_allocated.get(pool, 0.0), peak)
        for correspondence in skip.correspondence.runs:
            run = self._periodic_runs.get(correspondence.run_id) if isinstance(correspondence.run_id, (int, str)) else None
            if run is None:
                continue
            run["phase_ordinal"] = correspondence.phase_ordinal
            run["phase_end"] = correspondence.phase_end_exclusive
            run["next"] = correspondence.next_issue_after
            run["finished"] = correspondence.retired_after
            offset = correspondence.tile_offset
            run["live_tiles"] = {
                tile + offset for tile in run.get("live_tiles", ())}
            run["retire_tiles"] = {
                seq: tile + offset
                for seq, tile in run.get("retire_tiles", {}).items()}
            run["slots"] = tuple(sorted(
                tile - correspondence.retired_after
                for tile in run["live_tiles"]))
        for sequence, (run_id, tile, ordinal, kind) in tuple(
                self._periodic_tasks.items()):
            run_match = next(
                (item for item in skip.correspondence.runs
                 if item.run_id == run_id), None)
            if run_match is not None:
                self._periodic_tasks[sequence] = (
                    run_id, tile + run_match.tile_offset, ordinal, kind)
        skipped_runs = {
            item.run_id
            for item in skip.correspondence.runs
            if item.tile_offset != 0
        }
        for key, (run_id, _, _, _) in self._periodic_tasks.items():
            if run_id not in skipped_runs:
                continue
            task = self._tasks[key]
            if task.event.started is not None:
                task.event.started += dt
            if task.first_service.present:
                task.first_service = Slot.of(task.first_service.value + dt)
            if task.ready_at.present:
                task.ready_at = Slot.of(task.ready_at.value + dt)
        self._periodic_last = EMPTY_SLOT

    def _is_live_fold_task(self, key: int, task: _Task) -> bool:
        """Return True when ``task`` belongs to an active live-read-fold periodic run."""
        for run_id, run in self._periodic_runs.items():
            if run.get("live_read_fold") and self._live_task_meta(key, task, {run_id}).present:
                return True
        return False

    def _live_task_meta(
        self, key: int, task: _Task, skipped_runs: set[_RunId],
    ) -> Slot[_PeriodicTask]:
        """Resolve ``(run_id, tile, ordinal, kind)`` for tracked or prefix-owned live-fold tasks."""
        meta = self._periodic_tasks.get(key)
        if meta is not None:
            run_id, _, _, _ = meta
            return Slot.of(meta) if run_id in skipped_runs else EMPTY_SLOT
        ev_name = task.event.name
        for run_id in skipped_runs:
            run = self._periodic_runs.get(run_id)
            prefix = run.get("name_prefix") if run is not None else None
            if prefix and ev_name.startswith(prefix):
                rest = ev_name[len(prefix):]
                if rest.startswith("p"):
                    sep = rest.find(":")
                    if sep > 1 and rest[1:sep].isdigit():
                        return Slot.of((run_id, int(rest[1:sep]), 0, rest[sep + 1:]))
        return EMPTY_SLOT

    def _live_frontier_exact_signature(self, skipped_runs: set[_RunId]) -> tuple[Hashable, ...]:
        """Exact bitwise structural frontier (NO float rounding) for live-read plateau cuts."""
        now = self.now
        periodic_runs = self._periodic_runs
        entries = []
        for key, task in self._tasks.items():
            meta = self._live_task_meta(key, task, skipped_runs)
            if not meta.present:
                return ()
            run_id, tile, ordinal, kind = meta.value
            run = periodic_runs.get(run_id)
            if run is None:
                return ()
            finished = int(run.get("finished", 0))
            tkey = (run_id, tile - finished, ordinal, kind)
            rem_t = tuple(sorted((k, v.hex()) for k, v in task.remaining.items() if v > 0.0))
            caps_t = tuple(sorted((k, float(v).hex()) for k, v in task.caps.items()))
            pl_t = tuple(sorted(task.placement.items()))
            acq_t = tuple((a.pool, a.size, a.units) for a in task.acquire)
            free_t = tuple((a.pool, a.size, a.units) for a in task.free)
            deliv_t = tuple((k, float(v).hex()) for k, v in task.deliveries)
            rel_hex = (task.release - now).hex() if task.release > now else "0"
            entries.append((
                tkey, rem_t, task.waiting, rel_hex, float(task.latency).hex(),
                task.priority, caps_t, pl_t, task.coupled, task.owner,
                acq_t, free_t, deliv_t, task.cohort_size,
            ))
        entries.sort()
        rates_sig = tuple(sorted(
            (name, float(res.rate).hex(), res.units) for name, res in self.resources.items()
        ))
        alloc_sig, pool_sig, grant_sig = self._allocation_frontier()
        return (tuple(entries), rates_sig, alloc_sig, pool_sig, grant_sig)

    def _live_read_skip_check_frontier(
        self, skip: CycleSkip, skipped_runs: set[_RunId], eff_stop: float,
    ) -> tuple[bool, float]:
        """Validate live tasks, releases, callbacks, targets, and run cursors before committing."""
        if (self._trace_maxlen != 0
                or self._wave_recorder.present
                or self._observers
                or self._inflight_l2_fills
                or self._inflight_writebacks):
            return False, eff_stop
        active_until = self._active_until
        safe_targets = self._live_skip_safe_targets
        for ev in active_until:
            if ev.done:
                return False, eff_stop
            if ev.sequence in self._tasks or ev.sequence not in safe_targets:
                return False, eff_stop
        for when, key in self._releases:
            task = self._tasks.get(key)
            if task is None or not self._live_task_meta(key, task, skipped_runs).present:
                if when <= self.now:
                    return False, eff_stop
                eff_stop = min(eff_stop, when)
        for key, task in self._tasks.items():
            if self._live_task_meta(key, task, skipped_runs).present:
                if task.callback.present and not task.native_hook:
                    return False, eff_stop
                continue
            if task.waiting > 0:
                if task.pending_preds.present and any(
                    (pt := self._tasks.get(ev.sequence)) is not None
                    and self._live_task_meta(ev.sequence, pt, skipped_runs).present
                    for ev in task.pending_preds.value
                ):
                    return False, eff_stop
                continue
            if (task.event.started is not None and not task.remaining
                    and task.release > eff_stop
                    and (self.now >= task.event.started + task.latency or task.event.started + task.latency > eff_stop)):
                continue
            if bool(task.remaining) or bool(task.acquire) or bool(task.free) or task.callback.present:
                return False, eff_stop
        return True, eff_stop

    def _try_apply_live_read_skip(
        self,
        skip: CycleSkip,
        view: AdmissionMemoryView,
        completions: tuple[tuple[MemoryAccessPattern, int], ...],
        *,
        stop_at: float,
    ) -> bool:
        """Atomically apply a bounded, bitwise-exact live-read skip over a warm L2 plateau.

        [Cohesive-Pipeline] Validates scheduler/L2/interference guards, bounds cycles by
        ``stop_at`` and ``view.max_folded_read_periods``, replays binary64 counters
        without multiplication drift, and commits Engine + L2 atomically or resumes untouched.
        """
        from ..engine_periodic.frontier import CycleSkip
        from .l2_residency import AdmissionMemoryView

        if (not isinstance(skip, CycleSkip)
                or not isinstance(view, AdmissionMemoryView)
                or not completions
                or isinstance(stop_at, bool)
                or not isinstance(stop_at, (int, float))
                or math.isnan(stop_at)
                or stop_at < self.now):
            return False
        if skip.delta.crossed_external_or_opaque or skip.cycles < 1:
            return False
        for pattern, _ in completions:
            if view.pending_writebacks(pattern.die):
                return False
        skipped_runs = {
            item.run_id for item in skip.correspondence.runs
            if item.tile_offset != 0 and isinstance(item.run_id, (int, str))
        }
        if not skipped_runs:
            return False
        eff_stop = min(float(stop_at), self._active_horizon, self._periodic_stop(float(stop_at)))
        ok, eff_stop = self._live_read_skip_check_frontier(skip, skipped_runs, eff_stop)
        if not ok or eff_stop <= self.now:
            return False
        max_by_phase = skip.cycles
        for corr in skip.correspondence.runs:
            run = self._periodic_runs.get(corr.run_id) if isinstance(corr.run_id, (int, str)) else None
            if run is None:
                return False
            if (int(run.get("phase_ordinal", 0)) != corr.phase_ordinal
                    or int(run.get("phase_end", 0)) != corr.phase_end_exclusive
                    or int(run.get("next", 0)) != corr.next_issue_before
                    or int(run.get("finished", 0)) != corr.retired_before):
                return False
            stride = int(skip.tile_strides_by_run[corr.run_id]) if corr.run_id in skip.tile_strides_by_run else 0
            if stride > 0:
                rem_tiles = corr.phase_end_exclusive - corr.next_issue_before
                if rem_tiles < stride:
                    return False
                max_by_phase = min(max_by_phase, rem_tiles // stride)
        clock_steps = tuple(skip.delta.clock_steps)
        max_by_time = _max_cycles_within_stop(self.now, clock_steps, skip.period, skip.cycles, eff_stop)
        limit = min(skip.cycles, max_by_phase, max_by_time)
        if limit <= 0:
            return False
        admitted = view.max_folded_read_periods(completions, limit=limit)
        if admitted <= 0:
            return False
        start_before = self.now
        next_now = (
            _advance_periodic_clock_exact(start_before, clock_steps, admitted)
            if clock_steps else _add_binary64_repeated(start_before, skip.period, admitted)
        )
        if not math.isfinite(next_now) or next_now < start_before or next_now > eff_stop:
            return False
        dt = next_now - start_before
        step_vecs = self._live_skip_step_vectors
        svc_steps = step_vecs.get("serviced", {}) if step_vecs else {}
        busy_steps = step_vecs.get("busy_ms", {}) if step_vecs else {}
        deliv_steps = step_vecs.get("delivered", {}) if step_vecs else {}
        hbm_steps = step_vecs.get("hbm_accounting", {}) if step_vecs else {}
        new_serviced = {
            r: (
                _add_binary64_step_sequence(self.serviced[r], svc_steps[r], admitted)
                if r in svc_steps else _add_binary64_repeated(self.serviced[r], float(amt), admitted)
            )
            for r, amt in dict(skip.delta.service_by_resource).items() if r in self.serviced
        }
        new_busy = {
            r: (
                _add_binary64_step_sequence(self.busy_ms[r], busy_steps[r], admitted)
                if r in busy_steps else _add_binary64_repeated(self.busy_ms[r], float(amt), admitted)
            )
            for r, amt in dict(skip.delta.busy_by_resource).items() if r in self.busy_ms
        }
        new_delivered = {
            k: (
                _add_binary64_step_sequence(self.delivered.get(k, 0.0), deliv_steps[k], admitted)
                if k in deliv_steps else _add_binary64_repeated(self.delivered.get(k, 0.0), float(amt), admitted)
            )
            for k, amt in dict(skip.delta.deliveries_by_counter).items()
        }
        new_hbm = {
            k: (
                _add_binary64_step_sequence(self._hbm_accounting_serviced.get(k, 0.0), hbm_steps[k], admitted)
                if k in hbm_steps else _add_binary64_repeated(self._hbm_accounting_serviced.get(k, 0.0), float(amt), admitted)
            )
            for k, amt in dict(skip.delta.hbm_accounting).items()
        }
        # Atomic commit: L2 first (already validated by max_folded_read_periods), then Engine state.
        view.commit_folded_read_periods(completions, count=admitted)
        self.now = next_now
        seq_before = self._sequence
        self._sequence += int(skip.seq_stride) * admitted
        if self._cohort_checked_seq == seq_before:
            self._cohort_checked_seq = self._sequence
        self.allocation_event_count += int(skip.delta.allocation_event_count) * admitted
        self.completed_count += int(skip.delta.logical_completions) * admitted
        for r, val in new_serviced.items():
            self.serviced[r] = val
        for r, val in new_busy.items():
            self.busy_ms[r] = val
        for k, val in new_delivered.items():
            self.delivered[k] = val
        for k, val in new_hbm.items():
            self._hbm_accounting_serviced[k] = val
        for pool, peak in skip.delta.per_unit_peaks.items():
            if not isinstance(pool, str):
                raise ExecutionError(f"periodic_skip_pool_invalid:{pool!r}")
            self.peak_allocated[pool] = max(self.peak_allocated.get(pool, 0.0), peak)
        offsets_by_run: dict[Hashable, int] = {}
        for corr in skip.correspondence.runs:
            run = self._periodic_runs.get(corr.run_id) if isinstance(corr.run_id, (int, str)) else None
            if run is None:
                continue
            stride = int(skip.tile_strides_by_run[corr.run_id]) if corr.run_id in skip.tile_strides_by_run else 0
            offset = stride * admitted
            offsets_by_run[corr.run_id] = offset
            run["next"] = corr.next_issue_before + offset
            run["finished"] = corr.retired_before + offset
            run["live_tiles"] = {tile + offset for tile in run.get("live_tiles", ())}
            run["retire_tiles"] = {seq: tile + offset for seq, tile in run.get("retire_tiles", {}).items()}
            run["slots"] = tuple(sorted(tile - run["finished"] for tile in run["live_tiles"]))
            on_commit = run.get("on_live_skip_commit")
            if callable(on_commit):
                on_commit(admitted)
        for key, task in tuple(self._tasks.items()):
            meta = self._live_task_meta(key, task, skipped_runs)
            if not meta.present:
                continue
            run_id, tile, ordinal, kind = meta.value
            run_offset = offsets_by_run.get(run_id)
            if run_offset:
                self._periodic_tasks[key] = (run_id, tile + run_offset, ordinal, kind)
            if task.event.started is not None:
                task.event.started += dt
            if task.first_service.present:
                task.first_service = Slot.of(task.first_service.value + dt)
            if task.ready_at.present:
                task.ready_at = Slot.of(task.ready_at.value + dt)
        self._periodic_last = EMPTY_SLOT
        self._live_read_skips_applied += 1
        self._live_read_skip_last_cycles = admitted
        return True

    def _observe_live_read_fold(self, horizon: float) -> bool:
        """Check active live-read periodic runs for an exact bitwise plateau skip."""
        live_runs = [
            (rid, run) for rid, run in self._periodic_runs.items() if run.get("live_read_fold")
        ]
        if len(live_runs) != 1 or len(self._periodic_runs) != 1:
            self._live_read_step_rec = EMPTY_SLOT
            return False
        run_id, run = live_runs[0]
        if not run.get("plateau_eligible", False):
            self._live_read_step_rec = EMPTY_SLOT
            return False
        landmark = (int(run.get("finished", 0)), int(run.get("next", 0)))
        prev = run.get("_fold_prev")
        view: AdmissionMemoryView = run["view"]
        die = run.get("die")
        die_filter = Slot.of(die) if isinstance(die, int) else EMPTY_SLOT
        if prev is None:
            sig = self._live_frontier_exact_signature({run_id})
            if not sig:
                self._live_read_step_rec = EMPTY_SLOT
                return False
            self._live_read_step_rec = Slot.of({"clock": [], "serviced": {}, "busy_ms": {}, "delivered": {}, "hbm_accounting": {}})
            run["_fold_prev"] = (
                landmark, sig, self.now, self._sequence,
                self.allocation_event_count, self.completed_count,
                self._external_completions, dict(self.serviced), dict(self.busy_ms),
                dict(self.delivered), dict(self._hbm_accounting_serviced),
                view.residency_fingerprint(die_filter),
            )
            run["period_completions"].clear()
            if "obs_records" in run:
                run["obs_records"].clear()
            return False
        if landmark == prev[0]:
            return False
        if (self._external_completions != prev[6]
                or not run.get("plateau_eligible", False)
                or not self._live_read_step_rec.present):
            run.pop("_fold_prev", None)
            self._live_read_step_rec = EMPTY_SLOT
            return False
        rec = self._live_read_step_rec.value if self._live_read_step_rec.present else None
        sig = self._live_frontier_exact_signature({run_id})
        fp = view.residency_fingerprint(die_filter)
        p_issued = landmark[1] - prev[0][1]
        p_retired = landmark[0] - prev[0][0]
        obs_comps = tuple(run["period_completions"])
        if (sig and sig == prev[1] and fp == prev[11]
                and p_issued > 0 and p_issued == p_retired
                and rec["clock"] and obs_comps):
            rem_cycles = (int(run["phase_end"]) - landmark[1]) // p_issued
            dt_obs = self.now - prev[2]
            seq_stride = self._sequence - prev[3]
            if rem_cycles >= 1 and dt_obs > 0.0 and seq_stride >= 1 and self._try_commit_observed_live_fold(
                run_id, run, prev, landmark, p_issued, p_retired, rem_cycles,
                dt_obs, seq_stride, rec, obs_comps, view, horizon,
            ):
                return True
        if sig:
            self._live_read_step_rec = Slot.of({"clock": [], "serviced": {}, "busy_ms": {}, "delivered": {}, "hbm_accounting": {}})
            run["_fold_prev"] = (
                landmark, sig, self.now, self._sequence,
                self.allocation_event_count, self.completed_count,
                self._external_completions, dict(self.serviced), dict(self.busy_ms),
                dict(self.delivered), dict(self._hbm_accounting_serviced), fp,
            )
            run["period_completions"].clear()
            if "obs_records" in run:
                run["obs_records"].clear()
        else:
            run.pop("_fold_prev", None)
            self._live_read_step_rec = EMPTY_SLOT
        return False

    def _try_commit_observed_live_fold(
        self, run_id: _RunId, run: _PeriodicRun, prev: _LiveFoldBaseline,
        landmark: tuple[int, int], p_issued: int, p_retired: int, rem_cycles: int,
        dt_obs: float, seq_stride: int, rec: _LiveStepRecord,
        obs_comps: tuple[tuple[MemoryAccessPattern, int], ...],
        view: AdmissionMemoryView, horizon: float,
    ) -> bool:
        from ..engine_periodic.frontier import (
            CycleCorrespondence,
            CycleSkip,
            IntervalDelta,
            RunCorrespondence,
            WindowTile,
        )

        shifted_comps = tuple(
            (
                replace(
                    pat,
                    runs=replace(
                        pat.runs,
                        runs=(replace(pat.runs.runs[0], base_byte=pat.runs.runs[0].base_byte + disp),),
                    ),
                ),
                disp,
            )
            for pat, disp in obs_comps
        )
        delta = IntervalDelta(
            dt=dt_obs,
            issued_retired_by_run={run_id: (p_issued, p_retired)},
            sequence_count=seq_stride,
            service_by_resource=_counter_delta(self.serviced, prev[7]),
            busy_by_resource=_counter_delta(self.busy_ms, prev[8]),
            deliveries_by_counter=_counter_delta(self.delivered, prev[9]),
            hbm_accounting=_counter_delta(self._hbm_accounting_serviced, prev[10]),
            clock_steps=tuple(rec["clock"]),
            allocation_event_count=max(0, self.allocation_event_count - prev[4]),
            per_unit_peaks={pool: amount for pool, amount in self.peak_allocated.items()},
            logical_completions=max(0, self.completed_count - prev[5]),
            crossed_external_or_opaque=False,
        )
        offset = rem_cycles * p_issued
        offsets: dict[Hashable, int] = {run_id: offset}
        corr = CycleCorrespondence(
            runs=(RunCorrespondence(
                run_id=run_id, phase_ordinal=int(run.get("phase_ordinal", 0)),
                phase_end_exclusive=int(run["phase_end"]),
                next_issue_before=landmark[1], next_issue_after=landmark[1] + offset,
                retired_before=landmark[0], retired_after=landmark[0] + offset,
                tile_offset=offset, finished_offset=offset,
            ),),
            window=tuple(WindowTile(run_id, t, t + offset) for t in sorted(run.get("live_tiles", set()))),
            event_sequence_offset=rem_cycles * seq_stride,
            tile_offset_by_run=offsets,
        )
        skip = CycleSkip(
            cycles=rem_cycles, period=dt_obs,
            tile_strides_by_run={run_id: p_issued},
            seq_stride=seq_stride, delta=delta, correspondence=corr,
        )
        self._live_skip_step_vectors = {
            "serviced": {row: tuple(values) for row, values in rec["serviced"].items()},
            "busy_ms": {row: tuple(values) for row, values in rec["busy_ms"].items()},
            "delivered": {row: tuple(values) for row, values in rec["delivered"].items()},
            "hbm_accounting": {row: tuple(values) for row, values in rec["hbm_accounting"].items()},
        }
        try:
            applied = self._try_apply_live_read_skip(skip, view, shifted_comps, stop_at=horizon)
        finally:
            self._live_skip_step_vectors = {}
        if applied:
            run.pop("_fold_prev", None)
            run["period_completions"].clear()
            self._live_read_step_rec = EMPTY_SLOT
            return True
        return False

    def _sync_cohort_active(self) -> int:
        """O(min(|active|, |live_cohorts|)) amortized count of active ``cohort_size > 1`` tasks."""
        cur_seq = self._sequence
        prev_seq = self._cohort_checked_seq
        live = self._cohort_live_seqs
        tasks = self._tasks
        if cur_seq > prev_seq:
            if prev_seq == 0 or (cur_seq - prev_seq) > len(tasks):
                for seq, active_task in tasks.items():
                    if active_task.cohort_size > 1:
                        live.add(seq)
            else:
                for seq in range(prev_seq + 1, cur_seq + 1):
                    task = tasks.get(seq)
                    if task is not None and task.cohort_size > 1:
                        live.add(seq)
            self._cohort_checked_seq = cur_seq
        if not live:
            self._cohort_active = 0
            return 0
        active = self._active
        if not active:
            self._cohort_active = 0
            return 0
        if len(live) > _COHORT_PRUNE_FACTOR * len(tasks):
            live.intersection_update(tasks)
            if not live:
                self._cohort_active = 0
                return 0
        if len(active) <= len(live):
            count = 0
            for seq in active:
                if tasks[seq].cohort_size > 1:
                    count += 1
            self._cohort_active = count
            return count
        stale: list[int] = []
        added: list[int] = []
        count = 0
        for seq in live:
            task = tasks.get(seq)
            if task is None:
                stale.append(seq)
                continue
            if seq in active:
                count += 1
            children = task.split_children
            if not children:
                continue
            for child_ev in children:
                cseq = child_ev.sequence
                if cseq in live:
                    continue
                child_task = tasks.get(cseq)
                if child_task is not None and child_task.cohort_size > 1:
                    added.append(cseq)
                    if cseq in active:
                        count += 1
        if stale:
            live.difference_update(stale)
        if added:
            live.update(added)
        self._cohort_active = count
        return count

    def _rates(
        self,
        *,
        owner_rates_out: Slot[_OwnerRates] = EMPTY_SLOT,
    ) -> dict[str, dict[int, float]]:
        return component_rates(
            self.resources, self._tasks, self._active,
            coupled_solver=Slot.of(_solve_coupled),
            single_solver=Slot.of(_solve_coupled_single),
            pair_solver=Slot.of(_component_pair_rates),
            coupled_active=self._coupled_active,
            placed_active=self._placed_active,
            allow_native=self._accel.present,
            owner_rates_out=owner_rates_out)

    @memoized_operation
    def advance(
        self, *, until: Sequence[Event] = (), horizon: float = math.inf,
        first: bool = True, max_steps: Slot[int] = EMPTY_SLOT,
    ) -> tuple[Event, ...]:
        """[Cohesive-Pipeline] Advance to a target completion or arrival without skipping releases."""
        if self._accel.present and self._accel.value.applying:
            raise ExecutionError("reentrant_native_call")
        if horizon < self.now:
            raise ExecutionError("time_cannot_move_backwards")
        if max_steps.present:
            limit = max_steps.value
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
                raise ExecutionError("max_steps_invalid")
        until_tuple = tuple(until)
        n_until = len(until_tuple)
        until_one = until_tuple[0] if n_until == 1 else None
        until_pair = Slot.of((until_tuple[0], until_tuple[1])) if n_until == 2 else EMPTY_SLOT
        self.advance_calls += 1
        steps = 0
        active = self._active
        tasks = self._tasks
        releases = self._releases
        latency_active = self._latency_active
        busy_ms = self.busy_ms
        serviced = self.serviced
        completable = self._completable
        completable_seen = self._completable_seen
        resources = self.resources
        pair_cache = self._pair_rate_cache
        _settle = self._settle
        _step_solo_fast = self._step_solo_fast
        prev_until = self._active_until
        prev_horizon = self._active_horizon
        self._active_until = until_tuple
        self._active_horizon = horizon
        try:
            while True:
                if (steps & DEADLINE_POLL_MASK) == 0 and ACTIVE_DEADLINE_MONO.get().present:
                    check_active_deadline()
                accel = self._accel.value if self._accel.present else None
                if accel is not None and accel.start_conflict(self, until_tuple):
                    accel.disable(self, "start_boundary")
                    accel.made_progress = True
                _settle()
                if until_one is not None:
                    if until_one.time is not None:
                        return until_tuple
                    complete: tuple[Event, ...] = ()
                elif n_until:
                    complete, reached = _completed_targets(until_tuple, until_pair, first)
                    if reached:
                        return complete
                else:
                    complete = ()
                now = self.now
                if self._deferred_wave_hooks:
                    if now >= horizon:
                        return complete
                    hooks = tuple(self._deferred_wave_hooks)
                    self._deferred_wave_hooks.clear()
                    for hook in hooks:
                        hook()
                    continue
                if not tasks and self._promises:
                    raise ExecutionError("execution_has_unresolved_programs")
                if not tasks or now >= horizon:
                    return complete
                if max_steps.present and steps >= max_steps.value:
                    raise ExecutionError("execution_step_budget_exhausted")
                if (self._placed_active or self._fifo_live) and self._sync_cohort_active():
                    self._settle_asymmetric_cohorts()
                periodic_stalled = False
                if self._periodic_runs:
                    if self._observe_live_read_fold(horizon):
                        steps += 1
                        continue
                    if self._periodic_epoch_still_stalled():
                        periodic_stalled = True
                    else:
                        skipped = self._periodic_observe(horizon)
                        if skipped.present:
                            self._apply_periodic_skip(skipped.value)
                            steps += 1
                            continue
                        periodic_stalled = self._periodic_epoch_is_stalled
                accel = self._accel.value if self._accel.present else None
                if (accel is not None and not self._live_read_step_rec.present
                        and (self._native_seqs or accel.pending or accel.made_progress)):
                    consumed = accel.advance_epoch(
                        self, horizon,
                        (max_steps.value - steps) if max_steps.present else _NATIVE_EPOCH_STEP_LIMIT,
                        until_tuple)
                    if consumed:
                        steps += consumed
                        continue
                    if accel.made_progress:
                        continue
                if ((not self._periodic_runs or periodic_stalled) and not self._live_read_step_rec.present
                        and (not active or (math.isinf(horizon) and not self._service_anchor.present))):
                    n_act = len(active)
                    if n_act == 0:
                        dt = horizon - now
                        if releases:
                            rel_dt = releases[0][0] - now
                            if rel_dt < dt:
                                dt = rel_dt
                        if not math.isfinite(dt):
                            names = ",".join(t.event.name for t in tasks.values())
                            raise ExecutionError(f"execution_stalled:{names[:_STALL_NAME_LIMIT]}")
                        next_time = now + dt
                        if dt > 0 and next_time == now:
                            next_time = math.nextafter(now, math.inf)
                        self.advance_steps += 1
                        steps += 1
                        self.now = next_time
                        continue
                    solo_key = 0
                    solo_task = None
                    if n_act == 1:
                        solo_key = next(iter(active))
                        solo_task = tasks[solo_key]
                    elif n_act == 2:
                        k0, k1 = sorted(active)
                        t0, t1 = tasks[k0], tasks[k1]
                        rem0, rem1 = t0.remaining, t1.remaining
                        if not rem0:
                            solo_key, solo_task = k1, t1
                        elif not rem1:
                            solo_key, solo_task = k0, t0
                        elif (t0.priority == t1.priority
                              and _fast_eligible_task(resources, t0)
                              and _fast_eligible_task(resources, t1)):
                            next_pair = self._step_active_pair(
                                k0, t0, k1, t1, now, horizon, releases, latency_active,
                                tasks, resources, pair_cache, self._wave_recorder)
                            if next_pair.present:
                                self.advance_steps += 1
                                steps += 1
                                self.now = next_pair.value
                                continue
                    elif n_act == _TRIPLE_ACTIVE_COUNT:
                        next_triple = self._step_active_triple(
                            active, now, horizon, releases, latency_active, tasks,
                            resources, self._wave_recorder)
                        if next_triple.present:
                            self.advance_steps += 1
                            steps += 1
                            self.now = next_triple.value
                            continue
                    if solo_task is not None and _fast_eligible_task(resources, solo_task):
                        next_solo = _step_solo_fast(solo_key, solo_task, now, horizon)
                        if next_solo.present:
                            if solo_task.hbm_accounting:
                                _sync_task_hbm_accounting(self, solo_task)
                            if solo_task.deliveries:
                                self._update_task_deliveries(solo_task)
                            self.advance_steps += 1
                            steps += 1
                            self.now = next_solo.value
                            continue
                next_time = self._step_shared_service(
                    now, horizon, releases, latency_active, tasks, busy_ms, serviced,
                    completable, completable_seen)
                self.advance_steps += 1
                steps += 1
                self.now = next_time
        finally:
            self._active_until = prev_until
            self._active_horizon = prev_horizon

    def _step_active_pair(
        self, k0: int, t0: _Task, k1: int, t1: _Task,
        now: float, horizon: float, releases: Sequence[tuple[float, int]], latency_active: set[int],
        tasks: Mapping[int, _Task], resources: _Resources, pair_cache: _PairCache,
        wave_rec: Slot[EngineObserver],
    ) -> Slot[float]:
        rem0, rem1 = t0.remaining, t1.remaining
        if t0.coupled != t1.coupled and any(name in rem1 for name in rem0):
            # The mixed fast plan visits the coupled row first. Shared rows
            # use the canonical sequence order across both types of consumer.
            return EMPTY_SLOT
        p0 = t0.prepared.value if t0.prepared.present else None
        p1 = t1.prepared.value if t1.prepared.present else None
        if (p0 is not None and p1 is not None
                and not t0.service and not t1.service
                and len(rem0) == len(p0.demand)
                and len(rem1) == len(p1.demand)):
            hit = pair_cache.get((id(p0), id(p1)))
            if hit is not None and hit[0] is p0 and hit[1] is p1:
                cplan = hit[2]
                if isinstance(cplan, tuple):
                    if (cplan[0] != _CACHED_MIXED_PLAN_KIND
                            or (rem1 if cplan[1] else rem0)[cplan[3]] == cplan[6]):
                        dt = _stop_window(now, horizon, releases, latency_active, tasks)
                        watched = (
                            ((k0, t0, dict(t0.service)), (k1, t1, dict(t1.service)))
                            if (wave_rec.present or t0.deliveries or t1.deliveries
                                or t0.hbm_accounting or t1.hbm_accounting) else ()
                        )
                        next_time = self._step_cached_pair(cplan, k0, t0, k1, t1, now, dt)
                        if watched:
                            self._emit_fast_step_observers(wave_rec, watched, now, next_time)
                        return Slot.of(next_time)
                    cp_fast = _solve_fast_pair(resources, k0, t0, k1, t1)
                elif cplan is _PairPlanMiss.UNCACHEABLE:
                    cp_fast = _solve_fast_pair(resources, k0, t0, k1, t1)
                else:
                    cp_fast = EMPTY_SLOT
            else:
                cp_fast = _solve_fast_pair(resources, k0, t0, k1, t1)
                self._cache_pair_plan(p0, p1, t0, cp_fast)
        else:
            cp_fast = _solve_fast_pair(resources, k0, t0, k1, t1)
        if cp_fast.present:
            dt = _stop_window(now, horizon, releases, latency_active, tasks)
            watched = (
                ((k0, t0, dict(t0.service)), (k1, t1, dict(t1.service)))
                if (wave_rec.present or t0.deliveries or t1.deliveries
                    or t0.hbm_accounting or t1.hbm_accounting) else ()
            )
            next_time = self._step_pair_fast(cp_fast.value, now, dt)
            if watched:
                self._emit_fast_step_observers(wave_rec, watched, now, next_time)
            return Slot.of(next_time)
        return EMPTY_SLOT

    def _step_active_triple(
        self, active: set[int], now: float, horizon: float, releases: Sequence[tuple[float, int]],
        latency_active: set[int], tasks: Mapping[int, _Task], resources: _Resources,
        wave_rec: Slot[EngineObserver],
    ) -> Slot[float]:
        k0, k1, k2 = sorted(active)
        t0, t1, t2 = tasks[k0], tasks[k1], tasks[k2]
        rem0, rem1, rem2 = t0.remaining, t1.remaining, t2.remaining
        if not (t0.priority == t1.priority == t2.priority
                    and _fast_eligible_task(resources, t0)
                    and _fast_eligible_task(resources, t1)
                    and _fast_eligible_task(resources, t2)):
            return EMPTY_SLOT
        watched: tuple[_TaskService, ...]
        if not rem0 or not rem1 or not rem2:
            if not rem0:
                ka, ta, kb, tb = k1, t1, k2, t2
            elif not rem1:
                ka, ta, kb, tb = k0, t0, k2, t2
            else:
                ka, ta, kb, tb = k0, t0, k1, t1
            cp_fast = _solve_fast_pair(resources, ka, ta, kb, tb)
            if cp_fast.present:
                dt = _stop_window(now, horizon, releases, latency_active, tasks)
                watched = (
                    ((ka, ta, dict(ta.service)), (kb, tb, dict(tb.service)))
                    if (wave_rec.present or ta.deliveries or tb.deliveries
                        or ta.hbm_accounting or tb.hbm_accounting) else ()
                )
                next_time = self._step_pair_fast(cp_fast.value, now, dt)
                if watched:
                    self._emit_fast_step_observers(wave_rec, watched, now, next_time)
                return Slot.of(next_time)
            return EMPTY_SLOT
        ks, ts = 0, None
        if not t0.coupled and len(rem0) == 1:
            rcand = next(iter(rem0))
            if rcand not in rem1 and rcand not in rem2:
                ks, ts, rs = k0, t0, rcand
                ka, ta, kb, tb = k1, t1, k2, t2
        if ts is None and not t1.coupled and len(rem1) == 1:
            rcand = next(iter(rem1))
            if rcand not in rem0 and rcand not in rem2:
                ks, ts, rs = k1, t1, rcand
                ka, ta, kb, tb = k0, t0, k2, t2
        if ts is None and not t2.coupled and len(rem2) == 1:
            rcand = next(iter(rem2))
            if rcand not in rem0 and rcand not in rem1:
                ks, ts, rs = k2, t2, rcand
                ka, ta, kb, tb = k0, t0, k1, t1
        if ts is not None:
            cp_fast = _solve_fast_pair(resources, ka, ta, kb, tb)
            if cp_fast.present:
                prep_s = ts.prepared.value if ts.prepared.present else None
                if prep_s is not None and prep_s.solo_rates:
                    rate_s = prep_s.solo_rates[rs]
                else:
                    res_s = resources[rs]
                    if res_s.policy == "fifo":
                        rate_s = res_s.rate
                    elif ts.placement and rs in ts.placement:
                        rate_s = res_s.rate / res_s.units * len(ts.placement[rs])
                    else:
                        rate_s = res_s.rate
                    if ts.caps and rs in ts.caps and ts.caps[rs] < rate_s:
                        rate_s = ts.caps[rs]
                dt = _stop_window(now, horizon, releases, latency_active, tasks)
                watched = (
                    ((ka, ta, dict(ta.service)), (kb, tb, dict(tb.service)),
                     (ks, ts, dict(ts.service)))
                    if (wave_rec.present or ta.deliveries or tb.deliveries or ts.deliveries
                        or ta.hbm_accounting or tb.hbm_accounting or ts.hbm_accounting) else ()
                )
                next_time = self._step_pair_fast(cp_fast.value, now, dt, ks, ts, rs, rate_s)
                if watched:
                    self._emit_fast_step_observers(wave_rec, watched, now, next_time)
                return Slot.of(next_time)
        return EMPTY_SLOT

    def _step_shared_service(
        self, now: float, horizon: float, releases: Sequence[tuple[float, int]],
        latency_active: set[int], tasks: Mapping[int, _Task], busy_ms: dict[str, float],
        serviced: dict[str, float], completable: list[int], completable_seen: set[int],
    ) -> float:
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        owner_rates: Slot[_OwnerRates] = Slot.of({}) if wave_rec is not None else EMPTY_SLOT
        anchor = (self._service_anchor.value if self._service_anchor.present else None)
        if anchor is not None and (
            anchor.frontier != now or anchor.active != self._active
            or anchor.resource_version != self._resource_version
        ):
            anchor = None
        if anchor is None:
            rates = self._rates(owner_rates_out=owner_rates)
            base = now
        else:
            rates, owner_rates, base = anchor.rates, anchor.owner_rates, anchor.start
        stop_dt = _stop_window(base, math.inf, releases, latency_active, tasks)
        dt = stop_dt
        for name, consumers in rates.items():
            for key, rate in consumers.items():
                if rate == 0.0:
                    raise ExecutionError(f"service_rate_underflow:{name}")
                remaining = tasks[key].remaining[name] if anchor is None else anchor.links[name, key][0]
                work_dt = remaining / rate
                if work_dt < dt:
                    dt = work_dt
        clipped = horizon - base < dt
        if clipped:
            dt = horizon - base
        if not math.isfinite(dt):
            names = ",".join(task.event.name for task in tasks.values())
            raise ExecutionError(f"execution_stalled:{names[:_STALL_NAME_LIMIT]}")
        if self._periodic_runs and not self._periodic_epoch_is_stalled:
            self._periodic_clock_step = Slot.of((self.advance_steps + 1, dt)) if dt < stop_dt else EMPTY_SLOT
        live_rec = self._live_read_step_rec.value if self._live_read_step_rec.present else None
        if live_rec is not None:
            if dt < horizon - now and (not releases or dt < releases[0][0] - now):
                live_rec["clock"].append(dt)
            else:
                self._live_read_step_rec = EMPTY_SLOT
                live_rec = None
        next_time = horizon if clipped else base + dt
        if dt > 0 and next_time == now:
            next_time = math.nextafter(now, math.inf)
        if clipped:
            if anchor is None:
                self._service_anchor = Slot.of(_ServiceAnchor(
                    base, next_time, frozenset(self._active), self._resource_version, rates, owner_rates,
                    {(name, key): (tasks[key].remaining[name], tasks[key].service.get(name, 0.0))
                     for name, consumers in rates.items() for key in consumers},
                    {name: (busy_ms[name], serviced[name]) for name in rates},
                ))
            else:
                self._service_anchor = Slot.of(replace(anchor, frontier=next_time))
        else:
            self._service_anchor = EMPTY_SLOT
        resources = self.resources
        hbm_touched: dict[int, _Task] | None = None
        deliv_touched: dict[int, _Task] | None = None
        for name, consumers in rates.items():
            if anchor is not None:
                busy_ms[name], serviced[name] = anchor.counters[name]
            busy_ms[name] += dt
            if live_rec is not None and dt > 0.0:
                live_rec["busy_ms"].setdefault(name, []).append(dt)
            r_units = resources[name].units
            res_owner_weights = owner_rates.value.get(name) if owner_rates.present else None
            for key, rate in consumers.items():
                task = tasks[key]
                service = task.service
                previous = service.get(name, 0.0)
                remaining, initial_service = ((task.remaining[name], previous) if anchor is None
                                              else anchor.links[name, key])
                scaled = dt * rate
                if scaled >= remaining:
                    used, residual = remaining, 0.0
                else:
                    residual = remaining - scaled
                    if not clipped and residual <= _SERVICE_ROUNDING_ULPS * math.ulp(remaining):
                        used, residual = remaining, 0.0
                    else:
                        used = scaled
                if not task.first_service.present and used > 0.0:
                    task.first_service = Slot.of(now)
                service[name] = initial_service + used
                serviced[name] += used
                if live_rec is not None and used > 0.0:
                    live_rec["serviced"].setdefault(name, []).append(used)
                if wave_rec is not None and dt > 0.0:
                    _emit_wave_service(
                        wave_rec, key, name, task.placement, now, next_time,
                        used if anchor is None else service[name] - previous,
                        units=r_units,
                        owner_weights=res_owner_weights.get(key, ()) if res_owner_weights else (),
                    )
                if residual:
                    task.remaining[name] = residual
                else:
                    del task.remaining[name]
                    if not task.remaining and task.latency <= 0.0:
                        completable_seen.add(key)
                        heapq.heappush(completable, key)
                if task.hbm_accounting:
                    if hbm_touched is None:
                        hbm_touched = {key: task}
                    else:
                        hbm_touched[key] = task
                if task.deliveries:
                    if deliv_touched is None:
                        deliv_touched = {key: task}
                    else:
                        deliv_touched[key] = task
        if hbm_touched is not None:
            for task in hbm_touched.values():
                if live_rec is not None:
                    hbm_prev = dict(self._hbm_accounting_serviced)
                    _sync_task_hbm_accounting(self, task)
                    for rk, rv in self._hbm_accounting_serviced.items():
                        inc = rv - hbm_prev.get(rk, 0.0)
                        if inc:
                            live_rec["hbm_accounting"].setdefault(rk, []).append(inc)
                            live_rec["serviced"].setdefault(rk, []).append(inc)
                else:
                    _sync_task_hbm_accounting(self, task)
        if deliv_touched is not None:
            for task in deliv_touched.values():
                self._update_task_deliveries(task)
        return next_time

    def service_of(self, event: Event) -> dict[str, float]:
        """Read-only per-task service; live native slots export accrued work."""
        task = self._tasks.get(event.sequence)
        if task is None:
            return {}
        slot = self._native_slots.get(event.sequence)
        if slot is not None and self._accel.present and self._accel.value.arena.present:
            names = tuple(task.remaining)
            n = len(names)
            buf = (ctypes.c_double * max(2 * n, 1))()
            got = self._accel.value.arena.value.export(slot, buf, 2 * n)
            if got == n:
                merged = dict(task.service)
                for idx, name in enumerate(names):
                    merged[name] = merged.get(name, 0.0) + float(buf[n + idx])
                if task.hbm_accounting:
                    live_rem = {name: float(buf[idx]) for idx, name in enumerate(names)}
                    credited = task.hbm_credited.value_or({})
                    for entry in task.hbm_accounting:
                        base = entry[0]
                        done_since = _hbm_entry_done_since_bind(live_rem, entry)
                        delta = done_since - credited.get(base, 0.0)
                        if delta > 0.0:
                            merged[base] = merged.get(base, 0.0) + delta
                return merged
        merged = dict(task.service)
        if task.split_children:
            for child_ev in task.split_children:
                if not child_ev.done:
                    for rn, amt in self.service_of(child_ev).items():
                        merged[rn] = merged.get(rn, 0.0) + amt
        return merged

    def _accel_coverage(self) -> tuple[int, int, Slot[str]]:
        if self._accel.present:
            accel = self._accel.value if self._accel.present else None
            if accel.enabled and accel.native_steps > 0:
                reason = None
            elif accel.enabled:
                reason = "no_native_window"
            else:
                reason = accel.reason or accel.disabled_reason or "not_attached"
            return accel.native_calls, accel.native_steps, EMPTY_SLOT if reason is None else Slot.of(reason)
        calls = self._accel_telemetry.get("native_calls", 0)
        steps = self._accel_telemetry.get("native_steps", 0)
        reported_reason = self._accel_telemetry.get("backend_reason")
        if type(calls) is not int or type(steps) is not int:
            raise ExecutionError("accel_coverage_invalid")
        return calls, steps, Slot.of(reported_reason) if isinstance(reported_reason, str) else EMPTY_SLOT

    def summary(self) -> JsonObject:
        native_calls, native_steps, fallback_reason = self._accel_coverage()
        return {
            "time_ms": self.now,
            "serviced": {k: v for k, v in self.serviced.items() if self.resources[k].unit != "stage_fraction"},
            "resource_busy_ms": {k: v for k, v in self.busy_ms.items() if self.resources[k].unit != "stage_fraction"},
            "peak_allocated": dict(self.peak_allocated),
            "live_allocated": dict(self.allocated),
            "peak_allocated_per_unit": {
                f"{pool}:unit{unit}": value
                for (pool, unit), value in self.peak_unit_allocated.items()},
            "completed_tasks": self.completed_count, "live_tasks": len(self._tasks),
            "live_programs": len(self._promises),
            "peak_live_tasks": self.peak_tasks,
            "blocked_tasks": len(self._ready_heap),
            "advance_calls": self.advance_calls, "advance_steps": self.advance_steps,
            "python_steps": max(0, int(self.advance_steps) - int(native_steps)),
            "allocation_events": self.allocation_event_count,
            "retained_allocation_events": len(self.allocation_trace),
            "retained_trace_events": len(self.trace), "trace_dropped": self.trace_dropped,
            "accel_backend": self.accel_backend,
            "accel_reason": self.accel_reason,
            "native_calls": native_calls, "native_steps": native_steps,
            "fallback_reason": fallback_reason.value if fallback_reason.present else JsonNull.NULL,
        }


__all__ = (
    "ACTIVE_DEADLINE_MONO", "Allocation", "AllocationBinding", "AllocationKey",
    "BindingFrame", "Engine", "Event", "EventKey", "ExecutionError",
    "OccurrenceKey", "PortBinding", "PreparedStage", "Resource", "Submission",
    "check_active_deadline", "unit_rates",
    "_EMPTY_CAPS", "_EMPTY_FROZENSET", "_EMPTY_METADATA", "_EMPTY_PLACEMENT",
    "_EMPTY_TASK", "_FULL_FINITE_PREFLIGHT", "_PreparedTask", "_Task",
    "_binding_for", "_chain_callbacks", "_compute_pool_unit_masks",
    "_memory_binding", "_structural_value", "_units_to_mask",
)
