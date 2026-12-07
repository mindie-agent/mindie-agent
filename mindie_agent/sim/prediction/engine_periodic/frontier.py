# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Settled frontiers, measured intervals and skip contracts.

[Role] Define the input evidence and output records for periodic detection.
[Invariants] Cursor positions and phase bounds are explicit. Structural match
  is exact and intervals retain the caller’s measured totals.
[Timeouts & Locks] Bounded validation and slot cache. No I/O.
[Side-Effect Policy] Freezes evidence without changing Engine state.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Literal, Protocol, TypeVar

from mindie_agent.core.memo_scope import _bounded_lru_cache

from .engine_state import split_engine_state as _default_split_engine_state
from .interner import (
    _DEFAULT_INTERNER,
    CanonicalState,
    _canonical_equal,
    _next_state_version,
    _state_metrics,
)
from .snapshots import (
    FrozenNode,
    PeriodicContractError,
    StructuralTuple,
    StructuralValue,
    TupleNode,
    _all_exact_ints,
    _check_structural,
    _first_difference,
    _freeze_snapshot,
    _is_exact_tuple,
    _is_sequence,
    _numeric_close,
    _require_float,
    _require_int,
    _require_run_id,
    _structural_equal,
)

_AdditiveCounter = Literal["service_by_resource", "busy_by_resource", "deliveries_by_counter", "hbm_accounting"]
_ADDITIVE_COUNTERS: tuple[_AdditiveCounter, ...] = (
    "service_by_resource", "busy_by_resource", "deliveries_by_counter", "hbm_accounting",
)
_CURSOR_SLOT_CACHE_ENTRIES = 128


@_bounded_lru_cache(maxsize=_CURSOR_SLOT_CACHE_ENTRIES)
def _freeze_pair_slots(slots: tuple[int, ...]) -> TupleNode:
    return ("tuple", tuple(("int", value) for value in slots))


class _StateView(Protocol):
    @property
    def now(self) -> float: ...

    @property
    def _canonical(self) -> CanonicalState | None: ...

    @property
    def _raw_snapshot(self) -> FrozenNode | None: ...


def _state_equal(first: _StateView, second: _StateView) -> bool:
    left = first._canonical
    right = second._canonical
    if left is not None and right is not None:
        return _canonical_equal(
            left,
            right,
            clock_scale=max(abs(first.now), abs(second.now)),
            span=abs(second.now - first.now),
        )
    if left is None and right is None:
        # History evidence is the frozen view captured at observation, never
        # the public mutable input (which may have been rewritten since).
        left_raw = first._raw_snapshot
        right_raw = second._raw_snapshot
        if left_raw is None or right_raw is None:
            return False
        return _structural_equal(left_raw, right_raw)
    return False


def _state_difference(first: _StateView, second: _StateView) -> str | None:
    left = first._canonical
    right = second._canonical
    if left is not None and right is not None:
        if left.origin == "external" or right.origin == "external":
            return _first_difference(
                (left.template.template, left.dynamic),
                (right.template.template, right.dynamic),
                path="canonical.external",
            )
        if left.template.fingerprint != right.template.fingerprint:
            return "canonical.template_fingerprint"
        if left.template is not right.template and left.template.template != right.template.template:
            return _first_difference(left.template.template, right.template.template, path="canonical.template")
        if left.dynamic != right.dynamic:
            return _first_difference(left.dynamic, right.dynamic, path="canonical.dynamic")
        return None
    if left is None and right is None:
        left_raw = first._raw_snapshot
        right_raw = second._raw_snapshot
        if left_raw is None or right_raw is None:
            return "raw.missing_snapshot"
        return _first_difference(left_raw, right_raw, path="raw")
    return "canonical.mixed_state_form"


_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


def _freeze_map(
    name: str, value: Mapping[_Key, _Value], *,
    value_check: Callable[[_Key, _Value], _Value],
) -> Mapping[_Key, _Value]:
    if not isinstance(value, Mapping):
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    frozen = {}
    for key, item in value.items():
        frozen[key] = value_check(key, item)
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class _CursorFields:
    run_id: Hashable
    phase_ordinal: int
    phase_end_exclusive: int
    next_issue: int
    retired: int
    slots: StructuralTuple | int


@dataclass(frozen=True)
class Cursor(_CursorFields):
    """One active run's progress and its current structural phase class.

    ``slots`` must describe the live window in a tile-index-independent form
    (for example the sorted live slot offsets).  ``next_issue``/``retired`` are
    absolute counters and are deliberately excluded from the structural key.
    """

    def __post_init__(self) -> None:
        run_id = self.run_id
        next_issue = self.next_issue
        retired = self.retired
        slots = self.slots
        _require_run_id(run_id)
        _require_int("phase_ordinal", self.phase_ordinal)
        _require_int("phase_end_exclusive", self.phase_end_exclusive)
        _require_int("next_issue", next_issue)
        _require_int("retired", retired)
        frozen_slots: int | FrozenNode
        match slots:
            case int() if not isinstance(slots, bool):
                _require_int("cursor_slots", slots, minimum=1)
                frozen_slots = slots
            case tuple() if _is_exact_tuple(slots) and len(slots) <= 2 and _all_exact_ints(slots):
                frozen_slots = _freeze_pair_slots(slots)
            case tuple():
                path = f"cursor[{run_id}].slots"
                _check_structural(slots, path=path)
                frozen_slots = _freeze_snapshot(slots, path=path)
            case _:
                raise PeriodicContractError("periodic_cursor_slots_must_be_int_or_tuple")
        if next_issue < retired:
            raise PeriodicContractError(f"periodic_cursor_retired_ahead:{run_id}")
        # A phase end behind next_issue is allowed during a transition.
        _CursorFields.__init__(self, run_id, self.phase_ordinal, self.phase_end_exclusive, next_issue, retired, frozen_slots)


@dataclass(frozen=True, slots=True)
class _FrontierSnapshot:
    canonical: CanonicalState | None
    raw: FrozenNode | None
    form: Literal["canonical", "engine", "raw"]


@dataclass(frozen=True)
class _SettledFrontierFields:
    now: float
    epoch: Hashable
    normalized_state: StructuralTuple | CanonicalState
    cursors: tuple[Cursor, ...]
    sequence: int


@dataclass(frozen=True)
class SettledFrontier(_SettledFrontierFields):
    """A fully settled Engine landmark plus the complete structural state.

    ``normalized_state`` is the adapter's exact, tile-index-independent view of
    the *whole* active Engine cohort: all live remaining maps, latency, edges,
    FIFO order, ready/release/completable order, allocation identities with
    pool capacities/units/scope, and any other field that can affect the next
    interval.  It is a tuple of ordinary nested containers only; callables,
    Engine objects and precomputed digests are rejected.
    """

    def __post_init__(self) -> None:
        now = self.now
        epoch = self.epoch
        normalized_state = self.normalized_state
        cursors = self.cursors
        sequence = self.sequence
        now = _require_float("now", now, allow_infinite=False)
        if not isinstance(epoch, (int, str)) or isinstance(epoch, bool):
            raise PeriodicContractError(f"periodic_epoch_invalid:{epoch!r}")
        _SettledFrontierFields.__init__(self, now, epoch, normalized_state, cursors, sequence)
        # Capture the input before the caller can mutate its nested containers.
        _ = self._snapshot
        if not isinstance(cursors, tuple):
            raise PeriodicContractError("periodic_cursors_must_be_tuple")
        seen: set[Hashable] = set()
        for cursor in cursors:
            if not isinstance(cursor, Cursor):
                raise PeriodicContractError("periodic_cursor_type_invalid")
            if cursor.run_id in seen:
                raise PeriodicContractError(f"periodic_duplicate_run_id:{cursor.run_id}")
            seen.add(cursor.run_id)
        _require_int("sequence", sequence)

    @cached_property
    def _snapshot(self) -> _FrontierSnapshot:
        state = self.normalized_state
        if isinstance(state, CanonicalState):
            if state.template.generation != self.epoch:
                raise PeriodicContractError("periodic_canonical_generation_mismatch")
            _state_metrics()["canonical_frames"] += 1
            return _FrontierSnapshot(state, None, "canonical")
        if not isinstance(state, tuple):
            raise PeriodicContractError("periodic_normalized_state_must_be_tuple_or_canonical")

        split = _default_split_engine_state(state)
        if split is not None:
            static, dynamic = split
            try:
                template = _DEFAULT_INTERNER.intern_engine_static(static, generation=self.epoch)
                canonical = CanonicalState(template, dynamic, version=_next_state_version(), origin="engine")
            except PeriodicContractError:
                # Unsupported fast-path values still go through full validation.
                pass
            else:
                _state_metrics()["canonical_frames"] += 1
                return _FrontierSnapshot(canonical, None, "engine")
        counter = [0]
        _check_structural(state, counter=counter)
        snapshot = _freeze_snapshot(state, path="normalized_state")
        counts = _state_metrics()
        counts["raw_frames"] += 1
        counts["raw_nodes"] += counter[0]
        return _FrontierSnapshot(None, snapshot, "raw")

    @property
    def _canonical(self) -> CanonicalState | None:
        return self._snapshot.canonical

    @property
    def _raw_snapshot(self) -> FrozenNode | None:
        return self._snapshot.raw

    @property
    def _state_form(self) -> str:
        return self._snapshot.form

    @property
    def state_form(self) -> str:
        return self._state_form

    @property
    def canonical_state(self) -> CanonicalState | None:
        return self._canonical


@dataclass(frozen=True)
class _IntervalDeltaFields:
    dt: float
    issued_retired_by_run: Mapping[Hashable, tuple[int, int]]
    sequence_count: int
    service_by_resource: Mapping[str, float]
    busy_by_resource: Mapping[str, float]
    allocation_event_count: int
    per_unit_peaks: Mapping[Hashable, float]
    logical_completions: int
    crossed_external_or_opaque: bool
    allocation_grants: int = 0
    allocation_last_uses: int = 0
    deliveries_by_counter: Mapping[str, float] = field(default_factory=dict)
    hbm_accounting: Mapping[str, float] = field(default_factory=dict)
    clock_steps: tuple[float, ...] = ()


@dataclass(frozen=True)
class IntervalDelta(_IntervalDeltaFields):
    """Actual measured progress between two settled frontiers.

    ``issued_retired_by_run`` maps every active ``run_id`` to
    ``(issued_tiles, retired_tiles)`` in this interval.  ``service_by_resource``
    and ``busy_by_resource`` are real resource-unit / millisecond amounts.
    Deliveries and directional HBM accounting accumulate independently.
    Clock steps retain the increments before rounding at each landmark.
    ``per_unit_peaks`` maps a caller-defined pool/unit identity to the peak
    occupancy observed in the interval.  Nothing here is fabricated by the
    detector: the adapter must measure it from the Engine.
    """

    def __post_init__(self) -> None:
        issued_retired_by_run = self.issued_retired_by_run
        per_unit_peaks = self.per_unit_peaks
        clock_steps = self.clock_steps
        dt = _require_float("interval_dt", self.dt)
        if dt < 0:
            raise PeriodicContractError(f"periodic_interval_dt_invalid:{dt!r}")

        def issued_check(key: Hashable, value: StructuralValue) -> tuple[int, int]:
            _require_run_id(key, name="interval_run_id")
            if not _is_sequence(value) or len(value) != 2:
                raise PeriodicContractError(f"periodic_interval_issued_invalid:{key!r}")
            return _require_int("issued", value[0]), _require_int("retired", value[1])

        issued_retired_by_run = _freeze_map(
            "issued_retired_by_run", issued_retired_by_run, value_check=issued_check,
        )

        def amount_check(key: str, value: float) -> float:
            if not isinstance(key, str) or not key:
                raise PeriodicContractError(f"periodic_interval_resource_invalid:{key!r}")
            return _require_float("interval_amount", value)

        service_by_resource = _freeze_map("service_by_resource", self.service_by_resource, value_check=amount_check)
        busy_by_resource = _freeze_map("busy_by_resource", self.busy_by_resource, value_check=amount_check)
        deliveries_by_counter = _freeze_map("deliveries_by_counter", self.deliveries_by_counter, value_check=amount_check)
        hbm_accounting = _freeze_map("hbm_accounting", self.hbm_accounting, value_check=amount_check)
        clock_steps = tuple(_require_float("clock_step", step) for step in clock_steps)
        if any(step < 0 for step in clock_steps):
            raise PeriodicContractError("periodic_clock_step_negative")

        def peak_check(key: Hashable, value: float) -> float:
            _check_structural(key, path="interval_peak_key")
            return _require_float("interval_peak", value)

        per_unit_peaks = _freeze_map("per_unit_peaks", per_unit_peaks, value_check=peak_check)
        _require_int("sequence_count", self.sequence_count)
        _require_int("allocation_event_count", self.allocation_event_count)
        _require_int("logical_completions", self.logical_completions)
        _require_int("allocation_grants", self.allocation_grants)
        _require_int("allocation_last_uses", self.allocation_last_uses)
        if not isinstance(self.crossed_external_or_opaque, bool):
            raise PeriodicContractError("periodic_interval_crossed_flag_must_be_bool")
        _IntervalDeltaFields.__init__(
            self,
            dt, issued_retired_by_run, self.sequence_count, service_by_resource, busy_by_resource,
            self.allocation_event_count, per_unit_peaks, self.logical_completions, self.crossed_external_or_opaque,
            self.allocation_grants, self.allocation_last_uses, deliveries_by_counter, hbm_accounting, clock_steps,
        )

    def _additive_counter(self, name: _AdditiveCounter) -> Mapping[str, float]:
        match name:
            case "service_by_resource":
                return self.service_by_resource
            case "busy_by_resource":
                return self.busy_by_resource
            case "deliveries_by_counter":
                return self.deliveries_by_counter
            case "hbm_accounting":
                return self.hbm_accounting


@dataclass(frozen=True)
class RunCorrespondence:
    """Exact counter translation for one run in the skipped cohort."""

    run_id: Hashable
    phase_ordinal: int
    phase_end_exclusive: int
    next_issue_before: int
    next_issue_after: int
    retired_before: int
    retired_after: int
    tile_offset: int
    finished_offset: int

    def __post_init__(self) -> None:
        _require_run_id(self.run_id)
        for name, value in (
            ("phase_ordinal", self.phase_ordinal),
            ("phase_end_exclusive", self.phase_end_exclusive),
            ("next_issue_before", self.next_issue_before),
            ("next_issue_after", self.next_issue_after),
            ("retired_before", self.retired_before),
            ("retired_after", self.retired_after),
            ("tile_offset", self.tile_offset),
            ("finished_offset", self.finished_offset),
        ):
            _require_int(name, value)
        if self.next_issue_after != self.next_issue_before + self.tile_offset:
            raise PeriodicContractError(f"periodic_correspondence_issue_mismatch:{self.run_id}")
        if self.retired_after != self.retired_before + self.tile_offset:
            raise PeriodicContractError(f"periodic_correspondence_retire_mismatch:{self.run_id}")


@dataclass(frozen=True)
class WindowTile:
    """One live-window tile whose absolute identity must translate on skip."""

    run_id: Hashable
    old_tile: int
    new_tile: int

    def __post_init__(self) -> None:
        _require_run_id(self.run_id)
        _require_int("old_tile", self.old_tile)
        _require_int("new_tile", self.new_tile)


@dataclass(frozen=True)
class _CycleCorrespondenceFields:
    runs: tuple[RunCorrespondence, ...]
    window: tuple[WindowTile, ...]
    event_sequence_offset: int
    tile_offset_by_run: Mapping[Hashable, int]


@dataclass(frozen=True)
class CycleCorrespondence(_CycleCorrespondenceFields):
    """How live identity maps from the observed frontier to the skipped one.

    Event sequences of already-submitted live tasks are *not* rewritten: they
    keep their object identity and heap positions.  ``event_sequence_offset``
    is the amount by which the Engine's future ``_sequence`` must advance and
    the offset at which the skipped cycle's never-created events would have
    appeared.  ``tile_offset_by_run`` applies to tile-scoped allocation names
    and to ``_periodic_tasks`` metadata; persistent allocation names do not
    move.
    """

    def __post_init__(self) -> None:
        runs = self.runs
        window = self.window
        event_sequence_offset = self.event_sequence_offset
        tile_offset_by_run = self.tile_offset_by_run
        if not isinstance(runs, tuple):
            raise PeriodicContractError("periodic_correspondence_runs_invalid")
        if not isinstance(window, tuple):
            raise PeriodicContractError("periodic_correspondence_window_invalid")
        seen: set[Hashable] = set()
        for run in runs:
            if not isinstance(run, RunCorrespondence):
                raise PeriodicContractError("periodic_correspondence_run_invalid")
            if run.run_id in seen:
                raise PeriodicContractError(f"periodic_correspondence_duplicate_run:{run.run_id}")
            seen.add(run.run_id)
        for tile in window:
            if not isinstance(tile, WindowTile) or tile.run_id not in seen:
                raise PeriodicContractError("periodic_correspondence_window_invalid")
            run = next(item for item in runs if item.run_id == tile.run_id)
            if tile.new_tile - tile.old_tile != run.tile_offset:
                raise PeriodicContractError(f"periodic_correspondence_window_offset:{tile.run_id}")
        _require_int("event_sequence_offset", event_sequence_offset)

        def offset_check(key: Hashable, value: int) -> int:
            _require_run_id(key, name="correspondence_run_id")
            return _require_int("tile_offset", value)

        tile_offset_by_run = _freeze_map("tile_offset_by_run", tile_offset_by_run, value_check=offset_check)
        for run in runs:
            if tile_offset_by_run[run.run_id] != run.tile_offset:
                raise PeriodicContractError(f"periodic_correspondence_offset_mismatch:{run.run_id}")
        _CycleCorrespondenceFields.__init__(self, runs, window, event_sequence_offset, tile_offset_by_run)

    def run(self, run_id: Hashable) -> RunCorrespondence:
        for item in self.runs:
            if item.run_id == run_id:
                return item
        raise KeyError(run_id)


@dataclass(frozen=True)
class _CycleSkipFields:
    cycles: int
    period: float
    tile_strides_by_run: Mapping[Hashable, int]
    seq_stride: int
    delta: IntervalDelta
    correspondence: CycleCorrespondence


@dataclass(frozen=True)
class CycleSkip(_CycleSkipFields):
    """A bounded, exact skip description; the adapter applies it explicitly.

    ``delta`` is the measured delta for **one** period.  Use
    :meth:`total_delta` (or multiply by ``cycles``) for accounting the whole
    skip.  ``tile_strides_by_run`` and ``seq_stride`` are also per period.
    """

    def __post_init__(self) -> None:
        cycles = self.cycles
        period = self.period
        tile_strides_by_run = self.tile_strides_by_run
        seq_stride = self.seq_stride
        delta = self.delta
        correspondence = self.correspondence
        _require_int("cycles", cycles, minimum=1)
        period = _require_float("period", period, positive=True)

        def stride_check(key: Hashable, value: int) -> int:
            _require_run_id(key, name="skip_run_id")
            return _require_int("tile_stride", value)

        tile_strides_by_run = _freeze_map("tile_strides_by_run", tile_strides_by_run, value_check=stride_check)
        _require_int("seq_stride", seq_stride, minimum=1)
        if not isinstance(delta, IntervalDelta):
            raise PeriodicContractError("periodic_skip_delta_invalid")
        if not isinstance(correspondence, CycleCorrespondence):
            raise PeriodicContractError("periodic_skip_correspondence_invalid")
        if not _numeric_close(delta.dt, period):
            raise PeriodicContractError("periodic_skip_delta_period_mismatch")
        if set(tile_strides_by_run) != {run.run_id for run in correspondence.runs}:
            raise PeriodicContractError("periodic_skip_correspondence_cohort")
        if not any(tile_strides_by_run.values()):
            raise PeriodicContractError("periodic_skip_without_tile_progress")
        if correspondence.event_sequence_offset != (cycles * seq_stride):
            raise PeriodicContractError("periodic_skip_sequence_offset_mismatch")
        for run in correspondence.runs:
            stride = tile_strides_by_run[run.run_id]
            if run.tile_offset != cycles * stride:
                raise PeriodicContractError(f"periodic_skip_tile_offset_mismatch:{run.run_id}")
        _CycleSkipFields.__init__(self, cycles, period, tile_strides_by_run, seq_stride, delta, correspondence)

    def total_delta(self) -> IntervalDelta:
        """Measured per-period delta multiplied by the exact skip count."""
        scale = self.cycles
        issued = {
            run_id: (issued * scale, retired * scale)
            for run_id, (issued, retired) in self.delta.issued_retired_by_run.items()
        }
        def scaled(amounts: Mapping[str, float]) -> dict[str, float]:
            return {name: amount * scale for name, amount in amounts.items()}

        return IntervalDelta(
            dt=self.period * scale,
            issued_retired_by_run=issued,
            sequence_count=self.seq_stride * scale,
            allocation_event_count=self.delta.allocation_event_count * scale,
            per_unit_peaks=dict(self.delta.per_unit_peaks),
            logical_completions=self.delta.logical_completions * scale,
            crossed_external_or_opaque=False,
            allocation_grants=self.delta.allocation_grants * scale,
            allocation_last_uses=self.delta.allocation_last_uses * scale,
            service_by_resource=scaled(self.delta.service_by_resource),
            busy_by_resource=scaled(self.delta.busy_by_resource),
            deliveries_by_counter=scaled(self.delta.deliveries_by_counter),
            hbm_accounting=scaled(self.delta.hbm_accounting),
        )


_MIN_NORMAL_BINADE_HI = math.ldexp(1.0, sys.float_info.min_exp)
_CLOCK_PROBE_CYCLES = 3


def _advance_clock_one_cycle(now: float, steps: tuple[float, ...]) -> float:
    for dt in steps:
        after = now + dt
        now = math.nextafter(now, math.inf) if dt > 0.0 and after == now else after
    return now


def _binade_upper_bound(value: float) -> float:
    """Upper boundary where ``math.ulp`` stays constant on ``[value, hi)``."""
    exp = math.frexp(value)[1]
    if exp >= sys.float_info.max_exp:
        return sys.float_info.max
    return max(math.ldexp(1.0, exp), _MIN_NORMAL_BINADE_HI)


def _advance_periodic_clock(now: float, steps: tuple[float, ...], cycles: int) -> float:
    """Repeat the engine's rounded additions bit-exactly in O(log cycles) time."""
    remaining = int(cycles)
    if remaining <= 0 or not steps or not math.isfinite(now):
        return now
    if now < 0.0 or any(not math.isfinite(dt) or dt < 0.0 for dt in steps):
        for _ in range(remaining):
            now = _advance_clock_one_cycle(now, steps)
        return now
    while remaining > 0 and math.isfinite(now):
        if now == 0.0:
            nxt = _advance_clock_one_cycle(now, steps)
            if nxt == now:
                return now
            now = nxt
            remaining -= 1
            continue
        hi = _binade_upper_bound(now)
        x1 = _advance_clock_one_cycle(now, steps)
        if x1 == now:
            return now
        if remaining == 1 or not math.isfinite(x1) or x1 >= hi:
            now = x1
            remaining -= 1
            continue
        x2 = _advance_clock_one_cycle(x1, steps)
        if remaining == 2 or not math.isfinite(x2) or x2 >= hi:
            now = x2
            remaining -= 2
            continue
        x3 = _advance_clock_one_cycle(x2, steps)
        if not math.isfinite(x3) or x3 >= hi:
            now = x3
            remaining -= _CLOCK_PROBE_CYCLES
            continue
        d1, d2, d3 = x1 - now, x2 - x1, x3 - x2
        if d2 == d3 and d2 > 0.0:
            step_cycles, stride, base = 1, d2, x3
        elif d1 == d3 and (d1 + d2) > 0.0:
            step_cycles, stride, base = 2, d1 + d2, x3
        else:
            now = x3
            remaining -= _CLOCK_PROBE_CYCLES
            continue
        remaining -= _CLOCK_PROBE_CYCLES
        room = hi - base
        jumps = min(remaining // step_cycles, int(room // stride))
        while jumps > 0 and base + jumps * stride >= hi:
            jumps -= 1
        if jumps > 0:
            now = base + jumps * stride
            remaining -= jumps * step_cycles
        else:
            now = base
    return now
