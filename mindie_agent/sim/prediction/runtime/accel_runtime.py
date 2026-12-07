# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed access to the causal frontier shared by the C11 backend adapters."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Protocol

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

from .contracts import EngineObserver
from .engine_types import Event, Resource, _Task
from .state import _LazyTraceDeque, _PeriodicRun, _RunId, _TaskTraceEntry


class NativeRuntime(Protocol):
    """Engine state shared while the native scheduler owns an epoch."""

    _active: set[int]
    _alloc_state_version: int
    _completable: list[int]
    _coupled_active: int
    _delivery_live: int
    _engine_pool_set_ids: set[int]
    _fifo_live: int
    _hbm_accounting_serviced: dict[str, float]
    _hbm_acct_live: int
    _inline_blocked: int
    _latency_active: set[int]
    _max_release: float
    _memory_pools_frozen: frozenset[str]
    _native_active: int
    _native_seqs: set[int]
    _native_slots: dict[int, int]
    _partial_placed_live: dict[str, int]
    _periodic_runs: dict[_RunId, _PeriodicRun]
    _placed_active: int
    _promises: dict[int, Event]
    _ready_heap: list[tuple[int, int]]
    _ready_seen: set[int]
    _releases: list[tuple[float, int]]
    _sequence: int
    _start_waiters: dict[int, list[Event]]
    _tasks: dict[int, _Task]
    _trace_appends: int
    _trace_dq: deque[_TaskTraceEntry]
    _trace_gen: int
    _trace_maxlen: int
    _trace_view: _LazyTraceDeque
    _wave_capture: tuple[str, int]
    _wave_recorder: Slot[EngineObserver]
    advance_steps: int
    busy_ms: dict[str, float]
    delivered: dict[str, float]
    now: float
    peak_tasks: int
    serviced: dict[str, float]
    zero_progress_limit: int

    @property
    def resources(self) -> Mapping[str, Resource]: ...

    @property
    def _resource_version(self) -> int: ...

    def _complete(self, task: _Task, moment: Slot[float] = EMPTY_SLOT, native: bool = False) -> None: ...
    def _complete_native(self, task: _Task, moment: float) -> None: ...
    def _flush_pending_hbm_retrofits(self) -> None: ...
    def _frontier_next_release(self) -> float: ...
    def _wake(self, event: Event, *, native: bool = False) -> None: ...
    def accel_status(self) -> JsonObject: ...
    def fifo_resource_names(self) -> frozenset[str]: ...


def coupled_placement_proportional(engine: NativeRuntime, task: _Task) -> bool:
    """True when multi-unit resources on a coupled task have proportional widths."""
    if not (task.coupled and task.placement and len(task.remaining) > 1):
        return True
    partial_live = engine._partial_placed_live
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
