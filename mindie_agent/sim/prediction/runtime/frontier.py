# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dependency frontier and bounded event-interest bookkeeping.

[Role] Own the ready/release/completion ordering of one RuntimeState and the
  subscription of successor events to their predecessors.
[Invariants] Every heap entry is a live task sequence; stale entries are
  discarded on pop. Release order is (time, sequence); admission order is
  (priority, sequence). No second scheduler exists.
[Timeouts & Locks] None; callers bound settle rounds through the Engine.
[Side-Effect Policy] Mutates only the frontier containers passed in.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence, Set

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .engine_types import Event, _Task
from .state import RuntimeState


def queue_ready(state: RuntimeState, task: _Task) -> None:
    """Queue one dependency-satisfied task at its release boundary."""
    key = task.event.sequence
    if task.release <= state.now:
        push_ready(state, key)
    else:
        heapq.heappush(state._releases, (task.release, key))


def push_ready(state: RuntimeState, key: int) -> None:
    task = state._tasks.get(key)
    if task is None or key in state._ready_seen:
        return
    state._ready_seen.add(key)
    heapq.heappush(state._ready_heap, (task.priority, key))


def pop_ready(state: RuntimeState) -> Slot[_Task]:
    """Pop the next admissible (priority, sequence) task, skipping stale keys."""
    while state._ready_heap:
        _, key = heapq.heappop(state._ready_heap)
        state._ready_seen.discard(key)
        task = state._tasks.get(key)
        if task is not None:
            return Slot.of(task)
    return EMPTY_SLOT


def push_completable(state: RuntimeState, key: int) -> None:
    if key not in state._completable_seen:
        state._completable_seen.add(key)
        heapq.heappush(state._completable, key)


def take_completable(state: RuntimeState) -> list[int]:
    """Drain a stable screenshot of already-finished tasks."""
    batch = [heapq.heappop(state._completable)
             for _ in range(len(state._completable))]
    for key in batch:
        state._completable_seen.discard(key)
    return batch


def pop_due_releases(state: RuntimeState) -> tuple[int, ...]:
    """Release all tasks whose declared release time is at the current tick."""
    due = []
    while state._releases and state._releases[0][0] <= state.now:
        _, key = heapq.heappop(state._releases)
        due.append(key)
    return tuple(due)


def register_after(
    state: RuntimeState, event: Event, after: Sequence[Event],
) -> tuple[float, tuple[Event, ...]]:
    """Attach one new event to already-submitted predecessors.

    Returns the earliest release boundary implied by completed predecessors and
    the pending predecessor tuple. A predecessor that is neither live nor a
    registered promise is a contract error communicated as ``dependency_missing``.
    """
    release = state.now
    pending = []
    for predecessor in after:
        if predecessor.time is not None:
            release = max(release, predecessor.time)
        else:
            sequence = predecessor.sequence
            if sequence not in state._tasks and sequence not in state._promises:
                raise ValueError("dependency_not_submitted")
            pending.append(predecessor)
    for predecessor in pending:
        predecessor._waiters.append(event.sequence)
    return release, tuple(pending)


def wake_successors(
    state: RuntimeState, event: Event, *, native_sequences: Set[int],
    deliver_native: Callable[[int], None], native: bool = False,
) -> None:
    """Decrement only the actual successors of a completed event.

    A successor mirrored into the C kernel is owned there: a kernel completion
    already decremented its pending count, while a Python completion must
    hand the delivery to the kernel instead of touching the Python heaps.
    """
    ev_t = event.time if event.time is not None else state.now
    for successor in event._waiters:
        dependent = state._tasks.get(successor)
        if dependent is None:
            continue
        if dependent.pending_preds.present:
            try:
                dependent.pending_preds.value.remove(event)
            except ValueError as exc:
                raise ValueError(
                    f"dependency_predecessor_not_pending:{event.sequence}:{successor}"
                ) from exc
            if len(dependent.pending_preds.value) == 1:
                sole = dependent.pending_preds.value[0]
                dependent.blocker_event = sole.name
                dependent.blocker_reason = "publish"
                dependent.ready_at = Slot.of(ev_t if ev_t >= dependent.release else dependent.release)
        if successor in native_sequences:
            if not native:
                deliver_native(successor)
            continue
        dependent.waiting -= 1
        if not dependent.waiting:
            if not dependent.blocker_event:
                dependent.blocker_event = event.name
                dependent.blocker_reason = "publish"
            if not dependent.ready_at.present:
                dependent.ready_at = Slot.of(ev_t)
            queue_ready(state, dependent)
    event._waiters.clear()


def next_release(state: RuntimeState) -> float:
    return state._releases[0][0] if state._releases else math.inf


def live_witness(state: RuntimeState, limit: int = 12) -> str:
    """Bounded stable witness for stall/deadlock diagnostics."""
    rows = []
    def priority(sequence: int) -> tuple[int, int]:
        return state._tasks[sequence].priority, sequence

    for key in sorted(state._tasks, key=priority)[:limit]:
        task = state._tasks[key]
        rows.append(
            f"{task.event.name}#{key}:remaining={dict(task.remaining)}:"
            f"waiting={task.waiting}:release={task.release - state.now:.6g}")
    return ",".join(rows) or "empty"
