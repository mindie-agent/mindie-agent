# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent finite refill and consumption windows on the common engine.

[Role] Prefetch panels while a continuous consumer stream uses their contents.
[Invariants] Refill slots retire only after all panel consumers complete.
  Consumer slots and stage streams span panels; no panel barrier flushes them.
  Buffers and all resource service belong to the caller's existing Engine.
[Timeouts & Locks] O(refill_slots + consumer_slots) active state; no I/O.
[Side-Effect Policy] Submits tasks and releases allocations on that engine only.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..engine import Allocation, Engine, Event
    from ..runtime.stage import ProgramRuntime, Stage


@dataclass
class _PanelState:
    loaded: Event
    steps: Iterator[tuple[Sequence[Stage], bool]]
    release: Sequence[Allocation]
    part: int
    pending_parts: list[Event]


@dataclass(frozen=True)
class RefillPipeline:
    count: int
    refill_slots: int
    consumer_slots: int
    panel: Callable[[int], tuple[Stage, Iterable[tuple[Sequence[Stage], bool]], Sequence[Allocation]]]
    group_size: int | None = None

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        from ..runtime.stage import scope_allocations

        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        complete = engine.future(name + ":complete")
        def scoped(items: Sequence[Allocation]) -> tuple[Allocation, ...]:
            return scope_allocations(name, items)

        panels: dict[int, _PanelState] = {}
        tails: dict[str, Event] = {}
        panel_events: dict[int, dict[str, Event]] = {}
        live_slots: dict[int, int] = {}
        slot_released: dict[int, Event] = {}
        issued, retired, next_panel, active, max_lag = 0, 0, 0, 0, 1
        load_tail = ready

        def finish() -> None:
            if retired == self.count and not active:
                tails.clear()
                panel_events.clear()
                slot_released.clear()
                engine.resolve(complete)

        def prune_history(current_index: int) -> None:
            cutoff = current_index - max(self.refill_slots, self.consumer_slots, max_lag)
            for old_idx in tuple(panel_events):
                if old_idx < cutoff and old_idx not in panels:
                    del panel_events[old_idx]

        def prefetch() -> None:
            nonlocal issued, load_tail
            while (issued < self.count
                   and (issued % self.refill_slots) not in live_slots
                   and (self.group_size is None
                        or issued < (retired // self.group_size + 1) * self.group_size)):
                index = issued
                slot_id = index % self.refill_slots
                issued += 1
                load, steps, release = self.panel(index)
                load_deps = [load_tail]
                prior_release = slot_released.get(slot_id)
                if prior_release is not None:
                    load_deps.append(prior_release)
                loaded = load.submit(engine, f"{name}:panel{index}:load",
                                     tuple(dict.fromkeys(load_deps, False)), scoped, owner)
                load_tail = loaded
                live_slots[slot_id] = index
                panels[index] = _PanelState(loaded, iter(steps), release, 0, [])

        def retire_panel(index: int, release_event: Event) -> None:
            nonlocal retired
            del panels[index]
            slot_id = index % self.refill_slots
            live_slots.pop(slot_id, None)
            slot_released[slot_id] = release_event
            retired += 1
            prefetch()
            consume()
            finish()

        def retire_step(event: Event, index: int) -> None:
            nonlocal active
            active -= 1
            state = panels.get(index)
            if state is not None and event in state.pending_parts:
                state.pending_parts.remove(event)
            consume()
            finish()

        def consume() -> None:
            nonlocal next_panel, active, max_lag
            while active < self.consumer_slots and next_panel in panels:
                index = next_panel
                state = panels[index]
                loaded = state.loaded
                release = state.release
                part = state.part
                pending_parts = state.pending_parts
                # The producer supplies a final-item flag; only the live panel
                # iterator and current consumer window are retained.
                item = next(state.steps, None)
                def on_panel_release(event: Event, index: int = index) -> None:
                    retire_panel(index, event)

                if item is None:
                    next_panel += 1
                    prune_history(index)
                    engine.submit(
                        f"{name}:panel{index}:release",
                        after=tuple(pending_parts) or (loaded,),
                        free=scoped(release) if release else (), owner=owner,
                        on_complete=on_panel_release)
                    continue
                stages, last = item
                state.part += 1
                if last:
                    next_panel += 1
                active += 1
                local: dict[str, Event] = {}
                previous = dict(tails)
                panel_map = panel_events.setdefault(index, {})
                for stage in stages:
                    for _, lag in stage.previous_lags:
                        if lag > max_lag:
                            max_lag = lag
                    deps = [loaded]
                    deps.extend(local[key] for key in stage.after)
                    deps.extend(previous[key] for key in stage.previous if key in previous)
                    for dep_name, lag in stage.previous_lags:
                        target = index - lag
                        if target >= 0:
                            prior_panel = panel_events.get(target)
                            if prior_panel is not None and dep_name in prior_panel:
                                deps.append(prior_panel[dep_name])
                    if stage.name in tails:
                        deps.append(tails[stage.name])
                    event = stage.submit(engine, f"{name}:panel{index}:part{part}:{stage.name}",
                                         tuple(dict.fromkeys(deps, False)), scoped, owner)
                    local[stage.name] = tails[stage.name] = panel_map[stage.name] = event
                def on_step_retire(event: Event, index: int = index) -> None:
                    retire_step(event, index)

                part_done = engine.submit(
                    f"{name}:panel{index}:part{part}:retire",
                    after=tuple(local.values()) or (loaded,), owner=owner,
                    on_complete=on_step_retire)
                pending_parts.append(part_done)
                if last:
                    prune_history(index)
                    engine.submit(
                        f"{name}:panel{index}:release",
                        after=tuple(pending_parts),
                        free=scoped(release) if release else (), owner=owner,
                        on_complete=on_panel_release)

        def begin(_: Event) -> None:
            prefetch()
            consume()
            finish()

        engine.submit(name + ":begin", after=(ready,), on_complete=begin, owner=owner)
        return complete
