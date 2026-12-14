# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Event ownership for state offload accesses.

[Role] Bind and release transfer and producer events for iteration work.
[Invariants] Event bindings follow the access identity and work lifetime.
[Timeouts & Locks] Bounded by active work. No I/O, waits or locks.
[Side-Effect Policy] Updates the caller's access registry.
"""
from __future__ import annotations

import weakref
from collections.abc import Hashable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, runtime_checkable

from mindie_agent.sim.prediction.frontend.iteration import LogicalIterationWork
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.schema.common import ModelingError

from .accesses import StateAccess, _accesses_from_ops, _unique_accesses
from .policy import _OffloadExecution

_Issued: TypeAlias = dict[Hashable, tuple[Event, ...]]
PreemptOffloadKey: TypeAlias = tuple[str, int, int]


def _validate_preempt_offload_key(key: PreemptOffloadKey) -> None:
    preemption_id, saved_generation, restore_episode = key
    if (not preemption_id or not isinstance(preemption_id, str)
            or type(saved_generation) is not int or saved_generation < 0
            or type(restore_episode) is not int or restore_episode < 0):
        raise ModelingError("preempt_offload_invalid_episode")


@dataclass(slots=True)
class _PreemptTransfer:
    blocks_by_rank: tuple[tuple[int, tuple[int, ...]], ...]
    source_ready: Event
    saved: Event
    destination_ready: Event | None = None
    restored: Event | None = None


@dataclass(slots=True)
class _EventTable:
    by_access: dict[Hashable, Event] = field(default_factory=dict)
    by_output: dict[tuple[str, str], Event] = field(default_factory=dict)
    by_producer: dict[str, Event] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.by_access) + len(self.by_output) + len(self.by_producer)


class _BindingRow(TypedDict, total=False):
    event: Event
    access: StateAccess
    key: tuple[Hashable, ...] | list[Hashable]
    producer: str
    output: str
    occurrence: str


EventBindings: TypeAlias = Mapping[Hashable, Event | None] | Iterable[_BindingRow]


@dataclass(slots=True)
class _Batch:
    issued: _Issued = field(default_factory=dict)
    accesses: tuple[StateAccess, ...] | None = None
    events: _EventTable = field(default_factory=_EventTable)


_Batches: TypeAlias = dict[int, tuple[weakref.ReferenceType[Hashable], _Batch]]


@runtime_checkable
class _BatchOwner(Protocol):
    _offload_access_batches: _Batches


def _batches(execution: _OffloadExecution) -> _Batches:
    if TYPE_CHECKING:
        assert isinstance(execution, _BatchOwner)
    with suppress(AttributeError):
        return execution._offload_access_batches
    execution._offload_access_batches = {}
    return execution._offload_access_batches


def _batch(execution: _OffloadExecution, work: Hashable) -> _Batch:
    batches = _batches(execution)
    # LogicalIterationWork is slotted; its plan is weak-referenceable and
    # releases the per-invocation scope when dropped.
    anchor = work.plan if isinstance(work, LogicalIterationWork) else work
    key = id(work)
    entry = batches.get(key)
    if entry is not None and entry[0]() is anchor:
        return entry[1]

    def clear(reference: weakref.ReferenceType[Hashable]) -> None:
        current = batches.get(key)
        if current is not None and current[0] is reference:
            del batches[key]

    batch = _Batch()
    try:
        reference = weakref.ref(anchor, clear)
    except TypeError:
        return batch
    batches[key] = reference, batch
    return batch


def _access_registry(execution: _OffloadExecution, work: Hashable) -> _Issued:
    return _batch(execution, work).issued


def _accesses_for_work(
    execution: _OffloadExecution, work: LogicalIterationWork,
) -> tuple[StateAccess, ...]:
    batch = _batch(execution, work)
    if batch.accesses is None:
        batch.accesses = _accesses_from_ops(work)
    return batch.accesses


def release_offload_access(execution: _OffloadExecution, work: Hashable) -> int:
    """Drop the issued transfers and producer bindings after this invocation."""
    if not isinstance(execution, _BatchOwner):
        return 0
    entry = execution._offload_access_batches.pop(id(work), None)
    return len(entry[1].issued) if entry is not None else 0


def _event_table(source: EventBindings | None) -> _EventTable:
    """Normalize producer bindings using physical access and output identities."""
    table = _EventTable()
    if source is None:
        return table
    if isinstance(source, Mapping):
        for key, event in source.items():
            if event is None:
                continue
            match key:
                case StateAccess():
                    table.by_access[key.key] = event
                case str():
                    table.by_producer[key] = event
                case (str() as producer, str() as output):
                    table.by_output[producer, output] = event
                case _:
                    table.by_access[key] = event
        return table
    for row in source:
        event = row.get("event")
        if event is None:
            continue
        access = row.get("access")
        identity = row.get("key")
        row_producer = row.get("producer") or row.get("occurrence", "")
        row_output = row.get("output")
        if access is not None:
            table.by_access[access.key] = event
        elif identity:
            table.by_access[tuple(identity)] = event
        elif row_producer and row_output:
            table.by_output[row_producer, row_output] = event
        elif row_producer:
            table.by_producer[row_producer] = event
    return table


def _merge_event_tables(*tables: _EventTable) -> _EventTable:
    merged = _EventTable()
    for table in tables:
        merged.by_access.update(table.by_access)
        merged.by_output.update(table.by_output)
        merged.by_producer.update(table.by_producer)
    return merged


def _has_event_bindings(table: _EventTable | None) -> bool:
    return bool(table)


def _event_for_access(access: StateAccess, table: _EventTable | None) -> Event | None:
    if not table:
        return None
    return (table.by_access.get(access.key)
            or table.by_output.get((access.producer, access.output))
            or table.by_producer.get(access.producer))


def bind_offload_access_events(execution: _OffloadExecution, work: Hashable, bindings: EventBindings) -> int:
    """Bind actual producer outputs for subsequent offload scheduling."""
    batch = _batch(execution, work)
    batch.events = _merge_event_tables(batch.events, _event_table(bindings))
    return len(batch.events)


def _work_event_table(execution: _OffloadExecution, work: Hashable) -> _EventTable:
    return _batch(execution, work).events


def _registered_events(
    execution: _OffloadExecution, work: Hashable, accesses: Iterable[StateAccess],
) -> tuple[Event, ...]:
    registry = _access_registry(execution, work)
    events = (event for access in _unique_accesses(accesses) for event in registry.get(access.key, ()))
    return tuple(dict.fromkeys(events, False))


def _register_access_events(
    execution: _OffloadExecution, work: Hashable, accesses: Iterable[StateAccess], events: tuple[Event, ...],
) -> None:
    # An empty tuple also records a resident access already considered.
    registry = _access_registry(execution, work)
    for access in _unique_accesses(accesses):
        registry[access.key] = events
