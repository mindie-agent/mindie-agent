# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-stream event builders and declarative capture-intent scope management.

[Role] Construct ``CrossStreamEventSpec`` records (``record_event`` /
  ``wait_event``) and manage lexical ``CaptureIntentSpec`` scopes for
  ``LogicalGraphBuilder``.
[Invariants]
  * Cross-stream events never masquerade as data tensors; they bind explicit
    ``EventId`` and ``StreamId`` handles only.
  * ``CaptureIntentStack`` records strictly unverified frontend capture intent;
    final capture boundary eligibility belongs to post-ABI lowering/graph passes.
[Timeouts & Locks] Pure O(1) metadata stack; no I/O or locks.
[Side-Effect Policy] Mutates only instance-local scope stacks.
"""
from __future__ import annotations

from types import TracebackType

from mindie_agent.sim.ir.bindings import RegionId
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentMode,
    CaptureIntentSpec,
    CrossStreamEventSpec,
    EventId,
    StreamId,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot


def build_record_event_spec(
    event_id: EventId,
    stream_id: StreamId,
    *,
    peer_stream_id: Slot[StreamId] = EMPTY_SLOT,
    replica: int = 0,
) -> CrossStreamEventSpec:
    """Build a declarative cross-stream ``record_event`` contract."""
    return CrossStreamEventSpec(
        event_id=event_id,
        op_kind="record_event",
        stream_id=stream_id,
        peer_stream_id=peer_stream_id,
        replica=replica,
    )


def build_wait_event_spec(
    event_id: EventId,
    stream_id: StreamId,
    *,
    peer_stream_id: Slot[StreamId] = EMPTY_SLOT,
    replica: int = 0,
) -> CrossStreamEventSpec:
    """Build a declarative cross-stream ``wait_event`` contract."""
    return CrossStreamEventSpec(
        event_id=event_id,
        op_kind="wait_event",
        stream_id=stream_id,
        peer_stream_id=peer_stream_id,
        replica=replica,
    )


class CaptureRegionScope:
    """Context manager pushing and popping one frontend ``CaptureIntentSpec``."""

    def __init__(self, stack: CaptureIntentStack, intent: CaptureIntentSpec) -> None:
        self._stack = stack
        self._intent = intent

    def __enter__(self) -> CaptureIntentSpec:
        self._stack.push(self._intent)
        return self._intent

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._stack.pop()


class CaptureIntentStack:
    """Lexical stack of declarative frontend capture intents."""

    def __init__(self, default_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> None:
        self._stack: list[Slot[CaptureIntentSpec]] = [default_intent]

    @property
    def current(self) -> Slot[CaptureIntentSpec]:
        return self._stack[-1]

    def push(self, intent: CaptureIntentSpec) -> None:
        self._stack.append(Slot.of(intent))

    def pop(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    def region(
        self,
        capture_mode: CaptureIntentMode,
        *,
        capture_region_id: Slot[RegionId] = EMPTY_SLOT,
        allow_fallback_eager: bool = False,
    ) -> CaptureRegionScope:
        intent = CaptureIntentSpec(
            capture_mode=capture_mode,
            capture_region_id=capture_region_id,
            allow_fallback_eager=allow_fallback_eager,
        )
        return CaptureRegionScope(self, intent)


__all__ = (
    "CaptureIntentStack",
    "CaptureRegionScope",
    "build_record_event_spec",
    "build_wait_event_spec",
)
