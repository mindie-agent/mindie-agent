# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Product host-submit FIFO cursors and captured-replay boundaries.

[Role] Track one physical host FIFO's ordered launch cursor independently of
  device completion.
[Invariants] Host progress is bounded only by actual host dependencies,
  submit work and declared queue capacity. Device completion never gates host
  progress, and host lookahead never changes timing.
[Timeouts & Locks] No waits; callers submit real host tasks through the Engine.
[Side-Effect Policy] Mutates only the cursor record it owns.
"""
from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .contracts import HostProgramSpec
from .engine_types import Event


@dataclass(slots=True)
class HostCursor:
    fifo_role: str
    occurrence_uid: str
    queue_capacity: Slot[int] = EMPTY_SLOT
    captured: bool = False
    submitted: int = 0
    host_completed: int = 0
    active_launches: int = 0
    host_dependency_ports: tuple[str, ...] = ()
    retired: bool = False
    tail_event: Slot[Event] = EMPTY_SLOT

    def can_submit(self) -> bool:
        if self.retired:
            return False
        return not self.queue_capacity.present or self.active_launches < self.queue_capacity.value

    def note_submit(self) -> int:
        if not self.can_submit():
            raise ValueError("host_fifo_queue_full")
        self.submitted += 1
        self.active_launches += 1
        return self.submitted - 1

    def note_host_done(self, sequence: int, event: Event) -> int:
        """Advance the host cursor at host completion, not device completion."""
        self.host_completed = max(self.host_completed, int(sequence) + 1)
        self.active_launches = max(0, self.active_launches - 1)
        if self.active_launches == 0 and self.tail_event.present and self.tail_event.value is event:
            self.tail_event = EMPTY_SLOT
        return self.host_completed

    def retire(self) -> None:
        self.retired = True


def cursor_for(
    fifos: dict[str, HostCursor], fifo_role: str, occurrence_uid: str, spec: HostProgramSpec,
) -> HostCursor:
    key = str(fifo_role)
    cursor = fifos.get(key)
    if cursor is None:
        cursor = HostCursor(
            fifo_role=key, occurrence_uid=occurrence_uid,
            queue_capacity=spec.queue_capacity,
            captured=spec.captured,
            host_dependency_ports=spec.host_dependency_ports,
        )
        fifos[key] = cursor
    return cursor
