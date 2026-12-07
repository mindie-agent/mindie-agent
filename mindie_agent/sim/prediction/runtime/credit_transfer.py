# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite credit-controlled transfers on the common execution engine.

[Role] Separate serialized transmission, response delay and queue capacity.
[Invariants] A transaction holds a slot through its post-service response.
  One invocation serializes its own transmissions; other invocations contend
  through Engine. Paths are independent, with no inferred store-forward hops.
  Each path conserves rounded wire bytes, including its final transaction.
[Timeouts & Locks] Virtual events only; O(outstanding) tasks per active path.
[Side-Effect Policy] Submits work only to the caller's Engine.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.schema.common import ModelingError

from .engine_types import Event

if TYPE_CHECKING:
    from .engine import Engine


@dataclass(frozen=True, slots=True)
class FiniteTransfer:
    work: Mapping[str, float]
    transaction_bytes: int = 1
    outstanding: Slot[int] = EMPTY_SLOT
    response_ms: float = 0.0

    def __post_init__(self) -> None:
        if (not isinstance(self.transaction_bytes, int) or self.transaction_bytes < 1
                or (self.outstanding.present
                    and (not isinstance(self.outstanding.value, int) or self.outstanding.value < 1))):
            raise ModelingError("transfer_requires_positive_integer_granule_and_slots")
        if not math.isfinite(self.response_ms) or self.response_ms < 0:
            raise ModelingError("transfer_response_delay_invalid")
        if any(not math.isfinite(value) or value < 0 for value in self.work.values()):
            raise ModelingError("transfer_work_invalid")

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        paths: list[Event] = []
        for resource, amount in self.work.items():
            if not amount:
                continue
            if engine.resources[resource].unit != "bytes":
                raise ModelingError(f"transfer_requires_byte_resource:{resource}")
            count = math.ceil(amount / self.transaction_bytes)
            paths.append(self._path(engine, f"{name}:{resource}", ready,
                                    resource, count, owner))
        return engine.submit(name + ":complete", after=tuple(paths) or (ready,), owner=owner)

    def _path(
        self, engine: Engine, name: str, ready: Event, resource: str, count: int, owner: str,
    ) -> Event:
        # With fair sharing and no credit stalls (or a single transaction),
        # one continuous service matches serialized transactions without packet expansion.
        if count == 1 or (
                engine.resources[resource].policy == "fair"
                and (not self.outstanding.present or not self.response_ms)):
            service = engine.submit(
                name + ":service", {resource: count * self.transaction_bytes},
                after=(ready,), owner=owner)
            return engine.submit(name + ":response", after=(service,),
                                 latency=self.response_ms, owner=owner)

        if not self.outstanding.present:
            complete = engine.future(name + ":drained")
            issued = 0

            def finish(_event: Event) -> None:
                engine.resolve(complete)

            def next_transaction(prior: Event) -> None:
                nonlocal issued
                if issued == count:
                    engine.submit(
                        name + ":response", after=(prior,),
                        latency=self.response_ms,
                        on_complete=finish,
                        owner=owner)
                    return
                index = issued
                issued += 1
                engine.submit(
                    f"{name}:transaction{index}:service",
                    {resource: self.transaction_bytes},
                    after=(prior,), on_complete=next_transaction, owner=owner)

            engine.submit(name + ":begin", after=(ready,),
                          on_complete=next_transaction, owner=owner)
            return complete

        complete = engine.future(name + ":drained")
        service_tail = ready
        issued, retired = 0, 0

        def retire(_: Event) -> None:
            nonlocal retired
            retired += 1
            if retired == count:
                engine.resolve(complete)
            elif issued < count:
                issue()

        def issue() -> None:
            nonlocal issued, service_tail
            index = issued
            issued += 1
            service_tail = engine.submit(
                f"{name}:transaction{index}:service", {resource: self.transaction_bytes},
                after=(service_tail,), owner=owner)
            engine.submit(
                f"{name}:transaction{index}:response", after=(service_tail,),
                latency=self.response_ms, on_complete=retire, owner=owner)

        def begin(_prior: Event) -> None:
            for _ in range(min(count, self.outstanding.value)):
                issue()

        engine.submit(name + ":begin", after=(ready,), on_complete=begin, owner=owner)
        return complete
