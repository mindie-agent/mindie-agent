# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-device profiler window and the JSON wire shape of its design comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

from .reconciliation import ObservedKernelRecord

_Record = dict[str, object]


@dataclass(frozen=True, slots=True)
class TraceWindow:
    """Half-open source rows (zero-based), device nanoseconds or numeric step IDs.

    Excerpts need not be contiguous in their original capture. Only claim a
    complete phase or layer range when the capture includes every device event.
    """

    phase: Literal["prefill", "decode"]
    unit: Literal["rows", "time_ns", "steps"]
    start: int
    stop: int
    scope: Literal["excerpt", "layers", "phase"] = "excerpt"
    layer_start: int = 0
    layer_stop: int = 0
    device_id: int = -1
    rank: int = 0

    def __post_init__(self) -> None:
        if self.phase not in ("prefill", "decode") or self.unit not in ("rows", "time_ns", "steps"):
            raise ValueError("expected prefill/decode and rows/time_ns/steps")
        if self.scope not in ("excerpt", "layers", "phase"):
            raise ValueError("unknown trace scope")
        if (
            any(
                type(x) is not int
                for x in (
                    self.start,
                    self.stop,
                    self.layer_start,
                    self.layer_stop,
                    self.device_id,
                    self.rank,
                )
            )
            or not 0 <= self.start < self.stop
            or self.device_id < -1
            or self.rank < 0
        ):
            raise ValueError("invalid half-open trace window or device")
        if (self.layer_start, self.layer_stop) != (0, 0):
            if not 0 <= self.layer_start < self.layer_stop or self.scope == "phase":
                raise ValueError("invalid layer interval")
        elif self.scope == "layers":
            raise ValueError("complete layer comparison needs layer_start and layer_stop")

    def includes(self, row: ObservedKernelRecord) -> bool:
        if self.device_id >= 0 and row.device_id != self.device_id:
            return False
        if self.unit == "time_ns":
            begin, end = row.interval_ns
            return begin < self.stop and end > self.start
        if self.unit == "rows":
            index = row.source_row_index
            return index is not None and self.start <= index < self.stop
        return bool(
            row.step
            and not row.step.inferred
            and row.step.step_id.isdecimal()
            and self.start <= int(row.step.step_id) < self.stop
        )


class TaggedRow(TypedDict):
    kind: str
    name: str
    status: str


class TraceSource(TypedDict):
    file: str
    sha256: str
    window: dict[str, int | str]
    device_id: int
    selected_rows: int
    normalized_device_rows: int
    removed_or_tagged: list[TaggedRow]


class ReconciledWindow(TypedDict):
    schema: Literal["mindie-feature-trace-reconciliation/1"]
    design: _Record
    plan: int
    decision_id: str
    source: TraceSource
    interval_ns: list[int]
    repeats: int
    events: list[_Record]
    charges: list[_Record]
    categories: list[_Record]
    end_to_end: _Record
    alerts: list[_Record]
    host_bubble: _Record
    window_alerts: list[_Record]


class FeatureTraceReport(ReconciledWindow):
    calibration: _Record
