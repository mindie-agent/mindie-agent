# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Measured forward, component and step structure shared by profiler and sim."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

StructureReason = Literal[
    "no_complete_layer", "single_operator_only", "no_step_markers", "incomplete_capture", "empty_trace",
]


@dataclass(frozen=True, slots=True)
class ProfileWindow:
    """Window provenance shared by a C7 receipt and its investigation plan."""

    selection_basis: str
    step_source: str
    steady_status: str
    steady_reason: str | None
    largest_internal_bubble_ms: float | None
    unscoped_rank_count: int
    clipped_event_count: int

    def __post_init__(self) -> None:
        labels: tuple[str, ...] = (self.selection_basis, self.step_source, self.steady_status)
        if self.steady_reason is not None:
            labels += (self.steady_reason,)
        if any(not isinstance(s, str) or not s or not s.isprintable() for s in labels):
            raise ValueError("Invalid profiler window description")
        gap = self.largest_internal_bubble_ms
        if gap is not None and (type(gap) not in (int, float) or not 0 <= gap < math.inf):
            raise ValueError("Invalid profiler window gap")
        if type(self.unscoped_rank_count) is not int or self.unscoped_rank_count < 0:
            raise ValueError("Invalid count of ranks with unscoped windows")
        if type(self.clipped_event_count) is not int or self.clipped_event_count < 0:
            raise ValueError("Invalid count of clipped profiler events")

    @classmethod
    def from_wire(cls, row: Mapping[str, object]) -> ProfileWindow:
        basis, source, status = row.get("selection_basis"), row.get("step_source"), row.get("steady_status")
        reason, gap = row.get("steady_reason"), row.get("largest_internal_bubble_ms")
        count, clipped = row.get("unscoped_rank_count"), row.get("clipped_event_count")
        if (not isinstance(basis, str) or not isinstance(source, str) or not isinstance(status, str)
                or "steady_reason" not in row or (reason is not None and not isinstance(reason, str))
                or "largest_internal_bubble_ms" not in row or (gap is not None and not isinstance(gap, (int, float)))
                or not isinstance(count, int) or not isinstance(clipped, int)):
            raise ValueError("Incomplete profiler window")
        return cls(basis, source, status, reason, gap, count, clipped)

    @classmethod
    def from_summary(cls, report: Mapping[str, object]) -> ProfileWindow:
        """Keep a steady-window suggestion distinct from the windows actually analyzed."""
        provenance = report.get("window_provenance")
        suggestion = report.get("steady_window_suggestion")
        basis = (provenance.get("selection_basis") if isinstance(provenance, Mapping)
                 else report.get("comparison_window_basis"))
        status = suggestion.get("status") if isinstance(suggestion, Mapping) else None
        if report.get("simulated") is True:
            status = "not_applicable"
        reason = suggestion.get("reason") if isinstance(suggestion, Mapping) else None
        unscoped_count = 0
        if isinstance(provenance, Mapping) and "missing_forward_ranks" in provenance:
            ranks = provenance["missing_forward_ranks"]
            if not isinstance(ranks, list) or any(not isinstance(rank, str) for rank in ranks):
                raise ValueError("Invalid profiler ranks without a forward window")
            unscoped_count = len(ranks)
        windows = report.get("window_accounting")
        if not isinstance(windows, list):
            raise ValueError("Missing profiler window accounting")
        # step_accounting covers named steps only. Explicit time intervals also have boundaries.
        clipped = 0
        gaps: list[float] = []
        for row in windows:
            if not isinstance(row, Mapping):
                raise ValueError("Invalid profiler window accounting")
            count = row.get("clipped_event_count")
            if type(count) is not int or count < 0:
                raise ValueError("Invalid clipped event count in profiler window")
            clipped += count
            gap = row.get("largest_internal_bubble_ms")
            if gap is not None:
                if type(gap) not in (int, float) or not 0 <= gap < math.inf:
                    raise ValueError("Invalid profiler window gap")
                gaps.append(gap)
        if basis == "explicit_steps" and windows and all(row.get("step") is None for row in windows):
            basis = "explicit_time_window"
        return cls.from_wire({
            "selection_basis": basis, "step_source": report.get("step_source"),
            "steady_status": status, "steady_reason": reason,
            "largest_internal_bubble_ms": max(gaps, default=None), "unscoped_rank_count": unscoped_count,
            "clipped_event_count": clipped,
        })


@dataclass(frozen=True, slots=True)
class DetectedForward:
    start_ns: int
    end_ns: int
    row_indices: tuple[int, ...]
    layer_count: int
    component: Literal["backbone", "draft", "vision"]
    endpoint: Literal["lm_head", "pp_send", "step_marker"]
    graph_model_ids: tuple[str, ...]
    complete: bool
    lm_head_rows: int | None = None


@dataclass(frozen=True, slots=True)
class ComponentScope:
    component: Literal["backbone", "draft", "vision"]
    layer_count: int
    forward_count: int
    is_primary: bool
    hidden_width: int | None
    vocab_width: int | None


@dataclass(frozen=True, slots=True)
class TraceStructure:
    layer_count: int | None
    step_count: int | None
    step_source: Literal["native_marker", "inferred_forwards", "none"]
    complete_forward_count: int
    components: tuple[ComponentScope, ...]
    forwards: tuple[DetectedForward, ...]
    reason: StructureReason | None
