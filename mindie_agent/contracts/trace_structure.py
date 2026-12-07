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

from dataclasses import dataclass
from typing import Literal

StructureReason = Literal[
    "no_complete_layer", "single_operator_only", "no_step_markers", "incomplete_capture", "empty_trace",
]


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
