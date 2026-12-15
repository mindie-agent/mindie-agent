# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower a case into structural graph inputs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypedDict

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, PlainJsonValue
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import Phase, Scope

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.structure_graph import _LegacyValue


class StructureOptions(TypedDict):
    model: JsonObject
    source: Mapping[str, JsonValue | PlainJsonValue] | None
    kernels: JsonObject
    expand_calls: bool
    resource_graphs: Mapping[int, Sequence[LogicalOpNode]]
    resource_geometries: Mapping[tuple[int, int], Geometry]
    execution: Mapping[str, _LegacyValue]


def prepare_structure_inputs(
    case: Case | Mapping[str, PlainJsonValue], *, phase: Phase, tokens: int, context: int = 0,
    sequences: int | Sequence[int] = 1, scope: Scope = "model",
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
) -> tuple[Mapping[int, Sequence[LogicalOpNode]], StructureOptions]:
    """Bind the complete cohort once before choosing an export consumer."""
    if not isinstance(draft_prepare, bool):
        raise ValueError("structure_draft_prepare_must_be_bool")
    del case, phase, tokens, context, sequences, scope, source, expand_calls, apply_body_defaults, replicas, media_tokens_per_sequence
    raise ModelingError("resolve_step_contracts_requires_sim_resolve")
