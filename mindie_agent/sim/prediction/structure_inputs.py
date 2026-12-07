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

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_graph import structure_inputs_from_graphs
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, PlainJsonValue
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import Phase, Scope

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.mechanism import Geometry
    from mindie_agent.sim.prediction.structure_graph import _LegacyValue


class StructureOptions(TypedDict):
    model: JsonObject
    source: Mapping[str, JsonValue | PlainJsonValue] | None
    kernels: JsonObject
    expand_calls: bool
    resource_graphs: Mapping[int, Sequence[OpSpec]]
    resource_geometries: Mapping[tuple[int, int], Geometry]
    execution: Mapping[str, _LegacyValue]


def prepare_structure_inputs(
    case: Case | Mapping[str, PlainJsonValue], *, phase: Phase, tokens: int, context: int = 0,
    sequences: int | Sequence[int] = 1, scope: Scope = "model",
    source: Mapping[str, JsonValue | PlainJsonValue] | None = None, expand_calls: bool = True,
    apply_body_defaults: bool = True, replicas: Sequence[int] | None = None,
    draft_prepare: bool = False, media_tokens_per_sequence: int | None = None,
) -> tuple[Mapping[int, Sequence[OpSpec]], StructureOptions]:
    """Bind the complete cohort once before choosing an export consumer."""
    if not isinstance(draft_prepare, bool):
        raise ValueError("structure_draft_prepare_must_be_bool")
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.prediction.spine import default_spine
    from mindie_agent.sim.schema.step import LoweringRequest, StepRequest

    parsed = parse_case(case)
    step = StepRequest(
        phase, tokens, context, sequences if isinstance(sequences, int) else tuple(sequences), scope,
        draft_prepare=draft_prepare, media_tokens_per_sequence=EMPTY_SLOT if media_tokens_per_sequence is None else Slot.of(media_tokens_per_sequence),
    )
    scenario, quant, lowering = resolve_step_contracts(parsed, step)
    spine = default_spine()
    prepared = spine.prepare_base(
        parsed, LoweringRequest(step=Slot.of(step), apply_body_defaults=apply_body_defaults),
        scenario_contract=scenario, runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )
    rewritten = spine.rewrite.apply(prepared)
    target_graphs = rewritten.target_graphs
    if target_graphs is None:
        raise ModelingError("structure_target_graphs_missing")
    return structure_inputs_from_graphs(
        prepared.case, target_graphs,
        physical_graphs={entry.replica: entry.ops for entry in rewritten.executable},
        phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope, source=source,
        expand_calls=expand_calls, apply_body_defaults=apply_body_defaults,
        replicas=replicas, draft_prepare=draft_prepare,
        media_tokens_per_sequence=media_tokens_per_sequence,
    )
