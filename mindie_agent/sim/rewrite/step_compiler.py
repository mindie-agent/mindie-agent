# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""The step compilation boundary used by rewrite and sweep policies."""
from __future__ import annotations

from typing import Protocol

from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.schema.step import LoweringRequest

PreparedStep = CanonicalOriginSpine.PreparedStep


class StepCompiler(Protocol):
    def lower(
        self,
        case: Case,
        request: LoweringRequest,
        /,
        *,
        scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan,
        stack_lowering_plan: StackLoweringPlan,
    ) -> PreparedStep: ...


def compile_step(
    case: Case, request: LoweringRequest, *, spine: StepCompiler | None = None,
) -> PreparedStep:
    compiler = CanonicalOriginSpine(case) if spine is None else spine
    scenario, quant, lowering = resolve_step_contracts(
        case, request.step, stack_id=request.stack, tier=request.tier,
    )
    return compiler.lower(
        case, request, scenario_contract=scenario,
        runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )
