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

from collections.abc import Mapping, Sequence
from sqlite3 import Connection
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.schema.step import LoweringRequest, RankOps, ResolvedBase
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.schema.workload import RequestView


class _PrimitiveTrainingStore(Protocol):
    @property
    def connection(self) -> Connection: ...


class _PreparedGraph(Protocol):
    @property
    def base(self) -> ResolvedBase: ...

    @property
    def executable(self) -> tuple[RankOps, ...]: ...

    @property
    def streams(self) -> tuple[StreamPlan, ...]: ...

    @property
    def request_views(self) -> Mapping[int, tuple[RequestView, ...]]: ...


class _PreparedRewriteStep(Protocol):
    @property
    def case(self) -> Case: ...

    @property
    def graph(self) -> _PreparedGraph: ...

    @property
    def graph_id(self) -> str: ...

    @property
    def operators(self) -> Sequence[OpSpec]: ...

    @property
    def scenario_contract(self) -> ScenarioContract | None: ...

    @property
    def runtime_quant_plan(self) -> RuntimeQuantPlan | None: ...

    @property
    def semantic_regions(self) -> tuple[SemanticRegion, ...]: ...


if TYPE_CHECKING:
    PreparedStep = _PreparedRewriteStep
else:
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
        case, request.step.value if request.step.present else None,
        stack_id=request.stack.value if request.stack.present else None, tier=request.tier,
    )
    return compiler.lower(
        case, request, scenario_contract=scenario,
        runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )
