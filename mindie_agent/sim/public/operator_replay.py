# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay caller-declared operators with the same leaves used by the origin spine."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Concatenate, ParamSpec, TypeAlias, TypeVar

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import FUSED_MOE_IMPLEMENTATIONS, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.body_defaults import consume_target_declaration
from mindie_agent.sim.prediction.evaluation import select_execution_programs
from mindie_agent.sim.prediction.frontend.leaf_replay import LeafReplayPrograms
from mindie_agent.sim.prediction.program.recipes import HUB_BOUND_OPERATOR_FAMILIES
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.step import CaseInput, StepRequest

_P = ParamSpec("_P")
_Result = TypeVar("_Result")
_DeclaredOp: TypeAlias = LogicalOpNode
_Operators: TypeAlias = Sequence[_DeclaredOp] | Mapping[int, Sequence[_DeclaredOp]]


def _node_program_label(node: LogicalOpNode) -> str:
    lw = node.execution.lowering
    return (
        lw.kernel.value.value if lw.kernel.present
        else lw.implementation.value if lw.implementation.present
        else lw.native_kind.value.value if lw.native_kind.present
        else lw.aclnn_symbol.value.value if lw.aclnn_symbol.present else ""
    )


def _is_fused_megamoe_node(op: LogicalOpNode | PhysicalKernelOp) -> bool:
    if isinstance(op, PhysicalKernelOp):
        return op.family == "megamoe" or op.fused_expert_geometry.present
    lw = op.execution.lowering
    return (
        op.semantic_kind == "megamoe"
        or op.execution.moe.megamoe_geometry.present
        or (lw.native_kind.present and lw.native_kind.value.value == "MegaMoe")
        or lw.implementation.value_or("") in FUSED_MOE_IMPLEMENTATIONS
    )


def _uses_leaf_program_node(op: LogicalOpNode | PhysicalKernelOp) -> bool:
    family = op.semantic_kind if isinstance(op, LogicalOpNode) else op.family
    return family in HUB_BOUND_OPERATOR_FAMILIES or _is_fused_megamoe_node(op)


def with_leaf_replay(
    replay: Callable[Concatenate[CaseInput, _Operators, _P], _Result],
) -> Callable[Concatenate[CaseInput, _Operators, _P], _Result]:
    """Bind default attention and indexer programs before entering replay."""
    @wraps(replay)
    def run(case: CaseInput, ops: _Operators, /, *args: _P.args, **options: _P.kwargs) -> _Result:
        if options.get("recipes") is None and options.get("evaluation") is None:
            groups = ops.values() if isinstance(ops, Mapping) else (ops,)
            if any(_uses_leaf_program_node(op) for group in groups for op in group):
                case = consume_target_declaration(parse_case(case), ops)
                book = select_execution_programs(case.runtime.kernels)
                feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT
                if any(_is_fused_megamoe_node(op) for group in groups for op in group):
                    request = StepRequest("decode", tokens=1, context=0, sequences=1, scope="body")
                    environment = CanonicalOriginSpine(case).resolve_environment(request)
                    feature_plan = Slot.of(environment.feature_plan)
                options["recipes"] = LeafReplayPrograms(book, case, feature_plan=feature_plan)
        return replay(case, ops, *args, **options)

    return run
