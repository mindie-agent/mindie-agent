# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared dependency redirection for graph contractions."""
from collections.abc import Iterable, Mapping

from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.program.recipes import expand_call
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.operators import rewritten_control_edges as rewritten_control_edges
from mindie_agent.sim.schema.workload import RequestView


def bind_capture_regions(ops: tuple[OpSpec, ...], views: tuple[RequestView, ...],
                         runtime: Software) -> tuple[OpSpec, ...]:
    """Apply the graph boundary after source calls have expanded into kernels."""
    policy = GraphPolicy()
    bucket, scope = policy.select(views, runtime)
    if scope == "none":
        return tuple(ops)
    phase = views[0].phase
    phases = {view.phase for view in views}
    invocation = ",".join(view.request_id for view in views)
    pool = f"{phase if len(phases) == 1 else 'mixed'}:{bucket}"
    return policy.apply(ops, scope, runtime, pool_key=pool, invocation_id=invocation,
                        phase=phase if len(phases) == 1 else None)


def expand_source_calls(operators: tuple[OpSpec, ...], kernels: Mapping[str, JsonValue]) -> tuple[OpSpec, ...]:
    """Retain source-owned call expansion before binding the resulting kernel ABIs."""
    del kernels
    from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
        expand_dcp_merge_call,
    )

    executable: list[OpSpec] = []
    for op in operators:
        if op.source_boundary == "call" and op.recipe == "dcp_lse_merge":
            executable.extend(
                kernel.with_source_call_capture(op)
                for kernel in expand_call(op, expand_dcp_merge_call)
            )
        elif op.source_boundary == "call":
            raise ModelingError(f"source_kernel_expansion_required:{op.op_id}:{op.recipe}")
        else:
            executable.append(op)
    return tuple(executable)


def remap_dependencies(
    dependencies: Iterable[str], aliases: Mapping[str, str],
) -> tuple[str, ...]:
    """Redirect producer IDs and retain first-occurrence order."""
    return tuple(dict.fromkeys((aliases.get(dep, dep) for dep in dependencies), True))


rewritten_control_metadata = rewritten_control_edges


def contraction_features(family: str, sources: tuple[str, ...]) -> tuple[str, ...]:
    if family == "add_rmsnorm_quant" and len(sources) > 1:
        return ("add_rmsnorm_quant_fusion",)
    return ()
