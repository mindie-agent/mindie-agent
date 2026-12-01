# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project canonical structure and evaluated measurements from a compiled step."""

from mindie_agent.sim.ir import canonical_json_value
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.schema.common import ModelingError

from .native_projection import project_native_call_receipt


def export_evaluated_structure(
    graph: LogicalModelGraph,
    plan: PhysicalKernelPlan,
    receipt: EvaluatedOriginReceipt,
) -> dict[str, object]:
    """Publish logical, physical, and evaluation records with their canonical identities."""
    graph_sha = graph.logical_graph_sha256
    plan_sha = plan.physical_plan_sha256
    if graph_sha != plan.logical_graph_sha256 or plan_sha != receipt.physical_plan_sha256:
        raise ModelingError("structure_receipt_identity_mismatch")
    evaluated_by_occurrence = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    return {
        "logical_graph_sha256": graph_sha,
        "physical_plan_sha256": plan_sha,
        "receipt_sha256": receipt.receipt_sha256,
        "logical_graph": canonical_json_value(graph),
        "physical_plan": canonical_json_value(plan),
        "evaluation": canonical_json_value(receipt),
        "active_mechanisms": sorted(receipt.feature_receipt.executed_feature_ids) if receipt.feature_receipt else [],
        "sequence_parallel": plan.feature_plan.parallel.sp_enabled if plan.feature_plan else None,
        "native_calls": [
            project_native_call_receipt(op, evaluated_by_occurrence.get(op.occurrence_key))
            for _, ops in plan.kernels_by_rank
            for op in ops
        ],
    }
