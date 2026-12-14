# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble projections of one immutable execution without rerunning the plan."""

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError

from .attribution import build_attribution, capture_execution
from .bounds import build_bounds, check_bounds
from .contracts import ModelingExecution, ModelingReport
from .fusion_finder import search_fusions
from .opportunity_engine import ModelingReplay, search_optimizations


def record_plan_execution(
    plan: PhysicalKernelPlan, scope: ReceiptScope,
) -> tuple[EvaluatedOriginReceipt, ModelingExecution]:
    """Capture grants and receipt from one replay and release the Engine on every exit."""
    receipt, engine, table = CanonicalOriginSpine.evaluate_recorded_plan(plan, scope=scope)
    try:
        execution = capture_execution(engine, primitive_table=table)
    finally:
        engine.close()
    if execution.trace.span_ns != receipt.summary.step_span_ns:
        raise ModelingError("modeling_receipt_span_mismatch")
    return receipt, execution


def build_modeling_report(
    execution: ModelingExecution, *, replay: Slot[ModelingReplay] = EMPTY_SLOT,
) -> ModelingReport:
    """Project one execution, optionally evaluating physically bound alternatives."""
    attribution = build_attribution(execution)
    bounds = build_bounds(execution)
    if not check_bounds(execution, bounds):
        raise ModelingError("modeling_report_bound_witness_mismatch")
    digest = execution.primitive_table.envelope_sha256
    if not replay.present:
        return ModelingReport(
            attribution, bounds, digest, physical_plan_sha256=execution.trace.physical_plan_sha256,
            origin_receipt_sha256=execution.trace.origin_receipt_sha256,
        )
    context = replay.value
    fusions = search_fusions(execution, context)
    optimizations = search_optimizations(execution, context)
    return ModelingReport(
        attribution, bounds, digest, fusions.opportunities, optimizations.opportunities, fusions.candidates, fusions.evaluated,
        optimizations.candidates, optimizations.evaluated,
        physical_plan_sha256=execution.trace.physical_plan_sha256,
        origin_receipt_sha256=execution.trace.origin_receipt_sha256,
    )
