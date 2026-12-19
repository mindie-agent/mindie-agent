# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project efficiency from the exact evaluated winner or replay explicit geometry."""

from __future__ import annotations

from mindie_agent.sim.agent.case_bridge import case_and_request_to_resolved_step
from mindie_agent.sim.agent.compare import extract_bottlenecks_ns
from mindie_agent.sim.frontend import admit_and_compile_step, evaluate_compiled_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.runtime_advisor import ReplayStepCounts
from mindie_agent.sim.schema.json_wire import JsonTree
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest


def project_efficiency(
    origin: EvaluatedOriginReceipt, request: StepRequest, *, counts: Slot[ReplayStepCounts] = EMPTY_SLOT,
) -> dict[str, JsonTree]:
    """Partition elapsed time by exposed work, including waits, from the original schedule."""
    summary = origin.summary
    span_ns = summary.step_span_ns or max(1, round(summary.step_span_us * 1000))
    costs = extract_bottlenecks_ns(origin, span_ns)
    # A sealed receipt counts kernels, not the integration steps taken within them.
    # Do not run the winner again solely to fill in missing execution telemetry.
    backend = "c_native" if summary.native_op_count else "python"
    if counts.present:
        backend = "c_native" if counts.value.native_steps else "python"
    return {
        "schema": "mindie-sim.efficiency-4d/2",
        "sku": origin.hardware_env.canonical_sku,
        "phase": request.phase,
        "span_ms": round(span_ns / 1_000_000, 6),
        "dominant_bottleneck": costs[0][0].value,
        "bottleneck_shares_pct": {key.value: 100.0 * ns / span_ns for key, ns in costs},
        "fits_hbm": origin.memory.fits_hbm,
        "admission_mode": origin.admission_mode.value,
        "provenance_tier": origin.provenance_tier.value,
        "ledger_sha256": origin.ledger_sha256,
        "geometry": {
            "phase": request.phase, "scope": request.scope, "sequences": request.sequences,
            "tokens": request.tokens, "context": request.context,
        },
        "accelerator_use": {
            "backend": backend if origin.kernels or counts.present else "unobserved",
            "native_steps": counts.value.native_steps if counts.present else None,
            "python_steps": counts.value.python_steps if counts.present else None,
            "native_op_count": summary.native_op_count,
            "python_continuation_count": summary.python_continuation_count,
            "scope": "winner_replay",
        },
    }


def evaluate_efficiency(
    case: Case, request: StepRequest, primitive_table: PrimitiveTable | None,
) -> dict[str, JsonTree]:
    """An explicit override changes the step only. Preserve bound model and hardware facts."""
    status: JsonObject = {}
    if primitive_table is not None or request.scope != "model":
        spine = CanonicalOriginSpine(case, primitive_table=Slot.of(primitive_table) if primitive_table else Slot())
        invocation = spine.resolve_invocation(request)
        plan = spine.compile_physical_plan(invocation.program, invocation)
        origin = spine.evaluate(plan, request.scope, accel_observer=Slot.of(status.update))
        return project_efficiency(origin, request, counts=Slot.of(ReplayStepCounts.from_status(status)))
    step = case_and_request_to_resolved_step(case, request)
    compiled = evaluate_compiled_step(admit_and_compile_step(step, evaluate=False), accel_observer=Slot.of(status.update))
    return {
        **project_efficiency(compiled.evaluated_origin.value, request, counts=Slot.of(ReplayStepCounts.from_status(status))),
        "spec_digest": step.spec_digest,
        "resolved_digest": step.resolved_digest,
        "realized_execution_sha256": compiled.realized_execution_sha256,
    }
