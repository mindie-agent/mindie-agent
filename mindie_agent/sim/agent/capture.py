# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decode profiler Case documents at the Sim boundary, keeping observations out of prediction."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .case_bridge import CaptureReplayRequest, CaseDocument, CheckpointInput, decode_capture_request
from .case_bridge import read_profiler_case as read_profiler_case

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import StepRequest


@dataclass(frozen=True, slots=True)
class _CaptureStep:
    primitive_table: Slot[PrimitiveTable]
    evaluated_origin: EvaluatedOriginReceipt
    physical_plan: PhysicalKernelPlan


def _compose_capture_case(request: CaptureReplayRequest) -> Case:
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.resolve.scenario import resolve_bound_scenario

    return resolve_deployment(resolve_bound_scenario(request.spec, request.model)).as_case()


def _evaluate_capture_step(case: Case, request: StepRequest) -> _CaptureStep:
    from mindie_agent.sim.frontend import compile_logical_step, evaluate_compiled_step
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.resolve import resolve_step
    from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
    from mindie_agent.sim.resolve.deployment import deployment_primitives
    from mindie_agent.sim.schema.runtime_contracts import reject_diagnostic_case

    reject_diagnostic_case(case)
    resolved = case_request_to_resolved_step(case, request)
    capture = resolved.scenario.capture
    # The witness owns the physical bucket. Re-resolve to bind padding, ranks and the digest together.
    declared = replace(
        capture,
        decode_capture_buckets=case.runtime.graph_capture_keys or capture.decode_capture_buckets,
        piecewise_capture_buckets=case.runtime.piecewise_capture_keys or capture.piecewise_capture_buckets,
    )
    if declared != capture:
        resolved = resolve_step(
            replace(resolved.scenario, capture=declared), resolved.request,
            state_version=request.state_version, placement=request.requests_by_replica,
        )
    if request.padded_tokens and request.padded_tokens != resolved.padded_tokens:
        raise ValueError("capture_padded_tokens_mismatch")
    compiled = evaluate_compiled_step(compile_logical_step(resolved, scope=request.scope))
    return _CaptureStep(
        primitive_table=Slot.of(deployment_primitives(resolved.scenario)),
        evaluated_origin=compiled.evaluated_origin.value,
        physical_plan=compiled.physical_plan,
    )


class CapturePredictor:
    """Picklable clean-sheet ``CapturePredictionApi`` backed by ``sim.spec``/``resolve``/``frontend``."""

    def compose_case(
        self, model: CheckpointInput, hardware: str, *, options: CaseDocument,
    ) -> Case:
        return _compose_capture_case(decode_capture_request(model, hardware, options))

    def evaluate_step(self, case: Case, request: StepRequest, /) -> _CaptureStep:
        return _evaluate_capture_step(case, request)
