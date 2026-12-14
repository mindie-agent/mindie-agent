# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Expose one causal execution and admissible counterfactuals to the SDK.

[Role] Recompile candidate cases through the same public step compiler.
[Invariants] The requested case remains immutable. A reported saving needs
a completed Engine replay, with the workload and primitive table held fixed.
[Timeouts & Locks] Honor the caller's active deadline. No persistent state.
[Side-Effect Policy] All changes are local to this evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import Token
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.compose.runtime import resolve_step_contracts, sync_case_lowerings_from_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, _validate_case_plan
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import ModelingReport, OptimizationKind
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling import (
    ModelingReplay,
    OptimizationTrial,
    build_modeling_report,
)
from mindie_agent.sim.modeling.comparison import compare_plans
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.modeling.static_gamma import (
    StaticGammaCandidate,
    build_static_gamma_candidate,
)
from mindie_agent.sim.prediction.evaluation import ACTIVE_DEADLINE_MONO, check_active_deadline
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case, reject_diagnostic_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack import STACK_HOOKS
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest
from mindie_agent.sim.schema.workload import RequestView

from .api_support import compile_origin_step


def _candidate_request(base: Case, candidate: Case, request: StepRequest) -> StepRequest:
    """Conserve total global sequences across DP topologies when repartitioning the same chips."""
    base_dp = base.runtime.parallel.external_dp * base.runtime.parallel.dp
    cand_dp = candidate.runtime.parallel.external_dp * candidate.runtime.parallel.dp
    if cand_dp == base_dp:
        return request
    if request.requests_by_replica:
        flat = tuple(item for _, views in request.requests_by_replica for item in views)
        if len(flat) < cand_dp:
            raise ModelingError("comparison_cross_topology_request_indivisible")
        quotient, remainder = divmod(len(flat), cand_dp)
        grouped: list[tuple[int, tuple[RequestView, ...]]] = []
        offset = 0
        for replica in range(cand_dp):
            size = quotient + (1 if replica < remainder else 0)
            grouped.append((replica, flat[offset:offset + size]))
            offset += size
        return replace(request, requests_by_replica=tuple(grouped))
    if request.requests:
        return request
    total_seqs = sum(request.sequences) if isinstance(request.sequences, tuple) else request.sequences * base_dp
    if total_seqs < cand_dp:
        raise ModelingError("comparison_cross_topology_request_indivisible")
    quotient, remainder = divmod(total_seqs, cand_dp)
    distributed = tuple(quotient + (1 if idx < remainder else 0) for idx in range(cand_dp))
    return replace(request, sequences=distributed)


def compare_cases(
    case: Case, request: StepRequest, *, alternatives: Sequence[tuple[str, Case]],
    target_reduction_pct: int, replay: ReplayOptions, primitive_table: PrimitiveTable | None,
    local_fusion: bool, local_trials: bool,
) -> ModelingComparison:
    """Compile one variant at a time and preserve alternatives in caller order."""
    if replay.include_submission or replay.isolated or replay.event_limit:
        raise ModelingError("modeling_requires_complete_step")

    def prepare(candidate: Case) -> ModelingReplay:
        check_active_deadline()
        reject_diagnostic_case(candidate)
        if (case.machine != candidate.machine or case.model != candidate.model
                or case.workload != candidate.workload or case.runtime.stack_version != candidate.runtime.stack_version):
            raise ModelingError("comparison_changed_workload_or_stack")
        candidate_request = _candidate_request(case, candidate, request)
        _, _, logical, plan = compile_origin_step(candidate, candidate_request, primitive_table=primitive_table)
        _validate_case_plan(candidate, candidate_request, plan)
        return ModelingReplay(plan, logical, candidate_request.scope)

    token = _deadline(replay)
    try:
        return compare_plans(
            prepare(case), ((name, prepare(variant)) for name, variant in alternatives),
            target_reduction_pct=target_reduction_pct, local_fusion=local_fusion, local_trials=local_trials,
        )
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _graph_case(case: Case, request: StepRequest) -> Case:
    """Ask the pinned adapter for capture keys, schedules and deployment bindings."""
    rt = case.runtime
    contract = rt.spine_contract.value
    options = replace(contract.requested_options, cudagraph_mode="FULL")
    requested = replace(contract, requested_options=options)
    overrides = rt.execution_overrides
    if overrides.execution_policy.present:
        overrides = replace(overrides, execution_policy=Slot.of(replace(
            overrides.execution_policy.value, graph_capture_mode=Slot.of("full"),
            captured_execution_mode=Slot.of("FULL"), enable_npugraph_ex=Slot.of(True),
        )))
    candidate = replace(case, runtime=replace(
        rt, graph_mode="full", graph_capture_mode="full", enable_npugraph_ex=True,
        stack_context=replace(rt.stack_context, captured_execution_mode="FULL"),
        execution_overrides=overrides,
        spine_contract=Slot.of(requested),
    ))
    scenario, quant, lowering = resolve_step_contracts(candidate, request)
    candidate = replace(candidate, runtime=replace(candidate.runtime, spine_contract=Slot.of(replace(
        requested, scenario_contract_digest=scenario.digest(), quant_plan_digest=quant.plan_digest,
        lowering_plan_digest=lowering.plan_digest, recipe_bindings_count=len(lowering.recipe_bindings),
    ))))
    runtime = candidate.runtime.to_dict()
    sync_case_lowerings_from_plan({"runtime": runtime}, lowering)
    return parse_case({**candidate.to_dict(), "runtime": runtime})


def _can_offer_capture(case: Case, request: StepRequest) -> bool:
    rt = case.runtime
    if (request.phase != "decode" or rt.graph_capture_mode != "none" or not rt.enable_torch_compile
            or not rt.spine_contract.present or rt.engine_feature_essence.present):
        return False
    contract = rt.spine_contract.value
    opts = contract.requested_options
    return (
        contract.stack_id == STACK_HOOKS.get().default_stack_id.replace("_", "-") and contract.stack_track != "eager"
        and not opts.enforce_eager.value_or(False)
        and "aclgraph_decode_capture" not in opts.exclude_optimizations
    )


def _trial(
    kind: OptimizationKind, candidate: Case, request: StepRequest, table: PrimitiveTable | None,
) -> OptimizationTrial:
    check_active_deadline()
    reject_diagnostic_case(candidate)
    _, _, logical, plan = compile_origin_step(candidate, request, primitive_table=table)
    _validate_case_plan(candidate, request, plan)
    return OptimizationTrial(kind, plan, logical)


def model_case(
    case: Case, request: StepRequest, *, replay: ReplayOptions,
    primitive_table: PrimitiveTable | None, search: bool,
    alternatives: Sequence[tuple[OptimizationKind, Case]], max_trials: int | Literal["unlimited"],
) -> ModelingReport:
    """Record one execution, then evaluate only separately declared alternatives."""
    token = _deadline(replay)
    try:
        reject_diagnostic_case(case)
        check_active_deadline()
        _, _, logical, plan = compile_origin_step(case, request, primitive_table=primitive_table)
        _, report = model_compiled_step(
            case, request, logical, plan, replay=replay, primitive_table=primitive_table,
            search=search, alternatives=alternatives, max_trials=max_trials,
        )
        return report
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _deadline(replay: ReplayOptions) -> Token[Slot[float]]:
    active = ACTIVE_DEADLINE_MONO.get()
    if replay.deadline_mono.present and (not active.present or replay.deadline_mono.value < active.value):
        active = replay.deadline_mono
    return ACTIVE_DEADLINE_MONO.set(active)


def model_compiled_step(
    case: Case, request: StepRequest, logical: LogicalModelGraph, plan: PhysicalKernelPlan, *,
    replay: ReplayOptions, primitive_table: PrimitiveTable | None,
    search: bool, max_trials: int | Literal["unlimited"],
    alternatives: Sequence[tuple[OptimizationKind, Case]] = (),
) -> tuple[EvaluatedOriginReceipt, ModelingReport]:
    """Record the projection's own plan once and keep its native receipt intact."""
    reject_diagnostic_case(case)
    if replay.include_submission or replay.isolated or replay.event_limit:
        raise ModelingError("modeling_requires_complete_step")
    if max_trials != "unlimited" and (type(max_trials) is not int or max_trials <= 0):
        raise ModelingError("modeling_positive_trial_budget_required")
    token = _deadline(replay)
    try:
        check_active_deadline()
        _validate_case_plan(case, request, plan)
        receipt, execution = record_plan_execution(plan, request.scope)
        # Only the loader's table carries verified file provenance. The Engine's
        # envelope is a replay view, never a new source of calibration data.
        trials = [_trial(kind, variant, request, primitive_table) for kind, variant in alternatives]
        if (search and _can_offer_capture(case, request)
                and all(item.kind != OptimizationKind.ACL_GRAPH for item in trials)):
            candidate = _graph_case(case, request)
            if candidate.runtime.graph_capture_keys:
                trial = _trial(OptimizationKind.ACL_GRAPH, candidate, request, primitive_table)
                if any(op.capture_mode != "eager" for _, rank in trial.plan.kernels_by_rank for op in rank):
                    trials.append(trial)
        context = Slot.of(ModelingReplay(plan, logical, request.scope, tuple(trials), max_trials, discover=search)) if (
            search or trials
        ) else EMPTY_SLOT
        check_active_deadline()
        return receipt, build_modeling_report(execution, replay=context)
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def prepare_static_gamma_trial(
    case: Case, request: StepRequest, *,
    replay: ReplayOptions, primitive_table: PrimitiveTable | None,
) -> Slot[StaticGammaCandidate]:
    """Build an opt-in static-gamma substitution candidate through the origin spine."""
    reject_diagnostic_case(case)
    token = _deadline(replay)
    try:
        check_active_deadline()
        spine = CanonicalOriginSpine(
            case, primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT,
        )
        return build_static_gamma_candidate(spine, spine.resolve_invocation(request))
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)
