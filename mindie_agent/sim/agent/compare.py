# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Agent-first counterfactual comparison engine with strict pruning, dedup, and conservation.

[Role] Evaluate counterfactual intervention portfolios against one sealed
  baseline step and produce an auditable ``ModelingComparison`` carrying:
  - hard physical lower-bound pruning vs conditional fixed-environment pruning;
  - zero-duplicate-replay deduplication by ``realized_execution_sha256``;
  - conserved standalone, combined, and conditional incremental gains
    (``Delta_{A+B} == Delta_A + Delta_{B|A}``);
  - full retention of negative gains, zero gains, memory infeasibility, and
    compilation/replay failures;
  - strict counterfactual admission isolation (never ``certified_shipping``).
[Invariants]
  * Only a proven hard physical lower bound ``L_hard > T*`` may emit
    ``hard_pruned``; a conditional schedule bound ``L_cond > T*`` may only emit
    ``conditionally_pruned``.
  * Unexecuted arms (pruned, deduplicated, failed, infeasible) ALWAYS report
    ``independent_delta_ns=None``.
  * Labeling a counterfactual input or output as ``certified_shipping``
    raises ``CounterfactualAdmissionError`` (a ``ValueError``).
[Timeouts & Locks] Synchronous in-memory orchestration; delegates compilation
  and replay to the injected ``CounterfactualEvaluator`` protocol.
[Side-Effect Policy] Pure functional aggregation; never mutates baseline state.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
)
from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.comparison import (
    COUNTERFACTUAL_ADMISSION_TIER,
    ArmStatus,
    ComparedStep,
    ComparedTrial,
    CounterfactualAdmissionTier,
    CounterfactualArmRecord,
    IncrementalGainBreakdown,
    IncrementalMatrixEntry,
    MinimalNpuExperiment,
    ModelingComparison,
    PruningAuditEntry,
    PruningKind,
    resident_increment,
)
from mindie_agent.sim.ir.decision_contracts import CandidateDecision
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, GapBreakdown
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.resolve import ResolvedStep

from .evaluator import (
    EvaluatedCounterfactualPlan,
    compile_base_and_record,
    compile_three_layer_intervention,
    flatten_interventions,
    replay_counterfactual_plan,
)
from .intervene import (
    CounterfactualAdmissionError,
    InterventionSpec,
    enforce_counterfactual_tier,
)

BaselineAdmissionTier = Literal[
    "certified_shipping",
    "structural_probe",
    "counterfactual_hypothesis",
]

_PERCENT_FULL_INT: Final[int] = 100
_PERCENT_FULL_FLOAT: Final[float] = 100.0
_NS_PER_US_INT: Final[int] = 1_000


@dataclass(frozen=True, slots=True)
class BaselineContext:
    """Immutable baseline context carrying three-layer digests and device count."""

    step: ComparedStep
    spec_digest: str = ""
    resolved_digest: str = ""
    realized_execution_sha256: str = ""
    required_devices: int = 1
    admission_tier: BaselineAdmissionTier = "structural_probe"
    payload: ResolvedStep | None = None

    def __post_init__(self) -> None:
        if type(self.required_devices) is not int or self.required_devices < 1:
            raise ModelingError("comparison_invalid_required_devices")

    @property
    def execution_sha256(self) -> str:
        return self.realized_execution_sha256 or self.step.physical_plan_sha256


@dataclass(frozen=True, slots=True)
class PreparedArm:
    """Pre-replay compiled identity, HBM feasibility, and bound-screen witness."""

    arm_id: str
    spec_digest: str = ""
    resolved_digest: str = ""
    realized_execution_sha256: str = ""
    fits_hbm: bool = True
    memory_failure_reason: str = ""
    hard_lower_bound_ns: int | None = None
    hard_bound_evidence_ref: str = ""
    conditional_lower_bound_ns: int | None = None
    conditional_bound_evidence_ref: str = ""
    unverified_assumptions: tuple[str, ...] = ()
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER
    payload: EvaluatedCounterfactualPlan | None = None

    def __post_init__(self) -> None:
        enforce_counterfactual_tier(self.admission_tier)
        if not self.arm_id.strip():
            raise ModelingError("prepared_arm_id_required")
        if self.hard_lower_bound_ns is not None and (
            type(self.hard_lower_bound_ns) is not int or self.hard_lower_bound_ns <= 0
        ):
            raise ModelingError("prepared_arm_invalid_hard_bound")
        if self.conditional_lower_bound_ns is not None and (
            type(self.conditional_lower_bound_ns) is not int or self.conditional_lower_bound_ns <= 0
        ):
            raise ModelingError("prepared_arm_invalid_conditional_bound")


@dataclass(frozen=True, slots=True)
class ArmEvaluationResult:
    """Measured replay outcome for one executed counterfactual arm."""

    arm_id: str
    span_ns: int
    spec_digest: str = ""
    resolved_digest: str = ""
    realized_execution_sha256: str = ""
    table_sha256: str = ""
    effective_table_sha256: str = ""
    extra_compute_work: float = 0.0
    extra_comm_work: float = 0.0
    extra_traffic_work: float = 0.0
    unverified_assumptions: tuple[str, ...] = ()
    step: ComparedStep | None = None
    decision: CandidateDecision | None = None
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER

    def __post_init__(self) -> None:
        enforce_counterfactual_tier(self.admission_tier)
        if not self.arm_id.strip():
            raise ModelingError("arm_result_id_required")
        if type(self.span_ns) is not int or self.span_ns <= 0:
            raise ModelingError("arm_result_positive_span_required")


class CounterfactualEvaluator(Protocol):
    """Two-stage compile/screen and replay protocol decoupling compare() from frontend/resolve."""

    def prepare(
        self, baseline: BaselineContext, intervention: InterventionSpec,
    ) -> PreparedArm: ...

    def replay(
        self, baseline: BaselineContext, prepared: PreparedArm,
    ) -> ArmEvaluationResult: ...


def _compute_target_ns(baseline_ns: int, target_reduction_pct: int | float) -> int:
    if isinstance(target_reduction_pct, bool) or not isinstance(
        target_reduction_pct, (int, float)
    ):
        raise ModelingError("comparison_invalid_target_reduction")
    if not 0 < target_reduction_pct < _PERCENT_FULL_INT:
        raise ModelingError("comparison_invalid_target_reduction")
    if type(target_reduction_pct) is int:
        target_ns = baseline_ns * (_PERCENT_FULL_INT - target_reduction_pct) // _PERCENT_FULL_INT
    else:
        target_ns = round(
            baseline_ns * (_PERCENT_FULL_FLOAT - target_reduction_pct) / _PERCENT_FULL_FLOAT
        )
    if target_ns <= 0 or target_ns >= baseline_ns:
        raise ModelingError("comparison_invalid_target_ns")
    return target_ns


def _merge_assumptions(*groups: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for raw in group:
            item = raw.strip()
            if item and item not in seen:
                seen.add(item)
                out.append(item)
    return tuple(out)


def _unexecuted_gain(arm: InterventionSpec, baseline_ns: int) -> IncrementalGainBreakdown:
    return IncrementalGainBreakdown(
        baseline_ns=baseline_ns, extra_compute_work=arm.extra_cost.extra_compute_work,
        extra_comm_work=arm.extra_cost.extra_comm_work, extra_traffic_work=arm.extra_cost.extra_traffic_work,
    )


def _build_experiment(
    arm: InterventionSpec, *, required_devices: int, assumptions: tuple[str, ...],
    baseline_ns: int, realized_delta_ns: int | None,
) -> MinimalNpuExperiment:
    scope_preview = ",".join(arm.target_scope[:4]) or arm.layer
    delta_text = (
        f"predicted_delta_ns={realized_delta_ns} ({(realized_delta_ns * _PERCENT_FULL_FLOAT) / baseline_ns:+.2f}%)"
        if realized_delta_ns is not None
        else "unexecuted"
    )
    return MinimalNpuExperiment(
        arm_id=arm.arm_id,
        objective=f"Verify {arm.layer} counterfactual {arm.arm_id!r} on scope [{scope_preview}]",
        command_hint=f"mindie sim compare --arm {arm.arm_id} --layer {arm.layer} --devices {required_devices} --verify-npu",
        required_devices=required_devices, unverified_assumptions=assumptions, expected_metric_delta=delta_text,
    )


def _failed_arm_record(
    arm: InterventionSpec, baseline_ns: int, reason: str, *, spec_digest: str = "",
    resolved_digest: str = "", realized_execution_sha256: str = "", extra_assumptions: Sequence[str] = (),
) -> CounterfactualArmRecord:
    return CounterfactualArmRecord(
        arm_id=arm.arm_id, layer=arm.layer, status="failed", pruning_kind="none", failure_reason=reason,
        gain=_unexecuted_gain(arm, baseline_ns), spec_digest=spec_digest, resolved_digest=resolved_digest,
        realized_execution_sha256=realized_execution_sha256,
        constituent_arm_ids=tuple(sub.arm_id for sub in arm.constituents),
        preconditions=arm.preconditions,
        unverified_assumptions=_merge_assumptions(arm.unverified_assumptions, extra_assumptions),
        admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
    )


def _compute_evaluated_gain(
    arm: InterventionSpec,
    baseline_ns: int,
    result: ArmEvaluationResult,
    evaluated_spans: dict[str, int],
) -> tuple[IncrementalGainBreakdown, IncrementalMatrixEntry | None]:
    extra_compute = arm.extra_cost.extra_compute_work + result.extra_compute_work
    extra_comm = arm.extra_cost.extra_comm_work + result.extra_comm_work
    extra_traffic = arm.extra_cost.extra_traffic_work + result.extra_traffic_work
    if arm.layer != "combined":
        delta_a = baseline_ns - result.span_ns
        return (
            IncrementalGainBreakdown(
                baseline_ns=baseline_ns,
                arm_ns=result.span_ns,
                independent_delta_ns=delta_a,
                combined_delta_ns=None,
                conditional_incremental_delta_ns=None,
                extra_compute_work=extra_compute,
                extra_comm_work=extra_comm,
                extra_traffic_work=extra_traffic,
            ),
            None,
        )
    combined_delta = baseline_ns - result.span_ns
    base_arm = arm.constituents[0]
    added_ids = "+".join(sub.arm_id for sub in arm.constituents[1:])
    if base_arm.arm_id not in evaluated_spans:
        breakdown = IncrementalGainBreakdown(
            baseline_ns=baseline_ns,
            arm_ns=result.span_ns,
            independent_delta_ns=None,
            combined_delta_ns=combined_delta,
            conditional_incremental_delta_ns=None,
            extra_compute_work=extra_compute,
            extra_comm_work=extra_comm,
            extra_traffic_work=extra_traffic,
            base_arm_id=base_arm.arm_id,
        )
        return breakdown, None
    base_span = evaluated_spans[base_arm.arm_id]
    delta_a = baseline_ns - base_span
    cond_delta = base_span - result.span_ns
    if combined_delta != delta_a + cond_delta:
        raise ModelingError("comparison_conditional_increment_not_conserved")
    breakdown = IncrementalGainBreakdown(
        baseline_ns=baseline_ns,
        arm_ns=result.span_ns,
        independent_delta_ns=delta_a,
        combined_delta_ns=combined_delta,
        conditional_incremental_delta_ns=cond_delta,
        extra_compute_work=extra_compute,
        extra_comm_work=extra_comm,
        extra_traffic_work=extra_traffic,
        base_arm_id=base_arm.arm_id,
    )
    added_delta: int | None = None
    synergy_delta: int | None = None
    if len(arm.constituents) == 2 and arm.constituents[1].arm_id in evaluated_spans:
        added_delta = baseline_ns - evaluated_spans[arm.constituents[1].arm_id]
        synergy_delta = cond_delta - added_delta
    entry = IncrementalMatrixEntry(
        base_arm_id=base_arm.arm_id,
        added_arm_id=added_ids,
        combined_arm_id=arm.arm_id,
        breakdown=breakdown,
        added_independent_delta_ns=added_delta,
        synergy_delta_ns=synergy_delta,
    )
    return breakdown, entry


def _bottleneck_sort_key(item: tuple[Bottleneck, int]) -> tuple[int, str]:
    return (-item[1], item[0].value)


def _exp_sort_key(item: tuple[int, MinimalNpuExperiment]) -> tuple[int, str]:
    return (-item[0], item[1].arm_id)


def extract_bottlenecks_ns(
    receipt: EvaluatedOriginReceipt, span_ns: int,
) -> tuple[tuple[Bottleneck, int], ...]:
    """Extract a strictly conserved bottleneck breakdown summing to ``span_ns``."""
    s = receipt.summary
    totals: Counter[Bottleneck] = Counter()
    for res, ns in (
        (Bottleneck.CUBE, max(0, round(s.exposed_cube_us * _NS_PER_US_INT))),
        (Bottleneck.VECTOR_ALU, max(0, round(s.exposed_vector_us * _NS_PER_US_INT))),
        (Bottleneck.HBM_SHARED, max(0, round(s.exposed_hbm_us * _NS_PER_US_INT))),
        (Bottleneck.HCCL, max(0, round(s.exposed_comm_us * _NS_PER_US_INT))),
        (Bottleneck.AICPU, max(0, round(s.exposed_aicpu_us * _NS_PER_US_INT))),
        (Bottleneck.HOST_DISPATCH, max(0, round(s.exposed_host_bubble_us * _NS_PER_US_INT))),
        (Bottleneck.STREAM_WAIT_BUBBLE, max(0, s.idle_or_wait_ns)),
    ):
        if ns > 0:
            totals[res] += ns
    if not totals:
        return ((Bottleneck.SERVICE_LATENCY, span_ns),)
    diff = span_ns - sum(totals.values())
    if diff > 0:
        totals[Bottleneck.STREAM_WAIT_BUBBLE] += diff
    elif diff < 0:
        rem = -diff
        for res, ns in sorted(totals.items(), key=_bottleneck_sort_key):
            take = min(ns, rem)
            totals[res], rem = ns - take, rem - take
            if rem == 0:
                break
        totals = +totals  # Drop exhausted bottlenecks.
        if not totals:
            return ((Bottleneck.SERVICE_LATENCY, span_ns),)
    return tuple(sorted(totals.items(), key=_bottleneck_sort_key))


def build_compared_step_from_compiled(name: str, compiled: FrontendCompiledStep) -> ComparedStep:
    """Build a conserved ``ComparedStep`` directly from an evaluated ``FrontendCompiledStep``."""
    if not compiled.evaluated_origin.present:
        raise ModelingError("compared_step_requires_evaluated_origin")
    receipt, step = compiled.evaluated_origin.value, compiled.build_result.step
    s = receipt.summary
    span_ns = s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
    raw_fixed = max(0, round(s.l_star_resource_cut_us * _NS_PER_US_INT))
    practical = min(span_ns, max(max(0, round(s.l_star_step_us * _NS_PER_US_INT)), raw_fixed))
    fixed = min(practical, raw_fixed)
    crit = min(span_ns, max(0, round(s.l_star_critical_path_us * _NS_PER_US_INT)))
    gaps = GapBreakdown(0, practical - fixed, 0, span_ns - practical)
    ops = tuple(op for _, rank_ops in compiled.physical_plan.kernels_by_rank for op in rank_ops)
    cal = step.scenario.hardware.calibration_status
    return ComparedStep(
        name=name, physical_plan_sha256=compiled.realized_execution_sha256,
        origin_receipt_sha256=receipt.receipt_sha256, table_sha256=step.table_sha256,
        effective_table_sha256=step.effective_table_sha256, table_sku=step.scenario.hardware.sku,
        calibrated=cal.calibrated_primitives, primitives=cal.total_primitives, span_ns=span_ns,
        fixed_work_lower_ns=fixed, practical_lower_ns=practical, critical_path_ns=crit,
        gaps=gaps, by_resource_ns=extract_bottlenecks_ns(receipt, span_ns), hotspots=(),
        unattributed_ns=span_ns,
        captures=tuple(sorted(Counter(op.capture_mode for op in ops).items())),
        streams=tuple(sorted(Counter(op.stream_id for op in ops).items())),
        mc2_modes=tuple(sorted(Counter(
            op.spec.fused_mc2_mode for op in ops if isinstance(op.spec, MoeDispatchKernelSpec)
        ).items())),
        changed_occurrences=0,
    )


def baseline_context_from_step(
    step: ResolvedStep, *, kv_pool_num_blocks: int | None = None,
) -> BaselineContext:
    """Evaluate a baseline ``ResolvedStep`` on the real frontend+Engine into ``BaselineContext``."""
    compiled = admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=True)
    return _baseline_context(compiled)


def _baseline_context(compiled: FrontendCompiledStep) -> BaselineContext:
    step = compiled.build_result.step
    return BaselineContext(
        step=build_compared_step_from_compiled("baseline", compiled),
        spec_digest=step.spec_digest, resolved_digest=step.resolved_digest,
        realized_execution_sha256=compiled.realized_execution_sha256,
        required_devices=step.scenario.hardware.num_devices,
        admission_tier=step.scenario.admission_tier, payload=step,
    )


def needs_baseline_recording(interventions: Sequence[InterventionSpec]) -> bool:
    """Only work-preserving, plan-only arms screen the original execution."""
    return any(
        arm.preserves_workload and all(atom.layer != "config" for atom in flatten_interventions(arm))
        for arm in interventions
    )


class FrontendCounterfactualEvaluator:
    """Default real-frontend 3-layer evaluator: config / logical_graph / physical_plan / combine."""

    def __init__(
        self,
        *,
        kv_pool_num_blocks: int | None = None,
        target_ns: int | None = None,
        published_plan: Slot[EvaluatedCounterfactualPlan] = EMPTY_SLOT,
    ) -> None:
        self._kv_pool_num_blocks = kv_pool_num_blocks
        self._target_ns = target_ns
        self._published_plan = published_plan
        self._published_execution: Slot[ModelingExecution] = EMPTY_SLOT
        self._recording_error: Slot[tuple[ResolvedStep, str]] = EMPTY_SLOT
        self._base_cache: dict[str, tuple[FrontendCompiledStep, ModelingExecution]] = {}
        self.prepare_calls: list[str] = []
        self.replay_calls: list[str] = []

    def _base_pair(self, step: ResolvedStep) -> tuple[FrontendCompiledStep, ModelingExecution]:
        identity_key = canonical_sha256(
            (step.step_identity, step.request_views, step.requests_by_replica, bool(step.request.request_views))
        )
        cache_key = f"{step.resolved_digest}:{identity_key}"
        if cache_key in self._base_cache:
            cached = self._base_cache[cache_key]
            cached_compiled, _ = cached
            cached_step = cached_compiled.build_result.step
            if (
                cached_step == step
                and cached_step.step_identity == step.step_identity
                and cached_step.requests_by_replica == step.requests_by_replica
            ):
                return cached
        pair = compile_base_and_record(step, kv_pool_num_blocks=self._kv_pool_num_blocks)
        self._base_cache[cache_key] = pair
        return pair

    def recorded_baseline(self, step: ResolvedStep) -> BaselineContext:
        """Use the screening receipt as the baseline, retaining per-arm preparation errors."""
        try:
            compiled, _ = self._base_pair(step)
        except ModelingError as exc:
            # A plan without a complete modeling trace can still have a valid
            # ordinary prediction and independent configuration candidates.
            self._recording_error = Slot.of((step, str(exc)))
            return baseline_context_from_step(step, kv_pool_num_blocks=self._kv_pool_num_blocks)
        return _baseline_context(compiled)

    def _source(self, step: ResolvedStep) -> tuple[EvaluatedCounterfactualPlan, ModelingExecution]:
        if self._recording_error.present and self._recording_error.value[0] is step:
            raise ModelingError(self._recording_error.value[1])
        if self._published_plan.present and self._published_plan.value.step is step:
            plan = self._published_plan.value
            if not self._published_execution.present:
                _, execution = record_plan_execution(plan.physical_plan, plan.scope)
                self._published_execution = Slot.of(execution)
            return plan, self._published_execution.value
        compiled, execution = self._base_pair(step)
        return EvaluatedCounterfactualPlan.from_compiled(compiled), execution

    def prepare(self, baseline: BaselineContext, intervention: InterventionSpec) -> PreparedArm:
        if not isinstance(baseline.payload, ResolvedStep):
            raise ModelingError("counterfactual_baseline_resolved_step_required")
        self.prepare_calls.append(intervention.arm_id)
        base_step = baseline.payload
        (
            fits_hbm,
            oom_reason,
            spec_digest,
            resolved_digest,
            exec_sha,
            hard_ns,
            hard_ref,
            cond_ns,
            cond_ref,
            extra_assumptions,
            payload,
        ) = compile_three_layer_intervention(
            base_step,
            intervention,
            record_baseline=self._source,
            kv_pool_num_blocks=self._kv_pool_num_blocks,
            target_ns=self._target_ns,
        )
        return PreparedArm(
            arm_id=intervention.arm_id,
            spec_digest=spec_digest,
            resolved_digest=resolved_digest,
            realized_execution_sha256=exec_sha,
            fits_hbm=fits_hbm,
            memory_failure_reason=oom_reason,
            hard_lower_bound_ns=hard_ns,
            hard_bound_evidence_ref=hard_ref,
            conditional_lower_bound_ns=cond_ns,
            conditional_bound_evidence_ref=cond_ref,
            unverified_assumptions=extra_assumptions,
            admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
            payload=payload,
        )

    def replay(self, baseline: BaselineContext, prepared: PreparedArm) -> ArmEvaluationResult:
        del baseline
        if not isinstance(prepared.payload, EvaluatedCounterfactualPlan):
            raise ModelingError("counterfactual_prepared_compiled_step_required")
        self.replay_calls.append(prepared.arm_id)
        span_ns = replay_counterfactual_plan(prepared.payload)
        step = prepared.payload.step
        return ArmEvaluationResult(
            arm_id=prepared.arm_id,
            span_ns=span_ns,
            spec_digest=step.spec_digest,
            resolved_digest=step.resolved_digest,
            realized_execution_sha256=prepared.payload.realized_execution_sha256,
            table_sha256=step.table_sha256,
            effective_table_sha256=step.effective_table_sha256,
            admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
        )


def _prepared_unexec_record(
    arm: InterventionSpec,
    prepared: PreparedArm,
    baseline_ns: int,
    status: ArmStatus,
    assumptions: tuple[str, ...],
    *,
    pruning_kind: PruningKind = "none",
    pruning_reason: str = "",
    equivalent_to_arm_id: str | None = None,
    failure_reason: str = "",
    minimal_npu_experiment: MinimalNpuExperiment | None = None,
) -> CounterfactualArmRecord:
    return CounterfactualArmRecord(
        arm_id=arm.arm_id, layer=arm.layer, status=status, pruning_kind=pruning_kind,
        pruning_reason=pruning_reason, hard_lower_bound_ns=prepared.hard_lower_bound_ns,
        conditional_lower_bound_ns=prepared.conditional_lower_bound_ns,
        equivalent_to_arm_id=equivalent_to_arm_id, failure_reason=failure_reason,
        gain=_unexecuted_gain(arm, baseline_ns), spec_digest=prepared.spec_digest,
        resolved_digest=prepared.resolved_digest,
        realized_execution_sha256=prepared.realized_execution_sha256,
        constituent_arm_ids=tuple(sub.arm_id for sub in arm.constituents),
        preconditions=arm.preconditions, unverified_assumptions=assumptions,
        minimal_npu_experiment=minimal_npu_experiment, admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
    )


def compare(
    baseline: ComparedStep | BaselineContext | ResolvedStep,
    *,
    target_reduction_pct: int | float = 10,
    interventions: Sequence[InterventionSpec],
    evaluator: CounterfactualEvaluator | None = None,
    screens: Sequence[CandidateDecision] = (),
    kv_pool_num_blocks: int | None = None,
    published_plan: Slot[EvaluatedCounterfactualPlan] = EMPTY_SLOT,
) -> ModelingComparison:
    """Compare counterfactual interventions with hard/conditional pruning and SHA dedup."""
    frontend = None
    if isinstance(baseline, ResolvedStep) and evaluator is None and needs_baseline_recording(interventions):
        frontend = FrontendCounterfactualEvaluator(kv_pool_num_blocks=kv_pool_num_blocks)
        ctx = frontend.recorded_baseline(baseline)
    elif isinstance(baseline, ResolvedStep):
        ctx = baseline_context_from_step(baseline, kv_pool_num_blocks=kv_pool_num_blocks)
    elif isinstance(baseline, BaselineContext):
        ctx = baseline
    else:
        ctx = BaselineContext(step=baseline)
    base_step = ctx.step
    baseline_ns = base_step.span_ns
    target_ns = _compute_target_ns(baseline_ns, target_reduction_pct)
    active_evaluator: CounterfactualEvaluator
    if evaluator is not None:
        active_evaluator = evaluator
    elif frontend is not None:
        frontend._target_ns = target_ns
        active_evaluator = frontend
    else:
        if not isinstance(ctx.payload, ResolvedStep):
            raise ModelingError("comparison_evaluator_or_resolved_step_required")
        active_evaluator = FrontendCounterfactualEvaluator(
            kv_pool_num_blocks=kv_pool_num_blocks,
            target_ns=target_ns,
            published_plan=published_plan,
        )

    seen_arm_ids: set[str] = {base_step.name}
    for arm in interventions:
        enforce_counterfactual_tier(arm.admission_tier)
        if arm.arm_id in seen_arm_ids:
            raise ModelingError(f"comparison_ambiguous_counterfactual_arm:{arm.arm_id}")
        seen_arm_ids.add(arm.arm_id)

    seen_exec_sha: dict[str, str] = {}
    if ctx.execution_sha256:
        seen_exec_sha[ctx.execution_sha256] = base_step.name
    evaluated_spans: dict[str, int] = {base_step.name: baseline_ns}

    arm_records: list[CounterfactualArmRecord] = []
    pruning_audit: list[PruningAuditEntry] = []
    incremental_matrix: list[IncrementalMatrixEntry] = []
    trials: list[ComparedTrial] = []
    promising_experiments: list[tuple[int, MinimalNpuExperiment]] = []

    for arm in interventions:
        constituent_ids = tuple(sub.arm_id for sub in arm.constituents)

        if not arm.preserves_workload:
            arm_records.append(
                _failed_arm_record(
                    arm, baseline_ns, "counterfactual_violates_workload_preservation",
                )
            )
            continue

        try:
            prepared = active_evaluator.prepare(ctx, arm)
        except CounterfactualAdmissionError:
            raise
        except (ModelingError, ValueError, RuntimeError, LookupError, ArithmeticError) as exc:
            arm_records.append(
                _failed_arm_record(arm, baseline_ns, f"prepare_failed:{exc}")
            )
            continue

        enforce_counterfactual_tier(prepared.admission_tier)
        if prepared.arm_id != arm.arm_id:
            raise ModelingError(f"comparison_prepared_arm_id_mismatch:{arm.arm_id}:{prepared.arm_id}")

        assumptions = _merge_assumptions(arm.unverified_assumptions, prepared.unverified_assumptions)
        if not prepared.fits_hbm:
            reason = prepared.memory_failure_reason or "hbm_capacity_exceeded"
            if prepared.realized_execution_sha256 and prepared.realized_execution_sha256 not in seen_exec_sha:
                seen_exec_sha[prepared.realized_execution_sha256] = arm.arm_id
            arm_records.append(
                _prepared_unexec_record(
                    arm, prepared, baseline_ns, "infeasible_memory", assumptions, failure_reason=reason,
                )
            )
            continue

        # Deduplicate strictly by realized_execution_sha256 BEFORE invoking replay.
        exec_sha = prepared.realized_execution_sha256
        if exec_sha and exec_sha in seen_exec_sha:
            arm_records.append(
                _prepared_unexec_record(
                    arm, prepared, baseline_ns, "deduplicated", assumptions,
                    equivalent_to_arm_id=seen_exec_sha[exec_sha],
                )
            )
            continue

        # Hard physical bound pruning vs conditional schedule bound pruning.
        if prepared.hard_lower_bound_ns is not None and prepared.hard_lower_bound_ns > target_ns:
            prune_reason = (
                f"hard_physical_lower_bound_ns({prepared.hard_lower_bound_ns}) > target_ns({target_ns})"
            )
            pruning_audit.append(
                PruningAuditEntry(
                    arm.arm_id, "hard_physical_bound", target_ns, prepared.hard_lower_bound_ns,
                    prepared.hard_bound_evidence_ref, prune_reason,
                )
            )
            if exec_sha and exec_sha not in seen_exec_sha:
                seen_exec_sha[exec_sha] = arm.arm_id
            arm_records.append(
                _prepared_unexec_record(
                    arm, prepared, baseline_ns, "hard_pruned", assumptions,
                    pruning_kind="hard_physical_bound", pruning_reason=prune_reason,
                )
            )
            continue

        if (
            prepared.conditional_lower_bound_ns is not None
            and prepared.conditional_lower_bound_ns > target_ns
        ):
            cond_reason = (
                f"conditional_schedule_lower_bound_ns({prepared.conditional_lower_bound_ns}) "
                f"> target_ns({target_ns}); fixed-environment bound cannot hard-prune"
            )
            pruning_audit.append(
                PruningAuditEntry(
                    arm.arm_id, "conditional_schedule_bound", target_ns,
                    prepared.conditional_lower_bound_ns, prepared.conditional_bound_evidence_ref, cond_reason,
                )
            )
            arm_records.append(
                _prepared_unexec_record(
                    arm, prepared, baseline_ns, "conditionally_pruned", assumptions,
                    pruning_kind="conditional_schedule_bound", pruning_reason=cond_reason,
                    minimal_npu_experiment=_build_experiment(
                        arm, required_devices=ctx.required_devices, assumptions=assumptions,
                        baseline_ns=baseline_ns, realized_delta_ns=None,
                    ),
                )
            )
            continue

        pruning_audit.append(PruningAuditEntry(
            arm.arm_id, "none", target_ns,
            prepared.hard_lower_bound_ns or prepared.conditional_lower_bound_ns,
            prepared.hard_bound_evidence_ref or prepared.conditional_bound_evidence_ref,
            "passed_bound_screen",
        ))
        try:
            result = active_evaluator.replay(ctx, prepared)
        except CounterfactualAdmissionError:
            raise
        except (ModelingError, ValueError, RuntimeError, LookupError, ArithmeticError) as exc:
            arm_records.append(_failed_arm_record(
                arm, baseline_ns, f"replay_failed:{exc}", spec_digest=prepared.spec_digest,
                resolved_digest=prepared.resolved_digest, realized_execution_sha256=exec_sha,
                extra_assumptions=prepared.unverified_assumptions,
            ))
            continue

        enforce_counterfactual_tier(result.admission_tier)
        if result.arm_id != arm.arm_id:
            raise ModelingError(f"comparison_result_arm_id_mismatch:{arm.arm_id}:{result.arm_id}")
        if (result.table_sha256 and result.table_sha256 != base_step.table_sha256) or (
            result.effective_table_sha256 and result.effective_table_sha256 != base_step.effective_table_sha256
        ):
            raise ModelingError("comparison_primitive_table_mismatch")

        final_exec_sha = result.realized_execution_sha256 or exec_sha
        if final_exec_sha and final_exec_sha not in seen_exec_sha:
            seen_exec_sha[final_exec_sha] = arm.arm_id

        evaluated_spans[arm.arm_id] = result.span_ns
        gain, matrix_entry = _compute_evaluated_gain(arm, baseline_ns, result, evaluated_spans)
        if matrix_entry is not None:
            incremental_matrix.append(matrix_entry)

        merged_assumptions = _merge_assumptions(assumptions, result.unverified_assumptions)
        realized = gain.realized_delta_ns
        experiment = _build_experiment(
            arm, required_devices=ctx.required_devices, assumptions=merged_assumptions,
            baseline_ns=baseline_ns, realized_delta_ns=realized,
        )
        if realized is not None and realized > 0:
            promising_experiments.append((realized, experiment))

        arm_records.append(CounterfactualArmRecord(
            arm_id=arm.arm_id, layer=arm.layer, status="evaluated", pruning_kind="none",
            hard_lower_bound_ns=prepared.hard_lower_bound_ns,
            conditional_lower_bound_ns=prepared.conditional_lower_bound_ns,
            gain=gain, spec_digest=result.spec_digest or prepared.spec_digest,
            resolved_digest=result.resolved_digest or prepared.resolved_digest,
            realized_execution_sha256=final_exec_sha, constituent_arm_ids=constituent_ids,
            preconditions=arm.preconditions, unverified_assumptions=merged_assumptions,
            minimal_npu_experiment=experiment, admission_tier=COUNTERFACTUAL_ADMISSION_TIER,
        ))
        if result.step is not None and result.decision is not None:
            trials.append(ComparedTrial(result.step, result.decision, resident_increment(base_step, result.step)))

    promising_experiments.sort(key=_exp_sort_key)
    return ModelingComparison(
        baseline=base_step, target_ns=target_ns, screens=tuple(screens), trials=tuple(trials),
        counterfactual_arms=tuple(arm_records), pruning_audit=tuple(pruning_audit),
        incremental_matrix=tuple(incremental_matrix),
        recommended_npu_experiments=tuple(exp for _, exp in promising_experiments),
        table_sha256=base_step.table_sha256, effective_table_sha256=base_step.effective_table_sha256,
    )
