# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified high-level Agent API: compile_step, predict, analyze, compare, reconcile, sweep.

[Role] Provide clean-sheet top-level entrypoints and immutable prediction
  contracts (``CompiledStep``, ``StepPrediction``, ``ServicePrediction``)
  carrying bottleneck breakdown, memory residency reference, three-layer
  digests, dual primitive table SHAs, and SKU calibration badge.
[Invariants]
  * Decoupled from ``sim.spec`` / ``sim.resolve`` via structural ``Protocol``
    interfaces for concurrent Wave 0 development and seamless Wave 0B wiring.
  * Never imports retired ``sim/compose``, ``sim/public``, ``sim/stacks``,
    ``sim/prediction/frontend``, or ``sim/schema/{case,scenario,stack}``.
  * Preserves failures and memory-infeasible points in ``sweep()`` without
    silent masking.
[Timeouts & Locks] Pure in-memory orchestration; no locks.
[Side-Effect Policy] Read-only over inputs; delegates execution to injected backends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias, TypeVar, overload, runtime_checkable

from mindie_agent.contracts.ir.spine import Mode, Phase
from mindie_agent.sim.explain import (
    BackwardCauseResult,
    CalibrationBadgeStatus,
    CausalExplainMap,
    ExplainSummaryPayload,
    ForwardImpactResult,
    KernelTraceEntry,
    RenderFormat,
    TraceDiffReport,
    explain_against_trace,
    kernel_trace_from_plan,
    load_kernel_details_csv,
    render_explain,
)
from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
    evaluate_compiled_step,
)
from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.comparison import ComparedStep, ModelingComparison
from mindie_agent.sim.ir.conservation import VerifiedLogicalProgram
from mindie_agent.sim.ir.decision_contracts import CandidateDecision
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, ModelingReport
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.resolve import (
    ResolvedScenario,
    ResolvedStep,
    resolve_scenario,
    resolve_step,
)
from mindie_agent.sim.resolve.modes import AdmissionTier
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.overrides import is_set, resolve_or
from mindie_agent.sim.spec.types import (
    DecodeRequest,
    DenoiseRequest,
    PrefillRequest,
    SimulationSpec,
    StepWorkloadRequest,
    VerifyRequest,
)

from .analysis import (
    DEFAULT_OPPORTUNITY_TRIALS,
    ObservedOpFloorDelta,
    StepPhysicsProfile,
    build_observed_op_deltas,
    build_op_physics_summaries,
    build_step_physics_profile,
    run_step_analysis,
)
from .case_bridge import (
    CheckpointInput,
    build_explain_map,
    case_and_request_to_resolved_step,
    decode_checkpoint,
)
from .compare import (
    BaselineContext,
    CounterfactualEvaluator,
    baseline_context_from_step,
    build_compared_step_from_compiled,
    extract_bottlenecks_ns,
    needs_baseline_recording,
)
from .compare import compare as compare_counterfactuals
from .evaluator import EvaluatedCounterfactualPlan
from .intervene import InterventionSpec

AgentStepPhase = Literal["prefill", "decode", "verify", "denoise", "mixed"]
AgentDeploymentMode = Literal["colocated", "pd_disaggregated", "pd_prefill", "pd_decode"]
AgentAdmissionTier = Literal[
    "certified_shipping",
    "structural_probe",
    "counterfactual_hypothesis",
]
SweepRankKey = Literal["step_time_ns", "tpot_ms", "throughput_tokens_per_s"]
SweepPointStatus = Literal["ok", "infeasible_memory", "failed"]

_NS_PER_MS: Final[float] = 1_000_000.0
_NS_PER_US: Final[float] = 1_000.0
_NS_PER_US_INT: Final[int] = 1_000
_PERCENT_SCALE: Final[float] = 100.0
_MS_PER_S: Final[float] = 1_000.0
_CAL_BADGE_MAP: Final[MappingProxyType[str, CalibrationBadgeStatus]] = MappingProxyType({
    "calibrated": "calibrated",
    "partially_calibrated": "partial_calibrated",
    "partial_calibrated": "partial_calibrated",
    "uncalibrated": "nominal_uncalibrated",
    "nominal_uncalibrated": "nominal_uncalibrated",
    "transferred": "transferred_analytical",
    "transferred_analytical": "transferred_analytical",
})


@dataclass(frozen=True, slots=True)
class CalibrationBadge:
    """SKU calibration badge surfaced prominently on predictions and summaries."""

    sku: str
    status: CalibrationBadgeStatus
    calibrated_primitives: int
    total_primitives: int
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.sku.strip():
            raise ModelingError("calibration_badge_sku_required")
        if (
            type(self.calibrated_primitives) is not int
            or type(self.total_primitives) is not int
            or not 0 <= self.calibrated_primitives <= self.total_primitives
        ):
            raise ModelingError("calibration_badge_invalid_counts")

    @property
    def label(self) -> str:
        return (
            f"[SKU:{self.sku} | {self.status} "
            f"{self.calibrated_primitives}/{self.total_primitives}]"
        )


@dataclass(frozen=True, slots=True)
class MemoryResidencyRef:
    """Immutable reference to resident HBM ledger and capacity feasibility."""

    allocation_digest: str
    fits_hbm: bool
    hbm_capacity_bytes: int
    peak_resident_bytes: int
    kv_cache_bytes: int = 0
    weight_bytes: int = 0
    headroom_bytes: int = 0

    def __post_init__(self) -> None:
        if min(
            self.hbm_capacity_bytes,
            self.peak_resident_bytes,
            self.kv_cache_bytes,
            self.weight_bytes,
        ) < 0:
            raise ModelingError("memory_residency_negative_bytes")
        if self.hbm_capacity_bytes > 0 and self.fits_hbm != (
            self.peak_resident_bytes <= self.hbm_capacity_bytes
        ):
            raise ModelingError("memory_residency_fits_hbm_inconsistent")


@dataclass(frozen=True, slots=True)
class CompiledStep:
    """Compiled step artifact carrying physical plan, verified SSA program, and digests."""

    physical_plan: PhysicalKernelPlan | None
    verified_program: VerifiedLogicalProgram | None
    spec_digest: str
    resolved_digest: str
    realized_execution_sha256: str
    table_sha256: str
    effective_table_sha256: str
    admission_tier: AgentAdmissionTier = "structural_probe"
    explain_map: CausalExplainMap | None = None
    resolved_step: ResolvedStep | None = None
    frontend_compiled: FrontendCompiledStep | None = None


@dataclass(frozen=True, slots=True)
class StepPrediction:
    """Single-step prediction result with bottlenecks, memory ref, 3-layer digests, and badge."""

    phase: AgentStepPhase
    span_ns: int
    bottlenecks: tuple[tuple[Bottleneck, int], ...]
    dominant_bottleneck: Bottleneck
    memory: MemoryResidencyRef
    spec_digest: str
    resolved_digest: str
    realized_execution_sha256: str
    table_sha256: str
    effective_table_sha256: str
    calibration: CalibrationBadge
    physical_plan: PhysicalKernelPlan | None = None
    evaluated_origin: EvaluatedOriginReceipt | None = None
    admission_tier: AgentAdmissionTier = "structural_probe"
    degraded_warnings: tuple[str, ...] = ()
    unconsumed_flags: tuple[str, ...] = ()
    explain_map: CausalExplainMap | None = None
    compared_step: ComparedStep | None = None
    resolved_step: ResolvedStep | None = None
    verified_program: VerifiedLogicalProgram | None = None

    def __post_init__(self) -> None:
        if type(self.span_ns) is not int or self.span_ns <= 0:
            raise ModelingError("step_prediction_positive_span_required")
        if any(type(ns) is not int or ns < 0 for _, ns in self.bottlenecks):
            raise ModelingError("step_prediction_negative_bottleneck")

    def summary(self) -> StepPrediction:
        """Keep the complete prediction metrics and identities for cross-process ranking."""
        return replace(
            self, physical_plan=None, evaluated_origin=None, explain_map=None,
            compared_step=None, resolved_step=None, verified_program=None,
        )

    @property
    def step_time_ns(self) -> int:
        return self.span_ns

    @property
    def span_ms(self) -> float:
        return self.span_ns / _NS_PER_MS

    @property
    def step_time_ms(self) -> float:
        return self.span_ms

    @property
    def step_time_us(self) -> float:
        return self.span_ns / _NS_PER_US

    @property
    def calibration_status(self) -> CalibrationBadgeStatus:
        return self.calibration.status


@dataclass(frozen=True, slots=True)
class ServicePrediction:
    """Service-level (colocated or PD) prediction carrying bottlenecks, memory, and digests."""

    deployment_mode: AgentDeploymentMode
    ttft_ms: float | None
    tpot_ms: float | None
    throughput_tokens_per_s: float
    feasible: bool
    bottlenecks: tuple[tuple[Bottleneck, int], ...]
    dominant_bottleneck: Bottleneck
    memory: MemoryResidencyRef
    spec_digest: str
    resolved_digest: str
    realized_execution_sha256: str
    table_sha256: str
    effective_table_sha256: str
    calibration: CalibrationBadge
    prefill_step: StepPrediction | None = None
    decode_step: StepPrediction | None = None
    admission_tier: AgentAdmissionTier = "structural_probe"
    sla_violations: tuple[str, ...] = ()
    degraded_warnings: tuple[str, ...] = ()
    unconsumed_flags: tuple[str, ...] = ()

    @property
    def calibration_status(self) -> CalibrationBadgeStatus:
        return self.calibration.status


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    """Structured bottleneck and causal analysis built from a prediction and modeling report."""

    prediction: StepPrediction
    modeling_report: ModelingReport | None
    explain_map: CausalExplainMap | None
    top_bottlenecks: tuple[tuple[Bottleneck, int, float], ...]
    summary_text: str
    hard_lower_bound_ns: int | None = None
    conditional_lower_bound_ns: int | None = None
    region_decisions: tuple[CandidateDecision, ...] = ()


@dataclass(frozen=True, slots=True)
class ExplainReport:
    """Bidirectional causal explanation report with one-screen rendered output."""

    prediction: StepPrediction
    explain_map: CausalExplainMap
    rendered: str
    forward_impact: ForwardImpactResult | None = None
    backward_cause: BackwardCauseResult | None = None
    trace_diff: TraceDiffReport | None = None
    physics_profile: StepPhysicsProfile | None = None

    def forward_from_spec(self, spec_field: str) -> ForwardImpactResult:
        return self.explain_map.forward_from_spec(spec_field)

    def backward_from_kernel(self, kernel_id: str) -> BackwardCauseResult:
        return self.explain_map.backward_from_kernel(kernel_id)

    def backward_from_bottleneck(self, bottleneck_id: str) -> BackwardCauseResult:
        return self.explain_map.backward_from_bottleneck(bottleneck_id)

    def __str__(self) -> str:
        return self.rendered


@dataclass(frozen=True, slots=True)
class ReconcileSummary:
    """Trace reconciliation summary combining prediction, ordered diff, and one-screen text."""

    prediction: StepPrediction
    trace_diff: TraceDiffReport
    matched: bool
    rendered: str
    observed_op_deltas: tuple[ObservedOpFloorDelta, ...] = ()


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One candidate point in a topology/config sweep, preserving failures and OOMs."""

    label: str
    spec_digest: str
    status: SweepPointStatus
    prediction: StepPrediction | ServicePrediction | None
    failure_reason: str = ""


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Aggregated sweep result with consistent primitive-table identity and ranked labels."""

    points: tuple[SweepPoint, ...]
    pareto_labels: tuple[str, ...]
    table_sha256: str
    effective_table_sha256: str


_TargetT = TypeVar("_TargetT")
_ReqT = TypeVar("_ReqT")
_CandT = TypeVar("_CandT")

StepTarget: TypeAlias = StepPrediction | ResolvedStep | CompiledStep | ResolvedScenario | SimulationSpec | Case
ServiceTarget: TypeAlias = ServicePrediction | ResolvedScenario | SimulationSpec
StepRequestInput: TypeAlias = StepWorkloadRequest | StepRequest | None


@runtime_checkable
class StepCompiler(Protocol):
    """Protocol implemented by Wave 0B frontend+lowering pipeline to compile one step."""

    def compile_step(self, step_input: _TargetT) -> CompiledStep: ...


@runtime_checkable
class StepBackend(Protocol):
    """Protocol implemented by Wave 0B evaluation pipeline to predict one step."""

    def predict_step(self, step_input: _TargetT, *, request: _ReqT | None = None) -> StepPrediction: ...


@runtime_checkable
class ServiceBackend(Protocol):
    """Protocol implemented by Wave 0B service/SLA pipeline to predict a deployment."""

    def predict_service(self, spec: _TargetT) -> ServicePrediction: ...


@runtime_checkable
class AnalysisBackend(Protocol):
    """Protocol implemented by Wave 0B modeling pipeline to analyze one step."""

    def analyze_step(self, step_input: _TargetT) -> AnalysisReport: ...


def inspect_checkpoint(
    model: CheckpointInput, quant: str | None = None,
) -> ModelSpec:
    """Inspect checkpoint facts without inventing a serving platform or certifying execution."""
    from mindie_agent.sim.catalog.loading import normalize_model
    from mindie_agent.sim.catalog.model_facts import with_weight_facts
    from mindie_agent.sim.catalog.serialization import apply_model_overrides

    resolved = decode_checkpoint(model)
    if quant is not None and quant != "auto":
        if not quant.strip():
            raise ValueError("empty_checkpoint_quantization")
        resolved = with_weight_facts(apply_model_overrides(resolved, {"quantization": quant}))
    return normalize_model(resolved)


def _compiled_step_from_frontend(compiled: FrontendCompiledStep) -> CompiledStep:
    step = compiled.build_result.step
    return CompiledStep(
        physical_plan=compiled.physical_plan, verified_program=compiled.verified_program,
        spec_digest=step.spec_digest, resolved_digest=step.resolved_digest,
        realized_execution_sha256=compiled.realized_execution_sha256,
        table_sha256=step.table_sha256, effective_table_sha256=step.effective_table_sha256,
        admission_tier=step.scenario.admission_tier, explain_map=build_explain_map(compiled),
        resolved_step=step, frontend_compiled=compiled,
    )


def _dedup_strs(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _bottleneck_sort_key(item: tuple[Bottleneck, int]) -> tuple[int, str]:
    return (-item[1], item[0].value)


def _prediction_from_compiled(compiled: FrontendCompiledStep, *, include_details: bool = True) -> StepPrediction:
    evaluated = evaluate_compiled_step(compiled)
    receipt, step = evaluated.evaluated_origin.value, evaluated.build_result.step
    scen, s = step.scenario, receipt.summary
    span_ns = s.step_span_ns if s.step_span_ns > 0 else max(1, round(s.step_span_us * _NS_PER_US_INT))
    bottlenecks = extract_bottlenecks_ns(receipt, span_ns)
    cal = scen.hardware.calibration_status
    if cal.badge not in _CAL_BADGE_MAP:
        raise ValueError(f"unknown_calibration_badge:{cal.badge}")
    badge = CalibrationBadge(
        sku=scen.hardware.sku,
        status=_CAL_BADGE_MAP[cal.badge],
        calibrated_primitives=cal.calibrated_primitives, total_primitives=cal.total_primitives, warnings=cal.warnings,
    )
    mem_r = receipt.memory
    hbm_budget = mem_r.usable_hbm_budget_bytes
    peak_bytes = max(mem_r.total_used_bytes, mem_r.load_peak_hbm_bytes)
    fits = peak_bytes <= hbm_budget if hbm_budget > 0 else mem_r.fits_hbm
    alloc_digest = canonical_sha256((
        step.resolved_digest, hbm_budget, peak_bytes, mem_r.kv_cache_bytes, mem_r.weights_bytes,
    ))
    memory = MemoryResidencyRef(
        allocation_digest=alloc_digest, fits_hbm=fits, hbm_capacity_bytes=hbm_budget,
        peak_resident_bytes=peak_bytes, kv_cache_bytes=mem_r.kv_cache_bytes,
        weight_bytes=mem_r.weights_bytes, headroom_bytes=hbm_budget - peak_bytes,
    )
    degraded = _dedup_strs((
        *scen.receipt.warnings,
        *(f"{n.field_path}:{n.requested_value}->{n.effective_value}" for n in scen.receipt.normalizations),
    ))
    return StepPrediction(
        phase=step.phase, span_ns=span_ns, bottlenecks=bottlenecks, dominant_bottleneck=bottlenecks[0][0],
        memory=memory, spec_digest=step.spec_digest, resolved_digest=step.resolved_digest,
        realized_execution_sha256=evaluated.realized_execution_sha256,
        table_sha256=step.table_sha256, effective_table_sha256=step.effective_table_sha256,
        calibration=badge, physical_plan=evaluated.physical_plan, evaluated_origin=receipt,
        admission_tier=scen.admission_tier, degraded_warnings=degraded,
        unconsumed_flags=tuple(entry.flag for entry in scen.receipt.unconsumed_flags),
        explain_map=build_explain_map(evaluated) if include_details else None,
        compared_step=build_compared_step_from_compiled("baseline", evaluated) if include_details else None,
        resolved_step=step,
        verified_program=evaluated.verified_program,
    )


def _coerce_workload_request(spec: SimulationSpec, request: _ReqT) -> StepWorkloadRequest:
    match request:
        case DecodeRequest() | PrefillRequest() | VerifyRequest() | DenoiseRequest():
            return request
        case None:
            return DecodeRequest(
                bs=resolve_or(spec.workload.concurrency, 1),
                ctx=resolve_or(spec.workload.prompt_tokens, 1024),
            )
        case _:
            raise ModelingError(f"agent_unsupported_step_request:{type(request).__name__}")


def _resolve_target_to_step(target: _TargetT, request: _ReqT | None = None) -> ResolvedStep:
    match target:
        case ResolvedStep():
            return target
        case ResolvedScenario():
            return resolve_step(target, _coerce_workload_request(target.spec, request))
        case SimulationSpec():
            scen = resolve_scenario(target, enforce_production_admission=target.admission_tier == AdmissionTier.CERTIFIED_SHIPPING.value)
            return resolve_step(scen, _coerce_workload_request(target, request))
        case Case():
            if request is None or isinstance(request, (StepRequest, DecodeRequest, PrefillRequest, VerifyRequest, DenoiseRequest)):
                return case_and_request_to_resolved_step(target, request)
            raise ModelingError(f"agent_unsupported_step_request:{type(request).__name__}")
        case _:
            raise ModelingError(f"agent_unsupported_step_target:{type(target).__name__}")


def _compile_for_prediction(
    target: _TargetT, *, request: _ReqT | None, kv_pool_num_blocks: int | None,
) -> FrontendCompiledStep:
    match target:
        case CompiledStep() if target.frontend_compiled is not None:
            return target.frontend_compiled
        case CompiledStep() if target.resolved_step is not None:
            step = target.resolved_step
        case _:
            step = _resolve_target_to_step(target, request=request)
    return admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)


def _predict_step_default(
    target: _TargetT, *, request: _ReqT | None = None, kv_pool_num_blocks: int | None = None,
) -> StepPrediction:
    if isinstance(target, StepPrediction):
        return target
    compiled = _compile_for_prediction(target, request=request, kv_pool_num_blocks=kv_pool_num_blocks)
    return _prediction_from_compiled(compiled)


def predict_step_summary(
    spec: SimulationSpec | ResolvedStep, *, request: StepWorkloadRequest | None, kv_pool_num_blocks: int | None,
) -> StepPrediction:
    """Return display and ranking metrics without building an unused causal map."""
    compiled = _compile_for_prediction(spec, request=request, kv_pool_num_blocks=kv_pool_num_blocks)
    return _prediction_from_compiled(compiled, include_details=False).summary()


def predict_comparison_baseline(
    spec: SimulationSpec, *, request: StepWorkloadRequest | None, kv_pool_num_blocks: int | None,
) -> StepPrediction:
    """Keep the comparison identity and counters without an unused causal map."""
    compiled = evaluate_compiled_step(_compile_for_prediction(
        spec, request=request, kv_pool_num_blocks=kv_pool_num_blocks,
    ))
    summary = _prediction_from_compiled(compiled, include_details=False).summary()
    return replace(
        summary, resolved_step=compiled.build_result.step,
        compared_step=build_compared_step_from_compiled("baseline", compiled),
    )


def _recorded_prediction(
    target: _TargetT, *, request: _ReqT | None = None, kv_pool_num_blocks: int | None,
) -> tuple[StepPrediction, Slot[ModelingExecution]]:
    """Project both the prediction and its evidence from the same Engine run."""
    compiled = _compile_for_prediction(target, request=request, kv_pool_num_blocks=kv_pool_num_blocks)
    if compiled.evaluated_origin.present:
        # Preserve an already published receipt, including its backend telemetry.
        return _prediction_from_compiled(compiled), EMPTY_SLOT
    receipt, execution = record_plan_execution(compiled.physical_plan, compiled.build_result.request.scope)
    evaluated = replace(compiled, evaluated_origin=Slot.of(receipt))
    return _prediction_from_compiled(evaluated), Slot.of(execution)


def _service_request(spec: SimulationSpec, phase: Phase) -> PrefillRequest | DecodeRequest:
    wl = spec.workload
    prompt_len = resolve_or(wl.prompt_tokens, 1024)
    if phase is Phase.PREFILL:
        return PrefillRequest(bs=1, prompt_len=prompt_len, prefix_len=resolve_or(wl.prefix_tokens, 0))
    return DecodeRequest(bs=resolve_or(wl.concurrency, 1), ctx=prompt_len, kv_hit_tokens=resolve_or(wl.prefix_tokens, 0))


@dataclass(frozen=True, slots=True)
class ServicePhaseResult:
    """A completed phase with its resolved batch, acceptance and scenario identity."""

    scenario_digest: str
    prediction: StepPrediction
    batch_size: int
    acceptance: float

    @classmethod
    def evaluate(
        cls, spec: SimulationSpec, phase: Phase, *, kv_pool_num_blocks: int | None,
    ) -> ServicePhaseResult:
        step = _resolve_target_to_step(spec, _service_request(spec, phase))
        return cls.from_step(step, kv_pool_num_blocks=kv_pool_num_blocks, include_details=False)

    @classmethod
    def from_step(
        cls, step: ResolvedStep, *, kv_pool_num_blocks: int | None, include_details: bool,
    ) -> ServicePhaseResult:
        compiled = admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)
        pred = _prediction_from_compiled(compiled, include_details=include_details)
        return cls(
            step.scenario.resolved_digest, pred if include_details else pred.summary(), step.batch_size,
            step.scenario.speculation.expected_acceptance_length,
        )

    def with_decode(self, spec: SimulationSpec, decode: ServicePhaseResult) -> ServicePrediction:
        pre, dec = self.prediction, decode.prediction
        if (pre.phase != Phase.PREFILL.value or dec.phase != Phase.DECODE.value
                or self.scenario_digest != decode.scenario_digest or self.acceptance != decode.acceptance
                or pre.spec_digest != spec.spec_digest or pre.spec_digest != dec.spec_digest
                or pre.table_sha256 != dec.table_sha256
                or pre.effective_table_sha256 != dec.effective_table_sha256):
            raise ModelingError("service_phase_identity_mismatch")
        return _assemble_service(spec, Mode.COLOCATED.value, self.acceptance, decode.batch_size, pre, dec)


def _predict_service_default(
    target: _TargetT, *, kv_pool_num_blocks: int | None = None, include_details: bool = True,
) -> ServicePrediction:
    scen: ResolvedScenario
    match target:
        case ServicePrediction():
            return target
        case ResolvedScenario():
            scen = target
        case SimulationSpec():
            scen = resolve_scenario(
                target, enforce_production_admission=target.admission_tier == AdmissionTier.CERTIFIED_SHIPPING.value,
            )
        case _:
            raise ModelingError(f"agent_unsupported_service_target:{type(target).__name__}")
    wl = scen.spec.workload
    role = resolve_or(wl.role, Mode.COLOCATED.value)
    mode = next((item for item in Mode if role == item.value), Mode.COLOCATED)

    def run_phase(phase: Phase) -> ServicePhaseResult:
        # Only the disaggregated deployment needs separate role-specific policies.
        current = scen
        if mode is Mode.PD:
            phase_role = Mode.PREFILL if phase is Phase.PREFILL else Mode.DECODE
            spec = replace(scen.spec, workload=replace(wl, role=phase_role.value))
            current = resolve_scenario(
                spec, enforce_production_admission=spec.admission_tier == AdmissionTier.CERTIFIED_SHIPPING.value,
            )
        step = resolve_step(current, _service_request(current.spec, phase))
        return ServicePhaseResult.from_step(
            step, kv_pool_num_blocks=kv_pool_num_blocks, include_details=include_details,
        )

    prefill = run_phase(Phase.PREFILL) if mode is not Mode.DECODE else None
    decode = run_phase(Phase.DECODE) if mode is not Mode.PREFILL else None
    batch = decode.batch_size if decode is not None else resolve_or(wl.concurrency, 1)
    return _assemble_service(
        scen.spec, mode.value, scen.speculation.expected_acceptance_length, batch,
        prefill.prediction if prefill is not None else None, decode.prediction if decode is not None else None,
    )


def predict_service_summary(spec: SimulationSpec, *, kv_pool_num_blocks: int | None) -> ServicePrediction:
    """Keep both phase metrics while releasing each graph as soon as its phase ends."""
    return _predict_service_default(spec, kv_pool_num_blocks=kv_pool_num_blocks, include_details=False)


def _assemble_service(
    spec: SimulationSpec, dep_mode: AgentDeploymentMode, acceptance: float, batch: int,
    prefill_pred: StepPrediction | None, decode_pred: StepPrediction | None,
) -> ServicePrediction:
    wl = spec.workload
    prompt_len = resolve_or(wl.prompt_tokens, 1024)
    primary = decode_pred if decode_pred is not None else prefill_pred
    if primary is None:
        raise ModelingError("agent_service_prediction_missing_step")
    ttft_ms = prefill_pred.span_ms if prefill_pred is not None else None
    accept_len = max(1.0, acceptance)
    tpot_ms = (decode_pred.span_ms / accept_len) if decode_pred is not None else None
    if decode_pred is not None:
        throughput = (batch * accept_len * _MS_PER_S) / decode_pred.span_ms
    else:
        assert prefill_pred is not None
        throughput = (prompt_len * _MS_PER_S) / prefill_pred.span_ms
    violations: list[str] = []
    if ttft_ms is not None and is_set(wl.ttft_slo_ms) and ttft_ms > wl.ttft_slo_ms:
        violations.append(f"ttft_ms({ttft_ms:.3f}) > slo({wl.ttft_slo_ms:.3f})")
    if tpot_ms is not None and is_set(wl.tpot_slo_ms) and tpot_ms > wl.tpot_slo_ms:
        violations.append(f"tpot_ms({tpot_ms:.3f}) > slo({wl.tpot_slo_ms:.3f})")
    fits = (
        (prefill_pred.memory.fits_hbm if prefill_pred is not None else True)
        and (decode_pred.memory.fits_hbm if decode_pred is not None else True)
    )
    return ServicePrediction(
        deployment_mode=dep_mode, ttft_ms=ttft_ms, tpot_ms=tpot_ms,
        throughput_tokens_per_s=throughput, feasible=fits and not violations,
        bottlenecks=primary.bottlenecks, dominant_bottleneck=primary.dominant_bottleneck,
        memory=primary.memory, spec_digest=primary.spec_digest,
        resolved_digest=primary.resolved_digest,
        realized_execution_sha256=primary.realized_execution_sha256,
        table_sha256=primary.table_sha256, effective_table_sha256=primary.effective_table_sha256,
        calibration=primary.calibration, prefill_step=prefill_pred, decode_step=decode_pred,
        admission_tier=primary.admission_tier, sla_violations=tuple(violations),
        degraded_warnings=primary.degraded_warnings, unconsumed_flags=primary.unconsumed_flags,
    )


def compile_step(
    step_input: _TargetT, *, compiler: StepCompiler | None = None, kv_pool_num_blocks: int | None = None,
) -> CompiledStep:
    """Compile a resolved step into a sealed ``CompiledStep`` artifact."""
    if isinstance(step_input, CompiledStep):
        return step_input
    if compiler is not None:
        return compiler.compile_step(step_input)
    step = _resolve_target_to_step(step_input)
    compiled = admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=False)
    return _compiled_step_from_frontend(compiled)


@overload
def predict(
    target: StepTarget, *,
    request: _ReqT | None = None, backend: StepBackend | ServiceBackend | None = None,
    mode: Literal["step"] = "step", kv_pool_num_blocks: int | None = None,
) -> StepPrediction: ...


@overload
def predict(
    target: ServicePrediction, *, request: _ReqT | None = None,
    backend: StepBackend | ServiceBackend | None = None,
    mode: Literal["step", "service"] = "step", kv_pool_num_blocks: int | None = None,
) -> ServicePrediction: ...


@overload
def predict(
    target: _TargetT, *, request: _ReqT | None = None,
    backend: StepBackend | ServiceBackend | None = None,
    mode: Literal["service"], kv_pool_num_blocks: int | None = None,
) -> ServicePrediction: ...


@overload
def predict(
    target: _TargetT, *, request: _ReqT | None = None,
    backend: StepBackend | ServiceBackend | None = None,
    mode: Literal["step"] = "step", kv_pool_num_blocks: int | None = None,
) -> StepPrediction | ServicePrediction: ...


def predict(
    target: _TargetT, *, request: _ReqT | None = None,
    backend: StepBackend | ServiceBackend | None = None,
    mode: Literal["step", "service"] = "step", kv_pool_num_blocks: int | None = None,
) -> StepPrediction | ServicePrediction:
    """Predict a single step or service deployment via the real frontend or injected backend."""
    if isinstance(target, (StepPrediction, ServicePrediction)):
        return target
    if backend is not None:
        if mode == "service":
            if not isinstance(backend, ServiceBackend):
                raise ModelingError("agent_backend_missing_predict_service")
            return backend.predict_service(target)
        if not isinstance(backend, StepBackend):
            raise ModelingError("agent_backend_missing_predict_step")
        return backend.predict_step(target, request=request)
    if mode == "service":
        return _predict_service_default(target, kv_pool_num_blocks=kv_pool_num_blocks)
    return _predict_step_default(target, request=request, kv_pool_num_blocks=kv_pool_num_blocks)


def _explain_payload_from_prediction(
    prediction: StepPrediction, *,
    forward_impacts: tuple[ForwardImpactResult, ...] = (),
    backward_causes: tuple[BackwardCauseResult, ...] = (),
    trace_diff: TraceDiffReport | None = None,
) -> ExplainSummaryPayload:
    return ExplainSummaryPayload(
        sku=prediction.calibration.sku, calibration_status=prediction.calibration.status,
        calibrated_primitives=prediction.calibration.calibrated_primitives,
        total_primitives=prediction.calibration.total_primitives,
        degraded_warnings=(*prediction.calibration.warnings, *prediction.degraded_warnings),
        unconsumed_flags=prediction.unconsumed_flags, admission_tier=prediction.admission_tier,
        step_time_ns=prediction.span_ns, spec_digest=prediction.spec_digest,
        resolved_digest=prediction.resolved_digest,
        realized_execution_sha256=prediction.realized_execution_sha256,
        table_sha256=prediction.table_sha256, effective_table_sha256=prediction.effective_table_sha256,
        bottlenecks=tuple((res.value, ns) for res, ns in prediction.bottlenecks),
        forward_impacts=forward_impacts, backward_causes=backward_causes, trace_diff=trace_diff,
    )


def summarize_prediction(prediction: StepPrediction, *, fmt: RenderFormat = "text") -> AnalysisReport:
    """Project the measured bottleneck shares and renderer without requesting causal replay."""
    ranked = sorted(prediction.bottlenecks, key=_bottleneck_sort_key)
    total = prediction.span_ns
    top = tuple((res, ns, round((ns * _PERCENT_SCALE) / total, 4)) for res, ns in ranked)
    summary = render_explain(_explain_payload_from_prediction(prediction), fmt=fmt)
    return AnalysisReport(prediction, None, prediction.explain_map, top, summary)


def analyze(
    target: _TargetT, *, modeling_report: ModelingReport | None = None,
    explain_map: CausalExplainMap | None = None, backend: AnalysisBackend | None = None,
    fmt: RenderFormat = "text", kv_pool_num_blocks: int | None = None,
    target_reduction_pct: int | float = 10,
) -> AnalysisReport:
    """Analyze bottlenecks and attach real ``modeling/decision.py`` attribution and bounds."""
    prediction: StepPrediction
    recorded: Slot[ModelingExecution] = EMPTY_SLOT
    if isinstance(target, StepPrediction):
        prediction = target
    elif backend is not None:
        return backend.analyze_step(target)
    elif modeling_report is None:
        prediction, recorded = _recorded_prediction(target, kv_pool_num_blocks=kv_pool_num_blocks)
    else:
        prediction = _predict_step_default(target, kv_pool_num_blocks=kv_pool_num_blocks)
    effective_report = modeling_report
    hard_lb: int | None = None
    cond_lb: int | None = None
    region_decisions: tuple[CandidateDecision, ...] = ()
    if effective_report is None and prediction.physical_plan is not None:
        scope = prediction.evaluated_origin.scope if prediction.evaluated_origin is not None else "model"
        decision_analysis = run_step_analysis(
            prediction.physical_plan, scope=scope, target_reduction_pct=target_reduction_pct, recorded=recorded,
        )
        effective_report = decision_analysis.modeling_report
        hard_lb = decision_analysis.hard_lower_bound_ns
        cond_lb = decision_analysis.conditional_lower_bound_ns
        region_decisions = decision_analysis.region_decisions
    elif effective_report is not None:
        hard_lb = effective_report.bounds.l_hw_global_ns
        cond_lb = effective_report.bounds.l_arch_practical_ns
    return replace(
        summarize_prediction(prediction, fmt=fmt), modeling_report=effective_report,
        explain_map=explain_map if explain_map is not None else prediction.explain_map,
        hard_lower_bound_ns=hard_lb, conditional_lower_bound_ns=cond_lb,
        region_decisions=region_decisions,
    )


def explain(
    target: _TargetT, *, request: _ReqT | None = None, spec_field: str | None = None,
    kernel_id: str | None = None, bottleneck: str | None = None,
    against_trace: str | Path | Sequence[KernelTraceEntry] | None = None,
    fmt: RenderFormat = "text", backend: StepBackend | None = None,
    kv_pool_num_blocks: int | None = None,
    include_opportunities: bool = False,
    max_opportunity_trials: int = DEFAULT_OPPORTUNITY_TRIALS,
    jobs: int | str | None = None,
) -> ExplainReport:
    """Explain one step bidirectionally (Spec -> Kernel -> Bottleneck) and optionally diff a trace."""
    prediction: StepPrediction
    recorded: Slot[ModelingExecution] = EMPTY_SLOT
    if isinstance(target, StepPrediction):
        prediction = target
    elif backend is not None:
        prediction = backend.predict_step(target, request=request)
    elif include_opportunities:
        prediction, recorded = _recorded_prediction(target, request=request, kv_pool_num_blocks=kv_pool_num_blocks)
    else:
        prediction = _predict_step_default(target, request=request, kv_pool_num_blocks=kv_pool_num_blocks)
    emap = prediction.explain_map or CausalExplainMap.empty(total_step_ns=prediction.span_ns)
    fwd = emap.forward_from_spec(spec_field) if spec_field is not None else None
    back = (
        emap.backward_from_kernel(kernel_id)
        if kernel_id is not None
        else (emap.backward_from_bottleneck(bottleneck) if bottleneck is not None else None)
    )
    diff: TraceDiffReport | None = None
    observed_entries: Sequence[KernelTraceEntry] = ()
    if against_trace is not None:
        expected_trace = (
            kernel_trace_from_plan(prediction.physical_plan, prediction.evaluated_origin)
            if prediction.physical_plan is not None
            else ()
        )
        observed_entries = (
            load_kernel_details_csv(against_trace)
            if isinstance(against_trace, (str, Path))
            else tuple(against_trace)
        )
        diff = explain_against_trace(expected_trace, observed_entries, explain_map=emap)
    logical_graph = prediction.verified_program.graph if prediction.verified_program is not None else None
    physics_profile = build_step_physics_profile(
        prediction.physical_plan,
        prediction.evaluated_origin,
        logical_graph=logical_graph,
        include_opportunities=include_opportunities,
        max_opportunity_trials=max_opportunity_trials,
        observed_entries=observed_entries,
        recorded=recorded,
        jobs=jobs,
    )
    rendered = render_explain(
        _explain_payload_from_prediction(
            prediction,
            forward_impacts=(fwd,) if fwd else (),
            backward_causes=(back,) if back else (),
            trace_diff=diff,
        ),
        fmt=fmt,
    )
    return ExplainReport(prediction, emap, rendered, fwd, back, trace_diff=diff, physics_profile=physics_profile)


def _baseline_from_prediction(
    prediction: StepPrediction, *, kv_pool_num_blocks: int | None,
) -> BaselineContext:
    if prediction.compared_step is not None:
        devices = prediction.resolved_step.scenario.hardware.num_devices if prediction.resolved_step else 1
        return BaselineContext(
            step=prediction.compared_step, spec_digest=prediction.spec_digest,
            resolved_digest=prediction.resolved_digest,
            realized_execution_sha256=prediction.realized_execution_sha256,
            required_devices=devices, admission_tier=prediction.admission_tier, payload=prediction.resolved_step,
        )
    if prediction.resolved_step is not None:
        return baseline_context_from_step(
            prediction.resolved_step, kv_pool_num_blocks=kv_pool_num_blocks,
        )
    raise ModelingError("comparison_step_prediction_missing_baseline_context")


def _published_plan(
    prediction: StepPrediction, kv_pool_num_blocks: int | None,
) -> Slot[EvaluatedCounterfactualPlan]:
    """Reuse only the sealed placement that produced this exact prediction."""
    step, plan, receipt = prediction.resolved_step, prediction.physical_plan, prediction.evaluated_origin
    if step is None or plan is None or receipt is None or not plan.execution_envelope.present:
        return EMPTY_SLOT
    envelope = plan.execution_envelope.value
    if kv_pool_num_blocks is not None and kv_pool_num_blocks != envelope.capacity_state.kv_pool_blocks:
        return EMPTY_SLOT
    if (step.resolved_digest != prediction.resolved_digest or step.spec_digest != prediction.spec_digest
            or step.effective_table_sha256 != prediction.effective_table_sha256
            or step.table_sha256 != prediction.table_sha256 or receipt.scope != envelope.replay_scope.step_scope
            or receipt.physical_plan_sha256 != plan.physical_plan_sha256):
        return EMPTY_SLOT
    return Slot.of(EvaluatedCounterfactualPlan(step, plan, receipt.scope, prediction.realized_execution_sha256))


def compare(
    baseline: ComparedStep | BaselineContext | ResolvedStep | StepPrediction, *,
    target_reduction_pct: int | float = 10, interventions: Sequence[InterventionSpec],
    evaluator: CounterfactualEvaluator | None = None, screens: Sequence[CandidateDecision] = (),
    kv_pool_num_blocks: int | None = None,
) -> ModelingComparison:
    """Run controlled counterfactual comparison against one baseline step."""
    resolved_baseline: ComparedStep | BaselineContext | ResolvedStep
    published: Slot[EvaluatedCounterfactualPlan] = EMPTY_SLOT
    if isinstance(baseline, StepPrediction):
        resolved_baseline = _baseline_from_prediction(baseline, kv_pool_num_blocks=kv_pool_num_blocks)
        if evaluator is None and needs_baseline_recording(interventions):
            published = _published_plan(baseline, kv_pool_num_blocks)
    else:
        resolved_baseline = baseline
    return compare_counterfactuals(
        resolved_baseline, target_reduction_pct=target_reduction_pct, interventions=interventions,
        evaluator=evaluator, screens=screens, kv_pool_num_blocks=kv_pool_num_blocks, published_plan=published,
    )


def reconcile(
    prediction: StepPrediction,
    expected_kernels: Sequence[KernelTraceEntry] | None = None,
    observed_kernels: Sequence[KernelTraceEntry] | str | Path = (),
    *,
    explain_map: CausalExplainMap | None = None,
    fmt: RenderFormat = "text",
    iteration_id: int | None = None,
    phase: str | None = None,
) -> ReconcileSummary:
    """Reconcile ordered expected vs observed kernels (or real ``kernel_details.csv``)."""
    effective_map = explain_map if explain_map is not None else prediction.explain_map
    if expected_kernels is None:
        if prediction.physical_plan is None:
            raise ModelingError("reconcile_expected_kernels_or_physical_plan_required")
        expected_trace = kernel_trace_from_plan(prediction.physical_plan, prediction.evaluated_origin)
    else:
        expected_trace = tuple(expected_kernels)
    observed_entries: Sequence[KernelTraceEntry] = (
        load_kernel_details_csv(observed_kernels, iteration_id=iteration_id, phase=phase)
        if isinstance(observed_kernels, (str, Path))
        else tuple(observed_kernels)
    )
    diff = explain_against_trace(
        expected_trace,
        observed_entries,
        explain_map=effective_map,
        iteration_id=iteration_id,
        phase=phase,
    )
    op_deltas: tuple[ObservedOpFloorDelta, ...] = ()
    if prediction.evaluated_origin is not None and observed_entries:
        op_deltas = build_observed_op_deltas(
            build_op_physics_summaries(prediction.evaluated_origin),
            observed_entries,
        )
    rendered = render_explain(_explain_payload_from_prediction(prediction, trace_diff=diff), fmt=fmt)
    return ReconcileSummary(prediction, diff, diff.exact_order_match, rendered, observed_op_deltas=op_deltas)


def _sweep_sort_key(point: SweepPoint, rank_by: SweepRankKey) -> tuple[int, float, str]:
    pred = point.prediction
    if point.status != "ok" or pred is None:
        return (1, float("inf"), point.label)
    if isinstance(pred, StepPrediction):
        return (0, float(pred.span_ns), point.label)
    if rank_by == "tpot_ms" and pred.tpot_ms is not None:
        return (0, pred.tpot_ms, point.label)
    return (0, -pred.throughput_tokens_per_s, point.label)


def sweep(
    candidates: Sequence[tuple[str, _CandT]], *,
    evaluator: Callable[[_CandT], StepPrediction | ServicePrediction] | None = None,
    rank_by: SweepRankKey = "step_time_ns", kv_pool_num_blocks: int | None = None,
) -> SweepResult:
    """Evaluate a grid of candidate specs while preserving OOM and failed candidates."""
    def _default_eval(item: _CandT) -> StepPrediction | ServicePrediction:
        return _predict_step_default(item, kv_pool_num_blocks=kv_pool_num_blocks)

    eval_fn: Callable[[_CandT], StepPrediction | ServicePrediction] = (
        evaluator if evaluator is not None else _default_eval
    )
    points: list[SweepPoint] = []
    seen_labels: set[str] = set()
    table_sha = effective_table_sha = ""
    for label, candidate in candidates:
        if not label.strip() or label in seen_labels:
            raise ModelingError(f"sweep_ambiguous_label:{label}")
        seen_labels.add(label)
        try:
            pred = eval_fn(candidate)
        except (ModelingError, ValueError, RuntimeError, LookupError, ArithmeticError) as exc:
            points.append(SweepPoint(label, "", "failed", None, str(exc)))
            continue
        if not table_sha:
            table_sha, effective_table_sha = pred.table_sha256, pred.effective_table_sha256
        elif pred.table_sha256 != table_sha or pred.effective_table_sha256 != effective_table_sha:
            raise ModelingError("sweep_primitive_table_mismatch")
        if not pred.memory.fits_hbm:
            points.append(SweepPoint(label, pred.spec_digest, "infeasible_memory", pred, "hbm_capacity_exceeded"))
            continue
        points.append(SweepPoint(label, pred.spec_digest, "ok", pred))
    feasible = [pt for pt in points if pt.status == "ok"]

    def _rank_point(pt: SweepPoint) -> tuple[int, float, str]:
        return _sweep_sort_key(pt, rank_by)

    ranked = sorted(feasible, key=_rank_point)
    return SweepResult(tuple(points), tuple(pt.label for pt in ranked), table_sha, effective_table_sha)
