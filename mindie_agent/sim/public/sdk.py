# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed Sim SDK over composition, evaluation, optimization and projections.

Caller mappings are snapshotted and hardware is selected explicitly.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
)

from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import (
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.compose import compose_case as _compose_case_dict
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.modeling_contracts import (
    DEFAULT_MODELING_TRIALS,
    ModelingReport,
    OptimizationKind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.reconciliation import (
    project_expected_step_plan,
    project_observed_capture_pair,
    project_observed_step_bundle,
    reconcile_four_layer,
)
from mindie_agent.sim.schema.case import Case, reject_diagnostic_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.defaults import MODE_MODELING
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.scenario import (
    BoundScope,
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
    PhysicalFeasibilityVerdict,
    ResolvedLayerGeometry,
    resolve_layer_geometry,
)
from mindie_agent.sim.schema.step import (
    CaseInput,
    HardwareInput,
    ModelInput,
    OriginStepEvaluation,
    ReplayOptions,
    ServiceEvaluation,
    SlaCandidate,
    SlaEvaluation,
    SlaRequest,
    StepEvaluation,
    StepRequest,
    StructureExport,
    StructureRequest,
    SweepRequest,
    ThreeTierEvaluation,
    TopologyPoint,
    TopologySweepResult,
    aligned_table_for,
    freeze_json,
)

from .api_support import (
    _context,
    _invoke,
    _is_mapping,
    _provider,
    _service_case,
    compile_origin_step,
    evaluate_origin_step,
    project_origin_step,
    project_origin_structure,
)
from .contracts import ExtensionContext, Provider
from .errors import ExtensionError
from .values import DeclarationValue

_DEFAULT_REPLAY = ReplayOptions()

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.spine import LinearShardingPlan
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.sim.export.action_plan import ComparisonPlan
    from mindie_agent.sim.export.matrix_writer import MatrixExportProjection, MatrixExportReceipt
    from mindie_agent.sim.hardware_derivation import EfficiencyCurve
    from mindie_agent.sim.ir import FirstTokenCommitBoundary
    from mindie_agent.sim.ir.workload_distribution import WorkloadDistributionSpec
    from mindie_agent.sim.modeling.static_gamma import StaticGammaCandidate
    from mindie_agent.sim.public.reporting import _OriginOptions, _SolveOptions
    from mindie_agent.sim.schema.bench_matrix import (
        BenchJson,
        BenchPlanV2,
        CampaignManifest,
        MatrixSpec,
        OperatorMatrixManifest,
    )
    from mindie_agent.sim.schema.report import (
        ComparisonRequest,
        ExportBundle,
        OriginReceipt,
        TraceExportSummary,
        TraceProjection,
        XlsxExportSummary,
        XlsxProjection,
    )
    from mindie_agent.sim.sweep.pd import _DeploymentBindingResolver


_PrimitiveInput: TypeAlias = PrimitiveTable | Literal[False] | None
_ComposeOption: TypeAlias = "DeclarationValue | Path | LinearShardingPlan | EfficiencyCurve | Mapping[str, DeclarationValue | EfficiencyCurve]"
_ComposeRecord: TypeAlias = "Mapping[str, _WireValue]"
_WireValue: TypeAlias = JsonTree
_DeploymentResult: TypeAlias = dict[str, _WireValue]
_CampaignInput: TypeAlias = "CampaignManifest | Mapping[str, BenchJson] | str | Path"


class _Compose(Protocol):
    def __call__(
        self, *, model: str | Mapping[str, _WireValue], hardware: HardwareInput, **options: _ComposeOption,
    ) -> _ComposeRecord: ...


class _OptimalOptions(TypedDict, total=False):
    admission_mode: SimulationAdmissionMode
    num_devices: int | None
    prompt_tokens: int | None
    output_tokens: int | None
    ttft_sla_ms: float | None
    tpot_sla_ms: float | None
    deployment: str | None
    deployment_mode: str | None
    pd_transfer_mode: str | None
    kv_transfer_bw_gbps: float | None
    kv_transfer_bytes_per_s: float | None
    pool_dram_ratio: float | None
    pool_ssd_ratio: float
    pool_prefix_hit_ratio: float
    ddr_bw_gbps: float | None
    ssd_bw_gbps: float | None
    pinned_parallel: Mapping[str, int] | None
    pinned_prefill_parallel: Mapping[str, int] | None
    pinned_decode_parallel: Mapping[str, int] | None
    mtp_proposal_tokens: int | None
    mtp_acceptance_length: float | None
    max_sequences_per_dp: int | None
    quant: str | Mapping[str, _WireValue] | None
    layers: int | None
    ranks_per_node: int | None
    topology_preset: str | None
    va_recommended: bool | None
    raw_eager: bool
    feature_track: str
    runtime_stack: str | Mapping[str, _WireValue] | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    engram_cpu_offload: bool | None
    multistream_overlap_shared_expert: bool | None
    enable_shared_expert_dp: bool | None
    sp: bool | None
    graph_capture_mode: str | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    allow_unconstrained_ttft: bool
    apply_target_envelope: bool
    allow_unbound_formula: bool
    compose_overrides: Mapping[str, _ComposeOption] | None
    granted_workers: int | None
    budget_s: float | None
    deadline_monotonic: Deadline | float | None
    quiet: bool
    max_concurrency: int | None
    first_token_boundary: FirstTokenCommitBoundary
    itl_sla_ms: float | None
    arrival_rps: float | None
    binding_resolver: _DeploymentBindingResolver | None
    workload_distribution: WorkloadDistributionSpec | None


class _BenchOptions(TypedDict, total=False):
    layers: int | None
    feature_track: str


class _MatrixOptions(_BenchOptions, total=False):
    campaign: _CampaignInput | None
    include_abi_rejection: bool
    usable_host_ddr_bytes: int | None
    admission_mode: SimulationAdmissionMode


class _BenchPlanOptions(_BenchOptions, total=False):
    sku: str | None
    include_fabric: bool


class _MatrixExportOptions(_BenchOptions, total=False):
    admission_mode: SimulationAdmissionMode
    campaign: _CampaignInput | None
    plan_only: bool
    compat_v1: bool
    emit_bench_plan_dir: str | Path | None
    include_fabric: bool
    tar_gz: bool


class _TraceOptions(TypedDict, total=False):
    include_pipe_lanes: bool
    include_counters: bool
    include_overlap: bool


class _ComparisonOptions(TypedDict, total=False):
    after_bundle: ExportBundle | OriginReceipt | None
    comparison_request: ComparisonRequest | None
    agent_brief_path: str | Path | None
    script_audit: Mapping[str, PlainJsonValue] | None
    comparison_plan: ComparisonPlan | None


_BoundaryInput = TypeVar("_BoundaryInput")
_DIAGNOSTIC_FIELDS = ("provenance_tier", "admission_mode", "stage_e_admission_mode")


def _reject_diagnostic(*values: _BoundaryInput) -> None:
    error = "diagnostic_unsealed_execution_forbidden"
    for value in values:
        match value:
            case Case():
                reject_diagnostic_case(value)
            case (
                OnboardingGapLedger()
                | ProvenanceTier.DIAGNOSTIC_UNSEALED
                | StepRequest(admission_mode=ProvenanceTier.DIAGNOSTIC_UNSEALED)
                | StepEvaluation(provenance_tier=ProvenanceTier.DIAGNOSTIC_UNSEALED)
            ):
                raise ModelingError(error)
            case _ if _is_mapping(value):
                if (any(value.get(name) == ProvenanceTier.DIAGNOSTIC_UNSEALED for name in _DIAGNOSTIC_FIELDS)
                        or value.get("production_prediction") is False or value.get("diagnostic_mode") is True):
                    raise ModelingError(error)
                _reject_diagnostic(*(value.get(field) for field in ("runtime", "metadata", "effective_config")))
                pools = value.get("pools")
                if _is_mapping(pools):
                    _reject_diagnostic(*pools.values())


def _to_case(case: CaseInput) -> Case:
    _reject_diagnostic(case)
    if isinstance(case, Case):
        return case
    return parse_case(deepcopy(dict(case)))


def _composition_model(model: ModelInput) -> str | Mapping[str, _WireValue]:
    if isinstance(model, Path):
        return str(model)
    return deepcopy(dict(model)) if isinstance(model, Mapping) else model


def _composition_hardware(hardware: HardwareInput | None) -> HardwareInput:
    if hardware is None:
        raise ModelingError("compose_case_hardware_required")
    return deepcopy(dict(hardware)) if isinstance(hardware, Mapping) else hardware


def compose_case(
    model: ModelInput,
    hardware: HardwareInput | None = None,
    *,
    options: Mapping[str, _ComposeOption] | None = None,
) -> Case:
    """Synthesize and parse a complete immutable ``Case``."""
    model_arg = _composition_model(model)
    hw_arg = _composition_hardware(hardware)
    kwargs = (
        {key: deepcopy(val) for key, val in options.items()}
        if options is not None else {}
    )
    compose: _Compose = partial(_compose_case_dict)
    try:
        raw = compose(model=model_arg, hardware=hw_arg, **kwargs)
    except TypeError as exc:
        if "unexpected keyword argument" in str(exc):
            raise ModelingError(f"compose_case_unknown_options:{exc}") from exc
        raise
    return parse_case(raw)


def compare_modeling(
    case: CaseInput, request: StepRequest, /, *,
    target_reduction_pct: int, alternatives: Sequence[tuple[str, Case]] = (),
    local_fusion: bool = True, local_trials: bool = False, replay: ReplayOptions = _DEFAULT_REPLAY,
    primitive_table: PrimitiveTable | None = None,
) -> ModelingComparison:
    """Replay controlled variants and screen local changes against a latency target.

    local_trials applies each available provider substitution separately to
    every arm. Only matching physical substitutions yield a paired increment.
    local_fusion also replays disjoint, private on-chip edges jointly.
    """
    from .modeling_api import compare_cases

    _reject_diagnostic(request)
    return compare_cases(
        _to_case(case), request, alternatives=alternatives, target_reduction_pct=target_reduction_pct,
        replay=replay, primitive_table=primitive_table, local_fusion=local_fusion, local_trials=local_trials,
    )


def evaluate_modeling(
    case: CaseInput, request: StepRequest, /, *,
    replay: ReplayOptions = _DEFAULT_REPLAY, primitive_table: PrimitiveTable | None = None,
    search: bool = False, alternatives: Sequence[tuple[OptimizationKind, Case]] = (),
    max_trials: int | Literal["unlimited"] = DEFAULT_MODELING_TRIALS,
) -> ModelingReport:
    """Attribute a fixed step and optionally replay feasible optimization candidates."""
    from .modeling_api import model_case

    _reject_diagnostic(request)
    if not isinstance(request.admission_mode, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{request.admission_mode!r}")
    return model_case(
        _to_case(case), request, replay=replay, primitive_table=primitive_table,
        search=search, alternatives=alternatives, max_trials=max_trials,
    )


def prepare_static_gamma_trial(
    case: CaseInput, request: StepRequest, /, *,
    replay: ReplayOptions = _DEFAULT_REPLAY, primitive_table: PrimitiveTable | None = None,
) -> Slot[StaticGammaCandidate]:
    """Build an opt-in static-gamma substitution candidate through the canonical origin spine."""
    from .modeling_api import prepare_static_gamma_trial as _prepare_static_gamma_trial

    _reject_diagnostic(request)
    if not isinstance(request.admission_mode, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{request.admission_mode!r}")
    return _prepare_static_gamma_trial(
        _to_case(case), request, replay=replay, primitive_table=primitive_table,
    )


def evaluate_step(
    case: CaseInput,
    request: StepRequest,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: _PrimitiveInput = None,
    streams: tuple[StreamPlan, ...] = (),
    extensions: ExtensionContext | None = None,
    provider: str | None = None,
) -> StepEvaluation:
    """Lower and evaluate one fixed step on ``runtime.Engine``."""
    _reject_diagnostic(request)
    if not isinstance(request.admission_mode, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{request.admission_mode!r}")
    parsed = _to_case(case)
    context: ExtensionContext | None = _context(extensions)
    selected: Provider | None = _provider("step", provider, context)
    if selected is not None:
        supplied = _invoke(selected.factory, context, case=parsed, request=request,
                           replay=replay, primitives=primitives, primitive_table=primitive_table,
                           streams=streams)
        _reject_diagnostic(supplied)
        if selected.purpose == "report":
            if not isinstance(supplied, OriginStepEvaluation):
                raise ExtensionError("extension_step_report_invalid")
            _reject_diagnostic(supplied.effective_case.value_or(parsed))
            from .reporting import require_step_report

            return require_step_report(supplied, request, parsed)
        parsed = _to_case(supplied if isinstance(supplied, Case) else normalize_json_object(supplied))
    if streams:
        raise ModelingError("canonical_step_stream_override_unavailable")
    if replay.include_submission:
        raise ModelingError("canonical_step_submission_override_unavailable")
    if replay.event_limit:
        raise ModelingError("canonical_step_event_capture_unavailable")
    spine, environment, _, plan = compile_origin_step(
        parsed, request, primitives=primitives, primitive_table=primitive_table,
    )
    receipt = evaluate_origin_step(spine, plan, request, replay)
    return project_origin_step(
        parsed, request, environment, plan, receipt,
        rewritten=plan,
        primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
        scenario_digest=plan.resolved_deployment_sha256,
    )


@dataclass(frozen=True, slots=True)
class SimulatorVsModelerHeadroom:
    model_id: str
    hw_sku: str
    phase: str
    scope: str
    units: Literal["us"]
    simulator_provenance_tier: ProvenanceTier
    modeler_provenance_tier: ProvenanceTier
    simulator_admission_mode: SimulationAdmissionMode
    simulator_step_us: float
    modeler_ideal_step_us: float
    roofline_floor_us: float
    roofline_resource_cut_us: float
    roofline_critical_path_us: float
    headroom_vs_ideal_us: float
    headroom_vs_roofline_us: float
    headroom_vs_ideal_ratio: float
    headroom_vs_roofline_ratio: float
    simulator_evaluation: StepEvaluation
    modeler_evaluation: StepEvaluation


def compare_simulator_vs_modeler_headroom(
    case: CaseInput, request: StepRequest, /, *,
    ideal_case: CaseInput | None = None, replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None, primitive_table: _PrimitiveInput = None,
) -> SimulatorVsModelerHeadroom:
    """Compare modeled step latency and the ideal arm's physical roofline in microseconds."""
    from .reporting import require_headroom_alignment, require_headroom_modeler

    sim = _to_case(case)
    stack = StackReleasePin.IDEAL_TARGET.value
    simulator = evaluate_step(sim, request, replay=replay, primitives=primitives, primitive_table=primitive_table)
    if not isinstance(simulator, OriginStepEvaluation) or simulator.stack_id == stack:
        raise ModelingError("headroom_simulator_requires_plane_one")
    role = simulator.physical_plan.replay_context.value.role
    if ideal_case is None:
        p = sim.runtime.parallel
        options: dict[str, _ComposeOption] = {
            "runtime_stack": stack, "dp": p.dp, "tp": p.tp, "ep": p.ep, "pp": p.pp, "pcp": p.pcp, "dcp": p.cp,
            "_stack_phase": request.phase,
            "role": role,
            "language_model_only": sim.runtime.stack_context.language_model_only,
        }
        if role == "pd_prefill":
            options["ttft_slo_ms"] = sim.slo.ttft_ms.value
        elif role == "pd_decode":
            from mindie_agent.sim.compose.runtime import resolve_step_contracts

            scenario, _, _ = resolve_step_contracts(sim, request)
            options.update(prompt_tokens=scenario.ready_state.value.context_tokens, output_tokens=1)
        ideal = compose_case(sim.model.to_dict(), sim.machine.to_dict(), options=options)
        runtime = replace(ideal.runtime, parallel=p, pp_layer_partition=sim.runtime.pp_layer_partition)
        ideal = replace(ideal, machine=sim.machine, workload=sim.workload, slo=sim.slo, runtime=runtime)
    else:
        ideal = _to_case(ideal_case)
        require_headroom_alignment(sim, ideal)
    require_headroom_modeler(ideal, request, role)
    modeler = evaluate_step(
        ideal, replace(request, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE),
        replay=replay, primitives=primitives, primitive_table=primitive_table,
    )
    if not isinstance(modeler, OriginStepEvaluation) or modeler.provenance_tier != ProvenanceTier.THEORETICAL_UPPER_BOUND:
        raise ModelingError("headroom_modeler_requires_theoretical_upper_bound")
    actual, summary = simulator.evaluated_origin.summary.step_span_us, modeler.evaluated_origin.summary
    ideal_us, floor_us = summary.step_span_us, summary.l_star_step_us
    return SimulatorVsModelerHeadroom(
        sim.model.name, sim.machine.sku or sim.machine.name, request.phase, request.scope, "us",
        simulator.provenance_tier, modeler.provenance_tier, simulator.admission_mode, actual, ideal_us,
        floor_us, summary.l_star_resource_cut_us, summary.l_star_critical_path_us, actual - ideal_us,
        actual - floor_us, actual / ideal_us if ideal_us > 0 else 0.0, actual / floor_us if floor_us > 0 else 0.0,
        simulator, modeler,
    )


def evaluate_three_tiers(
    case: CaseInput,
    request: StepRequest,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: PrimitiveTable | None = None,
) -> ThreeTierEvaluation:
    """Compare native lowering, shipping fusion and a separately compiled ideal stack."""
    parsed = _to_case(case)
    comparison = compare_simulator_vs_modeler_headroom(
        parsed, request, replay=replay, primitives=primitives, primitive_table=primitive_table,
    )
    spine, environment, _, plan = compile_origin_step(
        parsed, request, primitives=primitives, primitive_table=primitive_table, resource_fusion=False,
    )
    receipt = evaluate_origin_step(spine, plan, request, replay)
    unmerge = project_origin_step(
        parsed, request, environment, plan, receipt, rewritten=plan,
        primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
        scenario_digest=plan.resolved_deployment_sha256,
    )
    mainline, ideal = comparison.simulator_evaluation, comparison.modeler_evaluation
    alignment = aligned_table_for(mainline, tier_spans=(
        ("unmerge", unmerge.span_ms), ("mainline", mainline.span_ms), ("should_achieve", ideal.span_ms),
    ))
    return ThreeTierEvaluation(
        unmerge=unmerge, mainline=mainline, should_achieve=ideal,
        ideal_graph_floor_us=comparison.roofline_floor_us,
        aligned_table=Slot.of(alignment) if alignment is not None else EMPTY_SLOT,
    )


def evaluate_service(
    case: CaseInput,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: PrimitiveTable | Literal[False] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> ServiceEvaluation:
    """Evaluate a complete serving workload on shared simulation resources."""
    from mindie_agent.sim.prediction.api import run_service_replay

    _reject_diagnostic(case, admission_mode)
    if replay.isolated:
        raise ModelingError("service_replay_requires_shared_execution")
    report = run_service_replay(
        _service_case(case), replay, primitives=primitives, primitive_table=primitive_table, admission_mode=admission_mode,
    )
    summary = freeze_json(wire_mapping(project_json(report), "service_report_object_required"))
    if not isinstance(summary, FrozenJsonMapping):
        raise ModelingError("service_report_object_required")
    metrics = summary["metrics"]
    if not isinstance(metrics, FrozenJsonMapping):
        raise ModelingError("service_report_metrics_required")
    completed, emitted, span = metrics["served_requests"], metrics["output_tokens"], metrics["makespan_ms"]
    if not (isinstance(completed, int) and isinstance(emitted, int) and isinstance(span, (int, float))):
        raise ModelingError("service_report_numeric_metrics_required")
    return ServiceEvaluation(
        summary=summary,
        completed_requests=completed,
        emitted_tokens=emitted,
        span_ms=float(span),
    )


def _sla_number(value: _WireValue) -> str | int | float:
    if isinstance(value, (str, int, float)):
        return value
    raise TypeError("sla_report_value_must_be_numeric")


def _sla_throughput(candidate: SlaCandidate) -> float:
    return candidate.throughput_tokens_s


def solve_sla(case: CaseInput, request: SlaRequest, /) -> SlaEvaluation:
    """Solve SLA-constrained concurrency sizing from evaluated receipts."""
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    parsed = _to_case(case)
    report = CanonicalOriginSpine.solve_sla_sizing(
        parsed, sla_ms=request.latency_ms, context=request.step.context, tokens_per_seq=request.step.tokens,
        max_sequences_per_dp=request.max_sequences_per_dp, phase=request.step.phase,
        scope=request.step.scope, output_budget=request.output_budget, admission_mode=request.step.admission_mode,
    )
    candidates: list[SlaCandidate] = []
    hw_label = str(parsed.machine.sku or parsed.machine.name)
    for scenario in report.get("scenarios", ()):
        label = str(scenario.get("scenario_id") or scenario.get("id") or hw_label)
        seqs = int(_sla_number(scenario.get("b_feasible") or 0))
        raw_span = scenario.get("step_ms_feasible")
        if raw_span is None:
            raw_span = scenario.get("step_ms_at_b1", 0.0)
        span = float(_sla_number(raw_span or 0.0))
        tps = float(_sla_number(scenario.get("tps_feasible") or 0.0))
        fits = bool(scenario.get("capacity_feasible", False))
        candidates.append(SlaCandidate(
            hardware=label,
            sequences_per_dp=seqs,
            span_ms=span,
            throughput_tokens_s=tps,
            fits_memory=fits,
        ))
    feasible = [
        c for c, scen in zip(candidates, report.get("scenarios", ()), strict=True)
        if bool(scen.get("feasible", False)) and c.sequences_per_dp > 0
    ]
    best = max(feasible, key=_sla_throughput) if feasible else None
    return SlaEvaluation(best=EMPTY_SLOT if best is None else Slot.of(best), candidates=tuple(candidates))


def solve_optimal_deployment(
    model: ModelInput,
    hardware: HardwareInput = "a3",
    **kwargs: Unpack[_OptimalOptions],
) -> _DeploymentResult:
    """Jointly optimize PD Disaggregated vs Colocated + MTP under Domain 1/2/3."""
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment as _solve_optimal

    model_arg = _composition_model(model)
    return _solve_optimal(model_arg, _composition_hardware(hardware), **kwargs)


def solve_deployment(
    model: ModelInput,
    hardware: HardwareInput = "a3",
    **kwargs: Unpack[_SolveOptions],
) -> _DeploymentResult:
    """One-shot agent entrypoint: capacity ledger, PD/colocated optimum, 4-track waterfall, roofline."""
    from .reporting import solve_deployment as _solve_deployment

    return _solve_deployment(_composition_model(model), _composition_hardware(hardware), **kwargs)


def model_target_ceiling(
    model: ModelInput,
    hardware: HardwareInput = "a5",
    **kwargs: Unpack[_SolveOptions],
) -> _DeploymentResult:
    """First-class Modeling Mode entrypoint solving Before vs After Iso-SLA ceiling."""
    kwargs["mode"] = MODE_MODELING
    kwargs["target_track"] = "target"
    kwargs["allow_unbound_formula"] = True
    return solve_deployment(model, hardware, **kwargs)


def sweep_topology(
    case: CaseInput,
    request: SweepRequest,
    /,
    *,
    decode_case: CaseInput | None = None,
) -> TopologySweepResult:
    """Sweep parallel topologies or P/D disaggregation ratios."""
    parsed = _to_case(case)
    mode: str = request.mode
    if mode == "auto":
        from mindie_agent.sim.sweep.pd import solve_optimal_deployment as _solve_optimal

        total_dies = (
            int(request.device_counts[0])
            if request.device_counts else len(parsed.machine.dies)
        )
        prompt = int(request.sla.step.context or request.sla.step.tokens)
        output = int(request.sla.output_budget)
        ttft_field = parsed.slo.ttft_ms
        ttft = ttft_field.value if ttft_field.present else None
        tpot = float(request.sla.latency_ms)
        case_role = parsed.runtime.stack_context.deployment_role.strip().lower()
        explicit_dep = (
            "pd_disaggregated" if decode_case is not None
            else (case_role if case_role in {"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"} else "colocated")
        )
        solved: _DeploymentResult = _solve_optimal(
            plain_json_object(parsed.model.to_dict()),
            parsed.machine.to_dict(),
            num_devices=total_dies,
            prompt_tokens=prompt,
            output_tokens=output,
            ttft_sla_ms=(None if explicit_dep == "pd_decode" else ttft),
            tpot_sla_ms=(None if explicit_dep == "pd_prefill" else tpot),
            deployment_mode=explicit_dep, admission_mode=request.sla.step.admission_mode,
            allow_unconstrained_ttft=(ttft is None),
        )
        frontier: list[TopologyPoint] = []
        for row in _sweep_records(solved.get("pareto_frontier", ())):
            par = _sweep_parallel(row.get("prefill_parallel") or row.get("parallel"))
            d_par = _sweep_parallel(row.get("decode_parallel"))
            frontier.append(TopologyPoint(
                device_count=int(_sla_number(row.get("used_dies", total_dies))),
                parallel=par,
                decode_parallel=Slot.of(d_par),
                span_ms=_sweep_measurement(row.get("effective_tpot_ms")),
                throughput_tokens_s=_sweep_measurement(row.get("sustainable_tps")),
                fits_memory=bool(row.get("feasible", False)),
            ))
        return TopologySweepResult(
            evaluated_count=_sweep_count(solved.get("candidates", ())),
            frontier=tuple(frontier),
        )
    parsed_decode = _to_case(decode_case) if decode_case is not None else None
    if request.mode == "pd":
        return _sweep_pd(parsed, request, decode_case=parsed_decode)

    from mindie_agent.sim.sweep import sweep_topologies_iter
    from mindie_agent.sim.sweep.engine import compute_pareto_frontier

    source_rows: Iterable[_DeploymentResult] = sweep_topologies_iter(
        parsed, num_devices_grid=request.device_counts or None,
        sla_ms=request.sla.latency_ms, context=request.sla.step.context,
        tokens_per_seq=request.sla.step.tokens, output_budget=request.sla.output_budget,
        max_sequences_per_dp=request.sla.max_sequences_per_dp,
        phase=request.sla.step.phase, scope=request.sla.step.scope, admission_mode=request.sla.step.admission_mode,
    )
    rows = list(source_rows)
    frontier_rows: list[_DeploymentResult] = compute_pareto_frontier(rows)
    return TopologySweepResult(evaluated_count=len(rows), frontier=tuple(
        TopologyPoint(
            device_count=_sweep_device_count(row["num_devices"]),
            parallel=_sweep_parallel(row["parallel"], coerce=True),
            decode_parallel=EMPTY_SLOT,
            span_ms=_sweep_measurement(row.get("step_ms_feasible") or row.get("step_ms_at_b1")),
            throughput_tokens_s=_sweep_measurement(row.get("tps_feasible")), fits_memory=True,
        )
        for row in frontier_rows
    ))


def _is_sweep_record(value: _WireValue) -> TypeGuard[Mapping[str, _WireValue]]:
    return isinstance(value, Mapping)


def _sweep_count(value: _WireValue) -> int:
    if isinstance(value, (Sequence, Mapping)):
        return len(value)
    raise TypeError("sweep_report_candidates_must_be_sized")


def _sweep_records(value: _WireValue) -> Iterable[Mapping[str, _WireValue]]:
    if not isinstance(value, Sequence):
        raise TypeError("sweep_report_rows_must_be_a_sequence")
    for row in value:
        if not _is_sweep_record(row):
            raise TypeError("sweep_report_row_must_be_a_mapping")
        yield row


def _sweep_parallel(value: _WireValue, *, coerce: bool = False) -> tuple[tuple[str, int], ...]:
    if value is None:
        return ()
    if not _is_sweep_record(value):
        raise TypeError("sweep_parallel_must_be_a_mapping")
    return tuple((str(key), int(_sla_number(item))) for key, item in sorted(value.items())
                 if coerce or isinstance(item, int))


def _sweep_device_count(value: _WireValue) -> int:
    if not isinstance(value, int):
        raise TypeError("sweep_device_count_must_be_an_integer")
    return value


def _sweep_measurement(value: _WireValue) -> float:
    # The public topology projection has numeric fields even for infeasible rows.
    return float(_sla_number(value)) if value else 0.0


def _topology_key(point: TopologyPoint) -> tuple[int, float, float]:
    return point.device_count, -point.throughput_tokens_s, point.span_ms


def _sweep_pd(case: Case, request: SweepRequest, *, decode_case: Case | None) -> TopologySweepResult:
    from mindie_agent.sim.sweep import sweep_pd_disaggregation_ratios

    budgets = request.device_counts or (max(len(case.machine.dies), 16),)
    evaluated = 0
    ranked: list[TopologyPoint] = []
    for budget in budgets:
        report: _DeploymentResult = sweep_pd_disaggregation_ratios(
            case, decode_case or case, total_dies=budget,
            prompt_tokens=max(1, request.sla.step.context or request.sla.step.tokens),
            output_tokens=max(1, request.sla.output_budget), tpot_sla_ms=request.sla.latency_ms,
            max_sequences_per_dp=request.sla.max_sequences_per_dp, admission_mode=request.sla.step.admission_mode,
        )
        evaluated += _sweep_count(report["candidates"])
        ranked.extend(
            TopologyPoint(
                device_count=int(_sla_number(row.get("used_dies") or budget)),
                parallel=(("prefill_dies", int(_sla_number(row["prefill_dies"]))),),
                decode_parallel=Slot.of((("decode_dies", int(_sla_number(row["decode_dies"]))),)),
                span_ms=_sweep_measurement(row.get("effective_tpot_ms") or row.get("decode_step_ms")),
                throughput_tokens_s=_sweep_measurement(row.get("sustainable_tps")), fits_memory=True,
            )
            for row in _sweep_records(report["pareto_frontier"]) if row.get("feasible", False)
        )
    frontier = []
    best_tps = -1.0
    for point in sorted(ranked, key=_topology_key):
        if point.throughput_tokens_s > best_tps:
            frontier.append(point)
            best_tps = point.throughput_tokens_s
    return TopologySweepResult(evaluated_count=evaluated, frontier=tuple(frontier))


def export_structure(
    case: CaseInput,
    request: StructureRequest,
    /,
) -> StructureExport:
    """Export the typed mindie-sim.canonical-structure/1 view of a compiled step.

    ``public.structure.export_structure`` renders the same compilation as the
    mindie-model-structure/1 wire dictionary for profiler consumers.
    """
    from .structure import _compile_structure_step

    logical, plan = _compile_structure_step(_to_case(case), request.step)
    return project_origin_structure(logical, plan, request)


def evaluate_origin(case: CaseInput, /, **kwargs: Unpack[_OriginOptions]) -> OriginReceipt:
    """Evaluate and finalize the reporting receipt for one step."""
    from mindie_agent.sim.public.origin import prepare_origin_reports
    from mindie_agent.sim.public.reporting import evaluate_origin as _evaluate_origin

    _reject_diagnostic(case, kwargs.get("admission_mode"), kwargs.get("step_eval"), kwargs.get("comparison_baseline"))
    return prepare_origin_reports(_evaluate_origin(case, **kwargs))


def build_export_bundle(case: CaseInput | OriginReceipt | ExportBundle, /, **kwargs: Unpack[_OriginOptions]) -> ExportBundle:
    """Evaluate via ``PredictionSpine`` and project a pure read-only ``ExportBundle``."""
    from mindie_agent.sim.public.reporting import build_export_bundle as _build_bundle
    from mindie_agent.sim.schema.report import ExportBundle, OriginReceipt
    bundle = case.bundle if isinstance(case, OriginReceipt) else case
    _reject_diagnostic(bundle.effective_config if isinstance(bundle, ExportBundle) else bundle,
                       kwargs.get("admission_mode"), kwargs.get("step_eval"), kwargs.get("comparison_baseline"))
    return _build_bundle(case, **kwargs)


def build_operator_matrix(spec: MatrixSpec, /, **kwargs: Unpack[_MatrixOptions]) -> OperatorMatrixManifest:
    """Evaluate a multi-model operator matrix via the unified single spine."""
    from mindie_agent.sim.public.reporting import build_operator_matrix as _build_matrix
    return _build_matrix(spec, **kwargs)


def export_operator_matrix(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest | MatrixExportProjection, out_dir: str | Path,
    /, **kwargs: Unpack[_MatrixExportOptions],
) -> MatrixExportReceipt:
    """Export the outward pure-English multi-file operator matrix package."""
    from mindie_agent.sim.public.reporting import export_operator_matrix as _export_matrix
    return _export_matrix(spec_or_manifest, out_dir, **kwargs)


def build_bench_plan(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest, /, **kwargs: Unpack[_BenchPlanOptions],
) -> BenchPlanV2:
    """Compile a deduplicated, SHA-256-sealed ``mindie-bench-plan/2`` plan."""
    from mindie_agent.sim.public.reporting import build_bench_plan as _build_plan
    return _build_plan(spec_or_manifest, **kwargs)


def export_msprof_trace(
    source: ExportBundle | OriginReceipt | TraceProjection, output_path: str | Path, /,
    **kwargs: Unpack[_TraceOptions],
) -> TraceExportSummary:
    """Evaluate (if given a Case) and stream a 1:1 ``msprof`` ``trace_view.json``."""
    from mindie_agent.sim.public.reporting import export_msprof_trace as _export_trace
    return _export_trace(source, output_path, **kwargs)


def export_comparison_xlsx(
    before_bundle: ExportBundle | OriginReceipt | XlsxProjection, output_path: str | Path, /,
    **kwargs: Unpack[_ComparisonOptions],
) -> XlsxExportSummary:
    """Evaluate (if given Case input(s)) and render a 4-sheet comparison ``.xlsx`` workbook."""
    from mindie_agent.sim.public.reporting import export_comparison_xlsx as _export_xlsx
    return _export_xlsx(before_bundle, output_path, **kwargs)


def export_html_report(source: OriginReceipt | ExportBundle, output_path: str | Path, /) -> Path:
    """Write the offline HTML view of an evaluated step."""
    from mindie_agent.sim.export.html_report import export_html_report as _export_html
    from mindie_agent.sim.schema.report import OriginReceipt

    return _export_html(source.bundle if isinstance(source, OriginReceipt) else source, output_path)


__all__ = [
    "BoundScope", "DualTrackBoundSummary", "EngineeringAttributionRecord",
    "PhysicalFeasibilityVerdict", "ResolvedLayerGeometry", "SimulatorVsModelerHeadroom",
    "build_bench_plan", "build_export_bundle", "build_operator_matrix",
    "compare_simulator_vs_modeler_headroom", "compose_case",
    "evaluate_service", "evaluate_modeling", "compare_modeling", "evaluate_step", "evaluate_three_tiers",
    "evaluate_origin", "export_comparison_xlsx", "export_html_report",
    "export_msprof_trace", "export_operator_matrix", "export_structure",
    "model_target_ceiling", "prepare_static_gamma_trial", "project_expected_step_plan",
    "project_observed_capture_pair", "project_observed_step_bundle", "reconcile_four_layer",
    "resolve_layer_geometry", "solve_deployment", "solve_optimal_deployment",
    "solve_sla", "sweep_topology",
]
