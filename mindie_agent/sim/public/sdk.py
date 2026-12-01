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

Caller mappings are snapshotted. A stand-alone curated checkpoint defaults to
an A5 target, while an explicit target always reaches the canonical composer.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindie_agent.sim.compose import compose_case as _compose_case_dict
from mindie_agent.sim.compose.runtime import resolve_step_contracts as _resolve_step_contracts
from mindie_agent.sim.optimization.dual_bound import certify_global_pre_lowering_bound
from mindie_agent.sim.optimization.ladder import DEFAULT_LADDER_TRIALS
from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
from mindie_agent.sim.prediction.spine import default_spine
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.defaults import MODE_MODELING
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.scenario import (
    BoundScope,
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
    PhysicalFeasibilityVerdict,
    ResolvedLayerGeometry,
    missing_scenario_error,
    resolve_layer_geometry,
)
from mindie_agent.sim.schema.step import (
    CaseInput,
    HardwareInput,
    LoweringRequest,
    ModelInput,
    ReplayOptions,
    ServiceEvaluation,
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
)

_DEFAULT_REPLAY = ReplayOptions()

if TYPE_CHECKING:
    from mindie_agent.sim.schema.report import ExportBundle, OriginReceipt


def _to_case(case: CaseInput) -> Case:
    if isinstance(case, Case):
        return case
    return parse_case(deepcopy(dict(case)))


def _composition_hardware(model: ModelInput, hardware: HardwareInput | None) -> HardwareInput:
    if hardware is not None:
        return deepcopy(dict(hardware)) if isinstance(hardware, Mapping) else hardware
    if isinstance(model, str) and "/" in model:
        from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

        if lookup_curated_checkpoint(model) is not None:
            return "a5"
    return "a3"


def compose_case(
    model: ModelInput,
    hardware: HardwareInput | None = None,
    *,
    options: Mapping[str, object] | None = None,
) -> Case:
    """Synthesize and parse a complete immutable ``Case``."""
    model_arg: Any = str(model) if isinstance(model, Path) else (
        deepcopy(dict(model)) if isinstance(model, Mapping) else model
    )
    hw_arg = _composition_hardware(model_arg, hardware)
    kwargs = (
        {key: deepcopy(val) for key, val in options.items()}
        if options is not None else {}
    )
    try:
        raw = _compose_case_dict(model=model_arg, hardware=hw_arg, **kwargs)
    except TypeError as exc:
        if "unexpected keyword argument" in str(exc):
            raise ModelingError(f"compose_case_unknown_options:{exc}") from exc
        raise
    return parse_case(raw)


def evaluate_step(
    case: CaseInput,
    request: StepRequest,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: Any = None,
    streams: tuple[StreamPlan, ...] = (),
) -> StepEvaluation:
    """Lower and evaluate one fixed step on ``runtime.Engine``."""
    spine = default_spine()
    parsed = _to_case(case)
    sc, qp, lp = _resolve_step_contracts(parsed, request)
    prepared = spine.lower(
        parsed, LoweringRequest(step=request),
        scenario_contract=sc, runtime_quant_plan=qp, stack_lowering_plan=lp, streams=streams,
    )
    return spine.run_step(
        prepared, replay, primitives=primitives, primitive_table=primitive_table, scenario_contract=sc,
    )


def evaluate_three_tiers(
    case: CaseInput,
    request: StepRequest,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: Any = None,
) -> ThreeTierEvaluation:
    """Evaluate ``unmerge``, ``mainline``, and constructive ``should_achieve`` on ``runtime.Engine``."""
    report = optimize_ladder(
        case, request, replay=replay, primitives=primitives, primitive_table=primitive_table,
    )
    unmerge, mainline, should = report.unmerge_eval, report.mainline_eval, report.dsl_eval
    return ThreeTierEvaluation(
        unmerge=unmerge, mainline=mainline, should_achieve=should,
        certified_lower_bound_ms=report.ladder.l_star_lean_ns / 1_000_000,
        aligned_table=aligned_table_for(mainline, tier_spans=(
            ("unmerge", unmerge.span_ms), ("mainline", mainline.span_ms),
            ("should_achieve", should.span_ms),
        )),
    )


def optimize_ladder(
    case: CaseInput,
    request: StepRequest,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: Any = None,
    stack_id: str | None = None,
    max_trials: int = DEFAULT_LADDER_TRIALS,
    allow_unbound_formula: bool = False,
) -> Any:
    """Solve the certified 5-level primal-dual performance ladder for one step."""
    from mindie_agent.sim.optimization.ladder import solve_five_level_ladder

    return solve_five_level_ladder(
        _to_case(case), request, replay=replay, primitives=primitives,
        primitive_table=primitive_table, stack_id=stack_id, max_trials=max_trials,
        allow_unbound_formula=allow_unbound_formula,
    )


def evaluate_service(
    case: CaseInput,
    /,
    *,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: PrimitiveStore | None = None,
    primitive_table: Any = None,
) -> ServiceEvaluation:
    """Evaluate a complete serving workload through ``PredictionSpine``."""
    parsed = _to_case(case)
    if dict(parsed.runtime.metadata).get("scenario_declared") is False:
        raise missing_scenario_error(("prompt_tokens", "output_tokens"))
    return default_spine().run_service(
        parsed, replay, primitives=primitives, primitive_table=primitive_table
    )


def solve_sla(case: CaseInput, request: SlaRequest, /) -> SlaEvaluation:
    """Solve SLA-constrained concurrency sizing."""
    return default_spine().solve_sla(_to_case(case), request)


def solve_optimal_deployment(
    model: ModelInput,
    hardware: HardwareInput = "a3",
    **kwargs: Any,
) -> dict[str, Any]:
    """Jointly optimize PD Disaggregated vs Colocated + MTP under Domain 1/2/3."""
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment as _solve_optimal

    model_arg: Any = str(model) if isinstance(model, Path) else (
        deepcopy(dict(model)) if isinstance(model, Mapping) else model
    )
    hw_arg: Any = (
        deepcopy(dict(hardware)) if isinstance(hardware, Mapping) else hardware
    )
    return _solve_optimal(model_arg, hw_arg, **kwargs)


def solve_deployment(
    model: ModelInput,
    hardware: HardwareInput = "a3",
    **kwargs: Any,
) -> dict[str, Any]:
    """One-shot agent entrypoint: capacity ledger, PD/colocated optimum, 4-track waterfall, roofline."""
    from mindie_agent.sim.public.reporting import solve_deployment as _solve_deployment

    model_arg: Any = str(model) if isinstance(model, Path) else (
        deepcopy(dict(model)) if isinstance(model, Mapping) else model
    )
    hw_arg: Any = (
        deepcopy(dict(hardware)) if isinstance(hardware, Mapping) else hardware
    )
    return _solve_deployment(model_arg, hw_arg, **kwargs)


def model_target_ceiling(
    model: ModelInput,
    hardware: HardwareInput = "a5",
    **kwargs: Any,
) -> dict[str, Any]:
    """First-class Modeling Mode entrypoint solving Before vs After Iso-SLA ceiling."""
    result = solve_deployment(model, hardware, **{**kwargs, "mode": MODE_MODELING})
    result["analysis_mode"] = MODE_MODELING
    result["allow_unbound_formula"] = True
    return result


def sweep_topology(
    case: CaseInput,
    request: SweepRequest,
    /,
    *,
    decode_case: CaseInput | None = None,
) -> TopologySweepResult:
    """Sweep parallel topologies or P/D disaggregation ratios."""
    parsed = _to_case(case)
    if request.mode == "auto":
        from mindie_agent.sim.sweep.pd import solve_optimal_deployment as _solve_optimal

        total_dies = (
            int(request.device_counts[0])
            if request.device_counts else len(parsed.machine.dies)
        )
        prompt = int(request.sla.step.context or request.sla.step.tokens)
        output = int(request.sla.output_budget)
        ttft = parsed.slo.ttft_ms
        tpot = float(request.sla.latency_ms)
        case_role = str(dict(parsed.runtime.metadata).get("deployment_role") or "").strip().lower()
        explicit_dep = (
            "pd_disaggregated" if decode_case is not None
            else (case_role if case_role in {"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"} else "colocated")
        )
        solved = _solve_optimal(
            parsed.model.to_dict(),
            parsed.machine.to_dict(),
            num_devices=total_dies,
            prompt_tokens=prompt,
            output_tokens=output,
            ttft_sla_ms=(None if explicit_dep == "pd_decode" else ttft),
            tpot_sla_ms=(None if explicit_dep == "pd_prefill" else tpot),
            deployment_mode=explicit_dep,
            allow_unconstrained_ttft=(ttft is None),
        )
        frontier: list[TopologyPoint] = []
        for row in solved.get("pareto_frontier", ()):
            par = row.get("prefill_parallel") or row.get("parallel") or {}
            d_par = row.get("decode_parallel") or {}
            frontier.append(TopologyPoint(
                device_count=int(row.get("used_dies", total_dies)),
                parallel=tuple((str(k), int(v)) for k, v in sorted(par.items()) if isinstance(v, int)),
                decode_parallel=tuple((str(k), int(v)) for k, v in sorted(d_par.items()) if isinstance(v, int)),
                span_ms=float(row.get("effective_tpot_ms", 0.0) or 0.0),
                throughput_tokens_s=float(row.get("sustainable_tps", 0.0) or 0.0),
                fits_memory=bool(row.get("feasible", False)),
            ))
        return TopologySweepResult(
            evaluated_count=len(solved.get("candidates", ())),
            frontier=tuple(frontier),
        )
    parsed_decode = _to_case(decode_case) if decode_case is not None else None
    if request.mode == "pd":
        return _sweep_pd(parsed, request, decode_case=parsed_decode)

    from mindie_agent.sim.sweep import sweep_topologies_iter
    from mindie_agent.sim.sweep.engine import compute_pareto_frontier

    rows = list(sweep_topologies_iter(
        parsed, num_devices_grid=request.device_counts or None,
        sla_ms=request.sla.latency_ms, context=request.sla.step.context,
        tokens_per_seq=request.sla.step.tokens, output_budget=request.sla.output_budget,
        max_sequences_per_dp=request.sla.max_sequences_per_dp,
        phase=request.sla.step.phase, scope=request.sla.step.scope,
    ))
    frontier = compute_pareto_frontier(rows)
    return TopologySweepResult(evaluated_count=len(rows), frontier=tuple(
        TopologyPoint(
            device_count=row["num_devices"],
            parallel=tuple(sorted((key, int(value)) for key, value in row["parallel"].items())),
            decode_parallel=None,
            span_ms=float(row.get("step_ms_feasible") or row.get("step_ms_at_b1") or 0),
            throughput_tokens_s=float(row.get("tps_feasible") or 0), fits_memory=True,
        )
        for row in frontier
    ))


def _sweep_pd(case: Case, request: SweepRequest, *, decode_case: Case | None) -> TopologySweepResult:
    from mindie_agent.sim.sweep import sweep_pd_disaggregation_ratios

    budgets = request.device_counts or (max(len(case.machine.dies), 16),)
    evaluated = 0
    ranked = []
    for budget in budgets:
        report = sweep_pd_disaggregation_ratios(
            case, decode_case or case, total_dies=budget,
            prompt_tokens=max(1, request.sla.step.context or request.sla.step.tokens),
            output_tokens=max(1, request.sla.output_budget), tpot_sla_ms=request.sla.latency_ms,
            max_sequences_per_dp=request.sla.max_sequences_per_dp,
        )
        evaluated += len(report["candidates"])
        ranked.extend(
            TopologyPoint(
                device_count=int(row.get("used_dies") or budget),
                parallel=(("prefill_dies", int(row["prefill_dies"])),),
                decode_parallel=(("decode_dies", int(row["decode_dies"])),),
                span_ms=float(row.get("effective_tpot_ms") or row.get("decode_step_ms") or 0),
                throughput_tokens_s=float(row.get("sustainable_tps") or 0), fits_memory=True,
            )
            for row in report["pareto_frontier"] if row.get("feasible", True)
        )
    frontier = []
    best_tps = -1.0
    for point in sorted(ranked, key=lambda row: (row.device_count, -row.throughput_tokens_s, row.span_ms)):
        if point.throughput_tokens_s > best_tps:
            frontier.append(point)
            best_tps = point.throughput_tokens_s
    return TopologySweepResult(evaluated_count=evaluated, frontier=tuple(frontier))


def export_structure(
    case: CaseInput,
    request: StructureRequest,
    /,
) -> StructureExport:
    """Export canonical hashed structure sealed by ``graph_id`` without timing replay."""
    spine = default_spine()
    parsed = _to_case(case)
    sc, qp, lp = _resolve_step_contracts(parsed, request.step)
    prepared = spine.lower(
        parsed, LoweringRequest(step=request.step),
        scenario_contract=sc, runtime_quant_plan=qp, stack_lowering_plan=lp,
    )
    return spine.project_structure(prepared, request)


def evaluate_origin(case: CaseInput, /, **kwargs: Any) -> OriginReceipt:
    """Evaluate and finalize the reporting receipt for one step."""
    from mindie_agent.sim.public.origin import prepare_origin_reports
    from mindie_agent.sim.public.reporting import evaluate_origin as _evaluate_origin

    return prepare_origin_reports(_evaluate_origin(case, **kwargs))


def build_export_bundle(case: CaseInput | OriginReceipt, /, **kwargs: Any) -> ExportBundle:
    """Evaluate via ``PredictionSpine`` and project a pure read-only ``ExportBundle``."""
    from mindie_agent.sim.public.reporting import build_export_bundle as _build_bundle
    return _build_bundle(case, **kwargs)


def build_operator_matrix(spec: Any, /, **kwargs: Any) -> Any:
    """Evaluate a multi-model operator matrix via the unified single spine."""
    from mindie_agent.sim.public.reporting import build_operator_matrix as _build_matrix
    return _build_matrix(spec, **kwargs)


def export_operator_matrix(spec_or_manifest: Any, out_dir: str | Path, /, **kwargs: Any) -> Any:
    """Export the outward pure-English multi-file operator matrix package."""
    from mindie_agent.sim.public.reporting import export_operator_matrix as _export_matrix
    return _export_matrix(spec_or_manifest, out_dir, **kwargs)


def build_bench_plan(spec_or_manifest: Any, /, **kwargs: Any) -> Any:
    """Compile a deduplicated, SHA-256-sealed ``mindie-bench-plan/2`` plan."""
    from mindie_agent.sim.public.reporting import build_bench_plan as _build_plan
    return _build_plan(spec_or_manifest, **kwargs)


def export_msprof_trace(source: Any, output_path: str | Path, /, **kwargs: Any) -> Any:
    """Evaluate (if given a Case) and stream a 1:1 ``msprof`` ``trace_view.json``."""
    from mindie_agent.sim.public.reporting import export_msprof_trace as _export_trace
    return _export_trace(source, output_path, **kwargs)


def export_comparison_xlsx(before_bundle: Any, output_path: str | Path, /, **kwargs: Any) -> Any:
    """Evaluate (if given Case input(s)) and render a 4-sheet comparison ``.xlsx`` workbook."""
    from mindie_agent.sim.public.reporting import export_comparison_xlsx as _export_xlsx
    return _export_xlsx(before_bundle, output_path, **kwargs)


def export_html_report(source: OriginReceipt | ExportBundle, output_path: str | Path, /) -> Path:
    """Write the offline HTML view of an evaluated step."""
    from mindie_agent.sim.export.html_report import export_html_report as _export_html
    from mindie_agent.sim.schema.report import OriginReceipt

    return _export_html(source.bundle if isinstance(source, OriginReceipt) else source, output_path)


def reconcile_campaign(campaign: Any, /, **kwargs: Any) -> dict[str, Any]:
    """Fail-closed reconciliation of a ``mindie-bench-campaign/1`` manifest."""
    from mindie_agent.sim.observations.campaign_reconcile import reconcile_campaign as _reconcile
    return _reconcile(campaign, **kwargs)


__all__ = [
    "BoundScope",
    "DualTrackBoundSummary",
    "EngineeringAttributionRecord",
    "PhysicalFeasibilityVerdict",
    "ResolvedLayerGeometry",
    "build_bench_plan",
    "build_export_bundle",
    "build_operator_matrix",
    "certify_global_pre_lowering_bound",
    "compose_case",
    "evaluate_service",
    "evaluate_step",
    "evaluate_three_tiers",
    "evaluate_origin",
    "export_comparison_xlsx",
    "export_html_report",
    "export_msprof_trace",
    "export_operator_matrix",
    "export_structure",
    "model_target_ceiling",
    "optimize_ladder",
    "reconcile_campaign",
    "resolve_layer_geometry",
    "solve_deployment",
    "solve_optimal_deployment",
    "solve_sla",
    "sweep_topology",
]
