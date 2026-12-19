# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Command executors for the 9 canonical ``mindie sim`` CLI subcommands.

[Role] Execute ``explain``, ``predict``, ``compare``, ``reconcile``, ``sweep``,
  ``catalog``, ``calibrate``, ``ceiling`` and ``formula-score`` above clean-sheet ``sim.*``.
[Invariants] Zero legacy ``sim/compose``, ``sim/public``, ``sim/stacks``, or
  ``sim/schema/{case,scenario,stack}`` imports; every command returns an
  immutable ``CliCommandOutput`` carrying structured JSON and rendered text.
[Timeouts & Locks] Bounded CPU-only execution; ``sweep`` honors ``--budget-s``.
[Side-Effect Policy] Read-only except when ``calibrate --fit --out`` seals a
  bundle or caller writes ``--out``.
"""
from __future__ import annotations

import itertools
import sys
import time
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Final, Self, TextIO

from mindie_agent.contracts.ascend_identity import (
    HARDWARE_TOPOLOGY_ALIASES,
    ascend_sku_aliases,
)
from mindie_agent.contracts.calibration_custody import verify_calibration_bundle
from mindie_agent.contracts.ir.spine import Mode, Phase
from mindie_agent.core import dfx_progress
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.sim.agent import (
    CalibrationBadge,
    ServicePhaseResult,
    ServicePrediction,
    StepPrediction,
    SweepPoint,
    SweepResult,
    compare,
    explain,
    reconcile,
)
from mindie_agent.sim.agent.api import (
    predict_comparison_baseline,
    predict_service_summary,
    predict_step_summary,
)
from mindie_agent.sim.backends.ascend import profile as ascend_profile
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.backends.ascend import resolve_ascend_sku
from mindie_agent.sim.calibration.primitive_fitter import (
    decode_fit_capture,
    fit_primitives,
    seal_calibration_bundle,
)
from mindie_agent.sim.explain import RenderFormat
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.model_catalog import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
    CATALOG,
    MODEL_ALIASES,
    load_model,
)
from mindie_agent.sim.primitives import load_primitives
from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime
from mindie_agent.sim.resolve.contracts import AscendProfileFields
from mindie_agent.sim.resolve.modes import CellStatus
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_object,
    wire_mapping,
)
from mindie_agent.sim.spec import SimulationSpec, StepWorkloadRequest
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.override_codec import apply_spec_overrides, parse_graph_mode
from mindie_agent.sim.spec.overrides import resolve_or
from mindie_agent.sim.spec.validation import CANONICAL_QUANT_PRESETS
from mindie_agent.sim.sweep.engine import c11_backend_active
from mindie_agent.sim.sweep.mapreduce import (
    BoundedMapPool,
    MapResult,
    resolve_parallel_workers,
)

from .inputs import (
    build_spec_and_receipt,
    build_step_request,
    expected_kernels_from_prediction,
    load_cli_json,
    load_trace_kernels,
    parse_csv_tokens,
    parse_int_grid,
    parse_interventions,
    parse_override_grids,
)
from .parser import OutputFormat, SimCliArgs, SimCommand, SweepMode, SweepRank
from .render import (
    PlainJsonObject,
    format_json_document,
    render_comparison,
    render_explain_output,
    render_service_prediction,
    render_step_prediction,
    render_sweep_result,
)

_BYTES_PER_GIB: Final[float] = float(1024 ** 3)
_CATALOG_PREVIEW_LIMIT: Final[int] = 12


@dataclass(frozen=True, slots=True)
class CliCommandOutput:
    """Immutable result of one ``mindie sim`` command invocation."""

    command: str
    payload: PlainJsonObject
    rendered: str
    exit_code: int = 0
    domain_error_code: str | None = None


def _render_fmt(args: SimCliArgs) -> RenderFormat:
    if args.output_format == OutputFormat.MARKDOWN:
        return "md"
    if args.output_format == OutputFormat.JSON:
        return "json"
    return "text"


def run_explain(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim explain`` with optional ``--against-trace`` diff."""
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    fmt = _render_fmt(args)
    if args.max_trials <= 0:
        raise invalid_value_error(
            "max_trials",
            args.max_trials,
            reason="max_trials must be positive.",
            suggested_fix="Provide a positive integer for --max-trials (e.g. --max-trials 16).",
            code="SIM_CLI_INVALID_MAX_TRIALS",
        )
    try:
        resolve_parallel_workers(args.jobs, task_count=max(1, args.max_trials))
    except ModelingError as exc:
        raise invalid_value_error(
            "jobs",
            args.jobs,
            reason=str(exc),
            suggested_fix="Pass 'auto' or a positive integer for --jobs (e.g. --jobs 8).",
            code="SIM_CLI_INVALID_JOBS",
        ) from exc
    report = explain(
        spec,
        request=request,
        spec_field=args.spec_field,
        kernel_id=args.kernel_id,
        bottleneck=args.bottleneck,
        fmt=fmt,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
        include_opportunities=args.opportunities,
        max_opportunity_trials=args.max_trials,
        jobs=args.jobs,
    )
    reconcile_summary = None
    if args.against_trace is not None:
        observed = load_trace_kernels(args.against_trace)
        expected = expected_kernels_from_prediction(report.prediction)
        reconcile_summary = reconcile(
            report.prediction,
            expected,
            observed,
            explain_map=report.explain_map,
            fmt=fmt,
        )
    payload, rendered = render_explain_output(
        report,
        fmt=fmt,
        receipt=receipt,
        reconcile_summary=reconcile_summary,
        include_opportunities=args.opportunities,
    )
    return CliCommandOutput(command="explain", payload=payload, rendered=rendered)


def run_predict(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim predict`` in ``--step`` (default) or ``--service`` mode."""
    spec, receipt = build_spec_and_receipt(args)
    fmt = _render_fmt(args)
    if args.service:
        svc_pred = predict_service_summary(spec, kv_pool_num_blocks=args.kv_pool_num_blocks)
        payload, rendered = render_service_prediction(svc_pred, fmt=fmt, receipt=receipt)
        return CliCommandOutput(command="predict", payload=payload, rendered=rendered)
    request = build_step_request(args, spec)
    step_pred = predict_step_summary(
        spec,
        request=request,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    payload, rendered = render_step_prediction(step_pred, fmt=fmt, receipt=receipt)
    return CliCommandOutput(command="predict", payload=payload, rendered=rendered)


def run_compare(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim compare`` with controlled counterfactual arms."""
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    interventions = parse_interventions(args)
    fmt = _render_fmt(args)
    baseline = predict_comparison_baseline(
        spec,
        request=request,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    comparison = compare(
        baseline,
        target_reduction_pct=args.target_reduction_pct,
        interventions=interventions,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    payload, rendered = render_comparison(baseline, comparison, fmt=fmt, receipt=receipt)
    return CliCommandOutput(command="compare", payload=payload, rendered=rendered)


def run_reconcile(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim reconcile`` against an observed trace or profiler capture."""
    fmt = _render_fmt(args)
    if args.capture is not None and args.kernel_csv is not None and args.case is not None:
        runtime = require_reconciliation_runtime()
        report_obj = plain_json_object(runtime.reconcile_case_from_cli_args(args))
        rendered = format_json_document(report_obj)
        return CliCommandOutput(command="reconcile", payload=report_obj, rendered=rendered)
    if args.trace is None:
        raise invalid_value_error(
            "trace",
            None,
            reason="Reconcile requires --trace <kernel_details.csv|trace.json> (or --case + --capture + --kernel-csv).",
            suggested_fix="Pass --trace <kernel_details.csv> alongside --from-script or --model/--hardware.",
            code="SIM_CLI_MISSING_TRACE",
        )
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    report = explain(
        spec,
        request=request,
        fmt=fmt,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    observed = load_trace_kernels(args.trace)
    expected = expected_kernels_from_prediction(report.prediction)
    summary = reconcile(
        report.prediction,
        expected,
        observed,
        explain_map=report.explain_map,
        fmt=fmt,
    )
    payload, rendered = render_explain_output(
        report,
        fmt=fmt,
        receipt=receipt,
        reconcile_summary=summary,
    )
    payload["schema"] = "mindie-sim.reconcile/2"
    payload["matched"] = summary.matched
    if fmt == OutputFormat.JSON.value:
        rendered = format_json_document(payload)
    return CliCommandOutput(command="reconcile", payload=payload, rendered=rendered)


def _build_sweep_candidates(
    args: SimCliArgs, base_spec: SimulationSpec,
) -> list[tuple[str, SimulationSpec]]:
    tps: tuple[int | None, ...] = parse_int_grid(args.tp_grid, "tp_grid") or (None,)
    dps: tuple[int | None, ...] = parse_int_grid(args.dp_grid, "dp_grid") or (None,)
    eps: tuple[int | None, ...] = parse_int_grid(args.ep_grid, "ep_grid") or (None,)
    pps: tuple[int | None, ...] = parse_int_grid(args.pp_grid, "pp_grid") or (None,)
    batches: tuple[int | None, ...] = parse_int_grid(args.batch_grid, "batch_grid") or (None,)
    quants: tuple[str | None, ...] = parse_csv_tokens(args.quant_grid) or (None,)
    captures: tuple[str | None, ...] = parse_csv_tokens(args.graph_capture_grid) or (None,)
    override_axes = parse_override_grids(args.override_grids)
    override_combos: tuple[tuple[tuple[str, PlainJsonValue], ...], ...] = (
        tuple(
            tuple((axis_key, val) for (axis_key, _vals), val in zip(override_axes, combo, strict=True))
            for combo in itertools.product(*(vals for _key, vals in override_axes))
        )
        if override_axes
        else ((),)
    )

    candidates: list[tuple[str, SimulationSpec]] = []
    for tp, dp, ep, pp, bs, quant, cap, ov_pairs in itertools.product(
        tps, dps, eps, pps, batches, quants, captures, override_combos,
    ):
        spec = base_spec
        parts: list[str] = []
        if tp is not None:
            spec = spec.with_parallel(tp=tp)
            parts.append(f"tp={tp}")
        if dp is not None:
            spec = spec.with_parallel(dp=dp)
            parts.append(f"dp={dp}")
        if ep is not None:
            spec = spec.with_parallel(ep=ep)
            parts.append(f"ep={ep}")
        if pp is not None:
            spec = spec.with_parallel(pp=pp)
            parts.append(f"pp={pp}")
        if bs is not None:
            spec = spec.with_workload(concurrency=bs)
            parts.append(f"bs={bs}")
        if quant is not None:
            spec = spec.with_opt(quant=quant)
            parts.append(f"quant={quant}")
        if cap is not None:
            spec = spec.with_opt(
                graph_capture=parse_graph_mode(cap, "graph_capture_grid")
            )
            parts.append(f"cap={cap}")
        if ov_pairs:
            spec = apply_spec_overrides(spec, dict(ov_pairs), [])
            for ov_key, ov_val in ov_pairs:
                parts.append(f"{ov_key}={ov_val}")
        eff_tp = resolve_or(spec.parallel.tp, 1)
        eff_dp = resolve_or(spec.parallel.dp, 1)
        eff_pp = resolve_or(spec.parallel.pp, 1)
        eff_pcp = resolve_or(spec.parallel.pcp, 1)
        needed = max(1, eff_tp * eff_dp * eff_pp * eff_pcp)
        if needed != spec.hardware.num_devices:
            spec = spec.with_hardware(num_devices=needed)
        label = ",".join(parts) if parts else "baseline"
        candidates.append((label, spec))
    return candidates


class _PointStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    INFEASIBLE_MEMORY = "infeasible_memory"


@dataclass(frozen=True, slots=True)
class _SweepTask:
    label: str
    spec: SimulationSpec
    mode: SweepMode
    request: StepWorkloadRequest | None
    kv_pool_num_blocks: int | None

    @property
    def step_count(self) -> int:
        if self.mode is SweepMode.STEP:
            return 1
        role = resolve_or(self.spec.workload.role, Mode.COLOCATED.value)
        return 1 if role in (Mode.PREFILL, Mode.DECODE) else 2


@dataclass(frozen=True, slots=True)
class _SweepEstimate:
    eta_s: float
    budget_s: float | None

    @property
    def exceeds_budget(self) -> bool:
        return self.budget_s is not None and self.eta_s > self.budget_s

    @classmethod
    def preflight(
        cls, args: SimCliArgs, tasks: list[_SweepTask], *, workers: int, c11_active: bool,
    ) -> Self:
        from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission

        # The advisor models one step. A service prediction evaluates prefill and decode
        # once each, except for deployments restricted to a single phase.
        steps = sum(task.step_count for task in tasks)
        admission = evaluate_preflight_admission(
            SimCommand.SWEEP, candidate_count=steps, safe_workers=workers, c11_active=c11_active,
            allow_slow_local=args.allow_slow_local, budget_s=args.budget_s,
        )
        return cls(admission.estimated_local_eta_s, args.budget_s)


class _SweepProgress(dfx_progress.SimHeartbeatEmitter):
    """Publish preflight immediately, then replace the estimate with measured progress."""

    def __init__(
        self, estimate: _SweepEstimate, *, total: int, workers: int, c11_active: bool, as_json: bool,
        stdout_only: bool = False,
    ) -> None:
        super().__init__(SimCommand.SWEEP, total=total, active_workers=workers, c11_active=c11_active)
        if stdout_only:
            # Keep the heartbeat on stderr without opening files under MINDIE_DFX_DIR.
            self.directory = None
        self._estimate = estimate
        stderr: TextIO = sys.stderr
        self._human = not as_json and stderr.isatty()

    def __enter__(self) -> Self:
        super().__enter__()
        if self._emit_stderr:
            with self._lock:
                self._tick()
        return self

    def update(self, completed: int, total: int, active_workers: int) -> None:
        prior = self._status.items_done
        super().update(completed, total, active_workers)
        if completed <= prior:
            return
        # Fast sweeps can finish between timer ticks. Record the exact progress
        # of each completed point and always publish the terminal heartbeat.
        with self._lock:
            if self._events is not None:
                self._publish("item_done")
            if self._emit_stderr and completed == total:
                self._tick()

    def _tick(self) -> None:
        current = self._status
        elapsed = time.monotonic() - self._monotonic_start
        eta = self._estimate.eta_s
        if current.items_done and current.items_total:
            eta = max(0.0, elapsed * (current.items_total / current.items_done - 1))
        snapshot = replace(
            current, elapsed_s=elapsed, eta_s=eta, rss_mb=dfx_progress._current_rss_mb(),
            last_heartbeat_ts=max(time.time(), current.last_heartbeat_ts), heartbeat_seq=current.heartbeat_seq + 1,
        )
        self._status = snapshot
        if self._human:
            budget = self._estimate.budget_s
            note = "" if budget is None else f" | budget {budget:g}s"
            if budget is not None and elapsed + eta > budget:
                note += " (partial results likely)"
            print(
                f"Sweep {snapshot.items_done}/{snapshot.items_total} | {snapshot.active_workers} workers"
                f" | {elapsed:.1f}s elapsed | ETA {eta:.1f}s{note}", file=sys.stderr, flush=True,
            )
        else:
            dfx_progress.emit_sim_heartbeat(snapshot)
        self._publish()
        if self._events is not None:
            self._event("heartbeat", heartbeat_seq=snapshot.heartbeat_seq, **dfx_progress._sim_heartbeat_payload(snapshot))


def _eval_sweep_task(task: _SweepTask) -> SweepPoint:
    try:
        if task.mode is SweepMode.SERVICE:
            pred: StepPrediction | ServicePrediction = predict_service_summary(
                task.spec, kv_pool_num_blocks=task.kv_pool_num_blocks,
            )
        else:
            pred = predict_step_summary(
                task.spec,
                request=task.request,
                kv_pool_num_blocks=task.kv_pool_num_blocks,
            )
    except (ModelingError, ValueError, RuntimeError, LookupError, ArithmeticError) as exc:
        return SweepPoint(task.label, "", _PointStatus.FAILED.value, None, str(exc))
    return _completed_point(task.label, pred)


def _completed_point(label: str, pred: StepPrediction | ServicePrediction) -> SweepPoint:
    fits = pred.memory.fits_hbm
    if isinstance(pred, ServicePrediction):
        fits = fits and all(step is None or step.memory.fits_hbm for step in (pred.prefill_step, pred.decode_step))
        pred = replace(pred, prefill_step=None, decode_step=None)
    if not fits:
        return SweepPoint(label, pred.spec_digest, _PointStatus.INFEASIBLE_MEMORY.value, pred, "hbm_capacity_exceeded")
    return SweepPoint(label, pred.spec_digest, _PointStatus.OK.value, pred)


@dataclass(frozen=True, slots=True)
class _PhaseTask:
    candidate: int
    task: _SweepTask
    phase: Phase


def _eval_phase(item: _PhaseTask) -> ServicePhaseResult | SweepPoint:
    task = item.task
    try:
        return ServicePhaseResult.evaluate(task.spec, item.phase, kv_pool_num_blocks=task.kv_pool_num_blocks)
    except (ModelingError, ValueError, RuntimeError, LookupError, ArithmeticError) as exc:
        return SweepPoint(task.label, "", _PointStatus.FAILED.value, None, str(exc))


def _map_service_phases(
    tasks: list[_SweepTask], pool: BoundedMapPool, deadline: Deadline | None, hb: _SweepProgress, workers: int,
) -> MapResult[SweepPoint]:
    """Share a single pool and deadline. Only complete pairs count towards coverage."""
    work = tuple(_PhaseTask(i, task, phase) for i, task in enumerate(tasks) for phase in Phase)
    pending: dict[int, dict[Phase, ServicePhaseResult | SweepPoint]] = {}
    points: dict[int, SweepPoint] = {}

    def collect(index: int, result: ServicePhaseResult | SweepPoint) -> None:
        item = work[index]
        phases = pending.setdefault(item.candidate, {})
        phases[item.phase] = result
        if len(phases) < len(Phase):
            return
        pre, dec = phases[Phase.PREFILL], phases[Phase.DECODE]
        if isinstance(pre, SweepPoint):
            point = pre
        elif isinstance(dec, SweepPoint):
            point = dec
        else:
            point = _completed_point(item.task.label, pre.with_decode(item.task.spec, dec))
        points[item.candidate] = point
        del pending[item.candidate]
        hb.update(len(points), len(tasks), workers)

    result = pool.map_ordered(
        _eval_phase, work, deadline=deadline, allow_partial_on_deadline=True, on_item_complete=collect,
    )
    return MapResult(
        tuple(points[k] for k in sorted(points)), len(points), len(tasks), result.budget_exceeded,
        result.elapsed_s, result.budget_s,
    )


def _sweep_point_sort_key(point: SweepPoint, rank_by: SweepRank) -> tuple[int, float, str]:
    pred = point.prediction
    if point.status != _PointStatus.OK.value or pred is None:
        return (1, float("inf"), point.label)
    if isinstance(pred, StepPrediction):
        return (0, float(pred.span_ns), point.label)
    if rank_by is SweepRank.TPOT and pred.tpot_ms is not None:
        return (0, pred.tpot_ms, point.label)
    return (0, -pred.throughput_tokens_per_s, point.label)


def _finalize_sweep_points(points: tuple[SweepPoint, ...], rank_by: SweepRank) -> SweepResult:
    table_sha = effective_table_sha = ""
    for pt in points:
        pred = pt.prediction
        if pred is None:
            continue
        if not table_sha:
            table_sha, effective_table_sha = pred.table_sha256, pred.effective_table_sha256
        elif pred.table_sha256 != table_sha or pred.effective_table_sha256 != effective_table_sha:
            raise ModelingError("sweep_primitive_table_mismatch")
    feasible = [pt for pt in points if pt.status == _PointStatus.OK.value]

    def _rank_key(pt: SweepPoint) -> tuple[int, float, str]:
        return _sweep_point_sort_key(pt, rank_by)

    ranked = sorted(feasible, key=_rank_key)
    return SweepResult(points, tuple(pt.label for pt in ranked), table_sha, effective_table_sha)


def run_sweep(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim sweep`` across orthogonal parameter grids with parallel pool and budget support."""
    base_spec, _receipt = build_spec_and_receipt(args)
    candidates = _build_sweep_candidates(args, base_spec)
    fmt = _render_fmt(args)
    rank_by = args.rank_by
    started = time.monotonic()
    budget_s = args.budget_s
    if budget_s is not None and (not isfinite(budget_s) or budget_s <= 0.0):
        raise invalid_value_error(
            "budget_s",
            budget_s,
            reason="budget_s must be positive.",
            suggested_fix="Provide a positive --budget-s value.",
            code="SIM_CLI_INVALID_BUDGET",
        )
    c11_active = c11_backend_active()
    try:
        workers = resolve_parallel_workers(
            args.jobs,
            task_count=len(candidates),
            c11_active=c11_active,
            report_clamp=False,
        )
    except ModelingError as exc:
        raise invalid_value_error(
            "jobs",
            args.jobs,
            reason=str(exc),
            suggested_fix="Pass 'auto' or a positive integer for --jobs (e.g. --jobs 8).",
            code="SIM_CLI_INVALID_JOBS",
        ) from exc

    tasks: list[_SweepTask] = []
    seen_labels: set[str] = set()
    for label, cand in candidates:
        if not label.strip() or label in seen_labels:
            raise ModelingError(f"sweep_ambiguous_label:{label}")
        seen_labels.add(label)
        step_req = None if args.mode is SweepMode.SERVICE else build_step_request(args, cand)
        tasks.append(_SweepTask(label, cand, args.mode, step_req, args.kv_pool_num_blocks))

    estimate = _SweepEstimate.preflight(args, tasks, workers=workers, c11_active=c11_active)
    split_phases = workers > 1 and all(
        task.mode is SweepMode.SERVICE
        and resolve_or(task.spec.workload.role, Mode.COLOCATED.value) == Mode.COLOCATED.value
        for task in tasks
    )
    deadline = Deadline.from_timeout(budget_s) if budget_s is not None else None
    with (
        _SweepProgress(
            estimate, total=len(tasks), workers=workers, c11_active=c11_active, as_json=args.as_json,
            stdout_only=args.stdout_only,
        ) as hb,
        BoundedMapPool(
            granted_workers=workers,
            max_tasks=len(tasks) * (len(Phase) if split_phases else 1),
            deadline=deadline,
            progress_cb=None if split_phases else hb.update,
        ) as pool,
    ):
        if split_phases:
            map_res = _map_service_phases(tasks, pool, deadline, hb, workers)
        else:
            map_res = pool.map_ordered(
                _eval_sweep_task, tasks, deadline=deadline, allow_partial_on_deadline=True,
            )

    sweep_res = _finalize_sweep_points(map_res.items, rank_by)
    elapsed_s = max(time.monotonic() - started, 0.0)
    budget_exceeded = map_res.budget_exceeded or (
        budget_s is not None and elapsed_s >= budget_s and map_res.completed < len(tasks)
    )
    badge: CalibrationBadge | None = None
    for pt in sweep_res.points:
        if pt.prediction is not None:
            badge = pt.prediction.calibration
            break
    partial_receipt: PlainJsonObject | None = None
    if budget_exceeded and budget_s is not None:
        partial_receipt = {
            "status": "partial_budget_exceeded",
            "budget_exceeded": True,
            "budget_s": budget_s,
            "estimated_local_eta_s": estimate.eta_s,
            "eta_exceeds_budget": estimate.exceeds_budget,
            "elapsed_s": round(max(elapsed_s, budget_s), 6),
            "completed_candidates": map_res.completed,
            "total_candidates": len(tasks),
        }
    payload, rendered = render_sweep_result(
        sweep_res,
        fmt=fmt,
        sku=base_spec.hardware.sku,
        calibration=badge,
        partial_budget=partial_receipt,
    )
    if args.stdout_only:
        payload["artifact_availability"] = "not_published_stdout_only"
    if budget_exceeded:
        return CliCommandOutput(
            command="sweep",
            payload=payload,
            rendered=rendered,
            exit_code=3,
            domain_error_code="SIM_BUDGET_EXHAUSTED",
        )
    return CliCommandOutput(command="sweep", payload=payload, rendered=rendered)


def _hardware_catalog_rows(query: str) -> list[PlainJsonObject]:
    rows: list[PlainJsonObject] = []
    for sku, raw in sorted(ascend_profiles().items()):
        if query and query not in sku.lower():
            continue
        fields = AscendProfileFields.decode(raw, sku)
        arch = fields.architecture.value
        mem_bytes = fields.memory_bytes.value_or(0)
        aliases: list[PlainJsonValue] = []
        for alias in ascend_sku_aliases(sku):
            topo = HARDWARE_TOPOLOGY_ALIASES.get(alias)
            if topo is not None and topo[1] is not None:
                aliases.append(f"{alias} ({topo[1]})")
            else:
                aliases.append(alias)
        rows.append({
            "sku": sku,
            "architecture": arch,
            "memory_bytes": mem_bytes,
            "memory_gib": round(mem_bytes / _BYTES_PER_GIB, 2),
            "aliases": aliases,
        })
    return rows


def _model_catalog_rows(query: str) -> list[PlainJsonObject]:
    alias_map: dict[str, list[str]] = {}
    for alias, target in MODEL_ALIASES.items():
        alias_map.setdefault(target, []).append(alias)
    rows: list[PlainJsonObject] = []
    for key in sorted(CATALOG):
        if query and query not in key.lower():
            continue
        aliases: list[PlainJsonValue] = [str(a) for a in sorted(alias_map[key])] if key in alias_map else []
        rows.append({"name": key, "aliases": aliases})
    return rows


def _preset_catalog_rows(query: str) -> list[PlainJsonValue]:
    alias_map: dict[str, list[str]] = {}
    for alias, target in ARCHITECTURE_PRESET_ALIASES.items():
        alias_map.setdefault(target, []).append(alias)
    rows: list[PlainJsonValue] = []
    for key in sorted(ARCHITECTURE_PRESET_CATALOG):
        if query and query not in key.lower():
            continue
        aliases: list[PlainJsonValue] = [str(a) for a in sorted(alias_map[key])] if key in alias_map else []
        rows.append({"name": key, "aliases": aliases})
    return rows


def run_catalog(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim catalog`` to inspect models, SKUs, presets, and quant."""
    fmt = _render_fmt(args)
    if args.name:
        target = args.name.strip()
        low = target.lower()
        is_known_model = (
            low in CATALOG
            or low in MODEL_ALIASES
            or low in ARCHITECTURE_PRESET_CATALOG
            or low in ARCHITECTURE_PRESET_ALIASES
            or Path(target).expanduser().exists()
        )
        if is_known_model:
            model = load_model(target)
            quant_name = model.quant.value.name if model.quant.present else model.weight_dtype
            payload: PlainJsonObject = {
                "schema": "mindie-sim.catalog-entry/2",
                "kind": "model",
                "name": model.name,
                "layers": model.layers,
                "hidden_size": model.hidden_size,
                "num_heads": model.num_heads,
                "num_kv_heads": model.num_kv_heads,
                "ffn": model.ffn,
                "num_experts": model.num_experts,
                "top_k": model.top_k,
                "vocab_size": model.vocab_size,
                "quant": quant_name,
            }
            if fmt == OutputFormat.JSON.value:
                return CliCommandOutput(command="catalog", payload=payload, rendered=format_json_document(payload))
            text = (
                f"Model: {model.name} | layers={model.layers} hidden={model.hidden_size} "
                f"heads={model.num_heads}/{model.num_kv_heads} ffn={model.ffn} "
                f"experts={model.num_experts}(top_k={model.top_k}) quant={quant_name}"
            )
            return CliCommandOutput(command="catalog", payload=payload, rendered=text)
        known_skus = {s.lower(): s for s in ascend_profiles()}
        matched_sku = known_skus.get(low)
        canonical_sku = matched_sku if matched_sku is not None else ""
        if not canonical_sku:
            for sku in ascend_profiles():
                if low == sku.lower().removeprefix("ascend") or low in {a.lower() for a in ascend_sku_aliases(sku)}:
                    canonical_sku = sku
                    break
        prof_slot = ascend_profile(canonical_sku) if canonical_sku else None
        if prof_slot is not None and prof_slot.present:
            table = load_primitives(canonical_sku)
            cal = sum(1 for c in table.primitives.values() if c.status == CellStatus.CALIBRATED.value)
            fields = AscendProfileFields.decode(prof_slot.value, canonical_sku)
            mem_bytes = fields.memory_bytes.value_or(0)
            mem_gib = round(mem_bytes / _BYTES_PER_GIB, 2)
            arch_name = fields.architecture.value
            sku_payload: PlainJsonObject = {
                "schema": "mindie-sim.catalog-entry/2",
                "kind": "hardware",
                "sku": canonical_sku,
                "architecture": arch_name,
                "memory_bytes": mem_bytes,
                "memory_gib": mem_gib,
                "calibrated_primitives": cal,
                "total_primitives": len(table.primitives),
                "calibrated": table.provenance.calibrated,
            }
            if fmt == OutputFormat.JSON.value:
                return CliCommandOutput(command="catalog", payload=sku_payload, rendered=format_json_document(sku_payload))
            text = (
                f"[SKU:{canonical_sku} | {'calibrated' if table.provenance.calibrated else 'nominal_uncalibrated'} "
                f"{cal}/{len(table.primitives)}] arch={arch_name} mem={mem_gib} GiB"
            )
            return CliCommandOutput(command="catalog", payload=sku_payload, rendered=text)
        raise invalid_value_error(
            "name",
            target,
            reason=f"Catalog entry {target!r} not found in models or hardware SKUs.",
            suggested_fix="Run 'mindie sim catalog --models --hardware' to list valid entries.",
            code="SIM_CATALOG_NOT_FOUND",
        )

    query = (args.search or "").strip().lower()
    show_all = not (args.models or args.hardware_list or args.presets or args.quant_list)
    cat_payload: PlainJsonObject = {"schema": "mindie-sim.catalog/2"}
    lines: list[str] = ["MindIE-Sim Catalog"]
    if show_all or args.models:
        models = _model_catalog_rows(query)
        cat_payload["models"] = [*models]
        names = [str(m["name"]) for m in models[:_CATALOG_PREVIEW_LIMIT]]
        lines.append(f"Models ({len(models)}): {', '.join(names)}{' ...' if len(models) > _CATALOG_PREVIEW_LIMIT else ''}")
    if show_all or args.hardware_list:
        hw_rows = _hardware_catalog_rows(query)
        cat_payload["hardware"] = [*hw_rows]
        skus = [str(h["sku"]) for h in hw_rows[:_CATALOG_PREVIEW_LIMIT]]
        lines.append(f"Hardware SKUs ({len(hw_rows)}): {', '.join(skus)}{' ...' if len(hw_rows) > _CATALOG_PREVIEW_LIMIT else ''}")
    if show_all or args.presets:
        presets = _preset_catalog_rows(query)
        cat_payload["presets"] = presets
        lines.append(f"Architecture Presets ({len(presets)})")
    if show_all or args.quant_list:
        q_names: list[PlainJsonValue] = [
            q for q in CANONICAL_QUANT_PRESETS if not query or query in q.lower()
        ]
        cat_payload["quant"] = {"presets": q_names}
        lines.append(f"Quantization Presets ({len(q_names)}): {', '.join(str(x) for x in q_names[:_CATALOG_PREVIEW_LIMIT])}")
    if fmt == OutputFormat.JSON.value:
        return CliCommandOutput(command="catalog", payload=cat_payload, rendered=format_json_document(cat_payload))
    if fmt == OutputFormat.MARKDOWN.value:
        rendered = "\n".join(f"- {line}" if idx > 0 else f"## {line}" for idx, line in enumerate(lines))
    else:
        rendered = "\n".join(lines)
    return CliCommandOutput(command="catalog", payload=cat_payload, rendered=rendered)


def run_calibrate(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim calibrate`` for SKU status, bundle verification, or fitting."""
    fmt = _render_fmt(args)
    if args.fit_captures:
        captures = []
        for path_str in args.fit_captures:
            capture = load_cli_json(path_str)
            try:
                raw = wire_mapping(capture, "calibration_capture_object")
            except ModelingError as exc:
                raise invalid_value_error(
                    "fit",
                    path_str,
                    reason="Calibration fit capture must be a JSON object.",
                    suggested_fix="Provide valid primitive fit capture JSON files.",
                    code="SIM_CALIBRATE_INVALID_CAPTURE",
                ) from exc
            captures.append(decode_fit_capture(raw))
        fit = fit_primitives(tuple(captures), campaign_id=args.campaign_id)
        sealed_dir: str | None = None
        bundle_sha = ""
        if args.out is not None and not args.stdout_only:
            out_dir = Path(args.out).expanduser()
            custody = seal_calibration_bundle(fit, out_dir)
            sealed_dir = str(out_dir)
            bundle_sha = custody.bundle_sha256
        fit_sku = fit.environment.sku
        prim_count = len(fit.table.primitives)
        fit_payload: PlainJsonObject = {
            "schema": "mindie-sim.calibrate-fit/2",
            "sku": fit_sku,
            "campaign_id": args.campaign_id,
            "fitted_primitives": prim_count,
            "bundle_dir": sealed_dir,
            "bundle_sha256": bundle_sha,
        }
        if fmt == OutputFormat.JSON.value:
            return CliCommandOutput(command="calibrate", payload=fit_payload, rendered=format_json_document(fit_payload))
        text = (
            f"[SKU:{fit_sku} | calibrated {prim_count} primitives] "
            f"campaign={args.campaign_id} bundle={sealed_dir or 'in-memory'}"
        )
        return CliCommandOutput(command="calibrate", payload=fit_payload, rendered=text)

    if args.bundle is not None:
        bundle_path = Path(args.bundle).expanduser()
        custody = verify_calibration_bundle(bundle_path)
        b_payload: PlainJsonObject = {
            "schema": "mindie-sim.calibrate-bundle/2",
            "bundle_dir": str(bundle_path),
            "sku": custody.sku_id,
            "bundle_sha256": custody.bundle_sha256,
            "verified": True,
        }
        if fmt == OutputFormat.JSON.value:
            return CliCommandOutput(command="calibrate", payload=b_payload, rendered=format_json_document(b_payload))
        text = f"[SKU:{custody.sku_id} | bundle_verified] sha256={custody.bundle_sha256[:12]} path={bundle_path}"
        return CliCommandOutput(command="calibrate", payload=b_payload, rendered=text)

    skus: tuple[str, ...]
    if args.sku is not None:
        canonical, _ = resolve_ascend_sku(args.sku)
        skus = (canonical,)
    else:
        skus = tuple(sorted(ascend_profiles()))
    entries: list[PlainJsonValue] = []
    lines: list[str] = []
    for sku in skus:
        table = load_primitives(sku)
        cal = sum(1 for cell in table.primitives.values() if cell.status == CellStatus.CALIBRATED.value)
        total = len(table.primitives)
        status = (
            "nominal_uncalibrated"
            if not table.provenance.calibrated
            else ("transferred_analytical" if table.sku != sku else ("calibrated" if cal == total else "partial_calibrated"))
        )
        entries.append({
            "sku": sku,
            "status": status,
            "calibrated_primitives": cal,
            "total_primitives": total,
            "table_sha256": table.envelope_sha256,
            "effective_table_sha256": table.canonical_envelope_sha256(),
            "cann_version": table.cann_version,
        })
        lines.append(f"[SKU:{sku} | {status} {cal}/{total}] table={table.envelope_sha256[:12]}")
    cal_payload: PlainJsonObject = {
        "schema": "mindie-sim.calibrate-status/2",
        "skus": entries,
    }
    if fmt == OutputFormat.JSON.value:
        return CliCommandOutput(command="calibrate", payload=cal_payload, rendered=format_json_document(cal_payload))
    return CliCommandOutput(command="calibrate", payload=cal_payload, rendered="\n".join(lines[:20]))


def run_ceiling(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim ceiling`` via stateless solver and Pareto aggregator."""
    from .ceiling import run_ceiling_command

    result = run_ceiling_command(args)
    return CliCommandOutput(
        command="ceiling",
        payload=result.payload,
        rendered=result.rendered,
        exit_code=result.exit_code,
        domain_error_code=result.domain_error_code,
    )


def run_formula_score(args: SimCliArgs) -> CliCommandOutput:
    """Preserve the complete scorecard on domain failure, including JSON envelopes."""
    from .formula_score import formula_score, render_scorecard

    card = formula_score(args)
    payload = card.to_dict()
    rendered = render_scorecard(card, _render_fmt(args))
    if card.verdict.failed:
        return CliCommandOutput(SimCommand.FORMULA_SCORE, payload, rendered, int(ExitCode.DOMAIN_GATE_3),
                                f"SIM_FORMULA_{card.verdict.upper()}")
    return CliCommandOutput(SimCommand.FORMULA_SCORE, payload, rendered)


def execute_command(args: SimCliArgs) -> CliCommandOutput:
    """Dispatch parsed ``SimCliArgs`` to its canonical command executor."""
    if args.command == SimCommand.EXPLAIN:
        return run_explain(args)
    if args.command == SimCommand.PREDICT:
        return run_predict(args)
    if args.command == SimCommand.COMPARE:
        return run_compare(args)
    if args.command == SimCommand.RECONCILE:
        return run_reconcile(args)
    if args.command == SimCommand.SWEEP:
        return run_sweep(args)
    if args.command == SimCommand.CATALOG:
        return run_catalog(args)
    if args.command == SimCommand.CALIBRATE:
        return run_calibrate(args)
    if args.command == SimCommand.CEILING:
        return run_ceiling(args)
    if args.command is SimCommand.FORMULA_SCORE:
        return run_formula_score(args)
    raise invalid_value_error(
        "command",
        args.command,
        reason=f"Unknown or missing sim subcommand {args.command!r}.",
        suggested_fix="Choose explain, predict, compare, reconcile, sweep, catalog, calibrate, ceiling or formula-score.",
        code="SIM_CLI_UNKNOWN_COMMAND",
    )


__all__ = [
    "CliCommandOutput",
    "execute_command",
    "run_calibrate",
    "run_catalog",
    "run_ceiling",
    "run_formula_score",
    "run_compare",
    "run_explain",
    "run_predict",
    "run_reconcile",
    "run_sweep",
]
