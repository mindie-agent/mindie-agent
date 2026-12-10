# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI command dispatch, bounded JSON ingress, and UTF-8/LF emission.

[Role] Execute parsed CLI commands by routing canonical subcommands through
  ``mindie_agent.sim.api`` -> ``PredictionSpine`` and preserving all 29 legacy
  command handlers, bounded 50 MiB JSON reads, and raw capture import.
[Invariants] Every JSON read enforces ``MAX_CLI_JSON_BYTES`` (50 MiB). Output
  files are written as UTF-8 with Unix LF endings and ``allow_nan=False``;
  non-UTF-8 stdout streams fall back to ASCII-escaped JSON cleanly.
[Timeouts & Locks] Bounded metadata reads and streaming observation imports;
  propagates ``TimeoutError`` without masking.
[Side-Effect Policy] Writes only explicitly requested output, index or store
  paths.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import (
    Literal,
    NotRequired,
    Protocol,
    TextIO,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
)

import mindie_agent.sim.api as sdk_api
from mindie_agent.contracts.ascend_identity import ascend_sku_aliases, resolve_ascend_sku
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import ProgressTracker, progress_stderr
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.program.primitives import PrimitiveKey, PrimitiveStore
from mindie_agent.sim.prediction.runtime.host_submission import submission_policy_for
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.sdk import _reject_diagnostic
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    PlainJsonValue,
    normalize_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.scenario import missing_scenario_error
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    Phase,
    ProfileStepEvidence,
    ReplayOptions,
    Scope,
    StepRequest,
    resolve_step_request,
)

from .export import EXPORT_COMMANDS, run_export_command
from .extensions import evaluate_prediction_call, evaluate_prediction_step
from .matrix import run_matrix_command
from .onboarding import ONBOARDING_COMMANDS, run_onboarding_command
from .options import (
    SIM_BUDGET_ENV,
    CliUsageError,
    SimulationRun,
    explicit_budget,
    simulation_run,
    temporary_environment,
)
from .sku import SKU_COMMANDS, run_sku_command

_CANONICAL_STACK_TRACKS = frozenset({"eager", "shipping", "proposed", "target"})

US_PER_MS = 1000.0
MIB_BYTES = 1024 * 1024
MAX_CLI_JSON_BYTES = 50 * MIB_BYTES
BYTES_PER_GB = 1e9
DEFAULT_POOL_RATIO = 0.0


_PlainObject = dict[str, PlainJsonValue]
_CliPayload: TypeAlias = (
    None | JsonNull | bool | int | float | str
    | Sequence["_CliPayload"] | Mapping[str, "_CliPayload"] | dict[str | None, int]
)
_ProgressPayload = _PlainObject | dict[str, _CliPayload]
_Namespace: type[argparse.Namespace] = argparse.Namespace
_T = TypeVar("_T")


# Each view describes fields supplied by the corresponding argparse route.
class _StepOptions(Protocol):
    case: str
    primitives: str | None
    phase: Phase | None
    tokens: int | None
    context: int | None
    sequences: int | None
    scope: Scope | None
    step_id: str | None
    admission_mode: SimulationAdmissionMode
    event_limit: int


class _ServingOptions(_StepOptions, Protocol):
    trace_limit: int


class _StepViewOptions(_StepOptions, Protocol):
    media_tokens_per_sequence: int | None
    draft_prepare: bool
    extension_path: list[str]
    extension_package: list[str]
    extension_entry_point: list[str]
    discover_installed: bool
    provider: str | None


class _GeometryOptions(Protocol):
    phase: Phase
    tokens: int
    context: int
    sequences: int
    scope: Scope


class _HeadroomOptions(_GeometryOptions, Protocol):
    model: str
    hardware: str
    admission_mode: SimulationAdmissionMode
    language_model_only: bool
    tp: int
    dp: int
    ep: int
    pp: int
    quant: str | None


class _GraphOptions(_GeometryOptions, Protocol):
    case: str
    media_tokens_per_sequence: int | None
    draft_prepare: bool
    apply_body_defaults: bool
    input_ready_ms: float
    include_submission: bool
    replay_scope: str | None
    skip_isolated: bool
    event_limit: int
    export_structure: str | None
    primitives: str | None


class _OptimizeOptions(_GeometryOptions, Protocol):
    admission_mode: SimulationAdmissionMode
    case: str
    isolated: bool
    event_limit: int
    primitives: str | None
    stack: str | None
    max_trials: int


class _KvTransferOptions(Protocol):
    kv_transfer_bytes_per_s: float | None
    kv_transfer_bw_gbps: float | None


class _PoolOptions(_KvTransferOptions, Protocol):
    pool_dram_ratio: float | None
    pool_ssd_ratio: float | None
    pool_prefix_hit_ratio: float | None
    ddr_bw_gbps: float | None
    ssd_bw_gbps: float | None
    arrival_rps: float | None


class _FleetOptions(Protocol):
    num_devices: int | None
    ranks_per_node: int | None
    layers: int | None


class _ModelOptions(_FleetOptions, Protocol):
    model: str
    hardware: str
    mtp_tokens: int | None
    mtp_accept: float | None
    quant: str | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    topology_preset: str | None
    ablate_prs: bool
    spec_method: str | None


class _SweepOptions(_PoolOptions, Protocol):
    admission_mode: SimulationAdmissionMode
    case: str
    decode_case: str | None
    mode: Literal["auto", "pd", "topology"]
    deployment: str | None
    pd_transfer_mode: str | None
    num_devices: int | None
    prompt_tokens: int | None
    output_tokens: int | None
    tpot_sla_ms: float | None
    ttft_sla_ms: float | None
    sla_ms: float | None
    context: int | None
    tokens_per_seq: int | None
    output_budget: int | None
    max_sequences_per_dp: int
    phase: Phase
    scope: Scope
    allow_pp: bool
    allow_pcp: bool
    allow_dcp: bool
    dcp_candidates: str | None
    num_devices_grid: str | None
    candidates: str | None
    hardware_derivations: str | None
    two_stage: bool
    finalist_top_k: int | None
    candidate_timeout_s: float | None
    output_jsonl: str | None
    checkpoint_jsonl: str | None
    isolate_workers: bool
    resume: bool
    progress: bool
    quiet: bool


class _SlaOptions(Protocol):
    admission_mode: SimulationAdmissionMode
    case: str
    phase: Phase
    scope: Scope
    sla_ms: float | None
    context: int | None
    output_budget: int | None
    hbm_bw_scale: float | None
    cube_flops_scale: float | None
    vector_ops_scale: float | None
    link_bw_scale: float | None
    hbm_capacity_scale: float | None
    scenarios: str | None
    sensitivity: Literal["baseline", "full"]
    tokens_per_seq: int | None
    emitted_tokens_per_seq: float | None
    max_sequences_per_dp: int


class _SolveOptions(_ModelOptions, _PoolOptions, Protocol):
    admission_mode: SimulationAdmissionMode
    deployment: str | None
    prompt_tokens: int | None
    output_tokens: int | None
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    kv_pooling: str
    max_sequences_per_dp: int | None
    max_concurrency: int | None
    raw_eager: bool
    stack: str | None
    compare_track: str | None
    target_track: str | None
    xlsx: str | None
    trace: str | None
    mode: str
    rewrite_plan: str | None


class _FeatureTrackOptions(_GeometryOptions, _ModelOptions, Protocol):
    admission_mode: SimulationAdmissionMode
    stack: str | None
    stack_manifest: str | None
    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    pcp: int | None
    dcp: int | None


class _EfficiencyOptions(_GeometryOptions, Protocol):
    admission_mode: SimulationAdmissionMode
    case: str
    observed_durations: str | None
    pmu: str | None
    fit_targets: bool
    skip_graph: bool


def _slot(value: _T | None, /) -> Slot[_T]:
    return EMPTY_SLOT if value is None else Slot.of(value)


def _plain_mapping(value: PlainJsonValue, error: str) -> _PlainObject:
    if isinstance(value, dict):
        return value
    raise CliUsageError(error)


def _read_mapping(path: str | Path, /, *, bounded: bool = False) -> _PlainObject:
    return _plain_mapping(read_json(path, bounded=bounded), "expected a JSON object")


def _is_record_list(value: PlainJsonValue) -> TypeGuard[list[_PlainObject]]:
    return isinstance(value, list) and all(isinstance(row, dict) for row in value)


def _record_list(value: PlainJsonValue, error: str) -> list[_PlainObject]:
    if _is_record_list(value):
        return value
    raise CliUsageError(error)


def load_cli_json(path: str | Path) -> PlainJsonValue:
    """Bounded CLI JSON ingress: size gate, UTF-8 and finite constants."""
    target = Path(path)
    if target.stat().st_size > MAX_CLI_JSON_BYTES:
        raise CliUsageError("JSON input exceeds 50 MiB budget")
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CliUsageError("invalid UTF-8 JSON input") from exc

    def bad_const(token: str) -> None:
        raise CliUsageError(f"non-finite JSON constant: {token}")

    try:
        value: PlainJsonValue = json.loads(raw, parse_constant=bad_const)
        return value
    except (ValueError, RecursionError) as exc:
        raise CliUsageError(f"invalid JSON input: {exc}") from exc


def _metadata_path(path: str | Path) -> Path:
    target = Path(path)
    if target.stat().st_size > MAX_CLI_JSON_BYTES:
        raise ValueError("metadata_input_exceeds_50_MiB:use_streaming_observation_import")
    return target


def read_json(path: str | Path, /, *, bounded: bool = False) -> PlainJsonValue:
    """Read a JSON file bounded to 50 MiB."""
    target = _metadata_path(path)
    if bounded:
        return load_cli_json(target)
    with target.open(encoding="utf-8-sig") as stream:
        value: PlainJsonValue = json.load(stream)
        return value


def emit(value: _CliPayload, output: str | Path | None, /) -> None:
    """Serialize JSON with Unix LF endings and CP936-safe stdout fallback."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    data = text.encode("utf-8")
    if output:
        atomic_write_bytes(Path(output), data)
        return
    try:
        print(text, end="")
    except UnicodeEncodeError:
        print(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False))




def _export_structure_sidecar(opts: _GraphOptions, case: Case, path: Path) -> _PlainObject:
    from mindie_agent.sim.public.structure import export_structure

    structure = export_structure(
        case,
        phase=opts.phase,
        tokens=opts.tokens,
        context=opts.context,
        sequences=opts.sequences,
        scope=opts.scope,
        media_tokens_per_sequence=opts.media_tokens_per_sequence,
        apply_body_defaults=opts.apply_body_defaults,
        draft_prepare=opts.draft_prepare,
    )
    report = _report_object(project_json(structure))
    data = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    nodes = report["nodes"]
    if not isinstance(nodes, list):
        raise ModelingError("structure_export_requires_nodes")
    return {
        "structure_export": {
            "path": str(path),
            "nodes": len(nodes),
            "graph_scope": report.get("graph_scope"),
        }
    }


def _plain_object(value: JsonObject) -> _PlainObject:
    return {key: plain_json_value(item) for key, item in value.items()}


def _report_object(value: JsonValue) -> _PlainObject:
    return _plain_object(wire_mapping(value, "expected a JSON report object"))


def _inspect_case(raw_case: _PlainObject) -> _PlainObject:
    from mindie_agent.sim.prediction.body_defaults import effective_body_declaration
    from mindie_agent.sim.prediction.capacity import Memory
    from mindie_agent.sim.prediction.frontend.driver import Frontend, attention_policy_from_fields
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.prediction.implementation_selection import (
        combine_summaries,
        records_summary,
        resolve,
    )
    from mindie_agent.sim.prediction.scheduler.batching import Scheduler
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.workload import IterationPlan

    case = parse_case(raw_case)
    memory = Memory(case)
    memory_report: _PlainObject = memory.to_dict()
    scheduler = Scheduler(case, list(case.workload.requests), memory)
    plan = scheduler.schedule(min(r.arrival_ms for r in case.workload.requests))
    if plan is None:
        return {
            "case": _plain_object(case.to_dict()),
            "memory": memory_report,
            "operators": [],
            "operator_selection_summary": {},
        }
    views = tuple(plan.requests)
    phase = next((view.phase for view in views), "decode")
    effective, selection = effective_body_declaration(
        case, phase, tokens=max(1, sum(view.q_len for view in views)), scope="body"
    )
    advance: Callable[[IterationPlan], Software] = scheduler.next_runtime
    runtime = advance(plan)
    bucket, replay_scope = GraphPolicy().select(views, runtime)
    padded = max(sum(view.q_len for view in views), bucket or 0)
    runtime, records = resolve(
        runtime, views, padded_tokens=padded, replay_scope=replay_scope
    )
    frontend = Frontend(attention_policy=attention_policy_from_fields(runtime.attention_policy))
    work = frontend(plan, effective.model, runtime, effective.machine)
    summary = combine_summaries([
        selection.get("operator_selection_summary"),
        records_summary(
            arch_family=effective.machine.arch_family, phase=phase, records=records
        ),
    ])
    return {
        "case": _plain_object(case.to_dict()),
        "memory": memory_report,
        "operators": [plain_json_value(op.to_dict()) for op in work.ops],
        "operator_selection_summary": plain_json_value(project_json(summary)),
    }


def _origin_step_span_ms(receipt: EvaluatedOriginReceipt, case: Case, *, include_submission: bool) -> float:
    duration = receipt.summary.step_span_ns / NS_PER_MS
    if include_submission:
        submission = submission_policy_for(case.runtime.submission)
        duration += submission.scheduler_ms + submission.completion_ms
    return duration


def _project_step_graph(
    receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, operators: JsonObject,
    *, duration_ms: float, include_submission: bool, isolated: bool, event_limit: int,
) -> JsonObject:
    bindings = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    timeline: list[JsonValue] = []
    for kernel in receipt.kernels:
        replica, stage, rank, op_id = kernel.occurrence_key
        op = bindings[kernel.occurrence_key]
        timeline.append({
            "replica": replica, "stage": stage, "rank": rank, "op_id": op_id,
            "family": kernel.family, "recipe": kernel.implementation_id,
            "start_ms": kernel.start_us / US_PER_MS,
            "end_ms": (kernel.start_us + kernel.duration_us) / US_PER_MS,
            "duration_ms": kernel.duration_us / US_PER_MS,
            "deps": [*op.data_deps, *op.control_deps],
        })
    def end_ns(kernel: EvaluatedKernelReceipt) -> int:
        return kernel.end_ns

    events: list[JsonValue] = [
        {"name": kernel.occurrence_key[-1], "occurrence": list(kernel.occurrence_key),
         "start_ms": kernel.start_us / US_PER_MS, "end_ms": kernel.end_ns / NS_PER_MS}
        for kernel in sorted(receipt.kernels, key=end_ns)[-event_limit:]
    ] if event_limit else []
    report: JsonObject = {
        "schema": "mindie-sim.graph/1",
        "boundary": "submitted_device_graph" if include_submission else "device_graph",
        "duration_ms": duration_ms,
        "input_ready_ms": 0.0, "complete_ms": duration_ms,
        "replicas": operators["replicas"], "operator_occurrences": len(timeline),
        "timeline": timeline, "events": events,
        "physical_plan_sha256": plan.physical_plan_sha256,
        "receipt_sha256": receipt.receipt_sha256,
    }
    if isolated:
        summary = receipt.summary
        report["isolated"] = operators
        report["bounds"] = {
            "precedence": {"duration_ms": summary.l_star_critical_path_us / US_PER_MS},
            "resource_capacity_ms": summary.l_star_resource_cut_us / US_PER_MS,
            "combined_ms": summary.l_star_step_us / US_PER_MS,
            "interpretation": "lower_bounds_for_this_declared_graph_not_optimization_savings",
        }
    return report


def _project_step_efficiency(
    receipt: EvaluatedOriginReceipt, request: StepRequest, operators: JsonObject, *, duration_ms: float,
) -> JsonObject:
    summary = receipt.summary
    device_span_fraction = (summary.step_span_ns / NS_PER_MS) / duration_ms if duration_ms > 0 else 1.0
    sequences = (
        max(len(views) for _, views in request.requests_by_replica)
        if request.requests_by_replica else request.sequences
    )
    return {
        "schema": "mindie-sim.efficiency/1",
        "geometry": {"phase": request.phase, "tokens": request.tokens, "context": request.context,
                     "sequences": sequences if isinstance(sequences, int) else list(sequences), "scope": request.scope},
        "total_flops": sum(kernel.compute_ops for kernel in receipt.kernels),
        "total_vector_ops": sum(kernel.vector_ops for kernel in receipt.kernels),
        "total_hbm_bytes": sum(kernel.hbm_total_bytes for kernel in receipt.kernels),
        "total_link_bytes": sum(kernel.link_bytes for kernel in receipt.kernels),
        "operator_sum_ms": operators["operator_sum_ms"],
        "graph_duration_ms": duration_ms,
        "network_cube_mfu": summary.mfu * device_span_fraction,
        "network_vec_mfu": summary.vec_mfu * device_span_fraction,
        "network_mbu": summary.mbu * device_span_fraction,
        "network_link_util": summary.link_util * device_span_fraction,
        "network_roofline_efficiency": summary.overlap_efficiency * device_span_fraction,
        "critical_path_roofline_ms": summary.l_star_critical_path_us / US_PER_MS,
        "physical_resource_cut_ms": summary.l_star_resource_cut_us / US_PER_MS,
        "operators": operators["operators"],
        "physical_plan_sha256": receipt.physical_plan_sha256,
        "receipt_sha256": receipt.receipt_sha256,
    }


def _dispatch_predict_step(args: argparse.Namespace) -> _CliPayload:
    opts: _StepViewOptions = args
    match args:
        case _Namespace(
            view=str(view), include_submission=bool(include_submission),
            isolated=bool(isolated), event_limit=int(event_limit),
        ):
            pass
        case _:
            raise CliUsageError("predict-step requires parsed view and replay options")
    for enabled, flag, views in (
        (include_submission, "--include-submission", ("graph", "efficiency")),
        (isolated, "--isolated", ("graph",)),
        (event_limit, "--event-limit", ("graph",)),
    ):
        if enabled and view not in views:
            raise ModelingError(f"predict_step_flag_requires_view:{flag}:{','.join(views)}")
    if event_limit < 0:
        raise ModelingError("event_limit_must_be_nonnegative")
    if view != "step" and (
        opts.extension_path or opts.extension_package or opts.extension_entry_point
        or opts.discover_installed or opts.provider is not None
    ):
        raise ModelingError("predict_step_extension_requires_view:step")
    from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
    from mindie_agent.sim.public.reporting import (
        project_origin_operator_report,
        verify_surface_projection,
    )

    raw = _read_mapping(opts.case)
    _reject_diagnostic(raw)
    case = parse_case(raw)
    resolved = resolve_step_request(
        case, phase=_slot(opts.phase), tokens=_slot(opts.tokens), context=_slot(opts.context),
        sequences=_slot(opts.sequences), scope=_slot(opts.scope), step_id=_slot(opts.step_id),
        media_tokens_per_sequence=_slot(opts.media_tokens_per_sequence), draft_prepare=opts.draft_prepare,
        evidence=ProfileStepEvidence.from_software(case.runtime),
    )
    resolved = replace(resolved, request=replace(resolved.request, admission_mode=opts.admission_mode))
    request = resolved.request
    provenance = plain_json_value(project_json(resolved))
    with PrimitiveStore(opts.primitives) if opts.primitives else nullcontext(None) as store:
        if view == "step":
            step: _PlainObject = evaluate_prediction_step(args, case, request, primitives=store)
            return {**step, "step_request": provenance}
        spine, _, _, plan = compile_origin_step(case, request, primitives=store)
        receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
        operators = project_origin_operator_report(plan, receipt, case=case)
        verify_surface_projection((receipt,), {"physical_plan_sha256": plan.physical_plan_sha256})
        if view == "operators":
            body = {**operators, "physical_plan_sha256": plan.physical_plan_sha256,
                    "receipt_sha256": receipt.receipt_sha256}
        else:
            duration_ms = _origin_step_span_ms(receipt, case, include_submission=include_submission)
            if view == "graph":
                body = _project_step_graph(
                    receipt, plan, operators, duration_ms=duration_ms, include_submission=include_submission,
                    isolated=isolated, event_limit=event_limit,
                )
            else:
                body = _project_step_efficiency(receipt, request, operators, duration_ms=duration_ms)
    return _report_object(project_json({
        **body,
        "graph_scope": request.scope,
        "tokens_per_sequence": request.tokens,
        "sequences": request.sequences,
        "sequences_per_replica": request.sequences,
        "draft_prepare": request.draft_prepare,
        "deployment_scope": "saved_profile_replicas" if request.requests else "first_independent_dp_cohort",
        "step_request": provenance,
    }))


def _dispatch_optimize(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    opts: _OptimizeOptions = args
    from mindie_agent.sim.optimization.ladder import FiveLevelReport
    from mindie_agent.sim.public.origin import OriginStepEvaluation
    from mindie_agent.sim.public.reporting import verify_surface_projection

    raw = normalize_json_object(_read_mapping(opts.case))
    tracker.stage("evaluate_cases", item=opts.case, items_total=1)
    req = StepRequest(
        phase=opts.phase,
        tokens=opts.tokens,
        context=opts.context,
        sequences=opts.sequences,
        scope=opts.scope,
        admission_mode=opts.admission_mode,
    )
    replay = ReplayOptions(
        isolated=bool(opts.isolated),
        event_limit=int(opts.event_limit),
    )
    with PrimitiveStore(opts.primitives) if opts.primitives else nullcontext(None) as store:
        result: FiveLevelReport = sdk_api.optimize_ladder(
            raw, req,
            replay=replay, primitives=store,
            stack_id=(str(opts.stack) if opts.stack else None),
            max_trials=int(opts.max_trials),
        )
    tracker.advance(item=opts.case)
    tracker.stage("materialize_receipt", carry_items=True)
    for evaluation in (result.unmerge_eval, result.mainline_eval, result.framework_eval, result.dsl_eval):
        if not isinstance(evaluation, OriginStepEvaluation):
            raise ModelingError("optimize_requires_evaluated_origin")
        verify_surface_projection((evaluation.evaluated_origin,), {
            "physical_plan_sha256": evaluation.graph_id, "step_ms": evaluation.span_ms,
        })
    return _report_object(project_json(result))


def _dispatch_headroom(args: argparse.Namespace) -> _PlainObject:
    opts: _HeadroomOptions = args
    mode = opts.admission_mode
    request = StepRequest(
        opts.phase, opts.tokens, opts.context, opts.sequences, opts.scope, admission_mode=mode,
    )
    case = sdk_api.compose_case(opts.model, opts.hardware, options={
        "_stack_phase": opts.phase, "admission_mode": mode, "language_model_only": opts.language_model_only,
        "tp": opts.tp, "dp": opts.dp, "ep": opts.ep, "pp": opts.pp, "quant": opts.quant,
    })
    result = sdk_api.compare_simulator_vs_modeler_headroom(case, request)
    return {
        "model_id": result.model_id, "hw_sku": result.hw_sku, "phase": result.phase, "scope": result.scope,
        "units": result.units, "simulator_admission_mode": result.simulator_admission_mode.value,
        "simulator_provenance_tier": result.simulator_provenance_tier.value,
        "modeler_provenance_tier": result.modeler_provenance_tier.value,
        "simulator_step_us": result.simulator_step_us, "modeler_ideal_step_us": result.modeler_ideal_step_us,
        "roofline_floor_us": result.roofline_floor_us, "roofline_resource_cut_us": result.roofline_resource_cut_us,
        "roofline_critical_path_us": result.roofline_critical_path_us,
        "headroom_vs_ideal_us": result.headroom_vs_ideal_us, "headroom_vs_roofline_us": result.headroom_vs_roofline_us,
        "headroom_vs_ideal_ratio": result.headroom_vs_ideal_ratio, "headroom_vs_roofline_ratio": result.headroom_vs_roofline_ratio,
        "_stdout_markdown": (
            f"**{result.model_id} on {result.hw_sku}** ({result.phase}, {result.scope})\n\n"
            f"- Simulator ({result.simulator_provenance_tier}): {result.simulator_step_us:.3f} us\n"
            f"- Ideal target ({result.modeler_provenance_tier}): {result.modeler_ideal_step_us:.3f} us\n"
            f"- Roofline floor: {result.roofline_floor_us:.3f} us\n"
            f"- Headroom to ideal target: {result.headroom_vs_ideal_us:.3f} us ({result.headroom_vs_ideal_ratio:.3f}×)\n"
            f"- Headroom to roofline: {result.headroom_vs_roofline_us:.3f} us ({result.headroom_vs_roofline_ratio:.3f}×)"
        ),
    }


def _dispatch_sdk(args: argparse.Namespace) -> _CliPayload:
    cmd: str = args.command
    opts: _ServingOptions = args
    if cmd in {"predict", "predict-service"}:
        scope: Scope | Literal["serving"] | None = args.scope
        geometry = (opts.phase, opts.tokens, opts.context, opts.sequences)
        step_selected = opts.step_id is not None or any(value is not None for value in geometry)
        if scope == "serving" and step_selected:
            raise ModelingError("predict_serving_scope_conflicts_with_step_geometry")
        raw = _read_mapping(opts.case)
        _reject_diagnostic(raw)
        case = parse_case(raw)
        saved_step = cmd == "predict" and any(key == "profile_step" for key, _ in case.runtime.metadata)
        fixed_step = scope != "serving" and (step_selected or saved_step or scope in {"model", "body"})
        if opts.event_limit and fixed_step:
            raise ModelingError("predict_event_limit_requires_serving_replay")
        if opts.event_limit < 0:
            raise ModelingError("event_limit_must_be_nonnegative")
        replay = ReplayOptions(event_limit=opts.event_limit)
        with PrimitiveStore(opts.primitives) if opts.primitives else nullcontext(None) as store:
            if fixed_step:
                resolved = resolve_step_request(
                    case, phase=_slot(opts.phase), tokens=_slot(opts.tokens), context=_slot(opts.context),
                    sequences=_slot(opts.sequences), scope=_slot(opts.scope), step_id=_slot(opts.step_id),
                    evidence=ProfileStepEvidence.from_software(case.runtime),
                )
                resolved = replace(resolved, request=replace(resolved.request, admission_mode=opts.admission_mode))
                step = sdk_api.evaluate_step(case, resolved.request, primitives=store)
                return {**_report_object(project_json(step)), "step_request": plain_json_value(project_json(resolved))}
            result = sdk_api.evaluate_service(case, replay=replay, primitives=store, admission_mode=opts.admission_mode)
        payload = _report_object(project_json(result))
        summary = _plain_mapping(payload["summary"], "expected a serving summary object")
        for field in ("admission_mode", "provenance_tier", "ledger_sha256"):
            if field in summary:
                payload[field] = summary[field]
        if "traces" in summary:
            traces = summary["traces"]
            if not isinstance(traces, list):
                raise ModelingError("expected a serving trace array")
            summary["traces"] = traces[:max(0, opts.trace_limit)]
        return payload
    if cmd == "predict-step":
        return _dispatch_predict_step(args)
    if cmd == "predict-tiers":
        raw = _read_mapping(opts.case)
        _reject_diagnostic(raw)
        case = parse_case(raw)
        resolved = resolve_step_request(
            case, phase=_slot(opts.phase), tokens=_slot(opts.tokens), context=_slot(opts.context),
            sequences=_slot(opts.sequences), scope=_slot(opts.scope), step_id=_slot(opts.step_id),
            evidence=ProfileStepEvidence.from_software(case.runtime),
        )
        resolved = replace(resolved, request=replace(resolved.request, admission_mode=opts.admission_mode))
        isolated: bool = args.isolated
        replay = ReplayOptions(isolated=isolated, event_limit=opts.event_limit)
        with PrimitiveStore(opts.primitives) if opts.primitives else nullcontext(None) as store:
            tiers = sdk_api.evaluate_three_tiers(case, resolved.request, replay=replay, primitives=store)
        return _plain_object({**tiers.wire_fields(project_json), "step_request": project_json(resolved)})
    return None


def _kv_transfer_gbps(args: _KvTransferOptions) -> float | None:
    if args.kv_transfer_bytes_per_s is not None:
        return args.kv_transfer_bytes_per_s / BYTES_PER_GB
    return args.kv_transfer_bw_gbps


def _dispatch_sweep(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    opts: _SweepOptions = args
    from mindie_agent.sim.sweep.engine import enumerate_case_candidates

    from .options import apply_case_mapping_overrides, case_overrides, load_hardware_derivations

    overrides: _PlainObject = _report_object(project_json(case_overrides(args)))
    case_data: _PlainObject = _report_object(project_json(apply_case_mapping_overrides(_read_mapping(opts.case), overrides)))
    parsed = parse_case(case_data)
    grids = [int(item) for item in opts.num_devices_grid.split(",")] if opts.num_devices_grid else None
    dcp = [int(item) for item in opts.dcp_candidates.split(",")] if opts.dcp_candidates else None
    explicit = (
        _record_list(read_json(opts.candidates, bounded=True), "expected an array of sweep candidates")
        if opts.candidates else None
    )
    derivations: list[_PlainObject] | None = None
    if opts.hardware_derivations:
        derivations = [_report_object(project_json(row)) for row in load_hardware_derivations(opts.hardware_derivations)]
    devices = opts.num_devices or len(parsed.machine.dies)
    if opts.mode == "topology":
        if opts.arrival_rps is not None or _kv_transfer_gbps(opts) is not None:
            raise CliUsageError("KV transfer rate and --arrival-rps require a PD sweep")
        count = 0
        for width in grids or [devices]:
            candidates: list[_PlainObject] = enumerate_case_candidates(
                parsed, num_devices=width, allow_dp=True, allow_ep=True, allow_pp=opts.allow_pp,
                allow_pcp=opts.allow_pcp, allow_dcp=opts.allow_dcp, candidate_tps=None,
                ep_candidates=None, pp_candidates=None, pcp_candidates=None,
                dcp_candidates=dcp, explicit=explicit,
            )
            count += len(candidates)
        count *= max(1, len(derivations or ()))
    else:
        count = max(1, devices - 1) if opts.mode == "pd" else devices
    with simulation_run(args, count, heartbeat=opts.mode != "auto") as execution:
        return _run_sweep(opts, tracker, case_data, grids, dcp, explicit, derivations, execution)


def _run_sweep(
    args: _SweepOptions, tracker: ProgressTracker, case_data: _PlainObject,
    grids: list[int] | None, dcp_candidates: list[int] | None,
    explicit: list[_PlainObject] | None, derivations: list[_PlainObject] | None,
    execution: SimulationRun,
) -> _PlainObject:
    from mindie_agent.sim.sweep import (
        reconstruct_sweep_summary,
        solve_optimal_deployment,
        sweep_pd_disaggregation_ratios,
        sweep_topologies_iter,
    )

    if args.mode == "auto":
        tracker.stage("build_topology", item=args.case)
        parsed = parse_case(case_data)
        tracker.stage("evaluate_cases", item=args.case, items_total=1)
        result: _PlainObject = solve_optimal_deployment(
            _plain_object(parsed.model.to_dict()),
            parsed.machine.to_dict(),
            num_devices=args.num_devices,
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            ttft_sla_ms=args.ttft_sla_ms,
            tpot_sla_ms=args.tpot_sla_ms,
            deployment=args.deployment, admission_mode=args.admission_mode,
            pd_transfer_mode=args.pd_transfer_mode,
            kv_transfer_bw_gbps=_kv_transfer_gbps(args),
            arrival_rps=args.arrival_rps,
            pool_dram_ratio=args.pool_dram_ratio,
            pool_ssd_ratio=float(args.pool_ssd_ratio or DEFAULT_POOL_RATIO),
            pool_prefix_hit_ratio=float(args.pool_prefix_hit_ratio or DEFAULT_POOL_RATIO),
            ddr_bw_gbps=args.ddr_bw_gbps,
            ssd_bw_gbps=args.ssd_bw_gbps,
            granted_workers=execution.workers,
            deadline_monotonic=execution.deadline,
            budget_s=execution.budget_s,
            quiet=args.quiet,
        )
        tracker.advance(item=args.case)
        return result
    if args.mode == "pd":
        if args.num_devices is None:
            raise missing_scenario_error(("num_devices",))
        decode_data = _read_mapping(args.decode_case) if args.decode_case else case_data
        tracker.stage("evaluate_cases", item=args.case, items_total=1)
        result = sweep_pd_disaggregation_ratios(
            case_data,
            decode_data,
            total_dies=int(args.num_devices),
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            ttft_sla_ms=args.ttft_sla_ms,
            tpot_sla_ms=args.tpot_sla_ms,
            kv_transfer_bw_gbps=_kv_transfer_gbps(args),
            arrival_rps=args.arrival_rps,
            pd_transfer_mode=args.pd_transfer_mode or "direct_blocking_d2d", admission_mode=args.admission_mode,
            pool_dram_ratio=args.pool_dram_ratio,
            pool_ssd_ratio=float(args.pool_ssd_ratio or DEFAULT_POOL_RATIO),
            pool_prefix_hit_ratio=float(args.pool_prefix_hit_ratio or DEFAULT_POOL_RATIO),
            ddr_bw_gbps=args.ddr_bw_gbps,
            ssd_bw_gbps=args.ssd_bw_gbps,
        )
        tracker.advance(item=args.case)
        if result["best_configuration"] is None:
            result.update(domain_outcome="infeasible", error_code="SIM_NO_ADMISSIBLE_PLACEMENT",
                          infeasible_receipt={"reason": "no_feasible_pd_ratio", "tried_dies": [args.num_devices]})
        return result
    tracker.stage("build_topology", item=args.case)
    if args.resume and not (args.output_jsonl or args.checkpoint_jsonl):
        raise CliUsageError("--resume requires --checkpoint-jsonl or --output-jsonl")
    completed: set[str] = set()
    best: _PlainObject | None = None

    def progress(row: _PlainObject) -> None:
        nonlocal best
        candidate_id = str(row["candidate_id"])
        completed.add(candidate_id)
        if row.get("feasible") and (best is None or _feasible_tps(row) > _feasible_tps(best)):
            best = row
        execution.heartbeat.update(len(completed), execution.candidate_count, execution.workers)
        tracker.advance(item=candidate_id)
        if args.progress:
            print(
                f"{candidate_id} {row.get('status', '')} "
                f"{row.get('evaluation_stage', '')} d={row.get('num_devices', '')} "
                f"b1={row.get('step_ms_at_b1')}",
                file=sys.stderr, flush=True,
            )

    tracker.stage("evaluate_cases", item=args.case, items_total=len(explicit) if explicit and not args.two_stage else None)
    rows: Iterator[_PlainObject] = sweep_topologies_iter(
        case_data,
        candidates=explicit,
        num_devices=args.num_devices,
        num_devices_grid=grids,
        sla_ms=args.sla_ms,
        context=args.context,
        tokens_per_seq=args.tokens_per_seq,
        output_budget=args.output_budget,
        max_sequences_per_dp=args.max_sequences_per_dp,
        phase=args.phase,
        scope=args.scope,
        admission_mode=args.admission_mode,
        allow_pp=args.allow_pp,
        allow_pcp=args.allow_pcp,
        allow_dcp=args.allow_dcp,
        dcp_candidates=dcp_candidates,
        hardware_derivations=derivations,
        two_stage=args.two_stage,
        finalist_top_k=args.finalist_top_k,
        candidate_timeout_s=args.candidate_timeout_s,
        deadline_monotonic=execution.deadline,
        jobs=execution.workers,
        output_jsonl=args.output_jsonl,
        checkpoint_jsonl=args.checkpoint_jsonl,
        isolate_workers=args.isolate_workers,
        resume=args.resume,
        progress_callback=progress,
    )

    def ranked_rows() -> Iterator[_PlainObject]:
        yield from rows
        tracker.stage("rank_pareto", carry_items=True)

    try:
        result = reconstruct_sweep_summary(ranked_rows())
    except TimeoutError:
        if monotonic() < execution.deadline:
            raise
        record_degraded(
            "SIM_BUDGET_EXHAUSTED", "Topology sweep reached its deadline.", component="sim.cli",
            fallback_used="partial_sweep_receipt",
        )
        partial: _PlainObject = _report_object(project_json(execution.partial(len(completed), best)))
        return partial
    candidates = _record_list(result["candidates"], "expected sweep candidate receipts")
    pending = sum(row.get("status") in {"screened", "timeout"} for row in candidates)
    if any(row.get("status") == "timeout" for row in candidates) or (pending and not result["pareto_frontier"]):
        result.update(
            domain_outcome="partial", error_code="SIM_UNRESOLVED_TAIL",
            coverage_receipt={"status": "unresolved", "total_candidates": len(candidates),
                              "unresolved_candidates_total": pending},
        )
    elif not result["pareto_frontier"]:
        tried_dies: list[PlainJsonValue] = list(sorted({_integer(row["num_devices"]) for row in candidates}))
        result.update(
            domain_outcome="infeasible", error_code="SIM_NO_ADMISSIBLE_PLACEMENT",
            infeasible_receipt={"reason": "no_feasible_topology",
                                "tried_dies": tried_dies},
        )
    return result


def _dispatch_sla(args: argparse.Namespace) -> _CliPayload:
    opts: _SlaOptions = args
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.prediction.network.sla import DEFAULT_SLA_SCENARIOS

    from .options import apply_case_mapping_overrides, case_overrides

    overrides: _PlainObject = _report_object(project_json(case_overrides(args)))
    case_data: _PlainObject = _report_object(project_json(apply_case_mapping_overrides(_read_mapping(opts.case), overrides)))
    parsed = parse_case(case_data)
    slo = parsed.slo.ttft_ms if opts.phase == "prefill" else parsed.slo.tpot_ms
    resolved_sla = opts.sla_ms if opts.sla_ms is not None else slo.value if slo.present else None
    resolved_output = opts.output_budget
    if resolved_output is None:
        scenario_declared = next(
            (value for name, value in reversed(parsed.runtime.metadata) if name == "scenario_declared"), True,
        )
        reqs = parsed.workload.requests
        if scenario_declared is not False and reqs and reqs[0].request_id != "__structure_probe__":
            resolved_output = reqs[0].output_tokens
    context = opts.context
    missing = [
        name for name, val in (
            ("sla_ms", resolved_sla),
            ("context", context),
            ("output_budget", resolved_output),
        ) if val is None
    ]
    if resolved_sla is None or context is None or resolved_output is None:
        raise missing_scenario_error(missing)
    has_custom_scale = any(
        v is not None for v in (
            opts.hbm_bw_scale, opts.cube_flops_scale, opts.vector_ops_scale,
            opts.link_bw_scale, opts.hbm_capacity_scale,
        )
    )
    scenarios: list[_PlainObject] | None
    if opts.scenarios:
        scenarios = _record_list(read_json(opts.scenarios), "expected an array of SLA scenarios")
    elif has_custom_scale:
        scenarios = [
            {
                "id": "baseline", "label": "1x Baseline",
                "hbm_bw_scale": 1.0, "cube_flops_scale": 1.0,
                "vector_ops_scale": 1.0, "link_bw_scale": 1.0,
                "hbm_capacity_scale": 1.0,
            },
            {
                "id": "scaled", "label": "Custom Scaled",
                "hbm_bw_scale": 1.0 if opts.hbm_bw_scale is None else opts.hbm_bw_scale,
                "cube_flops_scale": 1.0 if opts.cube_flops_scale is None else opts.cube_flops_scale,
                "vector_ops_scale": 1.0 if opts.vector_ops_scale is None else opts.vector_ops_scale,
                "link_bw_scale": 1.0 if opts.link_bw_scale is None else opts.link_bw_scale,
                "hbm_capacity_scale": 1.0 if opts.hbm_capacity_scale is None else opts.hbm_capacity_scale,
            },
        ]
    else:
        scenarios = None
    scenario_count = len(scenarios) if scenarios is not None else (
        len(DEFAULT_SLA_SCENARIOS) if opts.sensitivity == "full" else 1
    )
    # The canonical solver evaluates scenarios serially at this entrypoint.
    with simulation_run(args, scenario_count, serial=True) as execution:
        report = CanonicalOriginSpine.solve_sla_sizing(
            normalize_json_object(case_data),
            sla_ms=float(resolved_sla),
            context=context,
            tokens_per_seq=opts.tokens_per_seq,
            emitted_tokens_per_seq=opts.emitted_tokens_per_seq,
            max_sequences_per_dp=opts.max_sequences_per_dp,
            phase=opts.phase,
            scope=opts.scope,
            output_budget=int(resolved_output),
            admission_mode=opts.admission_mode,
            scenarios=scenarios,
            sensitivity=opts.sensitivity,
            deadline_monotonic=execution.deadline,
            jobs=execution.workers,
        )
        execution.heartbeat.update(scenario_count, scenario_count, execution.workers)
    result = _report_object(project_json(report))
    result["sensitivity"] = opts.sensitivity
    result["jobs"] = execution.workers
    rows = report["scenarios"]
    unresolved = sum(row.get("feasibility_status") == "unresolved" for row in rows)
    if unresolved:
        result.update(
            domain_outcome="partial", error_code="SIM_UNRESOLVED_TAIL",
            coverage_receipt={"status": "unresolved", "total_candidates": len(rows),
                              "unresolved_candidates_total": unresolved},
        )
    elif rows and not any(row["feasible"] for row in rows):
        oom = all(row.get("feasibility_status") == "capacity_infeasible" for row in rows)
        result.update(
            domain_outcome="infeasible",
            error_code="SIM_INFEASIBLE_HBM_OOM" if oom else "SIM_INFEASIBLE_SLA",
            infeasible_receipt={"reason": "hbm_capacity_oom" if oom else "sla_infeasible",
                                "tried_dies": [len(parsed.machine.dies)]},
        )
    return result


def _integer(value: PlainJsonValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError("expected an integer field")


def _feasible_tps(row: _PlainObject) -> float:
    if "tps_feasible" not in row:
        return 0.0  # An unevaluated candidate contributes nothing to this ranking.
    value = row["tps_feasible"]
    if isinstance(value, (int, float)):
        return value
    raise ModelingError("expected numeric feasible TPS")


def _dispatch_catalog(args: argparse.Namespace) -> _CliPayload:
    """Fast (< 50ms) discovery for models, hardware SKUs, topology presets, and quant modes."""
    match args:
        case _Namespace(hardware=bool(want_hw)):
            pass
        case _:
            want_hw = False
    match args:
        case _Namespace(presets=bool(want_presets)):
            pass
        case _:
            want_presets = False
    match args:
        case _Namespace(quant=bool(want_quant)):
            pass
        case _:
            want_quant = False
    if not (want_hw or want_presets or want_quant):
        from mindie_agent.sim.model_catalog import list_models, load_model
        match args:
            case _Namespace(name=str(name)) if name:
                return load_model(name).to_dict()
            case _:
                return list_models()

    out: JsonObject = {"schema": "mindie-sim.catalog/1"}
    if want_hw:
        from mindie_agent.sim.public.workflow_catalog import list_hardware_skus

        fields = (
            "sku", "architecture", "aliases", "base_sku", "memory_bytes", "hbm_gib",
            "hbm_bw_tbps", "compute_peaks", "matrix_peaks_tflops", "vector_peaks_tops",
            "aic_count", "aiv_count", "l0_calibrated", "evidence_basis",
        )
        hardware = [normalize_json_object(row) for row in list_hardware_skus(include_derived=True)]
        out["hardware"] = [
            {field: row[field] for field in fields if field in row}
            for row in hardware
        ]
    if want_presets:
        from mindie_agent.sim.backends.ascend import ASCEND_TOPOLOGY_PRESETS
        out["presets"] = {name: project_json(cfg) for name, cfg in sorted(ASCEND_TOPOLOGY_PRESETS.items())}
    if want_quant:
        from mindie_agent.sim.catalog.quant import QUANTIZATION_PRESETS
        from mindie_agent.sim.compose.inputs import _QUANT_ALIASES
        presets: list[JsonValue] = list(sorted(QUANTIZATION_PRESETS))
        out["quant"] = {
            "presets": presets,
            "aliases": dict(sorted(_QUANT_ALIASES.items())),
            "cache_dtypes": ["bf16", "fp16", "fp8_e4m3", "fp8", "int8", "c8"],
        }
    return out


def _estimate_solve_candidates(args: argparse.Namespace) -> int:
    opts: _FleetOptions = args
    from mindie_agent.sim.compose import DEFAULT_RANKS_PER_NODE
    from mindie_agent.sim.sweep.pd import _dp_choices_for_candidate, _parallel_width_grid

    # Use a one-node estimate when no fleet size is supplied. Count the base
    # PP/TP/DP grid before model-specific pruning and optional search axes.
    devices = opts.num_devices
    if devices is None:
        devices = opts.ranks_per_node or DEFAULT_RANKS_PER_NODE
    devices = max(1, devices)
    widths = _parallel_width_grid(devices)
    layers = opts.layers or devices
    return sum(
        len(_dp_choices_for_candidate(devices, pp * tp, widths=widths, pinned={}))
        for pp in widths if pp <= layers
        for tp in widths if pp * tp <= devices
    )


def _dispatch_solve(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    opts: _SolveOptions = args
    if opts.deployment is None:
        raise CliUsageError("solve requires --deployment")
    # The shipping solver currently propagates deadlines through the active
    # context. Keep candidate evaluation in-process so that context reaches it.
    # The CLI owns environment validation and its typed deadline.
    with (
        simulation_run(args, _estimate_solve_candidates(args), heartbeat=False, serial=True) as execution,
        temporary_environment(**{SIM_BUDGET_ENV: None}),
    ):
        result = _run_solve(args, tracker, execution.workers)
        cov = result.get("coverage_receipt")
        if isinstance(cov, dict) and cov.get("status") == "deadline_exceeded":
            completed = _integer(cov.get("realized_evals", 0))
            unresolved = _integer(cov.get("unresolved_candidates", 0))
            total = max(completed + unresolved, execution.candidate_count, completed + 1)
            cov.update({
                "status": "partial_budget_exceeded",
                "budget_exceeded": True,
                "completed_candidates": completed,
                "total_candidates": total,
                "budget_s": execution.budget_s,
                "elapsed_s": monotonic() - execution.started,
                "c11_active": execution.c11_active,
                "best_feasible_so_far": result.get("recommended_deployment"),
                "remediation": "Increase --budget-s or narrow the candidate search.",
            })
            result["status"] = "partial_budget_exceeded"
            result["budget_exceeded"] = True
            result["domain_outcome"] = "partial"
            result["error_code"] = "SIM_BUDGET_EXHAUSTED"
        return result


def _run_solve(args: argparse.Namespace, tracker: ProgressTracker, workers: int) -> _PlainObject:
    opts: _SolveOptions = args
    from mindie_agent.sim.public.reporting import solve_deployment
    if opts.spec_method is not None:
        raise CliUsageError("solve does not support --spec-method")
    plan_path = opts.rewrite_plan
    rewrite_plan = _read_mapping(plan_path) if plan_path else None
    compare_track = opts.compare_track
    target_track = opts.target_track
    if compare_track is not None:
        compare_track = compare_track.strip()
        if compare_track not in _CANONICAL_STACK_TRACKS:
            raise ModelingError(f"invalid_stack_track:{compare_track!r}")
    if target_track is not None:
        target_track = target_track.strip()
        if target_track not in _CANONICAL_STACK_TRACKS:
            raise ModelingError(f"invalid_stack_track:{target_track!r}")
    tracker.stage("evaluate_cases", item=opts.model, items_total=1)
    solved = solve_deployment(
        opts.model,
        opts.hardware,
        admission_mode=opts.admission_mode,
        num_devices=opts.num_devices,
        prompt_tokens=opts.prompt_tokens,
        output_tokens=opts.output_tokens,
        tpot_slo_ms=opts.tpot_slo_ms,
        ttft_slo_ms=opts.ttft_slo_ms,
        mtp_tokens=opts.mtp_tokens,
        mtp_accept=opts.mtp_accept,
        kv_pooling=opts.kv_pooling,
        deployment=opts.deployment,
        quant=opts.quant,
        kv_cache_dtype=opts.kv_cache_dtype,
        indexer_kv_dtype=opts.indexer_kv_dtype,
        topology_preset=opts.topology_preset,
        ranks_per_node=opts.ranks_per_node,
        layers=opts.layers,
        max_sequences_per_dp=opts.max_sequences_per_dp,
        ablate_prs=bool(opts.ablate_prs),
        pool_dram_ratio=opts.pool_dram_ratio,
        pool_ssd_ratio=float(opts.pool_ssd_ratio or DEFAULT_POOL_RATIO),
        pool_prefix_hit_ratio=float(opts.pool_prefix_hit_ratio or DEFAULT_POOL_RATIO),
        ddr_bw_gbps=opts.ddr_bw_gbps,
        ssd_bw_gbps=opts.ssd_bw_gbps,
        kv_transfer_bw_gbps=_kv_transfer_gbps(opts),
        raw_eager=bool(opts.raw_eager),
        runtime_stack=opts.stack,
        xlsx_path=opts.xlsx,
        trace_path=opts.trace,
        compare_track=compare_track,
        target_track=target_track,
        mode=str(opts.mode or "modeling"),
        rewrite_plan=rewrite_plan,
        granted_workers=workers,
        max_concurrency=opts.max_concurrency, arrival_rps=opts.arrival_rps,
    )
    result = _report_object(project_json(solved))
    bindings = result.get("resolved_deployment_bindings")
    if _stdout_only(args) and bindings:
        from mindie_agent.sim.public.workflow_launch import render_stack_launch_config

        binding = _record_list(bindings, "expected resolved deployment bindings")[0]
        stack = binding["stack_id"]
        if not isinstance(stack, str):
            raise ModelingError("expected a deployment stack ID")
        launch = _report_object(project_json(render_stack_launch_config(result, stack=stack)))
        verification: _PlainObject = {
            key: launch[key] for key in ("codec_verified", "launch_status", "warnings") if key in launch
        }
        verification["verified_in_memory"] = True
        result["launch_verification"] = verification
    tracker.advance(item=opts.model)
    return result


_ObservedSteps = Mapping[str, Mapping[str, _PlainObject]]
_StepAccuracyTier = Literal["tier1_single_op_2pct", "tier2_in_domain_step_6pct", "tier3_blind_ood_12pct"]


class _StudyOptions(TypedDict, total=False):
    level: str
    serving: bool
    top_families: int
    include_submission: bool
    max_evaluations: int
    observed_steps: _ObservedSteps | None
    accuracy_tier: _StepAccuracyTier
    admission_mode: SimulationAdmissionMode


class _Study(Protocol):
    def __call__(
        self, candidates: list[_PlainObject], probes: list[_PlainObject], /, *,
        primitives: PrimitiveStore | None, tracker: ProgressTracker, **options: Unpack[_StudyOptions],
    ) -> _PlainObject: ...


def _is_observed_steps(value: PlainJsonValue) -> TypeGuard[_ObservedSteps]:
    return isinstance(value, dict) and all(
        isinstance(probes, dict) and all(isinstance(probe, dict) for probe in probes.values())
        for probes in value.values()
    )


def _study_options(value: PlainJsonValue) -> _StudyOptions:
    error = "study manifest requires an options object with study options"
    options = _plain_mapping(value, error)
    result: _StudyOptions = {}
    for name, item in options.items():
        match name, item:
            case "admission_mode", str(mode):
                result["admission_mode"] = SimulationAdmissionMode(mode)
            case "level", str(level):
                result["level"] = level
            case "serving", bool(serving):
                result["serving"] = serving
            case "top_families", int(top_families) if type(top_families) is int:
                result["top_families"] = top_families
            case "include_submission", bool(include_submission):
                result["include_submission"] = include_submission
            case "max_evaluations", int(max_evaluations) if type(max_evaluations) is int:
                result["max_evaluations"] = max_evaluations
            case "observed_steps", None:
                result["observed_steps"] = None
            case "observed_steps", _ if _is_observed_steps(item):
                result["observed_steps"] = item
            case "observed_steps", dict():
                raise ValueError("study_observed_steps_require_candidate_probe_mapping")
            case "accuracy_tier", "tier1_single_op_2pct" | "tier2_in_domain_step_6pct" | "tier3_blind_ood_12pct" as tier:
                result["accuracy_tier"] = tier
            case "accuracy_tier", str() if options.get("observed_steps") is None:
                # Study only consumes the tier when it has matched step observations.
                continue
            case "accuracy_tier", str():
                raise ValueError("study_observations_require_graph_level_and_step_accuracy_tier")
            case _:
                raise CliUsageError(error)
    return result


def _dispatch_study(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    from mindie_agent.sim.study import study

    manifest: str = args.manifest
    primitives: str | None = args.primitives
    packet = _plain_mapping(load_cli_json(manifest), "study manifest requires a JSON object")
    candidates = _record_list(packet.get("candidates"), "study manifest requires a nonempty candidates array of objects")
    if not candidates:
        raise CliUsageError("study manifest requires a nonempty candidates array of objects")
    probes = _record_list(packet.get("probes"), "study manifest requires a nonempty probes array of objects")
    if not probes:
        raise CliUsageError("study manifest requires a nonempty probes array of objects")
    options = _study_options(packet.get("options", {}))
    match args:
        case _Namespace(admission_mode=SimulationAdmissionMode() as mode):
            options["admission_mode"] = mode
    if any(not isinstance(row.get("case"), (str, dict)) for row in candidates):
        raise CliUsageError("study candidates require a case object or path")
    if any(not {"phase", "tokens"} <= row.keys() for row in probes):
        raise CliUsageError("study probes require phase and tokens")
    root = Path(manifest).resolve().parent
    candidates = [
        {**row, "case": read_json(root / path)} if isinstance(path := row["case"], str) else row
        for row in candidates
    ]
    evaluate: _Study = study
    with PrimitiveStore(primitives) if primitives else nullcontext(None) as store:
        return evaluate(candidates, probes, primitives=store, tracker=tracker, **options)


def _dispatch_core_analysis(args: argparse.Namespace) -> _CliPayload:
    cmd: str = args.command
    if cmd == "call":
        declaration_path: str = args.declaration
        case_path: str = args.case
        declaration = read_json(declaration_path)
        if not isinstance(declaration, dict):
            raise ModelingError("call_declaration_requires_mapping")
        result: _PlainObject = evaluate_prediction_call(
            args, normalize_json_object(_read_mapping(case_path)), declaration,
        )
        return result
    if cmd == "compare-calls":
        from mindie_agent.sim.observations.captures import compare_calls
        from mindie_agent.sim.observations.comparison import Report, call_observations

        case_path = args.case
        protocol_path: str = args.protocol
        root: str = args.root
        include_submission: bool = args.include_submission
        submission_path: str | None = args.submission
        max_predictions: int = args.max_predictions
        max_conditions: int = args.max_conditions
        protocol = _read_mapping(protocol_path)

        def read_observations(_: Mapping[str, _T], /, *, root: str | Path) -> Iterator[Report]:
            return call_observations(protocol, root=root)

        report = compare_calls(
            _read_mapping(case_path),
            protocol,
            root=root,
            include_submission=include_submission,
            submission=_read_mapping(submission_path) if submission_path else None,
            max_predictions=max_predictions,
            max_conditions=max_conditions,
            historical_reader=read_observations,
        )
        return _report_object(project_json(report))
    if cmd == "accuracy":
        from mindie_agent.sim.observations.comparison import accuracy_report

        packet_path: str = args.packet
        return accuracy_report(_read_mapping(packet_path))
    if cmd in {"graph", "operators"}:
        from mindie_agent.sim.prediction.operator_analysis import operator_costs, target_graphs

        opts: _GraphOptions = args
        raw = _read_mapping(opts.case)
        _reject_diagnostic(raw)
        case = parse_case(raw)
        graphs = target_graphs(
            case, phase=opts.phase, tokens=opts.tokens, context=opts.context,
            sequences=opts.sequences, scope=opts.scope,
            media_tokens_per_sequence=opts.media_tokens_per_sequence,
            draft_prepare=opts.draft_prepare,
            apply_body_defaults=opts.apply_body_defaults,
        )
        geometry = {
            "graph_scope": opts.scope,
            "tokens_per_sequence": opts.tokens,
            "sequences_per_replica": opts.sequences,
            "draft_prepare": opts.draft_prepare,
            "deployment_scope": "first_independent_dp_cohort",
        }
        if cmd == "operators":
            return _report_object(project_json({**operator_costs(case, graphs), **geometry}))

        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        inputs = {"analysis_input": opts.input_ready_ms} if opts.scope == "body" else None
        exported = (
            _export_structure_sidecar(opts, case, Path(opts.export_structure))
            if opts.export_structure else {}
        )
        with PrimitiveStore(opts.primitives) if opts.primitives else nullcontext(None) as store:
            graph = CanonicalOriginSpine.evaluate_graph_costs(
                case, graphs, primitives=store, external_inputs=inputs,
                input_ready_ms=opts.input_ready_ms, include_submission=opts.include_submission,
                replay_scope=opts.replay_scope, isolated=not opts.skip_isolated,
                trace_limit=opts.event_limit,
            )
        return _report_object(project_json({
            **graph,
            "phase": opts.phase,
            "context": opts.context,
            **geometry,
            "media_tokens_per_sequence": opts.media_tokens_per_sequence,
            "execution_geometry": {
                "phase": opts.phase,
                "tokens": opts.tokens,
                "context": opts.context,
                "sequences": opts.sequences,
                "scope": opts.scope,
                "media_tokens_per_sequence": opts.media_tokens_per_sequence,
                "draft_prepare": opts.draft_prepare,
            },
            **exported,
        }))
    if cmd == "inspect":
        case_path = args.case
        return _inspect_case(_read_mapping(case_path))
    return None


def _json_value_complete(value: PlainJsonValue, suffix: str, eof: bool) -> bool:
    # A number may continue across a chunk boundary.
    numeric = type(value) in (int, float)
    if numeric and suffix and suffix in ".eE0123456789":
        if eof or suffix.isdecimal():
            raise CliUsageError("invalid JSON number")
        return False
    return eof or not numeric or bool(suffix)


def _iter_json_values_stream(path: Path) -> Iterator[PlainJsonValue]:
    """Read successive JSON values, including values spanning multiple lines."""
    if path.stat().st_size > MAX_CLI_JSON_BYTES:
        raise CliUsageError("JSON input exceeds 50 MiB budget")
    def bad_constant(token: str) -> None:
        raise CliUsageError(f"non-finite JSON constant: {token}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise CliUsageError("non-finite JSON number")
        return value

    decoder = json.JSONDecoder(parse_constant=bad_constant, parse_float=finite_float)
    chunk_size = 64 * 1024
    try:
        with path.open(encoding="utf-8-sig") as stream:
            buffer = stream.read(chunk_size)
            eof = len(buffer) < chunk_size
            while buffer or not eof:
                buffer = buffer.lstrip(" \t\r\n")
                parse_error = None
                if buffer:
                    try:
                        decoded: tuple[PlainJsonValue, int] = decoder.raw_decode(buffer)
                        value, end = decoded
                    except json.JSONDecodeError as exc:
                        parse_error = exc
                    else:
                        if _json_value_complete(value, buffer[end:end + 1], eof):
                            yield value
                            buffer = buffer[end:]
                            continue
                if eof:
                    if parse_error is not None:
                        raise CliUsageError("invalid JSON input at end of stream") from parse_error
                    break
                chunk = stream.read(chunk_size)
                eof = len(chunk) < chunk_size
                buffer += chunk
    except (ValueError, RecursionError) as exc:
        raise CliUsageError("invalid JSON input") from exc


class _SampleOptions(TypedDict):
    duration_ms: float
    run_id: str
    repeat_index: int
    source: str
    split: NotRequired[str]


def _sample_options(sample: _PlainObject) -> _SampleOptions:
    match sample:
        case {"duration_ms": float() | int() as duration, "run_id": str(run_id),
              "repeat_index": int(repeat_index), "source": str(source), **extra}:
            result: _SampleOptions = {
                "duration_ms": duration, "run_id": run_id,
                "repeat_index": repeat_index, "source": source,
            }
            match extra:
                case {"split": str(split)} if len(extra) == 1:
                    result["split"] = split
                case _ if extra:
                    raise CliUsageError("unexpected primitive sample fields")
            return result
        case _:
            raise CliUsageError("primitive sample requires duration, run ID, repeat index, and source")


def _dispatch_observations(args: argparse.Namespace) -> _CliPayload:
    cmd: str = args.command
    if cmd == "observations":
        from mindie_agent.sim.observations.captures import ObservationIndex

        index_path: str = args.index
        directories: list[str] = args.scan
        profiler: str | None = args.attach_profiler
        pattern: str | None = args.find
        with ObservationIndex(index_path) as index:
            for directory in directories:
                index.scan(directory)
            if profiler:
                index.attach_profiler_catalogue(profiler)
            return index.find_sources(pattern) if pattern else index.inventory()
    if cmd == "profiler-rows":
        from itertools import islice

        from mindie_agent.sim.observations.captures import ProfilerCatalogue, profiler_rows

        source: str = args.source
        limit: int = args.limit
        after: str | None = args.after
        if Path(source).suffix == ".csv":
            return list(islice(profiler_rows(source), min(1000, limit)))
        with ProfilerCatalogue(source) as catalog:
            return list(catalog.variants(limit=limit, after=after))
    if cmd == "validate":
        from mindie_agent.sim.observations.captures import compare, service_observation

        prediction: str = args.prediction
        observation: str = args.observation
        boundary: str = args.boundary
        return _report_object(project_json(compare(
            _read_mapping(prediction), service_observation(observation), boundary=boundary,
        )))
    if cmd == "calibrate":
        verb: str = args.calibration_verb
        store_path: str = args.store
        if verb == "record":
            samples: str = args.samples
            with PrimitiveStore(store_path, writable=True) as store:
                for value in _iter_json_values_stream(Path(samples)):
                    sample = _plain_mapping(value, "expected a primitive sample object")
                    key = PrimitiveKey.from_mapping(_plain_mapping(sample.pop("key"), "expected a primitive key object"))
                    store.record(key, **_sample_options(sample))
                return store.inventory()
        if verb == "bind-profiler":
            from mindie_agent.sim.observations.captures import import_profiler

            catalogue: str = args.catalogue
            bindings: str = args.bindings
            with PrimitiveStore(store_path, writable=True) as store:
                return _report_object(project_json(
                    import_profiler(catalogue, store, _iter_json_values_stream(Path(bindings)))
                ))
    return None


class _ComposeCliOptions(TypedDict, total=False):
    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    pcp: int | None
    dcp: int | None
    num_devices: int | None
    ranks_per_node: int | None
    layers: int | None
    n_routed_experts: int | None
    num_experts_per_tok: int | None
    prompt_tokens: int | None
    output_tokens: int | None
    concurrency: int | None
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    max_model_len: int | None
    mtp_proposal_tokens: int | None
    aic_count: int | None
    aiv_count: int | None
    memory_bytes: int | None
    block_size: int | None
    prefix_tokens: int
    redundant_experts_per_rank: int
    mtp_acceptance_length: float | None
    ttft_slo_ms: float | None
    tpot_slo_ms: float | None
    hbm_peak_bytes_per_s: float | None
    mte2_ceiling_bytes_per_s: float | None
    hbm_efficiency: float | None
    mte2_efficiency: float | None
    sp: bool | None
    va_recommended: bool | None
    engram_cpu_offload: bool | None
    multistream_overlap_shared_expert: bool | None
    enable_shared_expert_dp: bool | None
    recover_ssm: bool | None
    async_scheduling: bool
    raw_eager: bool
    require_scenario: bool
    quant: str | None
    graph_capture_mode: str | None
    spec_method: str | None
    parallel: str | None
    deployment: str | None
    role: str | None
    topology_preset: str | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    collective_startup_mode: str | None
    runtime_stack: str | None
    matrix_compute_policy: str
    prefix_cache_mode: str
    prefix_read_mode: str
    homogeneous_graph_reuse: str
    prefix_cache_key: str
    feature_track: str
    hardware_derivation: _PlainObject | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]


def _is_compose_options(value: Mapping[str, _CliPayload]) -> TypeGuard[_ComposeCliOptions]:
    if value.keys() - _ComposeCliOptions.__annotations__.keys():
        return False
    for name, item in value.items():
        match name, item:
            case ("prefix_tokens" | "redundant_experts_per_rank", int()):
                continue
            case ("async_scheduling" | "raw_eager" | "require_scenario", bool()):
                continue
            case ("sp" | "va_recommended" | "engram_cpu_offload" | "multistream_overlap_shared_expert" | "enable_shared_expert_dp" | "recover_ssm", None | bool()):
                continue
            case ("matrix_compute_policy" | "prefix_cache_mode" | "prefix_read_mode" | "homogeneous_graph_reuse" | "prefix_cache_key" | "feature_track", str()):
                continue
            case ("quant" | "graph_capture_mode" | "spec_method" | "parallel" | "deployment" | "role" | "topology_preset" | "kv_cache_dtype" | "indexer_kv_dtype" | "collective_startup_mode" | "runtime_stack", None | str()):
                continue
            case ("optimizations" | "exclude_optimizations", Sequence() as options) if all(isinstance(option, str) for option in options):
                continue
            case ("hardware_derivation", None | dict()):
                continue
            case ("hbm_efficiency" | "mte2_efficiency", None):
                continue
            case ("hbm_efficiency" | "mte2_efficiency", bool()):
                raise ModelingError(f"efficiency_curve_invalid:{item!r}")
            case ("hbm_efficiency" | "mte2_efficiency", int() | float()):
                continue
            case ("hbm_efficiency" | "mte2_efficiency", _):
                raise ModelingError(f"efficiency_curve_invalid:{item!r}")
            case ("mtp_acceptance_length" | "ttft_slo_ms" | "tpot_slo_ms" | "hbm_peak_bytes_per_s" | "mte2_ceiling_bytes_per_s", None | int() | float()):
                continue
            case (
                "tp" | "dp" | "ep" | "pp" | "pcp" | "dcp" | "num_devices" | "ranks_per_node"
                | "layers" | "n_routed_experts" | "num_experts_per_tok" | "prompt_tokens" | "output_tokens"
                | "concurrency" | "max_num_seqs" | "max_num_batched_tokens" | "max_model_len"
                | "mtp_proposal_tokens" | "aic_count" | "aiv_count" | "memory_bytes" | "block_size",
                None | int(),
            ):
                continue
        raise CliUsageError(f"invalid compose option: {name}")
    return True


def _dispatch_compose(args: argparse.Namespace, tracker: ProgressTracker) -> dict[str, _CliPayload]:
    from mindie_agent.sim.compose import compose_case

    from .options import compose_case_kwargs

    model: str | None = args.model
    hardware: str | None = args.hardware
    if not model:
        raise ValueError("compose_requires_model")
    tracker.stage("build_topology", item=model, items_total=1)
    compose_options = _report_object(project_json(compose_case_kwargs(args)))
    if not _is_compose_options(compose_options):
        raise CliUsageError("unexpected compose options")
    mode: SimulationAdmissionMode = args.admission_mode
    language_model_only: bool = args.language_model_only
    result = compose_case(
        model=model, hardware=hardware or "a3", admission_mode=mode,
        language_model_only=language_model_only, **compose_options,
    )
    tracker.advance(item=model)
    return {**result}


def _read_json_report(path: str | None, loader: Callable[[TextIO], _T]) -> _T | None:
    if not path:
        return None
    with _metadata_path(path).open(encoding="utf-8-sig") as stream:
        return loader(stream)


def _load_durations(stream: TextIO) -> Mapping[str, float]:
    durations: Mapping[str, float] = json.load(stream)
    return durations


def _load_pmu(stream: TextIO) -> Mapping[str, Mapping[str, float]]:
    pmu: Mapping[str, Mapping[str, float]] = json.load(stream)
    return pmu


def _dispatch_compose_and_efficiency(args: argparse.Namespace) -> _CliPayload:
    cmd: str = args.command
    if cmd == "feature-tracks":
        from mindie_agent.sim.compose import FeatureTrackComposeOptions
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        opts: _FeatureTrackOptions = args
        ft_kw: FeatureTrackComposeOptions = dict(
            tp=opts.tp or 1, dp=opts.dp or 1, ep=opts.ep or 1,
            pp=opts.pp or 1, pcp=opts.pcp or 1, dcp=opts.dcp or 1,
            num_devices=opts.num_devices, ranks_per_node=opts.ranks_per_node,
            layers=opts.layers, quant=opts.quant,
            kv_cache_dtype=opts.kv_cache_dtype,
            indexer_kv_dtype=opts.indexer_kv_dtype,
            topology_preset=opts.topology_preset,
            mtp_proposal_tokens=opts.mtp_tokens or 0, spec_method=opts.spec_method,
        )
        if opts.mtp_accept is not None:
            ft_kw["mtp_acceptance_length"] = float(opts.mtp_accept)
        result = CanonicalOriginSpine.compare_feature_tracks(
            opts.model, opts.hardware,
            runtime_stack=(opts.stack_manifest or opts.stack),
            phase=opts.phase, tokens=opts.tokens, context=opts.context,
            sequences=opts.sequences, scope=opts.scope,
            ablate_prs=bool(opts.ablate_prs), admission_mode=opts.admission_mode,
            **ft_kw,
        )
        return _report_object(project_json(result))
    if cmd == "efficiency":
        from mindie_agent.sim.prediction.network.analysis import (
            analyze_network_efficiency,
            fit_case_roofline_regimes,
        )

        geometry: _EfficiencyOptions = args
        case_data = _read_mapping(geometry.case)
        _reject_diagnostic(case_data)
        if geometry.fit_targets:
            base = analyze_network_efficiency(
                case_data, phase=geometry.phase, tokens=geometry.tokens,
                context=geometry.context, sequences=geometry.sequences, scope=geometry.scope,
                admission_mode=geometry.admission_mode,
            )
            regimes: _PlainObject = fit_case_roofline_regimes(case_data, baseline_analysis=base)
            return _report_object(project_json({
                **base,
                "baseline_analysis": base,
                "fitted_roofline_regimes": regimes["fitted_regimes"],
                "schema": "mindie-sim.efficiency/1",
            }))
        return _report_object(project_json(analyze_network_efficiency(
            case_data, phase=geometry.phase, tokens=geometry.tokens,
            context=geometry.context, sequences=geometry.sequences, scope=geometry.scope,
            observed_durations_ms=_read_json_report(geometry.observed_durations, _load_durations),
            pmu_by_op=_read_json_report(geometry.pmu, _load_pmu),
            run_graph=not geometry.skip_graph, admission_mode=geometry.admission_mode,
        )))
    return None


def _dispatch_reconciliation(args: argparse.Namespace) -> JsonObject:
    from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime

    return require_reconciliation_runtime().reconcile_case_from_cli_args(args)


class _GoldenCommand(TypedDict):
    name: str
    cmd: str
    description: NotRequired[str]
    setup: NotRequired[list[str]]


def _quickstart(as_json: bool) -> _PlainObject:
    from .report import run_quickstart_command

    guide: _PlainObject = _report_object(project_json(run_quickstart_command(argparse.Namespace(emit_json=True))))
    aliases: dict[str, str] = {}
    for alias in ("a5", "a5-pod", "a3", "a2"):
        resolved = resolve_ascend_sku(alias)
        if resolved is None:
            raise ModelingError(f"quickstart_hardware_alias_unknown:{alias}")
        aliases[alias] = f"{resolved[0]} ({', '.join(ascend_sku_aliases(alias))})"
    guide["hardware_aliases"] = dict(aliases)
    report = (
        "mindie sim report --hardware a3 --deployment-mode colocated "
        f"--admission-mode {SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value} "
        "--dp 1 --tp 1 --ep 1 --context 32 --output-tokens 4 --concurrency 1 --tpot-ms 100 "
        "--spec-tokens 0 --lang en --no-xlsx --no-trace"
    )
    model = "--model qwen3-8b"
    plan = {
        "schema": "mindie-rewrite-plan/2",
        "base_graph_sha256": "95bc5020438e7bf16f04b3506523f5ef28a5bd4a5333c0674990418fc458f259",
        "framing_sha256": "5ab2d8c2a7c2f873d2b746f8d2118feff31b5202feccd40a71fe877cbd276971",
        "edits": [],
    }
    config = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 1024,
        "intermediate_size": 2048, "num_hidden_layers": 1, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 32768,
        "max_position_embeddings": 4096, "torch_dtype": "bfloat16", "tie_word_embeddings": True, "qkv_bias": False,
    }
    golden_commands: list[_GoldenCommand] = [
        {"name": "zero_config_modeling_report", "cmd": f"{report} {model} --out-dir ./out"},
        {
            "name": "pass2_agent_rewrite_plan",
            "description": "Apply the supplied empty rewrite plan to the same model and workload.",
            "setup": ["mkdir -p ./out", f"printf '%s\\n' {shlex.quote(json.dumps(plan))} > ./out/plan.json"],
            "cmd": f"{report} {model} --rewrite-plan ./out/plan.json --out-dir ./out/rewrite",
        },
        {
            "name": "strict_simulation_mode",
            "cmd": f"{report} {model} --mode simulation --compare-track shipping --target-track proposed --out-dir ./out/strict",
        },
        {
            "name": "audit_launch_script",
            "description": "Create a launch script for static inspection.",
            "setup": [
                "printf '%s\\n' 'vllm serve Qwen/Qwen3-8B --tensor-parallel-size 1 --max-model-len 4096' > ./serve.sh",
            ],
            "cmd": f"{report} --mode simulation --from-script ./serve.sh --out-dir ./out/launch",
        },
        {
            "name": "blind_box_hf_config",
            "description": "Write a small Hugging Face model configuration for a config-only evaluation.",
            "setup": [
                "mkdir -p ./my_hf_model",
                f"printf '%s\\n' {shlex.quote(json.dumps(config))} > ./my_hf_model/config.json",
            ],
            "cmd": f"{report} --mode simulation --model ./my_hf_model/config.json --out-dir ./out/config",
        },
    ]
    guide["golden_commands"] = plain_json_value(project_json(golden_commands))
    workflow = [
        "Run the modeling report and read the agent brief in ./out.",
        "Use a rewrite plan bound to the same graph and workload, then run the second report with --rewrite-plan.",
        "Use --mode simulation for bound operators or --mode modeling to evaluate the target ceiling.",
    ]
    guide["agent_2_pass_loop"] = list(workflow)
    prerequisites = (
        "Run in a writable working directory with mindie on PATH. The setups use a POSIX shell. "
        "The examples explicitly run in uncertified structural probe mode."
    )
    guide["prerequisites"] = prerequisites
    if not as_json:
        lines = ["# MindIE-Sim Quickstart", "", prerequisites, "", "## Golden commands", ""]
        for item in golden_commands:
            title = item["name"].replace("_", " ").capitalize()
            lines.extend((f"### {title}", ""))
            if "description" in item:
                lines.extend((item["description"], ""))
            lines.extend(("```bash", *item.get("setup", []), item["cmd"], "```", ""))
        lines.extend(("## Hardware aliases", ""))
        lines.extend(f"- {name}: {description}" for name, description in aliases.items())
        lines.extend(("", "## Default auto_va quantization", ""))
        lines.extend(f"- {description}" for description in _plain_mapping(guide["quant_defaults_auto_va"], "expected quickstart quantization defaults").values())
        lines.extend(("", "## Two-pass agent workflow", ""))
        lines.extend(f"{index}. {description}" for index, description in enumerate(workflow, 1))
        guide["_stdout_markdown"] = "\n".join(lines)
    return guide


def _dispatch_case_export(args: argparse.Namespace) -> _PlainObject:
    from .export import (
        _CaseArguments,
        _evaluate_export_arm,
        _EvaluationOptions,
        _export_destinations,
        _ExportArguments,
        _publish_exports,
        _read_bounded_json_object,
    )

    case_args: _CaseArguments = args
    flags: _ExportArguments = args
    mode: SimulationAdmissionMode = args.admission_mode
    if case_args.context is None:
        raise CliUsageError("export requires explicit --context")
    destinations = _export_destinations(args)
    raw = _read_bounded_json_object(case_args.case, "case")
    _reject_diagnostic(raw, mode)
    request = StepRequest(
        case_args.phase, case_args.tokens, case_args.context, case_args.sequences, case_args.scope, admission_mode=mode,
    )
    options: _EvaluationOptions = {}
    after = None
    if flags.command == "export-xlsx":
        options = {
            "weight_quant": flags.weight_quant, "cache_dtype": flags.cache_dtype,
            "engram_host_offload": flags.engram_offload,
        }
        if flags.compare_case:
            compared = _read_bounded_json_object(flags.compare_case, "compare_case")
            _reject_diagnostic(compared)
            after = _evaluate_export_arm(compared, request, flags.observations_after, **options)
        elif flags.observations_after:
            raise CliUsageError("--observations-after requires --compare-case")
    before = _evaluate_export_arm(raw, request, flags.observations, **options)
    return _report_object(project_json(_publish_exports(args, before, after, destinations)))


def _dispatch(args: argparse.Namespace) -> _CliPayload:
    cmd: str = args.command
    if cmd == "headroom":
        return _dispatch_headroom(args)
    if cmd == "screen":
        from mindie_agent.sim.public.workflow_screen import run_screen

        return _report_object(project_json(run_screen(args)))
    if cmd == "quickstart":
        emit_json: bool = args.emit_json
        return _quickstart(emit_json)
    if cmd == "export" and (budget := explicit_budget(args)) is not None:
        from mindie_agent.sim.optimization.framework_solver import COMPARISON_STARTED_MONO
        from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO

        started = monotonic()
        # Origin projection and publication can run between engine polls.
        deadline = Deadline(started + budget, cleanup_grace_s=10.0)
        work_deadline = deadline.deadline_monotonic - min(deadline.cleanup_grace_s, budget / 2)
        active = ACTIVE_DEADLINE_MONO
        previous = active.get()
        token = active.set(Slot.of(min(previous.value, work_deadline) if previous.present else work_deadline))
        comparison_token = COMPARISON_STARTED_MONO.set(started)
        try:
            exported: _PlainObject = _report_object(project_json(run_export_command(args)))
            return exported
        finally:
            COMPARISON_STARTED_MONO.reset(comparison_token)
            active.reset(token)
    if cmd in {"export-trace", "export-xlsx"}:
        return _dispatch_case_export(args)
    if cmd in EXPORT_COMMANDS:
        exported = _report_object(project_json(run_export_command(args)))
        return exported
    if cmd == "matrix":
        plan_only: bool = args.plan_only
        if plan_only:
            args = copy(args)
            args.allow_slow_local = True
        matrix: _PlainObject = _report_object(project_json(run_matrix_command(args)))
        return matrix
    if cmd in {"reconcile", "diff-trace"}:
        return _plain_object(_dispatch_reconciliation(args))
    if cmd == "diff-campaigns":
        from mindie_agent.sim.reconciliation import diff_campaigns

        baseline: str = args.baseline
        candidate: str = args.candidate
        return diff_campaigns(baseline, candidate)
    if cmd == "catalog":
        return _dispatch_catalog(args)
    if cmd == "sla":
        return _dispatch_sla(args)
    if cmd in SKU_COMMANDS:
        run_sku: Callable[[argparse.Namespace], _PlainObject] = run_sku_command
        return run_sku(args)
    if cmd in ONBOARDING_COMMANDS:
        onboarding: _PlainObject = _report_object(project_json(run_onboarding_command(args)))
        return onboarding
    if cmd == "build-accel":
        from mindie_agent.sim.prediction.runtime.accel_build import build_accel

        force: bool = args.force
        check: bool = args.check
        return build_accel(force=bool(force), check_only=bool(check))
    for handler in (_dispatch_sdk, _dispatch_core_analysis, _dispatch_observations, _dispatch_compose_and_efficiency):
        result = handler(args)
        if result is not None:
            return result
    raise ValueError("unknown_command")


def _report_progress(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    model: str | None = args.model
    script: str | None = args.from_script
    item = model or script or "report"
    tracker.stage("evaluate_cases", item=item, items_total=1)
    result: _PlainObject = _report_object(project_json(run_export_command(args)))
    tracker.advance(item=item)
    return result


def _onboard_progress(args: argparse.Namespace, tracker: ProgressTracker) -> _PlainObject:
    stage: str = args.stage
    tracker.stage("evaluate_cases", item=stage, items_total=1)
    result: _PlainObject = _report_object(project_json(run_onboarding_command(args)))
    tracker.advance(item=stage)
    return result


_PROGRESS_COMMANDS: dict[str, Callable[[argparse.Namespace, ProgressTracker], _ProgressPayload]] = {
    "solve": _dispatch_solve, "sweep": _dispatch_sweep, "optimize": _dispatch_optimize,
    "study": _dispatch_study, "compose": _dispatch_compose, "report": _report_progress,
    "onboard-sku": _onboard_progress,
}


def _stdout_only(args: argparse.Namespace) -> bool:
    match args:
        case _Namespace(stdout_only=True):
            return True
        case _:
            return False


def _progress_output_dir(args: argparse.Namespace) -> Path | None:
    if _stdout_only(args):
        return None
    match args:
        case _Namespace(out_dir=(str() | Path()) as directory) if directory:
            return Path(directory)
        case _Namespace(output=(str() | Path()) as output) if output:
            pass
        case _Namespace(output_jsonl=(str() | Path()) as output) if output:
            pass
        case _Namespace(checkpoint_jsonl=(str() | Path()) as output) if output:
            pass
        case _Namespace(xlsx=(str() | Path()) as output) if output:
            pass
        case _Namespace(trace=(str() | Path()) as output) if output:
            pass
        case _:
            return None
    parent = Path(output).parent
    return parent if parent != Path(".") else None


def _progress_item(args: argparse.Namespace) -> str:
    match args:
        case _Namespace(model=(str() | Path()) as model) if model:
            return str(model)
        case _Namespace(case=(str() | Path()) as case_path) if case_path:
            return str(case_path)
        case _Namespace(manifest=(str() | Path()) as manifest) if manifest:
            return str(manifest)
        case _:
            return ""


def dispatch(
    args: argparse.Namespace, /, *, on_tracker: Callable[[ProgressTracker], None] | None = None,
) -> _CliPayload:
    """Execute one parsed command namespace and return its report payload."""
    cmd: str = args.command
    command = _PROGRESS_COMMANDS.get(cmd)
    if command is None:
        return _dispatch(args)
    tracker = ProgressTracker("sim", cmd, out_dir=_progress_output_dir(args), emit_stderr=progress_stderr())
    if on_tracker is not None:
        on_tracker(tracker)
    with tracker:
        tracker.stage("load_model", item=_progress_item(args))
        result = command(args, tracker)
        tracker.stage("materialize_receipt", carry_items=True)
        if (result.get("status") == "failed" or result.get("ok") is False
                or (cmd == "study" and result.get("status") == "partial")):
            tracker.fail(str(result.get("error") or result.get("reason") or "Simulation returned a failed receipt"))
    if tracker.directory is not None and cmd != "compose":
        timings: dict[str, PlainJsonValue] = dict(tracker.stage_timings_ms())
        result["dfx_stage_timings_ms"] = timings
    return result


__all__ = [
    "CliUsageError",
    "MAX_CLI_JSON_BYTES",
    "dispatch",
    "emit",
    "load_cli_json",
    "read_json",
]
