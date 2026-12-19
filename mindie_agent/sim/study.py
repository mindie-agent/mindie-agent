# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite candidate studies built on the canonical origin spine.

[Role] Connect operator screening, graph composition and serving constraints.
[Invariants] Costs keep their boundaries. Rankings compare declared equal work,
  never different models or cohort sizes. No observation is required to run.
  Invalid candidates remain failed records and never become zero-cost winners.
[Timeouts & Locks] Sequential evaluation; retain compact summaries, not graphs.
[Side-Effect Policy] Pure local simulation. No files, devices or external jobs.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256
from typing import Protocol, TypeAlias, TypedDict

from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import ProgressTracker
from mindie_agent.sim.ir.origin_receipt import StepSummaryMetrics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.disaggregated.serving import _pd_cases
from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonTree,
    JsonValue,
    PlainJsonValue,
    is_wire_null,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)

from .cohort_accuracy import (
    TIER2_IN_DOMAIN_STEP,
    TIER3_BLIND_OOD,
    StepObservation,
    exposed_step_us,
    grade_step_cohort,
)
from .coverage import model_coverage
from .hub.spine import CanonicalOriginSpine
from .prediction.network import attribution
from .schema.common import ModelingError
from .schema.device_input import merge_device_inputs
from .schema.model import LayerPlan, ModelSpec
from .schema.operators import operator_choice
from .schema.parallel import (
    _CP_PHASES,
    _CP_PLAN_ALIASES,
    PARALLEL_AXIS_ALIASES,
    PARALLEL_SWITCHES,
    ParallelSpec,
)
from .schema.runtime_contracts import Case, reject_diagnostic_case
from .schema.step import Phase, Scope, StepRequest

_StudyRow: TypeAlias = dict[str, JsonTree]
_CandidateInput: TypeAlias = Mapping[str, JsonTree | Case]
_ObservedSteps: TypeAlias = Mapping[str, Mapping[str, StepObservation | Mapping[str, JsonTree]]]


class _StudyOptions(TypedDict, total=False):
    """Keyword-only options forwarded by the callable study module."""

    level: str
    serving: bool
    primitives: PrimitiveStore | None
    top_families: int
    include_submission: bool
    max_evaluations: int
    tracker: ProgressTracker | None
    observed_steps: _ObservedSteps | None
    accuracy_tier: AccuracyTier
    admission_mode: SimulationAdmissionMode

_PARALLEL_ALIAS_GROUPS = (
    ("tp", "tensor_parallel_size"),
    ("dp", "data_parallel_size"),
    ("pp", "pipeline_parallel_size"),
    ("ep", "expert_parallel_size"),
    ("cp", "dcp", "decode_context_parallel_size"),
    ("pcp", "prefill_context_parallel_size"),
    ("cp_plan", "context_parallel_plan"),
    ("external_dp", "external_data_parallel_size"),
)


def _case_key(case: Case) -> str:
    rt = case.runtime
    return _fingerprint({
        "machine": case.machine.to_dict(), "model": case.model.to_dict(),
        "workload": case.workload.to_dict(), "slo": case.slo.to_dict(),
        "runtime": {
            "parallel": rt.parallel.to_dict(), "max_num_seqs": rt.max_num_seqs,
            "max_num_batched_tokens": rt.max_num_batched_tokens, "max_model_len": rt.max_model_len,
            "kv_block_size": rt.kv_block_size, "graph_capture_mode": rt.graph_capture_mode,
            "async_scheduling": rt.async_scheduling, "stack_impl": rt.stack_impl, "stack_version": rt.stack_version,
            "submission": project_json(rt.submission), "kernels": project_json(rt.kernels),
            "admission": project_json(rt.admission),
        },
    })


def _fingerprint(value: JsonTree) -> str:
    return sha256(json.dumps(plain_json_value(project_json(value)), sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _merge(base: JsonObject, updates: JsonObject) -> JsonObject:
    """Mappings merge recursively; sequences and scalars replace explicitly."""
    result = deepcopy(base)
    for key, value in updates.items():
        previous = result.get(key)
        result[key] = (_merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict)
                       else deepcopy(value))
    return result


def _model_identity(case: Case) -> str:
    model = plain_json_object(case.model.to_dict())
    model.pop("name", None)
    model.pop("metadata", None)
    cov = case.model.coverage
    if cov.status == "partial":
        model["coverage_identity"] = {
            "model_coverage": cov.status,
            "unmodeled_features": list(cov.unmodeled_features),
            "degraded_submodules": list(cov.degraded_submodules),
            "unrecognized_config_fields": list(cov.unrecognized_config_fields),
            "unconsumed_config_fields": list(cov.unconsumed_config_fields),
            "declared_quantization": case.model.lowering_hints.declared_quant_method,
            "source_model_type": case.model.source_model_type,
        }
    return _fingerprint(model)


def _hf_model(model: JsonObject) -> bool:
    return "layer_plans" not in model and any(
        key in model for key in ("model_type", "architectures", "text_config", "hf_config"))


def _hf_fields(base: JsonObject, updates: JsonObject) -> JsonObject:
    """Apply aliases using this native config's spelling, without rewriting it."""
    from .catalog.hf_config import ALIASES
    result = deepcopy(updates)
    for field, aliases in ALIASES.items():
        names = (field, *aliases)
        supplied = [name for name in names if name in updates]
        if not supplied:
            continue
        value = updates[supplied[0]]
        if any(updates[name] != value for name in supplied[1:]):
            raise ValueError("ambiguous_hf_override_aliases:" + field)
        for name in supplied:
            result.pop(name, None)
        # Native adapters may consume a family-specific spelling. Existing
        # synonymous declarations receive the same explicit update.
        targets = [name for name in names if name in base] or [field]
        for name in targets:
            result[name] = deepcopy(value)
    return result


def _hf_override(base: JsonObject, updates: JsonObject) -> JsonObject:
    """Model overrides describe the text body even when HF wraps its config."""
    base, updates = deepcopy(base), _hf_fields(base, updates)
    wrapper = next((key for key in ("hf_config", "text_config") if key in base), None)
    if wrapper is None:
        return _merge(base, updates)
    if wrapper == "hf_config":
        # Existing simulator overrides remain at their explicit outer boundary;
        # do not move a new value under an older outer value that still wins.
        normalized: JsonObject = {}
        for key, value in updates.items():
            canonical = next(iter(ModelSpec.canonicalize_fields({key: value})))
            normalized[canonical if canonical in base else key] = value
        updates = normalized
        if "quantization" in updates and "quant" not in updates:
            base.pop("quant", None)
        elif "quant" in updates and "quantization" not in updates:
            base.pop("quantization", None)
    outer = ({"name", "quant", "quantization", "metadata", "auxiliary", "layer_overrides"}
             if wrapper == "hf_config" else {"name", "vision_config", "architectures"})
    if wrapper == "hf_config":
        outer.update(key for key in base if key != wrapper)
    body = {key: value for key, value in updates.items() if key not in outer | {wrapper}}
    nested = wire_mapping(updates.get(wrapper, {}), "study_model_overrides_require_mapping")
    overlap = body.keys() & nested.keys()
    if overlap:
        raise ValueError("ambiguous_hf_override_paths:" + ",".join(sorted(overlap)))
    result = _merge(base, {key: value for key, value in updates.items() if key in outer})
    result[wrapper] = _hf_override(wire_mapping(base[wrapper], "study_model_requires_mapping"), {**body, **nested})
    return result


class _NamedField(Protocol):
    @property
    def name(self) -> str: ...


def _case_input(raw: JsonObject, *, hf_model: bool = False) -> JsonObject:
    """Canonicalize aliases before merging a partial candidate override."""
    result = deepcopy(raw)
    if "model" in result and not hf_model:
        model = wire_mapping(result["model"], "study_model_requires_mapping")
        if not _hf_model(model):
            result["model"] = ModelSpec.canonicalize_fields(model)
    if "machine" in result:
        machine = wire_mapping(result["machine"], "study_machine_requires_mapping")
        if "device" in machine:
            machine["device"] = merge_device_inputs(wire_mapping(machine["device"], "study_device_requires_mapping"))
        for field in ("devices", "dies"):
            if field in machine:
                machine[field] = [
                    merge_device_inputs(wire_mapping(device, "study_device_requires_mapping"))
                    for device in wire_array(machine[field], "study_devices_require_array")
                ]
    runtime = result.get("runtime")
    if isinstance(runtime, dict):
        parallel_fields: Sequence[_NamedField] = fields(ParallelSpec)
        parallel_keys = {field.name for field in parallel_fields} | set(PARALLEL_AXIS_ALIASES) | set(PARALLEL_SWITCHES)
        existing_par = runtime.get("parallel")
        parallel: dict[str, JsonValue] = dict(existing_par) if isinstance(existing_par, dict) else {}
        for key in parallel_keys:
            if key in runtime:
                parallel[key] = runtime.pop(key)
        if parallel:
            runtime["parallel"] = parallel
    return result


def _reconcile_parallel_override(raw_parallel: JsonObject, upd_parallel: JsonObject) -> None:
    """Clear conflicting parallel aliases and stale derived CP plan keys before merge."""
    for group in _PARALLEL_ALIAS_GROUPS:
        present = [key for key in group if key in upd_parallel]
        if present:
            for key in group:
                if key not in present:
                    raw_parallel.pop(key, None)
    if ("ep" in upd_parallel or "expert_parallel_size" in upd_parallel) and (
        "enable_expert_parallel" not in upd_parallel
    ):
        raw_parallel.pop("enable_expert_parallel", None)
    elif upd_parallel.get("enable_expert_parallel") is False and not (
        "ep" in upd_parallel or "expert_parallel_size" in upd_parallel
    ):
        raw_parallel.pop("ep", None)
        raw_parallel.pop("expert_parallel_size", None)
    upd_has_plan = "cp_plan" in upd_parallel or "context_parallel_plan" in upd_parallel
    upd_has_phase = "prefill_cp_plan" in upd_parallel or "decode_cp_plan" in upd_parallel
    upd_has_dsa = "enable_dsa_cp" in upd_parallel
    if upd_has_plan:
        for phase_key in ("prefill_cp_plan", "decode_cp_plan"):
            if phase_key not in upd_parallel:
                raw_parallel.pop(phase_key, None)
        if not upd_has_dsa:
            raw_parallel.pop("enable_dsa_cp", None)
    elif upd_has_phase:
        base_plan = raw_parallel.get("cp_plan", raw_parallel.get("context_parallel_plan"))
        resolved = _CP_PLAN_ALIASES.get(str(base_plan or "").strip().lower())
        if resolved is not None and resolved in _CP_PHASES:
            base_prefill, base_decode = _CP_PHASES[resolved]
            raw_parallel.setdefault("prefill_cp_plan", base_prefill)
            raw_parallel.setdefault("decode_cp_plan", base_decode)
        raw_parallel.pop("cp_plan", None)
        raw_parallel.pop("context_parallel_plan", None)
        if not upd_has_dsa:
            raw_parallel.pop("enable_dsa_cp", None)
    elif upd_has_dsa:
        for key in ("cp_plan", "context_parallel_plan", "prefill_cp_plan", "decode_cp_plan"):
            raw_parallel.pop(key, None)


def _override_case(raw: JsonObject, updates: JsonObject) -> JsonObject:
    hf = _hf_model(wire_mapping(raw.get("model", {}), "study_model_requires_mapping"))
    raw, updates = _case_input(raw), _case_input(updates, hf_model=hf)
    model = wire_mapping(raw.get("model", {}), "study_model_requires_mapping")
    changes = wire_mapping(updates.get("model", {}), "study_model_overrides_require_mapping")
    if hf and "model" in updates:
        changes = _hf_override(model, changes)
        updates["model"] = changes
    if model.get("layer_plans") and "layer_plans" not in changes:
        fields_in_plan: Sequence[_NamedField] = fields(LayerPlan)
        plan_fields = {field.name for field in fields_in_plan} | {"layers", "mla"}
        shadowed = {key for key in changes.keys() & plan_fields if changes[key] != model.get(key)}
        if shadowed:
            raise ValueError("study_override_requires_explicit_layer_plans:" +
                             ",".join(sorted(shadowed)))
    raw_runtime, upd_runtime = raw.get("runtime"), updates.get("runtime")
    raw_parallel = raw_runtime.get("parallel") if isinstance(raw_runtime, dict) else None
    upd_parallel = upd_runtime.get("parallel") if isinstance(upd_runtime, dict) else None
    if isinstance(raw_parallel, dict) and isinstance(upd_parallel, dict):
        _reconcile_parallel_override(raw_parallel, upd_parallel)
    result = _merge(raw, updates)
    if hf and "model" in updates:
        # _hf_override already resolved the complete model. A second merge
        # would resurrect a replaced representation declaration.
        result["model"] = updates["model"]
    return result


def _summarize_operators(rows: Sequence[JsonValue], total: float, top: int, *, isolated: bool) -> _StudyRow:
    duration_field = "isolated_ms" if isolated else "duration_ms"
    families: dict[tuple[str, str], tuple[int, float]] = {}
    implementations: dict[tuple[str, str], tuple[int, float]] = {}
    work: dict[str, int | float] = {}
    calibration: set[str] = set()
    occurrences = 0
    for value in rows:
        row = wire_mapping(value, "study_operator_row_invalid")
        op = wire_mapping(row["operator"], "study_operator_invalid")
        count = wire_integer(row["occurrences"], "study_occurrences_invalid")
        duration = wire_number(row["total_ms"], "study_operator_duration_invalid")
        occurrences += count
        family = str(op["family"]), str(op["recipe"])
        prior_count, prior_duration = families.get(family, (0, 0.0))
        families[family] = prior_count + count, prior_duration + duration
        implementation = str(row["program"]), str(op.get("source_boundary", ""))
        prior_count, prior_duration = implementations.get(implementation, (0, 0.0))
        implementations[implementation] = prior_count + count, prior_duration + duration
        basis = wire_mapping(row["basis"], "study_operator_basis_invalid")
        calibration.add(str(basis["calibration"]))
        for field in ("flops", "vector_ops", "hbm_bytes", "link_bytes"):
            magnitude = op[field]
            if not isinstance(magnitude, (int, float)):
                raise ModelingError(f"study_operator_work_invalid:{field}")
            work[field] = work.get(field, 0) + magnitude * count
    def duration_order(item: tuple[tuple[str, str], tuple[int, float]]) -> float:
        return -item[1][1]

    ranked = sorted(families.items(), key=duration_order)
    top_rows: list[_StudyRow] = []
    cumulative = 0.0
    for (family_name, recipe), (count, duration) in ranked[:top]:
        cumulative += duration
        top_rows.append({
            "family": family_name, "recipe": recipe, "occurrences": count,
            duration_field: duration, "share": duration / total if total else 0,
            "cumulative_share": cumulative / total if total else 0,
        })
    return {
        "operator_sum_ms": total,
        "operator_occurrences": occurrences,
        "physical_groups": len(rows), "work": dict(work),
        "family_count": len(ranked), "top_families": top_rows,
        "omitted_family_cost_ms": sum(duration for _, (_, duration) in ranked[top:]),
        "implementations": [
            {"program": program, "source_boundary": boundary, "occurrences": count, duration_field: duration}
            for (program, boundary), (count, duration) in implementations.items()
        ],
        "calibration": sorted(calibration),
        "interpretation": ("isolated_cost_concentration_not_graph_sensitivity_or_measured_error" if isolated
                           else "operator_duration_concentration_in_canonical_graph"),
    }


def _probe(
    case: Case, probe: JsonObject, *, level: str, primitives: PrimitiveStore | None,
    top: int, include_submission: bool, admission_mode: SimulationAdmissionMode, tracker: ProgressTracker | None = None,
) -> tuple[_StudyRow, StepSummaryMetrics | None]:
    allowed = {"id", "phase", "tokens", "context", "sequences",
               "scope", "media_tokens_per_sequence", "apply_body_defaults"}
    unknown = probe.keys() - allowed
    if unknown:
        raise ValueError("unknown_study_probe_fields:" + ",".join(sorted(unknown)))
    if not {"phase", "tokens"} <= probe.keys():
        raise ValueError("study_probe_requires_phase_and_tokens")
    geometry: JsonObject = {key: probe[key] for key in
                ("phase", "tokens", "context", "sequences", "scope", "media_tokens_per_sequence", "apply_body_defaults")
                if key in probe}
    geometry.setdefault("sequences", 1)
    geometry.setdefault("context", 0)
    geometry.setdefault("scope", "model")
    if tracker is not None:
        tracker.stage("lower_subgraph", carry_items=True)
    if "apply_body_defaults" in geometry and geometry["apply_body_defaults"] is False:
        raise ModelingError("canonical_study_body_default_override_unavailable")
    media = geometry.get("media_tokens_per_sequence", JsonNull.NULL)
    phase: Phase = operator_choice(str(geometry["phase"]),
                            ("prefill", "decode", "denoise_step", "text_encode", "vae_decode", "vision_encode"))
    scope: Scope = operator_choice(str(geometry["scope"]), ("model", "body"))
    sequences = wire_integer(geometry["sequences"], "study_probe_sequences_invalid")
    tokens = wire_integer(geometry["tokens"], "study_probe_tokens_invalid")
    context = wire_integer(geometry["context"], "study_probe_context_invalid")
    request = StepRequest(
        phase=phase, tokens=tokens, context=context, scope=scope, sequences=sequences, admission_mode=admission_mode,
        media_tokens_per_sequence=(EMPTY_SLOT if is_wire_null(media) else
                                   Slot.of(wire_integer(media, "study_probe_media_tokens_invalid"))),
    )
    from .frontend.driver import compile_logical_step
    from .resolve.case_input import case_request_to_resolved_step

    del primitives
    step = case_request_to_resolved_step(case, request)
    compiled = compile_logical_step(step)
    plan = compiled.physical_plan
    if tracker is not None:
        tracker.stage("evaluate_cases", carry_items=True)
    from .resolve.deployment import deployment_primitives

    built = compiled.build_result
    spine = CanonicalOriginSpine.from_deployment(built.deployment, deployment_primitives(step.scenario), resource_fusion=False)
    receipt = spine.evaluate(plan, scope=built.request.scope)
    replicas = tuple(replica for replica, _ in compiled.verified_program.graph.nodes_by_rank)
    cal_mode = receipt.hardware_env.primitive_binding.mode
    operator_rows: list[JsonValue] = [
        {
            "operator": {
                "op_id": kernel.occurrence_key[-1], "family": kernel.family, "recipe": kernel.implementation_id,
                "flops": kernel.compute_ops, "vector_ops": kernel.vector_ops,
                "hbm_bytes": kernel.hbm_total_bytes, "link_bytes": kernel.link_bytes,
            },
            "program": kernel.implementation_id,
            "basis": {"calibration": cal_mode},
            "occurrences": 1,
            "duration_ms": kernel.duration_us / 1000.0,
            "isolated_ms": kernel.duration_us / 1000.0,
            "total_ms": kernel.duration_us / 1000.0,
        }
        for kernel in receipt.kernels
    ]
    total = sum(kernel.duration_us for kernel in receipt.kernels) / 1000.0
    is_graph = level == "graph"
    step_summary = receipt.summary if is_graph else None
    graph: _StudyRow | None
    if step_summary is not None:
        device_span_ms = step_summary.step_span_us / 1000.0
        boundary = "host_result_ready" if include_submission else "device_span"
        duration = device_span_ms
        if include_submission and plan.execution_envelope.present:
            sub = plan.execution_envelope.value.runner_schedule.submission
            duration += sub.scheduler_ms + sub.completion_ms
        graph = {
            "duration_ms": device_span_ms,
            "boundary": "canonical_origin_step", "plan_mode": "reselected_case",
            "replay": {"duration_ms": duration, "boundary": boundary},
            "physical_plan_sha256": receipt.physical_plan_sha256, "receipt_sha256": receipt.receipt_sha256,
            "fits_hbm": receipt.memory.fits_hbm,
            "bounds": {"resource_ms": step_summary.l_star_resource_cut_us / 1000.0,
                       "critical_path_ms": step_summary.l_star_critical_path_us / 1000.0},
            "exposed_us": exposed_step_us(step_summary),
            "idle_or_wait_ns": step_summary.idle_or_wait_ns,
        }
    else:
        graph = None
        boundary, duration = "sum_of_isolated_device_programs", total
    summary = _summarize_operators(operator_rows, total, top, isolated=not is_graph)
    logical_work: _StudyRow = {
        "model": _model_identity(case),
        "phase": geometry["phase"], "tokens_per_sequence": geometry["tokens"],
        "context": geometry["context"], "scope": geometry["scope"],
        "sequences_in_cohort": sequences * max(1, len(replicas)),
        "media_tokens_per_sequence": geometry.get("media_tokens_per_sequence"),
        "routing": case.runtime.routing,
    }
    return {
        "status": "modeled", "geometry": geometry, "replicas": list(replicas),
        "admission_mode": receipt.admission_mode.value, "provenance_tier": receipt.provenance_tier.value,
        **normalize_json_object(model_coverage(case.model)),
        "deployment_scope": "first_independent_dp_cohort",
        "physical_devices": max(1, len(replicas)) * case.runtime.parallel.tp *
                            case.runtime.parallel.pp * case.runtime.parallel.pcp,
        "logical_work": logical_work, "workload_key": _fingerprint(logical_work),
        "operators": summary, "graph": graph,
        "operator_isolation": None if is_graph else "per_replica",
        "operator_isolation_signature": None if is_graph else "",
        "boundary": boundary,
        "duration_ms": duration,
    }, step_summary


def _work_total(row: _StudyRow) -> float:
    operators = row.get("operators")
    if not isinstance(operators, Mapping):
        return 0.0
    work = operators.get("work")
    if not isinstance(work, Mapping):
        return 0.0
    return sum(float(value) for value in work.values()
               if isinstance(value, (int, float)) and not isinstance(value, bool))


def _normalize_ranking_row(row: _StudyRow) -> _StudyRow:
    """Reject positive-work rows whose modeled duration is zero, negative or non-finite."""
    if row.get("status") != "modeled":
        return row
    try:
        value = row.get("duration_ms")
        duration = float(value) if isinstance(value, (int, float, str)) else float("nan")
    except (TypeError, ValueError):
        duration = float("nan")
    work = _work_total(row)
    row["work_total"] = work
    if not math.isfinite(duration):
        reason = "invalid_nonfinite_duration"
    elif duration < 0.0:
        reason = "invalid_negative_duration"
    elif duration == 0.0 and work > 0.0:
        reason = "invalid_zero_duration_with_positive_work"
    else:
        reason = None
    if reason is not None:
        row["status"] = "invalid"
        row["invalid_reason"] = reason
        row["error"] = reason
        row["rankable"] = False
        return row
    row["ranking_duration_ms"] = duration
    row["rankable"] = True
    if duration == 0.0:
        row["zero_work_noop"] = work <= 0.0
    return row


def _rankings(evaluations: Sequence[_StudyRow]) -> list[_StudyRow]:
    groups: dict[tuple[str, str, str, str | None, str | None], list[_StudyRow]] = {}
    for row in evaluations:
        row = _normalize_ranking_row(row)
        if row["status"] != "modeled":
            continue
        isolation = row["operator_isolation"]
        signature = row["operator_isolation_signature"]
        key = (str(row["probe"]), str(row["workload_key"]), str(row["boundary"]),
               None if isolation is None else str(isolation), None if signature is None else str(signature))
        groups.setdefault(key, []).append(row)
    result: list[_StudyRow] = []
    for (probe, workload, boundary, isolation, signature), members in groups.items():
        ranked = [row for row in members if not row.get("zero_work_noop")]
        if not ranked:
            ranked = members
        ordered = sorted(ranked, key=_ranking_duration)
        best = _ranking_duration(ordered[0])
        result.append({
            "probe": probe, "workload_key": workload, "boundary": boundary,
            "operator_isolation": isolation,
            "operator_isolation_signature": signature,
            "plan_selection": "reselected_case_per_candidate",
            "status": "ranked" if len(ordered) > 1 else "single_candidate",
            "winner": ordered[0]["candidate"],
            "candidates": [{
                "candidate": row["candidate"], "duration_ms": duration,
                "physical_devices": row["physical_devices"],
                "ratio_to_fastest": duration / best if best else (1 if duration == 0 else None),
            } for row in ordered for duration in (_ranking_duration(row),)],
        })
    return result


def _ranking_duration(row: _StudyRow) -> float:
    duration = row["ranking_duration_ms"]
    if not isinstance(duration, (int, float)):
        raise ModelingError("study_ranking_duration_invalid")
    return float(duration)


def _study_observations(
    observed_steps: _ObservedSteps,
    candidate_ids: set[str],
    probe_ids: set[str],
) -> dict[tuple[str, str], StepObservation]:
    observations: dict[tuple[str, str], StepObservation] = {}
    for candidate_id, observed_probes in observed_steps.items():
        if not isinstance(observed_probes, Mapping):
            raise ValueError("study_observed_steps_require_candidate_probe_mapping")
        if candidate_id not in candidate_ids or observed_probes.keys() - probe_ids:
            raise ValueError("study_observation_target_unknown")
        for probe_id, observation in observed_probes.items():
            if isinstance(observation, Mapping):
                if observation.keys() != {"step_span_us", "exposed_us"}:
                    raise ValueError("study_observation_requires_step_span_us_and_exposed_us")
                observed = normalize_json_object(observation)
                exposed = wire_mapping(observed["exposed_us"], "invalid_observed_exposed_us")
                observation = StepObservation(
                    wire_number(observed["step_span_us"], "invalid_observed_step_span"),
                    {kind: wire_number(value, "invalid_observed_exposed_us") for kind, value in exposed.items()},
                )
            if not isinstance(observation, StepObservation):
                raise ValueError("study_observation_requires_step_observation")
            observations[candidate_id, probe_id] = observation
    return observations


def _study_ids(items: Sequence[_CandidateInput], kind: str) -> tuple[str, ...]:
    ids: list[str] = []
    for item in items:
        identity = item.get("id")
        if not isinstance(identity, str) or not identity:
            raise ValueError(f"study_{kind}_requires_nonempty_id")
        ids.append(identity)
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate_study_{kind}_id")
    return tuple(ids)


def study(
    candidates: Sequence[_CandidateInput], probes: Sequence[Mapping[str, JsonTree]], *,
    level: str = "operators", serving: bool = False, primitives: PrimitiveStore | None = None,
    top_families: int = 12, include_submission: bool = False, max_evaluations: int = 64,
    tracker: ProgressTracker | None = None, observed_steps: _ObservedSteps | None = None,
    accuracy_tier: AccuracyTier = TIER2_IN_DOMAIN_STEP,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> dict[str, PlainJsonValue]:
    """Evaluate explicit candidate cases and named geometry probes sequentially.

    Candidates are {id, case, overrides?}; probes are {id, phase, tokens, ...}.
    Cases are mappings or parsed Case records. The CLI resolves file references.
    Serving uses each case's actual workload, separately from synthetic probes.
    For graph accuracy, pass matched observations keyed by candidate and then
    probe. Tier 3 requires the caller to supply blind holdout observations.
    """
    for item in (*candidates, *probes):
        if isinstance(item, Case):
            reject_diagnostic_case(item)
    admission_mode = SimulationAdmissionMode(admission_mode)
    if level not in {"operators", "graph"}:
        raise ValueError("study_level_requires_operators_or_graph")
    if include_submission and level != "graph":
        raise ValueError("study_submission_requires_graph_level")
    if not candidates or not probes or top_families < 1:
        raise ValueError("study_requires_candidates_probes_and_positive_family_limit")
    if len(candidates) * (len(probes) + int(serving)) > max_evaluations:
        raise ValueError("study_evaluation_budget_exceeded")
    candidate_ids = _study_ids(candidates, "candidate")
    probe_ids = _study_ids(probes, "probe")
    probe_inputs = tuple(normalize_json_object(probe) for probe in probes)
    observations: dict[tuple[str, str], StepObservation] = {}
    if observed_steps is not None:
        if not isinstance(observed_steps, Mapping):
            raise ValueError("study_observed_steps_require_candidate_probe_mapping")
        if level != "graph" or accuracy_tier not in (TIER2_IN_DOMAIN_STEP, TIER3_BLIND_OOD):
            raise ValueError("study_observations_require_graph_level_and_step_accuracy_tier")
        observations = _study_observations(
            observed_steps, set(candidate_ids), set(probe_ids),
        )
    matched_steps: dict[tuple[str, str], tuple[StepSummaryMetrics, StepObservation]] = {}
    evaluations: list[_StudyRow] = []
    candidate_rows: list[_StudyRow] = []
    total = len(candidates) * (len(probes) + int(serving))
    for candidate_index, (name, candidate) in enumerate(zip(candidate_ids, candidates, strict=True)):
        done = candidate_index * (len(probes) + int(serving))
        if tracker is not None:
            tracker.stage("build_topology", item=name, items_total=total, items_done=done)
        try:
            unknown = [key for key in candidate if key not in ("id", "case", "overrides")]
            if unknown:
                raise ValueError("unknown_study_candidate_fields:" + ",".join(sorted(unknown)))
            if "case" not in candidate:
                raise ValueError("study_candidate_requires_case")
            raw = candidate["case"]
            overrides = candidate.get("overrides")
            if overrides:
                if not isinstance(raw, dict):
                    raise ValueError("study_overrides_require_mapping_case")
                raw = _override_case(normalize_json_object(raw), normalize_json_object(overrides))
            pd_input: JsonObject | None = None
            pd_prefill: Case | None = None
            if isinstance(raw, Case):
                case = raw
            else:
                declared = normalize_json_object(raw)
                if "pools" in declared:
                    pd_input = declared
                    pool_cases = _pd_cases(declared, apply_defaults=False)
                    pd_prefill, case = pool_cases["prefill"], pool_cases["decode"]
                else:
                    case = parse_case(declared)
            reject_diagnostic_case(case)
        except ValueError as exc:
            candidate_rows.append({"id": name, "status": "failed", "error": str(exc)})
            evaluations.extend({"candidate": name, "probe": probe_id, "status": "failed",
                                "error": str(exc), "stage": "case"} for probe_id in probe_ids)
            if tracker is not None:
                tracker.advance(item=name, count=len(probes) + int(serving))
            continue
        entry: _StudyRow = {
            "id": name, "status": "modeled",
            "case_key": _case_key(case) if pd_input is None else _fingerprint(pd_input),
            **normalize_json_object(model_coverage(case.model)),
            "parallel": plain_json_object(case.runtime.parallel.to_dict()),
            "independent_cohorts": len(CanonicalOriginSpine.resolve_cohorts(case.runtime.parallel, case.machine)),
        }
        if tracker is not None:
            tracker.stage("evaluate_cases", carry_items=True)
        for probe_id, probe in zip(probe_ids, probe_inputs, strict=True):
            probe_label = f"{name}/{probe_id}"
            if tracker is not None:
                tracker.item(probe_label)
            step_summary = None
            try:
                row, step_summary = _probe(
                    case, probe, level=level, primitives=primitives, top=top_families,
                    include_submission=include_submission, admission_mode=admission_mode, tracker=tracker,
                )
            except ValueError as exc:
                row = {"status": "failed", "stage": level, "error": str(exc)}
                entry["status"] = "partial"
            row = _normalize_ranking_row(row)
            if row.get("status") != "modeled":
                entry["status"] = "partial"
            key = (name, probe_id)
            if step_summary is not None and row["status"] == "modeled" and key in observations:
                matched_steps[key] = (step_summary, observations[key])
            evaluations.append({"candidate": name, "probe": probe_id, **row})
            if tracker is not None:
                tracker.advance(item=probe_label)
        if serving:
            serving_label = f"{name}/serving"
            if tracker is not None:
                tracker.item(serving_label)
            try:
                if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING:
                    raise ModelingError("serving_replay_requires_uncertified_structural_probe")
                if pd_input is None or pd_prefill is None:
                    if case.runtime.stack_context.deployment_role == "pd_disaggregated":
                        raise ModelingError("study_pd_serving_requires_pool_and_connector_declarations")
                    raise ModelingError("study_serving_requires_sim_frontend")
                from .resolve.deployment import read_case_contract

                contract = read_case_contract(
                    pd_prefill, StepRequest("prefill", 1, 1, 1, scope="model", admission_mode=admission_mode),
                )
                transfer = contract.lowering_plan.scheduling.pd_kv_transfer
                result = wire_mapping(project_json(CanonicalOriginSpine.predict_pd(
                    pd_input, primitives=primitives, admission_mode=admission_mode,
                    transfer_spec=transfer.value if transfer.present else None,
                )), "study_pd_report_invalid")
                execution = wire_mapping(result["execution"], "study_pd_execution_invalid")
                serving_details: _StudyRow = {
                    key: execution[key] for key in ("connector", "pd_handoffs", "handoff_bytes")
                }
                request_rows = [
                    wire_mapping(item, "study_serving_request_invalid")
                    for item in wire_array(result["requests"], "study_serving_requests_invalid")
                ]
                entry["serving"] = {
                    "status": result["status"], "boundary": result["metric_boundary"],
                    **normalize_json_object(model_coverage(case.model)),
                    "metrics": result["metrics"], "memory": result["memory"],
                    **serving_details,
                    "failed_requests": [
                        {key: row[key] for key in ("request_id", "status", "reason") if key in row}
                        for row in request_rows if row["status"] != "served"
                    ],
                }
            except ValueError as exc:
                entry["status"] = "partial"
                entry["serving"] = {"status": "failed", "error": str(exc)}
            if tracker is not None:
                tracker.advance(item=serving_label)
        candidate_rows.append(entry)
    if tracker is not None:
        tracker.stage("rank_pareto", carry_items=True)
    succeeded = sum(row["status"] == "modeled" for row in evaluations)
    failures = any(row["status"] != "modeled" for row in candidate_rows)
    rankings = _rankings(evaluations)
    report: _StudyRow = {
        "schema": "mindie-sim.study/1",
        "coverage_summary": {
            "complete_candidates": sum(row.get("model_coverage") == "complete" for row in candidate_rows),
            "partial_candidates": sum(row.get("model_coverage") == "partial" for row in candidate_rows),
        },
        "status": ("partial" if succeeded else "failed") if failures else "completed",
        "level": level, "evaluations": evaluations, "candidates": candidate_rows,
        "evaluation_boundary": {
            "plan_selection": "reselected_case_per_candidate",
            "comparison": "one_complete_candidate_graph_per_ranked_row",
            "fixed_plan_counterfactual": (
                f"{attribution.__name__.removeprefix('mindie_agent.sim.')}.evaluate_resource_counterfactual"
            ),
        },
        "rankings": rankings,
        "summary": {"modeled": succeeded, "failed": len(evaluations) - succeeded,
                    "candidate_count": len(candidates), "probe_count": len(probes),
                    "evaluations": [
                        {key: row[key] for key in ("candidate", "probe", "status", "boundary",
                                                  "duration_ms", "error") if key in row}
                        for row in evaluations
                    ],
                    "winners": [
                        {key: ranking[key] for key in ("probe", "workload_key", "boundary", "winner")}
                        for ranking in rankings
                    ]},
        "invalid_evaluations": sum(row.get("status") == "invalid" for row in evaluations),
        "interpretation": {
            "rankings": "predicted_order_within_equal_declared_work_not_measured_accuracy_or_global_optimum",
            "serving": "actual_case_requests_and_slo_separate_from_probe_device_costs",
            "validation": "accuracy_grades_do_not_change_prediction_rankings",
        },
    }
    if observed_steps is not None:
        missing = sorted(observations.keys() - matched_steps.keys())
        verdict, buckets = grade_step_cohort(accuracy_tier, () if missing else matched_steps.values())
        report["law5"] = {
            "matched_steps": len(matched_steps),
            "missing_predictions": [{"candidate": candidate, "probe": probe} for candidate, probe in missing],
            "verdict": project_json(verdict) if verdict is not None else None,
            "exposed_buckets": {
                bucket: {
                    "measured_mape_pct": grade.measured_mape_pct,
                    "unexpected_nonzero": grade.unexpected_nonzero,
                    "passed": grade.passed,
                }
                for bucket, grade in buckets.items()
            },
            "passed": verdict is not None and verdict.passed and all(grade.passed for grade in buckets.values()),
        }
    return plain_json_object(normalize_json_object(report))
