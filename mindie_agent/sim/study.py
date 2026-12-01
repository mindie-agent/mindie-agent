# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite candidate studies built from the ordinary public modeling paths.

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
from collections import Counter
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256

from mindie_agent.core.dfx_progress import ProgressTracker

from .coverage import model_coverage
from .prediction.api import predict
from .prediction.execution.dispatch import cohorts
from .prediction.graph_analysis import graph_costs
from .prediction.network.analysis import attribute_program
from .prediction.operator_analysis import operator_costs, target_graphs
from .prediction.operators.recipe_book import recipe_book_from_mapping
from .prediction.structure import parse_case
from .schema.case import Software
from .schema.device_input import merge_device_inputs
from .schema.model import LayerPlan, ModelSpec
from .schema.parallel import (
    _CP_PHASES,
    _CP_PLAN_ALIASES,
    PARALLEL_AXIS_ALIASES,
    PARALLEL_SWITCHES,
    ParallelSpec,
)

_PARALLEL_ALIAS_GROUPS = (
    ("tp", "tensor_parallel_size"),
    ("dp", "data_parallel_size"),
    ("pp", "pipeline_parallel_size"),
    ("ep", "expert_parallel_size"),
    ("cp", "dcp", "decode_context_parallel_size"),
    ("pcp", "prefill_context_parallel_size"),
    ("cp_plan", "context_parallel_plan"),
    ("external_dp", "external_data_parallel_size"),
    ("linear_proj_tp", "kda_proj_tp"),
)


def _fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _merge(base, updates):
    """Mappings merge recursively; sequences and scalars replace explicitly."""
    result = deepcopy(base)
    for key, value in updates.items():
        result[key] = (_merge(result[key], value)
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else deepcopy(value))
    return result


def _model_identity(case):
    model = case.model.to_dict()
    model.pop("name", None)
    metadata = model.pop("metadata", {})
    if metadata.get("model_coverage") == "partial":
        model["coverage_identity"] = {key: metadata.get(key) for key in (
            "model_coverage", "unmodeled_features", "degraded_submodules",
            "unrecognized_config_fields", "unconsumed_config_fields",
            "declared_quantization", "source_model_type",
        )}
    return _fingerprint(model)


def _hf_model(model):
    return "layer_plans" not in model and any(
        key in model for key in ("model_type", "architectures", "text_config", "hf_config"))


def _hf_fields(base, updates):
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


def _hf_override(base, updates):
    """Model overrides describe the text body even when HF wraps its config."""
    base, updates = deepcopy(base), _hf_fields(base, updates)
    wrapper = next((key for key in ("hf_config", "text_config") if key in base), None)
    if wrapper is None:
        return _merge(base, updates)
    if wrapper == "hf_config":
        # Existing simulator overrides remain at their explicit outer boundary;
        # do not move a new value under an older outer value that still wins.
        normalized = {}
        for key, value in updates.items():
            canonical = next(iter(ModelSpec.canonical_fields({key: value})))
            normalized[canonical if canonical in base else key] = value
        updates = normalized
        if "quantization" in updates and "quant" not in updates:
            base.pop("quant", None)
        elif "quant" in updates and "quantization" not in updates:
            base.pop("quantization", None)
    outer = ({"name", "quant", "quantization", "metadata", "auxiliary", "layer_overrides"}
             if wrapper == "hf_config" else {"name", "vision_config", "architectures"})
    if wrapper == "hf_config":
        outer |= base.keys() - {wrapper}
    body = {key: value for key, value in updates.items() if key not in outer | {wrapper}}
    nested = updates.get(wrapper, {})
    overlap = body.keys() & nested.keys()
    if overlap:
        raise ValueError("ambiguous_hf_override_paths:" + ",".join(sorted(overlap)))
    result = _merge(base, {key: value for key, value in updates.items() if key in outer})
    result[wrapper] = _hf_override(base[wrapper], {**body, **nested})
    return result


def _case_input(raw, *, hf_model=False):
    """Canonicalize aliases before merging a partial candidate override."""
    result = deepcopy(raw)
    if "model" in result and not (hf_model or _hf_model(result["model"])):
        result["model"] = ModelSpec.canonical_fields(result["model"])
    if "machine" in result:
        machine = result["machine"]
        if "device" in machine:
            machine["device"] = merge_device_inputs(machine["device"])
        for field in ("devices", "dies"):
            if field in machine:
                machine[field] = [merge_device_inputs(device) for device in machine[field]]
    if "runtime" in result and isinstance(result["runtime"], dict):
        runtime = result["runtime"]
        parallel = Software.parallel_mapping(runtime)
        for key in ({field.name for field in fields(ParallelSpec)}
                    | set(PARALLEL_AXIS_ALIASES) | set(PARALLEL_SWITCHES)):
            runtime.pop(key, None)
        if parallel:
            runtime["parallel"] = parallel
    return result


def _reconcile_parallel_override(raw_parallel: dict, upd_parallel: dict) -> None:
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
        if resolved in _CP_PHASES:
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


def _override_case(raw, updates):
    hf = _hf_model(raw.get("model", {}))
    raw, updates = _case_input(raw), _case_input(updates, hf_model=hf)
    if hf and "model" in updates:
        updates["model"] = _hf_override(raw["model"], updates["model"])
    model, changes = raw.get("model", {}), updates.get("model", {})
    if model.get("layer_plans") and "layer_plans" not in changes:
        plan_fields = {field.name for field in fields(LayerPlan)} | {"layers", "mla"}
        shadowed = {key for key in changes.keys() & plan_fields if changes[key] != model.get(key)}
        if shadowed:
            raise ValueError("study_override_requires_explicit_layer_plans:" +
                             ",".join(sorted(shadowed)))
    raw_parallel = raw.get("runtime", {}).get("parallel") if isinstance(raw.get("runtime"), dict) else None
    upd_parallel = updates.get("runtime", {}).get("parallel") if isinstance(updates.get("runtime"), dict) else None
    if isinstance(raw_parallel, dict) and isinstance(upd_parallel, dict):
        _reconcile_parallel_override(raw_parallel, upd_parallel)
    result = _merge(raw, updates)
    if hf and "model" in updates:
        # _hf_override already resolved the complete model. A second merge
        # would resurrect a replaced representation declaration.
        result["model"] = updates["model"]
    return result


def _summarize_operators(rows, total, top):
    families, implementations, work = {}, {}, Counter()
    calibration = set()
    for row in rows:
        op, count = row["operator"], row["occurrences"]
        family_key = op["family"], op["recipe"]
        group = families.setdefault(family_key, {
            "family": op["family"], "recipe": op["recipe"],
            "occurrences": 0, "isolated_ms": 0.0,
        })
        group["occurrences"] += count
        group["isolated_ms"] += row["total_ms"]
        implementation = row["program"], op.get("source_boundary", "")
        entry = implementations.setdefault(implementation, {
            "program": implementation[0], "source_boundary": implementation[1],
            "occurrences": 0, "isolated_ms": 0.0,
        })
        entry["occurrences"] += count
        entry["isolated_ms"] += row["total_ms"]
        calibration.add(row["basis"]["calibration"])
        for field in ("flops", "vector_ops", "hbm_bytes", "link_bytes"):
            work[field] += op[field] * count
    ranked = sorted(families.values(), key=lambda row: -row["isolated_ms"])
    cumulative = 0.0
    for row in ranked:
        cumulative += row["isolated_ms"]
        row["share"] = row["isolated_ms"] / total if total else 0
        row["cumulative_share"] = cumulative / total if total else 0
    return {
        "operator_sum_ms": total,
        "operator_occurrences": sum(row["occurrences"] for row in rows),
        "physical_groups": len(rows), "work": dict(work),
        "family_count": len(ranked), "top_families": ranked[:top],
        "omitted_family_cost_ms": sum(row["isolated_ms"] for row in ranked[top:]),
        "implementations": list(implementations.values()),
        "calibration": sorted(calibration),
        "interpretation": "isolated_cost_concentration_not_graph_sensitivity_or_measured_error",
    }


def _probe(case, probe, *, level, primitives, top, include_submission, tracker=None):
    unknown = probe.keys() - {"id", "phase", "tokens", "context", "sequences",
                              "scope", "media_tokens_per_sequence", "apply_body_defaults"}
    if unknown:
        raise ValueError("unknown_study_probe_fields:" + ",".join(sorted(unknown)))
    if not {"phase", "tokens"} <= probe.keys():
        raise ValueError("study_probe_requires_phase_and_tokens")
    geometry = {key: probe[key] for key in
                ("phase", "tokens", "context", "sequences", "scope", "media_tokens_per_sequence", "apply_body_defaults")
                if key in probe}
    geometry.setdefault("sequences", 1)
    geometry.setdefault("context", 0)
    geometry.setdefault("scope", "model")
    if tracker is not None:
        tracker.stage("lower_subgraph", carry_items=True)
    graphs = target_graphs(case, **geometry)
    from .prediction.body_defaults import consume_target_declaration
    case = consume_target_declaration(case, graphs)
    book = recipe_book_from_mapping(case.runtime.kernels)
    if tracker is not None:
        tracker.stage("evaluate_cases", carry_items=True)
    if level == "graph":
        report = graph_costs(
            case, graphs, recipes=book, primitives=primitives,
            external_inputs={"analysis_input": 0} if geometry["scope"] == "body" else None,
            include_submission=include_submission,
        )
        isolated = report["isolated"]
        rows, total = isolated["operators"], isolated["operator_sum_ms"]
        graph = {
            "duration_ms": report["duration_ms"], "boundary": report["boundary"],
            "replay_scope": report["replay_scope"],
            "plan_mode": "reselected_case",
            "attribution": attribute_program(report, (report.get("isolated") or {}).get("operators")),
            "bounds": {**report["bounds"], "precedence": {
                key: value for key, value in report["bounds"]["precedence"].items()
                if key != "operators"}},
            "resources": report["resources"],
            "execution": {key: report["execution"][key]
                          for key in ("live_tasks", "live_programs", "peak_live_tasks")},
        }
    else:
        isolated = operator_costs(case, graphs, recipes=book, primitives=primitives)
        rows, total = isolated["operators"], isolated["operator_sum_ms"]
        graph = None
    summary = _summarize_operators(rows, total, top)
    logical_work = {
        "model": _model_identity(case),
        "phase": geometry["phase"], "tokens_per_sequence": geometry["tokens"],
        "context": geometry["context"], "scope": geometry["scope"],
        "sequences_in_cohort": geometry["sequences"] * len(graphs),
        "media_tokens_per_sequence": geometry.get("media_tokens_per_sequence"),
        "routing": case.runtime.routing,
    }
    return {
        "status": "modeled", "geometry": geometry, "replicas": list(graphs),
        **model_coverage(case.model),
        "deployment_scope": "first_independent_dp_cohort",
        "physical_devices": len(graphs) * case.runtime.parallel.tp *
                            case.runtime.parallel.pp * case.runtime.parallel.pcp,
        "logical_work": logical_work, "workload_key": _fingerprint(logical_work),
        "operators": summary, "graph": graph,
        "operator_isolation": (None if graph is not None else
                               isolated["cross_dp_transport_isolation"]),
        "operator_isolation_signature": (None if graph is not None else
                                         isolated["transport_isolation_signature"]),
        "boundary": graph["boundary"] if graph else "sum_of_isolated_device_programs",
        "duration_ms": graph["duration_ms"] if graph else total,
    }



def _work_total(row):
    work = ((row.get("operators") or {}).get("work") or {})
    return sum(float(value) for value in work.values()
               if isinstance(value, (int, float)) and not isinstance(value, bool))


def _normalize_ranking_row(row):
    """Reject positive-work rows whose modeled duration is zero, negative or non-finite."""
    if row.get("status") != "modeled":
        return row
    try:
        duration = float(row.get("duration_ms"))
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


def _rankings(evaluations):
    groups = {}
    for row in evaluations:
        row = _normalize_ranking_row(row)
        if row["status"] != "modeled":
            continue
        key = (row["probe"], row["workload_key"], row["boundary"],
               row["operator_isolation"], row["operator_isolation_signature"])
        groups.setdefault(key, []).append(row)
    result = []
    for (probe, workload, boundary, isolation, signature), members in groups.items():
        ranked = [row for row in members if not row.get("zero_work_noop")]
        if not ranked:
            ranked = members
        ordered = sorted(ranked, key=lambda row: row["ranking_duration_ms"])
        best = ordered[0]["ranking_duration_ms"]
        result.append({
            "probe": probe, "workload_key": workload, "boundary": boundary,
            "operator_isolation": isolation,
            "operator_isolation_signature": signature,
            "plan_selection": "reselected_case_per_candidate",
            "status": "ranked" if len(ordered) > 1 else "single_candidate",
            "candidates": [{
                "candidate": row["candidate"], "duration_ms": row["ranking_duration_ms"],
                "physical_devices": row["physical_devices"],
                "ratio_to_fastest": row["ranking_duration_ms"] / best if best else
                                    (1 if row["ranking_duration_ms"] == 0 else None),
            } for row in ordered],
        })
    return result


def study(candidates, probes, *, level="operators", serving=False, primitives=None,
          top_families=12, include_submission=False, max_evaluations=64,
          tracker: ProgressTracker | None = None):
    """Evaluate explicit candidate cases and named geometry probes sequentially.

    Candidates are {id, case, overrides?}; probes are {id, phase, tokens, ...}.
    Cases are mappings or parsed Case records. The CLI resolves file references.
    Serving uses each case's actual workload, separately from synthetic probes.
    """
    if level not in {"operators", "graph"}:
        raise ValueError("study_level_requires_operators_or_graph")
    if include_submission and level != "graph":
        raise ValueError("study_submission_requires_graph_level")
    if not candidates or not probes or top_families < 1:
        raise ValueError("study_requires_candidates_probes_and_positive_family_limit")
    if len(candidates) * (len(probes) + int(serving)) > max_evaluations:
        raise ValueError("study_evaluation_budget_exceeded")
    for items, kind in ((candidates, "candidate"), (probes, "probe")):
        if any(not isinstance(item.get("id"), str) or not item["id"] for item in items):
            raise ValueError(f"study_{kind}_requires_nonempty_id")
        if len({item["id"] for item in items}) != len(items):
            raise ValueError(f"duplicate_study_{kind}_id")
    evaluations, candidate_rows = [], []
    total = len(candidates) * (len(probes) + int(serving))
    for candidate_index, candidate in enumerate(candidates):
        name = candidate["id"]
        done = candidate_index * (len(probes) + int(serving))
        if tracker is not None:
            tracker.stage("build_topology", item=name, items_total=total, items_done=done)
        try:
            unknown = candidate.keys() - {"id", "case", "overrides"}
            if unknown:
                raise ValueError("unknown_study_candidate_fields:" + ",".join(sorted(unknown)))
            if "case" not in candidate:
                raise ValueError("study_candidate_requires_case")
            raw = candidate["case"]
            if candidate.get("overrides"):
                if not isinstance(raw, dict):
                    raise ValueError("study_overrides_require_mapping_case")
                raw = _override_case(raw, candidate["overrides"])
            case = parse_case(raw)
        except ValueError as exc:
            candidate_rows.append({"id": name, "status": "failed", "error": str(exc)})
            evaluations.extend({"candidate": name, "probe": probe["id"], "status": "failed",
                                "error": str(exc), "stage": "case"} for probe in probes)
            if tracker is not None:
                tracker.advance(item=name, count=len(probes) + int(serving))
            continue
        entry = {
            "id": name, "status": "modeled", "case_key": _fingerprint(case.to_dict()),
            **model_coverage(case.model),
            "parallel": case.runtime.parallel.to_dict(),
            "independent_cohorts": len(cohorts(case.runtime.parallel, case.machine)),
        }
        if tracker is not None:
            tracker.stage("evaluate_cases", carry_items=True)
        for probe in probes:
            item = f"{name}/{probe['id']}"
            if tracker is not None:
                tracker.item(item)
            try:
                row = _probe(case, probe, level=level, primitives=primitives,
                             top=top_families, include_submission=include_submission, tracker=tracker)
            except ValueError as exc:
                row = {"status": "failed", "stage": level, "error": str(exc)}
                entry["status"] = "partial"
            row = _normalize_ranking_row(row)
            if row.get("status") != "modeled":
                entry["status"] = "partial"
            evaluations.append({"candidate": name, "probe": probe["id"], **row})
            if tracker is not None:
                tracker.advance(item=item)
        if serving:
            item = f"{name}/serving"
            if tracker is not None:
                tracker.item(item)
            try:
                result = predict(case, primitives=primitives, trace_limit=0, event_limit=0)
                entry["serving"] = {
                    "status": result["status"], "boundary": result["metric_boundary"],
                    **model_coverage(case.model),
                    "metrics": result["metrics"], "memory": result["memory"],
                    "assumptions": result["assumptions"],
                    "failed_requests": [
                        {key: row[key] for key in ("request_id", "status", "reason")
                         if key in row} for row in result["requests"] if row["status"] != "served"],
                }
            except ValueError as exc:
                entry["status"] = "partial"
                entry["serving"] = {"status": "failed", "error": str(exc)}
            if tracker is not None:
                tracker.advance(item=item)
        candidate_rows.append(entry)
    if tracker is not None:
        tracker.stage("rank_pareto", carry_items=True)
    succeeded = sum(row["status"] == "modeled" for row in evaluations)
    failures = any(row["status"] != "modeled" for row in candidate_rows)
    return {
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
            "fixed_plan_counterfactual": "prediction.network.attribution.evaluate_resource_counterfactual",
        },
        "rankings": _rankings(evaluations),
        "summary": {"modeled": succeeded, "failed": len(evaluations) - succeeded,
                    "candidate_count": len(candidates), "probe_count": len(probes)},
        "invalid_evaluations": sum(row.get("status") == "invalid" for row in evaluations),
        "interpretation": {
            "rankings": "predicted_order_within_equal_declared_work_not_measured_accuracy_or_global_optimum",
            "serving": "actual_case_requests_and_slo_separate_from_probe_device_costs",
            "validation": "independent_accuracy_report_no_measurement_admission_gate",
        },
    }
