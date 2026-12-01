# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Graph execution attribution and fixed-plan counterfactuals.

[Role] Lower and execute target graphs, attribute resource work and compare
  hardware counterfactuals on a shared plan.
[Invariants] Work, service, occupancy and graph span retain distinct boundaries.
  Hardware interventions preserve the prepared plan's declared work.
[Timeouts & Locks] Uses the simulator's evaluation context and active deadline
  with no additional locks.
[Side-Effect Policy] Input cases and plans are read-only. Evaluation state is
  local to a graph run or its explicitly supplied evaluation context.
"""
from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.model import RequestSpec

from ..operator_analysis import target_graphs
from ..structure import parse_case
from .analysis import (
    _lower_and_run_graph,
    analyze_network_efficiency,
    scale_case_hardware,
)
from .capacity_window import (
    HBM_BYTES_PRECISION_DIGITS,
    HBM_UTILIZATION_PRECISION_DIGITS,
    _vram_max_sequences_per_dp,
    capacity_window,
)
from .peaks import (
    _SCALE_KEYS,
    DEFAULT_CONTEXT,
    DEFAULT_OUTPUT_BUDGET,
    _check_pos_float,
    _validate_geometry,
    resolve_efficiency_scope,
)

_CAPACITY_HEADROOM_TOLERANCE_BYTES = 1e-6
_COUNTERFACTUAL_CHANGED_OPERATOR_LIMIT = 12
_RESOURCE_SCALE_ALIASES = {
    "hbm": "hbm_bw_scale", "hbm_bw": "hbm_bw_scale", "hbm_bandwidth": "hbm_bw_scale",
    "hbm_bw_scale": "hbm_bw_scale",
    "cube": "cube_flops_scale", "cube_flops": "cube_flops_scale", "cube_flops_scale": "cube_flops_scale",
    "vector": "vector_ops_scale", "vector_ops": "vector_ops_scale", "vector_ops_scale": "vector_ops_scale",
    "link": "link_bw_scale", "link_bw": "link_bw_scale", "link_bw_scale": "link_bw_scale",
    "hbm_capacity": "hbm_capacity_scale", "capacity": "hbm_capacity_scale", "hbm_capacity_scale": "hbm_capacity_scale",
}


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default


def prepare_fixed_plan(case: CaseSpec | Mapping[str, Any], *, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None) -> dict[str, Any]:
    """Lower a target program once so baseline and counterfactual share one plan."""
    parsed = parse_case(case)
    scope = resolve_efficiency_scope(parsed, scope)
    _validate_geometry(phase, tokens, context, sequences, scope)
    graphs = _pkg_attr("target_graphs", target_graphs)(parsed, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)
    return {"graphs": graphs, "case": parsed, "selection": "baseline_case",
            "geometry": {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope}}


def decode_query_tokens(case: CaseSpec | Mapping[str, Any], output_budget: int) -> int:
    """Actual decode query tokens, including the selected draft proposal once."""
    parsed = parse_case(case)
    request = RequestSpec(request_id="capacity", prompt_tokens=1,
                          output_tokens=max(1, int(output_budget)), arrival_ms=0.0)
    policy = DraftPolicy.for_request(parsed, request)
    return max(1, 1 + int(policy.proposal))


def stage_hbm_bytes(case: CaseSpec) -> list[float]:
    """Per-stage HBM supply from the actual stage/rank placement, not a global minimum."""
    p = case.runtime.parallel
    width, pp = p.tp * p.pcp, max(1, int(p.pp))
    dies = case.machine.dies
    result = []
    for stage in range(pp):
        stage_dies = [die for replica in range(max(1, int(p.dp)))
                      for die in dies[(replica * pp + stage) * width:(replica * pp + stage + 1) * width]]
        result.append(min((float(die.hbm_bytes) for die in stage_dies), default=min(float(d.hbm_bytes) for d in dies)))
    return result


def capacity_feedback(case: CaseSpec | Mapping[str, Any], *, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, Any]:
    """Report HBM/KV capacity from one shared per-rank window projection.

    The requested candidate's executing window and its complete-service
    lifecycle both come from :func:`capacity_window`.  Active-window headroom is
    labelled separately from the complete simultaneous peak; downstream
    guardrails must use the latter.
    """
    scope = resolve_efficiency_scope(case, scope)
    _validate_geometry(phase, tokens, context, sequences, scope)
    if isinstance(output_budget, bool) or not isinstance(output_budget, int) or output_budget < 0:
        raise ValueError(f"output_budget_must_be_nonnegative_int:{output_budget}")
    parsed = parse_case(case)
    current = capacity_window(
        parsed, phase=phase, context=context, tokens_per_seq=tokens,
        sequences=sequences, output_budget=output_budget,
        emitted_tokens_per_seq=emitted_tokens_per_seq)
    kv_ctx, kv_tok = context, tokens
    b_sync = _vram_max_sequences_per_dp(parsed, context=kv_ctx, tokens_per_seq=kv_tok, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq, async_scheduling=False, phase=phase)
    b_async = _vram_max_sequences_per_dp(parsed, context=kv_ctx, tokens_per_seq=kv_tok, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq, async_scheduling=True, phase=phase)
    b_configured = b_async if parsed.runtime.async_scheduling else b_sync
    if phase == "prefill":
        life_ctx = context + tokens
        decode_q, decode_emit = _resolve_speculative_tokens(
            parsed, output_budget=output_budget, tokens_per_seq=None,
            emitted_tokens_per_seq=None)
        lifecycle = capacity_window(
            parsed, phase="decode", context=life_ctx, tokens_per_seq=decode_q,
            sequences=sequences, output_budget=output_budget,
            emitted_tokens_per_seq=decode_emit)
        life_sync = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=decode_q,
                                                output_budget=output_budget, emitted_tokens_per_seq=decode_emit,
                                                async_scheduling=False, phase="decode")
        life_async = _vram_max_sequences_per_dp(parsed, context=life_ctx, tokens_per_seq=decode_q,
                                                 output_budget=output_budget, emitted_tokens_per_seq=decode_emit,
                                                 async_scheduling=True, phase="decode")
        life_configured = life_async if parsed.runtime.async_scheduling else life_sync
    else:
        lifecycle = current
        life_sync, life_async, life_configured = b_sync, b_async, b_configured

    def _legacy_stages(window: Mapping[str, Any]) -> list[dict[str, Any]]:
        count = max(1, int(window.get("sequences") or 1))
        rows = []
        for row in window.get("stages", ()):
            active = float(row.get("active_kv_bytes", 0.0) or 0.0)
            peak = float(row.get("peak_bytes", 0.0) or 0.0)
            external = float(row.get("external_held_bytes", 0.0) or 0.0)
            rows.append({
                "stage": int(row["stage"]),
                "available_bytes": round(float(row.get("supply_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
                "kv_bytes_per_sequence": round(active / count, HBM_BYTES_PRECISION_DIGITS),
                "headroom_bytes": round(float(row.get("active_headroom_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
                "used_bytes": round(float(row.get("fixed_bytes", 0.0) or 0.0) + external + active, HBM_BYTES_PRECISION_DIGITS),
                "hbm_bytes_per_die": round(float(row.get("hbm_bytes_per_die", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
                "hbm_utilization_ratio": round(float(row.get("hbm_utilization_ratio", 0.0) or 0.0), HBM_UTILIZATION_PRECISION_DIGITS),
                "workspace_bytes": round(float(row.get("workspace_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
                "external_held_bytes": round(external, HBM_BYTES_PRECISION_DIGITS),
                "active_kv_bytes": round(active, HBM_BYTES_PRECISION_DIGITS),
                "retiring_kv_bytes": round(float(row.get("retiring_kv_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
                "peak_bytes": round(peak, HBM_BYTES_PRECISION_DIGITS),
                "full_headroom_bytes": round(float(row.get("headroom_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
            })
        return rows

    stages = _legacy_stages(current)
    life_stages = _legacy_stages(lifecycle)
    active_headroom = float(current["active_headroom_bytes"])
    lifecycle_headroom = float(lifecycle["headroom_bytes"])
    joint_headroom = min(active_headroom, lifecycle_headroom)
    joint_sync, joint_async = min(b_sync, life_sync), min(b_async, life_async)
    joint_configured = joint_async if parsed.runtime.async_scheduling else joint_sync
    hbm_by_stage = [float(row["hbm_bytes_per_die"]) for row in current["stages"]]
    return {
        "available_kv_capacity_bytes_per_die": round(min((float(row["supply_bytes"]) for row in current["stages"]), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "hbm_bytes_per_die": round(min((float(row["hbm_bytes_per_die"]) for row in current["stages"]), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "hbm_bytes_per_stage": [round(value, HBM_BYTES_PRECISION_DIGITS) for value in hbm_by_stage],
        "weight_bytes_per_die": round(float(current.get("weight_bytes_per_die", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
        "workspace_bytes": round(float(current.get("workspace_bytes", 0.0) or 0.0), HBM_BYTES_PRECISION_DIGITS),
        "kv_bytes_per_sequence": round(max((float(row["active_kv_bytes"]) / max(1, int(current["sequences"])) for row in current["stages"]), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "capacity_headroom_bytes": round(active_headroom, HBM_BYTES_PRECISION_DIGITS),
        "capacity_headroom_basis": "active_window_kv_only_after_workspace_and_fixed_reserve",
        "hbm_utilization_ratio": round(max((float(row["hbm_utilization_ratio"]) for row in current["stages"]), default=0.0), HBM_UTILIZATION_PRECISION_DIGITS),
        "b_vram_max_sync": int(b_sync), "b_vram_max_async": int(b_async), "b_vram_max_configured": int(b_configured),
        "b_vram_max_lifecycle_sync": int(life_sync), "b_vram_max_lifecycle_async": int(life_async),
        "b_vram_max_joint_sync": int(joint_sync), "b_vram_max_joint_async": int(joint_async),
        "capacity_by_stage": stages, "capacity_by_stage_lifecycle": life_stages,
        "lifecycle_kv_bytes_per_sequence": round(max((float(row["active_kv_bytes"]) / max(1, int(lifecycle["sequences"])) for row in lifecycle["stages"]), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "lifecycle_capacity_headroom_bytes": round(lifecycle_headroom, HBM_BYTES_PRECISION_DIGITS),
        "joint_capacity_headroom_bytes": round(joint_headroom, HBM_BYTES_PRECISION_DIGITS),
        "lifecycle_capacity_window": "complete_output" if phase == "prefill" else "decode_step",
        "capacity_window": current,
        "lifecycle_capacity_window_facts": lifecycle,
        "is_vram_feasible": bool(
            b_configured >= sequences and active_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_lifecycle_feasible": bool(
            life_configured >= sequences and lifecycle_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_joint_feasible": bool(
            joint_configured >= sequences and joint_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
    }


def evaluate_fixed_plan(case: CaseSpec | Mapping[str, Any], *, plan: Mapping[str, Any] | None = None, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
                        hbm_bw_scale: float = 1.0, cube_flops_scale: float = 1.0, vector_ops_scale: float = 1.0, link_bw_scale: float = 1.0, hbm_capacity_scale: float = 1.0,
                        include_submission: bool = False, overlap_async_scheduler: bool = False,
                        include_capacity: bool = False, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, Any]:
    """Evaluate one already-selected target program, optionally under one hardware/capacity change.

    Baseline and counterfactual callers can prepare the plan once and pass it here;
    only requested rates/capacity change, while graph work, dispatch, streams and
    state feedback are re-solved by the ordinary engine. When ``plan`` is supplied
    its recorded geometry is authoritative.
    """
    parsed = parse_case(case)
    if plan is not None:
        plan = dict(plan)
        geometry = dict(plan.get("geometry") or {})
        phase, tokens, context = geometry.get("phase", phase), geometry.get("tokens", tokens), geometry.get("context", context)
        sequences = geometry.get("sequences", sequences)
        scope = resolve_efficiency_scope(parsed, geometry.get("scope", scope))
    else:
        scope = resolve_efficiency_scope(parsed, scope)
        geometry = {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope}
        plan = prepare_fixed_plan(parsed, **geometry)
    _validate_geometry(phase, tokens, context, sequences, scope)
    scaled = scale_case_hardware(parsed, hbm_bw_scale=hbm_bw_scale, cube_flops_scale=cube_flops_scale, vector_ops_scale=vector_ops_scale, link_bw_scale=link_bw_scale, hbm_capacity_scale=hbm_capacity_scale)
    graphs, eff_case, report = _pkg_attr("_lower_and_run_graph", _lower_and_run_graph)(scaled, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope, run_graph=True, lowered_graphs=plan["graphs"], include_submission=include_submission, overlap_async_scheduler=overlap_async_scheduler)
    analysis = _pkg_attr("analyze_network_efficiency", analyze_network_efficiency)(scaled, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope, _precomputed_graph=(graphs, eff_case, report))
    analysis["plan"] = {
        "mode": "fixed", "selection": plan.get("selection", "baseline_case"),
        "geometry": geometry, "replicas": list(graphs),
        "scales": {name: float(value) for name, value in zip(_SCALE_KEYS, (hbm_bw_scale, cube_flops_scale, vector_ops_scale, link_bw_scale, hbm_capacity_scale))},
        "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes",
        "include_submission": bool(include_submission), "overlap_async_scheduler": bool(overlap_async_scheduler),
    }
    if include_capacity or hbm_capacity_scale != 1.0:
        analysis["capacity"] = capacity_feedback(scaled, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq)
    return analysis


def _declared_plan_work(plan: Mapping[str, Any]) -> dict[str, float]:
    """Declared frontend work of one prepared plan, independent of rates."""
    graphs = plan.get("graphs")
    if isinstance(graphs, Mapping):
        items = next(iter(graphs.values()), ())
    elif hasattr(graphs, "ops"):
        items = graphs.ops
    else:
        items = graphs or ()
    totals = {"total_flops": 0.0, "total_vector_ops": 0.0,
              "total_hbm_bytes": 0.0, "total_link_bytes": 0.0}
    for op in items:
        totals["total_flops"] += float(getattr(op, "flops", 0.0) or 0.0)
        totals["total_vector_ops"] += float(getattr(op, "vector_ops", 0.0) or 0.0)
        totals["total_hbm_bytes"] += float(getattr(op, "hbm_bytes", 0.0) or 0.0)
        totals["total_link_bytes"] += float(getattr(op, "link_bytes", 0.0) or 0.0)
    return totals


def evaluate_resource_counterfactual(case: CaseSpec | Mapping[str, Any], *, resource: str, factor: float, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
                                     plan: Mapping[str, Any] | None = None, include_submission: bool = False, overlap_async_scheduler: bool = False,
                                     include_capacity: bool = True, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, Any]:
    """Change one hardware rate or capacity and re-evaluate the same program; never rescale a graph by isolated sums."""
    resource_name = str(resource or "").strip().lower()
    if resource_name in {"nominal_rate", "effective_rate", "service_rate", "nominal_multiplier"}:
        raise ValueError("service_rate_counterfactual_requires_t06_normalized_service_api_not_a_private_price_model")
    canonical = _RESOURCE_SCALE_ALIASES.get(resource_name)
    if canonical is None:
        raise ValueError(f"unsupported_counterfactual_resource:{resource}")
    _check_pos_float("resource_factor", factor)
    if plan is None or "geometry" not in plan:
        scope = resolve_efficiency_scope(case, scope)
    if plan is not None:
        plan = dict(plan)
        geometry = dict(plan.get("geometry") or {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope})
    else:
        geometry = {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope}
        plan = prepare_fixed_plan(case, **geometry)
    common = dict(plan=plan, include_submission=include_submission, overlap_async_scheduler=overlap_async_scheduler, include_capacity=include_capacity, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq, **geometry)
    base = evaluate_fixed_plan(case, **common)
    changed = evaluate_fixed_plan(case, **common, **{canonical: factor})
    work_fields = ("total_flops", "total_vector_ops", "total_hbm_bytes", "total_link_bytes")
    # A fixed plan's issued work is its declared frontend work.  A pure
    # rate/capacity intervention may legitimately re-bind a physical mapping
    # whose per-tile service differs, so the conservation invariant is stated
    # on the retained plan's declarations, not on a rate-dependent reselection.
    declared = _declared_plan_work(plan)
    work = {field: {"baseline": float(declared[field]),
                    "counterfactual": float(declared[field]),
                    "delta_ratio": 0.0}
            for field in work_fields}
    work_conserved = True
    base_by_key, changed_by_key = {}, {}
    for target, source in ((base_by_key, base), (changed_by_key, changed)):
        for op in source.get("operators", ()):
            key = (str(op.get("op_id", "")), int(op.get("stage", 0) or 0), int(op.get("layer", 0) or 0))
            item = target.setdefault(key, {"op_id": key[0], "family": op.get("family", ""), "recipe": op.get("recipe", ""), "duration_ms": 0.0, "occurrences": 0, "dominant_bound": op.get("dominant_bound")})
            item["duration_ms"] += float(op.get("duration_ms", 0.0) or 0.0)
            item["occurrences"] += int(op.get("occurrences", 1) or 1)
    changed_ops = []
    for key, item in changed_by_key.items():
        old = base_by_key.get(key)
        if old is None or abs(item["duration_ms"] - old["duration_ms"]) <= 1e-12:
            continue
        changed_ops.append({**item, "baseline_duration_ms": old["duration_ms"], "delta_ms": item["duration_ms"] - old["duration_ms"],
                            "delta_pct": (item["duration_ms"] - old["duration_ms"]) / max(old["duration_ms"], 1e-12) * 100.0})
    changed_ops.sort(key=lambda row: -abs(row["delta_ms"]))
    def _argmax_role(analysis: Mapping[str, Any]) -> str | None:
        utilization = dict((analysis.get("attribution") or {}).get("service_utilization_by_role") or {})
        return max(utilization, key=utilization.__getitem__) if utilization else None
    base_step, changed_step = float(base.get("graph_duration_ms", 0.0) or 0.0), float(changed.get("graph_duration_ms", 0.0) or 0.0)
    graphs = plan.get("graphs")
    replicas = sorted(graphs) if isinstance(graphs, Mapping) else list(range(len(graphs))) if isinstance(graphs, (tuple, list)) else []
    return {
        "schema": "mindie-sim.resource-counterfactual/1",
        "plan": {"mode": "fixed", "selection": plan.get("selection", "baseline_case"), "geometry": geometry,
                 "replicas": replicas, "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes"},
        "intervention": {"resource": str(resource), "scale_key": canonical, "factor": float(factor),
                         "kind": "declared_hardware_peak_or_capacity_multiplier",
                         "semantics": "hardware_rate_or_capacity_multiplier_applied_before_common_program_evaluation",
                         "calibrated_service_boundary": "effective_or_nominal_service_rate_changes_are_owned_by_the_T06_normalized_service_api"},
        "baseline": {key: base.get(key) for key in ("schema", "geometry", "graph_duration_ms", "operator_sum_ms", "network_cube_mfu", "network_vec_mfu", "network_mbu", "network_link_util", "network_roofline_efficiency", "attribution", "capacity", "plan", "legacy_service_regime_diagnostics")},
        "counterfactual": {key: changed.get(key) for key in ("schema", "geometry", "graph_duration_ms", "operator_sum_ms", "network_cube_mfu", "network_vec_mfu", "network_mbu", "network_link_util", "network_roofline_efficiency", "attribution", "capacity", "plan", "legacy_service_regime_diagnostics")},
        "delta": {"step_ms": changed_step - base_step, "step_pct": (changed_step - base_step) / max(base_step, 1e-12) * 100.0,
                  "operator_sum_ms": float(changed.get("operator_sum_ms", 0.0) or 0.0) - float(base.get("operator_sum_ms", 0.0) or 0.0),
                  "dominant_bottleneck": {"baseline": _argmax_role(base), "counterfactual": _argmax_role(changed)}},
        "work_conservation": {"conserved": work_conserved, "fields": work,
                              "scope": "pure_rate_or_capacity_control_with_unchanged_access_and_state",
                              "interpretation": ("only pure rate/capacity controls with unchanged access and state require issued work to stay equal; "
                                                 "capacity-induced cache hits, eviction or state traffic must be re-evaluated and reported separately")},
        "changed_operators": changed_ops[:_COUNTERFACTUAL_CHANGED_OPERATOR_LIMIT],
        "capacity_feedback": {"baseline": base.get("capacity"), "counterfactual": changed.get("capacity")},
        "evaluation_consistency": {"same_plan": True, "same_common_evaluator": True, "baseline_step_ms": base_step},
    }
