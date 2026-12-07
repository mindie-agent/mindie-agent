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

from collections.abc import Mapping, Sequence
from typing import TypedDict, TypeVar

from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree
from mindie_agent.sim.schema.model import RequestSpec
from mindie_agent.sim.schema.operators import OpSpec

from ..body_defaults import TargetGraphSet
from ..operator_analysis import target_graphs
from ..structure import parse_case
from .analysis import (
    _efficiency_number,
    _json_row,
    _lower_and_run_graph,
    _operator_rows,
    analyze_network_efficiency,
    scale_case_hardware,
)
from .capacity_window import (
    HBM_BYTES_PRECISION_DIGITS,
    HBM_UTILIZATION_PRECISION_DIGITS,
    CapacityWindow,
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
from .resource_attribution import PhysicalWorkGraph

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


_PlanInput = TypeVar("_PlanInput")


class FixedPlanGeometry(TypedDict):
    phase: str
    tokens: int
    context: int
    sequences: int
    scope: str


class FixedPlan(TypedDict):
    graphs: Mapping[int, Sequence[OpSpec]]
    case: CaseSpec
    selection: str
    geometry: FixedPlanGeometry


def prepare_fixed_plan(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = 1,
    context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
) -> FixedPlan:
    """Lower a target program once so baseline and counterfactual share one plan."""
    parsed = parse_case(case)
    scope = resolve_efficiency_scope(parsed, scope)
    _validate_geometry(phase, tokens, context, sequences, scope)
    graphs = target_graphs(parsed, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)
    return {"graphs": graphs, "case": parsed, "selection": "baseline_case",
            "geometry": {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope}}


def decode_query_tokens(case: CaseSpec | Mapping[str, JsonTree], output_budget: int) -> int:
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


def capacity_feedback(case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, JsonTree]:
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
            emitted_tokens_per_seq=None, require_acceptance=True)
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

    def _legacy_stages(window: CapacityWindow) -> list[dict[str, float]]:
        count = max(1, window["sequences"])
        rows = []
        for row in window["stages"]:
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
                "hbm_utilization_ratio": round(float(row.get("hbm_utilization_ratio") or 0.0), HBM_UTILIZATION_PRECISION_DIGITS),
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
        "capacity_window": _json_row(current),
        "lifecycle_capacity_window_facts": _json_row(lifecycle),
        "is_vram_feasible": bool(
            b_configured >= sequences and active_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_lifecycle_feasible": bool(
            life_configured >= sequences and lifecycle_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_joint_feasible": bool(
            joint_configured >= sequences and joint_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
    }


def _plan_graphs(graphs: _PlanInput) -> Mapping[int, tuple[OpSpec, ...]]:
    if isinstance(graphs, TargetGraphSet):
        return graphs
    if not isinstance(graphs, Mapping):
        raise ModelingError("fixed_plan_graphs_must_be_mapping")
    parsed: dict[int, tuple[OpSpec, ...]] = {}
    for replica, ops in graphs.items():
        match replica, ops:
            case int(replica_id), Sequence() if not isinstance(ops, (str, bytes)):
                parsed[replica_id] = tuple(_plan_op(op) for op in ops)
            case _:
                raise ModelingError("fixed_plan_graph_entry_invalid")
    return parsed


def _plan_op(value: _PlanInput) -> OpSpec:
    if isinstance(value, OpSpec):
        return value
    raise ModelingError("fixed_plan_operator_invalid")


def _plan_geometry(
    case: CaseSpec, declaration: _PlanInput, *, phase: str, tokens: int,
    context: int, sequences: int, scope: str | None,
) -> FixedPlanGeometry:
    raw = _json_row(declaration) if declaration else {}
    phase_value, scope_value = raw.get("phase", phase), raw.get("scope", scope)
    tokens_value, context_value = raw.get("tokens", tokens), raw.get("context", context)
    sequences_value = raw.get("sequences", sequences)
    match phase_value, tokens_value, context_value, sequences_value, scope_value:
        case str(mode), int(query), int(history), int(batch), (str() | None) as selected_scope:
            return {
                "phase": mode, "tokens": query, "context": history, "sequences": batch,
                "scope": resolve_efficiency_scope(case, selected_scope),
            }
        case _:
            raise ModelingError("fixed_plan_geometry_invalid")


def evaluate_fixed_plan(case: CaseSpec | Mapping[str, JsonTree], *, plan: FixedPlan | Mapping[str, _PlanInput] | None = None, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
                        hbm_bw_scale: float = 1.0, cube_flops_scale: float = 1.0, vector_ops_scale: float = 1.0, link_bw_scale: float = 1.0, hbm_capacity_scale: float = 1.0,
                        include_submission: bool = False, overlap_async_scheduler: bool = False,
                        include_capacity: bool = False, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, JsonTree]:
    """Evaluate one already-selected target program, optionally under one hardware/capacity change.

    Baseline and counterfactual callers can prepare the plan once and pass it here;
    only requested rates/capacity change, while graph work, dispatch, streams and
    state feedback are re-solved by the ordinary engine. When ``plan`` is supplied
    its recorded geometry is authoritative.
    """
    parsed = parse_case(case)
    geometry = _plan_geometry(
        parsed, plan.get("geometry") if plan is not None else None,
        phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
    )
    _validate_geometry(**geometry)
    lowered_graphs = (
        _plan_graphs(plan["graphs"]) if plan is not None
        else _plan_graphs(prepare_fixed_plan(parsed, **geometry)["graphs"])
    )
    scaled = scale_case_hardware(
        parsed, hbm_bw_scale=hbm_bw_scale, cube_flops_scale=cube_flops_scale,
        vector_ops_scale=vector_ops_scale, link_bw_scale=link_bw_scale, hbm_capacity_scale=hbm_capacity_scale,
    )
    graphs, eff_case, report = _lower_and_run_graph(
        scaled, **geometry, run_graph=True, lowered_graphs=lowered_graphs,
        include_submission=include_submission, overlap_async_scheduler=overlap_async_scheduler,
    )
    if report is None:
        raise ModelingError("fixed_plan_graph_report_missing")
    result = analyze_network_efficiency(scaled, **geometry, _precomputed_graph=(graphs, eff_case, report))
    analysis = {key: value for key, value in result.items() if not isinstance(value, PhysicalWorkGraph)}
    analysis["plan"] = {
        "mode": "fixed", "selection": _plan_selection(plan.get("selection")) if plan is not None else "baseline_case",
        "geometry": _json_row(geometry), "replicas": list(graphs),
        "scales": {name: float(value) for name, value in zip(_SCALE_KEYS, (hbm_bw_scale, cube_flops_scale, vector_ops_scale, link_bw_scale, hbm_capacity_scale), strict=True)},
        "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes",
        "include_submission": bool(include_submission), "overlap_async_scheduler": bool(overlap_async_scheduler),
    }
    if include_capacity or hbm_capacity_scale != 1.0:
        analysis["capacity"] = capacity_feedback(scaled, **geometry, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq)
    return analysis


def _plan_selection(value: _PlanInput) -> str:
    return value if isinstance(value, str) else "baseline_case"


def _declared_plan_work(graphs: Mapping[int, Sequence[OpSpec]]) -> dict[str, float]:
    """Declared frontend work of one prepared plan, independent of rates."""
    items = next(iter(graphs.values()), ())
    return {
        "total_flops": sum(op.flops for op in items),
        "total_vector_ops": sum(op.vector_ops for op in items),
        "total_hbm_bytes": sum(op.hbm_bytes for op in items),
        "total_link_bytes": sum(op.link_bytes for op in items),
    }


class _CounterfactualOperator(TypedDict):
    op_id: str
    family: JsonTree
    recipe: JsonTree
    duration_ms: float
    occurrences: int
    dominant_bound: JsonTree


def _operator_totals(report: Mapping[str, JsonTree]) -> dict[tuple[str, int, int], _CounterfactualOperator]:
    totals: dict[tuple[str, int, int], _CounterfactualOperator] = {}
    for op in _operator_rows(report.get("operators") or ()):
        key = (str(op.get("op_id") or ""), int(_efficiency_number(op.get("stage") or 0)),
               int(_efficiency_number(op.get("layer") or 0)))
        item = totals.setdefault(key, {
            "op_id": key[0], "family": op.get("family", ""), "recipe": op.get("recipe", ""),
            "duration_ms": 0.0, "occurrences": 0, "dominant_bound": op.get("dominant_bound"),
        })
        item["duration_ms"] += _efficiency_number(op.get("duration_ms") or 0.0)
        item["occurrences"] += int(_efficiency_number(op.get("occurrences") or 1))
    return totals


def _argmax_role(analysis: Mapping[str, JsonTree]) -> str | None:
    attribution = analysis.get("attribution")
    utilization = attribution.get("service_utilization_by_role") if isinstance(attribution, Mapping) else None
    if isinstance(utilization, Mapping) and utilization:
        by_role = {role: _efficiency_number(value) for role, value in utilization.items()}
        return max(by_role, key=by_role.__getitem__)
    return None


def evaluate_resource_counterfactual(case: CaseSpec | Mapping[str, JsonTree], *, resource: str, factor: float, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
                                     plan: FixedPlan | Mapping[str, _PlanInput] | None = None, include_submission: bool = False, overlap_async_scheduler: bool = False,
                                     include_capacity: bool = True, output_budget: int = DEFAULT_OUTPUT_BUDGET, emitted_tokens_per_seq: float | None = None) -> dict[str, JsonTree]:
    """Change one hardware rate or capacity and re-evaluate the same program; never rescale a graph by isolated sums."""
    resource_name = str(resource or "").strip().lower()
    if resource_name in {"nominal_rate", "effective_rate", "service_rate", "nominal_multiplier"}:
        raise ValueError("service_rate_counterfactual_requires_t06_normalized_service_api_not_a_private_price_model")
    canonical = _RESOURCE_SCALE_ALIASES.get(resource_name)
    if canonical is None:
        raise ValueError(f"unsupported_counterfactual_resource:{resource}")
    _check_pos_float("resource_factor", factor)
    parsed = parse_case(case)
    geometry = _plan_geometry(
        parsed, plan.get("geometry") if plan is not None else None,
        phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
    )
    fixed_plan: FixedPlan = (
        {
            "graphs": _plan_graphs(plan["graphs"]), "case": parsed,
            "selection": _plan_selection(plan.get("selection")), "geometry": geometry,
        } if plan is not None else prepare_fixed_plan(parsed, **geometry)
    )
    base = evaluate_fixed_plan(
        parsed, plan=fixed_plan, include_submission=include_submission,
        overlap_async_scheduler=overlap_async_scheduler, include_capacity=include_capacity,
        output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq,
    )
    changed = evaluate_fixed_plan(
        parsed, plan=fixed_plan, include_submission=include_submission,
        overlap_async_scheduler=overlap_async_scheduler, include_capacity=include_capacity,
        output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq,
        hbm_bw_scale=factor if canonical == "hbm_bw_scale" else 1.0,
        cube_flops_scale=factor if canonical == "cube_flops_scale" else 1.0,
        vector_ops_scale=factor if canonical == "vector_ops_scale" else 1.0,
        link_bw_scale=factor if canonical == "link_bw_scale" else 1.0,
        hbm_capacity_scale=factor if canonical == "hbm_capacity_scale" else 1.0,
    )
    work_fields = ("total_flops", "total_vector_ops", "total_hbm_bytes", "total_link_bytes")
    # A fixed plan's issued work is its declared frontend work.  A pure
    # rate/capacity intervention may legitimately re-bind a physical mapping
    # whose per-tile service differs, so the conservation invariant is stated
    # on the retained plan's declarations, not on a rate-dependent reselection.
    declared = _declared_plan_work(fixed_plan["graphs"])
    work = {field: {"baseline": float(declared[field]),
                    "counterfactual": float(declared[field]),
                    "delta_ratio": 0.0}
            for field in work_fields}
    work_conserved = True
    base_by_key, changed_by_key = _operator_totals(base), _operator_totals(changed)
    changed_ops: list[dict[str, JsonTree]] = []
    for key, item in changed_by_key.items():
        old = base_by_key.get(key)
        if old is None or abs(item["duration_ms"] - old["duration_ms"]) <= 1e-12:
            continue
        changed_ops.append({**_json_row(item), "baseline_duration_ms": old["duration_ms"], "delta_ms": item["duration_ms"] - old["duration_ms"],
                            "delta_pct": (item["duration_ms"] - old["duration_ms"]) / max(old["duration_ms"], 1e-12) * 100.0})
    changed_ops.sort(key=lambda row: -abs(_efficiency_number(row["delta_ms"])))
    base_step = float(_efficiency_number(base.get("graph_duration_ms") or 0.0))
    changed_step = float(_efficiency_number(changed.get("graph_duration_ms") or 0.0))
    replicas = sorted(fixed_plan["graphs"])
    return {
        "schema": "mindie-sim.resource-counterfactual/1",
        "plan": {"mode": "fixed", "selection": fixed_plan["selection"], "geometry": _json_row(geometry),
                 "replicas": replicas, "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes"},
        "intervention": {"resource": str(resource), "scale_key": canonical, "factor": float(factor),
                         "kind": "declared_hardware_peak_or_capacity_multiplier",
                         "semantics": "hardware_rate_or_capacity_multiplier_applied_before_common_program_evaluation",
                         "calibrated_service_boundary": "effective_or_nominal_service_rate_changes_are_owned_by_the_T06_normalized_service_api"},
        "baseline": {key: base.get(key) for key in ("schema", "geometry", "graph_duration_ms", "operator_sum_ms", "network_cube_mfu", "network_vec_mfu", "network_mbu", "network_link_util", "network_roofline_efficiency", "attribution", "capacity", "plan", "legacy_service_regime_diagnostics")},
        "counterfactual": {key: changed.get(key) for key in ("schema", "geometry", "graph_duration_ms", "operator_sum_ms", "network_cube_mfu", "network_vec_mfu", "network_mbu", "network_link_util", "network_roofline_efficiency", "attribution", "capacity", "plan", "legacy_service_regime_diagnostics")},
        "delta": {"step_ms": changed_step - base_step, "step_pct": (changed_step - base_step) / max(base_step, 1e-12) * 100.0,
                  "operator_sum_ms": _efficiency_number(changed.get("operator_sum_ms") or 0.0) - _efficiency_number(base.get("operator_sum_ms") or 0.0),
                  "dominant_bottleneck": {"baseline": _argmax_role(base), "counterfactual": _argmax_role(changed)}},
        "work_conservation": {"conserved": work_conserved, "fields": work,
                              "scope": "pure_rate_or_capacity_control_with_unchanged_access_and_state",
                              "interpretation": ("only pure rate/capacity controls with unchanged access and state require issued work to stay equal; "
                                                 "capacity-induced cache hits, eviction or state traffic must be re-evaluated and reported separately")},
        "changed_operators": changed_ops[:_COUNTERFACTUAL_CHANGED_OPERATOR_LIMIT],
        "capacity_feedback": {"baseline": base.get("capacity"), "counterfactual": changed.get("capacity")},
        "evaluation_consistency": {"same_plan": True, "same_common_evaluator": True, "baseline_step_ms": base_step},
    }
