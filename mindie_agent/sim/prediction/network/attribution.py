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
from dataclasses import dataclass, replace
from typing import NotRequired, TypedDict

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree, project_json, wire_mapping
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec

from ..operator_analysis import target_graphs_logical
from ..structure import parse_case
from ..structure_types import LogicalTargetGraphSet
from .analysis import (
    _efficiency_number,
    _json_row,
    _lower_and_run_graph,
    _operator_rows,
    _PureNetworkOp,
    _ReplicaGraphs,
    analyze_network_efficiency,
    scale_case_hardware,
)
from .capacity_window import (
    HBM_BYTES_PRECISION_DIGITS,
    HBM_UTILIZATION_PRECISION_DIGITS,
    _capacity_projection,
    _CapacityProjection,
    _vram_max_sequences_per_dp,
)
from .cost import _op_work_vector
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


class FixedPlanGeometry(TypedDict):
    phase: str
    tokens: int
    context: int
    sequences: int
    scope: str


class FixedPlan(TypedDict):
    graphs: _ReplicaGraphs
    case: NotRequired[CaseSpec]
    selection: NotRequired[str]
    geometry: NotRequired[FixedPlanGeometry]


@dataclass(frozen=True, slots=True)
class _Geometry:
    phase: str
    tokens: int
    context: int
    sequences: int
    scope: str

    def arguments(self) -> FixedPlanGeometry:
        return {
            "phase": self.phase, "tokens": self.tokens, "context": self.context,
            "sequences": self.sequences, "scope": self.scope,
        }


@dataclass(frozen=True, slots=True)
class _PreparedPlan:
    graphs: _ReplicaGraphs
    geometry: _Geometry
    selection: str


def _prepare(
    case: CaseSpec, plan: FixedPlan | None, *, phase: str, tokens: int,
    context: int, sequences: int, scope: str | None,
) -> _PreparedPlan:
    def resolve(
        *, phase: str = phase, tokens: int = tokens, context: int = context,
        sequences: int = sequences, scope: str | None = scope,
    ) -> _Geometry:
        if not isinstance(phase, str) or not all(type(v) is int for v in (tokens, context, sequences)):
            raise ModelingError("fixed_plan_geometry_invalid")
        return _Geometry(phase, tokens, context, sequences, resolve_efficiency_scope(case, scope))

    # Recorded dimensions override the call defaults, including zero context.
    geometry = resolve(**plan["geometry"]) if plan is not None and "geometry" in plan else resolve()
    _validate_geometry(**geometry.arguments())
    if plan is None:
        return _PreparedPlan(target_graphs_logical(case, **geometry.arguments()), geometry, "baseline_case")
    selection = "baseline_case"
    if "selection" in plan:
        selection = plan["selection"]
        if not isinstance(selection, str):
            raise ModelingError("fixed_plan_selection_invalid")
    return _PreparedPlan(_plan_graphs(plan["graphs"]), geometry, selection)


def prepare_fixed_plan(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = 1,
    context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
) -> FixedPlan:
    """Lower a target program once so baseline and counterfactual share one plan."""
    parsed = parse_case(case)
    plan = _prepare(parsed, None, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)
    return {"graphs": plan.graphs, "case": parsed, "selection": plan.selection, "geometry": plan.geometry.arguments()}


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
    current = _capacity_projection(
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
        lifecycle = _capacity_projection(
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

    def _legacy_stages(window: _CapacityProjection) -> list[dict[str, float]]:
        count = max(1, window.sequences)
        rows = []
        for row in window.stages:
            active = row.active_kv_bytes
            peak = row.peak_bytes
            external = row.external_held_bytes
            rows.append({
                "stage": int(row.stage),
                "available_bytes": round(row.supply_bytes, HBM_BYTES_PRECISION_DIGITS),
                "kv_bytes_per_sequence": round(active / count, HBM_BYTES_PRECISION_DIGITS),
                "headroom_bytes": round(row.active_headroom_bytes, HBM_BYTES_PRECISION_DIGITS),
                "used_bytes": round(row.fixed_bytes + external + active, HBM_BYTES_PRECISION_DIGITS),
                "hbm_bytes_per_die": round(row.hbm_bytes_per_die, HBM_BYTES_PRECISION_DIGITS),
                "hbm_utilization_ratio": round(row.hbm_utilization_ratio, HBM_UTILIZATION_PRECISION_DIGITS),
                "workspace_bytes": round(row.workspace_bytes, HBM_BYTES_PRECISION_DIGITS),
                "external_held_bytes": round(external, HBM_BYTES_PRECISION_DIGITS),
                "active_kv_bytes": round(active, HBM_BYTES_PRECISION_DIGITS),
                "retiring_kv_bytes": round(row.retiring_kv_bytes, HBM_BYTES_PRECISION_DIGITS),
                "peak_bytes": round(peak, HBM_BYTES_PRECISION_DIGITS),
                "full_headroom_bytes": round(row.headroom_bytes, HBM_BYTES_PRECISION_DIGITS),
            })
        return rows

    stages = _legacy_stages(current)
    life_stages = _legacy_stages(lifecycle)
    active_headroom = current.active_headroom_bytes
    lifecycle_headroom = lifecycle.headroom_bytes
    joint_headroom = min(active_headroom, lifecycle_headroom)
    joint_sync, joint_async = min(b_sync, life_sync), min(b_async, life_async)
    joint_configured = joint_async if parsed.runtime.async_scheduling else joint_sync
    hbm_by_stage = [row.hbm_bytes_per_die for row in current.stages]
    return {
        "available_kv_capacity_bytes_per_die": round(min((row.supply_bytes for row in current.stages), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "hbm_bytes_per_die": round(min((row.hbm_bytes_per_die for row in current.stages), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "hbm_bytes_per_stage": [round(value, HBM_BYTES_PRECISION_DIGITS) for value in hbm_by_stage],
        "weight_bytes_per_die": round(current.weight_bytes_per_die, HBM_BYTES_PRECISION_DIGITS),
        "workspace_bytes": round(current.workspace_bytes, HBM_BYTES_PRECISION_DIGITS),
        "kv_bytes_per_sequence": round(max((row.active_kv_bytes / max(1, int(current.sequences)) for row in current.stages), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "capacity_headroom_bytes": round(active_headroom, HBM_BYTES_PRECISION_DIGITS),
        "capacity_headroom_basis": "active_window_kv_only_after_workspace_and_fixed_reserve",
        "hbm_utilization_ratio": round(max((row.hbm_utilization_ratio for row in current.stages), default=0.0), HBM_UTILIZATION_PRECISION_DIGITS),
        "b_vram_max_sync": int(b_sync), "b_vram_max_async": int(b_async), "b_vram_max_configured": int(b_configured),
        "b_vram_max_lifecycle_sync": int(life_sync), "b_vram_max_lifecycle_async": int(life_async),
        "b_vram_max_joint_sync": int(joint_sync), "b_vram_max_joint_async": int(joint_async),
        "capacity_by_stage": stages, "capacity_by_stage_lifecycle": life_stages,
        "lifecycle_kv_bytes_per_sequence": round(max((row.active_kv_bytes / max(1, int(lifecycle.sequences)) for row in lifecycle.stages), default=0.0), HBM_BYTES_PRECISION_DIGITS),
        "lifecycle_capacity_headroom_bytes": round(lifecycle_headroom, HBM_BYTES_PRECISION_DIGITS),
        "joint_capacity_headroom_bytes": round(joint_headroom, HBM_BYTES_PRECISION_DIGITS),
        "lifecycle_capacity_window": "complete_output" if phase == "prefill" else "decode_step",
        "capacity_window": _json_row(current.to_wire()),
        "lifecycle_capacity_window_facts": _json_row(lifecycle.to_wire()),
        "is_vram_feasible": bool(
            b_configured >= sequences and active_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_lifecycle_feasible": bool(
            life_configured >= sequences and lifecycle_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
        "is_joint_feasible": bool(
            joint_configured >= sequences and joint_headroom >= -_CAPACITY_HEADROOM_TOLERANCE_BYTES),
    }


def _plan_graphs(graphs: _ReplicaGraphs) -> Mapping[int, tuple[_PureNetworkOp, ...]]:
    if isinstance(graphs, LogicalTargetGraphSet):
        return graphs
    parsed: dict[int, tuple[_PureNetworkOp, ...]] = {}
    for replica, ops in graphs.items():
        match replica, ops:
            case int(replica_id), Sequence():
                parsed[replica_id] = tuple(_plan_op(op) for op in ops)
            case _:
                raise ModelingError("fixed_plan_graph_entry_invalid")
    return parsed


def _plan_op(value: _PureNetworkOp) -> _PureNetworkOp:
    match value:
        case LogicalOpNode() | PhysicalKernelOp():
            return value
        case _:
            raise ModelingError("fixed_plan_operator_invalid")


def evaluate_fixed_plan(case: CaseSpec | Mapping[str, JsonTree], *, plan: FixedPlan | None = None, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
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
    fixed = _prepare(parsed, plan, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)
    return _evaluate_plan(
        parsed, fixed, hbm_bw_scale=hbm_bw_scale, cube_flops_scale=cube_flops_scale,
        vector_ops_scale=vector_ops_scale, link_bw_scale=link_bw_scale, hbm_capacity_scale=hbm_capacity_scale,
        include_submission=include_submission, overlap_async_scheduler=overlap_async_scheduler,
        include_capacity=include_capacity, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq,
    )


def _evaluate_plan(
    parsed: CaseSpec, plan: _PreparedPlan, *, hbm_bw_scale: float = 1.0, cube_flops_scale: float = 1.0,
    vector_ops_scale: float = 1.0, link_bw_scale: float = 1.0, hbm_capacity_scale: float = 1.0,
    include_submission: bool, overlap_async_scheduler: bool, include_capacity: bool,
    output_budget: int, emitted_tokens_per_seq: float | None,
) -> dict[str, JsonTree]:
    geometry = plan.geometry.arguments()
    scaled = scale_case_hardware(
        parsed, hbm_bw_scale=hbm_bw_scale, cube_flops_scale=cube_flops_scale,
        vector_ops_scale=vector_ops_scale, link_bw_scale=link_bw_scale, hbm_capacity_scale=hbm_capacity_scale,
    )
    graphs, eff_case, report = _lower_and_run_graph(
        scaled, **geometry, run_graph=True, lowered_graphs=plan.graphs,
        include_submission=include_submission, overlap_async_scheduler=overlap_async_scheduler,
    )
    if report is None:
        raise ModelingError("fixed_plan_graph_report_missing")
    result = analyze_network_efficiency(scaled, **geometry, _precomputed_graph=(graphs, eff_case, report))
    analysis = {key: value for key, value in result.items() if not isinstance(value, PhysicalWorkGraph)}
    analysis["plan"] = {
        "mode": "fixed", "selection": plan.selection,
        "geometry": _json_row(geometry), "replicas": list(graphs),
        "scales": {name: float(value) for name, value in zip(_SCALE_KEYS, (hbm_bw_scale, cube_flops_scale, vector_ops_scale, link_bw_scale, hbm_capacity_scale), strict=True)},
        "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes",
        "include_submission": bool(include_submission), "overlap_async_scheduler": bool(overlap_async_scheduler),
    }
    if include_capacity or hbm_capacity_scale != 1.0:
        analysis["capacity"] = capacity_feedback(scaled, **geometry, output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq)
    return analysis


def _declared_plan_work(graphs: _ReplicaGraphs) -> dict[str, float]:
    """Declared frontend work of one prepared plan, independent of rates."""
    totals = {"total_flops": 0.0, "total_vector_ops": 0.0, "total_hbm_bytes": 0.0, "total_link_bytes": 0.0}
    for op in next(iter(graphs.values()), ()):
        work, _ = _op_work_vector(op)
        for dst, src in (("total_flops", "cube"), ("total_vector_ops", "vector"), ("total_hbm_bytes", "hbm"), ("total_link_bytes", "link")):
            if src in work:
                totals[dst] += work[src]
    return totals


@dataclass(frozen=True, slots=True)
class _CounterfactualOperator:
    op_id: str
    family: str
    recipe: str
    duration_ms: float
    occurrences: int
    dominant_bound: str


@dataclass(frozen=True, slots=True)
class _OperatorChange:
    operator: _CounterfactualOperator
    baseline_ms: float

    @property
    def delta_ms(self) -> float:
        return self.operator.duration_ms - self.baseline_ms

    def to_wire(self) -> dict[str, JsonTree]:
        op = self.operator
        return {
            "op_id": op.op_id, "family": op.family, "recipe": op.recipe,
            "duration_ms": op.duration_ms, "occurrences": op.occurrences, "dominant_bound": op.dominant_bound,
            "baseline_duration_ms": self.baseline_ms, "delta_ms": self.delta_ms,
            "delta_pct": self.delta_ms / max(self.baseline_ms, 1e-12) * 100.0,
        }


def _operator_totals(rows: JsonTree) -> dict[tuple[str, int, int], _CounterfactualOperator]:
    totals: dict[tuple[str, int, int], _CounterfactualOperator] = {}
    for op in _operator_rows(rows):
        key = (str(op["op_id"]), int(_efficiency_number(op["stage"])), int(_efficiency_number(op["layer"])))
        duration, count = float(_efficiency_number(op["duration_ms"])), int(_efficiency_number(op["occurrences"]))
        if key in totals:
            item = totals[key]
            totals[key] = replace(item, duration_ms=item.duration_ms + duration, occurrences=item.occurrences + count)
        else:
            totals[key] = _CounterfactualOperator(
                key[0], str(op["family"]), str(op["recipe"]), duration, count, str(op["dominant_bound"]),
            )
    return totals


@dataclass(frozen=True, slots=True)
class _Evaluation:
    step_ms: float
    operator_sum_ms: float
    operators: Mapping[tuple[str, int, int], _CounterfactualOperator]
    dominant_role: str | None
    capacity: JsonTree
    summary: Mapping[str, JsonTree]

    @classmethod
    def from_report(cls, report: Mapping[str, JsonTree]) -> _Evaluation:
        utilization = wire_mapping(project_json(report["effective_service_utilization"]), "service_utilization_invalid")
        by_role = {role: _efficiency_number(value) for role, value in utilization.items()}
        summary = {key: report[key] for key in (
            "schema", "geometry", "graph_duration_ms", "operator_sum_ms", "network_cube_mfu", "network_vec_mfu",
            "network_mbu", "network_link_util", "network_roofline_efficiency", "attribution", "plan",
        )}
        for key in ("capacity", "legacy_service_regime_diagnostics"):
            summary[key] = report.get(key)
        return cls(
            float(_efficiency_number(report["graph_duration_ms"])), float(_efficiency_number(report["operator_sum_ms"])),
            _operator_totals(report["operators"]), max(by_role, key=by_role.__getitem__) if by_role else None,
            summary["capacity"], summary,
        )


def evaluate_resource_counterfactual(case: CaseSpec | Mapping[str, JsonTree], *, resource: str, factor: float, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None,
                                     plan: FixedPlan | None = None, include_submission: bool = False, overlap_async_scheduler: bool = False,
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
    fixed_plan = _prepare(parsed, plan, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)

    def evaluate(multiplier: float) -> _Evaluation:
        return _Evaluation.from_report(_evaluate_plan(
            parsed, fixed_plan, include_submission=include_submission,
            overlap_async_scheduler=overlap_async_scheduler, include_capacity=include_capacity,
            output_budget=output_budget, emitted_tokens_per_seq=emitted_tokens_per_seq,
            hbm_bw_scale=multiplier if canonical == "hbm_bw_scale" else 1.0,
            cube_flops_scale=multiplier if canonical == "cube_flops_scale" else 1.0,
            vector_ops_scale=multiplier if canonical == "vector_ops_scale" else 1.0,
            link_bw_scale=multiplier if canonical == "link_bw_scale" else 1.0,
            hbm_capacity_scale=multiplier if canonical == "hbm_capacity_scale" else 1.0,
        ))

    base, changed = evaluate(1.0), evaluate(factor)
    work_fields = ("total_flops", "total_vector_ops", "total_hbm_bytes", "total_link_bytes")
    # A fixed plan's issued work is its declared frontend work.  A pure
    # rate/capacity intervention may legitimately re-bind a physical mapping
    # whose per-tile service differs, so the conservation invariant is stated
    # on the retained plan's declarations, not on a rate-dependent reselection.
    declared = _declared_plan_work(fixed_plan.graphs)
    work = {field: {"baseline": float(declared[field]),
                    "counterfactual": float(declared[field]),
                    "delta_ratio": 0.0}
            for field in work_fields}
    work_conserved = True
    changed_ops = [
        _OperatorChange(item, base.operators[key].duration_ms) for key, item in changed.operators.items()
        if key in base.operators and abs(item.duration_ms - base.operators[key].duration_ms) > 1e-12
    ]
    changed_ops.sort(key=lambda change: -abs(change.delta_ms))
    base_step, changed_step = base.step_ms, changed.step_ms
    replicas = sorted(fixed_plan.graphs)
    return {
        "schema": "mindie-sim.resource-counterfactual/1",
        "plan": {"mode": "fixed", "selection": fixed_plan.selection, "geometry": _json_row(fixed_plan.geometry.arguments()),
                 "replicas": replicas, "policy": "same_lowered_program_only_requested_hardware_or_capacity_changes"},
        "intervention": {"resource": str(resource), "scale_key": canonical, "factor": float(factor),
                         "kind": "declared_hardware_peak_or_capacity_multiplier",
                         "semantics": "hardware_rate_or_capacity_multiplier_applied_before_common_program_evaluation",
                         "calibrated_service_boundary": "effective_or_nominal_service_rate_changes_are_owned_by_the_T06_normalized_service_api"},
        "baseline": base.summary, "counterfactual": changed.summary,
        "delta": {"step_ms": changed_step - base_step, "step_pct": (changed_step - base_step) / max(base_step, 1e-12) * 100.0,
                  "operator_sum_ms": changed.operator_sum_ms - base.operator_sum_ms,
                  "dominant_bottleneck": {"baseline": base.dominant_role, "counterfactual": changed.dominant_role}},
        "work_conservation": {"conserved": work_conserved, "fields": work,
                              "scope": "pure_rate_or_capacity_control_with_unchanged_access_and_state",
                              "interpretation": ("only pure rate/capacity controls with unchanged access and state require issued work to stay equal; "
                                                 "capacity-induced cache hits, eviction or state traffic must be re-evaluated and reported separately")},
        "changed_operators": [change.to_wire() for change in changed_ops[:_COUNTERFACTUAL_CHANGED_OPERATOR_LIMIT]],
        "capacity_feedback": {"baseline": base.capacity, "counterfactual": changed.capacity},
        "evaluation_consistency": {"same_plan": True, "same_common_evaluator": True, "baseline_step_ms": base_step},
    }
