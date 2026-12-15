# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model body block lowering, boundary descriptors and padding specs.

[Role] Own layer block lowering, stage boundaries, and body-level graph framing.
[Invariants] Conserves layer ordering and exact token padding contracts.
[Timeouts & Locks] Cache access is synchronized. Graph construction runs outside the lock.
[Side-Effect Policy] Pure computation."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NotRequired, TypeAlias, TypedDict, TypeGuard, Unpack

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.memo_scope import ScopedMemo, memoized_operation
from mindie_agent.sim.coverage import _ModelCoverage
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.prediction.fusion_regions import node_capture
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_types import BodySelection, LogicalTargetGraphSet
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.runtime_contracts import Case, reject_diagnostic_case
from mindie_agent.sim.schema.step import Phase, StepRequest

from .execution import admit_prediction, require_admission_mode
from .graph_analysis import _GraphResult
from .structure_types import (
    describe_included_components,
    physical_global_ranks,
)

_RMSNORM_OPS_PER_ELEMENT = 5
_HC_AFFINE_OPS_PER_ELEMENT = 5
_HC_INVERSE_RMS_FINALIZE_OPS = 3
_HC_AFFINE_SCALAR_PARAMETERS = 3
_HC_PROJECTION_ALIGNMENT = 16
_HC_SILU_OPS_PER_ELEMENT = 4
_HC_GATE_MIX_OPS_PER_STREAM = 4
_HC_COMBINE_OPS_PER_ELEMENT = 4
_RESIDUAL_SOFTMAX_OPS_PER_ELEMENT = 5
_FP32_BYTES = 4
FINAL_LAYER = -1
_GRAPH_CACHE_LIMIT = 2
_BODY_PHASES: tuple[Phase, ...] = ("prefill", "decode", "denoise_step")

if TYPE_CHECKING:
    if TYPE_CHECKING:
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.primitives.schema import PrimitiveTable

    from .evaluation import ExecutionProgramSelection, ReportValue
    from .execution.decode_probe import _ProbeValue
    from .execution.dispatch import _IterationLowerer, _Lower
    from .operator_analysis import LogicalModelGraphSet
    from .program.binding import Recipe
    from .program.primitives import PrimitiveStore

    _CaseInput: TypeAlias = Case | Mapping[str, ReportValue]
    _Recipes: TypeAlias = ExecutionProgramSelection | Mapping[str, Recipe]

_SequenceCounts = int | list[int] | tuple[int, ...]
_Components = dict[str, str | int | None]


class _BodyOptions(TypedDict, total=False):
    phase: str
    tokens: int
    context: int
    sequences: _SequenceCounts
    scope: str
    recipes: _Recipes | None
    primitives: PrimitiveStore | None
    event_limit: int
    compact: bool
    padded_idle: bool
    primitive_table: PrimitiveTable | Literal[False] | None
    admission_mode: SimulationAdmissionMode
    resource_fusion: bool


class _BodyGeometry(TypedDict):
    phase: str
    tokens_per_sequence: int
    context_tokens: int
    sequences_per_replica: _SequenceCounts
    participating_replicas: list[int]
    sequences_by_replica: dict[int, int]
    valid_query_tokens_by_replica: dict[int, int]
    graph_query_tokens_by_replica: dict[int, int]
    graph_query_tokens: int
    padded_query_tokens_by_replica: dict[int, int]
    physical_global_rank_basis: str
    physical_global_ranks_by_replica: dict[int, tuple[int, ...]]
    padding_basis: str
    valid_query_tokens: int
    padded_query_tokens: int


class _BodyReport(_GraphResult, total=False):
    status: str
    scope: str
    production_entry: str
    body_forward_ms: float
    metric_boundary: str
    included_components: _Components
    geometry: _BodyGeometry
    routing: JsonObject
    default_mechanisms: BodySelection
    capacity: dict[str, _ProbeValue]
    boundary_details: Mapping[str, str | list[str]]


class _PdBodyHead(TypedDict):
    schema: str
    status: str
    scope: str
    deployment: str
    production_entry: NotRequired[str]


class _PdBodyReport(_ModelCoverage, _PdBodyHead):
    metric_boundary: str
    included_components: dict[str, _Components]
    body_forward_ms: dict[str, float]
    pools: dict[str, _BodyReport]


@dataclass(frozen=True, slots=True)
class _GraphGeometry:
    phase: str
    tokens: int
    context: int
    sequences: int | tuple[int, ...]
    scope: str
    defaults: bool
    padded_idle: bool


_GRAPH_CACHE: ScopedMemo[tuple[str, _GraphGeometry], tuple[Case, LogicalTargetGraphSet | LogicalModelGraphSet]] = ScopedMemo()


def _declaration_key(case: _CaseInput, geometry: _GraphGeometry) -> tuple[str, _GraphGeometry]:
    if isinstance(case, Mapping):
        payload = json.dumps(case, sort_keys=True, default=repr, ensure_ascii=False)
    else:
        payload = repr(case)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest, geometry


def _declared_graphs(
    case: _CaseInput, *, phase: str, tokens: int, context: int, sequences: _SequenceCounts,
    scope: str, apply_body_defaults: bool, padded_idle: bool,
) -> tuple[Case, LogicalTargetGraphSet | LogicalModelGraphSet]:
    graph_cache = _GRAPH_CACHE.table()
    key = _declaration_key(case, _GraphGeometry(
        phase, tokens, context, tuple(sequences) if isinstance(sequences, list) else sequences,
        scope, apply_body_defaults, padded_idle,
    ))
    if (cached := graph_cache.get(key)) is not None:
        return cached
    parsed = parse_case(case)
    from mindie_agent.sim.prediction.operator_analysis import target_graphs_logical
    graphs = target_graphs_logical(
        parsed, phase=phase, tokens=tokens, context=context,
        sequences=sequences, scope=scope,
        apply_body_defaults=apply_body_defaults, padded_idle=padded_idle)
    if len(graph_cache) >= _GRAPH_CACHE_LIMIT:
        graph_cache.pop(next(iter(graph_cache)))
    graph_cache[key] = (parsed, graphs)
    return parsed, graphs


@memoized_operation
def body_forward(
    case: _CaseInput, *, phase: str = "decode", tokens: int = 1, context: int = 0,
    sequences: _SequenceCounts = 1, scope: str = "body", recipes: _Recipes | None = None,
    primitives: PrimitiveStore | None = None, event_limit: int = 0, compact: bool = False,
    padded_idle: bool = False, primitive_table: PrimitiveTable | Literal[False] | None = None,
    admission_mode: SimulationAdmissionMode | None = None, resource_fusion: bool = True,
) -> _BodyReport:
    if scope not in {"body", "model"}:
        raise ModelingError(f"invalid_forward_scope:{scope}")
    if admission_mode is not None:
        require_admission_mode(admission_mode)
        case = parse_case(case)
        reject_diagnostic_case(case)
    parsed, graphs = _declared_graphs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences,
        scope=scope, apply_body_defaults=recipes is None,
        padded_idle=padded_idle)
    if admission_mode is not None:
        step = StepRequest(
            operator_choice(phase, _BODY_PHASES), tokens, context, sequences if isinstance(sequences, int) else tuple(sequences),
            "model" if scope == "model" else "body", requests_by_replica=tuple(graphs.request_views.items()),
            admission_mode=admission_mode,
        )
        captures = frozenset(
            replay.mode.value_or("aclgraph_full" if replay.graph_replay_scope.value_or("none") == "full"
                                 else "aclgraph_piecewise")
            for ops in graphs.values() for op in ops
            if (replay := node_capture(op)).graph_captured.value_or(replay.graph_replay_scope.value_or("none") == "full")
        )
        admit_prediction(parsed, step, mode=admission_mode, table=primitive_table,
                         resource_fusion=resource_fusion, captures=captures)
    if parsed.model.is_standalone_draft:
        raise ModelingError("draft_requires_target_model:attach_auxiliary_to_target;catalog_inspection_available")
    default_selection: BodySelection = (dict(graphs.default_selection) if recipes is None else
                         {"profile": "explicit_recipe_book_preserved"})
    ext_in = {"analysis_input": 0} if scope == "body" else None
    from mindie_agent.sim.prediction.evaluation import context_for
    from mindie_agent.sim.prediction.graph_analysis import graph_costs
    from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
    evaluation = context_for(parsed, None, recipes, primitives, primitive_table=primitive_table)
    if recipes is None:
        from mindie_agent.sim.prediction.execution.leaf_replay import LeafReplayPrograms

        class _BodyLeafReplayPrograms(LeafReplayPrograms):
            def _owns_logical(self, node: LogicalOpNode) -> bool:
                return super()._owns_logical(node) or node.semantic_kind in {"gated_rmsnorm", "norm_gate"}

        recipes = _BodyLeafReplayPrograms(evaluation.programs_for(parsed), parsed)
    result = graph_costs(parsed, graphs, recipes=recipes, primitives=primitives,
                         external_inputs=ext_in,
                         include_submission=False, isolated=False,
                         trace_limit=event_limit, compact=compact,
                         evaluation=evaluation)
    if phase == "denoise_step":
        denoising: _BodyReport = {}
        graph_fields: _GraphResult = denoising
        graph_fields.update(result)
        denoising["status"] = "modeled"
        denoising["scope"] = scope
        return denoising
    counts = cohort_sequence_counts(sequences, tuple(graphs))
    from mindie_agent.sim.prediction.execution.decode_probe import probe_capacity
    capacity = probe_capacity(parsed, context=context, tokens=tokens,
                              sequences=sequences, phase=phase,
                              padded_idle=padded_idle)
    padded = _query_rows(capacity["padded_query_tokens_by_replica"])
    graph_rows = _query_rows(capacity["graph_query_tokens_by_replica"])
    included = describe_included_components(parsed, scope=scope)
    active_stages = tuple(sorted({
        int(op.stage) for ops in graphs.values() for op in ops
    })) or None
    p = parsed.runtime.parallel
    canonical_ranks = all(
        int(die.rank) == idx for idx, die in enumerate(parsed.machine.dies)
    )
    rank_basis = (
        "dp_replica * tp + tp_rank"
        if int(p.pp) == 1 and int(p.pcp) == 1 and canonical_ranks
        else "machine.dies[((dp_replica * pp + stage) * pcp + pcp_rank) * tp + tp_rank].rank"
    )
    details: _BodyReport = {
        "schema": "mindie-sim.body-forward/1", "status": "modeled",
        "scope": scope, "body_forward_ms": result["duration_ms"],
        "metric_boundary": (
            "target_body_device_graph" if scope == "body" else "full_model_step_device_graph"
        ),
        "included_components": included,
        "geometry": {"phase": phase, "tokens_per_sequence": tokens,
                     "context_tokens": context, "sequences_per_replica": sequences,
                     "participating_replicas": list(graphs),
                     "sequences_by_replica": counts,
                     "valid_query_tokens_by_replica": {r: tokens * count for r, count in counts.items()},
                     "graph_query_tokens_by_replica": graph_rows,
                     "graph_query_tokens": sum(graph_rows.values()),
                     "padded_query_tokens_by_replica": padded,
                     "physical_global_rank_basis": rank_basis,
                     "physical_global_ranks_by_replica": physical_global_ranks(
                         parsed.runtime, tuple(graphs),
                         machine=parsed.machine, stages=active_stages),
                     "padding_basis": "graph_bucket_then_declared_sequence_parallel_padding",
                     "valid_query_tokens": tokens * sum(counts.values()),
                     "padded_query_tokens": sum(padded.values())},
        "routing": parsed.runtime.routing or {"policy": "probability_moments"},
        "default_mechanisms": default_selection,
        "capacity": capacity,
        "boundary_details": {
            "start": "input hidden states and KV cache ready",
            "end": ("target transformer body output ready on all cohort participants"
                    if scope == "body"
                    else "full model step (embedding, target body, draft if attached, lm_head) ready"),
            "excluded": (["embedding", "final_norm", "lm_head", "draft_generation",
                          "sampling", "host_submission", "scheduler", "pd_handoff",
                          "inter_step_wait"] if scope == "body"
                         else ["sampling", "host_submission", "scheduler", "pd_handoff",
                               "inter_step_wait"]),
            "speculation": "tokens includes every target verification row; acceptance does not scale work",
            "prefix_cache": "context KV is ready; query rows still execute",
            "deployment": "first independent DP cohort; no request admission or capacity guarantee",
        },
    }

    return {**result, **details}


def _is_query_rows(value: _ProbeValue) -> TypeGuard[dict[int, int]]:
    return isinstance(value, dict) and all(isinstance(count, int) for count in value.values())


def _query_rows(value: _ProbeValue) -> dict[int, int]:
    if not _is_query_rows(value):
        raise ModelingError("body_capacity_query_rows_invalid")
    return value


def _is_input_record(value: ReportValue) -> TypeGuard[Mapping[str, ReportValue]]:
    return isinstance(value, Mapping)


def _input_record(value: ReportValue, key: str) -> Mapping[str, ReportValue]:
    if not _is_input_record(value):
        raise ModelingError(f"body_case_mapping_required:{key}")
    return value


def _pd_body_forward_cases(
    cases: Mapping[str, Case], **options: Unpack[_BodyOptions],
) -> _PdBodyReport:
    resolved_scope = str(options["scope"]) if "scope" in options else "body"
    pools = {name: body_forward(declaration, **options) for name, declaration in cases.items()}
    from mindie_agent.sim.coverage import combine_coverage
    models = [declaration.model for declaration in cases.values()]
    head: _PdBodyHead = {
        "schema": "mindie-sim.body-forward/1", "status": "modeled", "scope": resolved_scope,
        "deployment": "disaggregated",
    }
    return {
        **head, **combine_coverage(models),
        "metric_boundary": (
            "independent_target_body_device_graph_per_pool" if resolved_scope == "body"
            else "independent_full_model_step_device_graph_per_pool"
        ),
        "included_components": {name: value["included_components"] for name, value in pools.items()},
        "body_forward_ms": {name: value["body_forward_ms"] for name, value in pools.items()},
        "pools": pools,
    }


def pd_body_forward(raw: Mapping[str, ReportValue], **options: Unpack[_BodyOptions]) -> _PdBodyReport:
    resource_fusion = bool(options["resource_fusion"]) if "resource_fusion" in options else True
    cases = _pd_body_prediction_case(raw, resource_fusion=resource_fusion)
    return _pd_body_forward_cases(cases, **options)


def _pd_body_prediction_case(
    case: Mapping[str, ReportValue], *, resource_fusion: bool,
) -> dict[str, Case]:
    common = {k: v for k, v in case.items() if k not in {"pools", "connector"}}
    declarations = _input_record(case["pools"], "pools")
    cases: dict[str, Case] = {}
    for name in ("prefill", "decode"):
        merged = {
            **common, **_input_record(declarations[name], name),
            "model": case["model"], "workload": case["workload"],
        }
        parsed = parse_case(merged)
        if not resource_fusion:
            runtime = parsed.runtime
            parsed = replace(
                parsed,
                runtime=replace(
                    runtime,
                    execution_overrides=replace(runtime.execution_overrides, resource_fusion=Slot.of(False)),
                ),
            )
        cases[name] = parsed
    return cases


def _body_prediction_case(case: _CaseInput, *, resource_fusion: bool) -> _CaseInput:
    if resource_fusion:
        return case
    parsed = parse_case(case)
    runtime = parsed.runtime
    return replace(
        parsed,
        runtime=replace(
            runtime,
            execution_overrides=replace(runtime.execution_overrides, resource_fusion=Slot.of(False)),
        ),
    )


@memoized_operation
def predict_body(
    case: _CaseInput, *, scope: str, phase: str | None, tokens: int | None,
    context: int | None, sequences: int | None, primitives: PrimitiveStore | None,
    recipes: _Recipes | None, lower: _Lower | _IterationLowerer | None, event_limit: int,
    primitive_table: PrimitiveTable | Literal[False] | None, resource_fusion: bool,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _BodyReport | _PdBodyReport:
    require_admission_mode(admission_mode)
    if lower is not None:
        raise ModelingError("body_scope_uses_target_frontend_not_custom_serving_lowerer")
    options: _BodyOptions = {
        "phase": phase or "decode", "tokens": 1 if tokens is None else tokens,
        "context": 0 if context is None else context, "sequences": 1 if sequences is None else sequences,
        "scope": "model" if scope == "model" else "body", "primitives": primitives,
        "recipes": recipes, "event_limit": event_limit, "primitive_table": primitive_table,
        "admission_mode": admission_mode, "resource_fusion": resource_fusion,
    }
    if isinstance(case, Mapping) and "pools" in case:
        return _pd_body_forward_cases(_pd_body_prediction_case(case, resource_fusion=resource_fusion), **options)
    return body_forward(_body_prediction_case(case, resource_fusion=resource_fusion), **options)
