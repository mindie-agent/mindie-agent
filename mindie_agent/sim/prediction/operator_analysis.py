# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent device-program costs before serving policy is applied.


[Role] Run each distinct physical operator through the shared execution engine.
[Invariants] The sum of isolated operator times is not a concurrent graph span
  or a serving latency. Names, layers and requests do not change physical cost.
[Timeouts & Locks] Bounded by the distinct operators in one active graph.
[Side-Effect Policy] No measurements, device contexts or external effects.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, TypedDict, TypeGuard, TypeVar, Unpack

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import normalize_json_object, wire_mapping
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.workload import RequestView

from .body_defaults import (
    BodySelection,
    TargetGraphSet,
    TargetOperators,
    effective_body_declaration,
)
from .execution.cohort_traffic import bind_cohort_traffic, synchronize_moe_allgather_cohort
from .execution.operator_replay import (
    _replay_scope as _replay_scope,
)
from .execution.operator_replay import (
    cohort_operator_costs as cohort_operator_costs,
)
from .execution.operator_replay import (
    operator_costs as _operator_replay_costs,
)
from .execution.operator_replay import (
    physical_id as physical_id,
)
from .execution.operator_replay import (
    physical_signature as physical_signature,
)
from .execution.operator_replay import (
    requires_collective_cohort as requires_collective_cohort,
)
from .frontend.features import FeatureConfig
from .graph import (
    GraphPolicy,
    _check_geometry,
    _check_positive_geometry,
    annotate_geometry,
    graph_padded_idle,
)
from .graph_analysis import (
    FIRST_PARTICIPANT,
    UNIFORM_COUNT_CARDINALITY,
    AnalysisRequestRebinder,
    analysis_view,
    rebind_analysis_requests_many,
)
from .sharding.local_tp import local_projection_policy, local_tp_spans_dp
from .structure import parse_case, parse_model

if TYPE_CHECKING:
    from mindie_agent.sim.compose.runtime import _CaseRecord
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.subgraphs import PortSet

    from .collectives.topology import Topology
    from .evaluation import EvaluationContext, ExecutionProgramSelection
    from .execution.operator_replay import _OperatorCostReport
    from .frontend.iteration import _ProgramOptions
    from .frontend.ports import ModelProgram
    from .program.binding import Recipe
    from .program.primitives import PrimitiveStore


_CaseField = TypeVar("_CaseField")


def operator_costs(
    case: Case | Mapping[str, _CaseField], ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, replay_scope: str | None = None,
    input_ready_ms: float = 0, replica: int = 0, evaluation: EvaluationContext | None = None,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    _compute_warm: bool = False, target_replicas: Sequence[int] | None = None,
) -> _OperatorCostReport:
    """Price local operators or complete replica->operators cohort mappings."""
    return _operator_replay_costs(
        case, ops, recipes=recipes, primitives=primitives, replay_scope=replay_scope,
        input_ready_ms=input_ready_ms, replica=replica, evaluation=evaluation,
        stream_plans=stream_plans, _compute_warm=_compute_warm,
        target_replicas=target_replicas,
    )



class _PrefixFields(TypedDict, total=False):
    prefix_tokens: int
    prefix_cache_key: str


def _analysis_prefix_fields(case: Case, index: int, context: int) -> _PrefixFields:
    requests = case.workload.requests
    if not requests:
        return {}
    spec = requests[index % len(requests)]
    declared = max(0, min(int(context), int(spec.prefix_tokens or 0)))
    key = str(spec.prefix_cache_key or "")
    if not declared and not key:
        return {}
    return {"prefix_tokens": declared, "prefix_cache_key": key}


def _selected_group(case: Case, selected_replica: int | None = None,
                    cohort: Sequence[int] | None = None) -> tuple[int, ...]:
    from mindie_agent.sim.prediction.execution.dispatch import cohorts
    groups = [tuple(group) for group in cohorts(
        case.runtime.parallel, case.machine, sharding=local_projection_policy(case.runtime),
    )]
    if cohort is not None:
        selected = tuple(int(value) for value in cohort)
        if selected not in groups:
            raise ValueError("target_graphs_cohort_is_not_a_declared_participant_group")
        return selected
    if selected_replica is not None:
        replica = int(selected_replica)
        group = next((group for group in groups if replica in group), None)
        if group is None:
            raise ValueError("target_graphs_selected_replica_out_of_range")
        return group
    if not groups:
        raise ValueError("target_graphs_requires_a_participant_group")
    return groups[0]


def implicit_analysis_views(
    case: Case, phase: str, tokens: int, context: int, sequences: int | Sequence[int], scope: str, *,
    draft_prepare: bool, participants: tuple[int, ...] | None = None,
) -> dict[int, tuple[RequestView, ...]]:
    """Resolve the case-derived request views before physical cohort padding."""
    group = _selected_group(case) if participants is None else participants
    counts = cohort_sequence_counts(_group_sequences(sequences, group, case.runtime.parallel), group)
    return {
        replica: tuple(
            analysis_view(case, f"analysis{replica}:{index}", tokens, context, scope, phase,
                          index=index, draft_prepare=draft_prepare, **_analysis_prefix_fields(case, index, context))
            for index in range(count)
        )
        for replica, count in counts.items()
    }


def _count_vector(sequences: int | Sequence[int]) -> TypeGuard[Sequence[int]]:
    return isinstance(sequences, (list, tuple))


def _group_sequences(sequences: int | Sequence[int], group: Sequence[int],
                     parallel: ParallelSpec) -> int | tuple[int, ...]:
    if type(sequences) is int:
        return sequences
    if not _count_vector(sequences):
        raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")
    values = tuple(sequences)
    if len(values) == len(group):
        return values
    if len(values) == parallel.dp:
        return tuple(values[replica] for replica in group)
    raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")


MODEL_SCOPE = "model"
_ReplicaViews = Mapping[int, tuple[RequestView, ...]]
_RoutingViews = Sequence[RequestView] | Mapping[int, Sequence[RequestView]]
_ProgramBindings = Mapping[int, tuple[tuple[RequestView, ...], tuple[RequestView, ...]]]
_ProgramOwners = Mapping[int, tuple[int, bool]]


class _LazyPrograms(Mapping[int, "ModelProgram"]):
    """Replica programs rebuilt on first access, never during lowering."""

    def __init__(self, seeds: Mapping[int, ModelProgram], bindings: _ProgramBindings | None = None,
                 owners: _ProgramOwners | None = None) -> None:
        self._seeds = dict(seeds)
        self._bindings = dict(bindings or {})
        self._owners = dict(owners or {})
        self._cache: dict[int, ModelProgram] = {}
        self._rebinders: dict[tuple[int, tuple[str, ...]], AnalysisRequestRebinder] = {}

    def __getitem__(self, replica: int) -> ModelProgram:
        key = int(replica)
        if key in self._cache:
            return self._cache[key]
        program = self._seeds[key]
        binding = self._bindings.get(key)
        if binding is not None:
            from .frontend.ports import ModelProgram

            source_views, target_views = binding
            source_ids = tuple(view.request_id for view in source_views)
            identity = id(program), source_ids
            rebinder = self._rebinders.get(identity)
            if rebinder is None:
                rebinder = self._rebinders[identity] = AnalysisRequestRebinder(program, source_ids)
            rebound = rebinder.bind(target_views)
            if not isinstance(rebound, ModelProgram):
                raise ModelingError("replica_program_rebind_invalid")
            program = rebound
        if key in self._owners:
            work = replace(program.work,
                           ops=_rebind_ep_owner(program.work.ops, self._owners[key][0],
                                                force_eplb=self._owners[key][1], model=True))
            program = replace(program, work=work)
        self._cache[key] = program
        return program

    def __iter__(self) -> Iterator[int]:
        return iter(self._seeds)

    def __len__(self) -> int:
        return len(self._seeds)


class ModelGraphSet(dict[int, tuple[OpSpec, ...]]):
    """Replica graph mapping from the same Frontend.program occurrences.

    The mapping keeps the existing ``TargetOperators`` tuple contract.  The
    attached executable is materialized lazily from the final cohort-bound
    replica graph so Local-TP rewrites and collective traffic are visible in
    ``work.ops`` without rebinding every replica during lowering.
    """

    request_views: _ReplicaViews
    padded_tokens: int
    sequence_layout: str

    def __init__(self, values: Mapping[int, tuple[OpSpec, ...]], *,
                 programs: Mapping[int, ModelProgram], bindings: _ProgramBindings | None = None,
                 owners: _ProgramOwners | None = None, kernels: JsonObject,
                 selection: BodySelection) -> None:
        self.programs = _LazyPrograms(programs, bindings, owners)
        self._attached: dict[int, ModelProgram] = {}
        self.scope = MODEL_SCOPE
        self.effective_kernels = deepcopy(kernels)
        self.default_selection = deepcopy(selection)
        super().__init__((replica, TargetOperators._with_declaration(
            ops, self.effective_kernels, self.default_selection, MODEL_SCOPE))
            for replica, ops in values.items())

    @property
    def ports(self) -> dict[int, PortSet]:
        return {replica: self.program(replica).ports for replica in self}

    def program(self, replica: int = 0) -> ModelProgram:
        key = int(replica)
        if key not in self._attached:
            from mindie_agent.sim.prediction.frontend.ports import program_attached_to
            self._attached[key] = program_attached_to(
                self.programs[key], tuple(self[key]))
        return self._attached[key]


class _CohortTokenDefault(Enum):
    FROM_GLOBAL_VIEWS = "from_global_views"


_UNSET = _CohortTokenDefault.FROM_GLOBAL_VIEWS


def target_operators(case: Case | Mapping[str, JsonValue], *, phase: str, tokens: int,
                     context: int = 0, sequences: int | Sequence[int] = 1, scope: str = "body",
                     media_tokens_per_sequence: int | None = None, resource_fusion: bool = True,
                     draft_prepare: bool = False, apply_body_defaults: bool = True,
                     routing_views: _RoutingViews | None = None, physical_rank: int | None = None,
                     query_position: int | None = None, selected_replica: int | None = None,
                     cohort: Sequence[int] | None = None, pure_model: bool = False,
                     layer_limit: int | None = None) -> tuple[OpSpec, ...]:
    graphs = target_graphs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        media_tokens_per_sequence=media_tokens_per_sequence, resource_fusion=resource_fusion,
        draft_prepare=draft_prepare, apply_body_defaults=apply_body_defaults,
        routing_views=routing_views, physical_rank=physical_rank, query_position=query_position,
        selected_replica=selected_replica, cohort=cohort, pure_model=pure_model,
        layer_limit=layer_limit,
    )
    selected = next(iter(graphs)) if selected_replica is None else selected_replica
    ops = tuple(op for op in graphs[selected] if op.family != "barrier")
    if isinstance(graphs, TargetGraphSet):
        return TargetOperators(ops, kernels=graphs.effective_kernels,
                               selection=graphs.default_selection, scope=scope)
    return ops


def _dit_graphs(case: Case, phase: str, tokens: int, sequences: int | Sequence[int],
                context: int, scope: str, replica: int | None, cohort: Sequence[int] | None,
                rank: int | None, layer_limit: int | None, requests: Sequence[RequestView] = ()) -> TargetGraphSet:
    from mindie_agent.sim.schema.workload import RequestView

    from .frontend.diffusion_builders import DenoiserGraphs, DenoiserPlan, lower_denoiser

    if phase != "denoise_step" or context:
        raise ModelingError(f"diffusion_requires_denoise_step_without_context:{phase}:{context}")
    _check_positive_geometry(tokens, 1, context, scope)
    replicas = tuple(range(case.runtime.parallel.dp))
    if cohort is not None:
        replicas = tuple(cohort)
    if replica is not None:
        replicas = (replica,)
    if not replicas or any(r not in range(case.runtime.parallel.dp) for r in replicas):
        raise ModelingError("dit_replica_outside_declared_placement")
    owner = _rank_owner(case, rank, replicas) if rank is not None else None
    counts = cohort_sequence_counts(_group_sequences(sequences, replicas, case.runtime.parallel), replicas)
    if any(v.phase != phase or v.q_len != tokens or v.context or v.draft_proposal_tokens or v.padding for v in requests):
        raise ModelingError("dit_requests_require_equal_latent_geometry_without_history")
    views = {
        r: tuple(requests) or tuple(
            RequestView.create(f"video{r}:{i}", tokens, 0, False, phase, draft_verify=False, draft_prepare=False)
            for i in range(count)
        )
        for r, count in counts.items() if count
    }
    plan = DenoiserPlan.from_case(case, tokens)
    capture = GraphPolicy()

    def lower(r: int, requests: tuple[RequestView, ...]) -> tuple[OpSpec, ...]:
        ops = lower_denoiser(case, plan, requests, r, rank if r == owner else None, layer_limit, scope)
        if capture.boundary(case.runtime) is None:
            return ops
        bucket, mode = capture.select(requests, case.runtime)
        return capture.apply(
            ops, mode, case.runtime, pool_key=f"{phase}:{bucket}",
            invocation_id=f"replica{r}:{requests[0].request_id}", phase=phase,
        )

    return DenoiserGraphs(case, plan, {
        r: lower(r, requests) for r, requests in views.items()
    }, views, scope)


def cohort_sequence_counts(sequences: int | Sequence[int], participants: Sequence[int]) -> dict[int, int]:
    """Scalar means each DP replica; a list declares the complete EP cohort."""
    if type(sequences) is int and sequences > 0:
        return {replica: sequences for replica in participants}
    if (not _count_vector(sequences) or len(sequences) != len(participants)
            or any(type(value) is not int or value < 0 for value in sequences)
            or not any(sequences)):
        raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")
    return dict(zip(participants, sequences, strict=True))


def _check_draft_preparation(case: Case, phase: str, scope: str, enabled: bool) -> None:
    if enabled:
        from mindie_agent.sim.catalog.draft import optional_draft_spec
        if phase != "prefill" or scope != "model":
            raise ValueError("draft_preparation_requires_prefill_model_scope")
        mode = declared_field(case.runtime.metadata, "draft_mode").value_or(JsonNull.NULL)
        if not mode or mode == "none":
            raise ValueError("draft_preparation_requires_declared_runtime_draft_mode")
        optional_draft_spec(case.model, str(mode))


def _slice_model_for_layer_limit(model: ModelSpec, runtime: Software,
                                 layer_limit: int | None) -> tuple[ModelSpec, Software]:
    """Apply ``layer_limit`` consistently to ``model`` and PP stage mapping."""
    if layer_limit is None:
        return model, runtime
    total_layers = len(model.layer_plans) or int(model.layers)
    limit = min(total_layers, max(1, int(layer_limit)))
    if limit >= total_layers:
        return model, runtime
    sliced_model = replace(
        model,
        layers=limit,
        layer_plans=LayerSequence.from_layers(model.layer_plans[:limit]),
    )
    sliced_runtime = runtime
    pp = int(runtime.parallel.pp or 1)
    if runtime.pp_layer_partition.value_or(()) or pp > 1:
        base_counts = runtime.pp_layer_partition.value_or(()) or tuple(
            total_layers // pp + int(i < total_layers % pp)
            for i in range(pp)
        )
        remaining = limit
        sliced_counts = []
        for count in base_counts:
            take = min(int(count), remaining)
            sliced_counts.append(take)
            remaining -= take
        sliced_runtime = replace(runtime, pp_layer_partition=Slot.of(tuple(sliced_counts)))
    return sliced_model, sliced_runtime


def normalize_moe_route_for_lowering(case: Case) -> Case:
    """Leave an undeclared effective MC2 level unset for the route selector."""
    route = declared_field(case.runtime.metadata, "moe_route").value_or(JsonNull.NULL)
    if not isinstance(route, Mapping) or route.get("effective_enable_fused_mc2") is not JsonNull.NULL:
        return case
    normalized = {name: item for name, item in route.items() if name != "effective_enable_fused_mc2"}
    entries = tuple((key, normalized if key == "moe_route" else value) for key, value in case.runtime.metadata)
    return replace(case, runtime=replace(case.runtime, metadata=entries))


def _target_ops(
    case: Case, views: tuple[RequestView, ...], scope: str, *,
    global_views: tuple[RequestView, ...] | None = None, resource_fusion: bool = True,
    cohort_tokens: int | _CohortTokenDefault | None = _UNSET, phase: str = "",
    replica: int = 0, active_rows: int | None = None,
    source_rows_by_replica: Sequence[int] | None = None, routing_global_tokens: int | None = None,
    routing_views: Sequence[RequestView] | None = None, cohort_views_by_replica: _ReplicaViews | None = None,
    physical_rank: int | None = None, explicit_physical_rank: bool = False,
    query_position: int | None = None, model_programs: dict[int, ModelProgram] | None = None,
    layer_limit: int | None = None, quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> tuple[OpSpec, ...]:
    from mindie_agent.sim.prediction.frontend.driver import Frontend, attention_policy_from_fields
    from mindie_agent.sim.schema.workload import IterationPlan

    from .implementation_selection import resolve

    case = normalize_moe_route_for_lowering(case)
    features = FeatureConfig.from_runtime(
        case.runtime, case.model, machine=case.machine)
    frontend = Frontend(
        attention_policy=attention_policy_from_fields(case.runtime.attention_policy),
        features=features)
    if cohort_tokens is _UNSET:
        global_tokens = (sum(v.q_len + v.draft_proposal_tokens for v in global_views)
                         if global_views is not None else None)
    else:
        global_tokens = cohort_tokens
    if scope == "model":
        model, runtime = _slice_model_for_layer_limit(case.model, case.runtime, layer_limit)
        program = frontend.program(
            IterationPlan(views), model, runtime, case.machine,
            assembly="model", global_tokens=global_tokens,
            global_views=global_views, resource_fusion=resource_fusion,
            replica=replica, source_rows_by_replica=source_rows_by_replica,
            routing_global_tokens=routing_global_tokens,
            routing_views=tuple(routing_views) if routing_views is not None else None,
            cohort_views_by_replica=cohort_views_by_replica,
            physical_rank=physical_rank,
            explicit_physical_rank=explicit_physical_rank,
            query_position=query_position,
            quant_plan=quant_plan,
            stack_id=stack_id)
        if model_programs is not None:
            model_programs[replica] = program
        work = program.work
        result: list[OpSpec] = []
        aliases: dict[str, tuple[str, ...]] = {}
        for op in work.ops:
            dependencies = tuple({
                parent: None for dep in op.deps for parent in aliases.get(dep, (dep,))
            })
            if op.family in {"sampling", "token_commit"}:
                # Draft cache preparation follows target completion, but this
                # public boundary excludes sampling and the serving commit.
                aliases[op.op_id] = dependencies
                continue
            rebound = replace(op, deps=dependencies) if dependencies != op.deps else op
            if op.op_id == "iteration_input":
                rebound = _with_replay_scope(rebound, work.replay_scope)
            result.append(rebound)
        return tuple(result)
    views = tuple(replace(v, q_len=v.q_len + v.draft_proposal_tokens) for v in views)
    bucket, replay_scope = frontend.graph.select(views, case.runtime) if views else (None, "none")
    padded_tokens = max(sum(v.q_len for v in views), bucket or 0)
    runtime, selections = resolve(case.runtime, views, padded_tokens=padded_tokens,
                                  replay_scope=replay_scope, global_views=global_views)
    from mindie_agent.sim.prediction.frontend.features import mark_analytical_runtime
    runtime = mark_analytical_runtime(runtime, (
        {"selector": str(record.get("selector")), "coverage": "analytical_semantic_work"}
        for record in selections if record.get("coverage") == "analytical_semantic_work"
    ))
    case = replace(case, runtime=runtime)
    from .execution.rank_ledger import selected_lane
    local, local_tokens, pcp_prefill = frontend.partition_views(
        views, case.runtime, padded_tokens, model=case.model,
        lane=selected_lane(case.runtime.parallel, case.machine, replica, physical_rank))
    pcp_cohort = case.runtime.parallel.pcp > 1 and any(
        v.phase == "prefill" for v in (global_views or views))
    body_global_tokens = (
        frontend.pcp_cohort_tokens(views, local, local_tokens, case.runtime,
                                   global_tokens=global_tokens, global_views=global_views)
        if pcp_cohort else global_tokens
    )
    body_ops, _ = frontend.body(case.model, case.runtime, local, ready="analysis_input",
                          tokens=local_tokens, mode=views[0].phase if views else phase,
                          global_tokens=body_global_tokens, replica=replica,
                          source_rows_by_replica=source_rows_by_replica,
                          routing_global_tokens=routing_global_tokens,
                          routing_views=tuple(routing_views) if routing_views is not None else None,
                          cohort_views_by_replica=cohort_views_by_replica,
                          physical_rank=physical_rank,
                          explicit_physical_rank=explicit_physical_rank,
                          query_position=query_position,
                          machine=case.machine, layer_limit=layer_limit)
    # Source lowerings consume the same active/storage distinction as the
    # model path, including MC2's mask over padded graph inputs.
    logical_rows = (sum(v.logical_q_len for v in views) if active_rows is None
                    else int(active_rows))
    ops = annotate_geometry(body_ops, active_rows=logical_rows,
                            physical_rows=padded_tokens)
    from .implementation_selection import LoweringRegion, lower_regions

    logical_rows = (sum(v.logical_q_len for v in views) if active_rows is None
                    else int(active_rows))
    # T11 owns representation insertion, the post-insertion partition and
    # capture inheritance.  The independent body entry consumes the same
    # lower_regions result as the model path; no pre-insertion graph partition
    # or old-family suffix is used here.
    region = LoweringRegion(
        tuple(ops), case.runtime, case.model.activation_dtype, local_tokens,
        selections=tuple(selections or ()))
    lowered, _ = lower_regions(
        [region], graph=frontend.graph, replay_scope=replay_scope,
        runtime=case.runtime, resource_fusion=resource_fusion)
    lowered = annotate_geometry(lowered, active_rows=logical_rows,
                                physical_rows=padded_tokens)
    return tuple(_with_replay_scope(op, replay_scope) for op in lowered)


def _with_replay_scope(op: OpSpec, scope: str) -> OpSpec:
    capture = op.capture_replay
    return op.with_capture(replace(capture, graph_replay_scope=Slot.of(op_enums.parse_graph_replay_scope(scope))))


def _media_case(case: Case, views: Sequence[RequestView], scope: str, media_tokens: int | None) -> Case:
    from mindie_agent.sim.prediction.frontend.iteration import _media_counts

    if scope != "model" or not any(v.phase == "prefill" for v in views):
        if media_tokens:
            raise ValueError("media_analysis_requires_prefill_model_scope")
        return case
    if media_tokens is None:
        if any(_media_counts(case.runtime).values()):
            raise ValueError("analysis_requires_explicit_media_tokens_per_sequence:0_excludes_tower")
        return case
    if not isinstance(media_tokens, int) or media_tokens < 0:
        raise ValueError("analysis_media_tokens_must_be_nonnegative_integer")
    declarations = {key: value for key, value in case.runtime.metadata}
    declarations["media_tokens_by_request"] = {view.request_id: media_tokens for view in views}
    return replace(case, runtime=replace(case.runtime, metadata=tuple(declarations.items())))


_SOURCE_FORCE_EPLB = "source_force_eplb_masked_integer_counts"
_BALANCED_EXPERT_COUNTS = "forced_balanced_integer_counts"


def _rebind_ep_owner(
    ops: Sequence[OpSpec], owner: int, *, force_eplb: bool = False, model: bool = False,
) -> tuple[OpSpec, ...]:
    """Bind the destination EP bank and preserve the ordered source assignment ledger."""
    owner_slot = Slot.of(owner)
    result = []
    for op in ops:
        if model and not force_eplb and op.phase.startswith("draft"):
            result.append(op)
            continue
        sharding, execution = op.sharding, op.execution
        if sharding.ep_rank.present and sharding.ep_rank.value != owner:
            sharding = replace(sharding, ep_rank=owner_slot)
        moe = execution.moe
        if moe.routing_price_owner.present and moe.routing_price_owner.value != owner:
            moe = replace(moe, routing_price_owner=owner_slot)
        ledger = moe.assignment_ledger
        lowering = execution.lowering
        if ledger.present and ledger.value.basis == _SOURCE_FORCE_EPLB:
            rows = ledger.value.rank_expert_rows[owner]
            if rows != ledger.value.local_expert_rows:
                moe = replace(moe, assignment_ledger=Slot.of(replace(ledger.value, local_expert_rows=rows)))
                lowering = replace(lowering, matrix_group_rows=rows)
        if moe is not execution.moe or lowering is not execution.lowering:
            execution = replace(execution, moe=moe, lowering=lowering)
        result.append(replace(op, sharding=sharding, execution=execution)
                      if sharding is not op.sharding or execution is not op.execution else op)
    return tuple(result)


def _force_eplb_reuse(case: Case) -> bool:
    """The A3 DP/EP caller carries one ordered ledger for the full communicator."""
    runtime = case.runtime
    native = runtime.kernels.get("native_moe_protocol")
    return (
        runtime.kernels.get("force_eplb_source") == {"kind": "ascend_dp_ep", "global_bs": 0}
        and isinstance(native, Mapping) and native.get("kind") == "arch22_v2_caller"
        and runtime.routing == {"policy": "balanced"}
        and runtime.parallel.pp == 1
        and runtime.parallel.ep_spans_dp
        and not runtime.kernels.get("sequence_parallel")
        and not runtime.kernels.get("moe_token_partition")
    )


def _force_eplb_peers(
    ops: tuple[OpSpec, ...], source: int, peers: Mapping[int, int],
) -> tuple[int, ...]:
    """Admit peers with equal local work and retain their actual expert order."""
    ledgers = set()
    for op in ops:
        moe = op.execution.moe
        ledger = moe.assignment_ledger
        if not ledger.present:
            continue
        assignment = ledger.value
        if assignment.basis == _BALANCED_EXPERT_COUNTS and op.phase.startswith("draft"):
            # The draft caller may pick the heaviest lane of its TP shard.
            # Equal banks keep both the lane choice and its tensor work stable.
            if any(rows != assignment.local_expert_rows for rows in assignment.rank_expert_rows):
                return ()
            continue
        if (
            assignment.basis != _SOURCE_FORCE_EPLB
            or op.family != "grouped_gemm" or op.sharding.ep_rank.value_or(-1) != source
            or moe.routing_realization.present
            or op.execution.lowering.matrix_group_rows != assignment.local_expert_rows
            or assignment.local_expert_rows != assignment.rank_expert_rows[source]
        ):
            return ()
        ledgers.add(assignment)
    return tuple(
        replica for replica, owner in peers.items()
        if ledgers and all(
            ledger.valid_token_rank_counts[owner] == ledger.valid_token_rank_counts[source]
            and ledger.rank_assignment_rows[owner] == ledger.rank_assignment_rows[source]
            and ledger.peer_assignment_rows[owner][owner] == ledger.peer_assignment_rows[source][source]
            and sum(row > 0 for row in ledger.rank_expert_rows[owner]) == ledger.matrix_groups
            for ledger in ledgers
        )
    )


def _build_topology(case: Case) -> Topology:
    from .collectives.topology import Topology
    case.machine.validate_placement(case.runtime.parallel)
    return Topology(case.machine, case.runtime.parallel)


def _physical_rank_for(case: Case, replica: int, topology: Topology | None = None) -> int:
    active = _build_topology(case) if topology is None else topology
    stage = FIRST_PARTICIPANT
    ranks = active.ranks(replica, stage) if replica >= 0 else ()
    if not ranks:
        raise ModelingError(f"analysis_stage_rank_missing:replica={replica}:stage={stage}")
    return ranks[FIRST_PARTICIPANT]


def _rank_owner(case: Case, rank: int, replicas: Sequence[int]) -> int:
    topology = _build_topology(case)
    for replica in replicas:
        if any(rank in topology.ranks(replica, stage) for stage in range(case.runtime.parallel.pp)):
            return replica
    raise ModelingError(f"target_physical_rank_outside_cohort:{rank}")


def _routing_views_for(value: _RoutingViews | None, replica: int) -> Sequence[RequestView] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(replica)
    return value


def _cohort_routing_geometry(
    case: Case, participants: Sequence[int], logical_views: _ReplicaViews,
    global_views: Sequence[RequestView] | None, active_rows_by_replica: Mapping[int, int],
    allgather_padded_cohort: int | None,
) -> _RoutingGeometry:
    padded_cohort = allgather_padded_cohort
    sequence_parallel = case.runtime.kernels.get("sequence_parallel")
    sp_padding = sequence_parallel.get("padding") if isinstance(sequence_parallel, dict) else None
    if len(logical_views) > 1 and (case.runtime.routing.get("policy") == "balanced"
                                   or sp_padding == "right_to_tp"):
        from .sharding.routing import cohort_padded_tokens
        padded_cohort = cohort_padded_tokens(logical_views.values(), case.runtime)
    # The ordinary selector consumes the source rows each physical EP rank
    # actually owns.  With SP, valid_per_tp is that exact ownership; flattening
    # the DP replicas gives the EP-rank vector.  Without SP the vector remains
    # DP-scoped and the lowering keeps its declared uniform peer policy.
    source_rows_by_replica = tuple(
        active_rows_by_replica[p] for p in participants)
    routing_global_tokens = (
        padded_cohort if padded_cohort is not None
        else (sum(active_rows_by_replica.values())
              if global_views is not None else None))
    if (len(participants) > UNIFORM_COUNT_CARDINALITY and "sequence_parallel" in case.runtime.kernels
            and not case.runtime.parallel.rank_table.present):
        from .graph import GraphPolicy
        from .sharding.sequence_parallel import select as select_sp
        total_global = (padded_cohort if padded_cohort is not None
                        else sum(active_rows_by_replica.values()))
        physical_rows: list[int] = []
        for replica in participants:
            expanded = tuple(
                replace(v, q_len=v.q_len + v.draft_proposal_tokens)
                for v in logical_views[replica])
            rows = active_rows_by_replica[replica]
            padded = rows
            if sp_padding == "right_to_tp" and expanded:
                bucket, _ = GraphPolicy().select(expanded, case.runtime)
                padded = max(rows, int(bucket or FIRST_PARTICIPANT))
            plan = select_sp(
                case.runtime, case.model, expanded,
                tokens=padded, global_tokens=total_global)
            if plan is not None:
                physical_rows.extend(plan.valid_per_tp)
        if physical_rows:
            source_rows_by_replica = tuple(physical_rows)
    return padded_cohort, source_rows_by_replica, routing_global_tokens


def _can_reuse_replica_graph(
    case: Case, scope: str, counts: Mapping[int, int],
    routing_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None,
    query_position: int | None, *, force_eplb: bool,
) -> bool:
    raw_realizations = case.runtime.routing.get("realizations")
    realizations = raw_realizations if isinstance(raw_realizations, (list, tuple)) else ()
    explicit_routing = any(
        isinstance(item, Mapping) and any(key in item for key in (
            "requests", "request_views", "expert_placement", "source_owners",
            "source_owner", "query_position"))
        for item in realizations)
    return (
        case.machine.homogeneous
        and not case.runtime.parallel.rank_table.present
        and not case.runtime.parallel.cp_spans_dp
        and (force_eplb or not case.runtime.kernels.get("force_eplb_source"))
        and not isinstance(routing_views, Mapping)
        and (len(set(counts.values())) <= UNIFORM_COUNT_CARDINALITY if scope != "model" else (
            (force_eplb or not case.runtime.routing)
            and case.runtime.parallel.pcp == 1
            and not local_tp_spans_dp(case.runtime.parallel)
            and routing_views is None
            and query_position is None
            and all(layer.num_experts % case.runtime.parallel.ep == 0 for layer in case.model.layer_plans)
        ))
        and (force_eplb or case.runtime.routing.get("policy") != "balanced")
        and int(case.runtime.parallel.redundant_experts_per_rank or 0) <= 0
        and "expert_slot_map" not in case.runtime.routing
        and (int(case.model.num_experts) <= 0
             or int(case.runtime.parallel.ep or 1) <= 0
             or int(case.model.num_experts)
             % max(1, int(case.runtime.parallel.ep)) == 0)
        and (int(case.runtime.parallel.ep or 1) <= UNIFORM_COUNT_CARDINALITY
             or len(set(case.model.expert_routing or ())) <= UNIFORM_COUNT_CARDINALITY)
        and not explicit_routing
        and not any(
            isinstance(item, Mapping) and "replica" in item
            for item in realizations
        )
    )


_RoutingGeometry = tuple[int | None, tuple[int, ...], int | None]


def _replica_graph_groups(
    case: Case, scope: str, counts: Mapping[int, int], participants: tuple[int, ...],
    views: Mapping[int, tuple[RequestView, ...]],
    routing_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None,
    query_position: int | None, ep_geometry: Mapping[int, _RoutingGeometry],
    active_rows: Mapping[int, int],
    *, force_eplb: bool,
) -> tuple[tuple[int, ...], ...]:
    if len(participants) <= UNIFORM_COUNT_CARDINALITY or not _can_reuse_replica_graph(
        case, scope, counts, routing_views, query_position, force_eplb=force_eplb,
    ):
        return tuple((replica,) for replica in participants)
    if scope != MODEL_SCOPE:
        return (participants,)
    groups: dict[tuple[tuple[RequestView, ...], _RoutingGeometry, int, int], list[int]] = {}
    # Implicit ranks start at the first lane of the first stage. The caller
    # and topology guards above exclude rank-specific routing and placement.
    for replica in participants:
        # State slots are local indices on this path. Keep slot, generation and
        # publication identity in the key, including for caller-supplied views.
        geometry = tuple(replace(view, request_id="") for view in views[replica])
        ep_group = replica // case.runtime.parallel.ep_dp_width if force_eplb else 0
        key = geometry, ep_geometry[replica], active_rows[replica], ep_group
        groups.setdefault(key, []).append(replica)
    return tuple(tuple(group) for group in groups.values())


def _ep_owner_for_replica(case: Case, replica: int, topology: Topology | None = None) -> int:
    """Resolve ``replica``'s EP group ordinal from its physical rank position."""
    active = _build_topology(case) if topology is None else topology
    stage = FIRST_PARTICIPANT
    rank = _physical_rank_for(case, replica, active)
    matches = tuple(group for group in active.groups("ep", replica, stage) if rank in group)
    if len(matches) != 1:
        raise ModelingError(f"analysis_ep_group_membership:replica={replica}:stage={stage}:rank={rank}")
    return matches[0].index(rank)


def _ep_routing_geometry_by_replica(
    case: Case, participants: tuple[int, ...], logical_views: _ReplicaViews,
    active_rows_by_replica: Mapping[int, int], allgather_padded_cohort: int | None,
) -> dict[int, _RoutingGeometry]:
    """Compute EP-group-scoped routing geometry for each replica in ``participants``."""
    from .execution.rank_ledger import ep_replica_group

    cache: dict[tuple[int, ...], _RoutingGeometry] = {}
    by_replica: dict[int, _RoutingGeometry] = {}
    for replica in participants:
        ep_reps = ep_replica_group(
            case.runtime.parallel, case.machine, participants, replica)
        if ep_reps not in cache:
            ep_logical = {d: logical_views[d] for d in ep_reps}
            ep_active = {d: active_rows_by_replica[d] for d in ep_reps}
            ep_global_views = (
                tuple(v for d in ep_reps for v in ep_logical[d])
                if len(ep_reps) > 1 else None
            )
            ep_allgather = (
                allgather_padded_cohort
                if ep_reps == participants
                else (len(ep_reps) * max(ep_active.values(), default=0)
                      if (allgather_padded_cohort is not None and len(ep_reps) > 1)
                      else None)
            )
            padded_ep, source_rows, routing_tokens = _cohort_routing_geometry(
                case, ep_reps, ep_logical, ep_global_views, ep_active, ep_allgather)
            cohort_tokens = (
                padded_ep if padded_ep is not None
                else (sum(ep_active.values()) if len(ep_reps) > 1 else None)
            )
            cache[ep_reps] = (cohort_tokens, source_rows, routing_tokens)
        by_replica[replica] = cache[ep_reps]
    return by_replica


def _finalize_target_graph_set(
    case: Case, graphs: Mapping[int, tuple[OpSpec, ...]], views: _ReplicaViews, *,
    scope: str, selection: BodySelection, program_sources: Mapping[int, int],
    model_programs: Mapping[int, ModelProgram], program_bindings: _ProgramBindings,
    program_owners: _ProgramOwners, padded_tokens: int, layout: str,
) -> TargetGraphSet | ModelGraphSet:
    graph_set: TargetGraphSet | ModelGraphSet
    if scope == "body":
        graph_set = TargetGraphSet(graphs, kernels=case.runtime.kernels,
                                   selection=selection, scope=scope)
    else:
        program_seeds = {replica: model_programs[program_sources[replica]] for replica in graphs}
        graph_set = ModelGraphSet(graphs, programs=program_seeds,
                                  bindings=program_bindings, owners=program_owners,
                                  kernels=case.runtime.kernels, selection=selection)
    graph_set.request_views = dict(views)
    graph_set.padded_tokens = int(padded_tokens or 0)
    graph_set.sequence_layout = str(layout or "")
    return graph_set


def _resolve_target_phase(case: Case, phase: str, stack_id: str) -> tuple[Case, RuntimeQuantPlan | None, str]:
    from mindie_agent.sim.compose.runtime import (
        resolve_case_contracts,
        sync_case_lowerings_from_plan,
    )

    composed = wire_mapping(declared_field(case.runtime.metadata, "single_spine").value, "single_spine_invalid")
    inputs = wire_mapping(composed["contract_inputs"], "single_spine_contract_inputs_missing")
    if (not stack_id and phase == inputs["eff_phase"]
            and declared_field(case.runtime.metadata, "deployment_role").value_or(inputs["eff_role"]) == inputs["eff_role"]):
        resolved_stack = composed["stack_id"]
        if not isinstance(resolved_stack, str):
            raise ModelingError("single_spine_stack_id_invalid")
        return case, None, resolved_stack
    _, quant, lowering = resolve_case_contracts(
        case, phase=phase, stack_id=stack_id, publish_scenario=False,
    )
    declaration: _CaseRecord = {"runtime": case.runtime.to_dict()}
    sync_case_lowerings_from_plan(declaration, lowering)
    scoped_selectors = {"mla_prolog", "native_fusion"}
    original = wire_mapping(case.runtime.kernels.get("lowerings", {}), "runtime_lowerings_invalid")
    resolved_runtime = normalize_json_object(declaration["runtime"])
    resolved_kernels = wire_mapping(resolved_runtime.get("kernels", {}), "runtime_kernels_invalid")
    resolved = wire_mapping(resolved_kernels.get("lowerings", {}), "runtime_lowerings_invalid")
    case = replace(case, runtime=replace(case.runtime, kernels={
        **case.runtime.kernels, "lowerings": {
            **{name: value for name, value in original.items() if name not in scoped_selectors},
            **{name: value for name, value in resolved.items() if name in scoped_selectors},
        },
    }))
    return case, quant, lowering.stack_id


def target_graphs(
    case: Case | Mapping[str, JsonValue], *, phase: str, tokens: int, context: int = 0,
    sequences: int | Sequence[int] = 1, scope: str = "model",
    media_tokens_per_sequence: int | None = None, resource_fusion: bool | None = None,
    draft_prepare: bool = False, apply_body_defaults: bool = True, padded_idle: bool = False,
    routing_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None = None,
    physical_rank: int | None = None, query_position: int | None = None,
    selected_replica: int | None = None, cohort: Sequence[int] | None = None,
    pure_model: bool = False, layer_limit: int | None = None, requests: Sequence[RequestView] = (),
    padded_tokens: int = 0, layout: str = "", quant_plan: RuntimeQuantPlan | None = None,
    stack_id: str = "",
) -> TargetGraphSet | ModelGraphSet:
    """One DP cohort; scalar sequences repeat, lists declare every replica.

    ``padded_idle`` retains the declared physical capture rows for a replica
    whose logical sequence count is zero.  The logical ledger stays empty; the
    physical padding view launches the actual graph bucket and EP kernel
    participation without inventing a logical request.
    """
    case = parse_model(case) if pure_model else parse_case(case)
    if resource_fusion is None:
        resource_fusion = bool(declared_field(case.runtime.metadata, "resource_fusion").value_or(True))
    if quant_plan is None and declared_field(case.runtime.metadata, "single_spine").value_or(False):
        case, quant_plan, stack_id = _resolve_target_phase(case, phase, stack_id)
    if declared_field(case.model.metadata, "dit_config").present:
        return _dit_graphs(case, phase, tokens, sequences, context, scope,
                           selected_replica, cohort, physical_rank, layer_limit, requests)
    _check_geometry(phase, tokens, 1, context, scope)
    case, selection = effective_body_declaration(
        case, phase, tokens=tokens, scope=scope, enabled=apply_body_defaults)
    _check_draft_preparation(case, phase, scope, draft_prepare)
    if physical_rank is not None and selected_replica is None and cohort is None:
        selected_replica = _rank_owner(case, physical_rank, range(case.runtime.parallel.dp))
    participants = _selected_group(case, selected_replica, cohort)
    physical_owner = _rank_owner(case, physical_rank, participants) if physical_rank is not None else None
    if physical_owner is not None and selected_replica is not None and physical_owner != selected_replica:
        raise ModelingError(f"target_physical_rank_outside_replica:{physical_rank}:{selected_replica}")
    explicit_requests = tuple(requests or ())
    logical_views = {replica: explicit_requests for replica in participants} if explicit_requests else implicit_analysis_views(
        case, phase, tokens, context, sequences, scope, draft_prepare=draft_prepare, participants=participants,
    )
    counts = {replica: len(group) for replica, group in logical_views.items()}
    pad_idle = padded_idle or graph_padded_idle(case, phase, counts)
    views, allgather_padded_cohort = synchronize_moe_allgather_cohort(
        case, phase, logical_views, pad_idle=pad_idle,
        default_context=context, prefix="analysis",
    )
    active_rows_by_replica = {
        replica: sum(v.q_len + v.draft_proposal_tokens
                     for v in logical_views[replica])
        for replica in participants
    }
    case = _media_case(case, tuple(v for group in logical_views.values() for v in group),
                       scope, media_tokens_per_sequence)
    global_views = (tuple(v for group in logical_views.values() for v in group)
                    if len(logical_views) > 1 else None)
    ep_routing_by_r = _ep_routing_geometry_by_replica(
        case, participants, logical_views, active_rows_by_replica,
        allgather_padded_cohort)
    force_eplb = scope == MODEL_SCOPE and phase == "decode" and not resource_fusion and _force_eplb_reuse(case)
    groups = (
        _replica_graph_groups(case, scope, counts, participants, views, routing_views,
                              query_position, ep_routing_by_r, active_rows_by_replica,
                              force_eplb=force_eplb)
        if physical_rank is None else tuple((replica,) for replica in participants)
    )
    model_programs: dict[int, ModelProgram] = {}
    cohort_topology = _build_topology(case)
    program_bindings: dict[int, tuple[tuple[RequestView, ...], tuple[RequestView, ...]]] = {}
    program_owners: dict[int, tuple[int, bool]] = {}
    program_sources: dict[int, int] = {}
    raw_graphs: dict[int, tuple[OpSpec, ...]] = {}
    for group in groups:
        owners = {replica: _ep_owner_for_replica(case, replica, cohort_topology) for replica in group} if len(group) > 1 else {}
        for r in group:
            if r in raw_graphs:
                continue
            program_sources[r] = r
            base_ops = raw_graphs[r] = _target_ops(case, views[r], scope, global_views=global_views,
                           resource_fusion=resource_fusion,
                           cohort_tokens=ep_routing_by_r[r][0],
                           phase=phase, replica=r,
                           active_rows=active_rows_by_replica[r],
                           source_rows_by_replica=ep_routing_by_r[r][1],
                           routing_global_tokens=ep_routing_by_r[r][2],
                           routing_views=_routing_views_for(routing_views, r),
                           cohort_views_by_replica=logical_views,
                            physical_rank=(physical_rank if r == physical_owner else
                                           _physical_rank_for(case, r, cohort_topology)),
                            explicit_physical_rank=(r == physical_owner),
                           query_position=query_position,
                           model_programs=model_programs,
                           layer_limit=layer_limit,
                           quant_plan=quant_plan,
                           stack_id=stack_id)
            peers = {replica: owners[replica] for replica in group if replica not in raw_graphs}
            if force_eplb and peers:
                peers = {replica: peers[replica] for replica in _force_eplb_peers(base_ops, owners[r], peers)}
            if scope == MODEL_SCOPE:
                rebound = rebind_analysis_requests_many(
                    base_ops, views[r], {peer: views[peer] for peer in peers if views[peer] != views[r]},
                )
                for peer, owner in peers.items():
                    raw_graphs[peer] = _rebind_ep_owner(rebound.get(peer, base_ops), owner,
                                                        force_eplb=force_eplb, model=True)
                    if peer in rebound:
                        program_bindings[peer] = (views[r], views[peer])
                    program_owners[peer] = (owner, force_eplb)
            else:
                for peer, owner in peers.items():
                    req_ids = tuple(v.request_id for v in views[peer])
                    raw_graphs[peer] = _rebind_ep_owner(
                        tuple(replace(op, requests=req_ids) if op.requests else op for op in base_ops), owner)
            program_sources.update(dict.fromkeys(peers, r))
    uniform_replicas = len(model_programs) == UNIFORM_COUNT_CARDINALITY if scope == MODEL_SCOPE else (
        len(groups) == UNIFORM_COUNT_CARDINALITY and len(participants) > UNIFORM_COUNT_CARDINALITY)
    from .sharding.local_tp import lower_local_projection_tp_cohort
    graphs = bind_cohort_traffic(case, {r: raw_graphs[r] for r in views})
    graphs = lower_local_projection_tp_cohort(
        graphs, model=case.model, runtime=case.runtime, machine=case.machine,
        policy=local_projection_policy(case.runtime))
    reuse_mode = str(case.runtime.homogeneous_graph_reuse)
    if len(graphs) > 1 and reuse_mode != "off" and not (uniform_replicas and reuse_mode == "auto"):
        # The same ordinary cohort producer proves and rebinds replicas; a
        # "require" declaration therefore fails before pricing an unproved
        # asymmetric cohort instead of silently running full duplicates.
        from .execution.cohort_reuse import prepare_cohort_graphs
        prepared = prepare_cohort_graphs(case, graphs, reuse=reuse_mode)
        graphs = {replica: tuple(prepared.graphs[replica])
                  for replica in graphs}
    return _finalize_target_graph_set(
        case, graphs, views, scope=scope, selection=selection,
        program_sources=program_sources, model_programs=model_programs, program_bindings=program_bindings,
        program_owners=program_owners, padded_tokens=padded_tokens, layout=layout,
    )


class _ModelGraphOptions(TypedDict, total=False):
    media_tokens_per_sequence: int | None
    resource_fusion: bool | None
    draft_prepare: bool
    apply_body_defaults: bool
    padded_idle: bool
    routing_views: _RoutingViews | None
    physical_rank: int | None
    query_position: int | None
    layer_limit: int | None
    requests: Sequence[RequestView]
    padded_tokens: int
    layout: str
    quant_plan: RuntimeQuantPlan | None
    stack_id: str


def model_graphs(value: Case | Mapping[str, JsonValue], *, phase: str, tokens: int,
                 context: int = 0, sequences: int | Sequence[int] = 1, scope: str = "model",
                 selected_replica: int | None = 0, cohort: Sequence[int] | None = None,
                 **options: Unpack[_ModelGraphOptions]) -> TargetGraphSet | ModelGraphSet:
    """Target graphs for a pure model declaration without a workload.

    The declaration supplies model/runtime/machine (or hardware); query
    geometry is explicit.  No RequestSpec, SLO, scheduler or fabricated
    workload is created.  Returns the existing named ``TargetGraphSet`` for
    body scope and the replica mapping for model scope.
    """
    return target_graphs(
        value, phase=phase, tokens=tokens, context=context, sequences=sequences,
        scope=scope, selected_replica=selected_replica, cohort=cohort,
        pure_model=True, **options)


if TYPE_CHECKING:
    class _ModelProgramOptions(_ProgramOptions, total=False):
        layer_limit: int | None


def model_program(value: Case | Mapping[str, JsonValue], *, phase: str, tokens: int,
                  context: int = 0, sequences: int | Sequence[int] = 1,
                  assembly: str = "model", selected_replica: int | None = 0,
                  cohort: Sequence[int] | None = None, apply_body_defaults: bool = False,
                  **options: Unpack[_ModelProgramOptions]) -> ModelProgram:
    """Assemble a pure-model forward through the existing ``Frontend.program``.

    This consumes explicit RequestView geometry and the selected runtime/model
    plan; it does not create a workload, service scheduler, or device state.
    The returned ``ModelProgram`` keeps typed ports, occurrence triggers,
    replay scope and named outputs for model/body consumers.
    """
    from mindie_agent.sim.prediction.frontend.driver import Frontend, attention_policy_from_fields
    from mindie_agent.sim.schema.workload import IterationPlan

    case = parse_model(value)
    _check_geometry(phase, tokens, 1, context, "model")
    case, _selection = effective_body_declaration(
        case, phase, tokens=tokens, scope="model", enabled=apply_body_defaults)
    participants = _selected_group(case, selected_replica, cohort)
    sequences = _group_sequences(sequences, participants, case.runtime.parallel)
    counts = cohort_sequence_counts(sequences, participants)
    selected = (int(selected_replica) if selected_replica is not None
                else participants[0])
    views_by_replica = {
        replica: tuple(
            analysis_view(
                case, f"model{replica}:{index}", tokens, context, assembly,
                phase, index=index, samples=True,
                **_analysis_prefix_fields(case, index, context),
            ) for index in range(counts[replica]))
        for replica in participants
    }
    plan = IterationPlan(views_by_replica[selected])
    global_views = (tuple(view for replica in participants
                          for view in views_by_replica[replica])
                    if len(participants) > 1 else None)
    if len(participants) > 1 and "cohort_views_by_replica" not in options:
        options["cohort_views_by_replica"] = views_by_replica
    layer_limit = options.pop("layer_limit", None)
    model, runtime = _slice_model_for_layer_limit(case.model, case.runtime, layer_limit)
    features = FeatureConfig.from_runtime(runtime, model,
                                           machine=case.machine)
    frontend = Frontend(
        attention_policy=attention_policy_from_fields(runtime.attention_policy),
        features=features)
    for name in ("global_views", "global_tokens", "replica"):
        if name in options:
            raise TypeError(f"Frontend.program() got multiple values for keyword argument '{name}'")
    frontend_options: _ProgramOptions = options
    frontend_options.update({
        "global_views": global_views, "replica": selected,
        "global_tokens": (sum(v.q_len + v.draft_proposal_tokens for v in global_views)
                          if global_views else None),
    })
    program = frontend.program(
        plan, model, runtime, case.machine, assembly=assembly, **frontend_options)
    return program

