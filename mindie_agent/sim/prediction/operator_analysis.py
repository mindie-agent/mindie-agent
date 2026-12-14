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

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, TypedDict, TypeGuard, Unpack

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Case, RequestMediaTokensEntry, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import normalize_json_object, wire_mapping
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.workload import RequestView

from . import graph as _gr
from . import graph_analysis as _ga
from . import implementation_selection as _impl
from .body_defaults import (
    BodySelection,
    LogicalTargetGraphSet,
    LogicalTargetOperators,
    consume_target_declaration,
    effective_body_declaration,
)
from .execution import cohort_reuse as _cr
from .execution import cohort_traffic as _ct
from .execution.operator_replay import _replay_scope as _replay_scope
from .execution.operator_replay import cohort_operator_costs as cohort_operator_costs
from .execution.operator_replay import operator_costs_logical as _operator_costs_logical
from .execution.operator_replay import requires_collective_cohort as requires_collective_cohort
from .execution.rank_ledger import selected_lane
from .frontend.features import FeatureConfig, mark_analytical_runtime
from .fusion_regions import lookup_or, node_capture
from .program.physical_key import physical_id as physical_id
from .program.physical_key import physical_signature as physical_signature
from .sharding import local_tp as _ltp
from .structure import parse_case, parse_model

if TYPE_CHECKING:
    from mindie_agent.sim.compose.runtime import _CaseRecord
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
    from mindie_agent.sim.schema.subgraphs import PortSet

    from .collectives.topology import Topology
    from .evaluation import EvaluationContext, ExecutionProgramSelection
    from .execution.operator_replay import _OperatorCostReport
    from .frontend.diffusion_builders import DenoiserPlan, _DenoisingCost, _DenoisingStageSummary
    from .frontend.iteration import LogicalModelProgram, _ProgramOptions
    from .program.binding import Recipe
    from .program.primitives import PrimitiveStore

MODEL_SCOPE = "model"
_SOURCE_FORCE_EPLB = "source_force_eplb_masked_integer_counts"
_BALANCED_EXPERT_COUNTS = "forced_balanced_integer_counts"
_ReplicaViews = Mapping[int, tuple[RequestView, ...]]
_RoutingViews = Sequence[RequestView] | Mapping[int, Sequence[RequestView]]
_ProgramBindings = Mapping[int, tuple[tuple[RequestView, ...], tuple[RequestView, ...]]]
_ProgramOwners = Mapping[int, tuple[int, bool]]
_RoutingGeometry = tuple[int | None, tuple[int, ...], int | None]


class _PrefixFields(TypedDict, total=False):
    prefix_tokens: int
    prefix_cache_key: str


def _analysis_prefix_fields(case: Case, index: int, context: int) -> _PrefixFields:
    if not case.workload.requests:
        return {}
    spec = case.workload.requests[index % len(case.workload.requests)]
    declared, key = max(0, min(int(context), int(spec.prefix_tokens or 0))), str(spec.prefix_cache_key or "")
    return {"prefix_tokens": declared, "prefix_cache_key": key} if (declared or key) else {}


def _selected_group(
    case: Case, selected_replica: int | None = None, cohort: Sequence[int] | None = None,
) -> tuple[int, ...]:
    from mindie_agent.sim.prediction.execution.dispatch import cohorts

    groups = [tuple(g) for g in cohorts(case.runtime.parallel, case.machine, sharding=_ltp.local_projection_policy(case.runtime))]
    if cohort is not None:
        selected = tuple(int(v) for v in cohort)
        if selected not in groups:
            raise ValueError("target_graphs_cohort_is_not_a_declared_participant_group")
        return selected
    if selected_replica is not None:
        replica = int(selected_replica)
        if (group := next((g for g in groups if replica in g), None)) is None:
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
            _ga.analysis_view(case, f"analysis{replica}:{i}", tokens, context, scope, phase,
                              index=i, draft_prepare=draft_prepare, **_analysis_prefix_fields(case, i, context))
            for i in range(count)
        )
        for replica, count in counts.items()
    }


def _count_vector(sequences: int | Sequence[int]) -> TypeGuard[Sequence[int]]:
    return isinstance(sequences, (list, tuple))


def _group_sequences(sequences: int | Sequence[int], group: Sequence[int], parallel: ParallelSpec) -> int | tuple[int, ...]:
    if type(sequences) is int:
        return sequences
    if not _count_vector(sequences):
        raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")
    values = tuple(sequences)
    if len(values) == len(group):
        return values
    if len(values) == parallel.dp:
        return tuple(values[r] for r in group)
    raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")


class _LazyPrograms(Mapping[int, "LogicalModelProgram"]):
    """Replica programs rebuilt on first access, never during lowering."""

    def __init__(self, seeds: Mapping[int, LogicalModelProgram], bindings: _ProgramBindings | None = None,
                 owners: _ProgramOwners | None = None) -> None:
        self._seeds: dict[int, LogicalModelProgram] = dict(seeds)
        self._bindings = dict(bindings or {})
        self._owners = dict(owners or {})
        self._cache: dict[int, LogicalModelProgram] = {}
        self._rebinders: dict[tuple[int, tuple[str, ...]], _ga.AnalysisRequestRebinder] = {}

    def __getitem__(self, replica: int) -> LogicalModelProgram:
        key = int(replica)
        if key in self._cache:
            return self._cache[key]
        program = self._seeds[key]
        if (binding := self._bindings.get(key)) is not None:
            source_views, target_views = binding
            source_ids = tuple(v.request_id for v in source_views)
            identity = id(program), source_ids
            rebinder = self._rebinders.get(identity)
            if rebinder is None:
                rebinder = self._rebinders[identity] = _ga.AnalysisRequestRebinder(program, source_ids)
            rebound = rebinder.bind(target_views)
            if not isinstance(rebound, type(program)):
                raise ModelingError("replica_program_rebind_invalid")
            program = rebound
        if key in self._owners:
            owner, force = self._owners[key]
            nodes = _rebind_ep_owner_logical(program.work.nodes, owner, force_eplb=force, model=True)
            program = replace(program, work=replace(program.work, nodes=nodes))
        self._cache[key] = program
        return program

    def __iter__(self) -> Iterator[int]:
        return iter(self._seeds)

    def __len__(self) -> int:
        return len(self._seeds)


class LogicalModelGraphSet(LogicalTargetGraphSet):
    """Pure-SSA replica graph mapping from Frontend.program_logical occurrences."""

    def __init__(
        self, values: Mapping[int, tuple[LogicalOpNode, ...]], *,
        programs: Mapping[int, LogicalModelProgram], bindings: _ProgramBindings | None = None,
        owners: _ProgramOwners | None = None, kernels: JsonObject, selection: BodySelection,
    ) -> None:
        self.programs: _LazyPrograms = _LazyPrograms(programs, bindings, owners)
        self._attached: dict[int, LogicalModelProgram] = {}
        super().__init__(values, kernels=kernels, selection=selection, scope=MODEL_SCOPE)

    @property
    def ports(self) -> dict[int, PortSet]:
        return {replica: self.program(replica).ports for replica in self}

    def program(self, replica: int = 0) -> LogicalModelProgram:
        key = int(replica)
        if key not in self._attached:
            from .frontend import ports as _ports

            prog, nodes = self.programs[key], tuple(self[key])
            self._attached[key] = replace(
                prog, work=replace(prog.work, nodes=nodes), ports=_ports.ports_for_nodes_logical(nodes),
                triggers=_ports._program_triggers_logical(nodes),
                semantic_regions=_ports.reattach_semantic_regions_logical(prog.semantic_regions, nodes),
            )
        return self._attached[key]


class _CohortTokenDefault(Enum):
    FROM_GLOBAL_VIEWS = "from_global_views"


_UNSET = _CohortTokenDefault.FROM_GLOBAL_VIEWS


class _TargetOpOptions(TypedDict, total=False):
    context: int
    sequences: int | Sequence[int]
    media_tokens_per_sequence: int | None
    draft_prepare: bool
    apply_body_defaults: bool
    routing_views: _RoutingViews | None
    physical_rank: int | None
    query_position: int | None
    selected_replica: int | None
    cohort: Sequence[int] | None
    pure_model: bool
    layer_limit: int | None


def target_operators(
    case: Case | Mapping[str, JsonValue], *, phase: str, tokens: int,
    scope: str = "body", resource_fusion: bool = True, **options: Unpack[_TargetOpOptions],
) -> tuple[LogicalOpNode, ...]:
    graphs = target_graphs_logical(case, phase=phase, tokens=tokens, scope=scope, resource_fusion=resource_fusion, **options)
    sel_r = options.get("selected_replica")
    nodes = tuple(node for node in graphs[next(iter(graphs)) if sel_r is None else sel_r] if node.semantic_kind != "barrier")
    return LogicalTargetOperators(nodes, kernels=graphs.effective_kernels, selection=graphs.default_selection, scope=scope)


class LogicalDenoiserGraphs(LogicalTargetGraphSet):
    """Pure-SSA replica DAGs for one diffusion denoiser evaluation."""

    def __init__(
        self, case: Case, plan: DenoiserPlan, graphs: Mapping[int, tuple[LogicalOpNode, ...]],
        request_views: Mapping[int, tuple[RequestView, ...]], scope: str,
    ) -> None:
        super().__init__(graphs, kernels=case.runtime.kernels, selection={"profile": "diffusion_denoiser"}, scope=scope)
        self.plan, self.request_views = plan, dict(request_views)

    def cost_summary(self, case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], duration_ms: float) -> _DenoisingCost:
        from mindie_agent.sim.catalog.cache import request_cache_breakdown

        plan = self.plan
        stages: tuple[_DenoisingStageSummary, ...] = tuple({
            "weight_set": s.weight_set, "start_step": s.start_step, "stop_step": s.stop_step, "computed_steps": s.computed_steps,
        } for s in plan.stages)
        kv = request_cache_breakdown(
            case.model, case.runtime.parallel, plan.image_tokens + plan.text_tokens, runtime=Slot.of(case.runtime), phase="denoise_step",
        )["total_bytes"]
        weights_by_rank: dict[int, int | float] = {}
        for r, items in graphs.items():
            total: int | float = 0
            for n in items:
                if n.semantic_kind == "gemm":
                    if not n.quant.packed_weight_bytes.present:
                        raise ModelingError(f"dit_packed_weight_bytes_invalid:{n.op_id}")
                    total += n.quant.packed_weight_bytes.value
            weights_by_rank[r] = total
        return {
            "infer_steps": plan.infer_steps, "computed_steps": plan.computed_steps, "denoise_stages": stages,
            "cfg_branches": plan.cfg_branches, "cfg_parallel": plan.cfg_degree,
            "dit_forward_ms": duration_ms * len(plan.computed_steps), "kv_bytes": kv,
            "matrix_weight_bytes_per_rank": weights_by_rank,
        }


def _dit_graphs(
    case: Case, phase: str, tokens: int, sequences: int | Sequence[int], context: int, scope: str,
    replica: int | None, cohort: Sequence[int] | None, rank: int | None, layer_limit: int | None,
    requests: Sequence[RequestView] = (),
) -> LogicalTargetGraphSet:
    from .frontend.diffusion_builders import DenoiserPlan, lower_denoiser_logical

    if phase != "denoise_step" or context:
        raise ModelingError(f"diffusion_requires_denoise_step_without_context:{phase}:{context}")
    _gr._check_positive_geometry(tokens, 1, context, scope)
    par = case.runtime.parallel
    replicas = (replica,) if replica is not None else (tuple(cohort) if cohort is not None else tuple(range(par.dp)))
    if not replicas or any(r not in range(par.dp) for r in replicas):
        raise ModelingError("dit_replica_outside_declared_placement")
    owner = _rank_owner(case, rank, replicas) if rank is not None else None
    counts = cohort_sequence_counts(_group_sequences(sequences, replicas, par), replicas)
    if any(v.phase != phase or v.q_len != tokens or v.context or v.draft_proposal_tokens or v.padding for v in requests):
        raise ModelingError("dit_requests_require_equal_latent_geometry_without_history")
    views = {
        r: tuple(requests) if requests else tuple(
            RequestView.create(f"video{r}:{i}", tokens, 0, False, phase, draft_verify=False, draft_prepare=False)
            for i in range(count)
        ) for r, count in counts.items() if count
    }
    plan = DenoiserPlan.from_case(case, tokens)
    cap = _gr.GraphPolicy()
    has_cap = cap.boundary(case.runtime) is not None
    lowered: dict[int, tuple[LogicalOpNode, ...]] = {}
    for r, reqs in views.items():
        nodes = lower_denoiser_logical(case, plan, reqs, r, rank if r == owner else None, layer_limit, scope)
        if has_cap:
            bucket, mode = cap.select(reqs, case.runtime)
            nodes = cap.apply(nodes, mode, case.runtime, pool_key=f"{phase}:{bucket}", invocation_id=f"replica{r}:{reqs[0].request_id}", phase=phase)
        lowered[r] = nodes
    return LogicalDenoiserGraphs(case, plan, lowered, views, scope)


def cohort_sequence_counts(sequences: int | Sequence[int], participants: Sequence[int]) -> dict[int, int]:
    """Scalar means each DP replica; a list declares the complete EP cohort."""
    if type(sequences) is int and sequences > 0:
        return {replica: sequences for replica in participants}
    if (not _count_vector(sequences) or len(sequences) != len(participants)
            or any(type(v) is not int or v < 0 for v in sequences) or not any(sequences)):
        raise ValueError("cohort_sequences_require_positive_scalar_or_complete_nonnegative_counts")
    return dict(zip(participants, sequences, strict=True))


def _check_draft_preparation(case: Case, phase: str, scope: str, enabled: bool) -> None:
    if not enabled:
        return
    from mindie_agent.sim.catalog.draft import optional_draft_spec

    if phase != "prefill" or scope != "model":
        raise ValueError("draft_preparation_requires_prefill_model_scope")
    mode = case.runtime.speculative_input.draft_mode
    if not mode or mode == "none":
        raise ValueError("draft_preparation_requires_declared_runtime_draft_mode")
    optional_draft_spec(case.model, mode)


def _slice_model_for_layer_limit(model: ModelSpec, runtime: Software, layer_limit: int | None) -> tuple[ModelSpec, Software]:
    """Apply ``layer_limit`` consistently to ``model`` and PP stage mapping."""
    if layer_limit is None:
        return model, runtime
    total = len(model.layer_plans) or int(model.layers)
    limit = min(total, max(1, int(layer_limit)))
    if limit >= total:
        return model, runtime
    sliced_model = replace(model, layers=limit, layer_plans=LayerSequence.from_layers(model.layer_plans[:limit]))
    pp = int(runtime.parallel.pp or 1)
    if not (runtime.pp_layer_partition.value_or(()) or pp > 1):
        return sliced_model, runtime
    base = runtime.pp_layer_partition.value_or(()) or tuple(total // pp + int(i < total % pp) for i in range(pp))
    remaining, sliced_counts = limit, list[int]()
    for count in base:
        take = min(int(count), remaining)
        sliced_counts.append(take)
        remaining -= take
    return sliced_model, replace(runtime, pp_layer_partition=Slot.of(tuple(sliced_counts)))


def normalize_moe_route_for_lowering(case: Case) -> Case:
    """Return ``case`` unchanged; typed ``resolved_moe_comm`` leaves undeclared MC2 unset."""
    return case


def _strip_service_tail_logical(nodes: tuple[LogicalOpNode, ...], replay_scope: str) -> tuple[LogicalOpNode, ...]:
    """Exclude sampling/token_commit in pure SSA while rewiring data/control dependencies."""
    result: list[LogicalOpNode] = []
    aliases: dict[str, tuple[str, ...]] = {}
    scope_val = Slot.of(op_enums.parse_graph_replay_scope(replay_scope))
    for n in nodes:
        d_deps = tuple(dict.fromkeys((p for d in n.data_deps for p in lookup_or(aliases, d, (d,))), False))
        c_deps = tuple(dict.fromkeys((p for d in n.control_deps for p in lookup_or(aliases, d, (d,))), False))
        if n.semantic_kind in {"sampling", "token_commit"}:
            aliases[n.op_id] = tuple(dict.fromkeys((*d_deps, *c_deps), False))
            continue
        rebound = replace(n, data_deps=d_deps, control_deps=c_deps) if (d_deps != n.data_deps or c_deps != n.control_deps) else n
        if n.op_id == "iteration_input":
            rebound = replace(rebound, capture=Slot.of(replace(node_capture(rebound), graph_replay_scope=scope_val)))
        result.append(rebound)
    return tuple(result)


def _target_ops_logical(
    case: Case, views: tuple[RequestView, ...], scope: str, *,
    global_views: tuple[RequestView, ...] | None = None, resource_fusion: bool = True,
    cohort_tokens: int | _CohortTokenDefault | None = _UNSET, phase: str = "", replica: int = 0,
    active_rows: int | None = None, source_rows_by_replica: Sequence[int] | None = None,
    routing_global_tokens: int | None = None, routing_views: Sequence[RequestView] | None = None,
    cohort_views_by_replica: _ReplicaViews | None = None, physical_rank: int | None = None,
    explicit_physical_rank: bool = False, query_position: int | None = None,
    model_programs: dict[int, LogicalModelProgram] | None = None, layer_limit: int | None = None,
    quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> tuple[LogicalOpNode, ...]:
    """Lower one replica into lossless pure SSA ``LogicalOpNode``s."""
    from mindie_agent.sim.prediction.frontend.driver import Frontend, attention_policy_from_fields
    from mindie_agent.sim.schema.workload import IterationPlan

    features = FeatureConfig.from_runtime(case.runtime, case.model, machine=case.machine)
    frontend = Frontend(attention_policy=attention_policy_from_fields(case.runtime.attention_policy), features=features)
    global_tokens = (
        (sum(v.q_len + v.draft_proposal_tokens for v in global_views) if global_views is not None else None)
        if cohort_tokens is _UNSET else cohort_tokens
    )
    rt_views = tuple(routing_views) if routing_views is not None else None
    if scope == "model":
        model, runtime = _slice_model_for_layer_limit(case.model, case.runtime, layer_limit)
        prog_opts: _ProgramOptions = {
            "global_tokens": global_tokens, "global_views": global_views, "resource_fusion": resource_fusion,
            "replica": replica, "source_rows_by_replica": source_rows_by_replica,
            "routing_global_tokens": routing_global_tokens, "routing_views": rt_views,
            "cohort_views_by_replica": cohort_views_by_replica, "physical_rank": physical_rank,
            "explicit_physical_rank": explicit_physical_rank, "query_position": query_position,
            "quant_plan": quant_plan, "stack_id": stack_id,
        }
        mprog = frontend.program_logical(IterationPlan(views), model, runtime, case.machine, assembly="model", **prog_opts)
        if model_programs is not None:
            model_programs[replica] = mprog
        return _strip_service_tail_logical(mprog.work.nodes, mprog.work.replay_scope)
    expanded = tuple(replace(v, q_len=v.q_len + v.draft_proposal_tokens) for v in views)
    bucket, replay_scope = frontend.graph.select(expanded, case.runtime) if expanded else (None, "none")
    padded = max(sum(v.q_len for v in expanded), bucket if bucket is not None else 0)
    runtime, raw_sel = _impl.resolve(case.runtime, expanded, padded_tokens=padded, replay_scope=replay_scope, global_views=global_views)
    runtime = mark_analytical_runtime(runtime, (
        {"selector": str(r.get("selector")), "coverage": "analytical_semantic_work"}
        for r in raw_sel if r.get("coverage") == "analytical_semantic_work"
    ))
    case = replace(case, runtime=runtime)
    lane = selected_lane(case.runtime.parallel, case.machine, replica, physical_rank)
    local, local_tokens, _ = frontend.partition_views(expanded, case.runtime, padded, model=case.model, lane=lane)
    pcp_views = global_views if global_views is not None else expanded
    body_global = (
        frontend.pcp_cohort_tokens(expanded, local, local_tokens, case.runtime, global_tokens=global_tokens, global_views=global_views)
        if case.runtime.parallel.pcp > 1 and any(v.phase == "prefill" for v in pcp_views) else global_tokens
    )
    logical_rows = sum(v.logical_q_len for v in expanded) if active_rows is None else int(active_rows)
    mode, selections = expanded[0].phase if expanded else phase, tuple(raw_sel)
    body_nodes, _ = frontend.body_logical(
        case.model, case.runtime, local, ready="analysis_input", tokens=local_tokens, mode=mode,
        global_tokens=body_global, replica=replica, source_rows_by_replica=source_rows_by_replica,
        routing_global_tokens=routing_global_tokens, routing_views=rt_views,
        cohort_views_by_replica=cohort_views_by_replica, physical_rank=physical_rank,
        explicit_physical_rank=explicit_physical_rank, query_position=query_position,
        machine=case.machine, layer_limit=layer_limit,
    )
    lreg = _impl._LogicalLoweringRegion.create(
        tuple(_gr.annotate_geometry(body_nodes, active_rows=logical_rows, physical_rows=padded)),
        case.runtime, case.model.activation_dtype, local_tokens, selections=selections,
    )
    lowered_l, _ = _impl._lower_regions_logical(
        [lreg], replay_scope=replay_scope, runtime=case.runtime, resource_fusion=resource_fusion,
    )
    annotated_l = _gr.annotate_geometry(lowered_l, active_rows=logical_rows, physical_rows=padded)
    scope_slot = Slot.of(op_enums.parse_graph_replay_scope(replay_scope))
    return tuple(replace(n, capture=Slot.of(replace(node_capture(n), graph_replay_scope=scope_slot))) for n in annotated_l)


def _media_case(case: Case, views: Sequence[RequestView], scope: str, media_tokens: int | None) -> Case:
    if scope != "model" or not any(v.phase == "prefill" for v in views):
        if media_tokens:
            raise ValueError("media_analysis_requires_prefill_model_scope")
        return case
    if media_tokens is None:
        if any(entry.tokens for entry in case.runtime.media_engram.request_media_tokens):
            raise ValueError("analysis_requires_explicit_media_tokens_per_sequence:0_excludes_tower")
        return case
    if not isinstance(media_tokens, int) or media_tokens < 0:
        raise ValueError("analysis_media_tokens_must_be_nonnegative_integer")
    rt = case.runtime
    entries = tuple(RequestMediaTokensEntry(request_id=v.request_id, tokens=media_tokens) for v in views)
    new_media = replace(rt.media_engram, request_media_tokens=entries)
    return replace(case, runtime=replace(rt, media_engram=new_media))


def _rebind_ep_contracts(
    sharding: OpShardingContract, execution: OpExecutionContract, owner: int, owner_slot: Slot[int],
) -> tuple[OpShardingContract, OpExecutionContract]:
    if sharding.ep_rank.present and sharding.ep_rank.value != owner:
        sharding = replace(sharding, ep_rank=owner_slot)
    moe, lowering = execution.moe, execution.lowering
    if moe.routing_price_owner.present and moe.routing_price_owner.value != owner:
        moe = replace(moe, routing_price_owner=owner_slot)
    ledger = moe.assignment_ledger
    if ledger.present and ledger.value.basis == _SOURCE_FORCE_EPLB:
        rows = ledger.value.rank_expert_rows[owner]
        if rows != ledger.value.local_expert_rows:
            moe = replace(moe, assignment_ledger=Slot.of(replace(ledger.value, local_expert_rows=rows)))
            lowering = replace(lowering, matrix_group_rows=rows)
    if moe is not execution.moe or lowering is not execution.lowering:
        execution = replace(execution, moe=moe, lowering=lowering)
    return sharding, execution


def _rebind_ep_owner(
    ops: Sequence[LogicalOpNode], owner: int, *, force_eplb: bool = False, model: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Bind the destination EP bank and preserve ordered source assignment ledger."""
    owner_slot = Slot.of(owner)
    out: list[LogicalOpNode] = []
    for op in ops:
        if model and not force_eplb and op.role == "draft":
            out.append(op)
            continue
        sh, ex = _rebind_ep_contracts(op.sharding, op.execution, owner, owner_slot)
        out.append(replace(op, sharding=sh, execution=ex) if (sh is not op.sharding or ex is not op.execution) else op)
    return tuple(out)


_rebind_ep_owner_logical = _rebind_ep_owner


def _force_eplb_reuse(case: Case) -> bool:
    rt = case.runtime
    native = rt.kernels.get("native_moe_protocol")
    return (
        rt.kernels.get("force_eplb_source") == {"kind": "ascend_dp_ep", "global_bs": 0}
        and isinstance(native, Mapping) and native.get("kind") == "arch22_v2_caller"
        and rt.routing == {"policy": "balanced"} and rt.parallel.pp == 1 and rt.parallel.ep_spans_dp
        and not rt.kernels.get("sequence_parallel") and not rt.kernels.get("moe_token_partition")
    )


def _force_eplb_peers_logical(nodes: tuple[LogicalOpNode, ...], source: int, peers: Mapping[int, int]) -> tuple[int, ...]:
    """Admit peers with equal local work and retain their actual expert order in pure SSA."""
    ledgers = set()
    for node in nodes:
        moe, ledger = node.execution.moe, node.execution.moe.assignment_ledger
        if not ledger.present:
            continue
        asgn = ledger.value
        if asgn.basis == _BALANCED_EXPERT_COUNTS and node.role == "draft":
            if any(rows != asgn.local_expert_rows for rows in asgn.rank_expert_rows):
                return ()
            continue
        if (asgn.basis != _SOURCE_FORCE_EPLB or node.semantic_kind != "grouped_gemm"
                or node.sharding.ep_rank.value_or(-1) != source or moe.routing_realization.present
                or node.execution.lowering.matrix_group_rows != asgn.local_expert_rows
                or asgn.local_expert_rows != asgn.rank_expert_rows[source]):
            return ()
        ledgers.add(asgn)
    return tuple(
        replica for replica, owner in peers.items()
        if ledgers and all(
            lg.valid_token_rank_counts[owner] == lg.valid_token_rank_counts[source]
            and lg.rank_assignment_rows[owner] == lg.rank_assignment_rows[source]
            and lg.peer_assignment_rows[owner][owner] == lg.peer_assignment_rows[source][source]
            and sum(row > 0 for row in lg.rank_expert_rows[owner]) == lg.matrix_groups
            for lg in ledgers
        )
    )


def _build_topology(case: Case) -> Topology:
    from .collectives.topology import Topology

    case.machine.validate_placement(case.runtime.parallel)
    return Topology(case.machine, case.runtime.parallel)


def _physical_rank_for(case: Case, replica: int, topology: Topology | None = None) -> int:
    active = _build_topology(case) if topology is None else topology
    ranks = active.ranks(replica, _ga.FIRST_PARTICIPANT) if replica >= 0 else ()
    if not ranks:
        raise ModelingError(f"analysis_stage_rank_missing:replica={replica}:stage={_ga.FIRST_PARTICIPANT}")
    return ranks[_ga.FIRST_PARTICIPANT]


def _rank_owner(case: Case, rank: int, replicas: Sequence[int]) -> int:
    topology = _build_topology(case)
    for replica in replicas:
        if any(rank in topology.ranks(replica, s) for s in range(case.runtime.parallel.pp)):
            return replica
    raise ModelingError(f"target_physical_rank_outside_cohort:{rank}")


def _routing_views_for(value: _RoutingViews | None, replica: int) -> Sequence[RequestView] | None:
    return value.get(replica) if isinstance(value, Mapping) else value


def _cohort_routing_geometry(
    case: Case, participants: Sequence[int], logical_views: _ReplicaViews,
    global_views: Sequence[RequestView] | None, active_rows_by_replica: Mapping[int, int],
    allgather_padded_cohort: int | None,
) -> _RoutingGeometry:
    padded_cohort = allgather_padded_cohort
    sp = case.runtime.kernels.get("sequence_parallel")
    sp_padding = sp.get("padding") if isinstance(sp, dict) else None
    if len(logical_views) > 1 and (case.runtime.routing.get("policy") == "balanced" or sp_padding == "right_to_tp"):
        from .sharding.routing import cohort_padded_tokens
        padded_cohort = cohort_padded_tokens(logical_views.values(), case.runtime)
    source_rows = tuple(active_rows_by_replica[p] for p in participants)
    routing_global = padded_cohort if padded_cohort is not None else (sum(active_rows_by_replica.values()) if global_views is not None else None)
    if (len(participants) > _ga.UNIFORM_COUNT_CARDINALITY and "sequence_parallel" in case.runtime.kernels
            and not case.runtime.parallel.rank_table.present):
        from .sharding.sequence_parallel import select as select_sp

        total_global = padded_cohort if padded_cohort is not None else sum(active_rows_by_replica.values())
        physical_rows: list[int] = []
        for replica in participants:
            expanded = tuple(replace(v, q_len=v.q_len + v.draft_proposal_tokens) for v in logical_views[replica])
            rows = active_rows_by_replica[replica]
            padded = (
                max(rows, int(_gr.GraphPolicy().select(expanded, case.runtime)[0] or _ga.FIRST_PARTICIPANT))
                if (sp_padding == "right_to_tp" and expanded) else rows
            )
            if (plan := select_sp(case.runtime, case.model, expanded, tokens=padded, global_tokens=total_global)) is not None:
                physical_rows.extend(plan.valid_per_tp)
        if physical_rows:
            source_rows = tuple(physical_rows)
    return padded_cohort, source_rows, routing_global


def _can_reuse_replica_graph(
    case: Case, scope: str, counts: Mapping[int, int], routing_views: _RoutingViews | None,
    query_position: int | None, *, force_eplb: bool,
) -> bool:
    rt, par = case.runtime, case.runtime.parallel
    raw_real = rt.routing.get("realizations")
    realizations = raw_real if isinstance(raw_real, (list, tuple)) else ()
    explicit_keys = ("requests", "request_views", "expert_placement", "source_owners", "source_owner", "query_position")
    explicit = any(isinstance(item, Mapping) and any(k in item for k in explicit_keys) for item in realizations)
    return (
        case.machine.homogeneous and not par.rank_table.present and not par.cp_spans_dp
        and (force_eplb or not rt.kernels.get("force_eplb_source")) and not isinstance(routing_views, Mapping)
        and (len(set(counts.values())) <= _ga.UNIFORM_COUNT_CARDINALITY if scope != "model" else (
            (force_eplb or not rt.routing) and par.pcp == 1 and not _ltp.local_tp_spans_dp(par)
            and routing_views is None and query_position is None
            and all(layer.num_experts % par.ep == 0 for layer in case.model.layer_plans)
        ))
        and (force_eplb or rt.routing.get("policy") != "balanced") and int(par.redundant_experts_per_rank or 0) <= 0
        and "expert_slot_map" not in rt.routing
        and (int(case.model.num_experts) <= 0 or int(par.ep or 1) <= 0 or int(case.model.num_experts) % max(1, int(par.ep)) == 0)
        and (int(par.ep or 1) <= _ga.UNIFORM_COUNT_CARDINALITY or len(set(case.model.expert_routing or ())) <= _ga.UNIFORM_COUNT_CARDINALITY)
        and not explicit and not any(isinstance(item, Mapping) and "replica" in item for item in realizations)
    )


def _replica_graph_groups(
    case: Case, scope: str, counts: Mapping[int, int], participants: tuple[int, ...],
    views: Mapping[int, tuple[RequestView, ...]], routing_views: _RoutingViews | None,
    query_position: int | None, ep_geometry: Mapping[int, _RoutingGeometry],
    active_rows: Mapping[int, int], *, force_eplb: bool,
) -> tuple[tuple[int, ...], ...]:
    if len(participants) <= _ga.UNIFORM_COUNT_CARDINALITY or not _can_reuse_replica_graph(
        case, scope, counts, routing_views, query_position, force_eplb=force_eplb,
    ):
        return tuple((r,) for r in participants)
    if scope != MODEL_SCOPE:
        return (participants,)
    groups: dict[tuple[tuple[RequestView, ...], _RoutingGeometry, int, int], list[int]] = {}
    for replica in participants:
        geom = tuple(replace(v, request_id="") for v in views[replica])
        ep_group = replica // case.runtime.parallel.ep_dp_width if force_eplb else 0
        groups.setdefault((geom, ep_geometry[replica], active_rows[replica], ep_group), []).append(replica)
    return tuple(tuple(g) for g in groups.values())


def _ep_owner_for_replica(case: Case, replica: int, topology: Topology | None = None) -> int:
    active = _build_topology(case) if topology is None else topology
    rank = _physical_rank_for(case, replica, active)
    matches = tuple(g for g in active.groups("ep", replica, _ga.FIRST_PARTICIPANT) if rank in g)
    if len(matches) != 1:
        raise ModelingError(f"analysis_ep_group_membership:replica={replica}:stage={_ga.FIRST_PARTICIPANT}:rank={rank}")
    return matches[0].index(rank)


def _ep_routing_geometry_by_replica(
    case: Case, participants: tuple[int, ...], logical_views: _ReplicaViews,
    active_rows: Mapping[int, int], allgather_padded: int | None,
) -> dict[int, _RoutingGeometry]:
    from .execution.rank_ledger import ep_replica_group

    cache: dict[tuple[int, ...], _RoutingGeometry] = {}
    by_replica: dict[int, _RoutingGeometry] = {}
    for replica in participants:
        ep_reps = ep_replica_group(case.runtime.parallel, case.machine, participants, replica)
        if ep_reps not in cache:
            ep_logical = {d: logical_views[d] for d in ep_reps}
            ep_active = {d: active_rows[d] for d in ep_reps}
            ep_global = tuple(v for d in ep_reps for v in ep_logical[d]) if len(ep_reps) > 1 else None
            ep_ag = (
                allgather_padded if ep_reps == participants
                else (len(ep_reps) * max(ep_active.values(), default=0) if (allgather_padded is not None and len(ep_reps) > 1) else None)
            )
            padded_ep, source_rows, routing_tokens = _cohort_routing_geometry(case, ep_reps, ep_logical, ep_global, ep_active, ep_ag)
            cohort_toks = padded_ep if padded_ep is not None else (sum(ep_active.values()) if len(ep_reps) > 1 else None)
            cache[ep_reps] = (cohort_toks, source_rows, routing_tokens)
        by_replica[replica] = cache[ep_reps]
    return by_replica


def _resolve_target_phase(case: Case, phase: str, stack_id: str) -> tuple[Case, RuntimeQuantPlan | None, str]:
    from mindie_agent.sim.compose.runtime import (
        resolve_case_contracts,
        sync_case_lowerings_from_plan,
    )

    if not case.runtime.spine_contract.present:
        raise ModelingError("single_spine_invalid")
    receipt = case.runtime.spine_contract.value
    if not receipt.has_contract_inputs:
        raise ModelingError("single_spine_contract_inputs_missing")
    role = case.runtime.stack_context.deployment_role or receipt.eff_role
    if not stack_id and phase == receipt.eff_phase and role == receipt.eff_role:
        if not receipt.stack_id:
            raise ModelingError("single_spine_stack_id_invalid")
        return case, None, receipt.stack_id
    _, quant, lowering = resolve_case_contracts(case, phase=phase, stack_id=stack_id, publish_scenario=False)
    declaration: _CaseRecord = {"runtime": case.runtime.to_dict()}
    sync_case_lowerings_from_plan(declaration, lowering)
    scoped = {"mla_prolog", "native_fusion"}
    orig = wire_mapping(lookup_or(case.runtime.kernels, "lowerings", {}), "runtime_lowerings_invalid")
    res_kernels = wire_mapping(lookup_or(normalize_json_object(declaration["runtime"]), "kernels", {}), "runtime_kernels_invalid")
    res = wire_mapping(lookup_or(res_kernels, "lowerings", {}), "runtime_lowerings_invalid")
    merged = {**{k: v for k, v in orig.items() if k not in scoped}, **{k: v for k, v in res.items() if k in scoped}}
    return replace(case, runtime=replace(case.runtime, kernels={**case.runtime.kernels, "lowerings": merged})), quant, lowering.stack_id


def _lower_cohort_loop(
    parsed: Case, scope: str, views: _ReplicaViews, groups: tuple[tuple[int, ...], ...], topo: Topology,
    physical_rank: int | None, phys_owner: int | None, force_eplb: bool,
    lower_one: Callable[[int, int, bool], tuple[LogicalOpNode, ...]],
    eplb_peers: Callable[[tuple[LogicalOpNode, ...], int, Mapping[int, int]], tuple[int, ...]],
) -> tuple[dict[int, tuple[LogicalOpNode, ...]], dict[int, int], _ProgramBindings, _ProgramOwners]:
    raw: dict[int, tuple[LogicalOpNode, ...]] = {}
    sources: dict[int, int] = {}
    bindings: dict[int, tuple[tuple[RequestView, ...], tuple[RequestView, ...]]] = {}
    owners_map: dict[int, tuple[int, bool]] = {}
    for group in groups:
        owners = {r: _ep_owner_for_replica(parsed, r, topo) for r in group} if len(group) > 1 else {}
        for r in group:
            if r in raw:
                continue
            sources[r] = r
            phys_r = (
                physical_rank if physical_rank is not None and r == phys_owner
                else _physical_rank_for(parsed, r, topo)
            )
            base = raw[r] = lower_one(r, phys_r, r == phys_owner)
            peers = {rep: owners[rep] for rep in group if rep not in raw}
            if force_eplb and peers:
                peers = {rep: peers[rep] for rep in eplb_peers(base, owners[r], peers)}
            if scope == MODEL_SCOPE:
                rebound = _ga.rebind_analysis_requests_many(base, views[r], {p: views[p] for p in peers if views[p] != views[r]})
                for peer, owner in peers.items():
                    raw[peer] = _rebind_ep_owner(lookup_or(rebound, peer, base), owner, force_eplb=force_eplb, model=True)
                    if peer in rebound:
                        bindings[peer] = (views[r], views[peer])
                    owners_map[peer] = (owner, force_eplb)
            else:
                for peer, owner in peers.items():
                    req_ids = tuple(v.request_id for v in views[peer])
                    raw[peer] = _rebind_ep_owner(tuple(replace(op, requests=req_ids) if op.requests else op for op in base), owner)
            sources.update(dict.fromkeys(peers, r))
    return {r: raw[r] for r in views}, sources, bindings, owners_map


def target_graphs_logical(
    case: Case | Mapping[str, JsonValue], *, phase: str, tokens: int, scope: str = "model",
    resource_fusion: bool | None = None, context: int = 0, sequences: int | Sequence[int] = 1,
    media_tokens_per_sequence: int | None = None, draft_prepare: bool = False, apply_body_defaults: bool = True,
    padded_idle: bool = False, routing_views: _RoutingViews | None = None, physical_rank: int | None = None,
    query_position: int | None = None, selected_replica: int | None = None, cohort: Sequence[int] | None = None,
    pure_model: bool = False, layer_limit: int | None = None, requests: Sequence[RequestView] = (),
    padded_tokens: int = 0, layout: str = "", quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> LogicalTargetGraphSet | LogicalModelGraphSet:
    """Pure-SSA DP cohort graphs; scalar sequences repeat, lists declare every replica."""
    parsed = parse_model(case) if pure_model else parse_case(case)
    if not parsed.runtime.stack_context.hardware_sku and parsed.machine.sku:
        ctx = parsed.runtime.stack_context
        parsed = replace(
            parsed,
            runtime=replace(
                parsed.runtime,
                stack_context=replace(
                    ctx, hardware_sku=parsed.machine.sku, target_arch=ctx.target_arch or parsed.machine.arch_family,
                ),
            ),
        )
    fusion = (
        parsed.runtime.execution_overrides.resource_fusion.value_or(True)
        if resource_fusion is None else resource_fusion
    )
    if quant_plan is None and parsed.runtime.spine_contract.present:
        parsed, quant_plan, stack_id = _resolve_target_phase(parsed, phase, stack_id)
    if parsed.model.lowering_hints.dit_config.present:
        return _dit_graphs(
            parsed, phase, tokens, sequences, context, scope, selected_replica, cohort,
            physical_rank, layer_limit, requests,
        )
    _gr._check_geometry(phase, tokens, 1, context, scope)
    parsed, selection = effective_body_declaration(parsed, phase, tokens=tokens, scope=scope, enabled=apply_body_defaults)
    _check_draft_preparation(parsed, phase, scope, draft_prepare)
    if physical_rank is not None and selected_replica is None and cohort is None:
        selected_replica = _rank_owner(parsed, physical_rank, range(parsed.runtime.parallel.dp))
    participants = _selected_group(parsed, selected_replica, cohort)
    phys_owner = _rank_owner(parsed, physical_rank, participants) if physical_rank is not None else None
    if phys_owner is not None and selected_replica is not None and phys_owner != selected_replica:
        raise ModelingError(f"target_physical_rank_outside_replica:{physical_rank}:{selected_replica}")
    explicit = tuple(requests or ())
    logical_views = {r: explicit for r in participants} if explicit else implicit_analysis_views(
        parsed, phase, tokens, context, sequences, scope, draft_prepare=draft_prepare, participants=participants,
    )
    counts = {r: len(g) for r, g in logical_views.items()}
    views, allgather_padded = _ct.synchronize_moe_allgather_cohort(
        parsed, phase, logical_views, pad_idle=padded_idle or _gr.graph_padded_idle(parsed, phase, counts),
        default_context=context, prefix="analysis",
    )
    active_rows = {r: sum(v.q_len + v.draft_proposal_tokens for v in logical_views[r]) for r in participants}
    all_views = tuple(v for g in logical_views.values() for v in g)
    parsed = _media_case(parsed, all_views, scope, media_tokens_per_sequence)
    global_views = all_views if len(logical_views) > 1 else None
    ep_by_r = _ep_routing_geometry_by_replica(parsed, participants, logical_views, active_rows, allgather_padded)
    force_eplb = scope == MODEL_SCOPE and phase == "decode" and not fusion and _force_eplb_reuse(parsed)
    groups = (
        _replica_graph_groups(
            parsed, scope, counts, participants, views, routing_views, query_position,
            ep_by_r, active_rows, force_eplb=force_eplb,
        )
        if physical_rank is None else tuple((r,) for r in participants)
    )
    topo, reuse, policy = _build_topology(parsed), str(parsed.runtime.homogeneous_graph_reuse), _ltp.local_projection_policy(parsed.runtime)
    uniform_body = len(groups) == _ga.UNIFORM_COUNT_CARDINALITY and len(participants) > _ga.UNIFORM_COUNT_CARDINALITY
    lprogs: dict[int, LogicalModelProgram] = {}

    def _lower_l(r: int, phys_r: int, explicit_phys: bool) -> tuple[LogicalOpNode, ...]:
        return _target_ops_logical(
            parsed, views[r], scope, global_views=global_views, resource_fusion=fusion, cohort_tokens=ep_by_r[r][0],
            phase=phase, replica=r, active_rows=active_rows[r], source_rows_by_replica=ep_by_r[r][1],
            routing_global_tokens=ep_by_r[r][2], routing_views=_routing_views_for(routing_views, r),
            cohort_views_by_replica=logical_views, physical_rank=phys_r, explicit_physical_rank=explicit_phys,
            query_position=query_position, model_programs=lprogs, layer_limit=layer_limit,
            quant_plan=quant_plan, stack_id=stack_id,
        )

    raw_l, srcs, binds, owns = _lower_cohort_loop(
        parsed, scope, views, groups, topo, physical_rank, phys_owner, force_eplb, _lower_l, _force_eplb_peers_logical,
    )
    bound_l = _ct.bind_cohort_traffic_logical(parsed, raw_l)
    graphs_l = _ltp.lower_local_projection_tp_cohort_logical(
        bound_l, model=parsed.model, runtime=parsed.runtime, machine=parsed.machine, policy=policy,
    )
    uniform_l = len(lprogs) == _ga.UNIFORM_COUNT_CARDINALITY if scope == MODEL_SCOPE else uniform_body
    if len(graphs_l) > 1 and reuse != "off" and not (uniform_l and reuse == "auto"):
        graphs_l = dict(_cr.prepare_cohort_graphs_logical(parsed, graphs_l, reuse=reuse).graphs)
    out: LogicalTargetGraphSet | LogicalModelGraphSet = (
        LogicalTargetGraphSet(graphs_l, kernels=parsed.runtime.kernels, selection=selection, scope=scope)
        if scope == "body" else LogicalModelGraphSet(
            graphs_l, programs={r: lprogs[srcs[r]] for r in graphs_l},
            bindings=binds, owners=owns, kernels=parsed.runtime.kernels, selection=selection,
        )
    )
    out.request_views, out.padded_tokens, out.sequence_layout = dict(views), int(padded_tokens or 0), str(layout or "")
    return out


target_graphs = target_graphs_logical


def operator_costs(
    case: Case | Mapping[str, JsonValue],
    ops: Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, replay_scope: str | None = None,
    input_ready_ms: float = 0, replica: int = 0, evaluation: EvaluationContext | None = None,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    _compute_warm: bool = False, target_replicas: Sequence[int] | None = None,
    explicit_group_ranks: Sequence[int] | None = None,
) -> _OperatorCostReport:
    """Price isolated operators or replica cohorts via pure-SSA ``operator_costs_logical``."""
    parsed = consume_target_declaration(parse_case(case), ops) if isinstance(ops, (LogicalTargetGraphSet, LogicalTargetOperators)) else case
    return _operator_costs_logical(
        parsed, ops, recipes=recipes, primitives=primitives, replay_scope=replay_scope,
        input_ready_ms=input_ready_ms, replica=replica, evaluation=evaluation, stream_plans=stream_plans,
        _compute_warm=_compute_warm, target_replicas=target_replicas, explicit_group_ranks=explicit_group_ranks,
    )
