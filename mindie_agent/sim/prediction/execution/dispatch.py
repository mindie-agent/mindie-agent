# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose scheduler cohorts and pipeline microbatches.

[Role] Share one dispatch path between colocated and disaggregated serving.
[Invariants] Idle EP participants reach the same collectives; PP microbatches
  share actual stage streams and resources. Every microbatch carries the
  original scheduled slot, request identity, state version and replica; a
  cached template is rebound to this round's actual work instead of a local
  list position.
[Timeouts & Locks] Bounded by the active batch, no I/O.
[Side-Effect Policy] Submits to the caller's execution engine.
"""
from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    Unpack,
    runtime_checkable,
)

from mindie_agent.core.memo_scope import ScopedMemo, memoized_operation
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.feature_plan import MicrobatchSchedulePolicy
from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..scheduler.progress import Progress, microbatch_policy

if TYPE_CHECKING:
    from ..frontend.driver import Frontend
    from ..frontend.iteration import LogicalIterationWork
    from ..implementation_selection import SelectionSummary
    from ..offload import StateAccess
    from ..offload.policy import OffloadPolicy
    from ..runtime.engine import Engine, Event
    from ..runtime.host_submission import ScheduledIteration
    from ..sharding.sequence_parallel import SequenceParallelPlan
    from .cohort_reuse import PreparedLogicalCohort


_StateBindingValue: TypeAlias = (
    "JsonValue | Event | None | Mapping[str, _StateBindingValue] | tuple[_StateBindingValue, ...]"
)
_StateAccessRow: TypeAlias = "StateAccess | Mapping[str, _StateBindingValue]"
_StateAccessRows: TypeAlias = "Iterable[_StateAccessRow] | Mapping[str, Iterable[_StateAccessRow] | None]"
_MemoryBindingInput: TypeAlias = "Mapping[str, _StateBindingValue] | Iterable[_StateBindingValue]"
_MemoryBindingRows: TypeAlias = dict[str, dict[str, _StateBindingValue]]
class _GroupOptions(TypedDict, total=False):
    external_inputs: Mapping[int, Mapping[str, Event]] | None
    emitted_tokens: Mapping[int, Mapping[str, int]] | None
    memory_bindings: _MemoryBindingInput | Mapping[int, _MemoryBindingInput] | None
    state_accesses: _StateAccessRows | Mapping[int, _StateAccessRows] | None


class _LoweringContext(TypedDict, total=False):
    global_views: tuple[RequestView, ...]
    global_tokens: int
    routing_global_tokens: int
    source_rows_by_replica: tuple[int, ...]
    routing_views: tuple[RequestView, ...]
    cohort_views_by_replica: dict[int, tuple[RequestView, ...]]
    replica: int


_LoweringValue: TypeAlias = "int | tuple[RequestView, ...] | tuple[int, ...] | dict[int, tuple[RequestView, ...]] | BatchBinding"


class _Lower(Protocol):
    def __call__(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware, /,
        **context: _LoweringValue,
    ) -> LogicalIterationWork: ...


class _Scheduler(Protocol):
    iteration: int
    by_id: dict[str, Progress]
    successors: dict[str, Progress]
    states: list[Progress]
    handoff_after_prefill: bool
    @property
    def eligible(self) -> Callable[[Progress], bool]: ...

    def next_runtime(self, plan: IterationPlan) -> Software: ...
    def emissions(self, plan: IterationPlan) -> dict[str, int]: ...


class _DeliveryPolicy(Protocol):
    enabled: bool
    client_delivery_ms: float | None
    client_tails: dict[str, Event]


class _Execution(Protocol):
    engine: Engine
    namespace: str
    lazy_frontier: bool
    _prev_add_topology: Sequence[LogicalOpNode] | None
    offload_policy: OffloadPolicy | None
    readiness_report: JsonValue
    @property
    def on_operator(self) -> Callable[[LogicalOpNode, int, str, Event, Event], None] | None: ...
    serving_io: _DeliveryPolicy

    @property
    def legacy_diagnostics(self) -> bool: ...

    def add_logical(
        self, work: LogicalIterationWork, replica: int, release_ms: float, /, *,
        emitted_tokens: Mapping[str, int], state_accesses: _StateAccessRows | None,
        memory_bindings: _MemoryBindingInput | None,
    ) -> ScheduledIteration: ...

    def add_group_logical(
        self, works: Mapping[int, LogicalIterationWork], release_ms: float, /, **options: Unpack[_GroupOptions],
    ) -> dict[int, ScheduledIteration]: ...

    def prepare_next(self, replica: int) -> None: ...


@runtime_checkable
class _LogicalExecution(Protocol):
    def add_logical(
        self, work: LogicalIterationWork, replica: int, release_ms: float, /, *,
        emitted_tokens: Mapping[str, int], state_accesses: _StateAccessRows | None,
        memory_bindings: _MemoryBindingInput | None,
    ) -> ScheduledIteration: ...

    def add_group_logical(
        self, works: Mapping[int, LogicalIterationWork], release_ms: float, /, **options: Unpack[_GroupOptions],
    ) -> dict[int, ScheduledIteration]: ...


class _SelectSP(Protocol):
    def __call__(
        self, runtime: Software, model: ModelSpec, views: tuple[RequestView, ...], /,
        *, tokens: int, global_tokens: int,
    ) -> SequenceParallelPlan | None: ...


class _BindingRecord(TypedDict):
    replica: int
    microbatch: int
    microbatches: int
    original_iteration: int
    plan_iteration: int
    slots: dict[str, int]
    state_versions: dict[str, _NullableVersion]


_NullableVersion = int | None
_Plan = IterationPlan | None
@dataclass(frozen=True, slots=True)
class _RequestSlot:
    request_id: str
    slot: int


@dataclass(frozen=True, slots=True)
class _RequestStateVersion:
    request_id: str
    version: _NullableVersion


@dataclass(frozen=True, slots=True)
class _BatchBindingFields:
    replica: int
    microbatch: int
    microbatches: int
    original_iteration: int
    plan_iteration: int
    request_slots: tuple[_RequestSlot, ...]
    request_versions: tuple[_RequestStateVersion, ...]


class BatchBinding(_BatchBindingFields):
    """One real PP/EP microbatch's original scheduler slots and versions."""

    __slots__ = ()

    def __init__(
        self, replica: int, microbatch: int, microbatches: int, original_iteration: int, plan_iteration: int,
        slots: tuple[tuple[str, int], ...] | None = None,
        state_versions: tuple[tuple[str, _NullableVersion], ...] | None = None, *,
        request_slots: tuple[_RequestSlot, ...] = (), request_versions: tuple[_RequestStateVersion, ...] = (),
    ) -> None:
        if slots is not None:
            request_slots = tuple(_RequestSlot(req_id, slot) for req_id, slot in slots)
        if state_versions is not None:
            request_versions = tuple(_RequestStateVersion(req_id, ver) for req_id, ver in state_versions)
        _BatchBindingFields.__init__(
            self, replica, microbatch, microbatches, original_iteration, plan_iteration, request_slots, request_versions)

    @property
    def slots(self) -> tuple[tuple[str, int], ...]:
        return tuple((row.request_id, row.slot) for row in self.request_slots)

    @property
    def state_versions(self) -> tuple[tuple[str, _NullableVersion], ...]:
        return tuple((row.request_id, row.version) for row in self.request_versions)

    def slot_of(self, request_id: str) -> int | None:
        key = str(request_id)
        return next((row.slot for row in self.request_slots if row.request_id == key), None)

    def version_of(self, request_id: str) -> int | None:
        key = str(request_id)
        return next((row.version for row in self.request_versions if row.request_id == key), None)

    def to_dict(self) -> _BindingRecord:
        return {
            "replica": self.replica, "microbatch": self.microbatch, "microbatches": self.microbatches,
            "original_iteration": self.original_iteration, "plan_iteration": self.plan_iteration,
            "slots": dict(self.slots), "state_versions": dict(self.state_versions),
        }


def cohorts(
    parallel: ParallelSpec, machine: Hardware | None = None, *,
    sharding: PerLinearShardingPolicy | None = None,
) -> list[tuple[int, ...]]:
    if machine is not None:
        from mindie_agent.sim.prediction.sharding.local_tp import (
            local_tp_replica_cohorts,
            local_tp_spans_dp,
        )
        if sharding is not None or local_tp_spans_dp(parallel) or (
            int(parallel.dp) > 1 and parallel.linear_sharding.placements
        ):
            from mindie_agent.sim.prediction.execution.rank_ledger import replica_cohorts
            return replica_cohorts(
                machine, parallel, list(local_tp_replica_cohorts(machine, parallel, policy=sharding)),
            )
    width = 1 if parallel.rank_table.present else parallel.ep_dp_width
    if bool(parallel.cp_spans_dp):
        combined = math.lcm(width, int(parallel.dcp_dp_width))
        if int(parallel.dp) % combined == 0:
            width = combined
    plan = parallel.linear_sharding
    projection_factors = (
        degree // parallel.tp for degree in plan.widths(include_logits=False)
        if degree > parallel.tp and degree % parallel.tp == 0
    )
    for factor in (plan.width("logits"), *projection_factors):
        combined = math.lcm(width, factor)
        if parallel.dp % combined == 0:
            width = combined
    from mindie_agent.sim.prediction.execution.rank_ledger import replica_cohorts
    groups = [tuple(range(first, first + width)) for first in range(0, parallel.dp, width)]
    return replica_cohorts(machine, parallel, groups)


_BindingKeyword = str | None
_CALLABLE_BINDING_CACHE: ScopedMemo[int, tuple[_Lower, _BindingKeyword]] = ScopedMemo()


NOT_IN_INVENTORY_REASON = "phase_scoped_default_not_in_serving_recipe_inventory"


def _is_kernel_mapping(value: JsonValue | None) -> TypeGuard[Mapping[str, JsonValue]]:
    return isinstance(value, Mapping)


def _kernel_fields(kernels: JsonObject, key: str) -> JsonObject:
    fields = kernels.get(key)
    if not fields:
        return {}
    if _is_kernel_mapping(fields):
        return dict(fields)
    if isinstance(fields, list):
        pairs: list[tuple[str, JsonValue]] = []
        for pair in fields:
            if not isinstance(pair, (list, tuple)):
                raise TypeError(f"kernel_declaration_pair_invalid:{key}")
            name, value = pair
            if not isinstance(name, str):
                raise TypeError(f"kernel_declaration_key_invalid:{key}")
            pairs.append((name, value))
        return dict(pairs)
    raise TypeError(f"kernel_declaration_not_mapping:{key}")


def _sequence_parallel_padding(runtime: Software) -> JsonValue | None:
    declaration = runtime.kernels.get("sequence_parallel", {})
    if not _is_kernel_mapping(declaration):
        raise AttributeError(f"'{type(declaration).__name__}' has no attribute 'get'")
    return declaration.get("padding")


def _serving_declaration(
    case: Case, base: Software, views: Sequence[RequestView],
) -> tuple[Software, ModelSpec, Hardware, SelectionSummary]:
    """Resolve this iteration's own effective implementation declaration.

    Serving dispatches one scheduled iteration at a time; a decode-only default
    must never be installed over a prefill iteration, so the selection is made
    from this call's actual phase, views and padded bucket and handed to the
    frontend that lowers it. The frontend then resolves every declared policy
    against this iteration's exact geometry and reports the decisions.
    """
    from mindie_agent.sim.prediction.body_defaults import effective_body_declaration
    from mindie_agent.sim.prediction.implementation_selection import (
        combine_summaries,
        records_summary,
    )
    views = tuple(views)
    phase = next((view.phase for view in views), "decode")
    tokens = max(1, sum(view.q_len for view in views))
    effective, selection = effective_body_declaration(
        case, phase, tokens=tokens, scope="body")
    # The run-wide recipe book is a static inventory. A phase-scoped default
    # that the inventory does not carry (a decode-only scalar caller) is not
    # installed for this iteration; it is reported instead of silently used.
    inventory = _kernel_fields(base.kernels, "lowerings")
    declared = _kernel_fields(case.runtime.kernels, "lowerings")
    allowed, dropped = {}, []
    for selector, value in _kernel_fields(effective.runtime.kernels, "lowerings").items():
        if selector in inventory or selector in declared:
            allowed[selector] = value
        else:
            dropped.append(selector)
    kernels = {**base.kernels, **effective.runtime.kernels, "lowerings": allowed}
    # Per-iteration state (draft tail) lives on the scheduled runtime; the
    # declaration only updates kernels and execution_overrides.
    runtime = replace(
        base,
        kernels=kernels,
        execution_overrides=effective.runtime.execution_overrides,
    )
    inventory_notes = records_summary(
        arch_family=str(effective.machine.arch_family), phase=phase,
        records=[
            {"family": selector, "reason": NOT_IN_INVENTORY_REASON}
            for selector in dropped
        ],
    )
    summary = combine_summaries([selection.get("operator_selection_summary"), inventory_notes])
    return runtime, effective.model, effective.machine, summary


def _combine_selection_records(
    declaration: SelectionSummary, records: tuple[Mapping[str, JsonValue], ...],
) -> SelectionSummary:
    from mindie_agent.sim.prediction.implementation_selection import (
        combine_summaries,
        records_summary,
    )

    return combine_summaries([declaration, records_summary(
        arch_family=str((declaration or {}).get("arch_family") or ""),
        phase=str((declaration or {}).get("phase") or ""), records=records)])


def _iteration_summary_logical(declaration: SelectionSummary, work: LogicalIterationWork) -> SelectionSummary:
    """Combine the resolved declaration with one SSA iteration's typed selections."""
    return _combine_selection_records(
        declaration, tuple(item.canonical_fields(canonical_json_value) for item in work.selections))


def _lower_with_binding(
    lower: _Lower | Frontend, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware,
    context: _LoweringContext, binding: BatchBinding, *, fast_step: bool = False,
) -> LogicalIterationWork:
    """Pass the microbatch binding only to a producer that declares it.

    A cached template owner asks for this keyword explicitly; an unrelated
    custom lower keeps its existing callable contract and is never called with
    an unexpected argument.
    """
    callable_bindings = _CALLABLE_BINDING_CACHE.table()
    from mindie_agent.sim.prediction.frontend.driver import Frontend
    if isinstance(lower, Frontend):
        return lower.lower_iteration_logical(
            plan, model, runtime, machine, **context,
            dispatch_binding=binding, dispatch_fast_step=fast_step)
    cache_id = id(lower)
    cached = callable_bindings.get(cache_id)
    if cached is not None and cached[0] is lower:
        keyword = cached[1]
    else:
        parameters: Iterable[inspect.Parameter]
        try:
            parameters = inspect.signature(lower).parameters.values()
        except (TypeError, ValueError):
            parameters = ()
        keyword = None
        variadic = False
        for parameter in parameters:
            if parameter.name in {"dispatch_binding", "batch_binding"}:
                keyword = parameter.name
                break
            if parameter.kind is parameter.VAR_KEYWORD:
                variadic = True
        if keyword is None and variadic:
            keyword = "dispatch_binding"
        if len(callable_bindings) >= 64:
            callable_bindings.clear()
        callable_bindings[cache_id] = (lower, keyword)
    if keyword is not None:
        return lower(plan, model, runtime, machine, **context, **{keyword: binding})
    return lower(plan, model, runtime, machine, **context)


_LAST_NO_REV_NODES: ScopedMemo[str, tuple[LogicalOpNode, ...]] = ScopedMemo()


def _rebind_work_logical(
    work: LogicalIterationWork, binding: BatchBinding, *, fast_step: bool = False,
) -> _StateAccessRows | None:
    """Bind typed physical accesses on pure-SSA ``LogicalIterationWork`` to scheduler versions."""
    if fast_step:
        return None
    from mindie_agent.sim.prediction.offload import StateAccess
    from mindie_agent.sim.prediction.offload.accesses import is_persistent_offload_access

    valid = tuple(view.request_id for view in work.plan.requests if not view.padding)
    rebound: dict[str, tuple[_StateAccessRow, ...]] = {}
    for node in work.nodes:
        accesses = node.execution.memory.memory_accesses
        if not accesses:
            continue
        req = valid[0] if len(valid) == 1 else next(
            (i for i in node.requests if i in valid), node.requests[0] if node.requests else "*")
        scope = "draft" if (node.capture.present and node.capture.value.producer_scope == "draft") else "target"
        rows: list[_StateAccessRow] = []
        for entry in accesses:
            for direction in (("read", "write") if entry.direction == "readwrite" else (entry.direction,)):
                acc = StateAccess(
                    occurrence=node.op_id, producer=node.op_id, request=req, stage=node.stage,
                    layer=node.layer_idx, direction=direction, position=entry.residency.value_or("local"),
                    output=entry.buffer, storage=entry.buffer, bytes=entry.bytes, scope=scope)
                ver = binding.version_of(acc.request)
                if is_persistent_offload_access(acc) and acc.state_version is None and ver is not None:
                    acc = replace(acc, state_version=ver)
                rows.append(acc)
        rebound[node.op_id] = tuple(rows)
    return rebound or None


def _partition_microbatches(
    requests: Sequence[RequestView], count: int, policy: MicrobatchSchedulePolicy,
) -> tuple[tuple[int, ...], ...]:
    if count == 1:
        return (tuple(range(len(requests))),)
    if policy.pp_partition_policy == "fifo":
        return tuple(tuple(range(len(requests) * index // count, len(requests) * (index + 1) // count))
                     for index in range(count))
    costs = tuple(max(1, view.q_len) for view in requests)
    bins: list[list[int]] = [[] for _ in range(count)]
    loads = [0] * count
    ratios = policy.pp_microbatch_token_ratios[:count]
    if len(ratios) != count or not any(ratios):
        ratios = (1.0,) * count
    if policy.pp_partition_policy == "chunk_split":
        target = sum(costs) / sum(ratios)
        index = 0
        for slot, cost in enumerate(costs):
            if bins[index] and index + 1 < count and loads[index] + cost > target * ratios[index]:
                index += 1
            bins[index].append(slot)
            loads[index] += cost
    else:
        def slot_order(slot: int) -> tuple[int, int]:
            return -costs[slot], slot

        def partition_order(index: int) -> tuple[bool, bool, float, int]:
            return (
                ratios[index] <= 0, bool(bins[index]),
                (loads[index] + costs[slot]) / ratios[index] if ratios[index] > 0 else math.inf,
                index,
            )

        for slot in sorted(range(len(requests)), key=slot_order):
            index = min(range(count), key=partition_order)
            bins[index].append(slot)
            loads[index] += costs[slot]
    return tuple(tuple(sorted(slots)) for slots in bins)


def _microbatch_plans(
    schedulers: Mapping[int, _Scheduler], plans: Mapping[int, _Plan], microbatch: int, count: int,
    bindings_out: list[_BindingRecord] | None, *, partitions: Mapping[int, tuple[tuple[int, ...], ...]],
) -> tuple[dict[int, IterationPlan], dict[int, BatchBinding]]:
    local: dict[int, IterationPlan] = {}
    batch_bindings: dict[int, BatchBinding] = {}
    for replica, plan in plans.items():
        if plan:
            indexes = partitions[replica][microbatch]
            requests = tuple(plan.requests[index] for index in indexes)
            slots = tuple((v.request_id, idx) for v, idx in zip(requests, indexes, strict=True))
            versions = tuple((v.request_id, (int(schedulers[replica].by_id[v.request_id].state_version)
                                             if v.request_id in schedulers[replica].by_id else None)) for v in requests)
            binding = BatchBinding(
                replica=replica, microbatch=microbatch, microbatches=count,
                original_iteration=int(plan.iteration), plan_iteration=int(plan.iteration) * count + microbatch,
                slots=slots, state_versions=versions)
            local[replica] = replace(plan, requests=requests, iteration=binding.plan_iteration)
        else:
            iter_no = int(schedulers[replica].iteration)
            binding = BatchBinding(replica=replica, microbatch=microbatch, microbatches=count,
                                   original_iteration=iter_no, plan_iteration=iter_no, slots=(), state_versions=())
            local[replica] = IterationPlan((), iteration=binding.plan_iteration)
        batch_bindings[replica] = binding
        if bindings_out is not None:
            bindings_out.append(binding.to_dict())
    return local, batch_bindings


def _sp_physical_rows(
    case: Case, schedulers: Mapping[int, _Scheduler], plans: Mapping[int, IterationPlan],
    logical_plans: Mapping[int, IterationPlan], replicas: Iterable[int], *, valid_global: int,
    sp_padding: JsonValue | None,
) -> tuple[int, ...] | None:
    """Resolve physical per-TP sequence-parallel rows for ``replicas``."""
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.prediction.sharding.sequence_parallel import select as select_sp

    select_plan: _SelectSP = select_sp
    physical_rows: list[int] = []
    for rep in replicas:
        expanded = tuple(replace(v, q_len=v.q_len + v.draft_proposal_tokens) for v in logical_plans[rep].requests)
        padded = sum(v.q_len for v in expanded)
        if sp_padding == "right_to_tp" and expanded:
            bucket, _ = GraphPolicy().select(expanded, case.runtime)
            padded = max(padded, int(bucket or 0))
        sp = select_plan(schedulers[rep].next_runtime(plans[rep]), case.model, expanded, tokens=padded, global_tokens=valid_global)
        if sp is not None:
            physical_rows.extend(sp.valid_per_tp)
    return tuple(physical_rows) if physical_rows else None


def _cohort_lowering_context(
    case: Case, schedulers: Mapping[int, _Scheduler], local: dict[int, IterationPlan], *, is_frontend: bool,
) -> tuple[dict[int, IterationPlan], _LoweringContext]:
    logical_local = dict(local)
    phase = next((v.phase for p in local.values() for v in p.requests), "decode")
    allgather_padded = None
    if is_frontend:
        from mindie_agent.sim.prediction.execution.cohort_traffic import (
            synchronize_moe_allgather_cohort,
        )
        from mindie_agent.sim.prediction.graph import graph_padded_idle

        pad_idle = graph_padded_idle(case, phase, {r: len(p.requests) for r, p in local.items()})
        context0 = next((v.context for p in logical_local.values() for v in p.requests), 0)
        synced_views, allgather_padded = synchronize_moe_allgather_cohort(
            case, phase, {r: p.requests for r, p in logical_local.items()},
            pad_idle=pad_idle, default_context=context0, prefix="serving")
        for r, reqs in synced_views.items():
            if reqs != local[r].requests:
                local[r] = replace(local[r], requests=reqs)
    global_views = tuple(v for p in local.values() for v in p.requests)
    context: _LoweringContext = ({"global_views": global_views, "global_tokens": (
        allgather_padded if allgather_padded is not None
        else sum(v.q_len + v.draft_proposal_tokens for v in global_views))} if len(local) > 1 else {})
    sp_padding = _sequence_parallel_padding(case.runtime)
    if len(local) > 1 and (case.runtime.routing.get("policy") == "balanced" or sp_padding == "right_to_tp"):
        from mindie_agent.sim.prediction.sharding.routing import cohort_padded_tokens
        context["global_tokens"] = cohort_padded_tokens((p.requests for p in local.values()), case.runtime)
    source_rows = tuple(sum(v.q_len + v.draft_proposal_tokens for v in logical_local[r].requests) for r in local)
    if is_frontend:
        valid_global = sum(source_rows)
        context["routing_global_tokens"] = valid_global
        if len(local) > 1 and "sequence_parallel" in case.runtime.kernels and not case.runtime.parallel.rank_table.present:
            sp_rows = _sp_physical_rows(case, schedulers, local, logical_local, local, valid_global=valid_global, sp_padding=sp_padding)
            if sp_rows is not None:
                source_rows = sp_rows
        context["source_rows_by_replica"] = source_rows
        context["routing_views"] = tuple(v for r in logical_local for v in logical_local[r].requests)
        context["cohort_views_by_replica"] = {r: p.requests for r, p in logical_local.items()}
    return logical_local, context


def _ep_scoped_context(
    case: Case, schedulers: Mapping[int, _Scheduler], local: Mapping[int, IterationPlan],
    logical_local: Mapping[int, IterationPlan], base_context: _LoweringContext, replica: int,
) -> _LoweringContext:
    """Scope EP routing totals to ``replica``'s physical EP group inside a wider cohort."""
    from mindie_agent.sim.prediction.execution.rank_ledger import ep_replica_group

    cohort_reps = tuple(local)
    ep_reps = ep_replica_group(case.runtime.parallel, case.machine, cohort_reps, replica)
    call_context = base_context.copy()
    if ep_reps == cohort_reps:
        return call_context
    if len(ep_reps) <= 1:
        call_context.pop("global_tokens", None)
        call_context.pop("routing_global_tokens", None)
        call_context["source_rows_by_replica"] = (sum(v.q_len + v.draft_proposal_tokens for v in logical_local[replica].requests),)
        return call_context
    ep_local, ep_logical = {r: local[r] for r in ep_reps}, {r: logical_local[r] for r in ep_reps}
    ep_source = tuple(sum(v.q_len + v.draft_proposal_tokens for v in ep_logical[r].requests) for r in ep_reps)
    valid_ep, sp_padding = sum(ep_source), _sequence_parallel_padding(case.runtime)
    if case.runtime.routing.get("policy") == "balanced" or sp_padding == "right_to_tp":
        from mindie_agent.sim.prediction.sharding.routing import cohort_padded_tokens
        ep_global = cohort_padded_tokens((p.requests for p in ep_local.values()), case.runtime)
    else:
        ep_global = sum(v.q_len + v.draft_proposal_tokens for p in ep_local.values() for v in p.requests)
    call_context["global_tokens"], call_context["routing_global_tokens"] = ep_global, valid_ep
    if "sequence_parallel" in case.runtime.kernels and not case.runtime.parallel.rank_table.present:
        sp_rows = _sp_physical_rows(case, schedulers, ep_local, ep_logical, ep_reps, valid_global=valid_ep, sp_padding=sp_padding)
        if sp_rows is not None:
            ep_source = sp_rows
    call_context["source_rows_by_replica"] = ep_source
    return call_context


def _sequence_has_reverse(items: tuple[LogicalOpNode, ...], prev: tuple[LogicalOpNode, ...]) -> bool:
    if len(prev) == len(items):
        return any(a is not b and a.sharding.reverse_of_collective.present for a, b in zip(items, prev, strict=True))
    return any(item.sharding.reverse_of_collective.present for item in items)


def _bind_reverse_collective_traffic_logical(
    case: Case, works: dict[int, LogicalIterationWork],
) -> dict[int, LogicalIterationWork]:
    """Bind forward/reverse peer traffic on pure-SSA ``LogicalIterationWork`` cohorts."""
    from mindie_agent.sim.prediction.execution.streams import mark_no_rev_collective_logical

    last_nodes = _LAST_NO_REV_NODES.table()
    prev: tuple[LogicalOpNode, ...] = ()
    if "nodes" in last_nodes:
        prev = last_nodes["nodes"]
    has_rev = False
    for work in works.values():
        if _sequence_has_reverse(work.nodes, prev):
            has_rev = True
        else:
            mark_no_rev_collective_logical(work.nodes)
            if work.nodes.__class__ is tuple:
                last_nodes["nodes"] = work.nodes
    if has_rev:
        from mindie_agent.sim.prediction.execution.cohort_traffic import bind_cohort_traffic_logical

        bound = bind_cohort_traffic_logical(case, {r: w.nodes for r, w in works.items()})
        return {r: replace(w, nodes=bound[r]) for r, w in works.items()}
    return works


def _complete_batch(
    execution: _Execution, schedulers: Mapping[int, _Scheduler], plans: Mapping[int, _Plan],
    steps: Mapping[int, list[ScheduledIteration]],
) -> dict[int, ScheduledIteration]:
    result: dict[int, ScheduledIteration] = {}
    for replica, items in steps.items():
        completion = execution.engine.submit(
            f"{execution.namespace}r{replica}:batch_complete", after=tuple(s.completion for s in items))
        plan = plans[replica]
        result[replica] = replace(
            items[0],
            iteration=int(plan.iteration) if plan is not None else items[0].iteration,
            completion=completion, operators=sum(s.operators for s in items),
            valid_tokens=sum(s.valid_tokens for s in items), padded_tokens=sum(s.padded_tokens for s in items),
            commits={req: ev for item in items for req, ev in item.commits.items()},
            declared_commits={req: ev for item in items for req, ev in item.declared_commits.items()},
            fallback_commits={req: ev for item in items for req, ev in item.fallback_commits.items()},
            host_results={req: ev for item in items for req, ev in item.host_results.items()},
            client_deliveries={req: ev for item in items for req, ev in item.client_deliveries.items()},
            host_submits=tuple(ev for item in items for ev in item.host_submits),
            implementation_selections=tuple(
                {**d, "microbatch": item.iteration} for item in items for d in item.implementation_selections),
            device_complete=execution.engine.submit(
                f"{execution.namespace}r{replica}:batch_device_complete",
                after=tuple(s.device_complete for s in items)),
        )
        advances = {v.request_id: int(v.draft_advanced_tokens or v.samples) for v in plan.requests} if plan else {}
        handoffs = ({v.request_id for v in plan.requests if v.samples}
                    if plan and schedulers[replica].handoff_after_prefill else set())
        if any(not st.done and schedulers[replica].eligible(st) and st.request.request_id not in handoffs
               and st.generated + (advances.get(st.request.request_id) or 0) < st.request.output_tokens
               for st in schedulers[replica].states):
            execution.prepare_next(replica)
    return result


@memoized_operation
def submit_batch(
    case: Case, schedulers: Mapping[int, _Scheduler], plans: Mapping[int, _Plan],
    execution: _Execution, lower: _Lower | Frontend, now: float, *,
    bindings_out: list[_BindingRecord] | None = None, selections_out: list[SelectionSummary] | None = None,
    admit_iteration: Callable[[Case, Mapping[int, IterationPlan]], None] | None = None,
) -> dict[int, ScheduledIteration]:
    from mindie_agent.sim.prediction.frontend.driver import Frontend
    policy = microbatch_policy(case.runtime)
    count = min(policy.pp_microbatches,
                max((len(plan.requests) for plan in plans.values() if plan),
                    default=1))
    count = max(1, int(count))
    partitions = {replica: _partition_microbatches(plan.requests, count, policy)
                  for replica, plan in plans.items() if plan}
    steps: dict[int, list[ScheduledIteration]] = {replica: [] for replica in plans}
    for microbatch in range(count):
        local, batch_bindings = _microbatch_plans(
            schedulers, plans, microbatch, count, bindings_out, partitions=partitions)
        if admit_iteration is not None:
            admit_iteration(case, local)
        is_frontend = isinstance(lower, Frontend)
        logical_local, context = _cohort_lowering_context(case, schedulers, local, is_frontend=is_frontend)
        state_accesses: dict[int, _StateAccessRows] = {}
        fast_step = (
            is_frontend and len(plans) == 1 and count == 1 and execution.lazy_frontier
            and execution._prev_add_topology is not None and execution.offload_policy is None
            and not execution.readiness_report and execution.on_operator is None and not execution.legacy_diagnostics
        )
        emitted = {r: schedulers[r].emissions(logical_local[r]) for r in local}
        logical_works: dict[int, LogicalIterationWork] = {}
        for replica, plan in local.items():
            binding = batch_bindings[replica]
            call_context = (
                _ep_scoped_context(case, schedulers, local, logical_local, context, replica)
                if (is_frontend and len(local) > 1) else context.copy()
            )
            model, machine, runtime = case.model, case.machine, schedulers[replica].next_runtime(plan)
            declaration = None
            if is_frontend:
                call_context["replica"] = replica
                runtime, model, machine, declaration = _serving_declaration(case, runtime, plan.requests)
            lwork = _lower_with_binding(
                lower, plan, model, runtime, machine, call_context, binding, fast_step=fast_step)
            accesses = _rebind_work_logical(lwork, binding, fast_step=fast_step)
            if selections_out is not None and declaration is not None:
                selections_out.append(_iteration_summary_logical(declaration, lwork))
            logical_works[replica] = lwork
            if accesses is not None:
                state_accesses[replica] = accesses
        reuse_mode = str(case.runtime.homogeneous_graph_reuse)
        group_opts: _GroupOptions = {
            "emitted_tokens": emitted, "state_accesses": state_accesses or None, "memory_bindings": None,
        }
        if is_frontend:
            logical_works = _bind_reverse_collective_traffic_logical(case, logical_works)
        if len(logical_works) > 1 and reuse_mode != "off":
            from mindie_agent.sim.prediction.execution.cohort_reuse import (
                prepare_cohort_graphs_logical,
            )

            prepared_l: PreparedLogicalCohort = prepare_cohort_graphs_logical(
                case, {r: w.nodes for r, w in logical_works.items()}, reuse=reuse_mode)
            logical_works = {r: replace(w, nodes=tuple(prepared_l.graphs[r])) for r, w in logical_works.items()}
        submitted = (
            execution.add_group_logical(logical_works, now, **group_opts) if len(plans) > 1
            else {r: execution.add_logical(
                w, r, now, emitted_tokens=emitted[r], state_accesses=state_accesses.get(r), memory_bindings=None)
                for r, w in logical_works.items()}
        )
        for replica, step in submitted.items():
            # A graph-padding lane is physical work, not a request identity.
            logical_ids = {v.request_id for v in logical_local[replica].requests if not v.padding}
            step = replace(
                step,
                commits={k: e for k, e in step.commits.items() if k in logical_ids},
                declared_commits={k: e for k, e in step.declared_commits.items() if k in logical_ids},
                fallback_commits={k: e for k, e in step.fallback_commits.items() if k in logical_ids},
                host_results={k: e for k, e in step.host_results.items() if k in logical_ids},
                client_deliveries={k: e for k, e in step.client_deliveries.items() if k in logical_ids},
            )
            steps[replica].append(step)
            record_deliveries(execution, schedulers[replica], step, emitted[replica])
    return _complete_batch(execution, schedulers, plans, steps)


def record_deliveries(
    execution: _Execution, scheduler: _Scheduler, step: ScheduledIteration, emitted: Mapping[str, int],
) -> None:
    """Observe real event callbacks without retaining a token history."""
    policy = execution.serving_io
    for boundary, events in (("host_result", step.host_results),
                             ("client_delivery", step.client_deliveries)):
        for request, event in events.items():
            state = scheduler.by_id[request]
            count = emitted[request]

            def record(
                done: Event, state: Progress = state, count: int = count,
                boundary: str = boundary, event: Event = event,
            ) -> None:
                timeline = state.host_result if boundary == "host_result" else state.client_delivery
                time = done.time
                if time is None:
                    raise TypeError("delivery_completion_missing_time")
                timeline.record(count, time)
                if boundary == "client_delivery" and policy.client_tails.get(state.request.request_id) is event:
                    del policy.client_tails[state.request.request_id]
                release_boundary = "client_delivery" if policy.client_delivery_ms is not None else "host_result"
                successor = scheduler.successors.get(state.request.request_id)
                if (policy.enabled and boundary == release_boundary and successor is not None
                        and timeline.tokens >= state.request.output_tokens):
                    successor.release_ms = max(successor.request.arrival_ms,
                                               time + successor.request.gap_ms)

            execution.engine.submit(event.name + ":record:" + request, after=(event,), on_complete=record)
