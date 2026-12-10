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
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeGuard, Unpack

from mindie_agent.core.memo_scope import ScopedMemo, memoized_operation
from mindie_agent.sim.ir.feature_plan import MicrobatchSchedulePolicy
from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import (
    IterationWork,
    OpSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..scheduler.progress import Progress, microbatch_policy

if TYPE_CHECKING:
    from ..frontend.driver import Frontend
    from ..implementation_selection import SelectionSummary
    from ..offload import StateAccess
    from ..offload.policy import OffloadPolicy
    from ..runtime.engine import Engine, Event
    from ..runtime.host_submission import ScheduledIteration
    from ..sharding.sequence_parallel import SequenceParallelPlan
    from .cohort_reuse import PreparedCohort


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
    ) -> IterationWork: ...


class _Scheduler(Protocol):
    iteration: int
    by_id: dict[str, Progress]
    successors: dict[str, Progress]
    states: list[Progress]
    handoff_after_prefill: bool
    eligible: Callable[[Progress], bool]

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
    _prev_add_topology: Sequence[OpSpec] | None
    offload_policy: OffloadPolicy | None
    readiness_report: JsonValue
    on_operator: Callable[[OpSpec, int, str, Event, Event], None] | None
    serving_io: _DeliveryPolicy

    @property
    def legacy_diagnostics(self) -> bool: ...

    def add(
        self, work: IterationWork, replica: int, release_ms: float, /, *,
        emitted_tokens: Mapping[str, int], state_accesses: _StateAccessRows | None,
        memory_bindings: _MemoryBindingInput | None,
    ) -> ScheduledIteration: ...

    def add_group(
        self, works: Mapping[int, IterationWork], release_ms: float, /, **options: Unpack[_GroupOptions],
    ) -> dict[int, ScheduledIteration]: ...

    def prepare_next(self, replica: int) -> None: ...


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
        self,
        replica: int,
        microbatch: int,
        microbatches: int,
        original_iteration: int,
        plan_iteration: int,
        slots: tuple[tuple[str, int], ...] | None = None,
        state_versions: tuple[tuple[str, _NullableVersion], ...] | None = None,
        *,
        request_slots: tuple[_RequestSlot, ...] = (),
        request_versions: tuple[_RequestStateVersion, ...] = (),
    ) -> None:
        if slots is not None:
            request_slots = tuple(_RequestSlot(request_id, slot) for request_id, slot in slots)
        if state_versions is not None:
            request_versions = tuple(_RequestStateVersion(request_id, version) for request_id, version in state_versions)
        _BatchBindingFields.__init__(
            self, replica, microbatch, microbatches, original_iteration, plan_iteration, request_slots,
            request_versions,
        )

    @property
    def slots(self) -> tuple[tuple[str, int], ...]:
        return tuple((row.request_id, row.slot) for row in self.request_slots)

    @property
    def state_versions(self) -> tuple[tuple[str, _NullableVersion], ...]:
        return tuple((row.request_id, row.version) for row in self.request_versions)

    def slot_of(self, request_id: str) -> int | None:
        slots = dict(self.slots)
        return slots.get(str(request_id))

    def version_of(self, request_id: str) -> int | None:
        versions = dict(self.state_versions)
        return versions.get(str(request_id))

    def to_dict(self) -> _BindingRecord:
        return {
            "replica": self.replica,
            "microbatch": self.microbatch,
            "microbatches": self.microbatches,
            "original_iteration": self.original_iteration,
            "plan_iteration": self.plan_iteration,
            "slots": {request: slot for request, slot in self.slots},
            "state_versions": {
                request: version for request, version in self.state_versions},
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
    # declaration only adds keys and overrides its own.
    runtime_fields = {key: value for fields in (base, effective.runtime) for key, value in fields.metadata}
    runtime = replace(base, kernels=kernels, metadata=tuple(runtime_fields.items()))
    inventory_notes = records_summary(
        arch_family=str(effective.machine.arch_family), phase=phase,
        records=[
            {"family": selector, "reason": NOT_IN_INVENTORY_REASON}
            for selector in dropped
        ],
    )
    summary = combine_summaries([selection.get("operator_selection_summary"), inventory_notes])
    return runtime, effective.model, effective.machine, summary


def _iteration_summary(declaration: SelectionSummary, work: IterationWork) -> SelectionSummary:
    """Combine the resolved declaration with this call's actual selections."""
    from mindie_agent.sim.prediction.implementation_selection import (
        combine_summaries,
        records_summary,
    )
    records = tuple(work.implementation_selections or ())
    arch = str((declaration or {}).get("arch_family") or "")
    phase = str((declaration or {}).get("phase") or "")
    return combine_summaries([
        declaration,
        records_summary(arch_family=arch, phase=phase, records=records),
    ])


def _lower_with_binding(
    lower: _Lower | Frontend, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware,
    context: _LoweringContext, binding: BatchBinding, *, fast_step: bool = False,
) -> IterationWork:
    """Pass the microbatch binding only to a producer that declares it.

    A cached template owner asks for this keyword explicitly; an unrelated
    custom lower keeps its existing callable contract and is never called with
    an unexpected argument.
    """
    callable_bindings = _CALLABLE_BINDING_CACHE.table()
    from mindie_agent.sim.prediction.frontend.driver import Frontend
    if isinstance(lower, Frontend):
        return lower(plan, model, runtime, machine, **context,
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


_LAST_NO_REV_OPS: ScopedMemo[str, tuple[OpSpec, ...]] = ScopedMemo()


def _rebind_work(
    work: IterationWork, binding: BatchBinding, *, fast_step: bool = False,
) -> _StateAccessRows | None:
    """Bind typed physical accesses to the current scheduler state version."""
    if fast_step:
        return None

    from mindie_agent.sim.prediction.offload.accesses import (
        _declared_memory_accesses,
        is_persistent_offload_access,
    )

    rebound: dict[str, tuple[_StateAccessRow, ...]] = {}
    for op in work.ops:
        if not op.execution.memory.memory_accesses:
            continue
        rows: list[_StateAccessRow] = []
        for access in _declared_memory_accesses(work, op):
            version = binding.version_of(access.request)
            if is_persistent_offload_access(access) and access.state_version is None and version is not None:
                access = replace(access, state_version=version)
            rows.append(access)
        rebound[op.op_id] = tuple(rows)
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
    local = {}
    batch_bindings = {}
    for replica, plan in plans.items():
        if plan:
            indexes = partitions[replica][microbatch]
            requests = tuple(plan.requests[index] for index in indexes)
            slots = tuple(
                (view.request_id, index)
                for view, index in zip(requests, indexes, strict=True))
            versions = tuple(
                (view.request_id,
                 (int(schedulers[replica].by_id[view.request_id].state_version)
                  if view.request_id in schedulers[replica].by_id else None))
                for view in requests)
            binding = BatchBinding(
                replica=replica,
                microbatch=microbatch,
                microbatches=count,
                original_iteration=int(plan.iteration),
                plan_iteration=(int(plan.iteration) * count + microbatch),
                slots=slots,
                state_versions=versions,
            )
            local[replica] = replace(
                plan, requests=requests,
                iteration=binding.plan_iteration)
        else:
            binding = BatchBinding(
                replica=replica, microbatch=microbatch,
                microbatches=count,
                original_iteration=int(schedulers[replica].iteration),
                plan_iteration=int(schedulers[replica].iteration),
                slots=(), state_versions=())
            local[replica] = IterationPlan(
                (), iteration=binding.plan_iteration)
        batch_bindings[replica] = binding
        if bindings_out is not None:
            bindings_out.append(binding.to_dict())
    return local, batch_bindings


def _cohort_lowering_context(
    case: Case, schedulers: Mapping[int, _Scheduler], local: dict[int, IterationPlan], *, is_frontend: bool,
) -> tuple[dict[int, IterationPlan], _LoweringContext]:
    logical_local = dict(local)
    phase = next((view.phase for plan in local.values()
                  for view in plan.requests), "decode")
    allgather_padded = None
    if is_frontend:
        from mindie_agent.sim.prediction.execution.cohort_traffic import (
            synchronize_moe_allgather_cohort,
        )
        from mindie_agent.sim.prediction.graph import graph_padded_idle
        counts = {replica: len(plan.requests)
                  for replica, plan in local.items()}
        pad_idle = graph_padded_idle(case, phase, counts)
        context0 = next(
            (view.context for plan in logical_local.values()
             for view in plan.requests), 0)
        synced_views, allgather_padded = synchronize_moe_allgather_cohort(
            case, phase,
            {r: plan.requests for r, plan in logical_local.items()},
            pad_idle=pad_idle, default_context=context0, prefix="serving",
        )
        for replica, reqs in synced_views.items():
            if reqs != local[replica].requests:
                local[replica] = replace(local[replica], requests=reqs)
    global_views = tuple(view for plan in local.values() for view in plan.requests)
    context: _LoweringContext = ({"global_views": global_views, "global_tokens": (
        allgather_padded if allgather_padded is not None
        else sum(view.q_len + view.draft_proposal_tokens for view in global_views)
    )} if len(local) > 1 else {})
    sp_padding = _sequence_parallel_padding(case.runtime)
    if len(local) > 1 and (case.runtime.routing.get("policy") == "balanced"
                           or sp_padding == "right_to_tp"):
        from mindie_agent.sim.prediction.sharding.routing import cohort_padded_tokens
        context["global_tokens"] = cohort_padded_tokens(
            (plan.requests for plan in local.values()), case.runtime)
    # The built-in frontend owns physical shard selection. Custom lowerers
    # keep their existing callable contract and their own placement policy.
    source_rows_by_replica = tuple(
        sum(view.q_len + view.draft_proposal_tokens
            for view in logical_local[replica].requests)
        for replica in local)
    if is_frontend:
        # Physical graph padding and the valid routed workload are separate
        # declarations: the former shapes the graph, the latter owns the
        # routing/F3 projection.
        valid_global = sum(source_rows_by_replica)
        context["routing_global_tokens"] = valid_global
        if (len(local) > 1 and "sequence_parallel" in case.runtime.kernels
                and not case.runtime.parallel.rank_table.present):
            from mindie_agent.sim.prediction.graph import GraphPolicy
            from mindie_agent.sim.prediction.sharding.sequence_parallel import select as select_sp
            select_plan: _SelectSP = select_sp
            physical_rows: list[int] = []
            for replica, plan in local.items():
                # Serving consumes the same proposal-expanded views and
                # capture bucket the target graph lowers.  Passing the
                # unexpanded request rows would keep only one of every
                # (1 + draft) speculative row in the SP plan.
                expanded = tuple(
                    replace(view, q_len=view.q_len + view.draft_proposal_tokens)
                    for view in logical_local[replica].requests)
                rows = sum(view.q_len for view in expanded)
                declared = _kernel_fields(case.runtime.kernels, "sequence_parallel")
                padded = rows
                if declared.get("padding") == "right_to_tp" and expanded:
                    bucket, _ = GraphPolicy().select(expanded, case.runtime)
                    padded = max(rows, int(bucket or 0))
                runtime = schedulers[replica].next_runtime(plan)
                sp = select_plan(
                    runtime, case.model, expanded,
                    tokens=padded, global_tokens=valid_global)
                if sp is not None:
                    physical_rows.extend(sp.valid_per_tp)
            if physical_rows:
                source_rows_by_replica = tuple(physical_rows)
        context["source_rows_by_replica"] = source_rows_by_replica
    cohort_views = tuple(
        view for replica in logical_local for view in logical_local[replica].requests)
    if is_frontend:
        context["routing_views"] = cohort_views
        context["cohort_views_by_replica"] = {r: plan.requests for r, plan in logical_local.items()}
    return logical_local, context


def _ep_scoped_context(
    case: Case, schedulers: Mapping[int, _Scheduler], local: Mapping[int, IterationPlan],
    logical_local: Mapping[int, IterationPlan], base_context: _LoweringContext, replica: int,
) -> _LoweringContext:
    """Scope EP routing totals to ``replica``'s physical EP group inside a wider cohort."""
    from mindie_agent.sim.prediction.execution.rank_ledger import ep_replica_group

    cohort_reps = tuple(local)
    ep_reps = ep_replica_group(case.runtime.parallel, case.machine, cohort_reps, replica)
    if ep_reps == cohort_reps:
        return base_context.copy()
    call_context = base_context.copy()
    if len(ep_reps) <= 1:
        call_context.pop("global_tokens", None)
        call_context.pop("routing_global_tokens", None)
        call_context["source_rows_by_replica"] = (
            sum(v.q_len + v.draft_proposal_tokens for v in logical_local[replica].requests),
        )
        return call_context
    ep_local = {r: local[r] for r in ep_reps}
    ep_logical = {r: logical_local[r] for r in ep_reps}
    ep_source = tuple(
        sum(v.q_len + v.draft_proposal_tokens for v in ep_logical[r].requests)
        for r in ep_reps
    )
    valid_ep = sum(ep_source)
    sp_padding = _sequence_parallel_padding(case.runtime)
    if case.runtime.routing.get("policy") == "balanced" or sp_padding == "right_to_tp":
        from mindie_agent.sim.prediction.sharding.routing import cohort_padded_tokens
        ep_global_tokens = cohort_padded_tokens(
            (plan.requests for plan in ep_local.values()), case.runtime)
    else:
        ep_global_tokens = sum(
            v.q_len + v.draft_proposal_tokens
            for plan in ep_local.values() for v in plan.requests
        )
    call_context["global_tokens"] = ep_global_tokens
    call_context["routing_global_tokens"] = valid_ep
    if "sequence_parallel" in case.runtime.kernels and not case.runtime.parallel.rank_table.present:
        from mindie_agent.sim.prediction.graph import GraphPolicy
        from mindie_agent.sim.prediction.sharding.sequence_parallel import select as select_sp
        select_plan: _SelectSP = select_sp
        physical_rows: list[int] = []
        for r in ep_reps:
            expanded = tuple(
                replace(v, q_len=v.q_len + v.draft_proposal_tokens)
                for v in ep_logical[r].requests)
            rows = sum(v.q_len for v in expanded)
            padded = rows
            if sp_padding == "right_to_tp" and expanded:
                bucket, _ = GraphPolicy().select(expanded, case.runtime)
                padded = max(rows, int(bucket or 0))
            sp = select_plan(
                schedulers[r].next_runtime(ep_local[r]), case.model, expanded,
                tokens=padded, global_tokens=valid_ep)
            if sp is not None:
                physical_rows.extend(sp.valid_per_tp)
        if physical_rows:
            ep_source = tuple(physical_rows)
    call_context["source_rows_by_replica"] = ep_source
    return call_context


def _bind_reverse_collective_traffic(case: Case, works: dict[int, IterationWork]) -> dict[int, IterationWork]:
    from mindie_agent.sim.prediction.execution.streams import mark_no_rev_collective
    has_any_rev = False
    last_ops = _LAST_NO_REV_OPS.table()
    prev_norev = last_ops.get("ops", ())
    for work in works.values():
        wops = work.ops
        if len(prev_norev) == len(wops):
            work_rev = False
            for op, pop in zip(wops, prev_norev, strict=True):
                if op is pop:
                    continue
                if op.sharding.reverse_of_collective.present:
                    work_rev = True
                    break
        else:
            work_rev = False
            for op in wops:
                if op.sharding.reverse_of_collective.present:
                    work_rev = True
                    break
        if work_rev:
            has_any_rev = True
        else:
            mark_no_rev_collective(wops)
            if wops.__class__ is tuple:
                last_ops["ops"] = wops
    if has_any_rev:
        # Serving and target_graphs share the same ordinary cohort producer;
        # never leave serving with only the generic uniform peer bytes.
        from mindie_agent.sim.prediction.execution.cohort_traffic import bind_cohort_traffic
        bound = bind_cohort_traffic(
            case, {replica: work.ops for replica, work in works.items()})
        works = {replica: replace(work, ops=bound[replica])
                 for replica, work in works.items()}
    return works


def _complete_batch(
    execution: _Execution, schedulers: Mapping[int, _Scheduler], plans: Mapping[int, _Plan],
    steps: Mapping[int, list[ScheduledIteration]],
) -> dict[int, ScheduledIteration]:
    result = {}
    for replica, items in steps.items():
        completion = execution.engine.submit(
            f"{execution.namespace}r{replica}:batch_complete", after=tuple(s.completion for s in items))
        plan = plans[replica]
        result[replica] = replace(
            items[0],
            iteration=int(plan.iteration) if plan is not None else items[0].iteration,
            completion=completion, operators=sum(s.operators for s in items),
            valid_tokens=sum(s.valid_tokens for s in items), padded_tokens=sum(s.padded_tokens for s in items),
            commits={request: event for item in items for request, event in item.commits.items()},
            declared_commits={request: event for item in items
                              for request, event in item.declared_commits.items()},
            fallback_commits={request: event for item in items
                              for request, event in item.fallback_commits.items()},
            host_results={request: event for item in items for request, event in item.host_results.items()},
            client_deliveries={request: event for item in items for request, event in item.client_deliveries.items()},
            host_submits=tuple(event for item in items for event in item.host_submits),
            implementation_selections=tuple(
                {**decision, "microbatch": item.iteration}
                for item in items for decision in item.implementation_selections),
            device_complete=execution.engine.submit(
                f"{execution.namespace}r{replica}:batch_device_complete",
                after=tuple(s.device_complete for s in items)),
        )
        plan = plans[replica]
        advances = {view.request_id: int(view.draft_advanced_tokens or view.samples)
                    for view in plan.requests} if plan else {}
        handoffs = ({view.request_id for view in plan.requests if view.samples}
                    if plan and schedulers[replica].handoff_after_prefill else set())
        if any(not state.done and schedulers[replica].eligible(state)
               and state.request.request_id not in handoffs
               and state.generated + (advances.get(state.request.request_id) or 0) < state.request.output_tokens
               for state in schedulers[replica].states):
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
        logical_local, context = _cohort_lowering_context(
            case, schedulers, local, is_frontend=isinstance(lower, Frontend))
        works = {}
        state_accesses = {}
        fast_step = (
            isinstance(lower, Frontend)
            and len(plans) == 1
            and count == 1
            and execution.lazy_frontier
            and execution._prev_add_topology is not None
            and execution.offload_policy is None
            and not execution.readiness_report
            and execution.on_operator is None
            and not execution.legacy_diagnostics
        )
        for replica, plan in local.items():
            binding = batch_bindings[replica]
            call_context = (
                _ep_scoped_context(case, schedulers, local, logical_local, context, replica)
                if (isinstance(lower, Frontend) and len(local) > 1)
                else context.copy()
            )
            model, machine = case.model, case.machine
            runtime = schedulers[replica].next_runtime(plan)
            declaration = None
            if isinstance(lower, Frontend):
                call_context["replica"] = replica
                runtime, model, machine, declaration = _serving_declaration(
                    case, runtime, plan.requests)
            work = _lower_with_binding(
                lower, plan, model, runtime, machine, call_context, binding,
                fast_step=fast_step)
            accesses = _rebind_work(work, binding, fast_step=fast_step)
            if selections_out is not None and declaration is not None:
                selections_out.append(_iteration_summary(declaration, work))
            works[replica] = work
            if accesses is not None:
                state_accesses[replica] = accesses
        if isinstance(lower, Frontend):
            works = _bind_reverse_collective_traffic(case, works)
        reuse_mode = str(case.runtime.homogeneous_graph_reuse)
        if len(works) > 1 and reuse_mode != "off":
            from mindie_agent.sim.prediction.execution.cohort_reuse import prepare_cohort_graphs
            replica_ops = {replica: work.ops for replica, work in works.items()}
            prepared: PreparedCohort = prepare_cohort_graphs(case, replica_ops, reuse=reuse_mode)
            graphs: Mapping[int, tuple[OpSpec, ...]] = prepared.graphs
            works = {
                replica: replace(work, ops=tuple(graphs[replica]))
                for replica, work in works.items()
            }
        # SERVICE-CORE owns the integer emission projection. Use the same
        # accept policy that commit_batch will apply after the step completes.
        emitted = {
            replica: schedulers[replica].emissions(logical_local[replica])
            for replica in local
        }
        kwargs: _GroupOptions = {
            "emitted_tokens": emitted,
            "state_accesses": state_accesses or None,
            "memory_bindings": None,
        }
        if len(plans) > 1:
            submitted = execution.add_group(works, now, **kwargs)
        else:
            submitted = {
                replica: execution.add(
                    work, replica, now,
                    emitted_tokens=emitted[replica],
                    state_accesses=(state_accesses or {}).get(replica),
                    memory_bindings=None)
                for replica, work in works.items()}
        for replica, step in submitted.items():
            # A graph-padding lane is physical work, not a request identity.
            # It never publishes a commit/host/delivery row for row 0.
            logical_ids = {
                view.request_id for view in logical_local[replica].requests
                if not view.padding}
            step = replace(
                step,
                commits={request: event for request, event in step.commits.items()
                         if request in logical_ids},
                declared_commits={
                    request: event for request, event in step.declared_commits.items()
                    if request in logical_ids},
                fallback_commits={
                    request: event for request, event in step.fallback_commits.items()
                    if request in logical_ids},
                host_results={
                    request: event for request, event in step.host_results.items()
                    if request in logical_ids},
                client_deliveries={
                    request: event for request, event in step.client_deliveries.items()
                    if request in logical_ids},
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
