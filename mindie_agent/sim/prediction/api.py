# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public prediction using one causal request and resource timeline.

[Role] Compose semantics, recipes, placement, cache and scheduling policies.
[Invariants] TTFT/TPOT/TPS come from committed events, never model-specific
  corrections. Calibration supplies primitive parameters. Independent
  validation is a separate operation and does not gate simulation.
[Timeouts & Locks] Finite request work and bounded diagnostic history; no I/O.
[Side-Effect Policy] Inputs remain unchanged; only local simulation state mutates.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    Unpack,
    runtime_checkable,
)

from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue
from mindie_agent.sim.prediction.execution.dispatch import _IterationLowerer
from mindie_agent.sim.prediction.execution.submission import ScheduledIteration, SubmissionPolicy
from mindie_agent.sim.prediction.runtime.host_submission import DispatchInterval
from mindie_agent.sim.prediction.scheduler.batching import Scheduler
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_value, project_json
from mindie_agent.sim.schema.model import RequestSpec, SloSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.step import ReplayOptions
from mindie_agent.sim.schema.workload import IterationPlan

from .capacity import Memory, MemoryPolicy
from .evaluation import (
    ACTIVE_PRIMITIVE_TABLE,
    ExecutionBindings,
    ExecutionProgramSelection,
    Report,
    ReportValue,
    _resolve_default_primitive_table,
    select_callback_programs,
    select_execution_programs,
)
from .execution import AdmissionIdentity, serving_admission
from .execution.serving_io import ServingIO, _quota_boundary, _quota_scope
from .graph_analysis import DeclaredGraphReplay
from .network.metrics import serving_boundaries, summarize
from .program.primitives import PrimitiveStore
from .runtime.engine import Engine, Event
from .scheduler.progress import Progress
from .structure import parse_case

if TYPE_CHECKING:
    from .disaggregated.serving import _PdPredictionResult
    from .disaggregated.serving import _Report as _PdServingReport
    from .execution import IterationAdmission
    from .execution.cohort import _JointObservation, _ReadinessObservation, _UnresolvedReadiness
    from .execution.cohort_native import _NativeGroupSummary
    from .execution.dispatch import _BindingRecord, _Lower
    from .implementation_selection import SelectionSummary
    from .network.cost import CostModel
    from .program.binding import Recipe, _MetadataValue
    from .runtime.host_submission import _ScheduledIterationTiming
    from .runtime.state import _TaskTraceRecord


_CaseInput: TypeAlias = CaseSpec | Mapping[str, ReportValue]
_Lowerer: TypeAlias = "_Lower | _IterationLowerer"
_Recipes: TypeAlias = "ExecutionProgramSelection | Mapping[str, Recipe]"
_SchedulerFactory: TypeAlias = Callable[[CaseSpec, list[RequestSpec], Memory, int], Scheduler]
_Observer: TypeAlias = Callable[[ScheduledIteration], None]
_ReplicaQuota: TypeAlias = Mapping[str, int]
_Window: TypeAlias = Mapping[str, Mapping[str, int | float | str]]
_PrimitiveTableOverride: TypeAlias = PrimitiveTable | Literal[False] | None


@runtime_checkable
class _EffectAction(Protocol):
    @property
    def action(self) -> str: ...


@runtime_checkable
class _EffectSize(Protocol):
    @property
    def size(self) -> float: ...


_AllocationEffect: TypeAlias = _EffectAction | _EffectSize


class _AllocationAttachment(Protocol):
    def __call__(self, effects: Sequence[_AllocationEffect], /, *, replica: int, stage: int) -> bool: ...


class _ServingOptions(TypedDict, total=False):
    primitives: PrimitiveStore | None
    recipes: _Recipes | None
    submission: SubmissionPolicy | None
    memory_policy: MemoryPolicy | None
    lower: _Lowerer | None
    scheduler_factory: _SchedulerFactory
    trace_limit: int
    phase: str | None
    tokens: int | None
    context: int | None
    sequences: int | None
    max_model_steps: int | None
    window: _Window | None
    observer: _Observer | None
    include_submission: bool
    resource_fusion: bool
    memory: Memory | None
    selected_allocations: Iterable[_AllocationEffect] | None
    memory_replica: int
    memory_stage: int
    token_quotas: _ReplicaQuota | None
    primitive_table: _PrimitiveTableOverride
    admission_mode: SimulationAdmissionMode


class _PredictionOptions(_ServingOptions, total=False):
    case: _CaseInput
    event_limit: int
    scope: str


class _Assembly(TypedDict):
    declared_commits: int
    fallback_commits: int
    host_submits: int
    microbatches: int
    batch_bindings: list[_BindingRecord]


_PredictionValue: TypeAlias = (
    "ReportValue | _Assembly | SelectionSummary | _ScheduledIterationTiming | _TaskTraceRecord "
    "| _NativeGroupSummary | _JointObservation | _ReadinessObservation | _UnresolvedReadiness "
    "| Mapping[int, Report] | dict[str, _MetadataValue] | Sequence[_PredictionValue] | Mapping[str, _PredictionValue]"
)
_ServingReport: TypeAlias = dict[str, _PredictionValue]
PredictionResult: TypeAlias = "_ServingReport | _PdPredictionResult"


class _CohortRun(TypedDict):
    engine: Engine
    in_flight: dict[int, ScheduledIteration]
    iterations: int
    model_steps: int
    logical_steps: int
    modes: dict[str, int]
    scopes: dict[str, int]
    assembly: _Assembly
    scheduler_feedback: dict[int, Report]
    traces: list[_ScheduledIterationTiming]
    serving_end: float
    window_end: float
    stop_reason: str
    token_quotas: dict[str, int]
    selected_allocation_attached: bool
    operator_selection_summary: SelectionSummary


@runtime_checkable
class _LedgerAlias(Protocol):
    memory_ledger: Memory | None


@runtime_checkable
class _Conductor(Protocol):
    @property
    def memory(self) -> Memory | None: ...


@runtime_checkable
class _FragmentConductors(Protocol):
    @property
    def fragment_conductors(self) -> Mapping[tuple[int, int], _Conductor]: ...


class _SchedulerAlias(Protocol):
    schedulers: Sequence[Scheduler]


def _write_ledger_alias(execution: _LedgerAlias, memory: Memory, /) -> None:
    execution.memory_ledger = memory


def _write_scheduler_alias(execution: _SchedulerAlias, schedulers: Sequence[Scheduler], /) -> None:
    execution.schedulers = schedulers


class _DispatchBatch(Protocol):
    def __call__(
        self, case: CaseSpec, schedulers: Sequence[Scheduler], plans: Mapping[int, IterationPlan | None],
        execution: DeclaredGraphReplay, lower: _Lowerer, now: float, /, *,
        bindings_out: list[_BindingRecord], selections_out: list[SelectionSummary],
    ) -> dict[int, ScheduledIteration]: ...


DEFAULT_TRACE_LIMIT = 2
DEFAULT_EVENT_LIMIT = 256
MAX_COHORT_BINDINGS = 256


def _runtime_snapshot(case: CaseSpec) -> dict[str, JsonValue]:
    rt = case.runtime
    return {
        "parallel": rt.parallel.to_dict(), "max_num_seqs": rt.max_num_seqs,
        "max_num_batched_tokens": rt.max_num_batched_tokens, "max_model_len": rt.max_model_len,
        "kv_block_size": rt.kv_block_size, "graph_capture_mode": rt.graph_capture_mode,
        "graph_capture_keys": list(rt.graph_capture_keys), "piecewise_capture_keys": list(rt.piecewise_capture_keys),
        "async_scheduling": rt.async_scheduling, "stack_impl": rt.stack_impl, "stack_version": rt.stack_version,
        "submission": project_json(rt.submission), "serving_io": project_json(rt.serving_io),
        "kernels": project_json(rt.kernels), "admission": project_json(rt.admission),
    }


def _runtime_identity(case: CaseSpec) -> str:
    """Stable public runtime label derived from the parsed declaration."""
    return canonical_sha256(plain_json_value(project_json({
        "machine": case.machine.to_dict(), "model": case.model.to_dict(),
        "workload": case.workload.to_dict(), "slo": case.slo.to_dict(),
        "runtime": _runtime_snapshot(case),
    })))


def _event_pending(event: Event | None) -> bool:
    return event is not None and event.done is False


def _memory_pools(execution: DeclaredGraphReplay) -> tuple[str, ...]:
    """Physical buffer pools declared by the replay's stage bindings."""
    pools: list[str] = []
    for mapping in execution.stage_pools.values():
        for declared in mapping:
            if declared not in pools:
                pools.append(str(declared))
    return tuple(pools) or ("hbm",)


def _bind_service_context(
    case: CaseSpec, execution: DeclaredGraphReplay, schedulers: Sequence[Scheduler], memory: Memory | None,
) -> Engine:
    """Validate every caller/Scheduler/conductor/pool identity, then bind once.

    No field of the caller's replay is changed before all checks pass.  A
    different already-bound ledger is a conflict, never a silent replacement;
    another pool already active in the same Engine therefore keeps its work.
    """
    if memory is None:
        raise ModelingError("cohort_requires_memory_ledger")
    engine: Engine | None = execution.engine
    if engine is None:
        raise ModelingError("cohort_requires_execution_engine")
    dp = int(case.runtime.parallel.dp)
    if len(schedulers) != dp:
        raise ModelingError(
            f"cohort_scheduler_count_mismatch:{len(schedulers)}:{dp}")
    bound = execution.memory
    if bound is not None and bound is not memory:
        raise ModelingError("execution_memory_ledger_conflict")
    ledger = execution.memory_ledger if isinstance(execution, _LedgerAlias) else None
    if ledger is not None and ledger is not memory:
        raise ModelingError("execution_memory_ledger_conflict")
    if engine.memory.present and engine.memory.value is not memory:
        raise ModelingError("engine_memory_ledger_conflict")
    if isinstance(execution, _FragmentConductors):
        for key, conductor in execution.fragment_conductors.items():
            if isinstance(conductor, _Conductor) and conductor.memory is not None and conductor.memory is not memory:
                raise ModelingError(f"conductor_memory_ledger_conflict:{key}")
    for replica, scheduler in enumerate(schedulers):
        if int(scheduler.replica) != replica:
            raise ModelingError(
                f"cohort_scheduler_replica_mismatch:{replica}")
        if scheduler.memory is not memory:
            raise ModelingError("scheduler_memory_ledger_conflict")
        scheduler_case: CaseSpec | None = scheduler.case
        if scheduler_case is not None and scheduler_case is not case:
            raise ModelingError(
                f"cohort_scheduler_case_mismatch:{replica}")
    # Every identity above is known to be compatible. Use T04's idempotent
    # binding entry instead of assigning execution/engine fields directly.
    if bound is None and execution.bind_memory(
            memory, replica=0, stage=0, pools=_memory_pools(execution)) is None:
        raise ModelingError("execution_memory_ledger_conflict")
    # Existing replays acquire these aliases on their first cohort binding.
    install_ledger: Callable[[DeclaredGraphReplay, Memory], None] = partial(_write_ledger_alias)
    if ledger is None:
        install_ledger(execution, memory)
    if (not engine.memory.present
            and not engine.bind_memory(memory, pools=_memory_pools(execution))):
        raise ModelingError("engine_memory_ledger_conflict")
    install_schedulers: Callable[[DeclaredGraphReplay, Sequence[Scheduler]], None] = partial(_write_scheduler_alias)
    install_schedulers(execution, schedulers)
    return engine


def _selected_demand(effects: Sequence[_AllocationEffect]) -> float:
    return sum(float(effect.size) for effect in effects
               if (not isinstance(effect, _EffectAction) or effect.action == "acquire")
               and isinstance(effect, _EffectSize))


def _selected_error(
    memory: Memory, effects: Sequence[_AllocationEffect], replica: int, stage: int,
) -> ModelingError:
    demand = _selected_demand(effects)
    capacities: Sequence[Sequence[float]] = memory.capacity
    capacity = float(capacities[replica][stage])
    used = (memory.live[replica][stage]
            + (memory.staging_live[replica] if stage == 0 else 0.0)
            + memory.granted[replica][stage]
            + memory.shared_reserved[replica][stage]
            + memory.selected_reserved[replica][stage])
    available = max(0.0, capacity - used)
    reason = ("permanent_capacity" if demand > capacity
              else "waiting_for_release")
    detail = ("demand_exceeds_capacity" if demand > capacity
              else "no_pending_release_event")
    return ModelingError(
        "memory_selected_allocation_rejected:"
        f"{reason}:resource=hbm@r{replica}:s{stage}:"
        f"demand={demand:.0f}:available={available:.0f}:"
        f"capacity={capacity:.0f}:permanent=1:detail={detail}")


def _event_from_record(record: Mapping[str, Event | _EventView | ReportValue]) -> Event | None:
    value = record.get("event")
    if isinstance(value, Mapping):
        value = value.get("event")
    return value if isinstance(value, Event) else None


_EventView: TypeAlias = "Mapping[str, Event | ReportValue]"


def _memory_wake_events(memory: Memory, replicas: set[int]) -> tuple[Event, ...]:
    """Real pending Events that can change this service's admission."""
    found: dict[int, Event] = {}

    def add(event: Event | None) -> None:
        if event is not None and _event_pending(event):
            found[id(event)] = event

    records: Mapping[tuple[int, str], _EventView] = memory.grant_records
    bindings: Mapping[tuple[int, str], _EventView] = memory.grant_bindings
    grant_readers: Mapping[tuple[int, str], Mapping[str, _EventView]] = memory.grant_readers
    for (replica, _name), record in records.items():
        if replica in replicas:
            add(_event_from_record(record))
    for (replica, _name), binding in bindings.items():
        if replica in replicas:
            add(_event_from_record(binding))
    for (replica, _name), readers in grant_readers.items():
        if replica in replicas:
            for snapshot in readers.values():
                add(_event_from_record(snapshot))
    for (replica, _request), holds in memory.async_consumer_holds.items():
        if replica in replicas:
            for hold in holds.values():
                event = next((value for key, value in reversed(hold.binding) if key == "event"), None)
                add(event if isinstance(event, Event) else None)
    return tuple(found.values())


def _service_tails(
    execution: DeclaredGraphReplay, in_flight: Mapping[int, ScheduledIteration], tails: set[Event],
) -> tuple[Event, ...]:
    """Own host/client tails plus real copy/last-use release boundaries."""
    found: dict[int, Event] = {}
    for event in tails:
        if _event_pending(event):
            found[id(event)] = event
    for event in _client_tails(execution).values():
        if _event_pending(event):
            found[id(event)] = event
    for step in in_flight.values():
        if step.offload_release.present and _event_pending(step.offload_release.value):
            event = step.offload_release.value
            found[id(event)] = event
        for event in step.host_results.values():
            if _event_pending(event):
                found[id(event)] = event
        for event in step.client_deliveries.values():
            if _event_pending(event):
                found[id(event)] = event
    return tuple(found.values())


def _submit_ready_cohorts(
    case: CaseSpec, execution: DeclaredGraphReplay, schedulers: Sequence[Scheduler],
    memory: Memory, lower: _Lowerer, engine: Engine, groups_to_schedule: Sequence[tuple[int, ...]],
    *, quota: _ReplicaQuota, in_flight: dict[int, ScheduledIteration],
    max_model_steps: int | None, logical_steps: int, iterations: int,
    bindings: list[_BindingRecord], selections: list[SelectionSummary], modes: dict[str, int],
    scopes: dict[str, int], tails: set[Event], submit_batch: _DispatchBatch,
) -> tuple[int, int]:
    for cohort in groups_to_schedule:
        if max_model_steps is not None and logical_steps >= max_model_steps:
            break
        if (any(replica in in_flight for replica in cohort)
                or all(schedulers[r].done for r in cohort)):
            continue
        with _quota_scope(schedulers, quota):
            plans = {
                r: (schedulers[r].schedule(engine.now)
                    if not schedulers[r].done else None)
                for r in cohort
            }
        if not any(plans.values()):
            for r in cohort:
                if not schedulers[r].done and memory.has_delayed_releases(r):
                    prep = execution.prepared.pop(r, None)
                    sched_ms = (execution.submission.scheduler_ms
                                if execution.include_submission else 0.0)
                    comp_ms = (execution.submission.completion_ms
                               if execution.include_submission else 0.0)
                    sched_ev = engine.submit(
                        f"{execution.namespace}r{r}:retire_schedule:{iterations}",
                        {f"{execution.namespace}scheduler@r{r}": sched_ms},
                        after=(prep,) if prep is not None else (),
                        release=engine.now, owner=f"replica:{r}",
                    )
                    comp_ev = engine.submit(
                        f"{execution.namespace}r{r}:retire_complete:{iterations}",
                        after=(sched_ev,), latency=comp_ms,
                        release=engine.now, owner=f"replica:{r}",
                    )
                    in_flight[r] = ScheduledIteration(
                        r, schedulers[r].iteration, comp_ev, engine.now,
                        "retire", 0, 0, EMPTY_SLOT, "none", 0, {}, comp_ev,
                        {}, {}, (),
                        dispatch_intervals=(DispatchInterval("host", sched_ev), DispatchInterval("host", comp_ev)),
                    )
            continue
        steps = submit_batch(
            case, schedulers, plans, execution, lower, engine.now,
            bindings_out=bindings, selections_out=selections)
        # One atomic EP/cohort submission counts once against the global
        # decode budget; PP microbatch work remains inside it.
        if any(step.mode != "retire" for step in steps.values()):
            logical_steps += 1
        for replica, step in steps.items():
            iterations += 1
            modes[step.mode] = modes.get(step.mode, 0) + 1
            scopes[step.replay_scope] = scopes.get(step.replay_scope, 0) + 1
            in_flight[replica] = step
            tails.update(step.host_results.values())
            tails.update(step.client_deliveries.values())
    return logical_steps, iterations


class _SchedulerFeedback(Protocol):
    def __call__(self, now: float, /, *, include_done: bool) -> Report: ...


def _commit_completed_steps(
    in_flight: dict[int, ScheduledIteration], schedulers: Sequence[Scheduler], engine: Engine,
    assembly: _Assembly, scheduler_feedback: dict[int, Report], bindings: list[_BindingRecord],
    tails: set[Event], traces: list[_ScheduledIterationTiming], trace_limit: int,
    observer: _Observer | None, model_steps: int,
) -> int:
    for replica, step in list(in_flight.items()):
        if not step.completion.done:
            continue
        had_in_flight = bool(schedulers[replica].in_flight)
        committed = schedulers[replica].commit_batch(step)
        if not committed and step.mode != "retire" and (
            had_in_flight or bool(step.commits)
        ):
            raise ModelingError(
                f"scheduler_commit_batch_rejected:replica={replica}:iteration={step.iteration}"
            )
        feedback: _SchedulerFeedback = schedulers[replica].feedback
        scheduler_feedback[replica] = feedback(
            engine.now, include_done=schedulers[replica].done)
        assembly["declared_commits"] += len(step.declared_commits)
        assembly["fallback_commits"] += len(step.fallback_commits)
        assembly["host_submits"] += len(step.host_submits)
        if len(bindings) > MAX_COHORT_BINDINGS:
            del bindings[:len(bindings) - MAX_COHORT_BINDINGS]
        tails.update(step.host_results.values())
        tails.update(step.client_deliveries.values())
        if step.offload_release.present and _event_pending(step.offload_release.value):
            tails.add(step.offload_release.value)
        if step.mode != "retire":
            model_steps += 1
            if observer is not None:
                observer(step)
            if len(traces) < trace_limit:
                traces.append(step.to_dict())
        del in_flight[replica]
    return model_steps


def run_cohort(
    case: CaseSpec, execution: DeclaredGraphReplay, schedulers: Sequence[Scheduler], memory: Memory,
    lower: _Lowerer, *, trace_limit: int = DEFAULT_TRACE_LIMIT,
    max_model_steps: int | None = None, observer: _Observer | None = None,
    token_quotas: _ReplicaQuota | None = None, selected_allocations: Iterable[_AllocationEffect] | None = None,
    selected_replica: int = 0, selected_stage: int = 0,
    admit_iteration: IterationAdmission | None = None,
) -> _CohortRun:
    """Event-driven cohort frontier shared by predict/service/assemble adapters.

    The caller owns the replay, Scheduler/Memory and the lowerer. This function
    only advances the existing Engine: schedule -> dispatch -> commit ->
    feedback, with a bounded stop/observer hook. It never constructs a second
    Engine or converts isolated model duration into delay.

    ``token_quotas`` is a per-request observation/emission boundary, not a
    replacement ``output_tokens``. ``selected_allocations`` may wait for a real
    Event owned by this service; permanent refusal happens before any issue.
    """
    from .implementation_selection import combine_summaries
    engine = _bind_service_context(case, execution, schedulers, memory)
    replicas = set(range(len(schedulers)))
    quota = {str(key): max(0, int(value))
             for key, value in dict(token_quotas or {}).items()}
    pending_selected = tuple(selected_allocations or ())
    attach: _AllocationAttachment = memory.attach_allocation_effects
    selected_attached = not pending_selected

    def attach_selected() -> bool:
        nonlocal pending_selected, selected_attached
        if selected_attached:
            return True
        if attach(
                pending_selected, replica=selected_replica,
                stage=selected_stage):
            selected_attached = True
            pending_selected = ()
            return True
        return False

    if pending_selected:
        attach_selected()

    parallel = case.runtime.parallel
    in_flight: dict[int, ScheduledIteration] = {}
    traces: list[_ScheduledIterationTiming] = []
    modes: dict[str, int] = {}
    scopes: dict[str, int] = {}
    selections: list[SelectionSummary] = []
    iterations = 0
    model_steps = 0
    logical_steps = 0
    tails: set[Event] = set()
    bindings: list[_BindingRecord] = []
    assembly: _Assembly = {"declared_commits": 0, "fallback_commits": 0,
                "host_submits": 0, "microbatches": case.runtime.pp_microbatches,
                "batch_bindings": bindings}
    scheduler_feedback: dict[int, Report] = {}
    stop_reason = "drained"
    from .execution.dispatch import cohorts, submit_batch
    groups_to_schedule = cohorts(parallel, case.machine)
    # Dispatch indexes the scheduler collection by replica.
    dispatch: _DispatchBatch = partial(submit_batch, admit_iteration=admit_iteration)

    while True:
        # 1. Commit only completed actual steps and remove their callbacks.
        model_steps = _commit_completed_steps(
            in_flight, schedulers, engine, assembly, scheduler_feedback,
            bindings, tails, traces, trace_limit, observer, model_steps)

        real_done = all(scheduler.done for scheduler in schedulers)
        cap_reached = (max_model_steps is not None
                       and logical_steps >= max_model_steps)
        quota_reached = _quota_boundary(schedulers, quota)
        if (real_done or cap_reached or quota_reached) and not in_flight:
            # The global submit cap is a caller-visible window boundary
            # even when the last allowed step also finished every request.
            if cap_reached:
                stop_reason = "max_model_steps"
            elif real_done:
                stop_reason = "drained"
            else:
                stop_reason = "token_quota"
            break

        # 2. Selected allocation is a precondition to any new issue. While it
        # is unsatisfied only real release events/arrivals may advance time.
        if not selected_attached:
            attach_selected()
            if not selected_attached:
                wake = _memory_wake_events(memory, replicas)
                if not wake and not in_flight:
                    raise _selected_error(
                        memory, pending_selected, selected_replica, selected_stage)

        # 3. Form and submit new work only when no service precondition blocks.
        if selected_attached:
            logical_steps, iterations = _submit_ready_cohorts(
                case, execution, schedulers, memory, lower, engine,
                groups_to_schedule, quota=quota, in_flight=in_flight,
                max_model_steps=max_model_steps, logical_steps=logical_steps,
                iterations=iterations, bindings=bindings, selections=selections,
                modes=modes, scopes=scopes, tails=tails, submit_batch=dispatch)
        # 4. Next arrival is a real clock boundary. Only this service's own
        # pending events can preempt it.
        future = [arrival for replica, scheduler in enumerate(schedulers)
                  if replica not in in_flight
                  if (arrival := scheduler.next_arrival(engine.now)) is not None]
        arrival = min(future) if future else math.inf
        targets = list(_service_tails(execution, in_flight, tails))
        targets.extend(_memory_wake_events(memory, replicas))
        targets.extend(step.completion for step in in_flight.values()
                       if _event_pending(step.completion))
        if not targets and arrival == math.inf:
            if not real_done:
                stop_reason = "blocked"
            break

        before = engine.now
        completed = engine.advance(until=tuple(targets),
                                   horizon=arrival)
        if (not completed and arrival != math.inf and engine.now < arrival
                and not any(step.completion.done for step in in_flight.values())):
            # No task existed and no target fired before the arrival horizon.
            engine.now = arrival
        if engine.now < before:
            raise ModelingError("cohort_time_moved_backwards")

    window_end = engine.now
    if selected_attached:
        _drain_cohort_tails(execution, engine, tails)
        if max_model_steps is None and not quota:
            memory.flush_delayed_releases()
    return {
        "engine": engine, "in_flight": in_flight, "iterations": iterations,
        "model_steps": model_steps, "logical_steps": logical_steps,
        "modes": modes, "scopes": scopes,
        "assembly": assembly, "scheduler_feedback": scheduler_feedback,
        "traces": traces, "serving_end": engine.now, "window_end": window_end,
        "stop_reason": stop_reason, "token_quotas": dict(quota),
        "selected_allocation_attached": bool(selected_attached),
        "operator_selection_summary": combine_summaries(selections),
    }


@runtime_checkable
class _ClientTails(Protocol):
    @property
    def client_tails(self) -> Mapping[str, Event]: ...


def _client_tails(execution: DeclaredGraphReplay) -> Mapping[str, Event]:
    serving_io = execution.serving_io
    return serving_io.client_tails if isinstance(serving_io, _ClientTails) else {}


def _drain_cohort_tails(execution: DeclaredGraphReplay, engine: Engine, tails: set[Event]) -> None:
    # Terminal drain: every delivered host/client/copy tail this service
    # created, including successors released by a delivery callback. A
    # completed tail is removed and never wakes the same instant again.
    while True:
        pending = tuple(event for event in tails if _event_pending(event))
        pending += tuple(
            event for event in _client_tails(execution).values()
            if _event_pending(event))
        if not pending:
            break
        engine.advance(until=tuple(pending))


class _TimingGate(Protocol):
    def __call__(self, case: _CaseInput, /, *, entry: str) -> None: ...


class _PdPrediction(Protocol):
    def __call__(
        self, case: Mapping[str, ReportValue], /, *, primitives: PrimitiveStore | None,
        recipes: _Recipes | None, submission: SubmissionPolicy | None, memory_policy: MemoryPolicy | None,
        lower: _Lowerer | None, trace_limit: int, event_limit: int, token_quotas: _ReplicaQuota | None,
        primitive_table: _PrimitiveTableOverride, resource_fusion: bool,
        admit_iteration: IterationAdmission | None,
    ) -> _PdPredictionResult: ...


def _request_order(request: RequestSpec) -> tuple[float, str]:
    return request.arrival_ms, request.request_id


def predict(
    case: _CaseInput, *, primitives: PrimitiveStore | None = None,
    recipes: _Recipes | None = None, submission: SubmissionPolicy | None = None,
    memory_policy: MemoryPolicy | None = None, lower: _Lowerer | None = None,
    scheduler_factory: _SchedulerFactory = Scheduler,
    trace_limit: int = DEFAULT_TRACE_LIMIT,
    event_limit: int = DEFAULT_EVENT_LIMIT, scope: str = "serving",
    phase: str | None = None,
    tokens: int | None = None, context: int | None = None, sequences: int | None = None,
    max_model_steps: int | None = None, window: _Window | None = None, observer: _Observer | None = None,
    include_submission: bool = True, resource_fusion: bool = True,
    memory: Memory | None = None, selected_allocations: Iterable[_AllocationEffect] | None = None,
    memory_replica: int = 0, memory_stage: int = 0,
    token_quotas: Mapping[str, int] | None = None,
    primitive_table: _PrimitiveTableOverride = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> PredictionResult:
    # A declared attention core without a physical model may be inspected
    # structurally, but no latency/throughput entry may fabricate its work.
    # The gate precedes every early body/PD return.
    from .network.unmodeled_gate import assert_timing_supported
    gate_case = case
    if isinstance(case, Mapping) and "pools" not in case:
        # Layer overrides are resolved during parse_case.  Gate the resolved
        # ModelSpec, not only the raw override dictionary, before a caller's
        # custom lowerer or a baseline can produce a timing number.
        try:
            gate_case = parse_case(case)
        except (ModelingError, ValueError, TypeError, KeyError):
            gate_case = case
    timing_gate: _TimingGate = partial(assert_timing_supported)
    timing_gate(case, entry="predict")
    if gate_case is not case:
        timing_gate(gate_case, entry="predict")
    has_geometry = any(v is not None for v in (phase, tokens, context, sequences))
    if scope in {"body", "model"} or (scope == "serving" and has_geometry):
        from mindie_agent.sim.prediction.body_evaluation import predict_body

        return predict_body(
            case, scope=scope, phase=phase, tokens=tokens, context=context,
            sequences=sequences, primitives=primitives, recipes=recipes, lower=lower,
            event_limit=event_limit, primitive_table=primitive_table, resource_fusion=resource_fusion,
            admission_mode=admission_mode,
        )
    if scope != "serving":
        raise ModelingError(f"invalid_prediction_scope:{scope}")
    admit_iteration, admission = serving_admission(admission_mode, primitive_table, resource_fusion)
    if isinstance(case, Mapping) and "pools" in case:
        from mindie_agent.sim.prediction.disaggregated.serving import predict_pd
        pd_lower = lower
        if pd_lower is None:
            from mindie_agent.sim.hub.spine import CanonicalOriginSpine

            pd_lower = CanonicalOriginSpine.registered_serving_lowerer()
        pd_prediction: _PdPrediction = partial(predict_pd)
        pd_report = pd_prediction(case, primitives=primitives, recipes=recipes, submission=submission,
                          memory_policy=memory_policy, lower=pd_lower, trace_limit=trace_limit,
                          event_limit=event_limit, token_quotas=token_quotas,
                          primitive_table=primitive_table, resource_fusion=resource_fusion, admit_iteration=admit_iteration)
        if _is_pd_serving_report(pd_report):
            return _publish_service_admission(pd_report, admission)
        return pd_report
    serving_case: CaseSpec = parse_case(case)
    if serving_case.model.is_standalone_draft:
        raise ModelingError("draft_requires_target_model:attach_auxiliary_to_target;catalog_inspection_available")
    if lower is None:
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        lower = CanonicalOriginSpine.registered_serving_lowerer()
    if lower is None:
        raise ModelingError("clean_slate_frontend_lowerer_required")
    identifiers = [request.request_id for request in serving_case.workload.requests]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("request_ids_must_be_unique")
    quota = {str(key): max(0, int(value))
             for key, value in dict(token_quotas or {}).items()}
    unknown = sorted(set(quota) - set(identifiers))
    if unknown:
        raise ModelingError("token_quota_unknown_request:" + ",".join(unknown))
    memory = memory or Memory(serving_case, memory_policy)
    parallel = serving_case.runtime.parallel
    groups: list[list[RequestSpec]] = [[] for _ in range(parallel.dp)]
    chains: dict[int, int] = {}
    for index, request in enumerate(sorted(serving_case.workload.requests,
                                          key=_request_order)):
        replica = chains.setdefault(request.chain_id, index % parallel.dp) if request.chain_id else index % parallel.dp
        groups[replica].append(request)
    schedulers = [scheduler_factory(serving_case, group, memory, replica)
                  for replica, group in enumerate(groups)]
    if window:
        for scheduler in schedulers:
            for request_id, values in dict(window).items():
                state = scheduler.by_id.get(request_id)
                if state is None:
                    continue
                if "computed" in values:
                    state.computed = int(values["computed"])
                if "generated" in values:
                    state.generated = int(values["generated"])
                if "release_ms" in values:
                    state.release_ms = max(state.request.arrival_ms,
                                           float(values["release_ms"]))
    from .network.cost import CostModel

    programs: ExecutionProgramSelection
    if recipes is None:
        from .execution.leaf_replay import LeafReplayPrograms

        programs = LeafReplayPrograms(select_execution_programs(serving_case.runtime.kernels), serving_case)
    elif isinstance(recipes, Mapping):
        programs = select_callback_programs(recipes)
    else:
        programs = recipes
    table = ACTIVE_PRIMITIVE_TABLE.get() if primitive_table is None else primitive_table
    if table is None:
        table = _resolve_default_primitive_table(serving_case)
    bindings = ExecutionBindings.create(serving_case, programs, primitive_table=None if table is False else table)
    cost = CostModel(serving_case, primitives, hardware=bindings.hardware, primitive_table=bindings.primitive_table)
    execution = DeclaredGraphReplay(
        serving_case, cost, ledger=cost.ledger, submission=submission,
        trace_limit=event_limit, include_serving_io=True,
        include_submission=include_submission, memory_policy=memory.policy,
        memory=memory, bindings=bindings,
    )
    # A bounded summary ring (the default 256 rows) must not silently disable
    # exact physical-work coalescing.  A caller asking for a wider per-event
    # trace is a diagnostic request: keep the uncoalesced decomposition so the
    # published event rows stay one per declared program task.
    execution._compact_step = event_limit <= DEFAULT_EVENT_LIMIT
    execution.engine._compact_step = execution._compact_step
    if isinstance(execution.serving_io, ServingIO):
        execution.serving_io.record_events = event_limit > 0
    engine = execution.engine
    engine.now = min((r.arrival_ms for r in serving_case.workload.requests), default=0)
    run = run_cohort(
        serving_case, execution, schedulers, memory, lower,
        trace_limit=trace_limit, max_model_steps=max_model_steps,
        observer=observer, token_quotas=quota,
        selected_allocations=selected_allocations,
        selected_replica=memory_replica, selected_stage=memory_stage, admit_iteration=admit_iteration,
    )
    report = _serving_result(serving_case, execution, engine, schedulers, memory, cost, run,
                             quota=quota, event_limit=event_limit)
    return _publish_service_admission(report, admission)


class _ServingBoundaries(Protocol):
    def __call__(
        self, states: Sequence[Progress], slo: SloSpec, /, *, host_results: bool, client_delivery: bool,
    ) -> tuple[list[Report], Report]: ...


class _Summarize(Protocol):
    def __call__(
        self, rows: Sequence[Mapping[str, ReportValue]], slo: SloSpec, /, *, now_ms: float,
    ) -> Report: ...


def _row_order(row: Report) -> tuple[float, str]:
    arrival = row["arrival_ms"]
    request = row["request_id"]
    if not isinstance(arrival, (int, float)) or not isinstance(request, str):
        raise ModelingError("serving_row_order_invalid")
    return arrival, request


def _serving_result(
    case: CaseSpec, execution: DeclaredGraphReplay, engine: Engine, schedulers: Sequence[Scheduler],
    memory: Memory, cost: CostModel, run: _CohortRun, *, quota: _ReplicaQuota, event_limit: int,
) -> _ServingReport:
    iterations = run["iterations"]
    modes = run["modes"]
    scopes = run["scopes"]
    assembly = run["assembly"]
    scheduler_feedback = run["scheduler_feedback"]
    traces = run["traces"]
    serving_end = run["window_end"]
    states = [state for scheduler in schedulers for state in scheduler.states]
    boundaries_for: _ServingBoundaries = serving_boundaries
    summarize_rows: _Summarize = summarize
    io = execution.serving_io
    if not isinstance(io, ServingIO):
        raise ModelingError("serving_io_required")
    rows, boundaries = boundaries_for(
        states, case.slo, host_results=io.enabled,
        client_delivery=io.client_delivery_ms is not None)
    rows.sort(key=_row_order)
    metrics = summarize_rows(rows, case.slo, now_ms=serving_end)
    occurrences: list[Report] = []
    for prefix, item in list(io.batch_events.items())[:max(0, event_limit)]:
        entry: Report = {"prefix": prefix, "replica": item.get("replica")}
        event_keys: tuple[Literal[
            "schedule", "host_prepare", "input_ready", "output_ready",
            "d2h_ready", "host_result", "client_propagation",
        ], ...] = ("schedule", "host_prepare", "input_ready", "output_ready",
                   "d2h_ready", "host_result", "client_propagation")
        for key in event_keys:
            event = item.get(key)
            entry[key + "_ms"] = None if event is None else event.time
        entry["deliveries_ms"] = {
            request: event.time for request, event in item.get("deliveries", {}).items()}
        occurrences.append(entry)
    stopped = run["stop_reason"] in {"max_model_steps", "token_quota"}
    memory_report: Callable[[], Report] = memory.to_dict
    coverage = model_coverage(case.model)
    return {
        "schema": "mindie-sim.predict/2",
        "model_coverage": coverage["model_coverage"],
        "unmodeled_features": coverage["unmodeled_features"],
        "degraded_submodules": coverage["degraded_submodules"],
        "prediction_scope": coverage["prediction_scope"],
        "status": ("incomplete" if stopped
                   else "modeled" if all(row["status"] == "served" for row in rows)
                   else "infeasible"),
        "execution_status": ("incomplete" if stopped
                             else "completed" if all(row["status"] == "served" for row in rows)
                             else "blocked"),
        "metrics": metrics, "requests": rows, "memory": memory_report(),
        "metric_boundaries": boundaries,
        "throughput_window_boundary": "legacy_scheduler_completion",
        "execution": {**execution.summary(),
                      "runtime_uid": _runtime_identity(case),
                      "iterations": iterations,
                      "iteration_modes": modes, "graph_scopes": scopes,
                      "assembly": assembly, "cohort_stop": run["stop_reason"],
                      "model_steps": run["model_steps"],
                      "logical_steps": run["logical_steps"],
                      "scheduler_feedback": scheduler_feedback,
                      "token_quotas": dict(quota)},
        "parameters": cost.summary(),
        "assumptions": {
            "speculative_acceptance": {key: policy.basis for scheduler in schedulers
                                      for key, policy in scheduler.drafts.items()},
        },
        "traces": traces, "events": list(engine.trace),
        "framework_occurrences": occurrences,
        "operator_selection_summary": run["operator_selection_summary"],
        "plan": {"model": plain_json_value(case.model.to_dict()), "runtime": plain_json_value(_runtime_snapshot(case)),
                 "machine": plain_json_value(project_json(case.machine.to_dict()))},
        "metric_boundary": "device_token_commit",
    }


def _is_pd_serving_report(report: _PdPredictionResult) -> TypeGuard[_PdServingReport]:
    return "metrics" in report


def _publish_service_admission(
    report: _ServingReport | _PdServingReport, identities: set[AdmissionIdentity],
) -> PredictionResult:
    if len(identities) == 1:
        mode, tier, digest = next(iter(identities))
        report["admission_mode"] = mode
        report["provenance_tier"] = tier
        report["ledger_sha256"] = digest
    return report


def run_service_replay(
    case: _CaseInput, replay: ReplayOptions, /, **options: Unpack[_ServingOptions],
) -> PredictionResult:
    from .evaluation import ACTIVE_DEADLINE_MONO, check_active_deadline

    admission_mode = options.setdefault("admission_mode", SimulationAdmissionMode.CERTIFIED_SHIPPING)
    if isinstance(case, OnboardingGapLedger) or str(admission_mode) == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    if any(value is not None for value in (options.get("phase"), options.get("tokens"),
                                           options.get("context"), options.get("sequences"))):
        raise ModelingError("service_replay_requires_serving_workload")
    if replay.isolated:
        raise ModelingError("service_replay_requires_shared_execution")
    if not isinstance(case, Mapping) or "pools" not in case:
        case = parse_case(case)
        if (
            case.runtime.stack_context.scenario_declared.present
            and not case.runtime.stack_context.scenario_declared.value
        ):
            from mindie_agent.sim.schema.scenario_contracts import missing_scenario_error

            raise missing_scenario_error(("prompt_tokens", "output_tokens"))
    token = ACTIVE_DEADLINE_MONO.set(replay.deadline_mono if replay.deadline_mono.present else ACTIVE_DEADLINE_MONO.get())
    try:
        check_active_deadline()
        return predict(case, scope="serving", event_limit=replay.event_limit, **options)
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


class _PredictionEntry(Protocol):
    def __call__(self, *args: _CaseInput, **kwargs: Unpack[_PredictionOptions]) -> PredictionResult: ...


def simulate_service(*args: _CaseInput, **kwargs: Unpack[_PredictionOptions]) -> PredictionResult:
    """Production cohort-loop entry over the shared predict/run_cohort path."""
    entry: _PredictionEntry = partial(predict)
    result = entry(*args, **kwargs)
    result["production_entry"] = "simulate_service"
    return result


__all__ = ["predict", "simulate_service", "run_cohort", "run_service_replay"]
