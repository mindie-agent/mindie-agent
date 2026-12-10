# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Prefill and decode serving on the shared Engine.

[Role] Orchestrate prefill, destination admission, cache handoff and decode.
[Invariants] Destination capacity is reserved before transfer. Source state stays live
  through completion.
[Timeouts & Locks] Simulation advances finite requests and active transfers without
  external waits.
[Side-Effect Policy] Owns and mutates the per-run serving state.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.coverage import combine_coverage
from mindie_agent.sim.ir import FirstTokenCommitBoundary
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.ir.workload_distribution import HandoffDemand
from mindie_agent.sim.prediction.capacity.contracts import MemoryPolicy
from mindie_agent.sim.prediction.evaluation import ExecutionProgramSelection, ReportValue
from mindie_agent.sim.prediction.frontend.driver import Frontend, attention_policy_from_fields
from mindie_agent.sim.prediction.operator_analysis import normalize_moe_route_for_lowering
from mindie_agent.sim.prediction.program.binding import Recipe
from mindie_agent.sim.prediction.program.catalog import submit_pipeline_catalog
from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.prediction.runtime.host_submission import DispatchInterval, SubmissionPolicy
from mindie_agent.sim.prediction.scheduler.batching import Scheduler
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case, Software, reject_diagnostic_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue, project_json, wire_mapping
from mindie_agent.sim.schema.model import RequestSpec, SloSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import PdKvTransferSpec
from mindie_agent.sim.schema.step import NS_PER_MS
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..capacity import Memory
from ..engine import Engine, Event
from ..evaluation import check_active_deadline, context_for
from ..execution import serving_admission
from ..execution.dispatch import _DeliveryPolicy, cohorts, submit_batch
from ..graph_analysis import DeclaredGraphReplay, _wire_value
from ..network.metrics import serving_boundaries, summarize
from ..pd_connector import PDConnector, PDHandoff
from ..runtime.host_submission import ScheduledIteration
from ..structure import parse_case
from .handoff import (
    PlaneBases,
    PublishedRows,
    _pd_handoff_binding,
    _pending_release_targets,
    _register_consumer_release,
    _summarize_unique_logical_handoff_bytes,
    compute_expected_pd_handoff_demand,
    pd_destination_rank_offset,
)

#: Bounded default diagnostic trace sizes for the direct PD entry.
DEFAULT_PD_TRACE_LIMIT = 2
DEFAULT_PD_EVENT_LIMIT = 256


_PdExecution = Mapping[str, DeclaredGraphReplay]
_Cases = Mapping[str, Case]
_Memory = Mapping[str, Memory]
_Schedulers = Mapping[str, Sequence[Scheduler]]
if TYPE_CHECKING:
    from ..body_evaluation import _BodyReport, _PdBodyReport


_Placement = Mapping[tuple[str, str], int]
_Flights = dict[tuple[str, int], ScheduledIteration]
_Releases = dict[str, dict[int, Event]]
_ConsumerCallbacks = dict[tuple[str, int], Callable[[], None]]
_Counts = dict[str, int]
_Report = dict[str, "ReplayValue"]
_PdPredictionResult: TypeAlias = "_Report | _BodyReport | _PdBodyReport"
_RankLocations = Mapping[str, Mapping[int, tuple[int, int, int]]]


_SourceReleases = dict[str, Event]


@dataclass(frozen=True, slots=True)
class _HandoffRecord:
    request_id: str
    transport: Event
    report: _Report
    wire_complete: Event | None = None
    source_release: Event | None = None


class _DeclaredBatchReplay:
    """Expose the eager replay surface used by shared batch submission."""

    lazy_frontier = False
    _prev_add_topology: Sequence[OpSpec] | None = None

    @property
    def legacy_diagnostics(self) -> bool:
        return False

    def __init__(self, replay: DeclaredGraphReplay) -> None:
        self.engine = replay.engine
        self.namespace = replay.namespace
        self.offload_policy = replay.offload_policy
        self.readiness_report: JsonValue = replay.readiness_report or {}
        self.on_operator = replay.on_operator
        self.serving_io: _DeliveryPolicy = replay.serving_io
        self.add = replay.add
        self.add_group = replay.add_group
        self.prepare_next = replay.prepare_next


def _isolated_submission_supported(case: Case, execution: DeclaredGraphReplay) -> bool:
    if not case.runtime.submission:
        return True
    policy = execution.submission
    # A sealed origin already prices its kernel and capture dispatch. Only
    # iteration-boundary latency can be added independently of that replay.
    return not (
        policy.device_only or policy.kernel_launch_ms.present or policy.graph_replay_ms.present
        or policy.framework_dispatch_ms.value_or(0.0) or policy.graph_replay_host_ms
        or policy.piecewise_sync_ms
    )


def _has_cross_replica_stars(execution: DeclaredGraphReplay) -> bool:
    """Detect active STARS controllers shared by independent replicas."""
    replicas_by_queue: dict[int, set[int]] = defaultdict(set)
    for (replica, _stage), entries in execution.stars_queues.items():
        for _, queue in entries:
            replicas_by_queue[id(queue)].add(replica)
    return any(len(replicas) > 1 for replicas in replicas_by_queue.values())


def _replay_basis(isolated: int, shared: int, isolated_basis: str) -> str:
    if not isolated:
        return "shared_engine"
    return "mixed" if shared else isolated_basis


def _endpoint_execution(execution: DeclaredGraphReplay, memory: Memory | None, pool: str) -> Memory:
    """Attach the endpoint's own T08 ledger to its real T04 tasks.

    T04's per-task entry is ``Engine.submit(memory=...)``: every
    ``DeclaredGraphReplay.add`` path forwards ``self.memory`` there,
    so each endpoint's scheduler and replay submit to the same T08 ledger
    while sharing one Engine.  ``Engine.bind_memory`` intentionally keeps one
    *default* ledger; binding a second replay with a differing default
    would replace that process-wide slot, so PD passes ``memory=None`` at
    construction and binds the endpoint ledger here.  This replaces the old
    name-prefix router and its decode default.
    """
    if memory is None:
        raise ModelingError("pd_endpoint_memory_required:" + pool)
    execution.memory = memory
    return memory


def _memory_binding_report(engine: Engine, memory: _Memory, execution: _PdExecution) -> _Report:
    """Expose the real per-endpoint ledgers without a name router or default."""
    grant_counts = {name: len(ledger.grant_records) for name, ledger in memory.items()}
    return {
        "engine": id(engine),
        "same_engine": all(pool.engine is engine for pool in execution.values()),
        "pools": {name: id(ledger) for name, ledger in memory.items()},
        "executions": {name: id(pool.memory)
                       for name, pool in execution.items()},
        "bound": {name: execution[name].memory is memory[name]
                  for name in memory},
        "name_router": False,
        "default_ledger": id(engine.memory.value) if engine.memory.present else None,
        "budget_versions": {name: ledger.budget_version
                            for name, ledger in memory.items()},
        "grant_records": grant_counts,
    }


def _pd_cases(raw: Mapping[str, ReplayValue], *, apply_defaults: bool) -> dict[str, Case]:
    pools = wire_mapping(project_json(raw["pools"]), "pd_pools_required")
    common = {key: value for key, value in raw.items() if key not in {"pools", "connector"}}
    cases = {name: parse_case({**common, **wire_mapping(pools[name], f"pd_{name}_pool_required"), "model": raw["model"], "workload": raw["workload"]})
             for name in ("prefill", "decode")}
    for name, case in cases.items():
        reject_diagnostic_case(case)
        entries = tuple((key, value) for key, value in case.runtime.metadata if key != "deployment_role") + (
            ("deployment_role", f"pd_{name}"),
        )
        cases[name] = normalize_moe_route_for_lowering(
            replace(case, runtime=replace(case.runtime, metadata=entries))
        )
    if apply_defaults:
        from ..body_defaults import service_program_defaults, serving_recipe_inventory

        defaults: Callable[[Case], Case] = service_program_defaults
        inventory: Callable[[Case], Case] = serving_recipe_inventory
        cases = {name: inventory(defaults(case)) for name, case in cases.items()}
    return cases


def _completed_handoff_records(
    records: Sequence[_HandoffRecord], first_itl: Mapping[str, float], connector: PDConnector,
) -> list[_Report]:
    return [
        record.report | {"complete_ms": record.transport.time,
                         "consumer_ready_ms": record.transport.time,
                         "transport_complete_ms": record.wire_complete.time if record.wire_complete is not None else None,
                         "source_release_ms": record.source_release.time if record.source_release is not None else None,
                         "transfer_start_ms": connector.handoff_start_ms(record.request_id),
                         "transfer_service_lower_bound_ms": connector.handoff_service_bound_ms(record.request_id),
                         "first_decode_itl_ms": first_itl.get(record.request_id)}
        for record in records
    ]


def _pd_slo(cases: _Cases) -> SloSpec:
    prefill, decode = cases["prefill"].slo, cases["decode"].slo
    return replace(prefill, tpot_ms=decode.tpot_ms, itl_ms=decode.itl_ms or prefill.itl_ms)


IsolatedStep: TypeAlias = Callable[[Case, RequestView], EvaluatedOriginReceipt]
ReplayValue: TypeAlias = (
    JsonNull | bool | int | float | str | Sequence["ReplayValue"] | Mapping[str, "ReplayValue"] | Mapping[int, "ReplayValue"] | None
)


class PdReplayOptions(TypedDict, total=False):
    primitives: PrimitiveStore | None
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None
    submission: SubmissionPolicy | None
    memory_policy: MemoryPolicy | None
    lower: Frontend | None
    trace_limit: int
    event_limit: int
    scope: str
    phase: str | None
    tokens: int | None
    context: int | None
    sequences: int | None
    published: PublishedRows | None
    token_quotas: Mapping[str, int] | None
    primitive_table: PrimitiveTable | Literal[False] | None
    resource_fusion: bool
    handoff_demands: dict[str, HandoffDemand] | None
    first_token_boundary: FirstTokenCommitBoundary
    rank_nodes: tuple[tuple[int, int], ...]
    max_concurrency: int | None
    evaluate_isolated_prefill: IsolatedStep | None
    evaluate_isolated_decode: IsolatedStep | None
    rank_endpoints: tuple[tuple[int, float | None, str | None], ...]
    admit_iteration: Callable[[Case, Mapping[int, IterationPlan]], None] | None
    admission_mode: SimulationAdmissionMode
    transfer_spec: PdKvTransferSpec | None


def predict_pd(raw: Mapping[str, ReportValue], *,
               primitives: PrimitiveStore | None = None,
               recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
               submission: SubmissionPolicy | None = None, memory_policy: MemoryPolicy | None = None,
               lower: Frontend | None = None, trace_limit: int = DEFAULT_PD_TRACE_LIMIT,
               event_limit: int = DEFAULT_PD_EVENT_LIMIT, scope: str = "serving", phase: str | None = None,
               tokens: int | None = None, context: int | None = None, sequences: int | None = None,
               published: PublishedRows | None = None,
               token_quotas: Mapping[str, int] | None = None,
               primitive_table: PrimitiveTable | Literal[False] | None = None, resource_fusion: bool = True,
               handoff_demands: dict[str, HandoffDemand] | None = None,
               first_token_boundary: FirstTokenCommitBoundary = "prefill_commit",
               rank_nodes: tuple[tuple[int, int], ...] = (), max_concurrency: int | None = None,
               evaluate_isolated_prefill: IsolatedStep | None = None, evaluate_isolated_decode: IsolatedStep | None = None,
               rank_endpoints: tuple[tuple[int, float | None, str | None], ...] = (),
               admit_iteration: Callable[[Case, Mapping[int, IterationPlan]], None] | None = None,
               admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
               transfer_spec: PdKvTransferSpec | None = None) -> _PdPredictionResult:
    # The direct PD entry enforces the same structural timing gate as predict.
    from ..network.unmodeled_gate import assert_timing_supported
    assert_timing_supported(wire_mapping(project_json(raw), "pd_case_mapping_required"), entry="predict")
    has_geometry = any(v is not None for v in (phase, tokens, context, sequences))
    if scope in {"body", "model"} or (scope == "serving" and has_geometry):
        from mindie_agent.sim.prediction.body_evaluation import predict_body
        resolved_scope = "model" if scope == "model" else "body"
        return predict_body(
            raw, scope=resolved_scope, phase=phase, tokens=tokens, context=context,
            sequences=sequences, primitives=primitives, recipes=recipes,
            lower=lower, event_limit=event_limit, primitive_table=primitive_table,
            resource_fusion=resource_fusion, admission_mode=admission_mode,
        )
    if scope != "serving":
        raise ModelingError(f"invalid_prediction_scope:{scope}")
    if first_token_boundary not in ("prefill_commit", "post_handoff_commit"):
        raise ModelingError(f"invalid_first_token_boundary:{first_token_boundary}")
    cases = _pd_cases(raw, apply_defaults=recipes is None)
    if admit_iteration is None:
        admit_iteration, _ = serving_admission(admission_mode, primitive_table, resource_fusion)
    if cases["prefill"].model.is_standalone_draft:
        raise ModelingError("draft_requires_target_model:attach_auxiliary_to_target;catalog_inspection_available")
    identifiers = [r.request_id for r in cases["prefill"].workload.requests]
    if len(identifiers) != len(set(identifiers)):
        raise ModelingError("request_ids_must_be_unique")
    quota = {str(key): max(0, int(value))
             for key, value in dict(token_quotas or {}).items()}
    unknown = sorted(set(quota) - set(identifiers))
    if unknown:
        raise ModelingError("token_quota_unknown_request:" + ",".join(unknown))
    offset = pd_destination_rank_offset(cases["prefill"], cases["decode"])
    nodes = dict(rank_nodes)
    if not nodes:
        nodes = {die.rank: die.node for die in cases["prefill"].machine.dies}
        decode_nodes = {die.rank + offset: die.node for die in cases["decode"].machine.dies}
        node_offset = max(nodes.values()) + 1 if set(nodes.values()).intersection(decode_nodes.values()) else 0
        nodes.update((rank, node + node_offset) for rank, node in decode_nodes.items())
    connector_raw = wire_mapping(project_json(raw["connector"]), "pd_connector_mapping_required")
    connector = PDConnector(connector_raw, nodes=nodes, rank_endpoints=rank_endpoints, transfer_spec=transfer_spec)
    engine = Engine(
        (), trace_limit=event_limit, accel_eager_attach=event_limit == 0,
        pipeline_catalog_submitter=Slot.of(submit_pipeline_catalog),
    )
    engine._compact_step = event_limit == 0
    engine._limit_periodic_graph_snapshots = True
    memory = {name: Memory(case, memory_policy) for name, case in cases.items()}
    client_declared = [case.runtime.serving_io.get("client_delivery_ms") is not None
                       for case in cases.values()]
    if any(client_declared) and not all(client_declared):
        raise ModelingError("pd_client_delivery_boundary_requires_both_pool_declarations")
    handoff_demands = dict(handoff_demands or {})
    if set(handoff_demands).difference(identifiers):
        raise ModelingError("pd_handoff_demand_unknown_request")
    client_tails: dict[str, Event] = {}
    evals = {
        name: context_for(
            case, None, recipes, primitives, primitive_table=primitive_table,
        )
        for name, case in cases.items()
    }
    from ..frontend.leaf_replay import LeafReplayPrograms

    execution = {
        name: DeclaredGraphReplay(
            cases[name], evaluation.cost, ledger=evaluation.cost.ledger,
            bindings=evaluation.bindings, evaluation=evaluation,
            recipes=(LeafReplayPrograms(evaluation.programs_for(cases[name]), cases[name])
                     if recipes is None else evaluation.bindings.recipes),
            submission=submission, engine=engine, namespace=name + ":",
            include_serving_io=True, client_tails=client_tails,
            memory_policy=memory[name].policy,
        )
        for name, evaluation in evals.items()
    }
    for name in cases:
        _endpoint_execution(execution[name], memory[name], name)
    lowerers = {name: lower or Frontend(
                    attention_policy=attention_policy_from_fields(case.runtime.attention_policy),
                    resource_fusion=resource_fusion)
                for name, case in cases.items()}
    schedulers: dict[str, list[Scheduler]] = {}
    placement: dict[tuple[str, str], int] = {}
    fleet_admitted: set[str] = set()
    for name, case in cases.items():
        groups: list[list[RequestSpec]] = [[] for _ in range(case.runtime.parallel.dp)]
        chain_placement: dict[int, int] = {}
        for index, request in enumerate(case.workload.requests):
            replica = chain_placement.setdefault(request.chain_id, index % len(groups)) if request.chain_id else index % len(groups)
            groups[replica].append(request)
            placement[name, request.request_id] = replica
        def eligible(state: Progress, pool: str = name) -> bool:
            return state.location == pool and (
                pool == "decode" or max_concurrency is None
                or state.request.request_id in fleet_admitted
            )

        schedulers[name] = [Scheduler(case, group, memory[name], replica, eligible=eligible,
                                      handoff_after_prefill=name == "prefill")
                            for replica, group in enumerate(groups)]
    states = [state for scheduler in schedulers["prefill"] for state in scheduler.states]
    shared = {state.request.request_id: state for state in states}
    for scheduler in schedulers["decode"]:
        scheduler.states = [shared[state.request.request_id] for state in scheduler.states]
        scheduler.by_id = {state.request.request_id: state for state in scheduler.states}
        successors: Mapping[str, Progress] = scheduler.successors
        scheduler.successors = {key: shared[value.request.request_id] for key, value in successors.items()}
    engine.now = min((r.request.arrival_ms for r in states), default=0)
    slo = _pd_slo(cases)
    first_itl: dict[str, float] = {}
    rank_locations: dict[str, dict[int, tuple[int, int, int]]] = {}
    for name, pool in execution.items():
        ranks: dict[int, tuple[int, int, int]] = {}
        for (replica, stage), dies in pool.stage_dies.items():
            for rank_index, die in enumerate(dies):
                if die.rank in ranks:
                    raise ModelingError(f"pd_duplicate_physical_port:{name}:{die.rank}")
                ranks[die.rank] = (replica, stage, rank_index)
        rank_locations[name] = ranks
    prefill_case = cases["prefill"]
    prefill_runtime = prefill_case.runtime
    prefill_cap = min(
        prefill_runtime.max_num_batched_tokens,
        prefill_runtime.max_num_input_tokens.value_or(0) or prefill_runtime.max_num_batched_tokens,
    )
    isolated_prefill = (
        evaluate_isolated_prefill is not None
        and lower is None and recipes is None and primitives is None and submission is None
        and primitive_table is None and memory_policy is None and resource_fusion
        and published is None and not handoff_demands and not prefill_runtime.serving_io
        and _isolated_submission_supported(prefill_case, execution["prefill"])
        and not _has_cross_replica_stars(execution["prefill"])
        and not prefill_runtime.async_scheduling and execution["prefill"].offload_policy is None
        and any(len(group) == 1 for group in cohorts(prefill_runtime.parallel, prefill_case.machine))
        and all(r.prompt_tokens - r.prefix_tokens <= prefill_cap for r in prefill_case.workload.requests)
    )
    decode_case = cases["decode"]
    isolated_decode = (
        evaluate_isolated_decode is not None and isolated_prefill and not quota
        and not decode_case.runtime.serving_io
        and _isolated_submission_supported(decode_case, execution["decode"])
        and not _has_cross_replica_stars(execution["decode"])
        and not decode_case.runtime.async_scheduling and execution["decode"].offload_policy is None
        and any(len(group) == 1 for group in cohorts(decode_case.runtime.parallel, decode_case.machine))
    )
    isolated_steps: dict[str, IsolatedStep] = {}
    if isolated_prefill and evaluate_isolated_prefill is not None:
        isolated_steps["prefill"] = evaluate_isolated_prefill
    if isolated_decode and evaluate_isolated_decode is not None:
        isolated_steps["decode"] = evaluate_isolated_decode
    peak_batch = dict.fromkeys(cases, 0)
    isolated_counts = dict.fromkeys(cases, 0)
    shared_counts = dict.fromkeys(cases, 0)
    serving_end, iterations, handoffs, handoff_bytes, handoff_records, traces, stop_reason, peak_active = _run_pd_loop(
        cases, engine, connector, memory, execution, lowerers, schedulers,
        states, shared, placement, client_tails, published, trace_limit,
        quota=quota, first_token_boundary=first_token_boundary, first_itl=first_itl,
        handoff_demands=handoff_demands, rank_locations=rank_locations, rank_offset=offset,
        fleet_admitted=fleet_admitted, max_concurrency=max_concurrency, peak_batch=peak_batch,
        isolated_steps=isolated_steps, isolated_counts=isolated_counts, shared_counts=shared_counts,
        admit_iteration=admit_iteration)
    rows, boundaries = serving_boundaries(
        states, slo,
        host_results=any(pool.serving_io.enabled for pool in execution.values()),
        client_delivery=all(client_declared))
    rows = [row | {"first_decode_itl_ms": first_itl.get(str(row["request_id"]))} for row in rows]
    status = (
        "incomplete" if stop_reason == "token_quota"
        else "modeled" if all(state.finish_ms is not None for state in states)
        else "infeasible"
    )
    memory_reports: dict[str, dict[str, PlainJsonValue]] = {
        name: ledger.to_dict() for name, ledger in memory.items()
    }
    coverage = combine_coverage(case.model for case in cases.values())
    return {
        "schema": "mindie-sim.predict/2", "deployment": "disaggregated",
        "model_coverage": coverage["model_coverage"],
        "unmodeled_features": coverage["unmodeled_features"],
        "degraded_submodules": coverage["degraded_submodules"],
        "prediction_scope": coverage["prediction_scope"],
        "status": status,
        "metrics": summarize(rows, slo, now_ms=serving_end),
        "metric_boundaries": boundaries, "first_token_boundary": first_token_boundary,
        "throughput_window_boundary": "legacy_scheduler_completion",
        "requests": rows, "memory": memory_reports,
        "execution": {**engine.summary(), "iterations": iterations,
                      "cohort_stop": stop_reason, "token_quotas": dict(quota),
                      "handoffs": handoffs, "handoff_bytes": handoff_bytes,
                      "connector": connector.summary(),
                      "memory_binding": _memory_binding_report(engine, memory, execution),
                      "pd_handoffs": _completed_handoff_records(handoff_records, first_itl, connector),
                      "peak_active_requests": peak_active,
                      "peak_batch_per_dp": peak_batch,
                      "prefill_replay_basis": _replay_basis(
                          isolated_counts["prefill"], shared_counts["prefill"], "isolated_origin_step"),
                      "decode_replay_basis": _replay_basis(
                          isolated_counts["decode"], shared_counts["decode"], "first_and_tail_origin_steps"),
                      "submission": {
                          name: pool.submission_summary(isolated=bool(isolated_counts[name] and not shared_counts[name]))
                          for name, pool in execution.items()
                      },
                      "serving_io": {name: pool.serving_io.summary()
                                     for name, pool in execution.items()},
                      "step_summary": {name: pool.step_summary.to_dict()
                                       for name, pool in execution.items()},
                      "transfer_layout": "destination_shards"},
        "traces": traces, "events": [{key: _wire_value(value) for key, value in event.items()} for event in engine.trace], "metric_boundary": "device_token_commit",
    }


def _schedule_pd_pools(
    cases: _Cases, engine: Engine, memory: _Memory, execution: _PdExecution,
    lowerers: Mapping[str, Frontend], schedulers: _Schedulers, states: Sequence[Progress],
    flights: _Flights, consumer_release: _Releases, consumer_registered: set[tuple[str, int]],
    consumer_callbacks: _ConsumerCallbacks, iterations: int, quota: Mapping[str, int], *,
    isolated_steps: Mapping[str, IsolatedStep], peak_batch: _Counts,
    isolated_counts: _Counts, shared_counts: _Counts,
    admit_iteration: Callable[[Case, Mapping[int, IterationPlan]], None] | None,
) -> int:
    from ..execution.serving_io import _quota_scope

    for name, case in cases.items():
        for group in cohorts(case.runtime.parallel, case.machine):
            if any((name, replica) in flights for replica in group):
                continue
            pending_release = any(
                state.location in {"waiting_transfer", "transferring"}
                and not state.done for state in states
            )
            with _quota_scope(schedulers[name], quota):
                plans = {
                    r: schedulers[name][r].schedule(
                        engine.now,
                        defer_capacity_failure=name == "prefill" and pending_release,
                    )
                    if not schedulers[name][r].done else None
                    for r in group
                }
            active_plans = [(replica, plan) for replica, plan in plans.items() if plan is not None]
            if not active_plans:
                _submit_pd_retirements(
                    name, group, schedulers, memory, execution,
                    engine, flights, iterations,
                )
                continue
            peak_batch[name] = max(peak_batch[name], *(len(plan.requests) for _, plan in active_plans))
            replica, plan = active_plans[0]
            # Idle peers still participate in a coupled replica group's collectives.
            if (name in isolated_steps and len(group) == 1 and len(plan.requests) == 1
                    and plan.requests[0].samples):
                view = plan.requests[0]
                next_runtime: Callable[[IterationPlan], Software] = schedulers[name][replica].next_runtime
                runtime = next_runtime(plan)
                if admit_iteration is not None:
                    admit_iteration(case, dict(active_plans))
                origin = isolated_steps[name](replace(case, runtime=runtime), view)
                steps = {replica: execution[name].submit_isolated_step(plan, view, origin, replica=replica)}
                isolated_counts[name] += len(steps)
            else:
                steps = submit_batch(
                    case, {rep: schedulers[name][rep] for rep in plans}, plans, _DeclaredBatchReplay(execution[name]),
                    lowerers[name], engine.now, admit_iteration=admit_iteration,
                )
                shared_counts[name] += len(steps)
            flights.update({(name, replica): step for replica, step in steps.items()})
            if name == "decode":
                _bind_pd_decode_consumer_releases(
                    engine, steps, consumer_release,
                    consumer_registered, consumer_callbacks,
                )
            iterations += len(steps)
    return iterations


def _bind_pd_decode_consumer_releases(
    engine: Engine, steps: Mapping[int, ScheduledIteration], consumer_release: _Releases,
    consumer_registered: set[tuple[str, int]], consumer_callbacks: _ConsumerCallbacks,
) -> None:
    for replica in steps:
        step = steps[replica]
        for request in step.commits:
            pending = {
                rank: release
                for rank, release in (consumer_release.get(request) or {}).items()
                if not release.done and (request, rank) not in consumer_registered
            }
            consumer_registered.update((request, rank) for rank in pending)
            def on_consumer(rank: int, request_id: str = request) -> Callable[[], None] | None:
                return consumer_callbacks.get((request_id, rank))

            _register_consumer_release(engine, request, pending, step.device_complete, on_consumer=on_consumer)


def _run_pd_loop(
    cases: _Cases, engine: Engine, connector: PDConnector, memory: _Memory, execution: _PdExecution,
    lowerers: Mapping[str, Frontend], schedulers: _Schedulers, states: Sequence[Progress],
    shared: Mapping[str, Progress], placement: _Placement, client_tails: Mapping[str, Event],
    published: PublishedRows | None, trace_limit: int, *, first_token_boundary: FirstTokenCommitBoundary,
    first_itl: dict[str, float], handoff_demands: Mapping[str, HandoffDemand], rank_locations: _RankLocations,
    rank_offset: int, quota: Mapping[str, int] | None = None, fleet_admitted: set[str],
    max_concurrency: int | None, isolated_steps: Mapping[str, IsolatedStep], peak_batch: _Counts,
    isolated_counts: _Counts, shared_counts: _Counts,
    admit_iteration: Callable[[Case, Mapping[int, IterationPlan]], None] | None,
) -> tuple[float, int, int, int, list[_HandoffRecord], list[_Report], str, int]:
    from ..execution.serving_io import _quota_boundary, _quota_exhausted, _quota_scope

    quota = dict(quota or {})

    def release_order(state: Progress) -> tuple[float, str]:
        return state.release_ms, state.request.request_id

    flights: _Flights = {}
    transfers: dict[str, Event] = {}
    traces: list[_Report] = []
    # Real event handles for the three distinct PD boundaries.  They are not
    # fabricated sleeps: source is the prefill device-complete event, grant is
    # the decode admission event, and release is resolved by the first actual
    # decode batch that consumes the handoff.
    source_ready: dict[str, Event] = {}
    consumer_release: _Releases = {}
    consumer_callbacks: _ConsumerCallbacks = {}
    source_releases: _SourceReleases = {}
    consumer_registered: set[tuple[str, int]] = set()
    handoff_records: list[_HandoffRecord] = []
    handoff_bytes, handoffs, iterations = 0, 0, 0
    stop_reason = "drained"
    peak_active = 0

    while True:
        check_active_deadline()
        real_done = all(state.done for state in states)
        terminal_handoff_pending = any(
            state.location in {"waiting_transfer", "transferring"}
            and state.generated == state.request.output_tokens and not state.done
            for state in states
        )
        quota_reached = _quota_boundary(schedulers["prefill"], quota) and not terminal_handoff_pending
        if (real_done or quota_reached) and not flights and not transfers:
            stop_reason = "drained" if real_done else "token_quota"
            break
        # Admit to the destination before making any external cache service
        # ready. Waiting transfers retain source ownership and exert backpressure.
        if not quota_reached:
            if max_concurrency is not None:
                active = {state.request.request_id for state in states
                          if not state.done and state.admission_ms is not None}
                slots = max_concurrency - len(active)
                pending = sorted(
                    (state for state in states if not state.done and state.admission_ms is None
                     and math.isfinite(state.release_ms)),
                    key=release_order,
                )
                fleet_admitted.clear()
                fleet_admitted.update(active)
                fleet_admitted.update(state.request.request_id for state in pending[:slots])
            for state in states:
                terminal = state.generated == state.request.output_tokens
                if (state.done or state.location != "waiting_transfer"
                        or (_quota_exhausted(state, quota) and not terminal)):
                    continue
                request = state.request.request_id
                volume = _admit_pd_handoff(
                    state, request, cases, engine, connector, memory, execution,
                    schedulers, placement, published, source_ready, consumer_release,
                    consumer_callbacks, source_releases,
                    transfers, handoff_records, handoff_demands.get(request), rank_locations,
                    rank_offset, terminal=terminal)
                if volume is not None:
                    handoff_bytes += volume
                    handoffs += 1
            iterations = _schedule_pd_pools(
                cases, engine, memory, execution, lowerers, schedulers, states,
                flights, consumer_release, consumer_registered, consumer_callbacks,
                iterations, quota, isolated_steps=isolated_steps, peak_batch=peak_batch,
                isolated_counts=isolated_counts, shared_counts=shared_counts, admit_iteration=admit_iteration,
            )
        peak_active = max(peak_active, sum(not state.done and state.admission_ms is not None for state in states))
        arrivals = []
        if not quota_reached:
            with _quota_scope(schedulers["prefill"], quota):
                arrivals = [time for name, group in schedulers.items() for replica, scheduler in enumerate(group)
                            if (name, replica) not in flights if (time := scheduler.next_arrival(engine.now)) is not None]
        horizon = min(arrivals, default=math.inf)
        targets = (tuple(s.completion for s in flights.values())
                   + tuple(transfers.values())
                   + tuple(tail for tail in client_tails.values() if not tail.done)
                   + _pending_release_targets(memory))
        if not targets:
            if math.isfinite(horizon):
                engine.advance(horizon=horizon)
                engine.now = horizon
                continue
            stop_reason = "blocked"
            for state in states:
                if not state.done:
                    state.reason = "decode_destination_capacity"
                    for name in cases:
                        memory[name].release(placement[name, state.request.request_id], state.request.request_id)
            break
        engine.advance(until=targets, horizon=horizon)
        for key, step in list(flights.items()):
            completed_ms = step.completion.time
            if completed_ms is None:
                continue
            name, replica = key
            scheduler = schedulers[name][replica]
            commits = {request: _resolved_ms(event) for request, event in step.commits.items()}
            if name == "decode":
                for request, commit_ms in commits.items():
                    first_commit = shared[request].first_token_ms
                    if shared[request].generated == 1 and first_commit is not None:
                        first_itl[request] = commit_ms - first_commit
            # Keep prefill ownership and chain dependencies live through terminal handoff.
            terminal_requests = {}
            if name == "prefill" and first_token_boundary == "post_handoff_commit":
                for request in commits:
                    state = shared[request]
                    if state.request.output_tokens == 1:
                        terminal_requests[request] = state.request
                        state.request = replace(state.request, output_tokens=state.request.output_tokens + 1)
            try:
                scheduler.commit(completed_ms, commits)
            finally:
                for request, original in terminal_requests.items():
                    shared[request].request = original
            if name == "prefill":
                for request in step.commits:
                    source_ready.setdefault(request, step.device_complete)
                for state in scheduler.states:
                    if not state.done and state.first_token_ms is not None and state.location == "prefill":
                        state.location = "waiting_transfer"
            if step.mode != "retire" and len(traces) < trace_limit:
                traces.append({"pool": name, **{key: _wire_value(value) for key, value in step.to_dict().items()},
                               **_iteration_endpoints_ns(step)})
            del flights[key]
        for request, event in list(transfers.items()):
            if event.done:
                # An empty handoff has no per-rank read to release the source.
                if request not in source_releases:
                    memory["prefill"].release(
                        placement["prefill", request], request)
                state = shared[request]
                if first_token_boundary == "post_handoff_commit":
                    handoff_ms = _resolved_ms(event)
                    first_ms = state.first_token_ms
                    state.first_token_ms = state.last_token_ms = max(first_ms, handoff_ms) if first_ms is not None else handoff_ms
                state.location = "decode"
                if state.generated == state.request.output_tokens:
                    state.finish_ms = state.last_token_ms
                    replica = placement["prefill", request]
                    scheduler = schedulers["prefill"][replica]
                    scheduler._live_ids.discard(request)
                    scheduler._state_slots.pop(request, None)
                    for release in consumer_release.get(request, {}).values():
                        if not release.done:
                            engine.resolve(release)
                    memory["decode"].release(placement["decode", request], request)
                    successors: Mapping[str, Progress] = scheduler.successors
                    successor = successors.get(request)
                    if successor is not None and state.finish_ms is not None and not cases["prefill"].runtime.serving_io:
                        successor.release_ms = max(successor.request.arrival_ms,
                                                   state.finish_ms + successor.request.gap_ms)
                del transfers[request]
    # A request that never reaches decode must not leave a transport credit
    # allocation or consumer-release task unresolved.  This explicit release
    # is recorded at the actual end of the serving loop, not as elapsed sleep.
    final_releases: list[Event] = []
    for request, releases in list(consumer_release.items()):
        _schedule_pd_final_releases(
            engine, request, releases, consumer_callbacks, final_releases)
    serving_end = _drain_pd_tails(
        engine, memory, consumer_release, transfers, client_tails, final_releases, source_releases)
    return serving_end, iterations, handoffs, handoff_bytes, handoff_records, traces, stop_reason, peak_active


def _resolved_ms(event: Event) -> float:
    if event.time is None:
        raise ModelingError(f"pd_unresolved_boundary:{event.name}")
    return event.time


def _demand_report(demand: HandoffDemand | None) -> _Report:
    if demand is None:
        raise ModelingError("pd_handoff_demand_missing")
    return {
        "request_id": demand.request_id,
        "kv_missing_page_spans": demand.kv_missing_page_spans,
        "kv_transfer_bytes": demand.kv_transfer_bytes,
        "mandatory_terminal_state_bytes": demand.mandatory_terminal_state_bytes,
        "src_instance_id": demand.src_instance_id,
        "dst_instance_id": demand.dst_instance_id,
        "kv_source_available_spans": demand.kv_source_available_spans,
        "kv_dest_materialized_spans": demand.kv_dest_materialized_spans,
        "lease_generation": demand.lease_generation,
        "receive_storage": demand.receive_storage,
    }


def _admit_pd_handoff(
    state: Progress, request: str, cases: _Cases, engine: Engine, connector: PDConnector,
    memory: _Memory, execution: _PdExecution, schedulers: _Schedulers, placement: _Placement,
    published: PublishedRows | None, source_ready: Mapping[str, Event], consumer_release: _Releases,
    consumer_callbacks: _ConsumerCallbacks, source_releases: _SourceReleases,
    transfers: dict[str, Event], handoff_records: list[_HandoffRecord],
    requested_demand: HandoffDemand | None, rank_locations: _RankLocations, rank_offset: int, *, terminal: bool,
) -> int | None:
    target = placement["decode", request]
    active = sum(s.location in {"decode", "transferring"} and not s.done
                 for s in schedulers["decode"][target].states)
    if active >= cases["decode"].runtime.max_num_seqs:
        return None
    if not memory["decode"].resize(target, request, state.computed + int(not terminal)):
        return None
    source_event = source_ready.get(request)
    if source_event is None:
        raise ModelingError(
            "pd_handoff_missing_source_ready:" + request)
    demand = compute_expected_pd_handoff_demand(
        cases["prefill"], cases["decode"],
        memory["prefill"], memory["decode"], state.computed,
    )
    source_plane_bases: PlaneBases = {}
    handoff, source_ranks, destination_ranks = _pd_handoff_binding(
        request, state.computed, placement, cases, memory, execution,
        demand.decode_local_stage_bytes, demand.total_volume_bytes, {},
        shared_buffer_prefix=(connector.receive_buffer_id
                              if connector.shared_receive_buffer else None),
        shared_buffer_capacity=connector.receive_capacity_bytes,
        published=published, active_draft=demand.active_draft,
        receive_storage=connector.receive_storage, demand=requested_demand, source_plane_bases_out=source_plane_bases,
    )
    flow_memory_work, demands, staging = _handoff_memory_work(
        handoff, request, execution, rank_locations,
    )
    if staging and not _reserve_staging(memory["decode"], staging):
        memory["decode"].release(target, request)
        return None
    volume = sum(item.payload_bytes for item in handoff.transfers)
    unique_bytes, _ = _summarize_unique_logical_handoff_bytes(
        handoff, cases["prefill"], execution["prefill"].topology, source_plane_bases,
    )
    if not handoff.transfers:
        transfers[request] = engine.submit(
            f"pd:{request}", after=(source_event,), owner=f"request:{request}",
            metadata=TaskSubmissionFields({"boundary": "pd_empty_handoff",
                      "request_id": request}))
        handoff_records.append(_HandoffRecord(request, transfers[request], {
            "request_id": request, "transport_binding": "empty",
            "source_ranks": list(source_ranks),
            "destination_ranks": [rank + rank_offset for rank in destination_ranks],
            "producer_ready_ms": source_event.time,
            "unique_useful_bytes": 0, "wire_bytes": 0,
            "send_bytes_by_rank": {}, "receive_bytes_by_rank": {},
            "transfers": [], "receive_buffer_ids": {},
            "receive_capacity_bytes": {},
            "memory_work": dict(demands), "demand": _demand_report(handoff.demand),
            "chunk_bytes": connector.chunk_bytes,
        }))
        state.location = "transferring"
        return 0
    storage_holds: dict[int, str] = {}
    handoff, destination_ranks = _offset_colliding_decode_ranks(
        handoff, destination_ranks,
        offset=rank_offset,
    )
    wire_before = connector.wire_bytes
    wire_complete = transfers[request] = _submit_rank_handoff(
        engine, connector, handoff, request, source_ranks, destination_ranks,
        source_event, target, state, memory, placement,
        consumer_release, consumer_callbacks, source_releases, storage_holds, flow_memory_work)
    if staging:
        copy_work = _staging_copy_work(staging)

        def copy_complete(_event: Event) -> None:
            for replica, grants in staging.items():
                names = tuple(grant["name"] for grant in grants)
                memory["decode"].release_grants(replica, names)
            for release in consumer_release.get(request, {}).values():
                if not release.done:
                    engine.resolve(release)
        transfers[request] = engine.submit(
            f"pd:{request}:staging_copy", copy_work, after=(transfers[request],),
            on_complete=copy_complete, metadata=TaskSubmissionFields({"boundary": "pd_receive_copy_to_final", "request_id": request}),
        )
    sent: defaultdict[int, int] = defaultdict(int)
    received: defaultdict[int, int] = defaultdict(int)
    for item in handoff.transfers:
        sent[item.source_rank] += item.transport_bytes
        received[item.destination_rank] += item.transport_bytes
    handoff_records.append(_HandoffRecord(request, transfers[request], {
        "request_id": request,
        "transport_binding": "actual_rank",
        "producer_ready_ms": source_event.time,
        "transfer_submitted_ms": engine.now,
        "unique_useful_bytes": unique_bytes,
        "wire_bytes": connector.wire_bytes - wire_before,
        "resource_scope": connector.link.scope.value_or(connector.link.semantics),
        "send_bytes_by_rank": dict(sent), "receive_bytes_by_rank": dict(received),
        "source_ranks": list(source_ranks),
        "destination_ranks": list(destination_ranks),
        "transfers": [
            {"source_rank": item.source_rank,
             "destination_rank": item.destination_rank,
             "payload_bytes": item.payload_bytes, "transport_bytes": item.transport_bytes,
             "source_stage": item.source_stage,
             "destination_stage": item.destination_stage,
             "source_layers": list(item.source_layers),
             "destination_layers": list(item.destination_layers),
             "component": item.component,
             "source_version": item.source_version,
             "destination_version": item.destination_version,
             "source_heads": list(item.source_heads),
             "destination_heads": list(item.destination_heads),
             "source_token_span": list(item.source_token_span),
             "destination_token_span": list(item.destination_token_span),
             "producer": item.producer,
             "output": item.output,
             "destination_tier": item.destination_tier,
             "source_storage": item.source_storage,
             "destination_storage": item.destination_storage,
             "source_byte_range": list(item.source_byte_range),
             "destination_byte_range": list(item.destination_byte_range),
             "row_count": item.row_count, "row_bytes": item.row_bytes,
             "source_stride_bytes": item.source_stride_bytes,
             "destination_stride_bytes": item.destination_stride_bytes,
             "source_scope": item.source_scope,
             "destination_scope": item.destination_scope}
            for item in handoff.transfers],
        "receive_buffer_ids": dict(handoff.receive_buffer_ids),
        "receive_capacity_bytes": dict(handoff.receive_capacity_bytes),
        "receive_host_bytes": dict(handoff.receive_host_bytes),
        "storage_holds": storage_holds,
        "memory_work": dict(demands), "demand": _demand_report(handoff.demand),
        "chunk_bytes": connector.chunk_bytes,
    }, wire_complete, source_releases[request]))
    state.location = "transferring"
    return volume


class _StagingGrant(TypedDict):
    name: str
    bytes: int
    stage: int
    rank: int
    resource: str


def _staging_copy_work(staging: Mapping[int, Sequence[_StagingGrant]]) -> dict[str, int]:
    copy_work: defaultdict[str, int] = defaultdict(int)
    for grants in staging.values():
        for grant in grants:
            copy_work[grant["resource"]] += 2 * grant["bytes"]
    return dict(copy_work)


def _handoff_memory_work(
    handoff: PDHandoff, request: str, execution: _PdExecution, rank_locations: _RankLocations,
) -> tuple[list[dict[str, float]], dict[str, float], dict[int, list[_StagingGrant]]]:
    """Bill each flow to physical die ports (INV-PD-RESOURCE, INV-DISAGG-RESOURCE-CONSERVATION)."""
    flow_work: list[dict[str, float]] = []
    demands: defaultdict[str, float] = defaultdict(float)
    staging_bytes: defaultdict[tuple[int, int, int, str], int] = defaultdict(int)
    ports: dict[str, tuple[str, int]] = {}
    bindings: dict[tuple[str, int], tuple[int, int, int, str]] = {}

    def bind(pool: str, rank: int) -> tuple[int, int, int, str]:
        owner = (pool, rank)
        bound = bindings.get(owner)
        if bound is not None:
            return bound
        location = rank_locations[pool].get(rank)
        if location is None:
            raise ModelingError(f"pd_missing_physical_port:{pool}:{rank}")
        replica, stage, rank_index = location
        replay = execution[pool]
        stage_dies = replay.stage_dies.get((replica, stage), ())
        if not 0 <= rank_index < len(stage_dies) or stage_dies[rank_index].rank != rank:
            raise ModelingError(f"pd_missing_physical_port:{pool}:{rank}")
        port = replay.handoff_hbm_port(replica, stage, rank)
        if ports.setdefault(port.name, owner) != owner:
            raise ModelingError(f"pd_duplicate_physical_port:{port.name}")
        if port.name not in replay.engine.resources:
            replay.engine.extend((port,), _discover_hbm=False)
        bound = (replica, stage, rank_index, port.name)
        bindings[owner] = bound
        return bound

    for item in handoff.transfers:
        _, _, _, source = bind("prefill", item.source_rank)
        work = {source: float(item.payload_bytes)}
        if item.destination_tier == "hbm":
            replica, stage, die, destination = bind("decode", item.destination_rank)
            work[destination] = float(item.payload_bytes)
            if handoff.demand is not None and handoff.demand.receive_storage == "staging":
                staging_bytes[replica, stage, die, destination] += item.payload_bytes
        for resource, amount in work.items():
            demands[resource] += amount
        flow_work.append(work)
    staging: defaultdict[int, list[_StagingGrant]] = defaultdict(list)
    for (replica, stage, die, resource), amount in staging_bytes.items():
        name = f"pd:{request}:staging:s{stage}:rank{die}"
        staging[replica].append({"name": name, "bytes": amount, "stage": stage, "rank": die, "resource": resource})
    return flow_work, dict(demands), dict(staging)


def _reserve_staging(memory: Memory, staging: Mapping[int, Sequence[_StagingGrant]]) -> bool:
    granted: list[int] = []
    for replica, entries in staging.items():
        allocations: tuple[Mapping[str, str | int], ...] = tuple(
            {"name": grant["name"], "bytes": grant["bytes"], "stage": grant["stage"], "rank": grant["rank"]}
            for grant in entries
        )
        if not memory.grant_batch(replica, allocations):
            for previous in granted:
                names = tuple(grant["name"] for grant in staging[previous])
                memory.release_grants(previous, names)
            return False
        granted.append(replica)
    return True


def _offset_colliding_decode_ranks(
    handoff: PDHandoff, destination_ranks: tuple[int, ...], *, offset: int = 0,
) -> tuple[PDHandoff, tuple[int, ...]]:
    """Apply pool-level connector rank namespace shift consistently across all requests."""
    if offset <= 0:
        return handoff, destination_ranks
    shifted_dst = tuple(rank + offset for rank in destination_ranks)
    shifted_transfers = tuple(
        replace(item, destination_rank=item.destination_rank + offset)
        for item in handoff.transfers
    )
    shifted_handoff = replace(
        handoff,
        transfers=shifted_transfers,
        receive_capacity_bytes=tuple(
            (rank + offset, cap) for rank, cap in handoff.receive_capacity_bytes
        ),
        receive_buffer_ids=tuple(
            (rank + offset, buf) for rank, buf in handoff.receive_buffer_ids
        ),
        receive_pool_capacity_bytes=tuple(
            (rank + offset, cap) for rank, cap in handoff.receive_pool_capacity_bytes
        ),
        receive_host_bytes=tuple(
            (rank + offset, val) for rank, val in handoff.receive_host_bytes
        ),
    )
    return shifted_handoff, shifted_dst


def _submit_rank_handoff(
    engine: Engine, connector: PDConnector, handoff: PDHandoff, request: str,
    source_ranks: Sequence[int], destination_ranks: Sequence[int], source_event: Event,
    target: int, state: Progress, memory: _Memory, placement: _Placement, consumer_release: _Releases,
    consumer_callbacks: _ConsumerCallbacks, source_releases: _SourceReleases, storage_holds: dict[int, str],
    flow_memory_work: Sequence[Mapping[str, float]],
) -> Event:
    grant_by_rank = {
        rank: engine.submit(
            f"pd:{request}:destination_grant:r{rank}",
            owner=f"decode:r{target}",
            metadata=TaskSubmissionFields({"boundary": "pd_destination_admission",
                      "request_id": request, "rank": rank,
                      "receive_buffer_id": dict(
                          handoff.receive_buffer_ids)[rank],
                      "tokens": state.computed + 1}))
        for rank in destination_ranks}
    hbm_dest_ranks = {item.destination_rank for item in handoff.hbm_transfers()}
    host_bytes_by_rank = dict(handoff.receive_host_bytes)
    destination_ranges: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    for item in handoff.hbm_transfers():
        if item.destination_byte_range:
            destination_ranges[item.destination_rank].append(
                item.destination_byte_range)
    hbm_hold_ranks = []
    for rank in destination_ranks:
        if rank not in hbm_dest_ranks and host_bytes_by_rank.get(rank, 0) > 0:
            continue
        if not destination_ranges.get(rank):
            raise ModelingError(
                f"pd_handoff_destination_ranges_missing:{request}:r{rank}")
        hbm_hold_ranks.append(rank)
    releases = {
        rank: (engine.future(
            f"pd:{request}:consumer_release:r{rank}"),)
        for rank in hbm_hold_ranks}
    consumer_release[request] = {
        rank: events[0] for rank, events in releases.items()}
    release_callbacks = {}
    for rank, events in releases.items():
        buffer_id = dict(handoff.receive_buffer_ids)[rank]
        consumer_name = f"pd:{request}:decode:r{rank}"
        generation = memory["decode"].request_versions.get(
            (target, request), 0)
        hold_event = events[0]
        rank_ranges = tuple(destination_ranges.get(rank) or ())
        held = memory["decode"].hold_for_async_consumer(
            target, request, consumer_name,
            storage=buffer_id,
            ranges=rank_ranges,
            generation=generation, event=hold_event)
        if not held:
            raise ModelingError(
                f"pd_decode_memory_hold_rejected:{request}:r{rank}")
        storage_holds[rank] = buffer_id
        keep = (memory["decode"], target, request, consumer_name,
                generation, hold_event)
        def release_hold(binding: tuple[Memory, int, str, str, int, Event] = keep) -> None:
            pool, replica, req, consumer, gen, event = binding
            pool.release_async_consumer(
                replica, req, consumer,
                generation=gen, event=event)
        # Fixed (pool, replica, request, rank, generation, event)
        # identity; never re-derived from a display name later.
        consumer_callbacks[request, rank] = release_hold
        release_callbacks[rank] = release_hold
    prefill_replica = placement["prefill", request]
    source_ledger = memory["prefill"]
    source_generation = source_ledger.request_versions.get((prefill_replica, request))
    if source_generation is None:
        raise ModelingError(f"pd_prefill_source_generation_missing:{request}")
    source_reader = f"pd:{request}:prefill_source"
    rank_releases: dict[int, Event] = {}
    transfer = connector.submit_handoff(
        engine, handoff,
        source_ready_by_rank={rank: source_event
                              for rank in source_ranks},
        destination_ready_by_rank=grant_by_rank,
        release_events=releases,
        source_releases_out=rank_releases,
        release_callbacks_by_rank=release_callbacks, flow_memory_work=flow_memory_work,
        name="pd:" + request)

    def release_source(event: Event) -> None:
        source_ledger.release(prefill_replica, request)
        source_ledger.release_async_consumer(
            prefill_replica, request, source_reader, generation=source_generation, event=event)

    release = engine.submit(source_reader, after=tuple(rank_releases.values()), on_complete=release_source)
    if not source_ledger.hold_for_async_consumer(
        prefill_replica, request, source_reader, generation=source_generation, event=release,
    ):
        raise ModelingError(f"pd_prefill_memory_hold_rejected:{request}")
    source_releases[request] = release
    return transfer


def _iteration_endpoints_ns(step: ScheduledIteration) -> dict[str, int]:
    device_start = step.device_complete.started
    first_submit = min((_resolved_ms(event) for _, _, event in step.host_submits),
                       default=device_start if device_start is not None else step.start_ms)
    endpoints = tuple(round(time * NS_PER_MS) for time in (
        step.start_ms, first_submit, _resolved_ms(step.device_complete), _resolved_ms(step.completion),
    ))
    if endpoints != tuple(sorted(endpoints)):
        raise ModelingError("pd_iteration_endpoints_out_of_order")
    return dict(zip(("start_ns", "first_submit_ns", "device_end_ns", "end_ns"), endpoints, strict=True))


def _submit_pd_retirements(
    name: str, group: Iterable[int], schedulers: _Schedulers, memory: _Memory,
    execution: _PdExecution, engine: Engine, flights: _Flights, iterations: int,
) -> None:
    for r in group:
        if not schedulers[name][r].done and memory[name].has_delayed_releases(r):
            pool_exec = execution[name]
            prep = pool_exec.prepared.pop(r, None)
            sched_ms = pool_exec.submission.scheduler_ms if pool_exec.include_submission else 0.0
            comp_ms = pool_exec.submission.completion_ms if pool_exec.include_submission else 0.0
            sched_ev = engine.submit(
                f"{pool_exec.namespace}r{r}:retire_schedule:{iterations}",
                {f"{pool_exec.namespace}scheduler@r{r}": sched_ms},
                after=(prep,) if prep is not None else (),
                release=engine.now, owner=f"replica:{r}",
            )
            comp_ev = engine.submit(
                f"{pool_exec.namespace}r{r}:retire_complete:{iterations}",
                after=(sched_ev,), latency=comp_ms, release=engine.now, owner=f"replica:{r}",
            )
            flights[name, r] = ScheduledIteration(
                r, schedulers[name][r].iteration, comp_ev, engine.now,
                "retire", 0, 0, EMPTY_SLOT, "none", 0, {}, sched_ev, {}, {}, (),
                host_submits=((r, 0, engine.start_boundary(sched_ev, f"{sched_ev.name}:start")),),
                dispatch_intervals=(DispatchInterval("host", sched_ev), DispatchInterval("host", comp_ev)),
            )


def _schedule_pd_final_releases(
    engine: Engine, request: str,
    releases: Mapping[int, Event], consumer_callbacks: _ConsumerCallbacks,
    final_releases: list[Event],
) -> None:
    for rank, release in releases.items():
        if release.done:
            continue
        suffix = ("" if len(releases) == 1 and rank == 1
                  else f":r{rank}")
        cancel = consumer_callbacks.get((request, rank))
        def finish(
            _event: Event, target: Event = release, cancel_callback: Callable[[], None] | None = cancel,
        ) -> None:
            if not target.done:
                engine.resolve(target)
            if cancel_callback is not None:
                cancel_callback()
        final_releases.append(engine.submit(
            f"pd:{request}:final_release{suffix}",
            metadata=TaskSubmissionFields({"boundary": "pd_unconsumed_final_release",
                      "request_id": request, "rank": rank}),
            on_complete=finish))


def _drain_pd_tails(
    engine: Engine, memory: _Memory, consumer_release: _Releases, transfers: Mapping[str, Event],
    client_tails: Mapping[str, Event], final_releases: Sequence[Event],
    source_releases: _SourceReleases,
) -> float:
    serving_end = engine.now
    # Complete only this service's causal tail.  An unrelated long timer is
    # not a target and stays pending; same-time service descendants (receive
    # release decisions, consumer cancellation) settle at serving_end.
    device_tail = (tuple(final_releases)
                   + tuple(event for releases in consumer_release.values() for event in releases.values())
                   + tuple(transfers.values()))
    if device_tail:
        engine.advance(until=device_tail, first=False, horizon=serving_end)
    engine.advance(horizon=serving_end)
    source_tail = tuple(event for event in source_releases.values() if not event.done)
    if source_tail:
        engine.advance(until=source_tail, first=False)
    delivery_tail = tuple(event for event in client_tails.values() if event is not None)
    if delivery_tail:
        engine.advance(until=delivery_tail, first=False)
        engine.advance(horizon=engine.now)
    for ledger in memory.values():
        ledger.flush_delayed_releases()
    return serving_end
