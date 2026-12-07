# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent declared-work execution without a model, request or SLO case.

[Role]
  Build an Engine on declared hardware and runtime only,
  then price complete ``OpSpec`` work or a declared graph.  This is the
  operator/native/graph public entry: it does not invent a model name, request,
  workload or target latency.

[Invariants]
  * ``_StandaloneCase`` carries ``model=None`` and ``workload=None``; every
    supported path supplies an explicit operator dtype/recipe and does not read
    those fields.
  * The one existing execution engine performs all resource sharing and timing.

[Timeouts & Locks]
  Bounded declared operators; no iteration history, I/O, locks or devices.

[Side-Effect Policy]
  Builds a fresh Engine; inputs are not mutated.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal, NotRequired, Protocol, TypeAlias, TypedDict, runtime_checkable

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import ascend_base_sku
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.communication import CommunicationWork
from mindie_agent.sim.prediction.engine import Event
from mindie_agent.sim.prediction.evaluation import (
    ExecutionBindings,
    ExecutionProgramSelection,
    _bundled_calibrated_primitive_table,
    _resolve_default_primitive_table,
    select_execution_programs,
)
from mindie_agent.sim.prediction.frontend.leaf_replay import LeafReplayPrograms
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay, _ExecutionSummary
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.program.binding import Recipe, RecipeContext, _MetadataValue
from mindie_agent.sim.prediction.program.recipes import uses_leaf_program
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, FrozenHardwareView, Hardware
from mindie_agent.sim.schema.hardware_links import TransportOptions
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_value, project_json
from mindie_agent.sim.schema.model import SloSpec
from mindie_agent.sim.schema.operators import (
    IterationWork,
    OpSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import IterationPlan


@dataclass(frozen=True, slots=True)
class _StandaloneCase:
    """Hardware and runtime declarations for standalone replay."""

    machine: Hardware
    model: None = None
    workload: None = None
    runtime: Software = field(default_factory=Software)
    slo: SloSpec = field(default_factory=SloSpec)




_OperatorObserver: TypeAlias = Callable[[OpSpec, int, str, Event, Event], None]
_RecipeInput: TypeAlias = ExecutionProgramSelection | Mapping[str, JsonValue]
_ExternalInputs: TypeAlias = Mapping[str, Event | int | float]
_ExpandedReplicas: TypeAlias = dict[int, tuple[OpSpec, ...]]
_CohortKey: TypeAlias = tuple[tuple[int, ...], int, str, int]


class _CapturedOperator(TypedDict):
    physical_id: str
    operator: JsonObject
    replica: int
    program: str
    ready: Event
    complete: Event


class _PhysicalRow(TypedDict):
    physical_id: str
    operator: JsonObject
    replica: int
    program: str
    ready_ms: float
    complete_ms: float
    elapsed_ms: float


class _TimelineRow(_PhysicalRow):
    zero_work: bool
    serviced: dict[str, float] | None
    service_attribution: str


class _ZeroWorkJoin(TypedDict):
    id: str
    stream: str
    scope: str
    dependencies: list[str]
    replica: NotRequired[int]


class _SubmissionResult(TypedDict):
    execution: DeclaredGraphReplay
    step: ScheduledIteration | None
    steps: dict[int, ScheduledIteration]
    complete_ms: float | None
    charge_ready_ms: float | None
    duration_ms: float | None
    input_ready_ms: float
    joins: list[_ZeroWorkJoin]


class _ReplayResult(_SubmissionResult):
    rows: list[_PhysicalRow]
    serviced: dict[str, float]


class _OperatorRow(TypedDict):
    physical_id: str
    replica: NotRequired[int]
    operator: dict[str, PlainJsonValue]
    occurrences: int
    program: str
    duration_ms: float
    total_ms: float
    input_ready_ms: float
    ready_ms: float
    complete_ms: float
    serviced: Mapping[str, float]
    charge: str
    service_attribution: str
    physical_members: list[str]
    physical_event_count: int
    physical_events: list[_TimelineRow]
    basis: dict[str, _MetadataValue]
    runtime_uid: str
    live_tasks: JsonValue


_ReportValue: TypeAlias = (
    "None | int | float | str | list[int] | dict[str, int | str] | _ExecutionSummary"
    " | list[_OperatorRow] | list[_TimelineRow] | list[_ZeroWorkJoin]"
    " | list[dict[str, PlainJsonValue]]"
)


class _BindStandalone(Protocol):
    def __call__(
        self, case: _StandaloneCase, recipes: ExecutionProgramSelection | None, /, *,
        primitive_table: PrimitiveTable | None,
    ) -> ExecutionBindings: ...


class _StandaloneCost(Protocol):
    def __call__(
        self, case: _StandaloneCase, /, *, hardware: FrozenHardwareView,
        primitive_table: PrimitiveTable | None,
    ) -> CostModel: ...


class _StandaloneReplay(Protocol):
    def __call__(
        self, case: _StandaloneCase, cost: CostModel, /, *, include_submission: bool,
        namespace: str, on_operator: _OperatorObserver | None, bindings: ExecutionBindings,
    ) -> DeclaredGraphReplay: ...


class _BandPlanner(Protocol):
    def __call__(
        self, op: OpSpec, participants: Mapping[int, float], /, *, algorithm: str,
    ) -> BandCollectivePlan | None: ...


class _CollectiveAccounting(Protocol):
    def __call__(
        self, op: OpSpec, replica: int, /, *, volume: float, transport: TransportOptions | None,
        recipe: Recipe, band_plan: BandCollectivePlan | None,
    ) -> CommunicationWork: ...


@runtime_checkable
class _CollectiveRecipe(Protocol):
    @property
    def algorithm(self) -> str | None: ...


def _standalone_replay(
    case: _StandaloneCase, recipes: ExecutionProgramSelection | None,
    on_operator: _OperatorObserver | None, primitive_table: PrimitiveTable | Literal[False] | None,
    namespace: str,
) -> DeclaredGraphReplay:
    """Bind the hardware and software subset used by declared-work replay."""
    # These entry points also accept the model-free case on the declared-work path.
    resolve_table: Callable[[_StandaloneCase], PrimitiveTable | None] = partial(_resolve_default_primitive_table)
    bind: _BindStandalone = partial(ExecutionBindings.create)
    cost_factory: Callable[[Case], CostModel] = CostModel
    make_cost: _StandaloneCost = partial(cost_factory)
    replay: _StandaloneReplay = partial(DeclaredGraphReplay)
    table = primitive_table
    if table is None:
        sku = case.machine.dies[0].sku or case.machine.sku
        if (_bundled_calibrated_primitive_table(sku)
                or _bundled_calibrated_primitive_table(ascend_base_sku(sku))):
            table = resolve_table(case)
    bindings = bind(case, recipes, primitive_table=None if table is False else table)
    return replay(
        case, make_cost(case, hardware=bindings.hardware, primitive_table=bindings.primitive_table),
        include_submission=False, namespace=namespace, on_operator=on_operator,
        bindings=bindings,
    )


def _selection_records(ops: Sequence[OpSpec]) -> list[dict[str, PlainJsonValue]]:
    return [
        {key: plain_json_value(value) for key, value in op.execution.lowering.selection.value.wire_fields(
            project_json,
        ).items()}
        for op in ops if op.execution.lowering.selection.present
    ]


def _event_time(event: Event) -> float:
    if event.time is None:
        raise TypeError("standalone_event_unresolved:" + event.name)
    return event.time


def _physical_rows(captured: Sequence[_CapturedOperator]) -> list[_PhysicalRow]:
    rows: list[_PhysicalRow] = []
    for item in captured:
        ready = _event_time(item["ready"])
        complete = _event_time(item["complete"])
        rows.append({
            "physical_id": item["physical_id"], "operator": item["operator"],
            "replica": item["replica"], "program": item["program"],
            "ready_ms": ready, "complete_ms": complete, "elapsed_ms": complete - ready,
        })
    return rows


def _timeline_row(row: _PhysicalRow) -> _TimelineRow:
    zero = row["operator"].get("family") == "barrier"
    return {
        **row,
        "zero_work": zero,
        "serviced": {} if zero else None,
        "service_attribution": "zero_work_sync" if zero else "call_aggregate_only",
    }


def _plain_operator(op: OpSpec) -> dict[str, PlainJsonValue]:
    return {key: plain_json_value(value) for key, value in op.to_dict().items()}


def _is_text(value: Sequence[OpSpec] | str | bytes | bytearray) -> bool:
    return isinstance(value, (str, bytes, bytearray))


def _is_zero_work(op: OpSpec) -> bool:
    # A source-call child may declare no OpSpec work because its PlannedRecipe
    # generates the physical work at lowering.  Only the explicit terminal
    # barrier is a pure synchronization node.
    return op.family == "barrier"




def _identity_dtype(op: OpSpec) -> OpSpec:
    """Give a matrix-only op its identity dtype without changing its work."""
    if op.dtype or not op.matrix_flops_typed:
        return op
    dtypes = sorted({entry.dtype.value for entry in op.matrix_flops_typed})
    return replace(op, dtype=(dtypes[0] if len(dtypes) == 1
                              else "mixed:" + ",".join(dtypes)))






def _collective_replica_group(
    op: OpSpec, replica: int, topology: Topology,
) -> tuple[int, ...]:
    """Return sorted DP replicas participating in ``op``'s collective group."""
    sharding = op.sharding
    parallel = topology.parallel
    stage = sharding.source_stage.value_or(op.stage)
    ext_dp = max(1, int(parallel.external_dp or 1))
    dp_count = max(1, ext_dp * int(parallel.dp))
    owner = {rank: rep for rep in range(dp_count) for rank in topology.ranks(rep, stage)}
    axis = sharding.group_axis.value.value if sharding.group_axis.present else "tp"
    declared = sharding.group_ranks
    groups: Sequence[Sequence[int]]
    if declared:
        groups = (declared,)
    elif axis == "etp":
        from mindie_agent.sim.schema.parallel import expert_tp_groups
        groups = expert_tp_groups(topology, replica=replica, stage=stage)
    else:
        groups = topology.groups(axis, replica, stage, sharding=sharding)
    replica_ranks = frozenset(topology.ranks(replica, stage))
    matched = {owner[rank] for group in groups if declared or replica_ranks.intersection(group)
               for rank in group if rank in owner}
    if not matched:
        matched.update(owner[rank] for group in groups for rank in group if rank in owner)
    return tuple(sorted(matched))


def _collective_key(op: OpSpec) -> str:
    axis = op.sharding.group_axis
    if axis.present and axis.value.value == "local_tp" and op.sharding.group_ranks:
        return f"{op.op_id}@{','.join(map(str, op.sharding.group_ranks))}"
    return op.op_id


def _replica_submission_groups(
    works: Mapping[int, IterationWork],
    topology: Topology,
    parallel: ParallelSpec,
    machine: Hardware,
) -> list[tuple[int, ...]]:
    """Partition active replicas into cohorts covering all cross-DP collectives."""
    from mindie_agent.sim.prediction.execution.dispatch import cohorts
    from mindie_agent.sim.prediction.sharding.local_tp import collective_requires_cohort

    active = list(works)
    parent = {rep: rep for rep in active}

    def find(rep: int) -> int:
        while parent[rep] != rep:
            parent[rep] = parent[parent[rep]]
            rep = parent[rep]
        return rep

    def union_all(members: Sequence[int]) -> None:
        present = [rep for rep in members if rep in parent]
        if len(present) <= 1:
            return
        root = find(present[0])
        for rep in present[1:]:
            parent[find(rep)] = root

    for group in cohorts(parallel, machine):
        union_all(group)
    for rep, work in works.items():
        for op in work.ops:
            if collective_requires_cohort(op, topology):
                union_all(_collective_replica_group(op, rep, topology))
    grouped: dict[int, list[int]] = {}
    for rep in active:
        grouped.setdefault(find(rep), []).append(rep)
    return [tuple(members) for members in grouped.values()]


def _operator_report_row(
    op: OpSpec,
    rep: int,
    *,
    multi_mapped: bool,
    physical: Sequence[_PhysicalRow],
    start_ms: float,
    complete_ms: float,
    duration: float,
    input_ready_ms: float,
    serviced: Mapping[str, float],
    execution: DeclaredGraphReplay,
) -> tuple[_OperatorRow, list[_TimelineRow]]:
    events = [_timeline_row(captured) for captured in physical]
    charge_event = next(
        (event for event in events if not event["zero_work"]), events[0])
    row: _OperatorRow = {
        "physical_id": op.op_id,
        "operator": _plain_operator(op),
        "occurrences": 1,
        "program": (op.recipe or charge_event["program"]),
        "duration_ms": duration,
        "total_ms": duration,
        "input_ready_ms": input_ready_ms,
        "ready_ms": start_ms,
        "complete_ms": complete_ms,
        "serviced": serviced,
        "charge": "call",
        "service_attribution": "call_terminal_once",
        "physical_members": [event["physical_id"] for event in events],
        "physical_event_count": len(events),
        "physical_events": events,
        "basis": execution.cost.summary(),
        "runtime_uid": execution.engine.uid,
        "live_tasks": execution.engine.summary()["live_tasks"],
    }
    if multi_mapped:
        # Preserve the wire field order when the input was replica-indexed.
        row = {"physical_id": row["physical_id"], "replica": rep, **row}
    return row, events


@dataclass(frozen=True)
class ExecutionEnvironment:
    """One declared hardware/runtime context for independent work."""

    machine: Hardware
    runtime: Software = field(default_factory=Software)
    namespace: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.machine, Hardware):
            raise ModelingError("standalone_environment_requires_hardware")
        if not isinstance(self.runtime, Software):
            raise ModelingError("standalone_environment_requires_software")
        if not isinstance(self.namespace, str):
            raise ModelingError("standalone_environment_namespace_requires_string")
        if not self.machine.dies:
            raise ModelingError("standalone_environment_requires_a_device")

    @classmethod
    def from_hardware(cls, machine: Hardware | Mapping[str, JsonValue], *,
                      runtime: Software | Mapping[str, JsonValue] | None = None,
                      parallel: ParallelSpec | None = None,
                      namespace: str = "") -> ExecutionEnvironment:
        if isinstance(machine, Mapping):
            machine = parse_hardware(machine)
        if not isinstance(machine, Hardware):
            raise ModelingError("standalone_environment_requires_hardware")
        if runtime is None:
            software = Software()
        elif isinstance(runtime, Mapping):
            software = Software.from_mapping(runtime)
        elif isinstance(runtime, Software):
            software = runtime
        else:
            raise ModelingError("standalone_environment_runtime_invalid")
        if parallel is not None:
            if not isinstance(parallel, ParallelSpec):
                raise ModelingError("standalone_environment_parallel_invalid")
            software = replace(software, parallel=parallel)
        return cls(machine=machine, runtime=software, namespace=namespace)

    @property
    def case(self) -> _StandaloneCase:
        return _StandaloneCase(
            machine=self.machine, model=None, workload=None,
            runtime=self.runtime, slo=SloSpec())

    def execution(self, *, recipes: _RecipeInput | None = None,
                  on_operator: _OperatorObserver | None = None,
                  primitive_table: PrimitiveTable | Literal[False] | None = None) -> DeclaredGraphReplay:
        """Replay previously declared operators with the spine's recipe selection."""
        if recipes is None:
            recipes = self.runtime.kernels
        if isinstance(recipes, Mapping):
            recipes = CanonicalOriginSpine.replay_recipes(Slot.of(recipes))
        return _standalone_replay(self.case, recipes, on_operator, primitive_table, self.namespace)

    def _validate(self, ops: Sequence[OpSpec], *, allow_external_inputs: bool,
                  external_keys: Sequence[str] = ()) -> None:
        identifiers = {op.op_id for op in ops}
        external = set(external_keys)
        for op in ops:
            if not isinstance(op, OpSpec):
                raise ModelingError("standalone_entry_requires_op_spec")
            if not op.dtype and not op.matrix_flops_typed:
                raise ModelingError(
                    "standalone_operator_requires_explicit_dtype:" + op.op_id)
            if op.stage < 0 or op.stage >= max(1, self.runtime.parallel.pp):
                raise ModelingError(
                    "standalone_operator_stage_outside_declared_placement:"
                    + op.op_id + ":" + str(op.stage))
            missing = set(op.deps) - identifiers
            if missing and (not allow_external_inputs
                            or not missing <= external):
                raise ModelingError(
                    "standalone_graph_requires_complete_dependencies:"
                    + op.op_id + ":" + ",".join(sorted(missing)))

    def _placement(
        self, execution: DeclaredGraphReplay, op: OpSpec, replica: int = 0,
    ) -> tuple[RecipeContext, Device]:
        key = replica, op.stage
        if key not in execution.stage_contexts:
            raise ModelingError(
                "standalone_operator_stage_outside_declared_placement:"
                + op.op_id + ":" + str(op.stage))
        return (execution.stage_contexts[key], execution.stage_dies[key][0])


    def _replica_ops(
        self,
        ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec] | OpSpec] | OpSpec,
        *,
        replica: int = 0,
    ) -> tuple[dict[int, tuple[OpSpec, ...]], bool]:
        dp = max(1, self.runtime.parallel.dp)
        if isinstance(ops, Mapping):
            mapped: dict[int, tuple[OpSpec, ...]] = {}
            for rep, rep_ops in ops.items():
                if isinstance(rep, bool) or not isinstance(rep, int) or rep < 0 or rep >= dp:
                    raise ModelingError(
                        "standalone_graph_replica_outside_declared_placement:" + str(rep))
                if isinstance(rep_ops, OpSpec):
                    mapped[rep] = (rep_ops,)
                elif _is_text(rep_ops):
                    raise ModelingError("standalone_entry_requires_op_spec")
                else:
                    try:
                        mapped[rep] = tuple(rep_ops)
                    except TypeError as exc:
                        raise ModelingError("standalone_entry_requires_op_spec") from exc
            return mapped, True
        if isinstance(replica, bool) or not isinstance(replica, int) or replica < 0 or replica >= dp:
            raise ModelingError(
                "standalone_graph_replica_outside_declared_placement:" + str(replica))
        if isinstance(ops, OpSpec):
            seq: tuple[OpSpec, ...] = (ops,)
        elif _is_text(ops):
            raise ModelingError("standalone_entry_requires_op_spec")
        else:
            try:
                seq = tuple(ops)
            except TypeError as exc:
                raise ModelingError("standalone_entry_requires_op_spec") from exc
        return {replica: seq}, False





    def _build_external_events(
        self,
        execution: DeclaredGraphReplay,
        external_inputs: _ExternalInputs | None,
        input_ready_ms: float,
    ) -> dict[str, Event]:
        external: dict[str, Event] = {}
        for key, value in (external_inputs or {}).items():
            if isinstance(value, Event):
                external[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(float(value)) or float(value) < 0:
                    raise ModelingError(
                        "standalone_external_input_requires_finite_nonnegative:"
                        + str(key))
                external[key] = execution.engine.submit(
                    "standalone:external:" + str(key),
                    release=max(float(value), float(input_ready_ms)))
            else:
                raise ModelingError(
                    "standalone_external_input_requires_time_or_event:"
                    + str(key))
        return external

    @staticmethod
    def _check_cohort_completeness(
        execution: DeclaredGraphReplay, selected: Mapping[int, IterationWork],
    ) -> None:
        from mindie_agent.sim.prediction.sharding.local_tp import collective_requires_cohort

        present = set(selected)
        for rep, work in selected.items():
            for op in work.ops:
                if not collective_requires_cohort(op, execution.topology):
                    continue
                peers = _collective_replica_group(op, rep, execution.topology)
                if not set(peers) <= present:
                    recipe = execution.recipes.select(op)
                    if isinstance(recipe, _CollectiveRecipe) and recipe.algorithm:
                        raise ModelingError("joint_collective_requires_complete_cohort")

    def _submit_replica_works(
        self,
        execution: DeclaredGraphReplay,
        works: Mapping[int, IterationWork],
        input_ready_ms: float,
        replica_externals: Mapping[int, Mapping[str, Event]],
    ) -> dict[int, ScheduledIteration]:
        groups = _replica_submission_groups(
            works, execution.topology, self.runtime.parallel, self.machine)
        steps: dict[int, ScheduledIteration] = {}
        for group in groups:
            selected = {rep: works[rep] for rep in group}
            self._check_cohort_completeness(execution, selected)
            if len(selected) > 1:
                steps.update(execution.add_group(
                    selected, input_ready_ms,
                    external_inputs=replica_externals))
            else:
                rep, work = next(iter(selected.items()))
                steps[rep] = execution.add(
                    work, rep, input_ready_ms,
                    external_inputs=replica_externals[rep])
        return steps

    def _execute_replicas(
        self,
        execution: DeclaredGraphReplay,
        expanded_by_replica: Mapping[int, Sequence[OpSpec]],
        *,
        input_ready_ms: float,
        replay_scope: str,
        captured: list[_CapturedOperator],
        external_inputs: _ExternalInputs | None = None,
        wait: bool = True,
        iteration: int | None = None,
    ) -> _SubmissionResult:
        external = self._build_external_events(
            execution, external_inputs, input_ready_ms)
        if iteration is None:
            iteration = execution._t15_submit_index
            execution._t15_submit_index += 1
        pp = max(1, self.runtime.parallel.pp)
        works = {
            rep: IterationWork(
                tuple(rep_ops), IterationPlan((), iteration=iteration),
                pp, 0, 0, EMPTY_SLOT, "standalone", "standalone",
                replay_scope=replay_scope)
            for rep, rep_ops in expanded_by_replica.items()
        }
        replica_externals = {
            rep: {
                key: event for key, event in external.items()
                if any(key in op.deps for op in rep_ops)
            }
            for rep, rep_ops in expanded_by_replica.items()
        }
        steps = self._submit_replica_works(
            execution, works, input_ready_ms, replica_externals)
        multi_replica = len(expanded_by_replica) > 1
        joins: list[_ZeroWorkJoin] = []
        for rep, rep_ops in expanded_by_replica.items():
            for op in rep_ops:
                if _is_zero_work(op):
                    join: _ZeroWorkJoin = {
                        "id": op.op_id, "stream": op.stream, "scope": replay_scope,
                        "dependencies": list(op.deps),
                    }
                    if multi_replica:
                        join["replica"] = rep
                    joins.append(join)
        only_step = next(iter(steps.values())) if len(steps) == 1 else None
        if not wait:
            return {
                "execution": execution, "step": only_step, "steps": steps,
                "complete_ms": None, "charge_ready_ms": None,
                "duration_ms": None, "input_ready_ms": input_ready_ms,
                "joins": joins,
            }
        unique_completions = tuple({step.completion: None for step in steps.values()})
        execution.engine.advance(until=unique_completions, first=False)
        ready_times = [
            _event_time(item["ready"]) for item in captured
            if item["operator"].get("family") != "barrier"
        ]
        charge_ready = min(ready_times) if ready_times else input_ready_ms
        complete_ms = max(
            (_event_time(step.device_complete) for step in steps.values()),
            default=input_ready_ms,
        )
        return {
            "execution": execution, "step": only_step, "steps": steps,
            "joins": joins,
            "complete_ms": complete_ms,
            "charge_ready_ms": charge_ready,
            "duration_ms": complete_ms - charge_ready,
            "input_ready_ms": input_ready_ms,
        }

    def _execute(self, execution: DeclaredGraphReplay, expanded: Sequence[OpSpec], *,
                 input_ready_ms: float, replay_scope: str,
                 captured: list[_CapturedOperator], replica: int = 0,
                 external_inputs: _ExternalInputs | None = None,
                 wait: bool = True
                 ) -> _SubmissionResult:
        return self._execute_replicas(
            execution, {replica: expanded}, input_ready_ms=input_ready_ms,
            replay_scope=replay_scope, captured=captured,
            external_inputs=external_inputs, wait=wait)

    def _run_replicas(
        self,
        replica_ops: Mapping[int, Sequence[OpSpec]],
        *,
        input_ready_ms: float = 0,
        replay_scope: str = "none",
        external_inputs: _ExternalInputs | None = None,
        execution: DeclaredGraphReplay | None = None,
        recipes: ExecutionProgramSelection | None = None,
        wait: bool = True,
    ) -> tuple[_ReplayResult, DeclaredGraphReplay, _ExpandedReplicas]:
        if (not isinstance(input_ready_ms, (int, float))
                or isinstance(input_ready_ms, bool)
                or not math.isfinite(float(input_ready_ms))
                or input_ready_ms < 0):
            raise ModelingError(
                "standalone_input_ready_time_must_be_finite_and_nonnegative")
        input_ready_ms = float(input_ready_ms)
        if replay_scope not in {"none", "full", "piecewise"}:
            raise ModelingError("standalone_replay_scope_invalid")
        captured: list[_CapturedOperator] = []

        def observe(original: OpSpec, obs_replica: int, program: str, ready: Event, complete: Event) -> None:
            captured.append({
                "physical_id": original.op_id,
                "operator": original.to_dict(),
                "replica": obs_replica, "program": program,
                "ready": ready, "complete": complete,
            })

        saved_execution: tuple[_OperatorObserver | None, ExecutionProgramSelection] | None = None
        if execution is None:
            execution = self.execution(recipes=None, on_operator=observe)
        else:
            previous_observer = execution.on_operator
            saved_execution = previous_observer, execution.recipes
            if wait:
                def observe_existing(
                    original: OpSpec, obs_replica: int, program: str, ready: Event, complete: Event,
                ) -> None:
                    if previous_observer is not None:
                        previous_observer(original, obs_replica, program, ready, complete)
                    observe(original, obs_replica, program, ready, complete)

                execution.on_operator = observe_existing
        iteration = execution._t15_submit_index
        execution._t15_submit_index += 1
        book = None
        try:
            if recipes is not None:
                execution.recipes = recipes
            book = execution.recipes
            expanded = {
                replica: tuple(book.expand(tuple(_identity_dtype(op) for op in ops)))
                for replica, ops in replica_ops.items()
            }
            result = self._execute_replicas(
                execution, expanded, input_ready_ms=input_ready_ms,
                replay_scope=replay_scope, captured=captured,
                external_inputs=external_inputs, wait=wait,
                iteration=iteration)
        finally:
            if saved_execution is not None:
                saved_observer, previous_recipes = saved_execution
                transient_ids = {
                    id(b) for b in (recipes, book)
                    if b is not None and b is not previous_recipes
                }
                if transient_ids:
                    prep_cache = execution._prepare_cache
                    for cache_key in [k for k in prep_cache if k and k[0] in transient_ids]:
                        prep_cache.pop(cache_key, None)
                execution.recipes = previous_recipes
                if wait:
                    execution.on_operator = saved_observer
        replay_result: _ReplayResult = {
            **result,
            "rows": _physical_rows(captured) if wait else [],
            "serviced": ({key: value for key, value in
                          execution.engine.serviced.items() if value}
                         if wait else {}),
        }
        return replay_result, execution, expanded

    def _run(self, ops: Sequence[OpSpec], *, input_ready_ms: float = 0,
             replay_scope: str = "none", replica: int = 0,
             external_inputs: _ExternalInputs | None = None,
             execution: DeclaredGraphReplay | None = None,
             recipes: ExecutionProgramSelection | None = None, wait: bool = True
             ) -> tuple[_ReplayResult, DeclaredGraphReplay, tuple[OpSpec, ...]]:
        result, actual, expanded = self._run_replicas(
            {replica: ops},
            input_ready_ms=input_ready_ms, replay_scope=replay_scope,
            external_inputs=external_inputs, execution=execution,
            recipes=recipes, wait=wait)
        return result, actual, expanded[replica]

    def _operator_cohort_plan(
        self,
        replica_ops: Mapping[int, Sequence[OpSpec]],
        recipes: ExecutionProgramSelection | None,
    ) -> dict[tuple[int, int], tuple[_CohortKey, dict[int, OpSpec]]]:
        """Group complete cross-DP collective occurrences across replicas for isolated pricing."""
        if len(replica_ops) <= 1:
            return {}
        has_candidate = any(
            op.link_bytes > 0 or op.sharding.group_axis.present
            for rep_ops in replica_ops.values()
            for op in rep_ops
        )
        if not has_candidate:
            return {}
        from mindie_agent.sim.prediction.sharding.local_tp import collective_requires_cohort

        probe = self.execution(recipes=recipes)
        seen_occ: dict[tuple[int, int, str], int] = {}
        buckets: dict[_CohortKey, dict[int, tuple[int, OpSpec]]] = {}
        for rep, rep_ops in replica_ops.items():
            for idx, op in enumerate(rep_ops):
                if not collective_requires_cohort(op, probe.topology):
                    continue
                peers = _collective_replica_group(op, rep, probe.topology)
                coll_key = _collective_key(op)
                occ_key = (rep, op.stage, coll_key)
                occ = seen_occ.get(occ_key, 0)
                seen_occ[occ_key] = occ + 1
                buckets.setdefault((peers, op.stage, coll_key, occ), {})[rep] = (idx, op)
        member_to_cohort: dict[tuple[int, int], tuple[_CohortKey, dict[int, OpSpec]]] = {}
        for cohort_key, members in buckets.items():
            peers = cohort_key[0]
            if not set(peers) <= set(members):
                continue
            cohort_ops = {p: members[p][1] for p in peers}
            for p in peers:
                member_to_cohort[(p, members[p][0])] = (cohort_key, cohort_ops)
        return member_to_cohort

    @staticmethod
    def _attribute_band_plan_aux(
        per_rep: dict[int, dict[str, float]],
        attributed_keys: set[str],
        band_plan: BandCollectivePlan,
        rank_owner: Mapping[int, int],
    ) -> None:
        from mindie_agent.sim.prediction.collectives.ports import (
            die_injection_resource_name,
            sdma_flow_resource_name,
        )

        def _add(rep: int | None, key: str, amount: float) -> None:
            if rep is not None and rep in per_rep and amount:
                per_rep[rep][key] = per_rep[rep].get(key, 0.0) + amount
                attributed_keys.add(key)

        for group in band_plan.groups:
            lowered = group.lowered
            ns = str(lowered.namespace or "")
            group_ranks = frozenset(lowered.group)
            has_inj = lowered.die_injection_ceiling_bytes_per_ms is not None
            for phase in lowered.phases:
                for transfer in phase.transfers:
                    sdma_ms = (
                        transfer.wire_bytes / float(transfer.flow_cap_bytes_per_ms)
                        if transfer.flow_cap_bytes_per_ms is not None else 0.0
                    )
                    for hop in transfer.hops:
                        src_rep, dst_rep = rank_owner.get(int(hop.source)), rank_owner.get(int(hop.destination))
                        if has_inj and hop.source in group_ranks:
                            _add(src_rep, die_injection_resource_name(hop.source, "tx", namespace=ns), transfer.wire_bytes)
                        if has_inj and hop.destination in group_ranks:
                            _add(dst_rep, die_injection_resource_name(hop.destination, "rx", namespace=ns), transfer.wire_bytes)
                        if sdma_ms > 0.0:
                            _add(src_rep, sdma_flow_resource_name(hop.source, "tx", namespace=ns), sdma_ms)
                            _add(dst_rep, sdma_flow_resource_name(hop.destination, "rx", namespace=ns), sdma_ms)

    @staticmethod
    def _cohort_replica_serviced(
        execution: DeclaredGraphReplay,
        expanded_cohort: Mapping[int, tuple[OpSpec, ...]],
        total_serviced: Mapping[str, float],
    ) -> dict[int, dict[str, float]]:
        """Attribute cohort collective link, band-aux, and rank-local serviced work per replica."""
        from mindie_agent.sim.prediction.collectives.ring_pairwise import (
            plan_options as collective_options,
        )
        from mindie_agent.sim.prediction.sharding.local_tp import collective_requires_cohort

        per_rep: dict[int, dict[str, float]] = {p: {} for p in expanded_cohort}
        local_keys_by_rep: dict[int, set[str]] = {p: set() for p in expanded_cohort}
        price_ro = CostModel(
            execution.case,
            hardware=execution.cost.hardware_view,
            primitive_table=execution.cost.primitive_table,
        )
        plan_band: _BandPlanner = execution.topology.band_collective_plan
        accounting: _CollectiveAccounting = execution.topology.accounting
        link_groups: dict[tuple[int, str], list[tuple[int, OpSpec, Recipe, float]]] = {}
        for p, rep_ops in expanded_cohort.items():
            for eop in rep_ops:
                sc = execution.stage_contexts.get((p, eop.stage))
                if sc is not None:
                    local_keys_by_rep[p].update(str(v) for v in sc.resource_names.values())
                if _is_zero_work(eop):
                    continue
                prep_op, prep_recipe = execution.prepare(eop, p)
                link_vol = float(price_ro.price(prep_op, "none").work.get("link", 0.0))
                if link_vol > 0.0 or collective_requires_cohort(prep_op, execution.topology):
                    link_groups.setdefault((eop.stage, _collective_key(eop)), []).append(
                        (p, prep_op, prep_recipe, link_vol),
                    )
        attributed_keys: set[str] = set()
        dp = max(1, execution.case.runtime.parallel.dp)
        for (stage, _ckey), entries in link_groups.items():
            if not any(vol > 0.0 for _, _, _, vol in entries):
                continue
            band_plan: BandCollectivePlan | None = None
            _fp, first_op, first_recipe, _fv = entries[0]
            first_algo = first_recipe.algorithm if isinstance(first_recipe, _CollectiveRecipe) else None
            if first_algo in {"ring", "pairwise"} and not collective_options(first_recipe, first_op):
                vols = {p: vol for p, _, _, vol in entries}
                band_plan = plan_band(
                    first_op, vols, algorithm=first_algo,
                )
            for p, prep_op, prep_recipe, link_vol in entries:
                transport = execution.transport_options_for(prep_op, p, "none")
                acc = accounting(
                    prep_op, p, volume=link_vol,
                    transport=transport, recipe=prep_recipe, band_plan=band_plan,
                )
                for res_key, amount in acc.wire_by_resource.items():
                    if amount:
                        per_rep[p][res_key] = per_rep[p].get(res_key, 0.0) + float(amount)
                        attributed_keys.add(res_key)
            if band_plan is not None:
                rank_owner = {
                    int(rk): r
                    for r in range(dp)
                    for rk in execution.topology.ranks(r, stage)
                }
                ExecutionEnvironment._attribute_band_plan_aux(
                    per_rep, attributed_keys, band_plan, rank_owner,
                )
        for key, value in total_serviced.items():
            if not value or key.startswith("link:") or key in attributed_keys:
                continue
            for p, local_keys in local_keys_by_rep.items():
                if key in local_keys:
                    per_rep[p][key] = float(value)
        if not attributed_keys:
            for key, value in total_serviced.items():
                if value and key.startswith("link:"):
                    for p in per_rep:
                        per_rep[p][key] = float(value)
        return per_rep

    def operator_report(
        self,
        ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec] | OpSpec],
        *,
        input_ready_ms: float = 0,
        recipes: ExecutionProgramSelection | None = None,
        replica: int = 0,
    ) -> dict[str, _ReportValue]:
        replica_ops, multi_mapped = self._replica_ops(ops, replica=replica)
        for rep_ops in replica_ops.values():
            self._validate(rep_ops, allow_external_inputs=True)
        member_to_cohort = self._operator_cohort_plan(replica_ops, recipes)
        cohort_results: dict[
            _CohortKey, tuple[_ReplayResult, DeclaredGraphReplay, dict[int, dict[str, float]]]
        ] = {}
        rows: list[_OperatorRow] = []
        timeline: list[_TimelineRow] = []
        total = 0.0
        all_ops: list[OpSpec] = []
        for rep, rep_ops in replica_ops.items():
            all_ops.extend(rep_ops)
            for idx, op in enumerate(rep_ops):
                cohort_info = member_to_cohort.get((rep, idx))
                if cohort_info is not None:
                    cohort_key, cohort_ops = cohort_info
                    if cohort_key not in cohort_results:
                        isolated_cohort = {
                            p: (replace(peer_op, deps=()),)
                            for p, peer_op in cohort_ops.items()
                        }
                        res_c, exec_c, exp_c = self._run_replicas(
                            isolated_cohort,
                            input_ready_ms=input_ready_ms, recipes=recipes,
                        )
                        rep_serviced = self._cohort_replica_serviced(
                            exec_c, exp_c, res_c["serviced"],
                        )
                        cohort_results[cohort_key] = (res_c, exec_c, rep_serviced)
                    result, execution, rep_serviced = cohort_results[cohort_key]
                    serviced_for_row = rep_serviced.get(rep, {})
                    physical = [row for row in result["rows"] if row["replica"] == rep]
                    ready_times = [
                        row["ready_ms"] for row in physical
                        if row["operator"].get("family") != "barrier"
                    ]
                    start_ms = min(ready_times) if ready_times else float(input_ready_ms)
                    complete_ms = max(
                        (row["complete_ms"] for row in physical),
                        default=float(input_ready_ms),
                    )
                    duration = complete_ms - start_ms
                else:
                    isolated = replace(op, deps=())
                    result, execution, _ = self._run(
                        (isolated,),
                        input_ready_ms=input_ready_ms, recipes=recipes, replica=rep)
                    serviced_for_row = result["serviced"]
                    physical = result["rows"]
                    ready, complete, elapsed = result["charge_ready_ms"], result["complete_ms"], result["duration_ms"]
                    if ready is None or complete is None or elapsed is None:
                        raise ModelingError("standalone_operator_timing_unavailable:" + op.op_id)
                    start_ms, complete_ms, duration = ready, complete, elapsed
                if not physical:
                    raise ModelingError(
                        "standalone_operator_produced_no_event:" + op.op_id)
                total += duration
                row, events = _operator_report_row(
                    op, rep, multi_mapped=multi_mapped, physical=physical,
                    start_ms=start_ms, complete_ms=complete_ms, duration=duration,
                    input_ready_ms=input_ready_ms, serviced=serviced_for_row,
                    execution=execution)
                timeline.extend(events)
                rows.append(row)
        return {
            "schema": "mindie-sim.operators/1",
            "boundary": "standalone_declared_device_programs",
            "operator_occurrences": len(rows),
            "operator_events": len(timeline),
            "operator_sum_ms": total,
            "timeline": timeline,
            "implementation_selections": _selection_records(all_ops),
            "operators": rows,
        }

    def submit_graph(
        self,
        ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec] | OpSpec],
        *,
        input_ready_ms: float = 0,
        external_inputs: _ExternalInputs | None = None,
        execution: DeclaredGraphReplay | None = None,
        replica: int = 0,
        recipes: ExecutionProgramSelection | None = None,
    ) -> tuple[
        ScheduledIteration | dict[int, ScheduledIteration] | None,
        DeclaredGraphReplay,
        _ReplayResult,
        _ExpandedReplicas | tuple[OpSpec, ...],
    ]:
        """Submit one declared graph and return its real ScheduledIteration.

        Callers that compose in an existing Engine use the returned step and
        replay handles. ``graph_report`` waits for the same submission and projects its results.
        """
        replica_ops, mapped = self._replica_ops(ops, replica=replica)
        if not replica_ops or not any(replica_ops.values()):
            raise ModelingError("standalone_graph_requires_op_spec_sequence")
        external = dict(external_inputs or {})
        for rep_ops in replica_ops.values():
            self._validate(rep_ops, allow_external_inputs=bool(external),
                           external_keys=tuple(external))
        result, actual, normalized = self._run_replicas(
            replica_ops, input_ready_ms=input_ready_ms,
            external_inputs=external, execution=execution,
            recipes=recipes, wait=False)
        return (
            result["steps"] if mapped else result["step"],
            actual,
            result,
            normalized if mapped else normalized[replica],
        )

    def graph_report(
        self,
        ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec] | OpSpec],
        *,
        input_ready_ms: float = 0,
        external_inputs: _ExternalInputs | None = None,
        execution: DeclaredGraphReplay | None = None,
        replica: int = 0,
        recipes: ExecutionProgramSelection | None = None,
    ) -> dict[str, _ReportValue]:
        replica_ops, _ = self._replica_ops(ops, replica=replica)
        if not replica_ops or not any(replica_ops.values()):
            raise ModelingError("standalone_graph_requires_op_spec_sequence")
        external = dict(external_inputs or {})
        for rep_ops in replica_ops.values():
            self._validate(rep_ops, allow_external_inputs=bool(external),
                           external_keys=tuple(external))
        result, actual, normalized_by_replica = self._run_replicas(
            replica_ops, input_ready_ms=input_ready_ms,
            external_inputs=external, execution=execution, recipes=recipes)
        all_normalized = tuple(
            op for rep_ops in normalized_by_replica.values() for op in rep_ops
        )
        return {
            "schema": "mindie-sim.graph/1",
            "boundary": "standalone_declared_graph",
            "duration_ms": result["duration_ms"],
            "input_ready_ms": input_ready_ms,
            "charge_ready_ms": result["charge_ready_ms"],
            "complete_ms": result["complete_ms"],
            "replicas": list(replica_ops),
            "operator_occurrences": sum(
                1 for row in result["rows"]
                if row["operator"].get("family") != "barrier"),
            "operator_events": len(result["rows"]),
            "timeline": [_timeline_row(row) for row in result["rows"]],
            "zero_work_joins": result["joins"],
            "implementation_selections": _selection_records(all_normalized),
            "runtime_uid": actual.engine.uid,
            "execution": actual.summary(),
            "operators": [_plain_operator(op) for op in all_normalized],
        }

    def call_report(self, ops: Sequence[OpSpec], *, invocations: int = 1,
                    mode: str = "eager", input_ready_ms: float = 0,
                    max_operators: int = 8192,
                    recipes: _RecipeInput | None = None,
                    replica: int = 0) -> dict[str, _ReportValue]:
        if isinstance(ops, Mapping):
            raise ModelingError("standalone_native_call_requires_op_spec_sequence")
        if not isinstance(invocations, int) or isinstance(invocations, bool) \
                or invocations < 1:
            raise ModelingError("standalone_call_requires_positive_invocations")
        if mode not in {"eager", "graph"}:
            raise ModelingError("standalone_call_mode_requires_eager_or_graph")
        if (not isinstance(max_operators, int) or isinstance(max_operators, bool)
                or max_operators < 1):
            raise ModelingError(
                "standalone_call_requires_positive_operator_budget")
        replica_ops, _ = self._replica_ops(ops, replica=replica)
        declaration = replica_ops[replica]
        if not declaration:
            raise ModelingError("standalone_native_call_requires_op_spec_sequence")
        self._validate(declaration, allow_external_inputs=False)
        captured: list[_CapturedOperator] = []

        def observe(original: OpSpec, replica: int, program: str, ready: Event, complete: Event) -> None:
            captured.append({
                "physical_id": original.op_id,
                "operator": original.to_dict(),
                "replica": replica, "program": program,
                "ready": ready, "complete": complete,
            })

        if any(uses_leaf_program(op) for op in declaration):
            programs = (
                select_execution_programs(self.runtime.kernels) if recipes is None
                else CanonicalOriginSpine.replay_recipes(Slot.of(recipes)) if isinstance(recipes, Mapping)
                else recipes
            )
            recipes = LeafReplayPrograms(programs, self.case)
        execution = self.execution(recipes=recipes, on_operator=observe)
        expanded = tuple(execution.recipes.expand(tuple(_identity_dtype(op) for op in declaration)))
        if len(expanded) * invocations > max_operators:
            raise ModelingError(
                "standalone_call_expanded_operator_budget_exceeded")
        repeated: list[OpSpec] = []
        identifiers = {op.op_id for op in expanded}
        for invocation in range(invocations):
            for op in expanded:
                identifier = f"call{invocation}/{op.op_id}"
                deps = tuple(f"call{invocation}/{dep}" for dep in op.deps
                             if dep in identifiers)
                if set(op.deps) - identifiers:
                    raise ModelingError(
                        "standalone_call_requires_complete_dependencies:"
                        + op.op_id)
                repeated.append(replace(op, op_id=identifier, deps=deps))
        replay_scope = "full" if mode == "graph" else "none"
        result = self._execute(
            execution, tuple(repeated), input_ready_ms=input_ready_ms,
            replay_scope=replay_scope, captured=captured, replica=replica)
        rows = _physical_rows(captured)
        return {
            "schema": "mindie-sim.call-costs/1",
            "boundary": "standalone_declared_call",
            "duration_ms": result["duration_ms"],
            "input_ready_ms": input_ready_ms,
            "charge_ready_ms": result["charge_ready_ms"],
            "complete_ms": result["complete_ms"],
            "protocol": {"invocations": invocations, "mode": mode},
            "replay_scope": replay_scope,
            "physical_operators": len(expanded),
            "expanded_operators": len(repeated),
            "operator_occurrences": sum(
                1 for row in rows
                if row["operator"].get("family") != "barrier"),
            "operator_events": len(rows),
            "timeline": [_timeline_row(row) for row in rows],
            "zero_work_joins": result["joins"],
            "implementation_selections": _selection_records(repeated),
            "runtime_uid": execution.engine.uid,
            "execution": execution.summary(),
            "operators": [_plain_operator(op) for op in repeated],
        }

__all__ = ["ExecutionEnvironment"]
