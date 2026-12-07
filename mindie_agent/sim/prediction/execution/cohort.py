# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Joint collective cohorts, native peer launches, and trace replay helpers.

[Role]
  Bind cross-DP EP/local-TP cohorts, launch joint collective and native peer
  programs onto the shared ``Engine``, record bounded joint-collective
  observations, and manage isolated private schedule trace replay.

[Invariants]
  * All participants in a cross-DP cohort bind before any collective event
    is released; mismatches raise explicit ``ModelingError`` / ``ValueError``.
  * Joint-collective observations copy numeric timestamps on completion and
    never retain live ``Event`` handles.

[Timeouts & Locks]
  Bounded per-execution trace caches (``ISOLATED_SCRIPT_CACHE_LIMIT``,
  ``NATIVE_GROUP_SUMMARY_LIMIT``); no I/O or locks.

[Side-Effect Policy]
  Submits tasks to the caller's Engine and mutates only bounded trace state.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from collections.abc import Mapping as _AbcMapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
    ClassVar,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.ir.op_contracts import PeerTraffic
from mindie_agent.sim.ir.op_extended_contracts import CollectiveExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.ring_pairwise import CollectivePlanOptions
from mindie_agent.sim.prediction.collectives.ring_pairwise import plan_options as collective_options
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import MessageFlow

from ..engine import Event
from ..execution.cohort_traffic import bind_cohort_traffic
from ..program.binding import Recipe, RecipeContext
from .cohort_launch import _bind_native_resource_view, _RankEngine, launch_native_cohort
from .cohort_native import _CohortNativeMixin
from .streams import _collective_native_basis

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.invocation import InvocationTiming
    from mindie_agent.sim.schema.operators import IterationWork, OpSpec
    from mindie_agent.sim.schema.workload import RequestView

    from ..collectives.band_plan import BandCollectivePlan
    from ..collectives.launch import Mc2LaunchView, NativeCohortResult, _LaunchInput
    from ..collectives.readiness import _RankReadiness
    from ..collectives.topology import Topology
    from ..communication import CommunicationWork, RoutedHop, RoutedMessage
    from ..engine import Engine, Resource
    from ..graph import ParticipantProfile
    from ..program.stages import KernelProgram, NativeProgram
    from ..runtime.dp_cohort_dedup import (
        CohortDedupEligibility,
        _DedupEligibilityView,
    )
    from ..runtime.host_submission import ScheduledIteration
    from ..runtime.stage import Program, Stage
    from .cohort_native import _NativeTransport
    from .dispatch import _MemoryBindingInput, _StateAccessRows
    from .streams import _LedgerBoundCost

_Route = Callable[[MessageFlow], "RoutedMessage"]
_RankLists = dict[int, tuple[int, ...]]
_RankPositions = dict[int, tuple[int, int]]
_ReplicaMaps = tuple[_RankLists, _RankLists, _RankPositions, _RankPositions]
_HopSignature = tuple[tuple[float, float, tuple[float, ...]], ...]
_FramePairs = tuple[tuple[int, int], ...]
_TraceSteps = tuple[tuple[float, tuple[str, ...], tuple[tuple[str, float], ...]], ...]
_TracePeaks = tuple[tuple[str, int, float], ...]
_TraceScript = tuple[_TraceSteps, _TracePeaks]
_TraceWaiters = list[tuple[str, Event]]
_ReplicaInputs = _AbcMapping[int, _AbcMapping[str, Event]]
_ReplicaWorks = _AbcMapping[int, "IterationWork"]
_ReplicaSteps = dict[int, "ScheduledIteration"]
_Program: TypeAlias = "Program | NativeProgram"
_Participants = Sequence["CollectiveParticipant"]
_EventTimes = dict[int, float | None]
_T = TypeVar("_T")
_ProgramPair = tuple[dict[int, "Program | None"], dict[int, "Program | None"]]


class _HopDemand(Protocol):
    @property
    def demand(self) -> _AbcMapping[str, float]: ...


def _hop_demand(hop: _HopDemand) -> _AbcMapping[str, float]:
    return hop.demand


if TYPE_CHECKING:
    _PlanOptions = CollectivePlanOptions


    class _StartParticipants(Protocol):
        def __call__(
            self, engine: Engine, name: str, ready_by_rank: _AbcMapping[int, Event], *, owner: str,
        ) -> dict[int, Event]: ...


    class _CohortPlan(Protocol):
        def validate_path_model(self, path_model: str) -> None: ...
        def start_participants(
            self, engine: Engine, name: str, ready_by_rank: _AbcMapping[int, Event], *, owner: str,
        ) -> dict[int, Event]: ...


    class _BandPlanFactory(Protocol):
        def __call__(
            self, op: OpSpec, participants: _AbcMapping[int, float], *, algorithm: str,
        ) -> BandCollectivePlan | None: ...


    class _NativeSymmetry(Protocol):
        def __call__(self, program: NativeProgram, peer_count: int, *,
                     local_rank_count: int = 1) -> bool: ...


    _TransportWork = dict[str, float]
    _LinkByPhase = dict[str, _TransportWork]
    _PipeWork = tuple[tuple[str, float | Fraction], ...]
    _TransportPhases = dict[str, dict[str, float | int | bool]]
    _TransportEdges = tuple[tuple[str, int, int], ...]


    class _NativeMetrics(TypedDict):
        payload_basis: dict[str, str]
        payload_packet_bytes: dict[str, int]
        payload_frames: dict[str, dict[int, int]]
        link_by_phase_by_rank: dict[str, _LinkByPhase]
        work_by_rank: dict[str, _PipeWork]
        transport_by_rank: dict[str, _TransportPhases]
        transport_work_by_rank: dict[str, _TransportWork]
        transport_tx_bytes: float
        transport_rx_bytes: float
        transport_frames: int
        transport_edges: int
        directed_edges: int
        directed_frames: int
        protocol_edges: int
        unresolved_edges: int
        partial: _TransportEdges


    class _NativeCohortReceipt(_NativeMetrics):
        parents: dict[str, Event]
        join: Event
        rank_indices: dict[str, int]


    class _ParticipantObservation(TypedDict):
        replica: int
        ranks: list[int]
        ready_ms: _AbcMapping[int, float | None]
        completion_ms: _AbcMapping[int, float | None]
        parent_complete_ms: float | None
        wait_ms: NotRequired[_AbcMapping[int, float | None]]


    class _BandObservation(TypedDict):
        collective: str
        algorithm: str
        expansion_mode: str
        protocol: str
        phase_count: int
        round_count: int
        startup_scope: str
        startup_us: float
        collective_startup_us: float
        total_wire_bytes: float


    class _JointObservation(TypedDict):
        op_id: str
        group: str
        family: str
        group_axis: str | None
        collective: str
        dtype: str | None
        native_input_bytes: int | None
        native_input_bytes_by_rank: dict[int, int | None]
        link_bytes: float
        link_bytes_by_rank: dict[int, float]
        source_stage: int
        rank_count: int
        occurrence: int
        participants: list[_ParticipantObservation]
        ready_ms_by_rank: _EventTimes
        completion_ms_by_rank: _EventTimes
        parent_complete_ms: _EventTimes
        barrier_ms: NotRequired[float | None]
        band_plan: NotRequired[_BandObservation]
        rendezvous_ready_ms: NotRequired[float | None]
        ready_spread_ms: NotRequired[float]
        critical_rank: NotRequired[int]
        last_completion_ms: NotRequired[float]
        source: NotRequired[dict[str, str | bool | int | list[dict[str, int | str]] | None]]
        occurrences: NotRequired[int]
        last_ready_spread_ms: NotRequired[float]
        last_parent_complete_ms: NotRequired[float | None]


    class _JointStats(TypedDict):
        observations: int
        retained: int
        max_ready_spread_ms: float
        max_rendezvous_delay_ms: float
        critical_rank: int | None


    class _ReadinessObservation(TypedDict):
        op_id: str
        group: NotRequired[str]
        replica: NotRequired[int]
        ready_by_rank: tuple[int, ...]
        context: dict[int, _RankReadiness]


    class _UnresolvedReadiness(TypedDict):
        op_id: str
        group: NotRequired[str]
        replica: NotRequired[int]
        stage: NotRequired[int]
        reason: str


@runtime_checkable
class _AlgorithmRecipe(Protocol):
    @property
    def algorithm(self) -> str | None: ...


@runtime_checkable
class _NativeRecipe(Protocol):
    @property
    def native(self) -> bool: ...


@runtime_checkable
class _PathModelRecipe(Protocol):
    @property
    def path_model(self) -> str | None: ...


if TYPE_CHECKING:
    class _NativeBody(Protocol):
        def start(self, engine: Engine, name: str, ready: Event, /) -> Event: ...


    class _NativeProgramView(Protocol):
        @property
        def program(self) -> _NativeBody: ...


    class _StartWithHandles(Protocol):
        def __call__(
            self, engine: _RankEngine, name: str, ready: Event, *,
            launch: Mc2LaunchView, send_placeholders: _AbcMapping[str, Event],
            transport: _NativeTransport,
        ) -> tuple[Event, _AbcMapping[str, Event | _AbcMapping[str, Event]]]: ...


@runtime_checkable
class _HandleStarter(Protocol):
    @property
    def start_with_handles(self) -> _StartWithHandles: ...


if TYPE_CHECKING:
    class _ReadTransportCells(Protocol):
        def __call__(
            self, transport: _NativeTransport, *, count: bool,
        ) -> Iterable[tuple[int, int, int, int, float | Fraction, int]]: ...


@runtime_checkable
class _TransportCells(Protocol):
    @property
    def transport_cells(self) -> _ReadTransportCells: ...


class _NamedPhase(Protocol):
    @property
    def name(self) -> str: ...


@runtime_checkable
class _NativePhases(Protocol):
    @property
    def phases(self) -> Sequence[_NamedPhase]: ...


@runtime_checkable
class _NativeView(Protocol):
    @property
    def view(self) -> Mc2LaunchView | None: ...


@runtime_checkable
class _NativePeerCount(Protocol):
    @property
    def peer_count(self) -> int: ...


@runtime_checkable
class _RouteMatrix(Protocol):
    @property
    def route_matrix(self) -> Sequence[Sequence[int]] | None: ...


@runtime_checkable
class _FramesForRank(Protocol):
    @property
    def frames_for(self) -> Callable[[int], _AbcMapping[int, int] | Iterable[tuple[int, int]]] | None: ...


@runtime_checkable
class _BasisForRank(Protocol):
    @property
    def payload_basis_for(self) -> Callable[[int], str] | None: ...


@runtime_checkable
class _LocalFramesForRank(Protocol):
    @property
    def local_frames_for(self) -> Callable[[int], int] | None: ...


@runtime_checkable
class _StagedProgram(Protocol):
    @property
    def stages(self) -> Sequence[Stage]: ...


def _native_handles(program: _Program) -> TypeGuard[NativeProgram]:
    from ..program.stages import native_program_binding

    binding = native_program_binding(program)
    if not binding.present:
        return False
    native: _NativeProgramView = binding.value
    return isinstance(native.program, _HandleStarter)


def _source_stage(op: OpSpec) -> int:
    return op.sharding.source_stage.value_or(op.stage)


def _mc2_kind(op: OpSpec) -> str:
    transport = op.execution.transport
    phase = transport.value.mc2_phase if transport.present else EMPTY_SLOT
    return phase.value.kind.value if phase.present and phase.value.kind.present else ""


def _replica_mapping(
    value: _T | _AbcMapping[int, _T], replica: int,
) -> TypeGuard[_AbcMapping[int, _T]]:
    return isinstance(value, _AbcMapping) and replica in value


if TYPE_CHECKING:
    from collections.abc import Collection, Sized

    def _shared_binding(
        value: _T | _AbcMapping[int, _T], replica: int,
    ) -> TypeGuard[_T]:
        return not _replica_mapping(value, replica)

    def _populated(values: Collection[_T | None]) -> TypeGuard[Collection[_T]]:
        return all(value is not None for value in values)

    class _CohortDedupEvaluator(Protocol):
        def __call__(
            self, execution: _CohortMixin, works: _ReplicaWorks, *,
            external_inputs: _ReplicaInputs | None,
            emitted_tokens: _AbcMapping[int, _AbcMapping[str, int]] | None,
            memory_bindings: _MemoryBindingInput | _AbcMapping[int, _MemoryBindingInput] | None,
            state_accesses: _StateAccessRows | _AbcMapping[int, _StateAccessRows] | None,
        ) -> CohortDedupEligibility: ...

    class _DeclaredDedupEvaluator(Protocol):
        def __call__(
            self, execution: _DedupEligibilityView, works: _ReplicaWorks, *,
            external_inputs: _ReplicaInputs | None = None,
            emitted_tokens: _AbcMapping[str, int] | _AbcMapping[int, _AbcMapping[str, int]] | None = None,
            memory_bindings: Sized | None = None,
            state_accesses: Sized | None = None,
        ) -> CohortDedupEligibility: ...

    def _cohort_dedup_contract(
        evaluator: _DeclaredDedupEvaluator,
    ) -> TypeGuard[_CohortDedupEvaluator]:
        # The evaluator only tests whether the three I/O overrides and trace are
        # None. Its external input read also accepts an explicit None.
        from ..runtime.dp_cohort_dedup import evaluate_dp_cohort_dedup
        return evaluator is evaluate_dp_cohort_dedup

    def _has_native_receipt(result: NativeCohortResult) -> TypeGuard[_NativeCohortReceipt]:
        return _NativeCohortReceipt.__required_keys__ <= result.keys()


def _completed_time(event: Event) -> float:
    timestamp = event.time
    if TYPE_CHECKING:
        assert timestamp is not None
    return timestamp


def _context_op(context: RecipeContext) -> OpSpec:
    op = context.op
    if TYPE_CHECKING:
        assert isinstance(op, OpSpec)
    return op


def _invocation_timing(context: RecipeContext) -> InvocationTiming | None:
    timing = context.invocation_timing
    if TYPE_CHECKING:
        assert timing is None or isinstance(timing, InvocationTiming)
    return timing


class _TraceTask(Protocol):
    @property
    def remaining(self) -> _AbcMapping[str, float]: ...

    @property
    def allocation_demands(self) -> _AbcMapping[str, float]: ...

    @property
    def event(self) -> Event: ...


@runtime_checkable
class _ActiveTrace(Protocol):
    @property
    def _trace_prefix(self) -> str | None: ...


if TYPE_CHECKING:
    class _TraceEngine(Protocol):
        @property
        def _tasks(self) -> _AbcMapping[int, _TraceTask]: ...
        @property
        def _script_pending(self) -> tuple[_TraceSteps, _TraceWaiters] | None: ...
        @property
        def _script_pending_key(self) -> Hashable: ...
        @property
        def busy_ms(self) -> dict[str, float]: ...
        @property
        def serviced(self) -> dict[str, float]: ...
        @property
        def peak_allocated(self) -> dict[str, float]: ...
        @property
        def peak_unit_allocated(self) -> dict[tuple[str, int], float]: ...

        def replay_ready(self) -> bool: ...
        def queue_script(self, script_key: Hashable, steps: _TraceSteps,
                         waiters: _TraceWaiters, peaks: _TracePeaks) -> None: ...
        def end_trace(self) -> tuple[bool, _TraceSteps, _TracePeaks]: ...
        def resolve(self, event: Event) -> None: ...


ISOLATED_SCRIPT_CACHE_LIMIT = 1024


class DedupCohort(TypedDict):
    canonical: int
    peers: tuple[int, ...]
    mirror_links: bool


def _remap_canonical_rx_resource(res_key: str, dst_rank: int, canonical_dst: int) -> str:
    """Map peer RX port/injection resource ``dst_rank`` onto canonical ``canonical_dst``."""
    if dst_rank == canonical_dst:
        return res_key
    dst_str = str(dst_rank)
    port_sfx = f":rx:port{dst_str}"
    if res_key.endswith(port_sfx):
        return f"{res_key[:-len(dst_str)]}{canonical_dst}"
    ub_sfx = f"ub_inj:rx:r{dst_str}"
    if res_key.endswith(ub_sfx):
        return f"{res_key[:-len(dst_str)]}{canonical_dst}"
    return res_key


def _remap_routed_hop(
    hop: RoutedHop,
    dst_rank: int,
    canonical_dst: int,
    engine_resources: _AbcMapping[str, Resource],
) -> tuple[bool, RoutedHop]:
    """Remap peer RX resources on one ``RoutedHop`` onto canonical r0 ranks, failing closed."""
    all_orig = (str(hop.resource), *(str(r) for r in hop.additional_resources))
    all_new = tuple(
        _remap_canonical_rx_resource(name, dst_rank, canonical_dst)
        for name in all_orig
    )
    if len(set(all_new)) != len(all_new):
        return False, hop
    for orig_k, new_k in zip(all_orig, all_new, strict=True):
        if new_k != orig_k:
            orig_res = engine_resources.get(orig_k)
            new_res = engine_resources.get(new_k)
            if orig_res is None or new_res is None or float(orig_res.rate) != float(new_res.rate):
                return False, hop
    if all_new == all_orig:
        return True, hop
    return True, replace(hop, resource=all_new[0], additional_resources=all_new[1:])


@dataclass(frozen=True)
class CollectiveParticipant:
    replica: int
    ready: Event
    context: RecipeContext
    recipe: Recipe
    name: str
    completion: Event


class _CohortMixin(_CohortNativeMixin):
    """Cross-DP cohort binding, native launches, and isolated replay traces."""

    if TYPE_CHECKING:
        case: Case
        engine: Engine
        topology: Topology
        namespace: str
        readiness_report: JsonValue | None
        participant_profile: ParticipantProfile | None
        readiness_observations: list[_ReadinessObservation]
        readiness_unresolved: list[_UnresolvedReadiness]
        work: dict[str, float]
        recipes_used: dict[str, int]
        cost: _LedgerBoundCost
        native_group_joins: dict[str, Event]
        _collectives: dict[str, list[CollectiveParticipant]] | None
        _cohort_views: dict[int, tuple[RequestView, ...]] | None
        _dedup_cohorts: list[DedupCohort]
        _joint_collective_limit: int
        _joint_collective_trace: dict[tuple[str, str], _JointObservation] | None
        _joint_collective_ordinals: dict[tuple[str, str | None], int]
        joint_collective_stats: _JointStats | None
        _trace_key: Hashable | None
        _trace_shadows: _TraceWaiters
        _isolated_scripts: ClassVar[dict[Hashable, _TraceScript]]

        def add(
            self, work: IterationWork, replica: int, release_ms: float, *,
            external_inputs: _AbcMapping[str, Event] | None = None,
            emitted_tokens: _AbcMapping[str, int] | None = None,
            memory_bindings: _MemoryBindingInput | None = None,
            state_accesses: _StateAccessRows | None = None,
        ) -> ScheduledIteration: ...

        def _context(self, op: OpSpec, replica: int, scope: str) -> RecipeContext: ...
        def lower_program(self, context: RecipeContext, recipe: Recipe) -> _Program: ...
        def _post_local_tp_transform(self, ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]: ...
        def _start_program(
            self, context: RecipeContext, recipe: Recipe, name: str, ready: Event, *,
            owner: str, replica: int,
        ) -> Event: ...
        def destination_window_resource(self, destination_rank: int, stage: int) -> str | None: ...
        def participant_rank_index(self, replica: int, source_stage: int) -> int | None: ...

    def add_group(
        self, works: _ReplicaWorks, release_ms: float, *,
        external_inputs: _ReplicaInputs | None = None,
        emitted_tokens: _AbcMapping[int, _AbcMapping[str, int]] | None = None,
        memory_bindings: _MemoryBindingInput | _AbcMapping[int, _MemoryBindingInput] | None = None,
        state_accesses: _StateAccessRows | _AbcMapping[int, _StateAccessRows] | None = None,
    ) -> _ReplicaSteps:
        """Compile an EP/local-TP cohort before releasing any collective events."""
        graphs = bind_cohort_traffic(self.case, {r: work.ops for r, work in works.items()})
        from ..sharding.local_tp import local_projection_policy, lower_local_projection_tp_cohort
        policy = local_projection_policy(self.case.runtime)
        graphs = lower_local_projection_tp_cohort(
            graphs, model=self.case.model, runtime=self.case.runtime,
            machine=self.case.machine, policy=policy)
        if policy is not None or self.case.runtime.parallel.linear_sharding.placements:
            graphs = {r: self._post_local_tp_transform(ops) for r, ops in graphs.items()}
        works = {r: replace(work, ops=graphs[r]) for r, work in works.items()}
        self._collectives = {}
        self._cohort_views = {
            int(rank): work.plan.requests
            for r, work in works.items()
            if work.plan.requests or work.mode != "graph"
            for stage in range(max(1, int(self.case.runtime.parallel.pp)))
            for rank in self.topology.ranks(r, stage)
        }

        def per_replica(value: _T | _AbcMapping[int, _T], replica: int) -> _T:
            if _replica_mapping(value, replica):
                return value[replica]
            if TYPE_CHECKING:
                assert _shared_binding(value, replica)
            return value

        from ..runtime.dp_cohort_dedup import evaluate_dp_cohort_dedup
        if TYPE_CHECKING:
            assert _cohort_dedup_contract(evaluate_dp_cohort_dedup)
        dedup_elig = evaluate_dp_cohort_dedup(
            self, works, external_inputs=external_inputs,
            emitted_tokens=emitted_tokens, memory_bindings=memory_bindings,
            state_accesses=state_accesses,
        )
        if dedup_elig.symmetric:
            return self._add_symmetric_group(
                works, release_ms, external_inputs=external_inputs,
                requires_peer_collectives=dedup_elig.requires_peer_collectives,
            )

        steps = {replica: self.add(
            work, replica, release_ms,
            external_inputs=(external_inputs or {}).get(replica),
            emitted_tokens=(emitted_tokens or {}).get(replica),
            memory_bindings=per_replica(memory_bindings, replica),
            state_accesses=per_replica(state_accesses, replica),
        ) for replica, work in works.items()}
        if TYPE_CHECKING:
            assert self._collectives is not None
        for key, participants in self._collectives.items():
            expected_count = len(works)
            op = _context_op(participants[0].context)
            sharding = op.sharding
            axis = sharding.group_axis.value.value if sharding.group_axis.present else ""
            ranks = sharding.group_ranks
            if axis == "local_tp" and ranks:
                src_stage = _source_stage(op)
                group_set = set(ranks)
                expected_count = sum(
                    1 for r in works
                    if set(self.topology.ranks(r, src_stage)) & group_set)
            if len(participants) != expected_count:
                raise ValueError(f"collective_participants_mismatch:{key}")
            if any(isinstance(item.recipe, _AlgorithmRecipe) and item.recipe.algorithm
                   for item in participants):
                self._start_joint_collective(key, participants)
                continue
            native = any(isinstance(item.recipe, _NativeRecipe) and item.recipe.native
                         for item in participants)
            if native:
                self._schedule_native_cohort(key, participants)
                continue
            if all(_context_op(item.context).family == "mc2_transport"
                   for item in participants):
                programs = {item.replica: self.lower_program(
                    item.context, item.recipe) for item in participants}
                if (all(_native_handles(program) for program in programs.values())
                        and self._start_native_cohort(key, participants, programs)):
                    continue
            if self._try_start_cohort_band_collective(key, participants):
                continue
            op = _context_op(participants[0].context)
            source_stage = _source_stage(op)
            local_ready_by_rank: dict[int, Event] = {}
            for item in participants:
                local_ready_by_rank.update({
                    rank: item.ready for rank in
                    self.topology.ranks(item.replica, source_stage)})
            observation = self._begin_joint_observation(
                _context_op(participants[0].context), key, participants,
                local_ready_by_rank, source_stage)
            dependencies = tuple(item.ready for item in participants)
            ready = self.engine.submit(f"group:{key}:ready", after=dependencies, owner="expert_group")
            completions: list[Event] = []
            promises: list[Event] = []
            for item in participants:
                completions.append(self._start_program(
                    item.context, item.recipe, item.name, ready,
                    owner="expert_group", replica=item.replica))
                promises.append(item.completion)

            def release(
                event: Event, events: tuple[Event, ...] = tuple(promises),
                observation: _JointObservation | None = observation,
                local_ready_by_rank: dict[int, Event] = local_ready_by_rank,
                completions: tuple[Event, ...] = tuple(completions), ready: Event = ready,
                participants: tuple[CollectiveParticipant, ...] = tuple(participants),
                source_stage: int = source_stage,
            ) -> None:
                if observation is not None:
                    observation["barrier_ms"] = ready.time
                    observation["participants"] = []
                    for item, completion in zip(participants, completions, strict=True):
                        ranks = self.topology.ranks(item.replica, source_stage)
                        local = {rank: _completed_time(local_ready_by_rank[rank])
                                 for rank in ranks}
                        done = {rank: completion.time for rank in ranks}
                        observation["participants"].append({
                            "replica": item.replica, "ranks": list(ranks),
                            "ready_ms": local, "completion_ms": done,
                            "wait_ms": {rank: _completed_time(ready) - local[rank]
                                        for rank in ranks},
                            "parent_complete_ms": event.time,
                        })
                        observation["ready_ms_by_rank"].update(local)
                        observation["completion_ms_by_rank"].update(done)
                        observation["parent_complete_ms"][item.replica] = event.time
                    self._finish_joint_collective(observation)
                for promise in events:
                    self.engine.resolve(promise)

            self.engine.submit(f"group:{key}", after=completions,
                               on_complete=release, owner="expert_group",
                               native_hook=True)
        self._collectives = None
        self._cohort_views = None
        return steps

    def _collective_peer_replicas(
        self, item0: CollectiveParticipant, replicas: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Exact participating DP replicas for one canonical collective op."""
        op = _context_op(item0.context)
        sharding = op.sharding
        axis = sharding.group_axis.value.value if sharding.group_axis.present else ""
        src_stage = _source_stage(op)
        ranks = sharding.group_ranks
        if axis == "local_tp" and ranks:
            group_set = set(ranks)
            return tuple(
                r for r in replicas
                if set(self.topology.ranks(r, src_stage)) & group_set
            )
        if axis in {"cp", "dcp_dp", "dcp_a2a"}:
            if TYPE_CHECKING:
                assert isinstance(axis, str)
            groups = self.topology.groups(axis, item0.replica, src_stage, sharding=sharding)
            rank_set = {int(rk) for grp in groups for rk in grp}
            if rank_set:
                matched = tuple(
                    r for r in replicas
                    if any(int(rk) in rank_set for rk in self.topology.ranks(r, src_stage))
                )
                if matched:
                    return matched
        if axis == "ep":
            from ..execution.dispatch import cohorts
            for grp in cohorts(self.case.runtime.parallel, self.case.machine):
                if item0.replica in grp:
                    return tuple(r for r in replicas if r in grp)
        return replicas

    def _synthesize_cohort_participants(
        self, item0: CollectiveParticipant, works: _ReplicaWorks,
        peer_replicas: tuple[int, ...],
    ) -> list[CollectiveParticipant]:
        """Build full-cohort CollectiveParticipants sharing canonical ready."""
        op_id = _context_op(item0.context).op_id
        out: list[CollectiveParticipant] = []
        for rep in peer_replicas:
            if rep == item0.replica:
                out.append(item0)
                continue
            wr = works[rep]
            op_r = next((op for op in wr.ops if op.op_id == op_id), None)
            if op_r is None:
                raise ModelingError(f"cohort_peer_context_missing:{rep}:{op_id}")
            ctx_r = self._context(op_r, rep, wr.replay_scope)
            name_r = f"{self.namespace}r{rep}:i{wr.plan.iteration}:{op_r.op_id}"
            comp_r = self.engine.future(name_r + ":collective")
            out.append(CollectiveParticipant(
                rep, item0.ready, ctx_r, item0.recipe, name_r, comp_r,
            ))
        return out

    def _add_symmetric_group(
        self, works: _ReplicaWorks, release_ms: float, *,
        external_inputs: _ReplicaInputs | None = None,
        requires_peer_collectives: bool = False,
    ) -> _ReplicaSteps:
        """Execute one canonical replica for a provably symmetric DP cohort."""
        from ..runtime.dp_cohort_dedup import (
            can_dedup_collective_to_canonical,
            is_symmetric_native_program,
            mirror_deduplicated_step,
            scale_dedup_accounting,
        )
        replicas = tuple(sorted(works))
        r0 = replicas[0]
        peers = replicas[1:]
        base_work = dict(self.work)
        base_recipes = dict(self.recipes_used)
        base_cost_counts = dict(self.cost.counts)

        step0 = self.add(
            works[r0], r0, release_ms,
            external_inputs=(external_inputs or {}).get(r0),
        )
        can_r0_only = can_dedup_collective_to_canonical(
            self.topology, self.engine,
            requires_peer_collectives=requires_peer_collectives,
        )
        used_r0_only_links = False

        if TYPE_CHECKING:
            assert self._collectives is not None
        for key, participants in self._collectives.items():
            item0 = participants[0]
            peer_replicas = self._collective_peer_replicas(item0, replicas)
            if isinstance(item0.recipe, _AlgorithmRecipe) and item0.recipe.algorithm:
                synth = self._synthesize_cohort_participants(item0, works, peer_replicas)
                self._start_joint_collective(key, synth)
                continue
            if isinstance(item0.recipe, _NativeRecipe) and item0.recipe.native:
                if can_r0_only and self._schedule_canonical_native_cohort(
                    key, item0, peer_replicas, is_symmetric_native_program,
                ):
                    used_r0_only_links = True
                    continue
                synth = self._synthesize_cohort_participants(item0, works, peer_replicas)
                self._schedule_native_cohort(key, synth)
                continue
            if _context_op(item0.context).family == "mc2_transport":
                prog0 = self.lower_program(item0.context, item0.recipe)
                if _native_handles(prog0):
                    if can_r0_only and self._start_canonical_native_cohort(
                        key, item0, prog0, peer_replicas,
                        is_symmetric_fn=is_symmetric_native_program,
                    ):
                        used_r0_only_links = True
                        continue
                    synth = self._synthesize_cohort_participants(item0, works, peer_replicas)
                    progs = {
                        p.replica: (prog0 if p.replica == r0
                                    else self.lower_program(p.context, p.recipe))
                        for p in synth
                    }
                    if self._start_native_cohort(key, synth, progs):
                        continue
            synth_band = self._synthesize_cohort_participants(item0, works, peer_replicas)
            if self._try_start_cohort_band_collective(
                key, synth_band, symmetric_canonical_only=can_r0_only,
            ):
                continue
            for p in synth_band:
                if p is not item0 and not p.completion.done:
                    self.engine.resolve(p.completion)
            if can_r0_only:
                comp0 = self._start_program(
                    item0.context, item0.recipe, item0.name, item0.ready,
                    owner="expert_group", replica=item0.replica,
                )

                def _resolve_canonical(_ev: Event, promise: Event = item0.completion) -> None:
                    self.engine.resolve(promise)

                self.engine.on_complete(comp0, _resolve_canonical, native_hook=True)
                used_r0_only_links = True
            else:
                synth = self._synthesize_cohort_participants(item0, works, peer_replicas)
                ready = self.engine.submit(
                    f"group:{key}:ready", after=(item0.ready,), owner="expert_group",
                )
                completions = [
                    self._start_program(
                        p.context, p.recipe, p.name, ready,
                        owner="expert_group", replica=p.replica,
                    )
                    for p in synth
                ]
                promises = tuple(p.completion for p in synth)

                def _release(_ev: Event, events: tuple[Event, ...] = promises) -> None:
                    for ev in events:
                        self.engine.resolve(ev)

                self.engine.submit(
                    f"group:{key}", after=completions,
                    on_complete=_release, owner="expert_group", native_hook=True,
                )

        scale_dedup_accounting(
            self, base_work, base_recipes, base_cost_counts, len(replicas),
        )
        self._dedup_cohorts.append({
            "canonical": r0,
            "peers": peers,
            "mirror_links": used_r0_only_links,
        })
        self._collectives = None
        self._cohort_views = None
        steps = {r0: step0}
        for rep in peers:
            steps[rep] = mirror_deduplicated_step(step0, rep, works[rep])
        return steps

    def _schedule_canonical_native_cohort(
        self, key: str, item0: CollectiveParticipant, peer_replicas: tuple[int, ...],
        is_symmetric_fn: _NativeSymmetry,
    ) -> bool:
        """Defer-launch one canonical native MC2 rank when 5-part reciprocity holds."""
        prog0 = self.lower_program(item0.context, item0.recipe)
        if not _native_handles(prog0):
            return False
        return self._start_canonical_native_cohort(
            key, item0, prog0, peer_replicas, defer=True,
            is_symmetric_fn=is_symmetric_fn,
        )

    def _canonical_replica_maps(
        self, group: tuple[int, ...], peer_replicas: tuple[int, ...], source_stage: int, local_k: int,
    ) -> _ReplicaMaps | None:
        """Return per-replica sorted ranks, group indices, and rank/index position maps."""
        group_rank_to_idx = {rk: idx for idx, rk in enumerate(group)}
        rep_ranks_map: dict[int, tuple[int, ...]] = {}
        rep_indices_map: dict[int, tuple[int, ...]] = {}
        rank_to_rep_pos: dict[int, tuple[int, int]] = {}
        idx_to_rep_pos: dict[int, tuple[int, int]] = {}
        for rep in peer_replicas:
            rep_ranks = tuple(sorted({int(rk) for rk in self.topology.ranks(rep, source_stage)}))
            if len(rep_ranks) != local_k:
                return None
            rep_indices = tuple(
                group_rank_to_idx[rk] for rk in rep_ranks if rk in group_rank_to_idx
            )
            if len(rep_indices) != local_k:
                return None
            rep_ranks_map[rep] = rep_ranks
            rep_indices_map[rep] = rep_indices
            for pos, (rk, idx) in enumerate(zip(rep_ranks, rep_indices, strict=True)):
                rank_to_rep_pos[rk] = (rep, pos)
                idx_to_rep_pos[idx] = (rep, pos)
        return rep_ranks_map, rep_indices_map, rank_to_rep_pos, idx_to_rep_pos

    def _verify_canonical_cohort_reciprocity(
        self, prog0: NativeProgram, transport: _NativeTransport, peer_replicas: tuple[int, ...],
        source_stage: int, is_symmetric_fn: _NativeSymmetry | None,
    ) -> tuple[bool, int, tuple[int, ...]]:
        """5-part physical reciprocity & contention symmetry gate (fail-closed)."""
        group = tuple(int(rk) for rk in (transport.get("group") or ()))
        local_sources = tuple(sorted({int(rk) for rk in (transport.get("sources") or ())}))
        n_reps = len(peer_replicas)
        if not group or not local_sources or n_reps <= 0:
            return False, 0, ()
        ep_width = len(group)
        local_k = len(local_sources)
        # Part 1: Isomorphic membership (ep_group_width == n_replicas * len(local_sources)).
        if n_reps * local_k != ep_width:
            return False, 0, ()
        rep_maps = self._canonical_replica_maps(group, peer_replicas, source_stage, local_k)
        if rep_maps is None:
            return False, 0, ()
        rep_ranks_map, rep_indices_map, rank_to_rep_pos, _ = rep_maps
        # Part 2: Replica-block directed reciprocity & replica isomorphism.
        if is_symmetric_fn is not None and not is_symmetric_fn(
            prog0, ep_width, local_rank_count=local_k,
        ):
            return False, 0, ()
        # Part 3: Symmetric routed twin path + cross-replica wire/latency/rate isomorphism.
        route = transport.get("route")
        native: _NativeProgramView = prog0
        inner = native.program
        if (callable(route) and isinstance(inner, _TransportCells)
                and not self._verify_canonical_route_symmetry(
                inner, route, transport, peer_replicas,
                rep_ranks_map, rep_indices_map, rank_to_rep_pos,
        )):
            return False, 0, ()
        return True, ep_width, local_sources

    def _verify_canonical_route_symmetry(
        self, inner: _TransportCells, route: _Route, transport: _NativeTransport,
        peer_replicas: tuple[int, ...], rep_ranks_map: _RankLists,
        rep_indices_map: _RankLists, rank_to_rep_pos: _RankPositions,
    ) -> bool:
        """Verify replica-twin hop symmetry, cross-replica isomorphism, and RX remap safety."""
        engine_res = self.engine.resources

        def _hop_sig(routed: RoutedMessage) -> _HopSignature:
            return tuple(
                (
                    float(hop.wire_bytes),
                    float(hop.latency_ms),
                    tuple(sorted(
                        float(engine_res[r].rate)
                        for r in _hop_demand(hop)
                        if r in engine_res
                    )),
                )
                for hop in routed.hops
            )

        phases_set = {p.name for p in (inner.phases if isinstance(inner, _NativePhases) else ())}
        count_modes = (False, True) if "count_status_exchange" in phases_set else (False,)
        for is_count in count_modes:
            ref_sigs: list[_HopSignature] | None = None
            for rep in peer_replicas:
                rep_ranks = rep_ranks_map[rep]
                rep_set = set(rep_ranks)
                rep_transport: _NativeTransport = {**transport, "sources": rep_indices_map[rep]}
                rep_sigs: list[_HopSignature] = []
                for _si, _di, src, dst, useful, _frames in inner.transport_cells(
                    rep_transport, count=is_count,
                ):
                    if useful <= 0 or src == dst or (src in rep_set and dst in rep_set):
                        continue
                    src_info = rank_to_rep_pos.get(int(src))
                    dst_info = rank_to_rep_pos.get(int(dst))
                    if src_info is None or dst_info is None:
                        return False
                    twin_src = rep_ranks_map[dst_info[0]][src_info[1]]
                    twin_dst = rep_ranks[dst_info[1]]
                    routed_fwd = route(MessageFlow(src, dst, float(useful)))
                    routed_twin = route(MessageFlow(twin_src, twin_dst, float(useful)))
                    fwd_sig = _hop_sig(routed_fwd)
                    if fwd_sig != _hop_sig(routed_twin):
                        return False
                    if rep == peer_replicas[0]:
                        for hop in routed_fwd.hops:
                            ok_rx, _ = _remap_routed_hop(hop, int(dst), int(twin_dst), engine_res)
                            if not ok_rx:
                                return False
                    rep_sigs.append(fwd_sig)
                rep_sigs.sort()
                if ref_sigs is None:
                    ref_sigs = rep_sigs
                elif rep_sigs != ref_sigs:
                    return False
        return True

    def _build_canonical_launch_view(
        self, bound: NativeProgram, source_view: Mc2LaunchView, rank0: int, ep_width: int,
        res_names: _AbcMapping[str, str],
    ) -> tuple[Mc2LaunchView, _FramePairs, str]:
        """Construct the canonical ``Mc2LaunchView`` and ``(p_frames, p_basis)``."""
        labels = tuple(i for i in range(ep_width) if i != rank0)
        node = int(self.case.machine.ranks_per_node)
        native: _NativeProgramView = bound
        inner = native.program
        match inner:
            case _RouteMatrix(route_matrix=route_matrix):
                has_route_matrix = route_matrix is not None
            case _:
                has_route_matrix = False
        frames_for = inner.frames_for if isinstance(inner, _FramesForRank) else None
        frames_raw = (
            frames_for(rank0) if (has_route_matrix and callable(frames_for))
            else source_view.payload_frames
        )
        if isinstance(frames_raw, _AbcMapping):
            p_frames = tuple(sorted((int(p), int(f)) for p, f in frames_raw.items() if int(f) > 0))
        elif frames_raw:
            p_frames = tuple(sorted((int(x[0]), int(x[1])) for x in frames_raw if int(x[1]) > 0))
        else:
            p_frames = ()
        match inner:
            case _BasisForRank(payload_basis_for=basis_for):
                pass
            case _:
                basis_for = None
        p_basis = str(basis_for(rank0) if callable(basis_for)
                      else source_view.payload_basis)
        local_for = (inner.local_frames_for if isinstance(inner, _LocalFramesForRank) else None)
        p_local = int((local_for(rank0) if (has_route_matrix and callable(local_for))
                       else source_view.payload_local_frames) or 0)
        view = replace(
            source_view,
            rank=rank0, peer_labels=labels,
            peer_classes=tuple(
                source_view.peer_classes if source_view.rank == rank0 else ()
            ),
            peer_weights=tuple(
                source_view.peer_weights if source_view.rank == rank0 else ()
            ),
            node_ranks=node,
            intra_latency_ms=source_view.intra_latency_ms,
            inter_latency_ms=source_view.inter_latency_ms,
            resource_names=tuple(sorted((str(k), str(v)) for k, v in dict(res_names).items())),
            payload_frames=p_frames,
            payload_packet_bytes=int(source_view.payload_packet_bytes or 0),
            payload_basis=p_basis,
            payload_local_frames=p_local,
        )
        return view, p_frames, p_basis

    def _record_canonical_group_launch(
        self, key: str, item0: CollectiveParticipant, bound: NativeProgram,
        view: Mc2LaunchView, p_frames: _FramePairs, p_basis: str, peer_replicas: tuple[int, ...],
        source_stage: int, transport: _NativeTransport, phase_names: tuple[str, ...],
    ) -> None:
        """Record full-cohort ``native_group_launches`` receipt by exact replica symmetry."""
        rep_ranks = tuple(sorted(
            int(rk) for r in peer_replicas
            if (rk := self.participant_rank_index(r, source_stage)) is not None
        ))
        n_reps = len(peer_replicas)
        phases_set = set(phase_names)
        native: _NativeProgramView = bound
        inner_prog = native.program
        payload_edges_r0 = count_edges_r0 = 0
        payload_frames_r0 = count_frames_r0 = 0
        payload_bytes_r0 = count_bytes_r0 = 0.0
        if isinstance(inner_prog, _TransportCells):
            for _si, _di, _src, _dst, useful, c_frames in inner_prog.transport_cells(
                transport, count=False,
            ):
                if useful > 0:
                    payload_edges_r0 += 1
                    payload_frames_r0 += int(c_frames)
                    payload_bytes_r0 += float(useful)
            if "count_status_exchange" in phases_set:
                for _si, _di, _src, _dst, useful, c_frames in inner_prog.transport_cells(
                    transport, count=True,
                ):
                    if useful > 0:
                        count_edges_r0 += 1
                        count_frames_r0 += int(c_frames)
                        count_bytes_r0 += float(useful)
        p_edges = payload_edges_r0 * n_reps
        c_edges = count_edges_r0 * n_reps
        p_frames_tot = payload_frames_r0 * n_reps
        c_frames_tot = count_frames_r0 * n_reps
        tx_b = (payload_bytes_r0 + count_bytes_r0) * n_reps
        kind = _mc2_kind(_context_op(item0.context))
        self.native_group_launches[key] = {
            "op_id": key,
            "kind": kind,
            "launch_mode": "cohort",
            "ranks": rep_ranks,
            "payload_basis": {f"group:{key}:r{r}": p_basis for r in peer_replicas},
            "payload_packet_bytes": {
                f"group:{key}:r{r}": view.payload_packet_bytes for r in peer_replicas
            },
            "payload_frames": {f"group:{key}:r{r}": dict(p_frames) for r in peer_replicas},
            "link_by_phase_by_rank": {},
            "work_by_rank": {},
            "transport_by_rank": {},
            "transport_work_by_rank": {},
            "transport_tx_bytes": tx_b,
            "transport_rx_bytes": tx_b,
            "transport_frames": p_frames_tot + c_frames_tot,
            "transport_edges": p_edges,
            "total_edges": p_edges + c_edges,
            "payload_edges": p_edges,
            "count_edges": c_edges,
            "directed_edges": p_edges,
            "directed_frames": p_frames_tot,
            "protocol_edges": 0,
            "unresolved_edges": 0,
            "partial": (),
        }

    def _start_canonical_native_cohort(
        self, key: str, item0: CollectiveParticipant, prog0: NativeProgram,
        peer_replicas: tuple[int, ...], *, defer: bool = False,
        is_symmetric_fn: _NativeSymmetry | None = None,
    ) -> bool:
        """Launch canonical MC2 replica gated by 5-part reciprocity, zero reverse aliasing."""
        op = _context_op(item0.context)
        source_stage = _source_stage(op)
        rank0 = self.participant_rank_index(item0.replica, source_stage)
        if rank0 is None:
            return False
        transport = self.native_transport(_context_op(item0.context), item0.replica).copy()
        ok, ep_width, local_sources = self._verify_canonical_cohort_reciprocity(
            prog0, transport, peer_replicas, source_stage, is_symmetric_fn,
        )
        if not ok or not 0 <= rank0 < ep_width:
            return False

        r0_ranks = tuple(sorted({int(rk) for rk in self.topology.ranks(item0.replica, source_stage)}))
        group = tuple(int(rk) for rk in (transport.get("group") or ()))
        local_k = len(local_sources)
        rep_maps = self._canonical_replica_maps(group, peer_replicas, source_stage, local_k)
        if rep_maps is None or item0.replica not in rep_maps[0]:
            return False
        rep_ranks_map, rep_indices_map, rank_to_rep_pos, idx_to_rep_pos = rep_maps
        r0_ranks = rep_ranks_map[item0.replica]
        r0_indices = rep_indices_map[item0.replica]
        r0_rank_set = set(r0_ranks)
        r0_idx_set = set(r0_indices)

        orig_dest_mem = dict(transport.get("destination_memory") or {})
        if r0_ranks and orig_dest_mem:
            r0_hbm_by_pos = tuple(
                self.destination_window_resource(rk, source_stage) for rk in r0_ranks
            )
            mapped_dest_mem: dict[int, str | None] = {}
            for rk, mem_name in orig_dest_mem.items():
                if not mem_name:
                    continue
                rk_i = int(rk)
                if rk_i in r0_rank_set:
                    mapped_dest_mem[rk_i] = mem_name
                else:
                    info = rank_to_rep_pos.get(rk_i)
                    pos = info[1] if info is not None else 0
                    mapped_dest_mem[rk_i] = r0_hbm_by_pos[pos] or r0_hbm_by_pos[0]
            transport["destination_memory"] = mapped_dest_mem

        orig_route = transport.get("route")
        if callable(orig_route):
            engine_res = self.engine.resources
            peer_to_r0_rank = {
                int(rk): int(r0_ranks[pos])
                for rk, (rep_id, pos) in rank_to_rep_pos.items()
                if rep_id != item0.replica
            }

            def _canonical_route(flow: MessageFlow) -> RoutedMessage:
                routed = orig_route(flow)
                dst_i = int(flow.destination)
                canon_dst = peer_to_r0_rank.get(dst_i)
                if canon_dst is None:
                    return routed
                new_hops = []
                changed = False
                for hop in routed.hops:
                    ok_rx, new_hop = _remap_routed_hop(hop, dst_i, canon_dst, engine_res)
                    if ok_rx and new_hop is not hop:
                        new_hops.append(new_hop)
                        changed = True
                    else:
                        new_hops.append(hop)
                return replace(routed, hops=tuple(new_hops)) if changed else routed

            transport["route"] = _canonical_route

        canonical_mirror: dict[tuple[int, int], tuple[int, int]] = {}
        for src_pos, si in enumerate(r0_indices):
            for di, (dst_rep, dst_pos) in idx_to_rep_pos.items():
                if di not in r0_idx_set:
                    canonical_mirror[(si, di)] = (rep_indices_map[dst_rep][src_pos], r0_indices[dst_pos])
        transport["canonical_mirror"] = canonical_mirror
        transport["canonical_frame_mirror"] = True

        res_names = self.native_resource_names(
            item0.context, prog0, rank=rank0, replica=item0.replica)
        bind_resource_view: Callable[
            [NativeProgram, _AbcMapping[str, str], Engine], NativeProgram
        ] = _bind_native_resource_view
        bound = bind_resource_view(prog0, res_names, self.engine)
        native: _NativeProgramView = bound
        inner = native.program
        source_view = inner.view if isinstance(inner, _NativeView) else None
        if source_view is None:
            return False
        view, p_frames, p_basis = self._build_canonical_launch_view(
            bound, source_view, rank0, ep_width, res_names,
        )
        name0 = f"group:{key}:r{item0.replica}"
        phase_names = tuple(p.name for p in (inner.phases if isinstance(inner, _NativePhases) else ()))

        def _launch(_event: Event | None = None) -> None:
            rank_eng = _RankEngine(self.engine, res_names)
            finish, _handles = bound.start_with_handles(
                rank_eng, name0, item0.ready,
                launch=view, send_placeholders={}, transport=transport,
            )

            def _resolve_canonical(_e: Event, promise: Event = item0.completion) -> None:
                self.engine.resolve(promise)

            self.engine.on_complete(finish, _resolve_canonical, native_hook=True)

        if defer:
            self.engine.submit(
                f"group:{key}:native_wait:r{item0.replica}",
                after=(item0.ready,), owner="expert_group",
                on_complete=_launch, native_hook=True,
            )
        else:
            _launch()

        self._record_canonical_group_launch(
            key, item0, bound, view, p_frames, p_basis,
            peer_replicas, source_stage, transport, phase_names,
        )
        return True

    def _begin_joint_observation(
        self, op: OpSpec, key: str, participants: _Participants,
        ready_by_rank: _AbcMapping[int, Event], source_stage: int,
    ) -> _JointObservation | None:
        """Allocate one bounded record for an actual cohort rendezvous."""
        if self._joint_collective_trace is None:
            return None
        collective, _expected_bytes, expected_dtype = _collective_native_basis(
            op, len(ready_by_rank))
        axis = (op.sharding.group_axis.value.value if op.sharding.group_axis.present
                else "tp")
        occurrence = self._joint_collective_ordinals.get((op.family, axis), 0)
        self._joint_collective_ordinals[(op.family, axis)] = occurrence + 1
        link_by_rank: dict[int, float] = {}
        native_by_rank: dict[int, int | None] = {}
        for item in participants:
            ranks = self.topology.ranks(item.replica, source_stage)
            _, native, _ = _collective_native_basis(
                _context_op(item.context), len(ready_by_rank))
            value = (int(native) if native is not None
                     and native.denominator == 1 else None)
            link_value = item.context.native_work.get(
                "link", _context_op(item.context).link_bytes)
            for rank in ranks:
                link_by_rank[rank] = link_value
                native_by_rank[rank] = value
        if native_by_rank and all(value is not None for value in native_by_rank.values()):
            native_values = native_by_rank.values()
            if TYPE_CHECKING:
                assert _populated(native_values)
            native_total = sum(native_values)
        else:
            native_total = None
        return {
            "op_id": op.op_id, "group": key,
            "family": op.family, "group_axis": axis,
            "collective": collective, "dtype": expected_dtype,
            "native_input_bytes": native_total,
            "native_input_bytes_by_rank": native_by_rank,
            "link_bytes": sum(link_by_rank.values()),
            "link_bytes_by_rank": link_by_rank,
            "source_stage": source_stage,
            "rank_count": len(ready_by_rank), "occurrence": occurrence,
            "participants": [], "ready_ms_by_rank": {},
            "completion_ms_by_rank": {}, "parent_complete_ms": {},
        }

    def _start_joint_collective(self, key: str, participants: _Participants) -> dict[int, Event]:
        """Bind one physical cohort while retaining each replica's readiness."""
        first = participants[0]
        algorithm = first.recipe.algorithm if isinstance(first.recipe, _AlgorithmRecipe) else None
        options_for: Callable[[Recipe, OpSpec], _PlanOptions] = collective_options
        plan_options = options_for(first.recipe, _context_op(first.context))
        path_model = first.recipe.path_model if isinstance(first.recipe, _PathModelRecipe) else None
        op = _context_op(first.context)

        def declaration(item: OpSpec) -> tuple[str, str, int, Slot[int], Slot[PeerTraffic], str]:
            sharding = item.sharding
            transport = item.execution.transport
            return (
                sharding.collective.value if sharding.collective.present else item.family,
                sharding.group_axis.value.value if sharding.group_axis.present else "tp",
                sharding.source_stage.value_or(item.stage),
                sharding.steps, sharding.peer_traffic,
                transport.value.peer_volume_basis.text_or("per_rank") if transport.present else "per_rank",
            )

        for item in participants:
            if ((item.recipe.algorithm if isinstance(item.recipe, _AlgorithmRecipe) else None) != algorithm
                    or options_for(item.recipe, _context_op(item.context)) != plan_options
                    or (item.recipe.path_model if isinstance(item.recipe, _PathModelRecipe) else None) != path_model
                    or declaration(_context_op(item.context)) != declaration(op)):
                raise ModelingError(f"joint_collective_declarations_differ:{key}")
            if any(value for role, value in item.context.native_work.items() if role != "link"):
                raise ModelingError(f"{algorithm}_collective_requires_transport_only_work")
        participants_vol = {
            item.replica: item.context.native_work.get("link", 0)
            for item in participants
        }
        band_plan_for: _BandPlanFactory = self.topology.band_collective_plan
        plan: _CohortPlan | None = (
            band_plan_for(
                op, participants_vol, algorithm=algorithm,
            )
            if (algorithm in {"ring", "pairwise"} and not plan_options)
            else None
        )
        if plan is None:
            if TYPE_CHECKING:
                assert algorithm is not None
            plan = self.topology.joint_plan(op, participants_vol, algorithm=algorithm, **plan_options)
        if TYPE_CHECKING:
            assert path_model is not None
        plan.validate_path_model(path_model)
        source_stage = _source_stage(op)
        ready_by_rank = {}
        for item in participants:
            timing = _invocation_timing(item.context)
            ready = item.ready
            if timing is not None and timing.startup_ms:
                ready = self.engine.submit(
                    item.name + ":device_startup", after=(ready,), latency=timing.startup_ms,
                    owner=f"replica:{item.replica}")
            ready_by_rank.update({rank: ready for rank in
                                  self.topology.ranks(item.replica, source_stage)})
        if self.readiness_report:
            from ..collectives.readiness import bind_pipeline_ready
            try:
                collective, expected_bytes, expected_dtype = _collective_native_basis(
                    op, len(ready_by_rank))
                transport = op.execution.transport
                collective_decl = transport.value.collective if transport.present else EMPTY_SLOT
                declared = collective_decl.value_or(CollectiveExecutionDeclaration())
                connection_id = next(iter(declared.collective_connection_id.entries), None)
                ordinal = next(iter(declared.collective_call_ordinal.entries), None)
                call_id = next(iter(declared.collective_call_id.entries), None)
                if TYPE_CHECKING:
                    assert expected_dtype is None or isinstance(expected_dtype, str)
                    assert connection_id is None or isinstance(connection_id, str)
                    assert ordinal is None or isinstance(ordinal, int)
                    assert call_id is None or isinstance(call_id, str)
                context = bind_pipeline_ready(
                    self.readiness_report, ready_by_rank,
                    expected_collective=collective,
                    expected_bytes=(int(expected_bytes)
                                    if expected_bytes is not None
                                    and expected_bytes.denominator == 1
                                    else None),
                    expected_dtype=expected_dtype,
                    expected_group_size=len(ready_by_rank),
                    connection_id=connection_id,
                    ordinal=ordinal,
                    call_id=call_id)
            except ModelingError as exc:
                self.readiness_unresolved.append({
                    "op_id": op.op_id, "group": key, "reason": str(exc)})
            else:
                self.readiness_observations.append({
                    "op_id": op.op_id, "group": key,
                    "ready_by_rank": tuple(sorted(ready_by_rank)),
                    "context": context,
                })
        completions = plan.start_participants(
            self.engine, first.name + ":cohort", ready_by_rank, owner="expert_group")
        observation = self._begin_joint_observation(
            op, key, participants, ready_by_rank, source_stage)
        pending = [len(participants)] if observation is not None else None
        for item in participants:
            ranks = self.topology.ranks(item.replica, source_stage)
            dependencies = [completions[rank] for rank in ranks]
            timing = _invocation_timing(item.context)
            minimum = max(item.context.minimum_ms, timing.minimum_ms if timing else 0)
            if minimum:
                dependencies.append(self.engine.submit(
                    item.name + ":observation", after=(item.ready,),
                    latency=minimum, owner=f"replica:{item.replica}"))

            def cohort_complete(
                event: Event, item: CollectiveParticipant = item, ranks: tuple[int, ...] = ranks,
                observation: _JointObservation | None = observation, pending: list[int] | None = pending,
            ) -> None:
                if observation is not None:
                    ready = {rank: ready_by_rank[rank].time for rank in ranks}
                    completion = {rank: completions[rank].time for rank in ranks}
                    observation["participants"].append({
                        "replica": item.replica, "ranks": list(ranks),
                        "ready_ms": ready, "completion_ms": completion,
                        "parent_complete_ms": event.time,
                    })
                    observation["ready_ms_by_rank"].update(ready)
                    observation["completion_ms_by_rank"].update(completion)
                    observation["parent_complete_ms"][item.replica] = event.time
                    if TYPE_CHECKING:
                        assert pending is not None
                    pending[0] -= 1
                    if pending[0] == 0:
                        self._finish_joint_collective(observation)
                self.engine.resolve(item.completion)

            self.engine.submit(
                item.name + ":cohort_complete", after=dependencies,
                owner=f"replica:{item.replica}", on_complete=cohort_complete,
                native_hook=True)
        return completions

    def _split_cohort_band_programs(
        self, band_plan: BandCollectivePlan, active_items: _Participants,
    ) -> _ProgramPair | tuple[None, None]:
        pre_by_replica: dict[int, Program | None] = {}
        post_by_replica: dict[int, Program | None] = {}
        for item in active_items:
            base_prog = self.lower_program(item.context, item.recipe)
            if not isinstance(base_prog, _StagedProgram):
                return None, None
            local_res = frozenset(item.context.resource_names.values())
            extra_links = frozenset(k for k in item.context.work if k not in local_res)
            if TYPE_CHECKING:
                assert isinstance(base_prog, KernelProgram)
            pre_prog, post_prog = band_plan.split_local_programs(
                item.context, base_prog, extra_link_names=extra_links,
            )
            pre_by_replica[item.replica] = pre_prog
            post_by_replica[item.replica] = post_prog
        return pre_by_replica, post_by_replica

    def _try_start_cohort_band_collective(
        self, key: str, participants: _Participants, *, symmetric_canonical_only: bool = False,
    ) -> bool:
        """Bind ONE cohort-wide BandCollectivePlan over all participating ranks."""
        first = participants[0]
        op = _context_op(first.context)
        if op.execution.moe.megamoe_geometry.present:
            return False
        participants_vol = {
            item.replica: item.context.native_work.get("link", 0)
            for item in participants
        }
        if not any(participants_vol.values()) and not op.sharding.peer_traffic.present:
            return False
        try:
            band_plan_for: _BandPlanFactory = self.topology.band_collective_plan
            band_plan = band_plan_for(
                op, participants_vol, algorithm="auto",
            )
        except ModelingError as exc:
            if str(exc).startswith("joint_collective_group_membership"):
                return False
            raise
        if band_plan is not None:
            band_plan.register_die_injection_resources(self.engine)
        if band_plan is None:
            return False
        accounting: Callable[[], CommunicationWork] = band_plan.accounting
        if not set(accounting().wire_by_resource).issubset(self.engine.resources):
            return False
        active_items = (first,) if symmetric_canonical_only else tuple(participants)
        pre_by_replica, post_by_replica = self._split_cohort_band_programs(band_plan, active_items)
        if pre_by_replica is None:
            return False
        if TYPE_CHECKING:
            assert post_by_replica is not None

        source_stage = _source_stage(op)
        net_ready_by_replica: dict[int, Event] = {}
        for item in active_items:
            timing = _invocation_timing(item.context)
            start_ready = item.ready
            if timing is not None and timing.startup_ms:
                start_ready = self.engine.submit(
                    item.name + ":device_startup", after=(start_ready,),
                    latency=timing.startup_ms, owner=f"replica:{item.replica}",
                )
            pre_prog = pre_by_replica[item.replica]
            net_ready_by_replica[item.replica] = (
                pre_prog.start(self.engine, item.name + ":pack", start_ready,
                               owner=f"replica:{item.replica}")
                if pre_prog is not None else start_ready
            )

        if symmetric_canonical_only:
            r0_ready = net_ready_by_replica[first.replica]
            ready_by_rank = {rank: r0_ready for rank in band_plan.ranks}
        else:
            ready_by_rank = {
                rank: net_ready_by_replica[item.replica]
                for item in participants
                for rank in self.topology.ranks(item.replica, source_stage)
            }

        start_participants: _StartParticipants = band_plan.start_participants
        completions = start_participants(
            self.engine, first.name + ":cohort_band", ready_by_rank, owner="expert_group",
        )
        observation = self._begin_joint_observation(
            op, key, participants, ready_by_rank, source_stage,
        )
        if observation is not None and band_plan.groups:
            lowered0 = band_plan.groups[0].lowered
            observation["band_plan"] = {
                "collective": lowered0.collective,
                "algorithm": lowered0.band.algorithm,
                "expansion_mode": lowered0.band.expansion_mode,
                "protocol": lowered0.band.protocol,
                "phase_count": len(lowered0.phases),
                "round_count": sum(p.rounds for p in lowered0.phases),
                "startup_scope": lowered0.band.startup_scope,
                "startup_us": lowered0.band.startup_us,
                "collective_startup_us": lowered0.collective_startup_us,
                "total_wire_bytes": sum(g.lowered.total_wire_bytes for g in band_plan.groups),
            }
        pending = [len(active_items)] if observation is not None else None
        peer_promises = tuple(p.completion for p in participants if p is not first)

        for item in active_items:
            ranks = self.topology.ranks(item.replica, source_stage)
            rank_done = [completions[rank] for rank in ranks if rank in completions]
            post_prog = post_by_replica[item.replica]
            if post_prog is not None:
                band_done = (
                    rank_done[0] if len(rank_done) == 1
                    else self.engine.submit(
                        item.name + ":band_done", after=rank_done,
                        owner=f"replica:{item.replica}",
                    )
                )
                deps = [post_prog.start(
                    self.engine, item.name + ":unpack", band_done,
                    owner=f"replica:{item.replica}",
                )]
            else:
                deps = list(rank_done) or [net_ready_by_replica[item.replica]]
            timing = _invocation_timing(item.context)
            minimum = max(item.context.minimum_ms, timing.minimum_ms if timing else 0)
            if minimum:
                deps.append(self.engine.submit(
                    item.name + ":observation", after=(item.ready,),
                    latency=minimum, owner=f"replica:{item.replica}",
                ))

            def _complete(
                event: Event, item: CollectiveParticipant = item, ranks: tuple[int, ...] = ranks,
                observation: _JointObservation | None = observation, pending: list[int] | None = pending,
                resolve_peers: bool = symmetric_canonical_only,
            ) -> None:
                if observation is not None:
                    r_map = {rk: ready_by_rank[rk].time for rk in ranks if rk in ready_by_rank}
                    c_map = {rk: completions[rk].time for rk in ranks if rk in completions}
                    observation["participants"].append({
                        "replica": item.replica, "ranks": list(ranks),
                        "ready_ms": r_map, "completion_ms": c_map,
                        "parent_complete_ms": event.time,
                    })
                    observation["ready_ms_by_rank"].update(r_map)
                    observation["completion_ms_by_rank"].update(c_map)
                    observation["parent_complete_ms"][item.replica] = event.time
                    if TYPE_CHECKING:
                        assert pending is not None
                    pending[0] -= 1
                    if pending[0] == 0:
                        self._finish_joint_collective(observation)
                self.engine.resolve(item.completion)
                if resolve_peers:
                    for peer_ev in peer_promises:
                        self.engine.resolve(peer_ev)

            self.engine.submit(
                item.name + ":cohort_band_complete", after=deps,
                owner=f"replica:{item.replica}", on_complete=_complete,
                native_hook=True,
            )
        return True

    def _finish_joint_collective(self, observation: _JointObservation) -> None:
        """Reduce one completed cohort to bounded numeric observations."""
        observation["participants"].sort(key=lambda item: item["replica"])
        ready = [value for value in observation["ready_ms_by_rank"].values()
                 if value is not None]
        completion = [value for value in observation["completion_ms_by_rank"].values()
                      if value is not None]
        if ready:
            observation["rendezvous_ready_ms"] = observation.get(
                "barrier_ms", max(ready))
            observation["ready_spread_ms"] = max(ready) - min(ready)

            def ready_time(rank: int) -> float:
                timestamp = observation["ready_ms_by_rank"][rank]
                return timestamp if timestamp is not None else float("-inf")

            observation["critical_rank"] = max(observation["ready_ms_by_rank"], key=ready_time)
        if completion:
            observation["last_completion_ms"] = max(completion)
        from mindie_agent.sim.prediction.graph import select_call
        dtype = observation["dtype"]
        if TYPE_CHECKING:
            assert dtype is None or isinstance(dtype, str)
        observation["source"] = select_call(
            self.participant_profile, primitive=observation["collective"],
            occurrence=observation["occurrence"],
            group_size=observation["rank_count"], dtype=dtype)
        stats = self.joint_collective_stats
        if TYPE_CHECKING:
            assert stats is not None
        stats["observations"] += 1
        spread = observation.get("ready_spread_ms") or 0.0
        if spread > stats["max_ready_spread_ms"]:
            stats["max_ready_spread_ms"] = spread
            stats["max_rendezvous_delay_ms"] = spread
            stats["critical_rank"] = observation.get("critical_rank")
        trace = self._joint_collective_trace
        if TYPE_CHECKING:
            assert trace is not None
        trace_key = (observation["op_id"], observation["group"])
        if trace_key in trace:
            trace[trace_key]["occurrences"] += 1
            trace[trace_key]["last_ready_spread_ms"] = spread
            parent_times = observation["parent_complete_ms"].values()
            if TYPE_CHECKING:
                assert _populated(parent_times)
            trace[trace_key]["last_parent_complete_ms"] = max(parent_times, default=None)
        else:
            observation["occurrences"] = 1
            if len(trace) >= self._joint_collective_limit:
                trace.pop(next(iter(trace)))
            trace[trace_key] = observation
        stats["retained"] = len(trace)

    def _outside_trace(self, engine: _TraceEngine) -> bool:
        prefix = (engine._trace_prefix if isinstance(engine, _ActiveTrace) else None)
        if prefix is None:
            return False
        return any(
            (task.remaining or task.allocation_demands)
            and not task.event.name.startswith(prefix)
            for task in engine._tasks.values()
        )

    def _join_isolated_replay(
        self, engine: _TraceEngine, script_key: Hashable, cached: _TraceScript, token: str, complete: Event,
    ) -> bool:
        steps, peaks = cached
        pending = engine._script_pending
        if pending is None:
            if not engine.replay_ready():
                return False
            engine.queue_script(script_key, steps, [(token, complete)], peaks)
            return True
        if engine._script_pending_key != script_key:
            return False
        pending[1].append((token, complete))
        return True

    def _seal_trace(self, engine: _TraceEngine, complete: Event) -> None:
        key = self._trace_key
        shadows = self._trace_shadows
        self._trace_key = None
        self._trace_shadows = []
        if (engine._trace_prefix if isinstance(engine, _ActiveTrace) else None) is None:
            engine.resolve(complete)
            return
        clean, steps, peaks = engine.end_trace()
        scripts = type(self)._isolated_scripts
        if key is not None and clean:
            scripts[key] = (steps, peaks)
            if len(scripts) > ISOLATED_SCRIPT_CACHE_LIMIT:
                scripts.pop(next(iter(scripts)))
            for token, shadow in shadows:
                self._apply_private_account(engine, steps, peaks, token)
                engine.resolve(shadow)
        else:
            for _token, shadow in shadows:
                engine.resolve(shadow)
        engine.resolve(complete)

    def _apply_private_account(
        self, engine: _TraceEngine, steps: _TraceSteps, peaks: _TracePeaks, token: str,
    ) -> None:
        for dt, busy, adds in steps:
            for name in busy:
                concrete = name.replace("@r*", token, 1)
                if concrete in engine.busy_ms:
                    engine.busy_ms[concrete] += dt
            for name, used in adds:
                concrete = name.replace("@r*", token, 1)
                if concrete in engine.serviced:
                    engine.serviced[concrete] += used
        for pool, unit, value in peaks:
            concrete = pool.replace("@r*", token, 1)
            if concrete not in engine.peak_allocated:
                continue
            pair = concrete, unit
            if value > engine.peak_unit_allocated.get(pair, 0.0):
                engine.peak_unit_allocated[pair] = value
            if value > engine.peak_allocated[concrete]:
                engine.peak_allocated[concrete] = value

    def _schedule_native_cohort(self, key: str, participants: _Participants) -> bool:
        started = [False]

        def begin(_event: Event) -> None:
            if started[0]:
                return
            started[0] = True
            programs = {item.replica: self.lower_program(
                item.context, item.recipe) for item in participants}
            if not all(_native_handles(program) for program in programs.values()):
                raise ModelingError(
                    f"native_peer_plan_requires_executable_cohort:{key}")
            if not self._start_native_cohort(key, participants, programs,
                                             defer=True):
                raise ModelingError(
                    f"native_peer_plan_requires_executable_cohort:{key}")

        for item in participants:
            self.engine.submit(
                f"group:{key}:native_wait:r{item.replica}",
                after=(item.ready,), owner="expert_group",
                on_complete=begin, native_hook=True)
        return True

    def _start_native_cohort(
        self, key: str, participants: _Participants, programs: _AbcMapping[int, _Program], *,
        defer: bool = False,
    ) -> bool:
        """Two-phase native launch for one ordinary EP cohort."""
        op = _context_op(participants[0].context)
        source_stage = _source_stage(op)
        launches: list[_LaunchInput] = []
        for item in participants:
            program = programs[item.replica]
            rank = self.participant_rank_index(item.replica, source_stage)
            if rank is None:
                return False
            if TYPE_CHECKING:
                assert _native_handles(program)
            native: _NativeProgramView = program
            inner = native.program
            launches.append({
                "program": program,
                "name": f"group:{key}:r{item.replica}",
                "ready": item.ready,
                "rank_index": rank,
                "peer_count": (int(inner.peer_count) if isinstance(inner, _NativePeerCount) else 0),
                "node_ranks": int(self.case.machine.ranks_per_node),
                "resource_names": self.native_resource_names(
                    item.context, program, rank=rank, replica=item.replica),
                "transport": self.native_transport(_context_op(item.context), item.replica),
            })
        result = launch_native_cohort(
            self.engine, launches, name_prefix=f"group:{key}",
            owner="expert_group", defer=defer)
        if TYPE_CHECKING:
            assert _has_native_receipt(result)
        for item in participants:
            name = f"group:{key}:r{item.replica}"
            parent = result["parents"][name]

            def _resolve_participant(_event: Event, promise: Event = item.completion) -> None:
                self.engine.resolve(promise)

            self.engine.submit(
                name + ":release", after=(parent,),
                owner=f"replica:{item.replica}", native_hook=True,
                on_complete=_resolve_participant)
        self.native_group_joins[key] = result["join"]
        kind = _mc2_kind(_context_op(participants[0].context))
        payload_edges = sum(
            int(phases.get("payload_exchange", {}).get("edges", 0))
            for phases in result["transport_by_rank"].values())
        count_edges = sum(
            int(phases.get("count_status_exchange", {}).get("edges", 0))
            for phases in result["transport_by_rank"].values())
        payload_frames = sum(
            int(phases.get("payload_exchange", {}).get("frames", 0))
            for phases in result["transport_by_rank"].values())
        merged_work: dict[str, _PipeWork] = {}
        for name, work in result["work_by_rank"].items():
            merged = {pipe: amount for pipe, amount in work
                      if "link" not in str(pipe).lower()}
            for pipe, amount in result["transport_work_by_rank"].get(
                    name, {}).items():
                merged[pipe] = merged.get(pipe, 0.0) + float(amount)
            merged_work[name] = tuple(sorted(merged.items()))
        self.native_group_launches[key] = {
            "op_id": key,
            "kind": kind,
            "launch_mode": "cohort",
            "ranks": tuple(sorted(result["rank_indices"].values())),
            "payload_basis": dict(result["payload_basis"]),
            "payload_packet_bytes": dict(result["payload_packet_bytes"]),
            "payload_frames": dict(result["payload_frames"]),
            "link_by_phase_by_rank": dict(result["link_by_phase_by_rank"]),
            "work_by_rank": merged_work,
            "transport_by_rank": {
                name: dict(phases)
                for name, phases in result["transport_by_rank"].items()},
            "transport_work_by_rank": {
                name: dict(work)
                for name, work in result["transport_work_by_rank"].items()},
            "transport_tx_bytes": float(result["transport_tx_bytes"]),
            "transport_rx_bytes": float(result["transport_rx_bytes"]),
            "transport_frames": int(result["transport_frames"]),
            "transport_edges": payload_edges,
            "total_edges": int(result["transport_edges"]),
            "payload_edges": payload_edges,
            "count_edges": count_edges,
            "directed_edges": (payload_edges or int(result["directed_edges"])),
            "directed_frames": (payload_frames or int(result["directed_frames"])),
            "protocol_edges": int(result["protocol_edges"]),
            "unresolved_edges": int(result["unresolved_edges"]),
            "partial": tuple(result["partial"]),
        }
        return True
