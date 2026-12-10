# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only bounded oracle for rewrite screening and full replay.

[Role] Intern representative layers and reuse one prepared evaluation context.
[Invariants] Screening uses measured representatives and exact counts.
  Prefetch-only screening prices DMA service without overlap credit.
  Only full replay returns a full-occurrence verification receipt.
[Timeouts & Locks] Poll budgets between trials and at Engine deadline checks.
  The cache lock protects prepared data and LRU bookkeeping.
[Side-Effect Policy] Uses the simulation Engine and never starts device work.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import Field, dataclass, fields, is_dataclass, replace
from functools import partial
from inspect import isclass
from itertools import islice
from math import ceil, fsum, isclose, isfinite
from threading import Lock
from time import monotonic
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.ops import comm_op
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import assert_non_composite_implementation_id
from mindie_agent.sim.ir.ceiling_ir import DualBoundCertificate, EventDagSpec
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    RewriteExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy
from mindie_agent.sim.prediction.program.stages import (
    KernelProgram,
    Program,
    Stage,
)
from mindie_agent.sim.prediction.runtime.dp_cohort_dedup import _ops_symmetric
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.prediction.runtime.split_barrier import DEFAULT_SPLIT_DTYPE_BYTES
from mindie_agent.sim.prediction.runtime.tile_solver import TilePipelineSpec
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.operators import (
    OpSpec,
    Work,
)
from mindie_agent.sim.schema.physical_mechanisms import (
    MAIN_STREAM,
    StreamEvent,
    StreamLane,
    StreamPlan,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineDescriptor,
    LayerCohortPlan,
    LayerCohortSpec,
    OpOccurrence,
    OriginStepEvaluation,
    RankOps,
    ReplayOptions,
    StepEvaluation,
    StepRequest,
    Tier,
)
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.templates.contracts import FormulaKernelSpec, FusedRegionSummary
from mindie_agent.sim.templates.fuse_region import FusedPipelineRecipe, solve_formula_sram

from .apply import (
    DEFAULT_STACK_ID,
    AppliedPlan,
    CollectiveRewriteRecord,
    PrefetchLease,
    ResolvedScenario,
    TemplateBinding,
    _die,
    _has_dynamic_weight,
    _materialize_control_deps,
    _path,
    _solve_tiles,
    _static_weight_value,
    _with_device_group_list,
    apply_plan,
    primitive_table_digest_token,
    replay_ops,
    resolve_scenario,
)
from .dual_cert import (
    ResourceChoiceProgram,
    build_dual_inputs_from_scenario,
    solve_dual_lower_bound,
)
from .schema import (
    FuseRegion,
    OpRef,
    PipelineTiles,
    QuantizeContract,
    RewritePlan,
    SelectTemplate,
    WeightPrefetch,
    _digest_default,
    _json_digest,
    _references,
    canonical_recipe_content,
    empty_plan,
    plan_sha256,
)
from .step_compiler import PreparedStep, StepCompiler, _PreparedGraph, _PrimitiveTrainingStore
from .verify import (
    _COHORT_PREFIX,
    NS_PER_MS,
    SHIPPING_REGRESSION_TOLERANCE_NS,
    CatalogReplayMemo,
    GateReceipt,
    ShippingRegression,
    SoundnessInversionError,
    VerificationReceipt,
    _bound,
    _combine_replays,
    _displaced_weight_mte2,
    _ExecutionSummary,
    _IsolatedRecipeKey,
    _replay_evaluation,
    _ReplayEvaluation,
    _ReplayPricing,
    _ReplayReport,
    _ReplayTopology,
    _ResourceMetrics,
    _StagePhysicalKey,
    _TimelineRow,
    _verify_region_summary_bindings,
    _work_totals,
    resolve_catalog_recipe,
    verify_applied_origin_timing,
    verify_occurrence_transport_bounds,
    verify_plan,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
    from mindie_agent.sim.prediction.runtime.state import _TaskTraceRecord
    from mindie_agent.sim.prediction.runtime.tile_solver import TileCandidate, TileSolution
    from mindie_agent.sim.schema.hardware import Device
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.scenario import ScenarioContract
    from mindie_agent.sim.schema.stack import RuntimeQuantPlan
    from mindie_agent.sim.templates.contracts import BilinearContractionSpec

_ReplayContext: TypeAlias = CanonicalOriginSpine.ReplayContext
_ReplayPrograms = CanonicalOriginSpine.ReplayPrograms
_ReplayRecipe: TypeAlias = CanonicalOriginSpine.ReplayRecipe

OneShotCollective = CanonicalOriginSpine.OneShotCollective
PairwiseCollective = CanonicalOriginSpine.PairwiseCollective
RingCollective = CanonicalOriginSpine.RingCollective
_body_layer_key = CanonicalOriginSpine.body_layer_key
_is_diff_op_safe_to_price_isolated = CanonicalOriginSpine.can_price_isolated
_is_target_body_op = CanonicalOriginSpine.is_target_body_op
discover_layer_cohorts = CanonicalOriginSpine.discover_layer_cohorts
execute_native_cohort_graph = CanonicalOriginSpine.replay_native_cohort
operator_costs = CanonicalOriginSpine.replay_operator_costs
EAGER_MOE_DISPATCH_RECIPES = CanonicalOriginSpine.EAGER_MOE_DISPATCH_RECIPES
PrefetchDecision = CanonicalOriginSpine.PrefetchDecision
CanonicalPlan = CanonicalOriginSpine.CanonicalPlan
HardwareProfile = CanonicalOriginSpine.HardwareProfile
add_prefetch = CanonicalOriginSpine.add_prefetch
apply_prefetch_rewrite = CanonicalOriginSpine.apply_prefetch_rewrite
settle_prefetch_rewrite = CanonicalOriginSpine.settle_prefetch_rewrite
PrefetchPoolProgram = CanonicalOriginSpine.PrefetchPoolProgram
register_recipe = CanonicalOriginSpine.register_recipe
units_for_pool = CanonicalOriginSpine.units_for_pool
OperatorPlan = CanonicalOriginSpine.OperatorPlan
PlannedRecipe = CanonicalOriginSpine.PlannedRecipe
physical_id = CanonicalOriginSpine.physical_id
physical_key = CanonicalOriginSpine.physical_key
PrimitiveStore = CanonicalOriginSpine.PrimitiveStore
bind_stream_owners = CanonicalOriginSpine.bind_stream_owners

_EMPTY_REWRITE = RewriteExecutionDeclaration()
_EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE = CollectiveExecutionDeclaration()
_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_OPERANDS = OperandExecutionDeclaration()
_EMPTY_WORK = ResourceWorkTerms()

DEFAULT_MAX_CANDIDATES = 8
DEFAULT_MAX_ARCHETYPES = 5
DEFAULT_CACHE_ENTRIES = 16
MAX_RETAINED_OPERATORS = 16000
MAX_OVERLAP_TRACE_EVENTS = 8192
MAX_BOTTLENECK_OPS = 16
MAX_SCREEN_CACHE_ENTRIES = 256
GROUPED_MATRIX_RANK = 3
PREFETCH_PRIORITY = 10
_RECIPE_DIGEST_LEN = 16
_DIFF_OP_OVERLAP_EPS_MS = 1e-9


_Graphs = Mapping[int, Sequence[OpSpec]]
_WorkTotals = dict[tuple[str, str], float]
_RoutingMoments = tuple[float, float]
_ResourceCounter = defaultdict[str, float]
_NormalizedOpId = int | str
_NormalizedStream = tuple[
    int, tuple[StreamLane, ...], tuple[tuple[_NormalizedOpId, str], ...],
    tuple[tuple[_NormalizedOpId, tuple[_NormalizedOpId, ...], str], ...],
]
_RankKernels: TypeAlias = "tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]"
_BindResidualNorm = Callable[
    [tuple[OpSpec, ...], set[str]], tuple[Sequence[OpSpec], Mapping[str, frozenset[str]]],
]
_BoundReplay: TypeAlias = """tuple[
    dict[int, tuple[OpSpec, ...]], _ReplayPrograms, tuple[FusedRegionSummary, ...],
    tuple[StreamPlan, ...], tuple[str, ...], tuple[OpBindingState, ...],
]"""
_ServiceReplay: TypeAlias = """tuple[
    _Graphs, _ReplayPrograms, _ReplayPrograms, _ReplayContext, float | None,
]"""
_Estimate: TypeAlias = """tuple[
    int, int, StepEvaluation, StepEvaluation, _ServiceReplay | None,
    tuple[FusedRegionSummary, ...], tuple[str, ...], tuple[OpBindingState, ...],
]"""


_ReportValue = TypeVar("_ReportValue")


def _is_graph_report(report: Mapping[str, _ReportValue]) -> TypeGuard[_ReplayReport]:
    # Both replay engines emit this report. Native cohort replay exposes it as a plain mapping.
    return isinstance(report.get("duration_ms"), (int, float))


def _evaluate_graph(
    case: Case, graphs: _Graphs, *, recipes: _ReplayPrograms,
    external_inputs: Mapping[str, float], evaluation: _ReplayContext,
    isolated: bool, include_submission: bool, trace_limit: int, fast_span_only: bool,
    timeline_replicas: Sequence[int] | None = None, stream_plans: Sequence[StreamPlan] | None = None,
) -> _ReplayReport:
    evaluate = partial(CanonicalOriginSpine.evaluate_graph_costs, case, graphs,
                       recipes=recipes, evaluation=evaluation)
    report = evaluate(
        external_inputs=external_inputs, isolated=isolated, include_submission=include_submission,
        trace_limit=trace_limit, fast_span_only=fast_span_only, timeline_replicas=timeline_replicas,
        stream_plans=stream_plans,
    )
    if not _is_graph_report(report):
        raise ModelingError("rewrite_graph_report_duration_missing")
    return report


def _is_resource_values(value: _ReportValue) -> TypeGuard[Mapping[str, float]]:
    return isinstance(value, Mapping)


def _resource_values(execution: _ExecutionSummary, key: str) -> dict[str, float]:
    values = execution.get(key)
    if _is_resource_values(values):
        return dict(values)
    if not values:
        return {}
    raise ModelingError(f"rewrite_execution_resource_mapping_required:{key}")


def _execution_time(execution: _ExecutionSummary) -> float:
    value = execution.get("time_ms", 0.0)
    if isinstance(value, (float, int, str)):
        return float(value)
    raise ModelingError("rewrite_execution_time_required")


def _trace_time(event: _TaskTraceRecord, key: str) -> float:
    value = event[key]
    if isinstance(value, (float, int, str)):
        return float(value)
    raise ModelingError(f"rewrite_event_time_required:{key}")


def _context_cost(context: _ReplayContext) -> _ReplayPricing:
    cost: _ReplayPricing = context.cost
    return cost


_merge_replay_evaluations: Callable[[Sequence[_ReplayEvaluation]], _ReplayEvaluation | None] = _combine_replays
_solve_replay_tiles: Callable[
    [ResolvedScenario, int, OpSpec, TilePipelineSpec, StreamPlan | None], tuple[TileSolution, TileCandidate],
] = _solve_tiles
_scenario_die: Callable[[ResolvedScenario, int, int], Device] = _die
_scenario_path: Callable[[ResolvedScenario, int, int], DatapathCapabilitySpec | None] = _path
_plan_digest_token: Callable[[PrimitiveTable | Literal[False] | None], str | None] = primitive_table_digest_token
_operator_work_totals: Callable[[Sequence[OpSpec]], _WorkTotals] = _work_totals


class _PrefetchHardware(Protocol):
    @property
    def hbm_bytes_per_ms(self) -> float: ...

    @property
    def prefetch_units(self) -> int: ...


class _BoundPrefetchDecision(Protocol):
    @property
    def op_id(self) -> str: ...

    @property
    def spare_bytes_per_ms(self) -> float: ...

    @property
    def priority(self) -> int: ...


class _ReplaceCohort(Protocol):
    def __call__(
        self, cohort: LayerCohortSpec, /, *, cohort_index: int, representative_layer: int,
        layer_indices: tuple[int, ...], representative_plan: LayerPlan, signature: tuple[Hashable, ...],
    ) -> LayerCohortSpec: ...


# Structural replay also carries physical-key tuples, including null members.
_cohort_with_signature: _ReplaceCohort = replace


_rewrite_references: Callable[[SelectTemplate | PipelineTiles | WeightPrefetch], Iterable[OpRef]] = _references


def catalog_recipe_id(
    replica: int, op: OpSpec, template: TemplateBinding | None, summary: FusedRegionSummary,
) -> str:
    """Content-address bound catalog recipes so isolated caches never collide."""
    digest = _recipe_content_digest((summary, template))
    return f"rewrite_template:{replica}:{op.op_id}:{digest}"


def _static_weight_bytes(target: OpSpec) -> int:
    extent = _static_weight_value(target).value_or(0)
    if not isfinite(extent) or extent < 1 or _has_dynamic_weight(target):
        raise ModelingError(f"rewrite_prefetch_weight_extent_required:{target.op_id}")
    return int(extent)


class _PrefetchPoolFactory(Protocol):
    def __call__(
        self, amount: float, units: int, /, *, caps: dict[str, float],
        priority: int, work_resource: dict[str, float], pool_name: str, unit_ids: tuple[int, ...] | None,
    ) -> Program: ...


class _PrefetchContext(Protocol):
    @property
    def resource_names(self) -> Mapping[str, str]: ...

    @property
    def resource_units(self) -> Mapping[str, int]: ...

    @property
    def pool_names(self) -> Mapping[str, str]: ...

    @property
    def pool_units(self) -> Mapping[str, int]: ...


def _rewrite_prefetch_recipe(
    decision: _BoundPrefetchDecision, build_pool_program: _PrefetchPoolFactory, amount: int, mte2_moved: float,
    pool: str, unit_ids: tuple[int, ...], units: int,
) -> _ReplayRecipe:
    """Emit HBM + MTE2 copy work bound to the lease's physical pool units."""
    work = Work(resources={"hbm": float(amount), **({"mte2": float(mte2_moved)} if mte2_moved > 0.0 else {})})

    def program(context: _PrefetchContext) -> Program:
        names = context.resource_names
        copy_work = {names["hbm"]: float(amount)}
        if mte2_moved > 0.0:
            mte2_key = names.get("mte2_aic") or names.get("mte2")
            if mte2_key is None:
                raise ModelingError(f"rewrite_prefetch_mte2_route_required:{decision.op_id}")
            copy_work[mte2_key] = float(mte2_moved)
        eff_units = len(unit_ids) if unit_ids else (units if units > 0 else units_for_pool(context, pool))
        pool_names = dict(context.pool_names)
        return build_pool_program(
            float(amount), eff_units,
            caps={names["hbm"]: float(decision.spare_bytes_per_ms)},
            priority=decision.priority, work_resource=copy_work,
            pool_name=pool_names.get(pool, pool), unit_ids=unit_ids or None,
        )

    return PlannedRecipe(lambda _op, _geom: OperatorPlan(work, program, metadata={"optimizer_prefetch": True}))


@runtime_checkable
class _TrafficRewriteRecipe(Protocol):
    @property
    def traffic_rewrite_capable(self) -> bool: ...


def bind_prefetch_ops(
    case: Case, replica: int, ops: Sequence[OpSpec], book: _ReplayPrograms,
    leases: Sequence[PrefetchLease], hardware: _PrefetchHardware | Callable[[int], _PrefetchHardware],
) -> tuple[tuple[OpSpec, ...], _ReplayPrograms]:
    """Lower prefetch leases onto ``ops`` and register replica-scoped recipes."""
    del case
    scoped = tuple(lease for lease in leases if lease.replica == replica)
    if not scoped:
        return tuple(ops), book
    plan = CanonicalPlan(ops=tuple(ops), book=book)
    for lease in scoped:
        target = next((op for op in plan.ops if op.op_id == lease.target_op), None)
        if target is None:
            raise ModelingError(f"rewrite_prefetch_target_missing:{lease.target_op}")
        if not any(op.op_id == lease.window_anchor_op for op in plan.ops):
            raise ModelingError(f"rewrite_prefetch_anchor_missing:{lease.window_anchor_op}")
        selected = plan.book.select(target)
        if not isinstance(selected, _TrafficRewriteRecipe) or not selected.traffic_rewrite_capable:
            raise ModelingError(f"rewrite_prefetch_recipe_unbound:{target.op_id}")
        amount = lease.max_bytes
        weight = _static_weight_bytes(target)
        if not 0 < amount <= min(weight, target.hbm_bytes):
            raise ModelingError(f"rewrite_prefetch_exceeds_weight_access:{target.op_id}:{amount}:{weight}")
        stage_hw = hardware(target.stage) if callable(hardware) else hardware
        decision = PrefetchDecision(
            target.op_id, (lease.port_name,), weight, amount, amount, max(0, weight - amount),
            amount, 0, stage_hw.hbm_bytes_per_ms, 0, True, "", (), priority=PREFETCH_PRIORITY,
        )
        if not isinstance(stage_hw, HardwareProfile):
            stage_hw = HardwareProfile(stage_hw.hbm_bytes_per_ms, stage_hw.prefetch_units)
        if (added := add_prefetch(plan, decision, stage_hw)) is None:
            raise ModelingError(f"rewrite_prefetch_duplicate_target:{target.op_id}")
        plan, prefetch_id = added
        if (settled := settle_prefetch_rewrite(plan, decision, prefetch_id, amount)) is None:
            raise ModelingError(f"rewrite_prefetch_settlement_failed:{target.op_id}")
        plan = apply_prefetch_rewrite(plan, settled, prefetch_id)
        consumer = next((op for op in plan.ops if op.op_id == target.op_id), None)
        prefetch_op = next((op for op in plan.ops if op.op_id == prefetch_id), None)
        holders = dict(plan.pool_holders)
        holder = holders.get(prefetch_id)
        if consumer is None or prefetch_op is None or holder is None:
            raise ModelingError(f"rewrite_prefetch_binding_incomplete:{target.op_id}")
        mte2_moved, rem_packed = _displaced_weight_mte2(consumer, amount)
        unit_ids = tuple(int(u) for u in (lease.physical_unit_ids or ()))
        dma_recipe = _rewrite_prefetch_recipe(
            decision, partial(PrefetchPoolProgram, holder), amount, mte2_moved,
            lease.pool, unit_ids, int(lease.physical_units or 0),
        )
        assert isinstance(dma_recipe, PlannedRecipe)
        plan = replace(plan, book=register_recipe(plan.book, prefetch_op.recipe, dma_recipe))
        new_ops = []
        for op in plan.ops:
            if op.op_id == prefetch_id:
                new_ops.append(replace(op, deps=(lease.window_anchor_op,), stream=target.stream, hbm_bytes=float(amount), mte2_bytes=mte2_moved))
            elif op.op_id == target.op_id and mte2_moved > 0.0:
                quant = op.quant
                if rem_packed is not None:
                    quant = replace(quant, packed_weight_bytes=Slot.of(rem_packed))
                new_ops.append(replace(op, mte2_bytes=max(0.0, op.mte2_bytes - mte2_moved), quant=quant))
            elif op.family == "release" and target.op_id in op.deps:
                new_ops.append(replace(op, stream=target.stream))
            else:
                new_ops.append(op)
        plan = replace(plan, ops=tuple(new_ops))
    generated = {op.recipe for op in plan.ops if op.family in {"prefetch", "release"}}
    book = plan.book
    for name in generated:
        book = register_recipe(book, f"{name}:r{replica}", plan.book.recipes[name])
    return tuple(replace(op, recipe=f"{op.recipe}:r{replica}") if op.recipe in generated else op for op in plan.ops), book


def bind_prefetch_streams(
    graphs: Mapping[int, Sequence[OpSpec]], streams: Sequence[StreamPlan], leases: Sequence[PrefetchLease],
) -> tuple[StreamPlan, ...]:
    """Attach generated prefetch/release ops and cross-stream anchor events scoped by ``(replica, op_id)``."""
    if not streams or not leases:
        return tuple(streams)
    lease_by_site = {(lease.replica, lease.target_op): lease for lease in leases}
    updated = []
    for plan in streams:
        replica = plan.rank
        ops = graphs.get(replica, ())
        targets = {target_op: lease for (rep, target_op), lease in lease_by_site.items() if rep == replica}
        if not ops or not targets:
            updated.append(plan)
            continue
        assign, events = dict(plan.assignments), list(plan.events)
        edges = {(ev.record_after, wait) for ev in events for wait in ev.wait_before}
        for op in ops:
            if op.family == "prefetch":
                target = next((t for t in targets if any(o.op_id == t and op.op_id in o.deps for o in ops)), None)
                if target is None:
                    continue
                target_stream = assign.get(target, MAIN_STREAM)
                assign[op.op_id] = target_stream
                anchor = targets[target].window_anchor_op
                anchor_stream = assign.get(anchor, MAIN_STREAM)
                if anchor_stream != target_stream and (anchor, op.op_id) not in edges:
                    events.append(StreamEvent(
                        event_id=f"prefetch:r{replica}:{anchor}->{op.op_id}",
                        record_stream=anchor_stream, record_after=anchor,
                        wait_stream=target_stream, wait_before=(op.op_id,),
                    ))
                    edges.add((anchor, op.op_id))
            elif op.family == "release" and (target := next((dep for dep in op.deps if dep in targets), None)) is not None:
                assign[op.op_id] = assign.get(target, MAIN_STREAM)
        updated.append(replace(plan, assignments=tuple(assign.items()), events=tuple(events)))
    return tuple(updated)
_DEFAULT_REPLAY_OPTIONS = ReplayOptions()


@dataclass(frozen=True, slots=True)
class _ScenarioRequestFields:
    case: Case
    step: StepRequest
    stack_id: str = DEFAULT_STACK_ID
    replay: ReplayOptions = _DEFAULT_REPLAY_OPTIONS
    primitive_table: PrimitiveTable | Literal[False] | None = None


class ScenarioRequest(_ScenarioRequestFields):
    """Freeze the case declaration as part of request construction."""

    __slots__ = ()

    def __init__(
        self,
        case: Case | Mapping[str, JsonValue],
        step: StepRequest,
        stack_id: str = DEFAULT_STACK_ID,
        replay: ReplayOptions = _DEFAULT_REPLAY_OPTIONS,
        primitive_table: PrimitiveTable | Literal[False] | None = None,
    ) -> None:
        super().__init__(CanonicalOriginSpine.parse_case(case), step, stack_id, replay, primitive_table)


@dataclass(frozen=True, slots=True)
class EvalBudget:
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    deadline_mono: float | None = None
    cancelled: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if type(self.max_candidates) is not int or self.max_candidates < 0:
            raise ModelingError("rewrite_candidate_budget_invalid")


_DEFAULT_BUDGET = EvalBudget()


@dataclass(frozen=True, slots=True)
class StepArchetype:
    archetype_id: str
    representative_layer: int
    layer_indices: tuple[int, ...]
    multiplicity: int
    structural_key: str
    ops: tuple[OpSpec, ...]
@dataclass(frozen=True, slots=True)
class _Seed:
    scenario: ResolvedScenario
    book: _ReplayPrograms
    evaluation: OriginStepEvaluation
    archetypes: tuple[StepArchetype, ...]
    layers: dict[int, dict[int, tuple[OpSpec, ...]]]
    sites: dict[str, set[int]]
    work: dict[int, dict[tuple[str, str], float]]
    layer_work: dict[int, dict[int, dict[tuple[str, str], float]]]
    reference: dict[int, int]
    total_ns: int



@runtime_checkable
class _ContextRecipeBook(Protocol):
    @property
    def recipes(self) -> _ReplayPrograms | None: ...


def _atomic_step(scenario: ResolvedScenario) -> PreparedStep:
    prepared: PreparedStep = scenario.atomic_step
    return prepared


class ScenarioHandle:
    """Stateful owner of the rewrite search caches."""

    __slots__ = (
        "scenario_digest", "scenario", "archetypes", "evaluation_context", "programs",
        "u_eval", "m_eval", "archetype_u_ns", "full_u_ns", "full_m_ns", "_unmerge",
        "_mainline", "_replay", "_layer_cache", "_candidates", "_finalized", "_certificate",
        "_catalog_memo", "_hardware_cache", "_cache_lock", "allow_unbound_formula",
    )
    __eq__ = object.__eq__

    def __init__(
        self, scenario_digest: str, scenario: ResolvedScenario, archetypes: tuple[StepArchetype, ...],
        evaluation_context: _ReplayContext, programs: _ReplayPrograms, u_eval: StepEvaluation,
        m_eval: StepEvaluation, archetype_u_ns: int, full_u_ns: int, full_m_ns: int,
        _unmerge: _Seed, _mainline: _Seed, _replay: ReplayOptions,
        _layer_cache: OrderedDict[tuple[str, str, int], tuple[int, _ReplayEvaluation | None]] | None = None,
        _candidates: OrderedDict[tuple[str, bool], CandidateEvaluation] | None = None,
        _finalized: OrderedDict[tuple[str, bool, str, str | None], FullPlanEvaluation] | None = None,
        _certificate: dict[tuple[str, str, str | None], tuple[ResourceChoiceProgram, EventDagSpec, DualBoundCertificate]] | None = None,
        _catalog_memo: CatalogReplayMemo | None = None,
        _hardware_cache: dict[tuple[int, int], _PrefetchHardware] | None = None,
        _cache_lock: Lock | None = None,
        allow_unbound_formula: bool = False,
    ) -> None:
        self.scenario_digest = scenario_digest
        self.scenario = scenario
        self.archetypes = archetypes
        self.evaluation_context = evaluation_context
        self.programs = programs
        self.u_eval = u_eval
        self.m_eval = m_eval
        self.archetype_u_ns = archetype_u_ns
        self.full_u_ns = full_u_ns
        self.full_m_ns = full_m_ns
        self._unmerge = _unmerge
        self._mainline = _mainline
        self._replay = _replay
        self._layer_cache = OrderedDict() if _layer_cache is None else _layer_cache
        self._candidates = OrderedDict() if _candidates is None else _candidates
        self._finalized = OrderedDict() if _finalized is None else _finalized
        self._certificate = {} if _certificate is None else _certificate
        self._catalog_memo = {} if _catalog_memo is None else _catalog_memo
        self._hardware_cache = {} if _hardware_cache is None else _hardware_cache
        self._cache_lock = Lock() if _cache_lock is None else _cache_lock
        self.allow_unbound_formula = allow_unbound_formula

    def _prefetch_hardware_for(self, replica: int, stage: int) -> _PrefetchHardware:
        key = (int(replica), int(stage))
        with self._cache_lock:
            hit = self._hardware_cache.get(key)
            if hit is None:
                case = _atomic_step(self.scenario).case
                placement = case.machine.validate_placement(case.runtime.parallel)
                ranks = placement.stage_ranks(replica, stage)
                if not ranks:
                    raise ModelingError(f"rewrite_prefetch_placement_required:{replica}:{stage}")
                profiles = tuple(HardwareProfile.from_die(placement.die_for_rank(rank)) for rank in ranks)
                hit = HardwareProfile(min(p.hbm_bytes_per_ms for p in profiles), min(p.prefetch_units for p in profiles))
                self._hardware_cache[key] = hit
            return hit

@dataclass(frozen=True, slots=True)
class _OptimizationScenario:
    scenario: ResolvedScenario
    atomic_ops: tuple[OpSpec, ...]

    @property
    def case(self) -> Case:
        return self.scenario.case

    @property
    def step(self) -> StepRequest:
        return self.scenario.step

    @property
    def stack_id(self) -> str:
        return self.scenario.stack_id

    @property
    def base_graph_sha256(self) -> str:
        return self.scenario.base_graph_sha256

    @property
    def framing_sha256(self) -> str:
        return self.scenario.framing_sha256

    @property
    def scenario_sha256(self) -> str:
        return self.scenario.scenario_sha256

    @property
    def atomic_step(self) -> PreparedStep:
        value: PreparedStep = self.scenario.atomic_step
        return value

    @property
    def mainline_step(self) -> PreparedStep:
        value: PreparedStep = self.scenario.mainline_step
        return value

    @property
    def datapath(self) -> DatapathCapabilitySpec:
        return self.scenario.datapath

    @property
    def scenario_contract(self) -> ScenarioContract:
        return self.scenario.scenario_contract

    @property
    def runtime_quant_plan(self) -> RuntimeQuantPlan:
        return self.scenario.runtime_quant_plan

    @property
    def stream_plans(self) -> tuple[StreamPlan, ...]:
        return self.scenario.stream_plans

    @property
    def die_placements(self) -> tuple[tuple[int, tuple[int, int]], ...]:
        return self.scenario.die_placements

    @property
    def bilinear_contractions(self) -> tuple[BilinearContractionSpec, ...]:
        value: tuple[BilinearContractionSpec, ...] = self.scenario.bilinear_contractions
        return value

    @property
    def primitive_table(self) -> PrimitiveTable | Literal[False] | None:
        value = self.scenario.primitive_table
        if value is None or value is False or isinstance(value, PrimitiveTable):
            return value
        raise ModelingError("rewrite_primitive_table_requires_canonical_table")

    @property
    def semantic_regions(self) -> tuple[SemanticRegion, ...]:
        return self.scenario.semantic_regions


@dataclass(frozen=True, slots=True)
class BottleneckOp:
    op_id: str
    duration_ms: float

    def __iter__(self) -> Iterator[str | float]:
        # The optimizer's report path also consumes these as dict entries.
        return iter((self.op_id, self.duration_ms))


@dataclass(frozen=True, slots=True)
class ScenarioDossier:
    scenario_digest: str
    handle: ScenarioHandle
    archetypes: tuple[StepArchetype, ...]
    u_wall_ns: int
    m_wall_ns: int
    archetype_coverage_ratio: float
    bottleneck_ops: tuple[BottleneckOp, ...]

    @property
    def resolved(self) -> _OptimizationScenario:
        # Constructive proposals name one representative per shared op identity.
        scenario = self.handle.scenario
        ops = {op.op_id: op for rank in reversed(scenario.atomic_ops) for op in rank.ops}
        return _OptimizationScenario(scenario, tuple(ops.values()))

    @property
    def semantic_regions(self) -> tuple[SemanticRegion, ...]:
        return self.handle.scenario.semantic_regions

    @property
    def unmerge_eval(self) -> StepEvaluation:
        return self.handle.u_eval

    @property
    def mainline_eval(self) -> StepEvaluation:
        return self.handle.m_eval

    @property
    def unmerge_plan(self) -> RewritePlan:
        scenario = self.handle.scenario
        return empty_plan(scenario.base_graph_sha256, scenario.framing_sha256)

    @property
    def mainline_plan(self) -> RewritePlan:
        scenario = self.handle._mainline.scenario
        return empty_plan(scenario.base_graph_sha256, scenario.framing_sha256)
_BindingState: TypeAlias = Literal["bound_implementation", "bound_measured", "unbound_formula_projection"]


@dataclass(frozen=True, slots=True)
class OpBindingState:
    op_id: str
    state: _BindingState


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    plan_sha256: str
    status: Literal["ok", "invalid", "gate_failed", "cancelled"]
    scope: Literal["archetype", "full"]
    estimated_wall_ns: int | None
    archetype_wall_ns: int | None
    coverage_ratio: float
    verification: VerificationReceipt | None
    reason: str = ""
    has_unbound_formula_ops: bool = False
    unbound_formula_ops: tuple[str, ...] = ()
    binding_states: tuple[OpBindingState, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status == "ok"
@dataclass(frozen=True, slots=True)
class BatchEvaluation:
    scenario_digest: str
    scope: Literal["archetype"]
    results: tuple[CandidateEvaluation, ...]
    elapsed_ms: float
@dataclass(frozen=True, slots=True)
class FullPlanEvaluation:
    scenario_digest: str
    plan_sha256: str
    scope: Literal["full"]
    step_eval: StepEvaluation
    wall_ns: int
    verification: VerificationReceipt
    applied: AppliedPlan
    elapsed_ms: float
    region_summaries: tuple[FusedRegionSummary, ...] = ()
    has_unbound_formula_ops: bool = False
    unbound_formula_ops: tuple[str, ...] = ()
    binding_states: tuple[OpBindingState, ...] = ()
class OracleCache:
    """Bounded LRU of complete scenario handles, including a graph-size limit."""

    def __init__(self, max_entries: int = DEFAULT_CACHE_ENTRIES) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ModelingError("rewrite_cache_capacity_invalid")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[ScenarioHandle, int, str]] = OrderedDict()
        self._requests: dict[str, str] = {}
        self._operators = 0
        self._lock = Lock()

    def get(self, scenario_digest: str) -> ScenarioHandle | None:
        with self._lock:
            digest = self._requests.get(scenario_digest, scenario_digest)
            entry = self._entries.get(digest)
            if entry is None:
                return None
            self._entries.move_to_end(digest)
            return entry[0]

    def put(self, handle: ScenarioHandle, *, request_key: str = "") -> None:
        if isinstance(_context_cost(handle.evaluation_context).primitives, PrimitiveStore):
            return
        operators = len(handle.u_eval.operators) + len(handle.m_eval.operators)
        if operators > MAX_RETAINED_OPERATORS:
            return
        key = handle.scenario_digest
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._operators -= previous[1]
                self._requests.pop(previous[2], None)
            self._entries[key] = (handle, operators, request_key)
            self._operators += operators
            if request_key:
                self._requests[request_key] = key
            while len(self._entries) > self.max_entries or self._operators > MAX_RETAINED_OPERATORS:
                _, (_, count, alias) = self._entries.popitem(last=False)
                self._operators -= count
                self._requests.pop(alias, None)

_SIMT_BACKEND_TARGETS = frozenset({"tilelang_simt", "tla_simt"})
_DigestInput: TypeAlias = tuple[FusedRegionSummary, TemplateBinding | None] | tuple[str, str] | FusedPipelineRecipe
_ArchetypeBucketKey = tuple[tuple[tuple[Hashable, ...], ...], tuple[tuple[int, bool, bool], ...]]


# Catalog replay uses the same canonicalization for physical declarations.


def _archetype_op_signature(op: OpSpec, local_idx: Mapping[str, int], op_layer: Mapping[str, int]) -> tuple[Hashable, ...]:
    norm_deps = tuple(
        ("local", local_idx[dep]) if dep in local_idx
        else ("layer_delta", op.layer - op_layer[dep]) if dep in op_layer
        else ("ext",)
        for dep in op.deps
    )
    return (physical_key(op), op.stage, op.stream, norm_deps)


def _first_archetype_layer(item: tuple[_ArchetypeBucketKey, list[int]]) -> int:
    return item[1][0]


def intern_step_archetypes(ops: tuple[OpSpec, ...],
                           max_archetypes: int = DEFAULT_MAX_ARCHETYPES) -> tuple[StepArchetype, ...]:
    """Intern homogeneous interior layers with equivalent physical work, traffic, and topology."""
    if type(max_archetypes) is not int or max_archetypes < 1:
        raise ModelingError("rewrite_archetype_budget_invalid")
    by_layer = _layers(ops)
    op_layer = {op.op_id: op.layer for op in ops}
    stage_layers: dict[int, list[int]] = defaultdict(list)
    for layer, members in by_layer.items():
        if layer >= 0:
            for stage in {op.stage for op in members}:
                stage_layers[stage].append(layer)
    bounds = {stage: (min(layers), max(layers)) for stage, layers in stage_layers.items()}
    buckets: dict[_ArchetypeBucketKey, list[int]] = {}
    for layer, members in sorted(by_layer.items()):
        local_idx = {op.op_id: idx for idx, op in enumerate(members)}
        key = (
            tuple(_archetype_op_signature(op, local_idx, op_layer) for op in members),
            tuple((stage, layer == bounds[stage][0], layer == bounds[stage][1])
                  for stage in sorted({op.stage for op in members} & bounds.keys())),
        )
        buckets.setdefault(key, []).append(layer)
    groups: list[tuple[_ArchetypeBucketKey, list[int]]] = list(buckets.items())
    if len(groups) > max_archetypes:
        def priority(item: tuple[_ArchetypeBucketKey, list[int]]) -> tuple[bool, int, int]:
            key, layers = item
            return (not any(first or last for _, first, last in key[1]), -len(layers), layers[0])

        groups.sort(key=priority)
        groups = sorted(groups[:max_archetypes], key=_first_archetype_layer)
    result = []
    for index, (key, layers) in enumerate(groups):
        rep = layers[0]
        result.append(StepArchetype(f"archetype:{index}", rep, tuple(layers), len(layers),
                                    _json_digest(key), tuple(by_layer[rep])))
    return tuple(result)
def _layers(ops: Iterable[OpSpec]) -> dict[int, list[OpSpec]]:
    layers: dict[int, list[OpSpec]] = defaultdict(list)
    for op in ops:
        layers[op.layer].append(op)
    return layers
def _deadline(budget: EvalBudget, replay: ReplayOptions) -> float | None:
    deadline = replay.deadline_mono
    return min((item for item in (deadline.value if deadline.present else None, budget.deadline_mono)
                if item is not None), default=None)
def _check_budget(budget: EvalBudget, deadline: float | None) -> None:
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("rewrite_oracle_deadline")
    if budget.cancelled is not None and budget.cancelled():
        raise TimeoutError("rewrite_oracle_cancelled")
def _stream_touched_layers(ops: Sequence[OpSpec], stream_plan: StreamPlan | None) -> set[int]:
    """Return target body layer indices touched by lane assignments, stream events, or non-main streams."""
    if stream_plan is None:
        return set()
    touched_ids: set[str] = {oid for oid, _lane in stream_plan.assignments}
    for event in stream_plan.events:
        touched_ids.add(event.record_after)
        touched_ids.update(event.wait_before)
    return {
        int(op.layer) for op in ops
        if _is_target_body_op(op)
        and (op.op_id in touched_ids or (op.stream or MAIN_STREAM) != MAIN_STREAM)
    }


def refine_layer_cohort_plan(
    case: Case, ops: Sequence[OpSpec], *, stream_plan: StreamPlan | None = None,
) -> LayerCohortPlan:
    """Sub-split structural layer cohorts by actual per-layer lowered op signatures."""
    base = discover_layer_cohorts(case)
    by_layer: dict[int, list[OpSpec]] = defaultdict(list)
    for op in ops:
        if _is_target_body_op(op):
            by_layer[int(op.layer)].append(op)
    touched_stream_layers = _stream_touched_layers(ops, stream_plan)
    plans_by_idx = {int(plan.index): plan for plan in case.model.layer_plans}
    cohorts: list[LayerCohortSpec] = []
    cohort_by_layer: dict[int, int] = {}
    for cohort in base.cohorts:
        subgroups: OrderedDict[tuple[Hashable, ...], list[int]] = OrderedDict()
        for layer_idx in cohort.layer_indices:
            layer_ops = by_layer.get(int(layer_idx), ())
            sig: tuple[Hashable, ...] = tuple(
                (
                    op.family,
                    op.recipe,
                    op.dtype,
                    None if _is_diff_op_safe_to_price_isolated(op) else op.local_shape,
                    op.stage,
                    op.stream,
                    None if _is_diff_op_safe_to_price_isolated(op) else physical_key(op),
                )
                for op in layer_ops
            )
            if int(layer_idx) in touched_stream_layers:
                sig = (*sig, ("stream_singleton", int(layer_idx)))
            subgroups.setdefault(sig, []).append(int(layer_idx))
        for sub_sig, indices in subgroups.items():
            c_idx = len(cohorts)
            rep_idx = indices[0]
            cohorts.append(_cohort_with_signature(
                cohort,
                cohort_index=c_idx,
                representative_layer=rep_idx,
                layer_indices=tuple(indices),
                representative_plan=plans_by_idx.get(rep_idx, cohort.representative_plan),
                signature=(*cohort.signature, sub_sig),
            ))
            for idx in indices:
                cohort_by_layer[idx] = c_idx
    return LayerCohortPlan(
        cohorts=tuple(cohorts),
        cohort_by_layer=cohort_by_layer,
        stage_counts=base.stage_counts,
        total_target_layers=base.total_target_layers,
        total_draft_layers=base.total_draft_layers,
    )


def _layer_normalized_diff_sig(op: OpSpec, book: _ReplayPrograms) -> tuple[Hashable, ...]:
    """Identify isolated replay work using occurrence-relative physical identity."""
    rec_obj = book.recipes.get(op.recipe) if op.recipe else None
    rec_tag = (type(rec_obj).__qualname__, repr(rec_obj)) if rec_obj is not None else ()
    return (physical_key(op), op.stage, op.stream, rec_tag)


def prewarm_cohort_diff_ops(
    case: Case,
    ops0: Sequence[OpSpec],
    cohort_plan: LayerCohortPlan,
    context: _ReplayContext | None,
    book: _ReplayPrograms,
) -> None:
    """Price each unique layer-label-normalized depth-varying op once across both caches."""
    if context is None or not ops0:
        return
    dur_cache: dict[_StagePhysicalKey, float] = context._cohort_pkey_dur_cache
    serv_cache: dict[_IsolatedRecipeKey, dict[str, float]] = context._cohort_diff_serviced_cache

    by_layer: dict[int, list[OpSpec]] = defaultdict(list)
    for op in ops0:
        if _is_target_body_op(op):
            by_layer[int(op.layer)].append(op)
    diff_entries: dict[_StagePhysicalKey, OpSpec] = {}
    for cohort in cohort_plan.cohorts:
        if len(cohort.layer_indices) < 2:
            continue
        rep_ops = by_layer.get(int(cohort.representative_layer), ())
        if not rep_ops:
            continue
        rep_pkeys = tuple((int(op.stage), physical_key(op)) for op in rep_ops)
        for lyr in cohort.layer_indices:
            if int(lyr) == int(cohort.representative_layer):
                continue
            l_ops = by_layer.get(int(lyr), ())
            if len(l_ops) != len(rep_ops):
                continue
            for op_r, pkey_r, op_l in zip(rep_ops, rep_pkeys, l_ops, strict=True):
                pkey_l = (int(op_l.stage), physical_key(op_l))
                if (
                    pkey_l != pkey_r
                    and _is_diff_op_safe_to_price_isolated(op_l)
                    and _is_diff_op_safe_to_price_isolated(op_r)
                ):
                    diff_entries.setdefault(pkey_r, op_r)
                    diff_entries.setdefault(pkey_l, op_l)
    if not diff_entries:
        return

    rec_map = book.recipes or {}
    ctx_rec_map = context.recipes.recipes or {} if isinstance(context, _ContextRecipeBook) and context.recipes is not None else {}

    def _serv_key(item: OpSpec) -> _IsolatedRecipeKey:
        rec_obj = rec_map.get(item.recipe) if item.recipe else None
        return (int(item.stage), physical_id(item), item.recipe, type(rec_obj).__qualname__ if rec_obj is not None else "")

    by_norm: dict[tuple[Hashable, ...], list[tuple[_StagePhysicalKey, OpSpec]]] = defaultdict(list)
    for pkey, op in diff_entries.items():
        if pkey in dur_cache and _serv_key(op) in serv_cache:
            continue
        if op.recipe in rec_map and op.recipe in ctx_rec_map and rec_map[op.recipe] != ctx_rec_map[op.recipe]:
            continue
        by_norm[_layer_normalized_diff_sig(op, book)].append((pkey, op))
    if not by_norm:
        return
    reps: list[OpSpec] = []
    pid_to_norms: dict[tuple[int, str], list[tuple[Hashable, ...]]] = defaultdict(list)
    for nsig, group in by_norm.items():
        rep_op = group[0][1]
        reps.append(rep_op)
        pid_to_norms[(int(rep_op.stage), physical_id(rep_op))].append(nsig)
    oc = operator_costs(case, tuple(reps), recipes=book, evaluation=context, replica=0)
    for row in oc["operators"]:
        raw_stage = row["operator"].get("stage")
        r_stage = int(raw_stage or 0) if isinstance(raw_stage, (int, float, str)) else 0
        r_pid = str(row["physical_id"])
        dur_val = float(row["duration_ms"])
        serv_val = dict(row.get("serviced") or {})
        for nsig in pid_to_norms.get((r_stage, r_pid), ()):
            for pkey, item in by_norm[nsig]:
                dur_cache[pkey] = dur_val
                serv_cache[_serv_key(item)] = serv_val


def _parse_span_task(task_name: str, known_ids: set[str]) -> tuple[int, str] | None:
    rep_tok, _, tail = str(task_name).partition(":")
    if not rep_tok.startswith("r") or not rep_tok[1:].isdigit():
        return None
    _, _, tail = tail.partition(":")
    keys = tail.split(":")
    for count in range(len(keys), 0, -1):
        oid = ":".join(keys[:count])
        if oid in known_ids:
            return int(rep_tok[1:]), oid
    return None


def _compute_kept_op_shifts(
    r0_rows: Sequence[_TimelineRow],
    ops0: Sequence[OpSpec],
    op_rep_map: Mapping[str, str],
    context: _ReplayContext | None,
) -> dict[str, float]:
    """Reconstruct exact cumulative timeline shift applied to each kept op by cohort expansion."""
    ops0_by_id = {op.op_id: op for op in ops0}
    row_by_op = {str(row.get("op_id") or ""): row for row in r0_rows}
    rep_keys: set[tuple[str, int]] = set()
    skipped_pairs: dict[tuple[str, int], list[tuple[OpSpec, OpSpec]]] = defaultdict(list)
    skipped_rep_key: dict[tuple[str, int], tuple[str, int]] = {}
    for oid, rep_oid in op_rep_map.items():
        op_l = ops0_by_id.get(oid)
        op_r = ops0_by_id.get(rep_oid)
        if op_l is None or op_r is None:
            continue
        l_key = _body_layer_key(op_l)
        r_key = _body_layer_key(op_r)
        if l_key is not None and r_key is not None:
            rep_keys.add(r_key)
            skipped_rep_key[l_key] = r_key
            skipped_pairs[l_key].append((op_l, op_r))
    rep_rows_by_layer: dict[tuple[str, int], list[_TimelineRow]] = defaultdict(list)
    for row in r0_rows:
        op0 = ops0_by_id.get(str(row.get("op_id") or ""))
        bkey = _body_layer_key(op0) if op0 is not None else None
        if bkey is not None and bkey in rep_keys:
            rep_rows_by_layer[bkey].append(row)
    rep_span_by_layer: dict[tuple[str, int], float] = {
        r_key: max(float(r["complete_ms"]) for r in rows) - min(float(r["ready_ms"]) for r in rows)
        for r_key, rows in rep_rows_by_layer.items()
        if rows
    }
    dur_cache: Mapping[_StagePhysicalKey, float] = {}
    if context is not None:
        dur_cache = context._cohort_pkey_dur_cache
    skipped_span_by_layer: dict[tuple[str, int], float] = {}
    for l_key, pairs in skipped_pairs.items():
        span_l = rep_span_by_layer.get(skipped_rep_key[l_key], 0.0)
        for op_l, op_r in pairs:
            pkey_l = (int(op_l.stage), physical_key(op_l))
            pkey_r = (int(op_r.stage), physical_key(op_r))
            if pkey_l == pkey_r:
                continue
            if pkey_l in dur_cache and pkey_r in dur_cache:
                span_l += float(dur_cache[pkey_l]) - float(dur_cache[pkey_r])
            elif op_l.op_id in row_by_op and op_r.op_id in row_by_op:
                span_l += float(row_by_op[op_l.op_id]["elapsed_ms"]) - float(row_by_op[op_r.op_id]["elapsed_ms"])
        skipped_span_by_layer[l_key] = span_l
    cum_shift = 0.0
    seen_skipped: set[tuple[str, int]] = set()
    kept_shift: dict[str, float] = {}
    for row in r0_rows:
        oid = str(row.get("op_id") or "")
        if oid in op_rep_map:
            op_l = ops0_by_id.get(oid)
            l_key = _body_layer_key(op_l) if op_l is not None else None
            if l_key is not None and l_key not in seen_skipped:
                seen_skipped.add(l_key)
                cum_shift += skipped_span_by_layer.get(l_key, 0.0)
        else:
            kept_shift[oid] = cum_shift
    return kept_shift


def _expand_cohort_service_spans(
    report: _ReplayReport,
    replay_graphs: Mapping[int, Sequence[OpSpec]],
    op_rep_map: Mapping[str, str],
    context: _ReplayContext | None = None,
) -> _ReplayReport:
    """Shift kept-op spans to expanded coordinates and expand service spans across all replicas."""
    if not op_rep_map or 0 not in replay_graphs:
        return report
    events = report.get("events") or ()
    evicted: dict[str, Sequence[tuple[float, float]]] = dict(report.get("evicted_service_spans") or {})
    if not events and not evicted:
        return report
    timeline = report.get("timeline") or ()
    r0_rows = [row for row in timeline if int(row.get("replica", 0)) == 0]
    kept_shift = _compute_kept_op_shifts(r0_rows, replay_graphs[0], op_rep_map, context)
    timing_by_op: dict[tuple[int, str], tuple[float, float, float]] = {
        (int(row.get("replica", 0)), str(row.get("op_id") or "")): (
            float(row.get("ready_ms", 0.0) or 0.0),
            float(row.get("complete_ms", 0.0) or 0.0),
            float(row.get("elapsed_ms", 0.0) or 0.0),
        )
        for row in timeline
    }
    stage_by_op: dict[str, int] = {op.op_id: int(op.stage) for op in replay_graphs[0]}
    known_ids = set(stage_by_op)
    rep_spans: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)
    changed = False
    for ev_name, spans in list(evicted.items()):
        parsed = _parse_span_task(ev_name, known_ids)
        if parsed is None:
            continue
        rep, oid = parsed
        sh = kept_shift.get(oid, 0.0)
        shifted = [(float(s) + sh, float(e) + sh) for s, e in spans]
        if sh:
            evicted[ev_name] = shifted
            changed = True
        rep_spans[(rep, oid)].extend(shifted)
    new_events: list[_TaskTraceRecord] = []
    events_changed = False
    for ev in events:
        parsed = _parse_span_task(str(ev.get("task", "")), known_ids)
        if parsed is not None and "start_ms" in ev and "end_ms" in ev:
            rep, oid = parsed
            sh = kept_shift.get(oid, 0.0)
            s_ms = _trace_time(ev, "start_ms") + sh
            e_ms = _trace_time(ev, "end_ms") + sh
            if sh:
                new_events.append({**ev, "start_ms": s_ms, "end_ms": e_ms})
                events_changed = True
            else:
                new_events.append(ev)
            if ev.get("serviced"):
                rep_spans[(rep, oid)].append((s_ms, e_ms))
        else:
            new_events.append(ev)
    replicas = tuple(sorted(replay_graphs))
    for oid, rep_oid in op_rep_map.items():
        if oid == rep_oid:
            continue
        stage = stage_by_op.get(oid, 0)
        for rep in replicas:
            src_spans = rep_spans.get((rep, rep_oid)) or rep_spans.get((0, rep_oid))
            dst_t = timing_by_op.get((rep, oid))
            rep_t = timing_by_op.get((rep, rep_oid))
            if not src_spans or dst_t is None or rep_t is None:
                continue
            ready_oid, complete_oid, elapsed_oid = dst_t
            ready_rep, _complete_rep, elapsed_rep = rep_t
            if not isclose(elapsed_oid, elapsed_rep, rel_tol=1e-9, abs_tol=1e-9):
                dst_spans = [(ready_oid, max(ready_oid, complete_oid))]
            else:
                delta = ready_oid - ready_rep
                dst_spans = [(s + delta, e + delta) for s, e in src_spans]
            evicted[f"r{rep}:s{stage}:{oid}"] = dst_spans
            changed = True
    if not changed and not events_changed:
        return report
    out: _ReplayReport = {**report, "evicted_service_spans": evicted}
    if events_changed:
        out["events"] = new_events
    return out


def _diff_op_isolated_in_timeline(op_id: str, timeline: Sequence[_TimelineRow]) -> bool:
    """Return True iff ``op_id`` on replica 0 does not overlap any other op in ``timeline``."""
    target = next(
        (r for r in timeline if int(r.get("replica", 0)) == 0 and str(r.get("op_id") or "") == op_id),
        None,
    )
    if target is None:
        return False
    t_lo = float(target.get("ready_ms", 0.0) or 0.0)
    t_hi = float(target.get("complete_ms", t_lo) or t_lo)
    for row in timeline:
        if int(row.get("replica", 0)) != 0 or str(row.get("op_id") or "") == op_id:
            continue
        r_lo = float(row.get("ready_ms", 0.0) or 0.0)
        r_hi = float(row.get("complete_ms", r_lo) or r_lo)
        if r_lo + _DIFF_OP_OVERLAP_EPS_MS < t_hi and r_hi > t_lo + _DIFF_OP_OVERLAP_EPS_MS:
            return False
    return True


def _accumulate_diff_cohort_metrics(
    case: Case,
    diff_pairs: Sequence[tuple[OpSpec, OpSpec]],
    rep_timelines: Mapping[tuple[str, int], Sequence[_TimelineRow]],
    replicas: Sequence[int],
    context: _ReplayContext,
    book: _ReplayPrograms,
    extra_serviced: _ResourceCounter,
    extra_busy: _ResourceCounter,
) -> bool:
    """Accumulate exact serviced & busy deltas for strictly isolated depth-varying diff ops."""
    for op_r, op_l in diff_pairs:
        r_key = _body_layer_key(op_r)
        if (
            r_key is None
            or not _is_diff_op_safe_to_price_isolated(op_r)
            or not _is_diff_op_safe_to_price_isolated(op_l)
            or float(op_r.link_bytes or 0.0) > 0.0
            or float(op_l.link_bytes or 0.0) > 0.0
            or not _diff_op_isolated_in_timeline(op_r.op_id, rep_timelines.get(r_key, ()))
        ):
            return False
    metrics_cache: dict[_IsolatedRecipeKey, _ResourceMetrics] = context._cohort_diff_metrics_cache

    def _diff_cache_key(item: OpSpec) -> _IsolatedRecipeKey:
        rec_obj = book.recipes.get(item.recipe) if item.recipe else None
        rec_tag = type(rec_obj).__qualname__ if rec_obj is not None else ""
        return (int(item.stage), physical_id(item), item.recipe, rec_tag)

    diff_metrics: dict[tuple[int, str], _ResourceMetrics] = {}
    for op_r, op_l in diff_pairs:
        for item in (op_r, op_l):
            skey = (int(item.stage), physical_id(item))
            if skey in diff_metrics:
                continue
            ckey = _diff_cache_key(item)
            if ckey in metrics_cache:
                diff_metrics[skey] = metrics_cache[ckey]
                continue
            ext = {dep: 0.0 for dep in _external_dependencies((item,))}
            rep_one = _evaluate_graph(
                case, {0: (item,)}, recipes=book, external_inputs=ext,
                evaluation=context, isolated=False, include_submission=False,
                trace_limit=0, fast_span_only=False, timeline_replicas=(0,),
            )
            ex_one = rep_one.get("execution") or {}
            entry = (_resource_values(ex_one, "serviced"), _resource_values(ex_one, "resource_busy_ms"))
            diff_metrics[skey] = entry
            metrics_cache[ckey] = entry

    def _add_mirrored(target: _ResourceCounter, src_map: Mapping[str, float], sign: float) -> None:
        for res_name, amt in src_map.items():
            if not amt or "scheduler@" in res_name:
                continue
            delta = sign * float(amt)
            target[res_name] += delta
            if "@r0:" in res_name:
                for peer in peers:
                    target[res_name.replace("@r0:", f"@r{peer}:", 1)] += delta

    peers = replicas[1:]
    for op_r, op_l in diff_pairs:
        key_r = (int(op_r.stage), physical_id(op_r))
        key_l = (int(op_l.stage), physical_id(op_l))
        serv_l, busy_l = diff_metrics.get(key_l, ({}, {}))
        serv_r, busy_r = diff_metrics.get(key_r, ({}, {}))
        _add_mirrored(extra_serviced, serv_l, 1.0)
        _add_mirrored(extra_busy, busy_l, 1.0)
        _add_mirrored(extra_serviced, serv_r, -1.0)
        _add_mirrored(extra_busy, busy_r, -1.0)
    return True


def _expand_cohort_serviced(
    case: Case,
    replay_graphs: Mapping[int, Sequence[OpSpec]],
    report: _ReplayReport,
    op_rep_map: Mapping[str, str],
    context: _ReplayContext,
    book: _ReplayPrograms,
    replay: ReplayOptions,
) -> _ReplayReport | None:
    """Reconstruct exact full-graph executed clocks, busy intervals, and service counters."""
    if not op_rep_map or 0 not in replay_graphs:
        return report
    exec_info = report.get("execution")
    if not isinstance(exec_info, Mapping) or not isinstance(exec_info.get("serviced"), Mapping):
        return report
    ops0 = replay_graphs[0]
    ops_by_id = {op.op_id: op for op in ops0}
    ops_by_rep_body: dict[int, dict[tuple[str, int], list[OpSpec]]] = {}
    for rep, r_ops in replay_graphs.items():
        by_body: dict[tuple[str, int], list[OpSpec]] = defaultdict(list)
        for op in r_ops:
            bkey = _body_layer_key(op)
            if bkey is not None:
                by_body[bkey].append(op)
        ops_by_rep_body[rep] = by_body
    skipped_layers_by_rep: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    diff_pairs: list[tuple[OpSpec, OpSpec]] = []
    for skipped_id, rep_id in op_rep_map.items():
        op_l = ops_by_id.get(skipped_id)
        op_r = ops_by_id.get(rep_id)
        if op_l is None or op_r is None:
            continue
        l_key = _body_layer_key(op_l)
        r_key = _body_layer_key(op_r)
        if l_key is not None and r_key is not None:
            skipped_layers_by_rep[r_key].add(l_key)
        if (int(op_l.stage), physical_key(op_l)) != (int(op_r.stage), physical_key(op_r)):
            diff_pairs.append((op_r, op_l))
    extra: _ResourceCounter = defaultdict(float)
    extra_busy: _ResourceCounter = defaultdict(float)
    rep_timelines: dict[tuple[str, int], tuple[_TimelineRow, ...]] = {}
    replicas = tuple(sorted(replay_graphs))
    for rep_key, skipped_keys in skipped_layers_by_rep.items():
        if not skipped_keys:
            continue
        rep_cut = {r: tuple(ops_by_rep_body[r].get(rep_key, ())) for r in replicas}
        if not rep_cut.get(0):
            continue
        cut_ext = {dep: 0.0 for r_ops in rep_cut.values() for dep in _external_dependencies(r_ops)}
        rep_report = _evaluate_graph(
            case, rep_cut, recipes=book, external_inputs=cut_ext,
            evaluation=context, isolated=False,
            include_submission=replay.include_submission,
            trace_limit=0, fast_span_only=False,
            timeline_replicas=(0,),
        )
        if len(rep_cut) > 1:
            rep_report = _mirror_dedup_directional_evidence(case, context, rep_cut, rep_report)
        rep_timelines[rep_key] = tuple(rep_report.get("timeline") or ())
        mult = len(skipped_keys)
        rep_exec = rep_report.get("execution") or {}
        for res_name, amount in _resource_values(rep_exec, "serviced").items():
            if amount and "scheduler@" not in res_name:
                extra[res_name] += float(amount) * mult
        for res_name, busy_amt in _resource_values(rep_exec, "resource_busy_ms").items():
            if busy_amt and "scheduler@" not in res_name:
                extra_busy[res_name] += float(busy_amt) * mult
    if diff_pairs and not _accumulate_diff_cohort_metrics(
        case, diff_pairs, rep_timelines, replicas, context, book, extra, extra_busy,
    ):
        return None
    serviced = _resource_values(exec_info, "serviced")
    for res_name, delta in extra.items():
        if delta:
            serviced[res_name] = max(0.0, float(serviced.get(res_name, 0.0)) + delta)
    busy_ms = _resource_values(exec_info, "resource_busy_ms")
    for res_name, delta in extra_busy.items():
        if delta:
            busy_ms[res_name] = max(0.0, float(busy_ms.get(res_name, 0.0)) + delta)
    full_time_ms = float(report.get("complete_ms", report.get("duration_ms", _execution_time(exec_info))))
    new_exec: _ExecutionSummary = {
        **exec_info,
        "time_ms": full_time_ms,
        "serviced": serviced,
        "resource_busy_ms": busy_ms,
    }
    return {**report, "execution": new_exec}


def _replicas_hardware_symmetric(case: Case, context: _ReplayContext, replicas: Sequence[int]) -> bool:
    if len(replicas) < 2:
        return True
    topology = context.bindings.topology
    assert topology is not None
    dies_by_rank = {int(d.rank): d for d in case.machine.dies}
    pp = max(1, int(case.runtime.parallel.pp))

    def _hw_sig(rep: int) -> tuple[Hashable, ...]:
        return tuple(
            (
                len(ranks := tuple(topology.ranks(rep, stage))),
                tuple(die.resource_signature if (die := dies_by_rank.get(int(rk))) is not None else None for rk in ranks),
            )
            for stage in range(pp)
        )

    sig0 = _hw_sig(replicas[0])
    return all(_hw_sig(rep) == sig0 for rep in replicas[1:])


def _graphs_symmetric_for_dedup(replay_graphs: Mapping[int, Sequence[OpSpec]]) -> tuple[int, tuple[int, ...]] | None:
    if len(replay_graphs) < 2:
        return None
    replicas = tuple(sorted(replay_graphs))
    r0 = replicas[0]
    ops0 = replay_graphs[r0]
    self0 = f"analysis{r0}:"
    for rep in replicas[1:]:
        ops_r = replay_graphs[rep]
        if len(ops_r) != len(ops0):
            return None
        self_r = f"analysis{rep}:"
        if any(not _ops_symmetric(op0, op_r, self0, {}, self_r, {}) for op0, op_r in zip(ops0, ops_r, strict=True)):
            return None
    return r0, replicas[1:]


def _expand_symmetric_peer_timeline(
    report: _ReplayReport,
    replay_graphs: Mapping[int, Sequence[OpSpec]],
    r0: int,
    peers: Sequence[int],
) -> _ReplayReport:
    """Mirror canonical r0 expanded cohort timeline rows onto symmetric DP peers."""
    base_timeline = list(report.get("timeline") or ())
    if not base_timeline or not peers:
        return report
    r0_rows = [row for row in base_timeline if int(row.get("replica", -1)) == r0]
    if not r0_rows:
        return report
    existing_reps = {int(row.get("replica", -1)) for row in base_timeline}
    r0_prefix = f"r{r0}:"
    added: list[_TimelineRow] = []
    for rep in peers:
        if rep in existing_reps:
            continue
        rep_prefix = f"r{rep}:"
        for row in r0_rows:
            clone = row.copy()
            oid = str(row.get("op_id") or "")
            clone["id"] = f"{rep_prefix}{oid}"
            clone["replica"] = rep
            clone["predecessors"] = [
                (rep_prefix + p[len(r0_prefix):]) if isinstance(p, str) and p.startswith(r0_prefix) else p
                for p in (row.get("predecessors") or ())
            ]
            added.append(clone)
    if not added:
        return report
    expanded = base_timeline + added
    return {
        **report,
        "timeline": expanded,
        "operator_occurrences": sum(1 for r in expanded if str(r.get("family", "")) != "barrier"),
    }


def _mirror_dedup_directional_evidence(
    case: Case,
    context: _ReplayContext,
    replay_graphs: Mapping[int, Sequence[OpSpec]],
    report: _ReplayReport,
) -> _ReplayReport:
    """Mirror canonical dynamic directional HBM & per-unit peaks onto deduplicated DP peers."""
    sym = _graphs_symmetric_for_dedup(replay_graphs)
    if sym is None:
        return report
    r0, peers = sym
    if not _replicas_hardware_symmetric(case, context, (r0, *peers)):
        return report
    exec_info = report.get("execution")
    if not isinstance(exec_info, Mapping):
        return report
    src_tag = f"@r{r0}:"
    serviced = _resource_values(exec_info, "serviced")
    busy = _resource_values(exec_info, "resource_busy_ms")
    peaks = _resource_values(exec_info, "peak_allocated")
    unit_peaks = _resource_values(exec_info, "peak_allocated_per_unit")
    changed = False
    dir_suffixes = (":r", ":w", ":ctr_r", ":ctr_w")
    skipped_dir_peers = tuple(
        rep for rep in peers
        if not any(
            f"@r{rep}:" in k and v and k.endswith(dir_suffixes)
            for k, v in serviced.items()
        )
    )
    if skipped_dir_peers:
        for res_name, amt in list(serviced.items()):
            if not amt or src_tag not in res_name or not res_name.endswith(dir_suffixes):
                continue
            b_val = busy.get(res_name)
            for rep in skipped_dir_peers:
                dst_name = res_name.replace(src_tag, f"@r{rep}:", 1)
                if not serviced.get(dst_name):
                    serviced[dst_name] = amt
                    if b_val is not None:
                        busy[dst_name] = b_val
                    changed = True
    r0_unit_peaks = {k: v for k, v in unit_peaks.items() if src_tag in k and v}
    if r0_unit_peaks:
        for rep in peers:
            rep_tag = f"@r{rep}:"
            if any(rep_tag in k and v for k, v in unit_peaks.items()):
                continue
            for k, v in r0_unit_peaks.items():
                unit_peaks[k.replace(src_tag, rep_tag, 1)] = v
                changed = True
            for k, v in list(peaks.items()):
                if src_tag in k and v:
                    dst = k.replace(src_tag, rep_tag, 1)
                    if not peaks.get(dst):
                        peaks[dst] = v
                        changed = True
    if not changed:
        return report
    new_exec: _ExecutionSummary = {
        **exec_info,
        "serviced": serviced,
        "resource_busy_ms": busy,
        "peak_allocated": peaks,
        "peak_allocated_per_unit": unit_peaks,
    }
    return {**report, "execution": new_exec}


def _main_stream_uncapped(stream_plan: StreamPlan, path: DatapathCapabilitySpec) -> bool:
    owners = bind_stream_owners(stream_plan, path).get(MAIN_STREAM)
    return (
        owners is not None
        and owners.isolation == "shared_cap"
        and owners.aic_limit >= path.aic_count
        and owners.aiv_limit >= path.aiv_count
    )


def _stream_plan_full_main_budget(
    context: _ReplayContext,
    stream_plan: StreamPlan | None,
    ops: Sequence[OpSpec],
) -> bool:
    """True when ``MAIN_STREAM`` owns an uncapped ``shared_cap`` core budget on every stage."""
    if stream_plan is None:
        return True
    replica = int(stream_plan.rank)
    return all(
        path is not None and _main_stream_uncapped(stream_plan, path)
        for stage in ({int(op.stage) for op in ops} or {0})
        for path in (context.bindings.datapath_for_stage(replica, stage),)
    )


def _resolve_cohort_streams(
    replay_graphs: Mapping[int, Sequence[OpSpec]],
    context: _ReplayContext,
    streams: Sequence[StreamPlan],
    book: _ReplayPrograms,
    eff_trace: int,
) -> tuple[bool, StreamPlan | None]:
    """Return ``(eligible, stream0)`` for exact cohort reduction with optional symmetric streams."""
    if eff_trace > 0 and any(
        isinstance(rec, _DboGrouped) for rec in (book.recipes or {}).values()
    ):
        return False, None
    if not streams:
        return eff_trace == 0, None
    by_rank = {int(plan.rank): plan for plan in streams}
    if len(by_rank) != len(streams) or set(by_rank) != set(replay_graphs) or 0 not in by_rank:
        return False, None
    stream0 = by_rank[0]
    if len(replay_graphs) > 1:
        sig0 = (stream0.lanes, stream0.assignments, stream0.events)
        if any((plan.lanes, plan.assignments, plan.events) != sig0 for plan in streams):
            return False, None
    if not _stream_plan_full_main_budget(context, stream0, replay_graphs[0]):
        return False, None
    touched_ids: set[str] = {oid for oid, _lane in stream0.assignments}
    for event in stream0.events:
        touched_ids.add(event.record_after)
        touched_ids.update(event.wait_before)
    if any(
        (bkey := _body_layer_key(op)) is not None
        and bkey[0] != "target"
        and (op.op_id in touched_ids or (op.stream or MAIN_STREAM) != MAIN_STREAM)
        for op in replay_graphs[0]
    ):
        return False, None
    return True, stream0


def _screen_report(
    case: Case, graphs: _Graphs, context: _ReplayContext, book: _ReplayPrograms,
    replay: ReplayOptions, *, deadline: float | None = None, fast: bool = False, trace_limit: int = 0,
    streams: Sequence[StreamPlan] = (), cut: bool = False,
) -> _ReplayReport:
    materialized = {rank: _materialize_control_deps(ops) for rank, ops in graphs.items()}
    external = {dep: 0.0 for ops in materialized.values()
                for dep in _external_dependencies(ops) if cut or dep == "analysis_input"}
    replay_graphs = {rank: replay_ops(ops) for rank, ops in materialized.items()}
    eff_trace = max(trace_limit, replay.event_limit) if not fast else 0
    token = ACTIVE_DEADLINE_MONO.set(Slot.of(deadline) if deadline is not None else EMPTY_SLOT)
    try:
        can_cohort, stream0 = (
            _resolve_cohort_streams(replay_graphs, context, streams, book, eff_trace)
            if (not cut and not replay.isolated and 0 in replay_graphs)
            else (False, None)
        )
        sym = _graphs_symmetric_for_dedup(replay_graphs) if (can_cohort and len(replay_graphs) > 1) else None
        if can_cohort and (
            len(replay_graphs) == 1
            or (sym is not None and _replicas_hardware_symmetric(case, context, tuple(sorted(replay_graphs))))
        ):
            refined = refine_layer_cohort_plan(case, replay_graphs[0], stream_plan=stream0)
            prewarm_cohort_diff_ops(case, replay_graphs[0], refined, context, book)
            replay_cohort = partial(execute_native_cohort_graph, case, replay_graphs,
                                    recipes=book, evaluation=context)
            raw_report, reduced_map, op_rep_map = replay_cohort(
                cohort_plan=refined, external_inputs=external,
                include_submission=replay.include_submission, isolated=False,
                trace_limit=eff_trace, compact=False,
                fast_span_only=fast, stream_plans=(streams or None),
                timeline_replicas=(0,) if len(replay_graphs) == 1 else None,
            )
            if not _is_graph_report(raw_report):
                raise ModelingError("rewrite_cohort_report_duration_missing")
            report = raw_report
            if len(replay_graphs) > 1 and not fast:
                report = _mirror_dedup_directional_evidence(case, context, replay_graphs, report)
            if reduced_map is not None and op_rep_map:
                if sym is not None:
                    report = _expand_symmetric_peer_timeline(report, replay_graphs, sym[0], sym[1])
                if eff_trace > 0:
                    report = _expand_cohort_service_spans(report, replay_graphs, op_rep_map, context=context)
                if not fast:
                    # Full cohort replay in ``layer_runs._rebuild_full_cohort_counters``
                    # already scales ``execution["serviced"]`` and ``resource_busy_ms``
                    # to exact full depth; only fast-span reports need expansion here.
                    return report
                expanded = _expand_cohort_serviced(
                    case, replay_graphs, report, op_rep_map, context, book, replay,
                )
                if expanded is not None:
                    return expanded
            else:
                return report
        report = _evaluate_graph(
            case, replay_graphs,
            recipes=book, external_inputs=external, evaluation=context,
            isolated=replay.isolated and not cut, include_submission=replay.include_submission,
            trace_limit=eff_trace,
            fast_span_only=fast, stream_plans=streams or None,
        )
        if len(replay_graphs) > 1 and not fast and eff_trace == 0 and not streams:
            report = _mirror_dedup_directional_evidence(case, context, replay_graphs, report)
        return report
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def _normalize_cut_streams(
    streams: Sequence[StreamPlan], ordinals_by_rank: Mapping[int, Mapping[str, int]],
) -> tuple[_NormalizedStream, ...]:
    norm: list[_NormalizedStream] = []
    for plan in streams:
        ords = ordinals_by_rank.get(plan.rank, {})
        assignments = tuple((ords.get(oid, oid), lane) for oid, lane in plan.assignments)
        events = tuple(
            (
                ords.get(ev.record_after, ev.record_after),
                tuple(ords.get(target, target) for target in ev.wait_before),
                ev.event_id,
            )
            for ev in plan.events
        )
        norm.append((plan.rank, plan.lanes, assignments, events))
    return tuple(norm)


def _cut_layer_key(
    graph: _Graphs, book: _ReplayPrograms, streams: Sequence[StreamPlan], need_eval: bool,
) -> str:
    ranks = []
    ordinals_by_rank = {}
    for rank, ops in sorted(graph.items()):
        ordinals = {op.op_id: index for index, op in enumerate(ops)}
        ordinals_by_rank[rank] = ordinals
        op_sigs: list[tuple[Hashable, ...]] = []
        for op in ops:
            recipe = book.recipes.get(op.recipe) if op.recipe else None
            recipe_sig = (type(recipe).__name__, repr(recipe)) if recipe is not None else None
            signature = (
                physical_key(op), op.stage, op.stream, recipe_sig, op.phase,
                tuple(ordinals.get(dep, -1) for dep in op.deps),
            )
            op_sigs.append((op.op_id, *signature) if need_eval else signature)
        ranks.append((rank, tuple(op_sigs)))
    norm_streams = streams if need_eval else _normalize_cut_streams(streams, ordinals_by_rank)
    return _json_digest((tuple(ranks), norm_streams, bool(need_eval)), default=_digest_default)

_UniqueValue = TypeVar("_UniqueValue", bound=Hashable)


def _ordered_unique(values: Iterable[_UniqueValue]) -> tuple[_UniqueValue, ...]:
    return tuple({value: None for value in values})


_CacheKey = TypeVar("_CacheKey")
_CacheValue = TypeVar("_CacheValue")


def _memo_put(cache: OrderedDict[_CacheKey, _CacheValue], key: _CacheKey, value: _CacheValue) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > MAX_SCREEN_CACHE_ENTRIES:
        cache.popitem(last=False)

def _external_dependencies(ops: Sequence[OpSpec]) -> set[str]:
    ids = {op.op_id for op in ops}
    return {dep for op in ops for dep in op.deps if dep not in ids}

def _dossier(handle: ScenarioHandle) -> ScenarioDossier:
    cost: defaultdict[str, float] = defaultdict(float)
    for row in handle.u_eval.operators:
        if row.start_ms.status == "present" and row.end_ms.status == "present":
            cost[row.occurrence.op_id] += row.end_ms.value - row.start_ms.value
    def priority(item: tuple[str, float]) -> tuple[float, str]:
        return (-item[1], item[0])

    bottlenecks = sorted(cost.items(), key=priority)[:MAX_BOTTLENECK_OPS]
    return ScenarioDossier(handle.scenario_digest, handle, handle.archetypes,
                           handle.full_u_ns, handle.full_m_ns, _coverage(handle),
                           tuple(BottleneckOp(op_id, duration) for op_id, duration in bottlenecks))
def _coverage(handle: ScenarioHandle) -> float:
    seed = handle._unmerge
    return len(seed.reference) / len(seed.layers) if seed.layers else 1.0
def prepare_scenario(
    request: ScenarioRequest,
    *,
    budget: EvalBudget = _DEFAULT_BUDGET,
    cache: OracleCache | None = None,
    spine: StepCompiler | None = None,
    primitives: _PrimitiveTrainingStore | None = None,
    primitive_table: PrimitiveTable | Literal[False] | None = None,
    allow_unbound_formula: bool = False,
) -> ScenarioDossier:
    deadline = _deadline(budget, request.replay)
    _check_budget(budget, deadline)
    case = request.case
    prim_table = primitive_table if primitive_table is not None else request.primitive_table
    if primitives is not None:
        if not isinstance(primitives, PrimitiveStore):
            raise ModelingError("rewrite_primitive_store_required")
        cache = None
    replay_frame = replace(request.replay, deadline_mono=EMPTY_SLOT)
    if cache is not None and spine is None:
        request_key = _json_digest((case.to_dict(), request.step, request.stack_id,
                                    replay_frame, primitives, _plan_digest_token(prim_table),
                                    bool(allow_unbound_formula)),
                                   default=_digest_default)
        if (hit := cache.get(request_key)) is not None:
            return _dossier(hit)
    scenario = resolve_scenario(case, request.step, spine=spine, stack_id=request.stack_id,
                                 primitives=primitives, primitive_table=prim_table)
    atomic = _atomic_step(scenario)
    mainline: PreparedStep = scenario.mainline_step
    context = CanonicalOriginSpine.replay_context(
        atomic.case, primitives=Slot.of(primitives) if isinstance(primitives, PrimitiveStore) else EMPTY_SLOT,
        primitive_table=Slot.of(prim_table) if prim_table is not None else EMPTY_SLOT,
    )
    book = CanonicalOriginSpine.leaf_replay_recipes(atomic.case, Slot.of(atomic.case.runtime.kernels))
    book_m = CanonicalOriginSpine.leaf_replay_recipes(mainline.case, Slot.of(mainline.case.runtime.kernels))

    def prepare_seed(resolved: ResolvedScenario, recipes: _ReplayPrograms, tier: Tier) -> _Seed:
        prepared = _atomic_step(resolved)
        _check_budget(budget, deadline)
        graphs = {entry.replica: entry.ops for entry in prepared.graph.executable}
        evaluation = _evaluate_origin_rewrite(
            resolved, apply_plan(empty_plan(resolved.base_graph_sha256, resolved.framing_sha256), resolved),
            tier, prim_table if isinstance(prim_table, PrimitiveTable) else None, request.replay, deadline,
        )
        archetypes = intern_step_archetypes(next(iter(graphs.values()), ()))
        layers: dict[int, dict[int, tuple[OpSpec, ...]]] = {}
        sites: defaultdict[str, set[int]] = defaultdict(set)
        reference: dict[int, int] = {}
        for replica, ops in graphs.items():
            for layer, members in _layers(ops).items():
                layers.setdefault(layer, dict.fromkeys(graphs, ()))[replica] = tuple(members)
            for op in ops:
                rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
                for key in (op.op_id, op.family, *rewrite.model_scope.entries, *rewrite.quant_scope.entries):
                    sites[key].add(op.layer)
        covered_layers = {layer for item in archetypes for layer in item.layer_indices}
        intervals: dict[int, tuple[int, int]] = {}
        for row in evaluation.operators:
            if not row.op_spec.present or row.op_spec.value.layer not in covered_layers:
                continue
            layer = row.op_spec.value.layer
            if row.start_ms.status == "present" and row.end_ms.status == "present":
                start = round(row.start_ms.value * NS_PER_MS)
                end = round(row.end_ms.value * NS_PER_MS)
                low, high = intervals.get(layer, (start, end))
                intervals[layer] = min(start, low), max(end, high)
        reference.update((layer, end - start) for layer, (start, end) in intervals.items())
        return _Seed(resolved, recipes, evaluation, archetypes, layers, dict(sites),
                     {rank: _operator_work_totals(ops) for rank, ops in graphs.items()},
                     {layer: {rank: _operator_work_totals(ops) for rank, ops in cut.items()} for layer, cut in layers.items()},
                     reference, sum(reference.values()))

    digest = _json_digest((scenario.scenario_sha256, replay_frame, bool(allow_unbound_formula)), default=_digest_default)
    mainline_digest = _json_digest(("mainline", mainline.graph.executable, mainline.case.runtime.to_dict()),
                                   default=_digest_default)
    u = prepare_seed(scenario, book, "unmerge")
    resolved_m = replace(
        scenario,
        base_graph_sha256=mainline_digest,
        atomic_step=mainline,
        atomic_ops=mainline.graph.executable,
        stream_plans=mainline.graph.streams,
        semantic_regions=mainline.semantic_regions,
        scenario_contract=mainline.scenario_contract or scenario.scenario_contract,
        runtime_quant_plan=mainline.runtime_quant_plan or scenario.runtime_quant_plan,
    )
    m = prepare_seed(resolved_m, book_m, "mainline")
    handle = ScenarioHandle(digest, scenario, u.archetypes, context, book, u.evaluation, m.evaluation,
                            u.total_ns, round(u.evaluation.span_ms * NS_PER_MS),
                            round(m.evaluation.span_ms * NS_PER_MS), u, m,
                            replace(request.replay, deadline_mono=EMPTY_SLOT),
                            allow_unbound_formula=bool(allow_unbound_formula))
    if cache is not None and spine is None:
        cache.put(handle, request_key=request_key)
    return _dossier(handle)
def _baseline(handle: ScenarioHandle, plan: RewritePlan) -> _Seed:
    return (handle._mainline if plan.base_graph_sha256 == handle._mainline.scenario.base_graph_sha256
            else handle._unmerge)

@runtime_checkable
class _ExpectedGroupedRecipe(Protocol):
    @property
    def matrix(self) -> _ReplayRecipe: ...

    def _lower_one(self) -> Program: ...

    def lower(self, context: _GroupedContext) -> Program: ...


_MATRIX_TILE_FIELDS = frozenset({"tile_m", "tile_n", "tile_k", "slots"})


class _GroupedContext(Protocol):
    @property
    def op(self) -> Hashable | None: ...

    @property
    def native_work(self) -> Mapping[str, float]: ...

    @property
    def minimum_ms(self) -> float: ...

    @property
    def for_phase(self) -> _PreparePhase: ...


class _PreparePhase(Protocol):
    def __call__(self, work: Work, /, *, kernel: str) -> _GroupedContext: ...


if TYPE_CHECKING:
    class _GroupedPhase(DataclassInstance, _GroupedContext, Protocol):
        pass

    class _MatrixRecipeFields(DataclassInstance, _ReplayRecipe, Protocol):
        pass

    class _GroupedRecipeFields(DataclassInstance, _ExpectedGroupedRecipe, Protocol):
        pass


def _is_grouped_phase(phase: _GroupedContext) -> TypeGuard[_GroupedPhase]:
    return not isclass(phase) and is_dataclass(phase)


def _is_grouped_recipe_dataclass(recipe: _ExpectedGroupedRecipe) -> TypeGuard[_GroupedRecipeFields]:
    return not isclass(recipe) and is_dataclass(recipe)


def _is_dataclass_record(value: _ReportValue) -> TypeGuard[DataclassInstance]:
    return not isclass(value) and is_dataclass(value)


def _has_matrix_tile_fields(recipe: _ReplayRecipe) -> TypeGuard[_MatrixRecipeFields]:
    if not _is_dataclass_record(recipe):
        return False
    tile_fields: tuple[Field[Hashable], ...] = fields(recipe)
    return _MATRIX_TILE_FIELDS.issubset(item.name for item in tile_fields)


@dataclass(frozen=True, slots=True)
class _DboGrouped:
    recipe: _ExpectedGroupedRecipe
    cohorts: tuple[tuple[float, float], ...]

    def lower(self, context: _GroupedContext) -> Program:
        op = context.op
        if not isinstance(op, OpSpec):
            raise ModelingError("rewrite_dbo_operator_required")
        _, n, k = op.local_shape
        work = Work(dict(op.matrix_flops or ((op.dtype, op.flops),)),
                    {k: v for k, v in context.native_work.items() if k != "cube"})
        moe = op.execution.moe
        original_weight = op.execution.operands.value_or(_EMPTY_OPERANDS).weight_bytes.value_or(0.0)
        routed_weight = moe.routed_weight_read_bytes.value_or(original_weight)
        expected_total = op.execution.token_work.expected_rows.value_or(0.0)
        active_total = moe.expected_active_experts.value_or(0.0)
        if expected_total <= 0 or active_total <= 0:
            raise ModelingError(f"rewrite_dbo_routing_unbound:{op.op_id}")
        for_phase: _PreparePhase = context.for_phase
        shared_weight = original_weight - routed_weight
        stages = []
        for cohort, (expected_rows, active) in enumerate(self.cohorts):
            share = expected_rows / expected_total
            name = f"{_COHORT_PREFIX}_{cohort}"
            ratio = active / active_total
            cold_shared = shared_weight if cohort == 0 else 0
            weight = routed_weight * ratio + cold_shared
            scaled = work.scaled(share)
            traffic = {role: (work.resources.get(role, 0) - original_weight) * share + weight
                       for role in ("hbm", "mte2")}
            phase = for_phase(Work(scaled.matrix, {**scaled.resources, **traffic}), kernel=name)
            phase_op = phase.op
            if not isinstance(phase_op, OpSpec):
                raise ModelingError("rewrite_dbo_phase_operator_required")
            execution = phase_op.execution
            operands = execution.operands.value_or(_EMPTY_OPERANDS)
            quant = phase_op.quant
            packed_weight = op.quant.packed_weight_bytes
            scale = op.quant.activation_scale_bytes
            if packed_weight.present and original_weight:
                quant = replace(quant, packed_weight_bytes=Slot.of(ceil(packed_weight.value * weight / original_weight)))
            if scale.present:
                quant = replace(quant, activation_scale_bytes=Slot.of(scale.value * share))
            execution = replace(
                execution,
                operands=Slot.of(replace(operands, weight_bytes=Slot.of(weight))),
                token_work=replace(execution.token_work, expected_rows=Slot.of(expected_rows)),
                moe=replace(execution.moe, expected_active_experts=Slot.of(active),
                            routed_weight_read_bytes=Slot.of(routed_weight * ratio)),
            )
            child = replace(phase_op, local_shape=(ceil(expected_rows), n, k), quant=quant, execution=execution)
            if not _is_grouped_phase(phase):
                raise ModelingError("rewrite_dbo_phase_context_required")
            program = self.recipe.lower(replace(phase, op=child, record_mapping=None))
            stages.append(Stage(name, program=Slot.of(program) if program is not None else EMPTY_SLOT))
        return KernelProgram(tuple(stages), minimum_ms=context.minimum_ms)

def _cohort_moments(case: Case, op: OpSpec) -> tuple[_RoutingMoments, _RoutingMoments]:
    model, parallel = case.model, case.runtime.parallel
    layer = next((layer for layer in model.layer_plans if layer.index == op.layer), None)
    transport = op.execution.transport.value_or(_EMPTY_TRANSPORT)
    moe = op.execution.moe
    if layer is None or not layer.num_experts or transport.physical_slot_rows.value_or(()):
        raise ModelingError(f"rewrite_dbo_routing_unbound:{op.op_id}")
    layer_plan = layer
    policy = RoutingPolicy(plan_slots=expert_slot_plan)
    ids = transport.representative_expert_ids.value_or(())
    eplb_damped = transport.routing_eplb_active.value if transport.routing_eplb_active.present else None
    zero_experts = moe.zero_experts.value_or(0)
    target = (op.execution.token_work.expected_rows.value_or(0.0), moe.expected_active_experts.value_or(0.0))

    candidates: list[Callable[[int], _RoutingMoments]] = []
    if ids:
        def expert_moments(tokens: int) -> _RoutingMoments:
            rows, active = policy.expert_moments(model, layer_plan, tokens)
            return fsum(rows[i] for i in ids), fsum(active[i] for i in ids)

        candidates.append(expert_moments)
    else:
        def local_moments(tokens: int, owner: int | None) -> _RoutingMoments:
            return policy.local(
                model, layer_plan, parallel, tokens, owner=owner, runtime=case.runtime,
                eplb_damped=bool(eplb_damped) if eplb_damped is not None else None,
                zero_experts=zero_experts,
            )

        if op.sharding.ep_rank.present:
            candidates.append(partial(local_moments, owner=op.sharding.ep_rank.value))
        candidates.append(partial(local_moments, owner=None))

    valid_tokens = moe.routing_realization.value.valid_tokens if moe.routing_realization.present else 0
    for moments in candidates:
        per_token, _ = moments(1)
        token_guesses = []
        if valid_tokens >= 2:
            token_guesses.append(valid_tokens)
        inferred = round(target[0] / per_token) if per_token else 0
        if inferred >= 2 and inferred not in token_guesses:
            token_guesses.append(inferred)
        for tokens in token_guesses:
            if all(isclose(a, b) for a, b in zip(moments(tokens), target, strict=True)):
                return moments(tokens // 2), moments(tokens - tokens // 2)
    raise ModelingError(f"rewrite_dbo_routing_unbound:{op.op_id}")

def _device_counts(
    ops: Sequence[OpSpec], targets: Iterable[str], book: _ReplayPrograms, case: Case,
    include_submission: bool,
) -> tuple[tuple[OpSpec, ...], _ReplayPrograms]:
    target_ids = set(targets)
    producers: dict[str, tuple[int, int]] = {}
    supported = {"grouped_gemm", "grouped_moe", "mc2_protocol", "alltoall", "alltoallv"}
    updated = []
    known = {op.op_id for op in ops}
    for op in ops:
        domain = op.stage, op.layer
        transport = op.execution.transport.value_or(_EMPTY_TRANSPORT)
        if (op.op_id in target_ids or transport.device_group_list.value_or(False)
                or any(producers.get(dep) == domain for dep in op.deps)):
            producers[op.op_id] = domain
        if op.op_id in producers and (
            op.family in supported or op.recipe in EAGER_MOE_DISPATCH_RECIPES
        ):
            op = _with_device_group_list(op, elide_d2h=True)
            if op.recipe in EAGER_MOE_DISPATCH_RECIPES:
                # The existing dispatch recipe consumes device counts. Its eager
                # entry-point ID otherwise inserts a host split-size rendezvous.
                identifier = f"rewrite_device_counts:{op.recipe}"
                book = register_recipe(book, identifier, book.select(op))
                op = replace(op, recipe=identifier)
                ep = transport.moe_ep_size.value_or(case.runtime.parallel.ep)
                scope = op.capture.value.graph_replay_scope.value_or("none") if op.capture.present else "none"
                if (include_submission and op.phase == "prefill" and ep > 1
                        and scope == "none"
                        and case.machine.host_solo_bw_gbps("d2h").present):
                    # Keep the device rendezvous that the implicit host barrier
                    # previously scheduled before it performed the D2H copy.
                    gather = op.op_id.rsplit(".", 1)[0] + ".moe_histogram_gather"
                    if gather not in known:
                        collective = transport.collective.value_or(_EMPTY_COLLECTIVE)
                        size = collective.split_dtype_bytes.value_or(DEFAULT_SPLIT_DTYPE_BYTES)
                        dtype = {1: "int8", 2: "int16", 4: "int32", 8: "int64"}.get(size)
                        if dtype is None:
                            raise ModelingError(f"rewrite_split_dtype_width_unsupported:{op.op_id}:{size}")
                        updated.append(comm_op(
                            op_id=gather, deps=op.deps, stage=op.stage, layer=op.layer,
                            requests=op.requests, family="allgather", phase=op.phase, recipe="ring_allgather",
                            link_bytes=(ep - 1) * ep * size, shape=(ep, ep), dtype=dtype,
                            sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep"))),
                        ))
                    op = replace(op, deps=_ordered_unique((*op.deps, gather)))
        updated.append(op)
    return tuple(updated), book

def _bind_collective_op(
    op: OpSpec, replica: int, binding: CollectiveRewriteRecord, topology: _ReplayTopology,
    registered: dict[str, _ReplayRecipe],
) -> OpSpec:
    recipes: dict[str, Callable[[], _ReplayRecipe]] = {
        "ring": RingCollective, "pairwise": PairwiseCollective, "oneshot": OneShotCollective,
    }
    sharding = op.sharding
    group_axis = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    axis = group_axis.value.value if group_axis.present else "tp"
    stage = sharding.source_stage.value_or(op.stage)
    groups = topology.groups(axis, replica, stage, sharding=sharding)
    route: Callable[[int, int], Sequence[tuple[str, int, int]]] = topology.route
    pairs = ((a, b) for group in groups for a, b in (
        zip(group, group[1:] + group[:1], strict=True) if binding.mode == "ring"
        else ((a, b) for a in group for b in group)) if a != b)
    if (binding.mode not in recipes or binding.topology_route not in topology.links
            or any(not any(name == binding.topology_route for name, _, _ in route(a, b))
                   for a, b in pairs)):
        raise ModelingError(f"rewrite_collective_route_recipe_unbound:{op.op_id}")
    identifier = f"rewrite_collective:{op.op_id}:{binding.mode}:{binding.topology_route}"
    registered[identifier] = recipes[binding.mode]()
    return replace(op, recipe=identifier)


def _op_or_absorbed_uses_simt(op: OpSpec, absorbed_ops: Sequence[OpSpec]) -> bool:
    for item in (op, *absorbed_ops):
        if not item.execution.rewrite.present:
            continue
        declaration = item.execution.rewrite.value
        if (declaration.uses_simt.value_or(False)
                or declaration.tile_uses_simt.value_or(False)
                or declaration.template_param_uses_simt.value_or(False)
                or declaration.backend_target.text_or("").strip().lower() in _SIMT_BACKEND_TARGETS):
            return True
    return False


def _prepare_fused_owner_pipe_work(op: OpSpec, *, uses_simt: bool) -> OpSpec:
    """Apply split ``mte2_aic``/``mte2_aiv``, ``fixpipe``, & SIMT flags on Engine replay copy."""
    execution = op.execution
    rewrite = execution.rewrite.value_or(_EMPTY_REWRITE)
    aic_b = rewrite.fused_mte2_aic_bytes.value_or(0.0)
    aiv_b = rewrite.fused_mte2_aiv_bytes.value_or(0.0)
    fixpipe_b = op.quant.fixpipe_bytes.value_or(0.0)
    work = execution.lowering.resource_work.value_or(_EMPTY_WORK)
    mte2_bytes = op.mte2_bytes
    if aic_b > 0.0 and aiv_b > 0.0:
        work = replace(work, mte2_aic_bytes=work.mte2_aic_bytes + aic_b, mte2_aiv_bytes=work.mte2_aiv_bytes + aiv_b)
        mte2_bytes = 0.0
    if fixpipe_b > 0.0 and work.fixpipe_bytes <= 0.0:
        work = replace(work, fixpipe_bytes=fixpipe_b)
    if work != execution.lowering.resource_work.value_or(_EMPTY_WORK):
        execution = replace(execution, lowering=replace(execution.lowering, resource_work=Slot.of(work)))
    if uses_simt and not rewrite.tile_uses_simt.value_or(False):
        execution = replace(execution, rewrite=Slot.of(replace(rewrite, tile_uses_simt=Slot.of(True))))
    return op if execution is op.execution else replace(op, mte2_bytes=mte2_bytes, execution=execution)


def _bind_formula_fused_recipe(
    scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, applied: AppliedPlan,
) -> tuple[FusedPipelineRecipe, bool]:
    """Build a white-box L0-pipe ``FusedPipelineRecipe`` from absorbed atomic ops."""
    by_id = {atom.op_id: atom for atom in atomic_entry.ops}
    absorbed_by_op = applied.absorbed_by_region()
    absorbed_ids = absorbed_by_op.get(op.op_id, ())
    absorbed_ops = tuple(by_id[oid] for oid in absorbed_ids if oid in by_id) or (op,)
    formula = FormulaKernelSpec.from_ops(absorbed_ops, name=op.recipe or op.op_id)
    uses_simt = formula.uses_simt or _op_or_absorbed_uses_simt(op, absorbed_ops)
    if uses_simt and not formula.uses_simt:
        formula = replace(formula, uses_simt=True)
    datapath = _scenario_path(scenario, atomic_entry.replica, op.stage)
    if datapath is None:
        raise ModelingError(f"MULTI_POOL_CAPACITY:{op.op_id}:ub_datapath_missing")
    _, algo, _, ub_pk, ub_cap, l1_pk, l1_cap, l0_pk, l0_cap, solved_depth, sram_ok = (
        solve_formula_sram(formula, datapath, calibration_source=SEALED_TILELANG_CALIBRATION)
    )
    if not sram_ok:
        raise ModelingError(
            f"MULTI_POOL_CAPACITY:{op.op_id}:{algo}:ub={ub_pk}>{ub_cap}"
            f":l1={l1_pk}/{l1_cap}:l0={l0_pk}/{l0_cap}"
        )
    depth = max(1, int(solved_depth))
    return FusedPipelineRecipe(
        slots=depth,
        row_reduction=formula.row_reduction,
        abi_signature_id=formula.resolved_abi_signature(),
        binding_state="unbound_formula_projection",
        pipe_stages=formula.pipe_stages,
    ), uses_simt


_SHIPPING_ABI_RECIPE_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    cann_symbols.AddRmsNormDynamicQuant: ("add_rmsnorm_quant",),
    cann_symbols.AddRmsNormDynamicMxQuant: ("add_rmsnorm_quant",),
    cann_symbols.SwiGluQuant: ("swiglu_quantize",),
    cann_symbols.DequantSituQuant: ("situ_quantize",),
    cann_symbols.AllGatherMatmulV2: ("mc2_all_gather_matmul",),
    cann_symbols.MatmulReduceScatterV2: ("mc2_matmul_reduce_scatter",),
    cann_symbols.MlaPrologV4WeightNz: ("mla_prolog_v4_arch35",),
    cann_symbols.MlaPrologV3WeightNz: ("mla_prolog_v4_arch35",),
    cann_symbols.MegaMoe: ("megamoe_arch35",),
})


def _recipe_content_digest(value: _DigestInput) -> str:
    payload = canonical_recipe_content(value)
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:_RECIPE_DIGEST_LEN]


def _bind_catalog_op(
    scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, template: TemplateBinding | None,
    applied: AppliedPlan, stream: StreamPlan | None, catalog_memo: CatalogReplayMemo,
    registered: dict[str, _ReplayRecipe],
) -> tuple[str, FusedRegionSummary] | None:
    resolved = resolve_catalog_recipe(scenario, atomic_entry, op, template, applied, stream, catalog_memo)
    if resolved is None:
        return None
    recipe, summary = resolved
    identifier = catalog_recipe_id(atomic_entry.replica, op, template, summary)
    registered[identifier] = recipe
    return identifier, summary


def _is_executable_replay_recipe(recipe: _ReplayRecipe, book: _ReplayPrograms) -> bool:
    return recipe is not book.default and (
        not isinstance(recipe, FusedPipelineRecipe) or recipe.binding_state in {"bound_implementation", "bound_measured"}
    )


def _resolve_fused_binding(
    scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, applied: AppliedPlan,
    book: _ReplayPrograms, catalog: tuple[str, FusedRegionSummary] | None,
    handle: ScenarioHandle, registered: dict[str, _ReplayRecipe], *, allow_unbound_formula: bool,
) -> tuple[OpSpec, _BindingState, bool]:
    """Resolve a user profile, an executable program binding, or a formula in that order."""
    edit_op = next(
        edit.operation for edit in applied.plan.edits
        if op.op_id == f"rewrite:{edit.edit_id}"
    )
    if not isinstance(edit_op, FuseRegion):
        raise ModelingError(f"rewrite_fusion_recipe_unbound:{op.op_id}:{op.recipe}")
    boundaries = edit_op.kernel_boundaries
    has_measured_store = isinstance(_context_cost(handle.evaluation_context).primitives, PrimitiveStore)
    exact_recipe = book.recipes.get(op.recipe)
    if len(boundaries) == 1:
        assert_non_composite_implementation_id(boundaries[0].abi_id)
        if catalog or (exact_recipe is not None and _is_executable_replay_recipe(exact_recipe, book)):
            state: _BindingState = "bound_measured" if has_measured_store and exact_recipe is not None else "bound_implementation"
            return op, state, False
    if (
        len(boundaries) == 1
        and op.recipe in {"gemm", cann_symbols.Matmul, cann_symbols.QuantMatmulV4}
        and op.execution.lowering.law2_block_gemm.value_or(False)
        and op.flops > 0
    ):
        selected = book.select(replace(op, family="gemm", recipe="gemm"))
        if _is_executable_replay_recipe(selected, book):
            sig = _recipe_content_digest((type(selected).__qualname__, repr(selected)))
            identifier = f"rewrite_law2_gemm:{sig}"
            registered[identifier] = selected
            state = "bound_measured" if has_measured_store else "bound_implementation"
            return replace(op, recipe=identifier), state, False
    if (
        len(boundaries) == 1
        and edit_op.fusion_tier in {"K1_shipping", "K1_proposed_pr"}
        and op.recipe in _SHIPPING_ABI_RECIPE_NAMES
    ):
        for candidate_key in _SHIPPING_ABI_RECIPE_NAMES[op.recipe]:
            shipping_recipe = book.recipes.get(candidate_key) or book.families.get(candidate_key)
            if shipping_recipe is not None and _is_executable_replay_recipe(shipping_recipe, book):
                identifier = f"rewrite_k1_abi:{candidate_key}"
                registered[identifier] = shipping_recipe
                state = "bound_measured" if has_measured_store else "bound_implementation"
                return replace(op, recipe=identifier), state, False
    if len(boundaries) != 1 or not allow_unbound_formula:
        raise ModelingError(f"rewrite_fusion_recipe_unbound:{op.op_id}:{op.recipe}")
    formula_recipe, uses_simt = _bind_formula_fused_recipe(scenario, atomic_entry, op, applied)
    sig = _recipe_content_digest(formula_recipe)
    identifier = f"rewrite_formula:{op.recipe}:{sig}"
    registered[identifier] = formula_recipe
    bound_op = _prepare_fused_owner_pipe_work(replace(op, recipe=identifier), uses_simt=uses_simt)
    return bound_op, "unbound_formula_projection", True


def _bind_replay(
    scenario: ResolvedScenario, applied: AppliedPlan, book: _ReplayPrograms,
    handle: ScenarioHandle, *, allow_unbound_formula: bool = False,
) -> _BoundReplay:
    """Bind the selected executable recipes and collect catalog audit summaries."""
    templates = {
        (binding.replica, binding.target_op): binding
        for binding in applied.template_bindings
    }
    atomic = {entry.replica: entry for entry in scenario.atomic_ops}
    summaries, unbound_ops, binding_states = [], [], []
    tiles = {
        (binding.replica, binding.target_op): binding
        for binding in applied.tile_bindings
    }
    streams = {stream.rank: stream for stream in applied.streams}
    registered: dict[str, _ReplayRecipe] = {}
    graphs: dict[int, tuple[OpSpec, ...]] = {}
    catalog_memo = handle._catalog_memo
    topology = handle.evaluation_context.bindings.topology
    collective = {
        (binding.replica, binding.target_op): binding
        for binding in applied.collective_rewrites
    }
    elided_sites = applied.elided_d2h_sites
    for entry in applied.executable:
        bound = []
        rank_elided = (
            tuple(oid for rep, oid in elided_sites if rep == entry.replica)
            if elided_sites else applied.elided_d2h_ops
        )
        ops, book = (_device_counts(entry.ops, rank_elided, book,
                                    _atomic_step(scenario).case, handle._replay.include_submission)
                     if rank_elided else (entry.ops, book))
        for op in ops:
            site = (entry.replica, op.op_id)
            template = templates.get(site)
            catalog = _bind_catalog_op(
                scenario, atomic[entry.replica], op, template, applied,
                streams.get(entry.replica), catalog_memo, registered,
            )
            if catalog:
                identifier, summary = catalog
                summaries.append(summary)
                op = replace(op, recipe=identifier)
            elif template:
                is_law2_gemm_tpl = (
                    template.template_id == "gemm"
                    and op.family == "rewrite_fused"
                    and op.execution.lowering.law2_block_gemm.value_or(False)
                )
                if template.template_id not in book.recipes and not is_law2_gemm_tpl:
                    raise ModelingError(f"rewrite_template_recipe_unbound:{op.op_id}:{template.template_id}")
                op = replace(op, recipe=template.template_id)
            if (col_binding := collective.get(site)) is not None:
                assert topology is not None
                op = _bind_collective_op(op, entry.replica, col_binding, topology, registered)
            if op.family == "rewrite_fused":
                op, state, is_unbound = _resolve_fused_binding(
                    scenario, atomic[entry.replica], op, applied, book, catalog, handle, registered,
                    allow_unbound_formula=allow_unbound_formula,
                )
                binding_states.append(OpBindingState(op.op_id, state))
                if is_unbound:
                    unbound_ops.append(op.op_id)
            binding = tiles.get(site)
            tile = binding.tile_spec if binding else None
            if binding is None:
                bound.append(op)
                continue
            recipe = registered.get(op.recipe) or book.select(op)
            grouped_recipe = recipe if isinstance(recipe, _ExpectedGroupedRecipe) else None
            if isinstance(tile, TilePipelineSpec):
                shape, _ = _solve_replay_tiles(scenario, entry.replica, op, tile, streams.get(entry.replica))
                matrix = grouped_recipe.matrix if grouped_recipe is not None else recipe
                if not _has_matrix_tile_fields(matrix):
                    raise ModelingError(f"rewrite_tile_recipe_unbound:{op.op_id}")
                m, n, k = shape.tile_shape.m, shape.tile_shape.n, shape.tile_shape.k
                matrix = replace(matrix, tile_m=m, tile_n=n, tile_k=k, slots=shape.depth)
                if grouped_recipe is not None and _is_grouped_recipe_dataclass(grouped_recipe):
                    grouped_recipe = replace(grouped_recipe, matrix=matrix)
                    recipe = grouped_recipe
                else:
                    grouped_recipe = None
                    recipe = matrix
            if binding.cohort_split == "dbo_2cohort":
                matrix_declaration = op.execution.matrix.value_or(_EMPTY_MATRIX)
                if (grouped_recipe is None or len(op.local_shape) != GROUPED_MATRIX_RANK or op.local_shape[0] < 2
                        or matrix_declaration.expert_rows.value_or(()) or matrix_declaration.rows_by_expert.value_or(())):
                    raise ModelingError(f"rewrite_dbo_recipe_unbound:{op.op_id}")
                recipe = _DboGrouped(grouped_recipe, _cohort_moments(_atomic_step(scenario).case, op))
                grouped_recipe = None
            # Register the base matrix; selection will apply its grouped adapter once.
            reg_recipe = grouped_recipe.matrix if grouped_recipe is not None else recipe
            if isinstance(reg_recipe, PlannedRecipe) and op.recipe in registered:
                identifier = op.recipe
            else:
                sig = _recipe_content_digest((type(reg_recipe).__qualname__, repr(reg_recipe)))
                identifier = f"rewrite_tile:{sig}"
                registered[identifier] = reg_recipe
            bound.append(replace(op, recipe=identifier))
        graphs[entry.replica] = tuple(bound)
    for identifier, recipe in registered.items():
        book = register_recipe(book, identifier, recipe)
    if applied.prefetch_leases:
        for replica, ops in graphs.items():
            graphs[replica], book = bind_prefetch_ops(
                _atomic_step(scenario).case, replica, ops, book, applied.prefetch_leases,
                partial(handle._prefetch_hardware_for, replica),
            )
    bound_streams = bind_prefetch_streams(graphs, applied.streams, applied.prefetch_leases)
    return (
        graphs, book, tuple(summaries), bound_streams,
        _ordered_unique(unbound_ops), _ordered_unique(binding_states),
    )
def _cut_plans(graphs: Mapping[int, Sequence[OpSpec]], streams: Sequence[StreamPlan]) -> tuple[StreamPlan, ...]:
    plans = []
    for plan in streams:
        ids = {op.op_id for op in graphs[plan.rank]}
        events = []
        for event in plan.events:
            waits = tuple(target for target in event.wait_before if target in ids)
            if event.record_after in ids and waits:
                events.append(replace(event, wait_before=waits))
        plans.append(replace(plan, assignments=tuple(pair for pair in plan.assignments if pair[0] in ids),
                             events=tuple(events)))
    return tuple(plans)
def _screen_scenario(seed: _Seed, plan: RewritePlan) -> tuple[ResolvedScenario, dict[int, dict[tuple[str, str], float]] | None]:
    scenario = seed.scenario
    if scenario.stream_plans or not plan.edits:
        return scenario, seed.work
    layers: set[int] = set()
    for edit in plan.edits:
        operation = edit.operation
        if isinstance(operation, QuantizeContract):
            for site in set(operation.scope) - set(operation.exclusions):
                layers.update(seed.sites.get(site, ()))
        elif isinstance(operation, (SelectTemplate, PipelineTiles, WeightPrefetch)):
            for ref in _rewrite_references(operation):
                if ref.kind != "atom":
                    return scenario, seed.work
                layers.update(seed.sites.get(ref.id, ()))
        else:
            return scenario, seed.work
    ranks = tuple(RankOps(entry.replica, tuple(
        op for layer in sorted(layers) for op in seed.layers[layer][entry.replica]
    )) for entry in scenario.atomic_ops)
    work = seed.layer_work[next(iter(layers))] if len(layers) == 1 else None
    return replace(scenario, atomic_ops=ranks), work

def _replay_cut(
    handle: ScenarioHandle, seed: _Seed, graph: _Graphs, book: _ReplayPrograms,
    streams: Sequence[StreamPlan], need_eval: bool, trace: int, deadline: float | None,
) -> tuple[int, _ReplayEvaluation | None]:
    key = (seed.scenario.base_graph_sha256, _cut_layer_key(graph, book, streams, need_eval), trace)
    with handle._cache_lock:
        cached = handle._layer_cache.get(key)
        if cached is not None:
            handle._layer_cache.move_to_end(key)
            return cached
    scenario = seed.scenario
    report = _screen_report(_atomic_step(scenario).case, graph, handle.evaluation_context, book, handle._replay,
                     deadline=deadline, fast=not need_eval, trace_limit=trace, streams=streams, cut=True)
    span = round(report["duration_ms"] * NS_PER_MS)
    evaluation = _replay_evaluation(scenario, graph, report, key[1], "should_achieve") if need_eval else None
    with handle._cache_lock:
        _memo_put(handle._layer_cache, key, (span, evaluation))
    return span, evaluation

def _remap_cut_evaluation(row: _ReplayEvaluation, src_graph: Mapping[int, Sequence[OpSpec]], dst_graph: Mapping[int, Sequence[OpSpec]]) -> _ReplayEvaluation:
    """Remap a cut-layer evaluation onto a structurally identical peer layer."""
    id_map: dict[tuple[int, str], str] = {}
    for rank, src_ops in src_graph.items():
        dst_ops = dst_graph.get(rank, ())
        for src_op, dst_op in zip(src_ops, dst_ops, strict=True):
            id_map[(rank, src_op.op_id)] = dst_op.op_id
    new_ops = tuple(
        replace(
            item,
            occurrence=replace(
                item.occurrence,
                op_id=id_map.get((item.occurrence.replica, item.occurrence.op_id), item.occurrence.op_id),
            ),
            predecessors=tuple(
                replace(pred, op_id=id_map.get((pred.replica, pred.op_id), pred.op_id))
                for pred in item.predecessors
            ),
        )
        for item in row.operators
    )
    service: dict[tuple[int, str], Sequence[tuple[float, float]]] = row.service_intervals
    cohorts: dict[tuple[int, str], dict[int, tuple[tuple[float, float], ...]]] = row.cohort_replicas
    new_service = {
        (rep, id_map.get((rep, oid), oid)): spans
        for (rep, oid), spans in service.items()
    }
    new_cohorts = {
        (rep, id_map.get((rep, oid), oid)): groups
        for (rep, oid), groups in cohorts.items()
    }
    return replace(row, operators=new_ops, service_intervals=new_service, cohort_replicas=new_cohorts)


def _replay_datapath(scenario: ResolvedScenario, replica: int, stage: int) -> DatapathCapabilitySpec:
    path = _scenario_path(scenario, replica, stage)
    if path is None:
        raise ModelingError(f"rewrite_stream_datapath_required:{replica}:{stage}")
    return path


def _stream_main_budget_full(scenario: ResolvedScenario, plan: StreamPlan | None, replica: int, stages: set[int]) -> bool:
    return plan is None or all(_main_stream_uncapped(plan, _replay_datapath(scenario, replica, stage)) for stage in stages)


def _stream_changed_layers(
    scenario: ResolvedScenario,
    graphs: Mapping[int, Sequence[OpSpec]],
    bound_streams: Sequence[StreamPlan],
    domain: set[int],
) -> set[int]:
    """Return layers actually affected by StreamPlan differences vs ``scenario.stream_plans``."""
    orig_by_rank = {plan.rank: plan for plan in scenario.stream_plans}
    new_by_rank = {plan.rank: plan for plan in bound_streams}
    affected: set[int] = set()
    for rank in orig_by_rank.keys() | new_by_rank.keys():
        orig_plan = orig_by_rank.get(rank)
        new_plan = new_by_rank.get(rank)
        if orig_plan == new_plan:
            continue
        ops = graphs.get(rank, ())
        stages = {int(op.stage) for op in ops}
        orig_main = next((lane for lane in orig_plan.lanes if lane.stream_id == MAIN_STREAM), None) if orig_plan else None
        new_main = next((lane for lane in new_plan.lanes if lane.stream_id == MAIN_STREAM), None) if new_plan else None
        main_unchanged = (
            (orig_plan is not None and new_plan is not None and orig_main == new_main)
            or (
                _stream_main_budget_full(scenario, orig_plan, rank, stages)
                and _stream_main_budget_full(scenario, new_plan, rank, stages)
            )
        )
        if not main_unchanged:
            return set(domain)
        touched_ids: set[str] = set()
        for plan in (orig_plan, new_plan):
            if plan is None:
                continue
            for oid, lane in plan.assignments:
                if lane != MAIN_STREAM:
                    touched_ids.add(oid)
            for event in plan.events:
                touched_ids.add(event.record_after)
                touched_ids.update(event.wait_before)
        if touched_ids:
            affected.update(int(op.layer) for op in ops if op.op_id in touched_ids)
    return affected


def _effective_cut_streams(
    scenario: ResolvedScenario, graph: Mapping[int, Sequence[OpSpec]], cut_streams: tuple[StreamPlan, ...],
) -> tuple[StreamPlan, ...]:
    """Drop no-op cut StreamPlans (zero non-main assignments/events, full main budget)."""
    if not cut_streams:
        return ()
    for plan in cut_streams:
        ops = graph.get(plan.rank, ())
        stages = {int(op.stage) for op in ops}
        if (
            plan.events
            or any(lane != MAIN_STREAM for _, lane in plan.assignments)
            or not _stream_main_budget_full(scenario, plan, plan.rank, stages)
        ):
            return cut_streams
    return ()


def _estimate(
    handle: ScenarioHandle, seed: _Seed, scenario: ResolvedScenario, applied: AppliedPlan,
    budget: EvalBudget, deadline: float | None, *, allow_unbound_formula: bool = False,
) -> _Estimate:
    baseline = seed.evaluation
    baseline_ns = round(baseline.span_ms * NS_PER_MS)
    # Quantization declarations are compatibility assertions against the
    # prepared representation. Their annotations leave the physical bound intact.
    if (all(receipt.status == "noop" for receipt in applied.edit_receipts)
            or all(isinstance(edit.operation, QuantizeContract) for edit in applied.plan.edits)):
        return baseline_ns, seed.total_ns, baseline, baseline, None, (), (), ()
    graphs, book, summaries, bound_streams, unbound_ops, binding_states = _bind_replay(
        scenario, applied, seed.book, handle, allow_unbound_formula=allow_unbound_formula,
    )
    layers = {replica: _layers(ops) for replica, ops in graphs.items()}
    domain = {op.layer for rank in scenario.atomic_ops for op in rank.ops}
    stream_layers = _stream_changed_layers(scenario, graphs, bound_streams, domain)
    changed = sorted(layer for layer in domain if layer in stream_layers or any(
        tuple(by_layer.get(layer, ())) != seed.layers[layer][rank] for rank, by_layer in layers.items()
    ))
    if not seed.reference.keys() >= set(changed):
        raise ModelingError("rewrite_edited_layer_outside_archetype_coverage")
    if (applied.prefetch_leases and not bound_streams and not handle._replay.include_submission
            and all(isinstance(edit.operation, WeightPrefetch) for edit in applied.plan.edits)):
        # Screen the extra DMA service per replica using each die's own HBM bandwidth.
        extra_ms = max(
            (fsum(
                op.hbm_bytes / handle._prefetch_hardware_for(rep, op.stage).hbm_bytes_per_ms
                for op in ops if op.family == "prefetch"
            ) for rep, ops in graphs.items()),
            default=0.0,
        )
        extra_ns = round(extra_ms * NS_PER_MS)
        return baseline_ns + extra_ns, seed.total_ns + extra_ns, baseline, baseline, None, summaries, unbound_ops, binding_states
    archetype_ns = seed.total_ns
    rows: list[_ReplayEvaluation] = []
    comparisons: list[_ReplayEvaluation] = []
    overlap = any(len(plan.lanes) > 1 for plan in bound_streams) or any(
        tile.cohort_split == "dbo_2cohort" for tile in applied.tile_bindings)
    rebind = any(isinstance(edit.operation, (FuseRegion, SelectTemplate)) for edit in applied.plan.edits)
    need_eval = overlap or rebind
    catalog_layers = {
        op.layer
        for summary in summaries
        for rank_entry in applied.executable
        for op in rank_entry.ops
        if op.op_id == summary.region_id
    }
    grouped_cuts: OrderedDict[
        tuple[str, int] | tuple[str, str, int],
        list[tuple[int, dict[int, tuple[OpSpec, ...]], tuple[StreamPlan, ...]]],
    ] = OrderedDict()
    for layer in changed:
        graph = {rank: tuple(by_layer.get(layer, ())) for rank, by_layer in layers.items()}
        cut_streams = _effective_cut_streams(scenario, graph, _cut_plans(graph, bound_streams))
        if layer in catalog_layers:
            gkey: tuple[str, int] | tuple[str, str, int] = ("unique", layer)
        else:
            after_sig = _cut_layer_key(graph, book, cut_streams, False)
            if rebind:
                orig_graph = seed.layers[layer]
                before_sig = _cut_layer_key(
                    orig_graph, seed.book, _cut_plans(orig_graph, scenario.stream_plans), False,
                )
            else:
                before_sig = ""
            gkey = (after_sig, before_sig, int(seed.reference[layer]))
        grouped_cuts.setdefault(gkey, []).append((layer, graph, cut_streams))
    dbo_targets = {
        (tile.replica, tile.target_op)
        for tile in applied.tile_bindings if tile.cohort_split == "dbo_2cohort"
    }
    for members in grouped_cuts.values():
        _check_budget(budget, deadline)
        layer, graph, cut_streams = members[0]
        mult = len(members)
        layer_overlap = any(len(plan.lanes) > 1 for plan in cut_streams) or (
            bool(dbo_targets) and any(
                (rep, op.op_id) in dbo_targets for rep, ops in graph.items() for op in ops
            )
        )
        span, row = _replay_cut(handle, seed, graph, book, cut_streams,
                                need_eval, MAX_OVERLAP_TRACE_EVENTS if layer_overlap else 0, deadline)
        reference = seed.reference[layer]
        comparison = None
        if rebind:
            original = seed.layers[layer]
            reference, comparison = _replay_cut(handle, seed, original, seed.book,
                _cut_plans(original, scenario.stream_plans), True, 0, deadline)
            assert comparison is not None
            comparisons.append(comparison)
        archetype_ns += (span - reference) * mult
        if row is not None:
            rows.append(row)
            if overlap and mult > 1:
                for other_layer, other_graph, _ in members[1:]:
                    rows.append(_remap_cut_evaluation(row, graph, other_graph))
                    if comparison is not None:
                        comparisons.append(_remap_cut_evaluation(comparison, seed.layers[layer], seed.layers[other_layer]))
    return (max(0, baseline_ns + archetype_ns - seed.total_ns), archetype_ns,
            _merge_replay_evaluations(rows) or baseline, _merge_replay_evaluations(comparisons) or baseline,
            (graphs, book, seed.book, handle.evaluation_context, deadline), summaries,
            unbound_ops, binding_states)

def evaluate_rewrites(
    scenario: ScenarioHandle,
    candidates: Sequence[RewritePlan],
    *,
    budget: EvalBudget = _DEFAULT_BUDGET,
    allow_unbound_formula: bool | None = None,
) -> BatchEvaluation:
    started = monotonic()
    deadline = _deadline(budget, scenario._replay)
    coverage = _coverage(scenario)
    use_formula = scenario.allow_unbound_formula if allow_unbound_formula is None else bool(allow_unbound_formula)
    results = []
    for plan in islice(candidates, budget.max_candidates):
        digest = ""
        cache_key = None
        result = None
        try:
            digest = plan_sha256(plan)
            cache_key = (digest, use_formula)
            _check_budget(budget, deadline)
            with scenario._cache_lock:
                hit = scenario._candidates.get(cache_key)
                if hit is not None:
                    scenario._candidates.move_to_end(cache_key)
            if hit is not None:
                _check_budget(budget, deadline)
                results.append(hit)
                continue
            seed = _baseline(scenario, plan)
            resolved, work = _screen_scenario(seed, plan)
            applied = apply_plan(plan, resolved)
            wall, archetype_wall, evidence, comparison, service_replay, summaries, unbound_ops, b_states = _estimate(
                scenario, seed, resolved, applied, budget, deadline, allow_unbound_formula=use_formula,
            )
            verification = verify_plan(resolved, applied, step_eval=evidence, wall_ns=wall,
                scope="archetype", baseline_eval=comparison, baseline_work=work, service_replay=service_replay,
                region_summaries=summaries, catalog_memo=scenario._catalog_memo)
            _check_budget(budget, deadline)
            failure = next((gate.reason for gate in verification.gates if not gate.passed), "")
            coverage = len(seed.reference) / len(seed.layers) if seed.layers else 1.0
            result = CandidateEvaluation(
                digest, "gate_failed" if failure else "ok", "archetype",
                wall, archetype_wall, coverage, verification, failure,
                has_unbound_formula_ops=bool(unbound_ops),
                unbound_formula_ops=unbound_ops,
                binding_states=b_states,
            )
        except TimeoutError as error:
            result = CandidateEvaluation(digest, "cancelled", "archetype", None, None, coverage, None, str(error))
        except (ValueError, TypeError) as error:
            failure = str(error)
        if result is None:
            result = CandidateEvaluation(digest, "invalid", "archetype", None, None, coverage, None, failure)
        if cache_key is not None and result.status != "cancelled":
            with scenario._cache_lock:
                _memo_put(scenario._candidates, cache_key, result)
        results.append(result)
    return BatchEvaluation(scenario.scenario_digest, "archetype", tuple(results), (monotonic() - started) * 1000)

def _validate_primitive_table(value: Hashable) -> None:
    if not isinstance(value, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(value).__name__}")


def _resolve_finalize_primitive_table(scenario: ScenarioHandle, primitive_table: PrimitiveTable | Literal[False] | None) -> PrimitiveTable | None:
    bound_pt = scenario.evaluation_context.bindings.primitive_table
    if primitive_table is False:
        if bound_pt is not None:
            raise ModelingError("finalize_plan_primitive_table_conflict:cannot_unbind_bound_context")
        return None
    if primitive_table is None:
        return bound_pt
    _validate_primitive_table(primitive_table)
    if bound_pt is None or _plan_digest_token(primitive_table) != _plan_digest_token(bound_pt):
        raise ModelingError(
            f"finalize_plan_primitive_table_conflict:"
            f"{_plan_digest_token(primitive_table)}!={_plan_digest_token(bound_pt)}"
        )
    return primitive_table


def compile_applied_origin(
    original: PhysicalKernelPlan, resolved: ResolvedScenario, applied: AppliedPlan, *,
    compile_bound: Callable[[_PreparedGraph], PhysicalKernelPlan],
    expand_calls: Callable[[tuple[OpSpec, ...]], tuple[OpSpec, ...]],
    bind_residual_norm: _BindResidualNorm,
) -> tuple[PhysicalKernelPlan, tuple[FusedPipelineDescriptor, ...]]:
    """Bind the applied executable once, preserving the original semantic and workload identity."""
    from mindie_agent.sim.catalog.subgraph_obligations import (
        project_frozen_subgraph_demand,
        project_subgraph_demand,
    )
    from mindie_agent.sim.ir.bindings import canonical_sha256

    original.validate_executable_abis()
    if not applied.plan.edits:
        return original, ()
    if applied.prefetch_leases or applied.tile_bindings or applied.collective_rewrites or applied.template_bindings:
        raise ModelingError("target_typed_lowering_recipe_unavailable")
    if applied.streams != resolved.stream_plans:
        raise ModelingError("target_typed_lowering_stream_grants_unavailable")
    prepared = _atomic_step(resolved)
    if not isinstance(prepared, CanonicalOriginSpine.PreparedStep):
        raise ModelingError("rewrite_applied_origin_prepared_step_required")
    source_graph = prepared.graph
    executable, region_aliases = _native_applied_executable(source_graph.executable, applied, bind_residual_norm)
    views = source_graph.request_views

    def lower_calls(entry: RankOps) -> RankOps:
        ops = expand_calls(_materialize_control_deps(entry.ops))
        if original.capture_segments:
            ops = CanonicalOriginSpine.bind_capture_regions(ops, views[entry.replica], prepared.case.runtime)
        return replace(entry, ops=ops)

    rewritten = replace(
        source_graph,
        executable=tuple(lower_calls(entry) for entry in executable),
    )
    applied_plan = compile_bound(rewritten)
    kernels_by_rank, pipelines = _applied_origin_lineage(applied_plan, applied, region_aliases)
    kernels_by_rank, capture = CanonicalOriginSpine.project_capture_regions(kernels_by_rank, rewritten.executable)
    buffers = {buffer.buffer_id: buffer for buffer in (*original.persistent_buffers, *applied_plan.persistent_buffers)}
    demand = project_subgraph_demand(applied_plan.subgraph_demand, applied_plan.kernels_by_rank, kernels_by_rank)
    frozen = project_frozen_subgraph_demand(original.pre_contraction_demand, original.kernels_by_rank, kernels_by_rank)
    envelope = replace(
        applied_plan.execution_envelope.value,
        subgraph_demand_sha256=demand.value.ledger_sha256 if demand.present else "",
        pre_contraction_demand_sha256=frozen.value.ledger_sha256 if frozen.present else "",
    )
    plan = replace(
        original, kernels_by_rank=kernels_by_rank, semantic_regions=applied_plan.semantic_regions,
        subgraph_demand=demand, pre_contraction_demand=frozen,
        structural_aliases=applied_plan.structural_aliases,
        persistent_buffers=tuple(buffers.values()), capture_segments=capture,
        execution_envelope=Slot.of(envelope),
        rewrite_plan_digest=applied.plan_sha256,
        memory_bindings_sha256=canonical_sha256((original.memory_bindings_sha256, tuple(buffers.values()))),
    )
    return CanonicalOriginSpine.bind_capture_replay(plan, prepared.case, rewritten.executable), pipelines


def _native_applied_executable(
    source: tuple[RankOps, ...], applied: AppliedPlan, bind_residual_norm: _BindResidualNorm,
) -> tuple[tuple[RankOps, ...], dict[tuple[int, str], str]]:
    """Relower an exact native residual/norm contraction with its true output ports."""
    absorbed = applied.absorbed_by_region()
    if not absorbed:
        return applied.executable, {}
    operations = [edit.operation for edit in applied.plan.edits]
    if any(not isinstance(operation, FuseRegion) for operation in operations):
        raise ModelingError("target_typed_fusion_composition_unavailable")
    if any(
        tuple(boundary.abi_id for boundary in operation.kernel_boundaries) != ("add_rmsnorm",)
        for operation in operations if isinstance(operation, FuseRegion)
    ):
        raise ModelingError("target_typed_fusion_binding_unavailable")
    source_by_replica = {entry.replica: entry.ops for entry in source}
    aliases = {}
    executable = []
    for entry in applied.executable:
        groups = {op.op_id: absorbed[op.op_id] for op in entry.ops if op.op_id in absorbed}
        anchors = {members[-1] for members in groups.values()}
        native, bindings = bind_residual_norm(source_by_replica[entry.replica], anchors)
        outputs = {op.op_id: op for op in native}
        for replacement, members in groups.items():
            anchor = outputs.get(members[-1])
            if anchor is None or anchor.family != "add_rmsnorm":
                raise ModelingError(f"target_typed_fusion_ports_unverified:{replacement}")
            if bindings[anchor.op_id] != frozenset(members):
                raise ModelingError(f"target_typed_fusion_lineage_mismatch:{replacement}")
            aliases[entry.replica, anchor.op_id] = replacement
        executable.append(replace(entry, ops=tuple(native)))
    return tuple(executable), aliases


def _applied_origin_lineage(
    plan: PhysicalKernelPlan, applied: AppliedPlan, region_aliases: Mapping[tuple[int, str], str],
) -> tuple[_RankKernels, tuple[FusedPipelineDescriptor, ...]]:
    absorbed_ids = applied.absorbed_by_region()
    pipelines = []
    ranks = []
    covered = set()
    for rank, kernels in plan.kernels_by_rank:
        bound = []
        for kernel in kernels:
            replica, stage, die, op_id = kernel.occurrence_key
            replacement = region_aliases.get((replica, op_id), op_id)
            source_ids = _ordered_unique(
                atom for source in (*kernel.source_logical_ids, replacement)
                for atom in absorbed_ids.get(source, (source,))
            )
            if replacement in absorbed_ids:
                covered.add(replacement)
                absorbed = absorbed_ids[replacement]
                pipelines.append(FusedPipelineDescriptor(
                    owner=OpOccurrence(replica, stage, EMPTY_SLOT if die is None else Slot.of(die), op_id),
                    family=kernel.family,
                    implementation=kernel.abi_binding.implementation_id,
                    member_op_ids=(op_id,),
                    absorbed_source_op_ids=absorbed,
                    phases=(), sources=(),
                    member_occurrences=tuple(OpOccurrence(replica, stage, EMPTY_SLOT if die is None else Slot.of(die), source) for source in absorbed),
                ))
            bound.append(replace(kernel, source_logical_ids=source_ids))
        ranks.append((rank, tuple(bound)))
    if absorbed_ids.keys() - covered:
        raise ModelingError("target_typed_lowering_missing_replacement")
    return tuple(ranks), tuple(pipelines)


def _evaluate_origin_rewrite(
    resolved: ResolvedScenario, applied: AppliedPlan, tier: Tier,
    table: PrimitiveTable | None, replay: ReplayOptions, deadline: float | None,
) -> OriginStepEvaluation:
    if replay.isolated:
        raise ModelingError("canonical_step_isolated_replay_unavailable")
    prepared = _atomic_step(resolved)
    case = resolved.case
    spine = CanonicalOriginSpine(case, primitive_table=Slot.of(table) if table is not None else EMPTY_SLOT,
                                 resource_fusion=tier != "unmerge")
    token = ACTIVE_DEADLINE_MONO.set(Slot.of(deadline) if deadline is not None else EMPTY_SLOT)
    try:
        CanonicalOriginSpine.check_active_deadline()
        invocation = spine.resolve_invocation(resolved.step)
        compiled = spine.compile_invocation(invocation.program, invocation)
        original = compiled.physical_plan
        source = compiled.executable

        def compile_bound(graph: _PreparedGraph) -> PhysicalKernelPlan:
            nonlocal source
            source = graph.executable
            return spine.compile_rewrite_variant(invocation, graph, prepared.case, original, spine.primitive_table)

        def expand(ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
            return spine.expand_source_calls(ops, prepared.case.runtime.kernels)

        physical, pipelines = compile_applied_origin(
            original, resolved, applied, compile_bound=compile_bound,
            expand_calls=expand, bind_residual_norm=partial(spine.bind_rewrite_residual_norm, prepared.case),
        )
        receipt = spine.evaluate(physical, resolved.step.scope)
        spine.check_active_deadline()
        return spine.project_origin_step(
            prepared.case, resolved.step, invocation.environment, physical, receipt,
            executable=source, primitive_table=table, scenario_digest=resolved.scenario_sha256,
            tier="should_achieve" if applied.plan.edits else tier,
            rewrite_digest=applied.plan_sha256 if applied.plan.edits else "",
            pipelines=pipelines,
        )
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)


def finalize_plan(
    scenario: ScenarioHandle,
    plan: RewritePlan,
    *,
    budget: EvalBudget = _DEFAULT_BUDGET,
    dual_certificate: DualBoundCertificate | None = None,
    dual_program: ResourceChoiceProgram | None = None,
    event_dag: EventDagSpec | None = None,
    primitive_table: PrimitiveTable | Literal[False] | None = None,
    rate_mode: str | None = None,
    allow_unbound_formula: bool | None = None,
) -> FullPlanEvaluation:
    started = monotonic()
    deadline = _deadline(budget, scenario._replay)
    _check_budget(budget, deadline)
    use_formula = scenario.allow_unbound_formula if allow_unbound_formula is None else bool(allow_unbound_formula)
    eff_pt = _resolve_finalize_primitive_table(scenario, primitive_table)
    eff_rate_mode = rate_mode if rate_mode is not None else (
        "certified_upper_capacity" if eff_pt is not None else "engine_ceiling"
    )
    can_memo = dual_certificate is None and dual_program is None and event_dag is None
    fin_key = (
        (plan_sha256(plan), use_formula, str(eff_rate_mode), _plan_digest_token(eff_pt))
        if can_memo else None
    )
    if fin_key is not None:
        with scenario._cache_lock:
            cached_eval = scenario._finalized.get(fin_key)
            if cached_eval is not None:
                scenario._finalized.move_to_end(fin_key)
        if cached_eval is not None:
            _check_budget(budget, deadline)
            return cached_eval
    seed = _baseline(scenario, plan)
    resolved, baseline = seed.scenario, seed.evaluation
    applied = apply_plan(plan, resolved)
    _, _, summaries, _, unbound_ops, b_states = _bind_replay(
        resolved, applied, seed.book, scenario, allow_unbound_formula=use_formula,
    )
    step = baseline if not plan.edits else _evaluate_origin_rewrite(
        resolved, applied, baseline.tier,
        resolved.primitive_table if isinstance(resolved.primitive_table, PrimitiveTable) else None,
        scenario._replay, deadline,
    )
    wall = step.evaluated_origin.summary.step_span_ns
    if dual_certificate is None and dual_program is None and event_dag is None:
        cacheable = not applied.plan.edits and not summaries
        cert_key = (resolved.base_graph_sha256, eff_rate_mode, _plan_digest_token(eff_pt))
        cached = scenario._certificate.get(cert_key) if cacheable else None
        if cached is None:
            if summaries:
                _verify_region_summary_bindings(
                    resolved, applied, summaries, require_catalog=True, catalog_memo=scenario._catalog_memo,
                )
            dual_program, event_dag, _ = build_dual_inputs_from_scenario(
                resolved,
                applied=applied,
                region_summaries=summaries,
                primitive_table=eff_pt,
                rate_mode=eff_rate_mode,
                verify_summaries=not summaries,
            )
            dual_certificate, _ = solve_dual_lower_bound(
                dual_program, event_dag, plan_sha256=step.physical_plan.physical_plan_sha256,
            )
            if cacheable:
                with scenario._cache_lock:
                    scenario._certificate[cert_key] = (
                        dual_program, event_dag, dual_certificate,
                    )
        else:
            dual_program, event_dag, dual_certificate = cached
    _check_budget(budget, deadline)
    verification = verify_plan(
        resolved, applied, step_eval=step, wall_ns=wall, scope="archetype",
        baseline_eval=baseline, baseline_work=seed.work, region_summaries=summaries,
        catalog_memo=scenario._catalog_memo,
    )
    lower_bound = None
    try:
        verify_applied_origin_timing(step)
        verify_occurrence_transport_bounds(step)
        if summaries and not verification.gates[-1].passed:
            raise ModelingError("LEAN_CERTIFICATE_INVALID:certificate_unbound_to_scenario")
        lower_bound = _bound(
            resolved, applied, summaries, eff_pt, eff_rate_mode, dual_certificate, dual_program,
            event_dag, wall, scenario.full_u_ns, scenario.full_m_ns, None, None,
            catalog_memo=scenario._catalog_memo,
        )
        bound_gate = GateReceipt("lean_bound_and_monotonicity", True)
    except SoundnessInversionError:
        raise
    except ModelingError as error:
        reason, _, detail = str(error).partition(":")
        bound_gate = GateReceipt("lean_bound_and_monotonicity", False, reason, detail)
    regression = None
    if scenario.full_m_ns > scenario.full_u_ns + SHIPPING_REGRESSION_TOLERANCE_NS:
        regression = ShippingRegression(
            scenario.full_m_ns - scenario.full_u_ns,
            baseline_u_ns=scenario.full_u_ns, baseline_m_ns=scenario.full_m_ns,
        )
    verification = replace(
        verification, scope="full", gates=(*verification.gates, bound_gate),
        l_star_ns=lower_bound, shipping_regression=regression,
    )
    result = FullPlanEvaluation(
        scenario.scenario_digest, applied.plan_sha256, "full", step, wall,
        verification, applied, (monotonic() - started) * 1000, tuple(summary.snapshot() for summary in summaries),
        has_unbound_formula_ops=bool(unbound_ops),
        unbound_formula_ops=unbound_ops,
        binding_states=b_states,
    )
    if fin_key is not None:
        with scenario._cache_lock:
            _memo_put(scenario._finalized, fin_key, result)
    return result

__all__ = (
    "ScenarioRequest", "EvalBudget", "StepArchetype", "ScenarioHandle", "BottleneckOp", "ScenarioDossier",
    "OpBindingState",
    "CandidateEvaluation", "BatchEvaluation", "FullPlanEvaluation", "OracleCache",
    "intern_step_archetypes", "prepare_scenario", "evaluate_rewrites", "finalize_plan",
    "primitive_table_digest_token",
)
