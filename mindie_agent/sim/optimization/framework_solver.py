# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Constructive framework optimization over immutable rewrite plans.

[Role] Explore fixed-placement rewrite compositions and rank their realized
  goodput, tail risk, latency, and HBM headroom. Attribute ABI support after discovery.
[Invariants] Full-occurrence verification gates every candidate. Retain a
  non-regressing latency witness alongside the distributional incumbent.
[Timeouts & Locks] The solve-wide controller charges realized replays and
  propagates its deadline into the rewrite oracle.
[Side-Effect Policy] Read-only scenario and plan handling through the rewrite oracle.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from gc import collect
from itertools import islice, pairwise, zip_longest
from math import gcd, isfinite
from pathlib import Path
from threading import Lock
from time import monotonic
from types import EllipsisType, MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeVar

from mindie_agent.core import platform
from mindie_agent.core.dfx_progress import _current_rss_mb
from mindie_agent.core.observability import record_degraded
from mindie_agent.sim.catalog.subgraph_obligations import (
    project_frozen_subgraph_demand,
    project_subgraph_demand,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    OccurrenceKey,
    PortName,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.ceiling_ir import CandidateScore, PlanOptimizerCallback
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    MemoryFootprintDelta,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    OutputAddressRunBinding,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    SealedRegionProgram,
    executable_port_bindings,
)
from mindie_agent.sim.ir.sla_ramp import SolveBudgetController, SolveCoverageReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Metric, Slot
from mindie_agent.sim.ir.workload_distribution import ProductionViabilityKind, WorkloadMode
from mindie_agent.sim.prediction.runtime.engine import (
    ACTIVE_DEADLINE_MONO,
    check_active_deadline,
)
from mindie_agent.sim.rewrite.apply import ResolvedScenario
from mindie_agent.sim.schema.common import ModelingError, SimulationDeadlineExceeded
from mindie_agent.sim.schema.compute_peak_aliases import matrix_peak
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import WireEncoder, plain_json_object, project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import (
    MAIN_STREAM,
    StreamCoreBudget,
    StreamEvent,
    StreamLane,
    StreamPlan,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineDescriptor,
    OpOccurrence,
    OriginStepEvaluation,
    OriginStepRow,
    RankOps,
    ReplayOptions,
    StepEvaluation,
    WorkUnit,
)
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.fuse_region import (
    ResidentRegion,
    ResidentTransfer,
    compile_private_l2_edge,
    compile_resident_region,
)
from mindie_agent.sim.workload.viability import evaluate_feature_production_viability

from .abi_attribution import StageTransitionProvenance, _op_ids_from_edit, tag_discovered_fusions
from .dual_bound import (
    NS_PER_MS,
    DualSubgradientReport,
    EventDagSpec,
    OptimalityCertificate,
    ResourceChoiceProgram,
    _atomic_ops,
    _op_contract_key,
    _unique_ops,
)
from .fusion_witness import (
    GraphAlias,
    WitnessCandidate,
    _bind_witness_operation,
    _candidate_operation_op_ids,
    _resolve_witness_memory_context,
    _WitnessCompileMemo,
    _WitnessMemoryCache,
    append_witness_operations,
    generate_forward_witness_candidates,
    materialize_candidate_workspace_grants,
    recompute_witness_memory_receipt,
)

bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
lower_stream_edges = CanonicalOriginSpine.lower_stream_edges
proportional_coupled_placement = CanonicalOriginSpine.proportional_coupled_placement

if TYPE_CHECKING:
    from mindie_agent.sim.rewrite.oracle import (
        CandidateEvaluation,
        FullPlanEvaluation,
        ScenarioDossier,
        ScenarioHandle,
    )
    from mindie_agent.sim.rewrite.schema import OpRef, RewriteOp, RewritePlan, StreamSchedule
    from mindie_agent.sim.rewrite.verify import VerificationReceipt
    from mindie_agent.sim.schema.stack import StackTrack

_T = TypeVar("_T")

DEFAULT_MAX_TRIALS = 24
ORACLE_BATCH_SIZE = 8
REQUIRED_GATE_COUNT = 5
_US_PER_SECOND = 1_000_000.0
_MIN_STREAM_OVERLAP_SERVICE_US = 2.0
_MAX_DIFF_WINNING_OPS = 4
DEFAULT_BEAM_WIDTH = 8
DEFAULT_BEAM_DEPTH = 3
DEFAULT_BRANCH_WIDTH = 8
DEFAULT_SOLVE_DEADLINE_MS = 30_000
COMPARISON_STARTED_MONO: ContextVar[float | None] = ContextVar("mindie_sim_comparison_started_mono", default=None)
_BYTES_PER_MIB = 1024**2
_BYTES_PER_GIB = 1024**3
_HOST_RESERVE_MIN_BYTES = int(2.5 * _BYTES_PER_GIB)
_HOST_RESERVE_MAX_BYTES = 8 * _BYTES_PER_GIB
_HOST_RESERVE_FRACTION = 0.15
_MAX_PHYSICAL_CGROUP_BYTES = 1 << 60
_MEMORY_CGROUPS = (
    (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
    (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
)
_TAIL_RISK_WEIGHT = 0.20
_VIABILITY_RANK: Mapping[ProductionViabilityKind, int] = MappingProxyType({
    "production_ready": 0,
    "conditional_variable_length": 1,
    "fixed_length_benchmark_only": 2,
})
__all__ = (
    "BeamReplayBinding", "CandidateRejectionCount", "CandidateSearchStats", "CoreLatticePoint",
    "EditImpact", "FrameworkSolveResult",
    "FrameworkSolveBudget", "SolveBudgetController", "SolveBudgetExhausted", "SolveCoverageReceipt",
    "generate_gcd_core_lattice", "inner_beam_key", "solve_framework",
)


@dataclass(frozen=True, slots=True)
class CandidateRejectionCount:
    reason: str
    count: int


@dataclass(frozen=True, slots=True)
class CandidateSearchStats:
    """Explicit disclosure of constructive search funnel counts and rejections."""

    eligible_sites: int = 0
    generated_candidates: int = 0
    rejected_candidates: int = 0
    replayed_candidates: int = 0
    rejection_reasons: tuple[CandidateRejectionCount, ...] = ()

    def merge(self, other: CandidateSearchStats) -> CandidateSearchStats:
        reasons = Counter({entry.reason: entry.count for entry in self.rejection_reasons})
        reasons.update({entry.reason: entry.count for entry in other.rejection_reasons})
        return CandidateSearchStats(
            eligible_sites=self.eligible_sites + other.eligible_sites,
            generated_candidates=self.generated_candidates + other.generated_candidates,
            rejected_candidates=self.rejected_candidates + other.rejected_candidates,
            replayed_candidates=self.replayed_candidates + other.replayed_candidates,
            rejection_reasons=tuple(CandidateRejectionCount(reason, count) for reason, count in sorted(reasons.items())),
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "eligible_sites": encode(self.eligible_sites),
            "generated_candidates": encode(self.generated_candidates),
            "rejected_candidates": encode(self.rejected_candidates),
            "replayed_candidates": encode(self.replayed_candidates),
            "rejection_reasons": encode(tuple((entry.reason, entry.count) for entry in self.rejection_reasons)),
        }


@dataclass(frozen=True, slots=True)
class CoreLatticePoint:
    lanes: tuple[StreamLane, ...]
    isolation: Literal["disjoint", "shared_cap"]
    gcd_step: tuple[int, int]


@dataclass(frozen=True, slots=True)
class EditImpact:
    edit_id: str
    impact_ns: int

    def __iter__(self) -> Iterator[str | int]:
        # The ladder unpacks impacts when constructing its waterfall.
        return iter((self.edit_id, self.impact_ns))


@dataclass(frozen=True, slots=True)
class FrameworkSolveResult:
    """Ranked incumbent, non-regressing upper bound, and search coverage."""

    best_plan: RewritePlan
    best_eval: FullPlanEvaluation
    best_wall_ns: int
    seed_u_ns: int
    seed_m_ns: int
    stage_history: tuple[tuple[str, int, str], ...]
    loo_impacts: tuple[EditImpact, ...]
    tried_candidates: int
    search_stats: CandidateSearchStats = CandidateSearchStats()
    stage_provenance: tuple[StageTransitionProvenance, ...] = ()
    coverage_receipt: SolveCoverageReceipt | None = None
    upper_bound_plan: RewritePlan | None = None
    upper_bound_eval: FullPlanEvaluation | None = None

    @property
    def error_code(self) -> str | None:
        if self.coverage_receipt is None:
            return None
        if self.coverage_receipt.status != "complete":
            return SolveBudgetExhausted.error_code
        if self.coverage_receipt.unresolved_candidates:
            return "SIM_UNRESOLVED_TAIL"
        return None

    @property
    def exit_code(self) -> int:
        return SolveBudgetExhausted.exit_code if self.error_code is not None else 0

def _wave_points(counts: Sequence[int], total: int, step: int = 1) -> tuple[int, ...]:
    if not total or not step:
        return ()
    widths = tuple(range(step, total + 1, step))
    if not counts:
        return widths
    result = []
    previous = None
    for width in widths:
        waves = tuple((count + width - 1) // width for count in counts)
        if waves != previous or width == total:
            result.append(width)
        previous = waves
    return tuple(result)

def generate_gcd_core_lattice(
    aic_total: int, aiv_total: int, tile_counts: Sequence[int] = (), *,
    include_three_stream: bool = False,
) -> tuple[CoreLatticePoint, ...]:
    if min(aic_total, aiv_total, *tile_counts, 0) < 0:
        raise ValueError("core and tile counts must be nonnegative")
    common = gcd(aic_total, aiv_total)
    step = (aic_total // common, aiv_total // common) if common else (0, 0)
    aic_widths = _wave_points(tile_counts, aic_total)
    aiv_widths = _wave_points(tile_counts, aiv_total)
    main_budgets = [(aic_total, aiv_total), (0, 0)]
    main_budgets.extend((aic, 0) for aic in reversed(aic_widths))
    main_budgets.extend((0, aiv) for aiv in reversed(aiv_widths))
    if all(step):
        main_budgets.extend((aic, aic // step[0] * step[1])
                            for aic in reversed(_wave_points(tile_counts, aic_total, step[0])))
    points: list[CoreLatticePoint] = []
    isolations: tuple[Literal["disjoint", "shared_cap"], ...] = ("disjoint", "shared_cap")
    for isolation in isolations:
        def emit(budgets: Sequence[tuple[str, tuple[int, int]]], isolation: Literal["disjoint", "shared_cap"] = isolation) -> None:
            lanes = tuple(StreamLane(name, StreamCoreBudget(Slot.of(aic), Slot.of(aiv), isolation))
                          for name, (aic, aiv) in budgets)
            points.append(CoreLatticePoint(lanes, isolation, step))

        for aic, aiv in dict.fromkeys(main_budgets, True):
            main = (MAIN_STREAM, (aic, aiv))
            emit((main, ("comm", (0, 0))))
            if not include_three_stream or not aic:
                continue
            max_aic = aic_total - aic if isolation == "disjoint" else aic_total
            max_aiv = aiv_total - aiv if isolation == "disjoint" else aiv_total
            groups = min(max_aic // step[0], max_aiv // step[1]) if all(step) else 0
            aux = [(0, width) for width in reversed(aiv_widths) if width <= max_aiv]
            if max_aiv:
                aux.insert(0, (0, max_aiv))
            aux.extend((k * step[0], k * step[1]) for k in range(groups, 0, -1))
            for sparse in dict.fromkeys(aux, True):
                emit((main, ("csa", sparse), ("comm", (0, 0))))
    return tuple(points)

def _field(
    record: ScenarioDossier | ScenarioHandle | FullPlanEvaluation | StepEvaluation,
    *names: str,
) -> ScenarioHandle | StepEvaluation | RewritePlan | VerificationReceipt | str:
    """Read fields used by the ladder's compatibility entry points."""
    from mindie_agent.sim.rewrite.oracle import FullPlanEvaluation, ScenarioDossier

    for name in names:
        match record:
            case ScenarioDossier():
                if name in {"handle", "scenario"}:
                    return record.handle
                if name in {"mainline_eval", "mainline"}:
                    return record.mainline_eval
                if name in {"unmerge_eval", "unmerge"}:
                    return record.unmerge_eval
                if name == "mainline_plan":
                    return record.mainline_plan
                if name == "unmerge_plan":
                    return record.unmerge_plan
            case FullPlanEvaluation():
                if name in {"evaluation", "step_eval", "step"}:
                    return record.step_eval
                if name in {"verification", "receipt"}:
                    return record.verification
            case _:
                if name in {"scenario_digest", "digest"}:
                    return record.scenario_digest
    raise AttributeError(f"{type(record).__name__} must supply {names[0]}")


def _resolved(dossier: ScenarioDossier) -> ResolvedScenario:
    return dossier.handle.scenario


def _step(evaluation: StepEvaluation | FullPlanEvaluation) -> StepEvaluation:
    return evaluation if isinstance(evaluation, StepEvaluation) else evaluation.step_eval


def _wall(evaluation: StepEvaluation | FullPlanEvaluation | CandidateEvaluation) -> int:
    from mindie_agent.sim.rewrite.oracle import CandidateEvaluation

    if isinstance(evaluation, StepEvaluation):
        return round(evaluation.span_ms * NS_PER_MS)
    if isinstance(evaluation, CandidateEvaluation):
        if evaluation.estimated_wall_ns is None:
            raise AttributeError("candidate evaluation must supply estimated wall time")
        return evaluation.estimated_wall_ns
    return evaluation.wall_ns


def _verification(evaluation: FullPlanEvaluation) -> VerificationReceipt:
    return evaluation.verification


def _accepted(evaluation: FullPlanEvaluation) -> bool:
    receipt = _verification(evaluation)
    return receipt.scope == "full" and len(receipt.gates) == REQUIRED_GATE_COUNT and receipt.passed


def _operation_dependencies(operation: RewriteOp | EllipsisType) -> tuple[str, ...]:
    if isinstance(operation, EllipsisType):
        raise ModelingError("rewrite_edit_operation_required")
    return _bind_witness_operation(operation, None, substitute=False)[1]


def _without_edit(plan: RewritePlan, edit_id: str) -> RewritePlan:
    dependencies = {edit.edit_id: set(edit.after + _operation_dependencies(edit.operation))
                    for edit in plan.edits}
    remove = {edit_id}
    while True:
        dependents = {edit_id for edit_id, after in dependencies.items() if remove & after}
        if dependents <= remove:
            return replace(plan, edits=tuple(edit for edit in plan.edits if edit.edit_id not in remove))
        remove.update(dependents)

def _with_operations(plan: RewritePlan, stage: str, operations: Iterable[RewriteOp]) -> RewritePlan:
    from mindie_agent.sim.rewrite.schema import Edit

    edits = list(plan.edits)
    existing = {edit.edit_id for edit in edits}
    for index, operation in enumerate(operations):
        stem = f"{stage}_{index}"
        edit_id = stem
        suffix = 0
        while edit_id in existing:
            suffix += 1
            edit_id = f"{stem}_{suffix}"
        edits.append(Edit(edit_id=edit_id, after=_operation_dependencies(operation),
                          operation=operation))
        existing.add(edit_id)
    return replace(plan, edits=tuple(edits))

class _TrialSearch:
    def __init__(
        self, dossier: ScenarioDossier, max_trials: int, *,
        dual_program: ResourceChoiceProgram | None = None, event_dag: EventDagSpec | None = None,
        dual_certificate: OptimalityCertificate | None = None, deadline_mono: float | None = None,
    ) -> None:
        from mindie_agent.sim.rewrite.oracle import EvalBudget

        self.handle = dossier.handle
        budget = EvalBudget()
        self.budget = replace(budget, deadline_mono=_evaluation_deadline(budget.deadline_mono, deadline_mono))
        self.dual_program = dual_program
        self.event_dag = event_dag
        self.dual_certificate = dual_certificate
        self._incumbent: tuple[RewritePlan, FullPlanEvaluation] | None = None
        self.remaining = max(0, max_trials)
        self.tried = 0
        self.eligible_sites = 0
        self.generated = 0
        self.rejected = 0
        self.replayed = 0
        self.rejection_reasons: Counter[str] = Counter()
        self.history: list[tuple[str, int, str]] = []
        self.provenance: list[StageTransitionProvenance] = []
        self.seen: set[str] = set()
        self.frontier: dict[str, tuple[RewritePlan, FullPlanEvaluation]] = {}

    def stats(self) -> CandidateSearchStats:
        return CandidateSearchStats(
            eligible_sites=self.eligible_sites,
            generated_candidates=self.generated,
            rejected_candidates=self.rejected,
            replayed_candidates=self.replayed,
            rejection_reasons=tuple(
                CandidateRejectionCount(reason, count) for reason, count in sorted(self.rejection_reasons.items())
            ),
        )

    def note_eligible(self, count: int) -> None:
        self.eligible_sites += max(0, int(count))

    def expired(self) -> bool:
        deadline = self.budget.deadline_mono
        return deadline is not None and monotonic() >= deadline

    @property
    def best_plan(self) -> RewritePlan:
        if self._incumbent is None:
            raise ModelingError("framework_incumbent_required")
        return self._incumbent[0]

    @property
    def best_eval(self) -> FullPlanEvaluation:
        if self._incumbent is None:
            raise ModelingError("framework_incumbent_required")
        return self._incumbent[1]

    def finalize(self, plan: RewritePlan) -> FullPlanEvaluation:
        from mindie_agent.sim.rewrite.oracle import finalize_plan
        if self._incumbent is not None and self._incumbent[0] == plan:
            return self._incumbent[1]
        same_base = plan.base_graph_sha256 == self.handle.scenario.base_graph_sha256
        try:
            return finalize_plan(
                self.handle, plan, budget=self.budget,
                dual_program=self.dual_program if same_base else None,
                event_dag=self.event_dag if same_base else None,
                dual_certificate=self.dual_certificate if same_base else None,
            )
        finally:
            # The search owns its frontier. The oracle memo must not keep a
            # second copy of every full replay alive after frontier selection.
            with self.handle._cache_lock:
                self.handle._finalized.clear()
            _reclaim_evaluation_memory()

    def seed(self, plan: RewritePlan, evaluation: FullPlanEvaluation) -> None:
        from mindie_agent.sim.rewrite.schema import plan_sha256

        self._incumbent = plan, evaluation
        self.seen.add(plan_sha256(plan))
        self.frontier[plan.base_graph_sha256] = (plan, evaluation)

    def try_finalize(self, plan: RewritePlan) -> FullPlanEvaluation | None:
        from mindie_agent.sim.rewrite.verify import SoundnessInversionError

        try:
            return self.finalize(plan)
        except SoundnessInversionError:
            raise
        except TimeoutError as exc:
            if not self.expired():
                raise
            record_degraded("SIM_REWRITE_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                            fallback_used="retained_parent")
            self.rejection_reasons["rewrite_oracle_deadline"] += 1
            return None
        except ModelingError as exc:
            self.rejection_reasons[str(exc).partition(":")[0] or "modeling_error"] += 1
            return None

    def compare(self, plans: Iterable[RewritePlan], limit: int) -> None:
        from mindie_agent.sim.rewrite.oracle import evaluate_rewrites
        from mindie_agent.sim.rewrite.schema import StreamSchedule, plan_sha256

        def unique() -> Iterator[RewritePlan]:
            for plan in plans:
                digest = plan_sha256(plan)
                if digest not in self.seen:
                    self.seen.add(digest)
                    self.generated += 1
                    yield plan

        pending = unique()
        while limit > 0 and self.remaining > 0 and not self.expired():
            batch = tuple(islice(pending, min(limit, self.remaining, self.budget.max_candidates, ORACLE_BATCH_SIZE)))
            if not batch:
                return
            limit -= len(batch)
            self.remaining -= len(batch)
            self.tried += len(batch)
            evaluations: list[CandidateEvaluation] = []
            try:
                for plan in batch:
                    screened = evaluate_rewrites(self.handle, (plan,), budget=self.budget)
                    evaluations.extend(screened.results)
                    with self.handle._cache_lock:
                        self.handle._layer_cache.clear()
            finally:
                _reclaim_evaluation_memory()
            if len(evaluations) != len(batch):
                raise ValueError("oracle did not return one result per candidate")
            ranked = []
            for plan, estimate in zip(batch, evaluations, strict=True):
                if not estimate.accepted:
                    self.rejected += 1
                    reason = estimate.reason or estimate.status
                    self.rejection_reasons[reason.partition(":")[0] or "rejected"] += 1
                    continue
                estimated_wall = estimate.estimated_wall_ns
                if estimated_wall is None:
                    self.rejected += 1
                    self.rejection_reasons["missing_wall_estimate"] += 1
                    continue
                ranked.append((estimated_wall, plan_sha256(plan), plan))
            for estimated_wall, _, plan in sorted(ranked):
                if self.expired():
                    return
                base_entry = self.frontier.get(plan.base_graph_sha256)
                base_wall = _wall(base_entry[1]) if base_entry is not None else _wall(self.best_eval)
                if (
                    plan.edits
                    and isinstance(plan.edits[-1].operation, StreamSchedule)
                    and estimated_wall >= base_wall
                ):
                    self.rejected += 1
                    self.rejection_reasons["stream_screen_non_improving"] += 1
                    continue
                self.replayed += 1
                result = self.try_finalize(plan)
                if result is not None and _accepted(result):
                    key = plan.base_graph_sha256
                    previous = self.frontier.get(key)
                    if previous is None or _wall(result) < _wall(previous[1]):
                        self.frontier[key] = (plan, result)
                    if _wall(result) < _wall(self.best_eval):
                        self.seed(plan, result)
                else:
                    if result is not None:
                        self.rejection_reasons["finalize_gate_failed"] += 1
                    else:
                        self.rejection_reasons["finalize_error"] += 1
                del result

    def _build_transition_provenance(
        self,
        stage_id: str,
        *,
        before_ns: int,
        before_plan: RewritePlan,
        before_eval: FullPlanEvaluation | StepEvaluation,
        after_ns: int,
        after_plan: RewritePlan,
        after_eval: FullPlanEvaluation,
        explicit_kind: str = "",
    ) -> StageTransitionProvenance:
        from mindie_agent.sim.rewrite.schema import FuseRegion, SelectTemplate, plan_sha256

        before_digest = plan_sha256(before_plan)
        after_digest = plan_sha256(after_plan)
        before_pairs = {(e.edit_id, e.operation) for e in before_plan.edits}
        added_edits = tuple(e for e in after_plan.edits if (e.edit_id, e.operation) not in before_pairs)
        winning_abi_id = ""
        for edit in added_edits:
            if isinstance(edit.operation, FuseRegion) and edit.operation.kernel_boundaries:
                winning_abi_id = edit.operation.kernel_boundaries[0].abi_id
                break
            if isinstance(edit.operation, SelectTemplate):
                winning_abi_id = edit.operation.template_id
                break
        op_ids = tuple(dict.fromkeys((oid for edit in added_edits for oid in _op_ids_from_edit(edit)), True))
        kind = explicit_kind
        if not kind:
            if added_edits:
                kind = "witness_edits"
            elif before_plan.base_graph_sha256 != after_plan.base_graph_sha256:
                kind = "unmerge_rebase"
            elif before_ns > after_ns:
                kind = "plan_prune"
        if not op_ids and before_ns > after_ns:
            op_ids = _diff_winning_ops(before_eval, after_eval)
        return StageTransitionProvenance(
            stage_id=stage_id,
            before_ns=before_ns,
            after_ns=after_ns,
            before_plan_sha256=before_digest,
            after_plan_sha256=after_digest,
            transition_kind=kind,
            winning_edits=added_edits,
            winning_op_ids=op_ids,
            winning_occurrence=op_ids[0] if op_ids else "",
            winning_abi_id=winning_abi_id,
        )

    def record_seed_transition(
        self, stage_id: str, *, before_ns: int, before_plan: RewritePlan,
        before_eval: FullPlanEvaluation | StepEvaluation, transition_kind: str,
    ) -> None:
        from mindie_agent.sim.rewrite.schema import plan_sha256

        after_ns = _wall(self.best_eval)
        self.history.append((stage_id, after_ns, plan_sha256(self.best_plan)))
        self.provenance.append(
            self._build_transition_provenance(
                stage_id,
                before_ns=before_ns,
                before_plan=before_plan,
                before_eval=before_eval,
                after_ns=after_ns,
                after_plan=self.best_plan,
                after_eval=self.best_eval,
                explicit_kind=transition_kind,
            )
        )

    def stage(self, stage_id: str, plans: Iterable[RewritePlan], limit: int) -> None:
        from mindie_agent.sim.rewrite.schema import plan_sha256

        before_plan, before_eval, before_ns = self.best_plan, self.best_eval, _wall(self.best_eval)
        self.compare(plans, limit)
        after_ns = _wall(self.best_eval)
        self.history.append((stage_id, after_ns, plan_sha256(self.best_plan)))
        self.provenance.append(
            self._build_transition_provenance(
                stage_id,
                before_ns=before_ns,
                before_plan=before_plan,
                before_eval=before_eval,
                after_ns=after_ns,
                after_plan=self.best_plan,
                after_eval=self.best_eval,
            )
        )

    def loo(self, plan: RewritePlan, wall_ns: int, limit: int, *, consider: bool = False) -> tuple[tuple[str, int], ...]:
        impacts = []
        for edit in islice(plan.edits, min(limit, self.remaining)):
            if self.expired():
                break
            reduced = _without_edit(plan, edit.edit_id)
            self.remaining -= 1
            self.tried += 1
            result = self.try_finalize(reduced)
            if result is not None and _accepted(result):
                impacts.append((edit.edit_id, _wall(result) - wall_ns))
                if consider and _wall(result) < _wall(self.best_eval):
                    self.seed(reduced, result)
            del result
        return tuple(impacts)

def _seed_plans(dossier: ScenarioDossier) -> tuple[RewritePlan, RewritePlan]:
    return dossier.unmerge_plan, dossier.mainline_plan


def _search_bases(dossier: ScenarioDossier, search: _TrialSearch) -> Iterator[tuple[RewritePlan, ResolvedScenario]]:
    from mindie_agent.sim.rewrite.oracle import _baseline

    seen: set[RewritePlan] = set()
    for seed in (search.best_plan, *_seed_plans(dossier)):
        entry = search.frontier.get(seed.base_graph_sha256)
        plan = seed if entry is None else entry[0]
        if plan not in seen:
            seen.add(plan)
            yield plan, _baseline(search.handle, plan).scenario


def _interleave(proposals: Iterable[Iterable[_T]]) -> Iterator[_T]:
    return (plan for wave in zip_longest(*proposals) for plan in wave if plan is not None)


def _diff_winning_ops(
    before_eval: FullPlanEvaluation | StepEvaluation, after_eval: FullPlanEvaluation,
) -> tuple[str, ...]:
    """Identify op IDs with at least one occurrence whose isolated duration strictly dropped."""
    before_step, after_step = _step(before_eval), _step(after_eval)
    b_dur: dict[OpOccurrence, float] = defaultdict(float)
    a_dur: dict[OpOccurrence, float] = defaultdict(float)
    for row in before_step.operators:
        b_dur[row.occurrence] += max(0.0, float((row.isolated_ms.value if row.isolated_ms.status == "present" else None) or 0.0))
    for row in after_step.operators:
        a_dur[row.occurrence] += max(0.0, float((row.isolated_ms.value if row.isolated_ms.status == "present" else None) or 0.0))
    drop_by_op: dict[str, float] = defaultdict(float)
    for occ, b_ms in b_dur.items():
        delta = b_ms - a_dur.get(occ, 0.0)
        if delta > 0.0:
            drop_by_op[occ.op_id] += delta
    if not drop_by_op:
        return ()
    drops = sorted((-delta, oid) for oid, delta in drop_by_op.items())
    return tuple(oid for _, oid in drops[:_MAX_DIFF_WINNING_OPS])


def _ancestor_bitmasks(ops: Sequence[OpSpec]) -> tuple[dict[str, int], dict[str, int]]:
    """Compute exact transitive ancestor bitmasks over ``ops`` in O(V + E)."""
    by_id = {op.op_id: op for op in ops}
    bit = {op.op_id: 1 << idx for idx, op in enumerate(ops)}
    anc: dict[str, int] = {}
    visiting: set[str] = set()
    for op in ops:
        if op.op_id in anc:
            continue
        stack = [(op.op_id, False)]
        while stack:
            oid, expanded = stack.pop()
            if oid in anc:
                continue
            if expanded:
                visiting.discard(oid)
                mask = 0
                for dep in by_id[oid].deps:
                    if dep in bit:
                        mask |= bit[dep] | anc.get(dep, 0)
                anc[oid] = mask
            elif oid not in visiting:
                visiting.add(oid)
                stack.append((oid, True))
                for dep in by_id[oid].deps:
                    if dep in by_id and dep not in anc and dep not in visiting:
                        stack.append((dep, False))
    return bit, anc


def _independent(
    left: OpSpec, right: OpSpec, by_id: Mapping[str, OpSpec], *,
    bit: Mapping[str, int] | None = None, anc: Mapping[str, int] | None = None,
) -> bool:
    if left.stage != right.stage:
        return False
    if bit is not None and anc is not None:
        lid, rid = left.op_id, right.op_id
        return not ((anc[rid] & bit[lid]) or (anc[lid] & bit[rid]))
    for source, target in ((left, right), (right, left)):
        pending = list(target.deps)
        visited: set[str] = set()
        while pending:
            op_id = pending.pop()
            if op_id == source.op_id:
                return False
            if op_id in by_id and op_id not in visited:
                visited.add(op_id)
                pending.extend(by_id[op_id].deps)
    return True

def _op_service_us(op: OpSpec, devices: Sequence[Device]) -> float:
    """Resolve every used pipe on each physical participant and take the critical die."""
    if not devices:
        raise ModelingError(f"framework_service_placement_required:{op.op_id}")
    matrix_entries = (
        tuple((item.dtype.value, item.flops) for item in op.matrix_flops_typed)
        or op.matrix_flops or (((op.dtype, op.flops),) if op.flops else ())
    )
    read_pipe = op.execution.memory.read_pipe.text_or().strip().lower()
    if not read_pipe:
        read_pipe = "aic" if matrix_entries and not op.vector_ops else "aiv"
    read_pipe = {"aic": "mte2_aic", "aiv": "mte2_aiv"}.get(read_pipe, read_pipe)
    if op.mte2_bytes > 0 and read_pipe not in {"mte2", "mte2_aic", "mte2_aiv"}:
        raise ModelingError(f"framework_service_read_pipe_invalid:{op.op_id}:{read_pipe}")
    rewrite = op.execution.rewrite.value if op.execution.rewrite.present else None
    read_uses: tuple[tuple[float, str], ...] = ((op.mte2_bytes, read_pipe),)
    if rewrite is not None and (rewrite.fused_mte2_aic_bytes.present or rewrite.fused_mte2_aiv_bytes.present):
        read_uses = ((rewrite.fused_mte2_aic_bytes.value_or(0.0), "mte2_aic"),
                     (rewrite.fused_mte2_aiv_bytes.value_or(0.0), "mte2_aiv"))

    def service(amount: float, rate: float, role: str, rank: int) -> float:
        if amount <= 0:
            return 0.0
        if not isfinite(rate) or rate <= 0:
            raise ModelingError(f"framework_service_rate_required:{op.op_id}:{rank}:{role}")
        return amount / rate * _US_PER_SECOND

    best_us = 0.0
    for device in devices:
        rates = dict(device.rates)
        arch = Slot.of(device.compute_arch) if device.compute_arch is not None else Slot.empty()
        cube_us = sum(
            service(flops, matrix_peak(
                dtype, device.compute_peaks, device.compute_peak_aliases, arch,
                require_native=True,
            ), f"cube:{dtype}", device.rank)
            for dtype, flops in matrix_entries if flops > 0
        )
        pipe_uses = (
            (op.hbm_bytes, "hbm"),
            (op.vector_ops, "vector"),
            (op.mte3_bytes, "mte3"),
            *read_uses,
            (op.quant.fixpipe_bytes.value_or(0.0), "fixpipe"),
        )
        pipe_us = max(
            service(amount, rates.get(role, rates.get("mte2", 0.0) if role.startswith("mte2") else 0.0),
                    role, device.rank)
            for amount, role in pipe_uses
        )
        best_us = max(best_us, cube_us, pipe_us)
    return best_us


def _fifo_concurrent_partners(
    target: OpSpec, partners: Sequence[OpSpec], ops: Sequence[OpSpec], idx_of: Mapping[str, int],
    by_id: Mapping[str, OpSpec], bit: Mapping[str, int], anc: Mapping[str, int],
) -> list[OpSpec]:
    """Return independent same-stage partners that sit strictly inside target's main-FIFO window."""
    tid = target.op_id
    t_stage = target.stage
    t_idx = idx_of[tid]
    t_anc = anc[tid]
    t_bit = bit[tid]
    p_max = -1
    s_min = len(ops)
    for j, other in enumerate(ops):
        if j == t_idx or other.stage != t_stage:
            continue
        oid = other.op_id
        if t_anc & bit[oid]:
            if j > p_max:
                p_max = j
        elif anc[oid] & t_bit:
            s_min = min(s_min, j)
    return [
        partner for partner in partners
        if partner.op_id != tid
        and partner.stage == t_stage
        and p_max < idx_of[partner.op_id] < s_min
        and _independent(partner, target, by_id, bit=bit, anc=anc)
    ]


def _min_stream_service_us(paths: Sequence[tuple[int, DatapathCapabilitySpec]]) -> float:
    """Return the minimum active service (us) needed to exceed launch bubble and achieve real overlap."""
    launch_us = 0.0
    for _, path in paths:
        if path.stars_spec.present:
            stars = path.stars_spec.value
            launch_us = max(launch_us, stars.first_issue_us + stars.issue_interval_us)
    return max(launch_us, _MIN_STREAM_OVERLAP_SERVICE_US)


@dataclass(frozen=True, slots=True)
class _StreamTarget:
    op_id: str
    lane: str
    ref: OpRef


@dataclass(frozen=True, slots=True)
class _StreamAssignment:
    lane_ids: frozenset[str]
    events: tuple[StreamEvent, ...]
    targets: tuple[_StreamTarget, ...]
    lane_needs: Mapping[str, tuple[bool, bool, bool]]


def _stream_candidates(
    scenario: ResolvedScenario, ops: Sequence[OpSpec], op_refs: Sequence[tuple[str, OpRef]] = (),
    *, executable: Sequence[RankOps] = (),
) -> Iterator[StreamSchedule]:
    """[Cohesive-Pipeline] Discover and verify FIFO-overlapped stream placements."""
    from mindie_agent.sim.rewrite.schema import OpRef, StreamSchedule

    case = scenario.atomic_step.case
    placement = case.machine.validate_placement(case.runtime.parallel)
    placed_sites: defaultdict[str, list[tuple[OpSpec, tuple[int, ...]]]] = defaultdict(list)
    rank_ops = ((entry.replica, op) for entry in executable for op in entry.ops) if executable else _atomic_ops(scenario)
    replicas = set()
    for replica, op in rank_ops:
        replicas.add(replica)
        placed_sites[op.op_id].append((op, placement.stage_ranks(replica, op.stage)))
    devices = {rank: placement.die_for_rank(rank) for rank in placement.logical_to_physical}
    paths = tuple((rank, datapath_for_die(device)) for rank, device in devices.items())
    aic = min(path.aic_count for _, path in paths)
    aiv = min(path.aiv_count for _, path in paths)
    handles = dict(op_refs)
    by_id = {op.op_id: op for op in ops}
    idx_of = {op.op_id: i for i, op in enumerate(ops)}
    bit, anc = _ancestor_bitmasks(ops)
    min_service_us = _min_stream_service_us(paths)
    service_us_by_id = {}
    for op in ops:
        sites = placed_sites.get(op.op_id)
        if not sites and op.op_id in handles:
            sites = [(op, placement.stage_ranks(rep, op.stage)) for rep in sorted(replicas)]
        if not sites:
            raise ModelingError(f"framework_service_placement_required:{op.op_id}")
        service_us_by_id[op.op_id] = max(
            _op_service_us(site, tuple(devices[rank] for rank in ranks)) for site, ranks in sites
        )
    kinds, sparse = {}, set()
    for op in ops:
        rewrite = op.execution.rewrite.value if op.execution.rewrite.present else None
        cube = bool(op.flops or op.matrix_flops_typed or op.matrix_flops
                    or (rewrite is not None and rewrite.requires_aic.value_or(False)))
        vec = bool(op.vector_ops or (rewrite is not None and rewrite.requires_aiv.value_or(False)))
        kinds[op.op_id] = cube, vec
        if (rewrite is not None and rewrite.sparse.value_or(False)) or "sparse" in op.family or "indexer" in op.family:
            sparse.add(op.op_id)
    comm = [op for op in ops if op.link_bytes and not any(kinds[op.op_id])]
    cube_ops = [op for op in ops if kinds[op.op_id][0] and not op.link_bytes]
    side = [op for op in ops if not op.link_bytes and (
        op.op_id in sparse or kinds[op.op_id] == (False, True)
    )]
    layouts = []
    for transfer in comm:
        concurrent_cubes = _fifo_concurrent_partners(transfer, cube_ops, ops, idx_of, by_id, bit, anc)
        for compute in concurrent_cubes:
            for auxiliary in side:
                if (
                    auxiliary.op_id != compute.op_id
                    and service_us_by_id[auxiliary.op_id] >= min_service_us
                    and all(
                        _independent(auxiliary, other, by_id, bit=bit, anc=anc) for other in (compute, transfer)
                    )
                    and compute in _fifo_concurrent_partners(auxiliary, (compute,), ops, idx_of, by_id, bit, anc)
                ):
                    layouts.append({transfer.op_id: "comm", auxiliary.op_id: "csa"})
                    break
            layouts.append({transfer.op_id: "comm"})
            break
        if layouts:
            break
    if not layouts:
        best_aux = None
        best_overlap_us = 0.0
        for auxiliary in side:
            aux_us = service_us_by_id[auxiliary.op_id]
            if aux_us < min_service_us:
                continue
            concurrent = _fifo_concurrent_partners(auxiliary, cube_ops, ops, idx_of, by_id, bit, anc)
            if not concurrent:
                continue
            partner_us = sum(service_us_by_id[compute.op_id] for compute in concurrent)
            if partner_us < min_service_us:
                continue
            overlap_us = min(aux_us, partner_us)
            if overlap_us > best_overlap_us:
                best_overlap_us = overlap_us
                best_aux = auxiliary
        if best_aux is not None:
            layouts.append({best_aux.op_id: "csa"})

    def prepare_assignment(assignment: Mapping[str, str]) -> _StreamAssignment:
        lane_ids = frozenset(assignment.values()) | {MAIN_STREAM}
        grouped: defaultdict[tuple[str, str, str], list[str]] = defaultdict(list)
        for op in ops:
            target = assignment.get(op.op_id, MAIN_STREAM)
            for dep in op.deps:
                source = assignment.get(dep, MAIN_STREAM)
                if dep in by_id and by_id[dep].stage == op.stage and source != target:
                    grouped[dep, source, target].append(op.op_id)
        events = tuple(StreamEvent(f"event_{i}", source, dep, target, tuple(dict.fromkeys(wait, True)))
                       for i, ((dep, source, target), wait) in enumerate(grouped.items()))
        targets = tuple(_StreamTarget(op_id, lane, handles.get(op_id, OpRef("atom", op_id)))
                        for op_id, lane in assignment.items())
        lane_needs: dict[str, tuple[bool, bool, bool]] = {}
        for op_id, (needs_cube, needs_vec) in kinds.items():
            lane = assignment.get(op_id, MAIN_STREAM)
            prev_c, prev_v, prev_cv = lane_needs.get(lane, (False, False, False))
            lane_needs[lane] = (
                prev_c or needs_cube,
                prev_v or needs_vec,
                prev_cv or (needs_cube and needs_vec),
            )
        return _StreamAssignment(lane_ids, events, targets, lane_needs)

    def schedule(prepared: _StreamAssignment, point: CoreLatticePoint, edges_verified: bool) -> tuple[StreamSchedule | None, bool]:
        lane_ids, events = prepared.lane_ids, prepared.events
        raw = tuple((target.op_id, target.lane) for target in prepared.targets)
        refs = tuple((target.ref, target.lane) for target in prepared.targets)
        lanes = tuple(lane for lane in point.lanes if lane.stream_id in lane_ids)
        if {lane.stream_id for lane in lanes} != lane_ids:
            return None, edges_verified
        try:
            plan = None
            for rank, path in paths:
                plan = StreamPlan(rank, lanes, raw, events)
                owners = bind_stream_owners(plan, path)
                for lane, (needs_cube, needs_vec, needs_both) in prepared.lane_needs.items():
                    bound = owners[lane]
                    if (needs_cube and not bound.aic_limit) or (needs_vec and not bound.aiv_limit):
                        return None, edges_verified
                    if needs_both and bound.isolation == "disjoint":
                        proportional_coupled_placement(bound, path, stream_id=lane)
            if not edges_verified and plan is not None:
                lower_stream_edges(tuple(ops), plan)
                edges_verified = True
        except ModelingError:
            return None, edges_verified
        return StreamSchedule(lanes, refs, events), edges_verified

    groups = []
    for assignment in layouts:
        prepared = prepare_assignment(assignment)
        with_aux = "csa" in assignment.values()
        points = generate_gcd_core_lattice(aic, aiv, include_three_stream=with_aux)
        for isolation in ("shared_cap", "disjoint"):
            groups.append((prepared, iter(tuple(p for p in points if p.isolation == isolation)), [False]))
    while groups:
        pending = []
        for prepared, remaining_points, verified_flag in groups:
            for point in remaining_points:
                candidate, verified = schedule(prepared, point, verified_flag[0])
                verified_flag[0] = verified
                if candidate is not None:
                    yield candidate
                    pending.append((prepared, remaining_points, verified_flag))
                    break
        groups = pending

def _stream_plan(plan: RewritePlan, stage: str, operation: StreamSchedule) -> RewritePlan:
    from mindie_agent.sim.rewrite.schema import StreamSchedule

    for edit in reversed(plan.edits):
        if isinstance(edit.operation, StreamSchedule):
            return replace(plan, edits=tuple(
                replace(item, operation=operation,
                        after=tuple(dict.fromkeys(item.after + _operation_dependencies(operation), True)))
                if item.edit_id == edit.edit_id else item
                for item in plan.edits
            ))
    return _with_operations(plan, stage, (operation,))


def _evaluation_deadline(*deadlines: float | None) -> float | None:
    active = (active_deadline.value if (active_deadline := ACTIVE_DEADLINE_MONO.get()).present else None)
    return min((value for value in (*deadlines, active) if value is not None), default=None)


def _reclaim_evaluation_memory() -> None:
    CanonicalOriginSpine.clear_evaluation_memos()
    # Engine completions and callbacks can form cycles within an exact replay.
    collect()


class FrameworkSolveBudget:
    """A reusable solve counter with a monotonic deadline and process-group RSS sampling.

    A coordinator with worker processes supplies their aggregate RSS sampler.
    Single-process callers use the current process RSS.
    """

    def __init__(
        self,
        max_exact_replays: int,
        *,
        deadline_ms: float = DEFAULT_SOLVE_DEADLINE_MS,
        deadline_mono: float | None = None,
        max_rss_bytes: int | None = None,
        aggregate_rss: Callable[[], int] | None = None,
        defer_deadline_until_search: bool = False,
    ) -> None:
        if max_exact_replays < 0 or deadline_ms < 0 or (max_rss_bytes is not None and max_rss_bytes < 0):
            raise ValueError("solve budget limits must be nonnegative")
        self.max_exact_replays = max_exact_replays
        self.deadline_ms = deadline_ms
        self._outer_deadline = _evaluation_deadline(deadline_mono)
        self._aggregate_rss = aggregate_rss or (lambda: int(_current_rss_mb() * _BYTES_PER_MIB))
        self.entry_rss_bytes = self._aggregate_rss()
        self._automatic = max_rss_bytes is None
        headroom = self._host_headroom_bytes() if self._automatic else None
        self.max_rss_bytes = self.entry_rss_bytes + (headroom or 0) if max_rss_bytes is None else max_rss_bytes
        self._started = monotonic()
        self._search_started = None if defer_deadline_until_search else self._started
        self._realized = 0
        self._reserved = 0
        self._peak_rss = self.entry_rss_bytes
        self._denied = False
        self._rss_denied = False
        self._deadline_denied = False
        self._recent_eval_s = 0.0
        self._finalization_reserve_s = 0.0
        self._lock = Lock()
        if defer_deadline_until_search and self._outer_deadline is not None:
            baseline_started = COMPARISON_STARTED_MONO.get()
            # A complete comparison arm must compile and replay the whole step.
            # Use the elapsed comparison preparation as its admission estimate.
            if baseline_started is not None and self._started - baseline_started >= self._outer_deadline - self._started:
                self._deadline_denied = True
                raise SolveBudgetExhausted(self.finalize(covered_frontier_count=0, unresolved_candidates=1))

    def begin_search(self, *, finalization_reserve_s: float = 0.0) -> None:
        """Allow baseline preparation to finish before starting the search deadline."""
        with self._lock:
            if self._search_started is None:
                self._search_started = monotonic()
            self._finalization_reserve_s = finalization_reserve_s

    def admit_root_certificate(self, deadline_mono: float | None) -> None:
        """Reserve time for preparing and sealing a full-model certificate."""
        with self._lock:
            self._outer_deadline = _evaluation_deadline(self._outer_deadline, deadline_mono)
            if self._outer_deadline is None:
                return
            now = monotonic()
            native_replay_s = now - self._started
            denied = now + native_replay_s >= self._outer_deadline
            self._deadline_denied |= denied
        if denied:
            raise SolveBudgetExhausted(self.finalize(covered_frontier_count=0, unresolved_candidates=1))

    @property
    def deadline_mono(self) -> float:
        search = self._search_started
        local = search + self.deadline_ms / 1000 if search is not None else float("inf")
        return min(local, self._outer_deadline - self._finalization_reserve_s) if self._outer_deadline is not None else local

    @staticmethod
    def _host_headroom_bytes() -> int | None:
        # Match sweep worker headroom policy using the same cross-platform RAM probe.
        try:
            ram = platform.check_local_ram_circuit_breaker(min_available_bytes=0, max_swap_used_pct=100.0)
        except platform.PlatformProbeError as error:
            record_degraded("SIM_SOLVE_MEMORY_TELEMETRY_UNAVAILABLE", str(error),
                            component="sim.optimization", fallback_used="baseline_only")
            return None
        total_bytes, available_bytes = ram.total_bytes, ram.available_bytes
        if ram.swap_metric_kind == "commit_charge":
            available_bytes = min(available_bytes, ram.commit_total_bytes - ram.commit_used_bytes)
        for limit_path, usage_path in _MEMORY_CGROUPS:
            try:
                limit = limit_path.read_text(encoding="utf-8").strip()
                if limit == "max" or not 0 < int(limit) < _MAX_PHYSICAL_CGROUP_BYTES:
                    continue
                usage = int(usage_path.read_text(encoding="utf-8"))
            except TimeoutError:
                raise
            except FileNotFoundError:
                continue
            total_bytes, available_bytes = min(total_bytes, int(limit)), min(available_bytes, int(limit) - usage)
            break
        reserve = min(_HOST_RESERVE_MAX_BYTES, max(_HOST_RESERVE_MIN_BYTES, total_bytes * _HOST_RESERVE_FRACTION))
        return int(max(0, available_bytes - reserve))

    def _sample_rss(self) -> int:
        current = self._aggregate_rss()
        self._peak_rss = max(self._peak_rss, current)
        return current

    def _can_spend(self) -> bool:
        current_rss = self._sample_rss()
        rss_blocked = current_rss >= self.max_rss_bytes
        if self._automatic and self._realized > 0 and not rss_blocked:
            rss_blocked = not self._host_headroom_bytes()
        self._rss_denied |= rss_blocked
        now = monotonic()
        # Once an exact replay has a measured cost, avoid starting a replay
        # unlikely to reach a verified result before the caller's deadline.
        deadline_blocked = now >= self.deadline_mono or (
            self._finalization_reserve_s > 0 and self._outer_deadline is not None
            and now + self._recent_eval_s >= self.deadline_mono
        )
        self._deadline_denied |= deadline_blocked
        allowed = (
            not deadline_blocked and not rss_blocked
            and self._realized + self._reserved < self.max_exact_replays
        )
        self._denied |= not allowed
        return allowed

    def can_spend_eval(self) -> bool:
        with self._lock:
            return self._can_spend()

    def reserve_eval(self) -> bool:
        """Reserve an evaluation before dispatching work to a worker."""
        with self._lock:
            if not self._can_spend():
                return False
            self._reserved += 1
            return True

    def record_eval(self, *, elapsed_ms: float, aggregate_rss_bytes: int) -> None:
        with self._lock:
            self._record(elapsed_ms, aggregate_rss_bytes)

    def record_reserved_eval(self, *, elapsed_ms: float, aggregate_rss_bytes: int) -> None:
        with self._lock:
            if not self._reserved:
                raise RuntimeError("no reserved evaluation to record")
            self._reserved -= 1
            self._record(elapsed_ms, aggregate_rss_bytes)

    def _record(self, elapsed_ms: float, aggregate_rss_bytes: int) -> None:
        self._realized += 1
        self._recent_eval_s = elapsed_ms / 1000
        self._peak_rss = max(self._peak_rss, aggregate_rss_bytes)
        self._sample_rss()

    def finalize(
        self, *, covered_frontier_count: int, unresolved_candidates: int,
        unresolved_ranges: tuple[tuple[int, int], ...] = (), candidates_pruned_static: int = 0,
        beam_pruned_frontier: int = 0, proof_excluded_domains: tuple[str, ...] = (),
    ) -> SolveCoverageReceipt:
        with self._lock:
            wall_ms = (monotonic() - self._started) * 1000
            current_rss = self._sample_rss()
            status: Literal["complete", "budget_exhausted", "deadline_exceeded", "rss_capped"] = "complete"
            if self._rss_denied or current_rss >= self.max_rss_bytes:
                status = "rss_capped"
            elif self._deadline_denied or monotonic() >= self.deadline_mono:
                status = "deadline_exceeded"
            elif self._denied:
                status = "budget_exhausted"
            return SolveCoverageReceipt(
                status, self._realized, self.max_exact_replays, wall_ms, self.deadline_ms,
                self._peak_rss, self.max_rss_bytes, covered_frontier_count, unresolved_candidates,
                unresolved_ranges, candidates_pruned_static, beam_pruned_frontier, proof_excluded_domains,
            )


class SolveBudgetExhausted(ModelingError):
    """The solve stopped before producing a verified incumbent."""

    error_code = "SIM_BUDGET_EXHAUSTED"
    exit_code = 3

    def __init__(self, receipt: SolveCoverageReceipt) -> None:
        super().__init__(f"{self.error_code}:{receipt.status}")
        self.coverage_receipt = receipt
        self.payload = {
            "domain_outcome": "partial",
            "status": "partial_budget_exceeded",
            "error_code": self.error_code,
            "budget_exceeded": True,
            "coverage_receipt": plain_json_object(receipt.wire_fields(project_json)),
        }


def inner_beam_key(
    viability_rank: int, score: CandidateScore, edit_count: int, plan_sha256: str,
) -> tuple[int, float, float, int, int, int, int, str]:
    risk_adjusted_step_ns = (1 - _TAIL_RISK_WEIGHT) * score.expected_step_ns + _TAIL_RISK_WEIGHT * score.cvar_p95_ns
    return (
        viability_rank,
        -score.passing_output_tps_per_allocated_die,
        risk_adjusted_step_ns,
        score.expected_step_ns,
        score.cvar_p95_ns,
        -score.hbm_headroom_bytes,
        edit_count,
        plan_sha256,
    )


@dataclass(frozen=True, slots=True)
class BeamReplayBinding:
    """Identity of the ordered workload evaluated by a distributional callback."""

    placement_sha256: str
    workload_binding_sha256: str
    cache_state_sha256: str
    concurrency: int
    seed: int


@dataclass(frozen=True, slots=True)
class _BeamEntry:
    plan: RewritePlan
    replay: FullPlanEvaluation
    digest: str
    score: CandidateScore
    viability_rank: int
    witnesses: tuple[WitnessCandidate, ...] = ()

    @property
    def key(self) -> tuple[int, float, float, int, int, int, int, str]:
        return inner_beam_key(self.viability_rank, self.score, len(self.plan.edits), self.digest)


@dataclass(frozen=True, slots=True)
class _BeamFrontier:
    entries: tuple[_BeamEntry, ...]
    pruned: int


def _beam_key(entry: _BeamEntry) -> tuple[int, float, float, int, int, int, int, str]:
    return entry.key


def _beam_wall(entry: _BeamEntry) -> int:
    return entry.replay.wall_ns


def _select_frontier(entries: Iterable[_BeamEntry], width: int) -> _BeamFrontier:
    ordered = sorted(entries, key=_beam_key)
    return _BeamFrontier(tuple(ordered[:width]), max(0, len(ordered) - width))


@dataclass(frozen=True, slots=True)
class _BeamProposal:
    plan: RewritePlan
    witnesses: tuple[WitnessCandidate, ...] = ()


class _FrameworkBeam(_TrialSearch):
    def __init__(
        self, dossier: ScenarioDossier, *, controller: SolveBudgetController,
        callback: PlanOptimizerCallback | None, binding: BeamReplayBinding | None,
        viability_for: Callable[[str], ProductionViabilityKind] | None,
        workload_mode: WorkloadMode, shipping: bool,
        dual_program: ResourceChoiceProgram | None = None, event_dag: EventDagSpec | None = None,
        dual_certificate: OptimalityCertificate | None = None, deadline_mono: float | None = None,
    ) -> None:
        super().__init__(dossier, 0, dual_program=dual_program, event_dag=event_dag,
                         dual_certificate=dual_certificate, deadline_mono=deadline_mono)
        self.controller = controller
        self.callback = callback
        self.binding = binding
        self.viability_for = viability_for
        self.workload_mode = workload_mode
        self.shipping = shipping
        self.compile_memo = _WitnessCompileMemo()
        self.memory_cache = _WitnessMemoryCache()
        self.beam_pruned = 0
        self.static_pruned = 0
        self.covered = 0
        self.unresolved = 0
        self.timed_out = False

    def _replay(self, plan: RewritePlan) -> FullPlanEvaluation | None:
        controller = self.controller
        if self.expired():
            self.timed_out = True
            self.unresolved += 1
            return None
        if isinstance(controller, FrameworkSolveBudget):
            allowed, record = controller.reserve_eval(), controller.record_reserved_eval
        else:
            allowed, record = controller.can_spend_eval(), controller.record_eval
        if not allowed:
            self.unresolved += 1
            return None
        started = monotonic()
        self.tried += 1
        self.replayed += 1
        try:
            result = self.try_finalize(plan)
            if result is None and self.expired():
                self.timed_out = True
                self.unresolved += 1
            return result
        except TimeoutError:
            self.timed_out = True
            self.unresolved += 1
            return None
        finally:
            record(elapsed_ms=(monotonic() - started) * 1000,
                   aggregate_rss_bytes=int(_current_rss_mb() * _BYTES_PER_MIB))

    def _score(
        self, proposal: _BeamProposal, digest: str, evaluation: FullPlanEvaluation,
    ) -> CandidateScore | None:
        from mindie_agent.sim.rewrite.oracle import _baseline
        from mindie_agent.sim.schema.workload import commit_tokens_for_view

        plan = proposal.plan
        scenario = _baseline(self.handle, plan).scenario
        views = scenario.atomic_step.graph.request_views
        extra_grants, rejection = materialize_candidate_workspace_grants(
            tuple((witness, _candidate_operation_op_ids(witness)) for witness in proposal.witnesses),
            evaluation.region_summaries, evaluation.step_eval, case=scenario.case,
        )
        if rejection is not None:
            self.rejection_reasons[rejection.reason] += 1
            return None
        memory, baseline, grants = _resolve_witness_memory_context(
            self.memory_cache, scenario.case, scenario.step, views, occurrence="framework_base",
        )
        receipt, oom = recompute_witness_memory_receipt(
            scenario.case, scenario.step, plan=plan, applied=evaluation.applied,
            region_summaries=evaluation.region_summaries, step_eval=evaluation.step_eval,
            lowered_views=views, extra_grants=extra_grants, occurrence="framework_candidate", memory_model=memory,
            base_receipt=baseline, receipt_cache=grants,
        )
        if oom is not None:
            self.rejection_reasons[oom.reason] += 1
            return None
        if self.callback is not None and self.binding is not None:
            return self.callback.evaluate_candidate(
                plan_sha256=digest, placement_sha256=self.binding.placement_sha256,
                workload_binding_sha256=self.binding.workload_binding_sha256,
                cache_state_sha256=self.binding.cache_state_sha256,
                concurrency=self.binding.concurrency, seed=self.binding.seed,
            )
        allocated = len(scenario.case.machine.dies)
        # Fixed-step analysis can contain unsampled queries and unresolved speculative rows.
        # Distributional callbacks supply SLA-eligible output across their realized strata.
        tokens = sum(
            commit_tokens_for_view(view) for group in views.values() for view in group
            if view.phase == "decode" and view.samples and not view.padding
            and (view.logical_q_len == 1 or view.draft_advanced_tokens > 0)
        )
        wall = evaluation.wall_ns
        headroom = min((die.usable_hbm_bytes - die.historical_peak_bytes for die in receipt.dies), default=0)
        return CandidateScore(wall, wall, headroom, True, "unconstrained", "",
                              tokens * NS_PER_SECOND / (allocated * wall) if allocated and wall else 0.0)

    def evaluate(self, proposal: _BeamProposal, supplied: FullPlanEvaluation | None = None) -> _BeamEntry | None:
        from mindie_agent.sim.rewrite.schema import plan_sha256

        plan = proposal.plan
        digest = plan_sha256(plan)
        if digest in self.seen:
            return None
        self.seen.add(digest)
        self.generated += 1
        viability = (
            self.viability_for(digest) if self.viability_for is not None
            else evaluate_feature_production_viability(
                digest, workload_mode=self.workload_mode, phase=self.handle.scenario.step.phase,
            ).viability
        )
        rank = _VIABILITY_RANK[viability]
        if self.shipping and rank == _VIABILITY_RANK["fixed_length_benchmark_only"]:
            self.rejected += 1
            self.static_pruned += 1
            self.covered += 1
            self.rejection_reasons["benchmark_only"] += 1
            return None
        pending = self.unresolved
        if supplied is not None and (supplied.plan_sha256 != digest or supplied.scenario_digest != self.handle.scenario_digest):
            raise ModelingError("framework_seed_replay_binding_mismatch")
        evaluation = self._replay(plan) if supplied is None else supplied
        if self.unresolved != pending:
            return None
        try:
            score = self._score(proposal, digest, evaluation) if evaluation is not None and _accepted(evaluation) else None
        except TimeoutError:
            self.timed_out = True
            self.unresolved += 1
            return None
        if self.unresolved != pending:
            return None
        if score is not None and score.tail_status == "unresolved_tail":
            self.unresolved += 1
            return None
        self.covered += 1
        if evaluation is None or score is None or not score.hbm_fits or score.hbm_headroom_bytes < 0:
            self.rejected += 1
            self.rejection_reasons["inadmissible_replay"] += 1
            return None
        if (
            score.expected_step_ns < 0 or score.cvar_p95_ns < score.expected_step_ns
            or not isfinite(score.passing_output_tps_per_allocated_die)
            or score.passing_output_tps_per_allocated_die < 0
        ):
            raise ModelingError("framework_candidate_score_invalid")
        return _BeamEntry(plan, evaluation, digest, score, rank, proposal.witnesses)

    def coverage(self) -> SolveCoverageReceipt:
        receipt = self.controller.finalize(
            covered_frontier_count=self.covered, unresolved_candidates=self.unresolved,
            beam_pruned_frontier=self.beam_pruned, candidates_pruned_static=self.static_pruned,
        )
        if receipt.status == "complete" and (self.timed_out or self.expired()):
            return replace(receipt, status="deadline_exceeded")
        return receipt


NS_PER_SECOND = NS_PER_MS * 1000


def _beam_proposals(
    dossier: ScenarioDossier, search: _FrameworkBeam, entry: _BeamEntry, *,
    track: StackTrack | None, depth: int, fusion_only: bool, branch_width: int,
) -> Iterable[_BeamProposal]:
    from mindie_agent.sim.rewrite.oracle import _baseline
    from mindie_agent.sim.rewrite.schema import (
        FuseRegion,
        HoistOrDeduplicate,
        OpRef,
        PipelineTiles,
    )

    base, applied = entry.plan, entry.replay.applied
    if search.expired():
        search.timed_out = True
        search.unresolved += 1
        return
    scenario = _baseline(search.handle, base).scenario
    ops = _unique_ops(op for replica in applied.executable for op in replica.ops)
    paths = tuple(datapath_for_die(die) for die in scenario.case.machine.dies)
    candidates, rejections = generate_forward_witness_candidates(
        scenario, datapath=paths[0], aic_budget=min(p.aic_count for p in paths),
        aiv_budget=min(p.aiv_count for p in paths),
        bottleneck_ops={row.op_id: row.duration_ms for row in dossier.bottleneck_ops},
        compile_memo=search.compile_memo, executable=applied.executable, site_limit=branch_width,
    )
    search.rejection_reasons.update(item.reason for item in rejections)
    deployable_only = track in ("shipping", "proposed", "eager") or fusion_only
    regions = tuple(c.operations[0] for c in candidates
                    if len(c.operations) == 1 and isinstance(c.operations[0], FuseRegion))
    tagged, rejected = tag_discovered_fusions(
        regions, scenario=scenario, ops=ops, track=track if deployable_only else "shipping",
    )
    if deployable_only:
        search.rejection_reasons.update(rejected)
        search.static_pruned += len(rejected)
    tags = dict(tagged)
    existing = {edit.operation for edit in base.edits}

    def algebraic_edits() -> Iterator[tuple[RewriteOp, ...]]:
        equivalent: defaultdict[Hashable, list[OpRef]] = defaultdict(list)
        for op in ops:
            if op.op_id.startswith("rewrite:"):
                continue
            key = _op_contract_key(op)
            if key is not None:
                equivalent[key].append(OpRef("atom", op.op_id))
        for refs in equivalent.values():
            if len(refs) > 1:
                yield (HoistOrDeduplicate(tuple(refs)),)

    def tiled_edits() -> Iterator[tuple[RewriteOp, ...]]:
        for op in ops:
            if op.family in {"grouped_gemm", "grouped_moe", "mc2"} and not op.op_id.startswith("rewrite:"):
                yield (PipelineTiles(OpRef("atom", op.op_id), cohort_split="dbo_2cohort"),)

    def stream_plans() -> Iterator[_BeamProposal]:
        refs = tuple(
            (handle.op_ids[0], OpRef("result_of", handle.edit_id)) for handle in applied.handles
            if len(handle.op_ids) == 1 and handle.op_ids[0].startswith("rewrite:")
        )
        try:
            for operation in _stream_candidates(scenario, ops, refs, executable=applied.executable):
                if operation not in existing:
                    yield _BeamProposal(_stream_plan(base, f"stream_{depth}", operation), entry.witnesses)
        except ModelingError as exc:
            search.rejection_reasons[str(exc).partition(":")[0]] += 1

    def extend(operations: Iterable[tuple[RewriteOp, ...]]) -> Iterable[_BeamProposal]:
        for bundle in operations:
            if not any(operation in existing for operation in bundle):
                plan = append_witness_operations(base, f"beam_{depth}", bundle)
                yield _BeamProposal(plan, entry.witnesses)

    def physical_witnesses() -> Iterable[_BeamProposal]:
        for witness in candidates:
            operations = witness.operations
            tagged_region = tags.get(operations[0]) if len(operations) == 1 and isinstance(operations[0], FuseRegion) else None
            if tagged_region is not None:
                operations = (tagged_region,)
            elif deployable_only:
                continue
            if not any(operation in existing for operation in operations):
                plan = append_witness_operations(base, f"beam_{depth}", operations)
                yield _BeamProposal(plan, (*entry.witnesses, witness))

    discovery = physical_witnesses()
    streams = (discovery,) if fusion_only else (
        discovery, extend(algebraic_edits()), extend(tiled_edits()), stream_plans(),
    )
    # Count the entire discovered frontier, including branches outside the per-parent width.
    for index, plan in enumerate(_interleave(streams)):
        search.note_eligible(1)
        if index < branch_width:
            yield plan
        else:
            search.beam_pruned += 1


def solve_framework(
    dossier: ScenarioDossier, *, dual_report: DualSubgradientReport | None = None,
    dual_program: ResourceChoiceProgram | None = None, event_dag: EventDagSpec | None = None,
    dual_certificate: OptimalityCertificate | None = None, max_trials: int = DEFAULT_MAX_TRIALS,
    track_override: StackTrack | None = None,
    initial_seed: tuple[RewritePlan, FullPlanEvaluation] | None = None,
    stages: tuple[str, ...] = (),
    budget_controller: SolveBudgetController | None = None,
    deadline_mono: float | None = None,
    optimizer_callback: PlanOptimizerCallback | None = None,
    replay_binding: BeamReplayBinding | None = None,
    viability_for: Callable[[str], ProductionViabilityKind] | None = None,
    workload_mode: WorkloadMode = "variable_length",
    beam_width: int = DEFAULT_BEAM_WIDTH,
    beam_depth: int = DEFAULT_BEAM_DEPTH,
    branch_width: int = DEFAULT_BRANCH_WIDTH,
) -> FrameworkSolveResult:
    """Explore compositions of physically executable edits at a fixed placement.

    Distributional callers bind their callback to the same controller and charge
    each stratum replay it performs. The inner search charges physical verification
    here. A supplied seed carries already verified replay evidence. Callers
    with plan-specific viability evidence can supply its classifier; otherwise
    the canonical classifier uses the declared workload mode and step phase.
    """
    from mindie_agent.sim.rewrite.verify import SoundnessInversionError

    del dual_report
    if min(beam_width, branch_width) < 1 or beam_depth < 0:
        raise ValueError("beam widths must be positive and depth must be nonnegative")
    if (optimizer_callback is None) != (replay_binding is None):
        raise ValueError("distributional scoring requires an exact replay binding")
    # The ladder's proposed-track invocation requests deployable fusions only.
    if stages not in ((), ("F1_local_k1",)):
        raise ValueError(f"unsupported framework search restriction: {stages}")
    unmerge, mainline = _seed_plans(dossier)
    u_ns, m_ns = _wall(dossier.unmerge_eval), _wall(dossier.mainline_eval)
    initial: tuple[tuple[RewritePlan, FullPlanEvaluation | None], ...]
    if initial_seed is not None:
        initial = (initial_seed,)
        ceiling = initial_seed[1].wall_ns
    elif track_override == "shipping":
        initial, ceiling = ((mainline, None),), m_ns
    else:
        seeds = (mainline, unmerge) if m_ns <= u_ns else (unmerge, mainline)
        initial, ceiling = tuple((seed, None) for seed in dict.fromkeys(seeds, True)), min(m_ns, u_ns)
    # Legacy max_trials limits new candidates. Shared controllers account for seeds too.
    seed_replays = sum(evaluation is None for _, evaluation in initial)
    controller = budget_controller if budget_controller is not None else FrameworkSolveBudget(
        max_trials + seed_replays, deadline_mono=deadline_mono,
    )
    if isinstance(controller, FrameworkSolveBudget):
        deadline_mono = _evaluation_deadline(deadline_mono, controller.deadline_mono)
    search = _FrameworkBeam(
        dossier, controller=controller, callback=optimizer_callback, binding=replay_binding,
        viability_for=viability_for, workload_mode=workload_mode, shipping=track_override == "shipping",
        dual_program=dual_program, event_dag=event_dag, dual_certificate=dual_certificate,
        deadline_mono=deadline_mono,
    )
    entries = tuple(entry for plan, evaluation in initial if (entry := search.evaluate(_BeamProposal(plan), evaluation)) is not None)
    bound = min(entries, key=_beam_wall, default=None)
    if bound is None or bound.replay.wall_ns > ceiling:
        coverage = search.coverage()
        if coverage.status != "complete":
            raise SolveBudgetExhausted(coverage)
        raise SoundnessInversionError("no fully verified plan meets the baseline")
    best = min(entries, key=_beam_key)
    selected = _select_frontier(entries, beam_width)
    frontier = selected.entries
    search.beam_pruned += selected.pruned
    for depth in range(beam_depth if max_trials or budget_controller is not None else 0):
        if not frontier or search.timed_out:
            break
        if search.expired() or not controller.can_spend_eval():
            search.unresolved += len(frontier)
            break
        branches = tuple(_beam_proposals(
            dossier, search, entry, track=track_override, depth=depth,
            fusion_only=bool(stages), branch_width=branch_width,
        ) for entry in frontier)
        proposals = tuple({proposal.plan: proposal for proposal in _interleave(branches)}.values())
        children = []
        for index, proposal in enumerate(proposals):
            if search.timed_out or search.expired() or not controller.can_spend_eval():
                search.unresolved += len(proposals) - index
                break
            if (entry := search.evaluate(proposal)) is not None:
                if entry.replay.wall_ns > ceiling:
                    search.rejected += 1
                    search.rejection_reasons["regressive_replay"] += 1
                else:
                    best = min(best, entry, key=_beam_key)
                    bound = min(bound, entry, key=_beam_wall)
                    children.append(entry)
                    selected = _select_frontier(children, beam_width)
                    search.beam_pruned += selected.pruned
                    children = list(selected.entries)
                del entry
        frontier = tuple(children)
    if bound.replay.wall_ns < (ceiling if initial_seed is not None else m_ns):
        before_plan, before_eval = initial_seed if initial_seed is not None else (mainline, dossier.mainline_eval)
        search.seed(bound.plan, bound.replay)
        search.record_seed_transition(
            "five_axioms_beam", before_ns=_wall(before_eval), before_plan=before_plan,
            before_eval=before_eval, transition_kind="",
        )
    return FrameworkSolveResult(
        best.plan, best.replay, best.replay.wall_ns, u_ns, m_ns, tuple(search.history), (), search.tried,
        search_stats=search.stats(), stage_provenance=tuple(search.provenance),
        coverage_receipt=search.coverage(), upper_bound_plan=bound.plan, upper_bound_eval=bound.replay,
    )


_REGION_IMPLEMENTATION = "ascendc.resident_region"
_REGION_FAMILY = "resident_region"


@dataclass(frozen=True, slots=True)
class PhysicalContraction:
    """Inserted physical owner and the occurrences whose work it executes."""

    kernel: PhysicalKernelOp
    members: tuple[PhysicalKernelOp, ...]
    program: ResidentRegion
    ports: tuple[tuple[tuple[str, str], str], ...]


def replay_physical_trial(
    parent: OriginStepEvaluation, physical: PhysicalKernelPlan, pipelines: Sequence[FusedPipelineDescriptor],
    options: ReplayOptions, controller: FrameworkSolveBudget,
) -> OriginStepEvaluation:
    """Replay the contraction on the standard typed Engine and project its own measured leaves."""
    from mindie_agent.sim.rewrite.verify import verify_applied_origin_timing

    if options.isolated:
        raise ModelingError("canonical_step_isolated_replay_unavailable")
    if not controller.reserve_eval():
        raise SolveBudgetExhausted(controller.finalize(covered_frontier_count=0, unresolved_candidates=1))
    started = monotonic()
    case = parent.effective_case.value
    table = CanonicalOriginSpine._replay_primitive_table(physical)
    deadline = ACTIVE_DEADLINE_MONO
    token = deadline.set(Slot.of(deadline_value) if (deadline_value := _evaluation_deadline(options.deadline_mono.value if options.deadline_mono.present else None, controller.deadline_mono)) is not None else EMPTY_SLOT)
    try:
        check_active_deadline()
        receipt = CanonicalOriginSpine(case, primitive_table=table).evaluate(
            physical, parent.request.scope, reuse_periodic_lowering=True,
        )
        check_active_deadline()
        step = _bind_trial_rows(parent, physical, receipt, pipelines)
        verify_applied_origin_timing(step)
        check_active_deadline()
        return step
    finally:
        deadline.reset(token)
        controller.record_reserved_eval(elapsed_ms=(monotonic() - started) * 1000,
                                        aggregate_rss_bytes=controller.entry_rss_bytes)
        _reclaim_evaluation_memory()


def _bind_trial_rows(
    parent: OriginStepEvaluation, physical: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt,
    pipelines: Sequence[FusedPipelineDescriptor],
) -> OriginStepEvaluation:
    """Rebind timed occurrences while reusing the parent's fixed workload and transport projection."""
    from mindie_agent.sim.schema.step import (
        OpOccurrence,
        WorkItem,
        resolve_arch_family_tag,
    )

    prior = {(row.occurrence.replica, row.occurrence.stage, (row.occurrence.rank.value if row.occurrence.rank.present else None), row.occurrence.op_id): row
             for row in parent.operators}
    kernels = {kernel.occurrence_key: kernel for _, group in physical.kernels_by_rank for kernel in group}
    caller = {(key[0], key[3]): key for key in kernels}
    rows = []
    arch_family = resolve_arch_family_tag(parent.effective_case.value)
    for ordinal, leaf in enumerate(receipt.kernels):
        kernel = kernels[leaf.occurrence_key]
        row = prior[leaf.occurrence_key]
        if not isinstance(row, OriginStepRow):
            raise ModelingError("framework_origin_step_row_required")
        output = next(iter(kernel.outputs or kernel.inputs), None)
        abi = kernel.abi_binding
        spec = row.op_spec.value if row.op_spec.present else None
        binding = row.kernel_binding
        if row.implementation != abi.implementation_id:
            resolved_binding = CanonicalOriginSpine.resolve_operator_kernel_binding(
                spec, family=kernel.family, implementation=abi.implementation_id, arch_family=arch_family, abi=abi,
            )
            binding = Slot.of(resolved_binding) if resolved_binding is not None else EMPTY_SLOT
            if spec is not None:
                spec = replace(spec, family=kernel.family, recipe=abi.implementation_id, kernel_binding=binding)
        replica, stage, rank, _ = leaf.occurrence_key
        predecessors = []
        for dep in (*kernel.data_deps, *kernel.control_deps):
            key: OccurrenceKey | None = (replica, stage, rank, dep)
            if key not in kernels:
                key = caller.get((replica, dep))
            if key is not None:
                predecessors.append(OpOccurrence.from_rank_key(key))
        issued = leaf.issued_work.value_or(kernel.declared_work)
        work = [WorkItem("cube", "flop", value, EMPTY_SLOT if mode is None else Slot.of(mode)) for mode, value in issued.aic_flops]
        terms: tuple[tuple[str, WorkUnit, float], ...] = (
            ("vector", "op", leaf.vector_ops), ("hbm", "bytes", leaf.hbm_total_bytes),
            ("hbm_read", "bytes", leaf.hbm_read_bytes), ("hbm_write", "bytes", leaf.hbm_write_bytes),
            ("mte2", "bytes", issued.mte2_aic_bytes + issued.mte2_aiv_bytes),
            ("mte3", "bytes", issued.mte3_bytes), ("fixpipe", "bytes", issued.fixpipe_bytes),
        )
        work.extend(WorkItem(resource, unit, amount, Slot.of(row.dtype) if row.dtype else EMPTY_SLOT)
                    for resource, unit, amount in terms if amount)
        work.extend(item for item in row.work if item.resource in {"link", "h2d", "d2h"})
        if leaf.l2_miss_bytes.status == "present":
            work.extend((WorkItem("l2_hit", "bytes", leaf.l2_hit_bytes), WorkItem("l2_miss", "bytes", leaf.l2_miss_bytes.value)))
        rows.append(replace(
            row, ordinal=ordinal, family=kernel.family, implementation=abi.implementation_id,
            recipe=abi.implementation_id, shape=output.physical_shape if output is not None else (),
            dtype=output.dtype if output is not None else "", predecessors=tuple(dict.fromkeys(predecessors, True)),
            work=tuple(work), start_ms=Metric.present(leaf.start_ns / NS_PER_MS),
            end_ms=Metric.present(leaf.end_ns / NS_PER_MS), physical_kernel=kernel, evaluated_kernel=leaf,
            op_spec=Slot.of(spec) if spec is not None else EMPTY_SLOT,
            kernel_binding=binding,
        ))
    live = {row.occurrence for row in rows}
    live_pipelines = tuple(item for item in pipelines if item.owner in live)
    return replace(
        parent, graph_id=physical.physical_plan_sha256, tier="should_achieve",
        span_ms=receipt.summary.step_span_ns / NS_PER_MS, operators=tuple(rows), pipelines=live_pipelines,
        evaluated_origin=receipt, physical_plan=physical,
    )


def _occurrence_scope(key: OccurrenceKey) -> tuple[int, int, int]:
    return key[0], key[1], key[2]


def _port_signature(port: TensorPortContract) -> TensorPortContract:
    return replace(port, port_name="", producer_op_id="", producer_port_name="")


def _search_leaf_source(
    kernel: PhysicalKernelOp, spine: CanonicalOriginSpine, hw: ResolvedHardwareEnv, deadline_mono: float | None,
) -> LeafExecutionProgram:
    if deadline_mono is not None and monotonic() >= deadline_mono:
        raise SimulationDeadlineExceeded("simulation_deadline_exceeded")
    return spine.lower_kernel(kernel, hw).source


def contract_physical_region(
    members: Sequence[PhysicalKernelOp],
    users: Mapping[tuple[str, str], Sequence[tuple[str, TensorPortContract]]],
    leaf_source: Callable[[PhysicalKernelOp], LeafExecutionProgram],
    hw: ResolvedHardwareEnv, datapath: DatapathCapabilitySpec, *,
    active_parallelism: str, boundaries: tuple[str, ...], layouts: tuple[str, ...],
) -> PhysicalContraction:
    """Bind exact external ports and compile the physical phases on the placed die."""
    ids = {kernel.occurrence_key[-1]: index for index, kernel in enumerate(members)}
    outgoing = []
    transfers = []
    for index, kernel in enumerate(members):
        oid = kernel.occurrence_key[-1]
        for layout, port in zip(kernel.outputs, kernel.output_ports, strict=True):
            key = oid, port.port_name
            readers = users[key]
            private = (
                kernel.spec.kind not in {"cache_commit", "recurrent", "kv_relayout"}
                and bool(readers) and all(reader in ids and _port_signature(input_port) == _port_signature(port)
                                          for reader, input_port in readers)
            )
            if private:
                transfers.append(ResidentTransfer(
                    index, tuple(dict.fromkeys((ids[reader] for reader, _ in readers), True)), layout.name,
                    port.physical_bytes, port.dtype,
                ))
            if not private and (not readers or any(reader not in ids for reader, _ in readers)):
                outgoing.append((key, layout, port))

    leaves = tuple(map(leaf_source, members))
    if not hw.dispatch_envelope.present:
        raise ModelingError("fuse_region_device_barrier_timing_missing")
    program = compile_resident_region(
        datapath, leaves, tuple(transfers), envelope=hw.dispatch_envelope.value, active_parallelism=active_parallelism,
        boundaries=boundaries, layouts=layouts,
    )
    anchor = members[-1]
    anchor_id = anchor.occurrence_key[-1]
    renamed = tuple((key, port.port_name if key[0] == anchor_id else layout.name)
                    for key, layout, port in outgoing)
    original_runs = {
        (member.occurrence_key[-1], binding.port.value): binding.runs
        for member in members for binding in member.output_address_runs
    }
    output_ports = tuple(replace(port, port_name=name) for (_, _, port), (_, name) in zip(
        outgoing, renamed, strict=True
    ))
    inputs = tuple(
        (layout, replace(
            port, port_name=f"{kernel.occurrence_key[-1]}:{port.port_name}",
            scales=replace(port.scales, bound_port=f"{kernel.occurrence_key[-1]}:{port.scales.bound_port}")
            if port.scales.bound_port else port.scales,
        ))
        for kernel in members for layout, port in zip(kernel.inputs, kernel.input_ports, strict=True)
        if port.producer_op_id not in ids
    )
    abi = ResolvedAbiCapability(_REGION_IMPLEMENTATION, _REGION_IMPLEMENTATION, True, Slot(),
                                "ascendc", "caller", Slot())
    source_ids = tuple(dict.fromkeys((
        atom for kernel in members for atom in kernel.source_logical_ids
    ), True))
    declared_work = ResourceWorkTerms(
        aic_flops=tuple(term for member in members for term in member.declared_work.aic_flops),
        aiv_ops=sum(member.declared_work.total_aiv_ops for member in members),
    )
    kernel = replace(
        anchor, family=_REGION_FAMILY, abi_binding=abi, source_logical_ids=source_ids,
        inputs=tuple(layout for layout, _ in inputs), input_ports=tuple(port for _, port in inputs),
        outputs=tuple(layout for _, layout, _ in outgoing), output_ports=output_ports,
        output_address_runs=tuple(
            OutputAddressRunBinding(PortName(name), original_runs[key])
            for key, name in renamed if key in original_runs
        ),
        region_members=tuple(members),
        floating_transpose_precision=EMPTY_SLOT,
        workspace_bytes=max(kernel.workspace_bytes for kernel in members), declared_work=declared_work,
        implicit_weight_scale_bytes=sum(member.implicit_weight_scale_bytes for member in members),
        data_deps=tuple(dict.fromkeys((dep for kernel in members for dep in kernel.data_deps if dep not in ids), True)),
        control_deps=tuple(dict.fromkeys((dep for kernel in members for dep in kernel.control_deps if dep not in ids), True)),
        feature_lineage_ids=tuple(dict.fromkeys((flag for kernel in members for flag in kernel.feature_lineage_ids), True)),
    )
    return PhysicalContraction(kernel, tuple(members), program, renamed)


def apply_physical_contractions(
    plan: PhysicalKernelPlan, contractions: Sequence[PhysicalContraction], aliases: Sequence[GraphAlias] = (),
) -> tuple[PhysicalKernelPlan, tuple[FusedPipelineDescriptor, ...]]:
    """Apply disjoint region and exact alias edits together, preserving cross-boundary dependencies."""
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.schema.step import FusedPipelineDescriptor, OpOccurrence

    plan.validate_executable_abis()
    by_member: dict[OccurrenceKey, PhysicalContraction] = {}
    port_map: dict[tuple[int, int, int, str, str], tuple[str, str]] = {}
    regions: dict[OccurrenceKey, SealedRegionProgram] = {}
    pipelines = []
    for item in contractions:
        owner = item.kernel.occurrence_key
        region = item.program
        pools = {pool: peak for pool, peak, _ in region.proof.pool_peaks}
        regions[owner] = SealedRegionProgram(
            region.phases, handoff_ms=0.0, phase_handoffs_ms=Slot.of(region.handoff_ms),
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=pools.get("workspace", 0), l1_peak_bytes=pools.get("l1", 0),
                l0a_peak_bytes=pools.get("l0a", 0), l0b_peak_bytes=pools.get("l0b", 0),
                l0c_peak_bytes=pools.get("l0c", 0), ub_peak_bytes=pools.get("ub", 0),
            ),
        )
        by_member.update((member.occurrence_key, item) for member in item.members)
        port_map.update({(*_occurrence_scope(owner), *key): (owner[-1], name) for key, name in item.ports})
        pipelines.append(FusedPipelineDescriptor(
            owner=OpOccurrence.from_rank_key(owner), family=item.kernel.family, implementation=_REGION_IMPLEMENTATION,
            member_op_ids=(owner[-1],), absorbed_source_op_ids=item.kernel.source_logical_ids, phases=(), sources=(),
            member_occurrences=tuple(OpOccurrence.from_rank_key(member.occurrence_key) for member in item.members),
        ))
    alias_by_key = {item.kernel.occurrence_key: item for item in aliases}
    ranks = []
    emitted: set[OccurrenceKey] = set()
    for rank, kernels in plan.kernels_by_rank:
        result = []
        for kernel in kernels:
            occurrence = kernel.occurrence_key
            if occurrence in alias_by_key:
                continue
            if (contraction := by_member.get(occurrence)) is not None:
                kernel = contraction.kernel
                if kernel.occurrence_key in emitted:
                    continue
                emitted.add(kernel.occurrence_key)
            prefix = _occurrence_scope(occurrence)

            def dependency(dep: str, prefix: tuple[int, int, int] = prefix) -> str:
                key = (*prefix, dep)
                if key in by_member:
                    return by_member[key].kernel.occurrence_key[-1]
                return alias_by_key[key].producer_id if key in alias_by_key else dep

            def port_binding(port: TensorPortContract, prefix: tuple[int, int, int] = prefix) -> TensorPortContract:
                key = (*prefix, port.producer_op_id, port.producer_port_name)
                if key in port_map:
                    return replace(port, producer_op_id=port_map[key][0], producer_port_name=port_map[key][1])
                if alias := alias_by_key.get((*prefix, port.producer_op_id)):
                    return replace(port, producer_op_id=alias.producer_id, producer_port_name=alias.producer_port)
                return port

            data = tuple(dict.fromkeys(map(dependency, kernel.data_deps), True))
            control = tuple(dict.fromkeys(map(dependency, kernel.control_deps), True))
            inputs = tuple(map(port_binding, kernel.input_ports))
            result.append(replace(kernel, data_deps=data, control_deps=control, input_ports=inputs)
                          if (data, control, inputs) != (kernel.data_deps, kernel.control_deps, kernel.input_ports)
                          else kernel)
        ranks.append((rank, tuple(result)))
    _validate_physical_contraction_order(ranks)
    covered = {kernel.occurrence_key for _, kernels in ranks for kernel in kernels}
    sealed_regions = {key: program for key, program in plan.sealed_region_programs
                      if key in covered and key not in by_member}
    sealed_regions.update(regions)
    by_rank = tuple(ranks)
    lineage = {key: item.kernel.occurrence_key for key, item in by_member.items()}
    output_remap = {(member.occurrence_key, name): target
                    for item in contractions for (op_id, name), target in item.ports
                    for member in item.members if member.occurrence_key[-1] == op_id}
    demand = project_subgraph_demand(
        plan.subgraph_demand, plan.kernels_by_rank, by_rank,
        lineage_remap=lineage, output_remap=output_remap,
    )
    frozen = project_frozen_subgraph_demand(
        plan.pre_contraction_demand, plan.kernels_by_rank, by_rank, lineage_remap=lineage, output_remap=output_remap,
    )
    envelope = plan.execution_envelope
    if envelope.present:
        bound = envelope.value.with_port_bindings(plan.logical_graph_sha256, executable_port_bindings(by_rank))
        envelope = Slot.of(replace(
            bound, subgraph_demand_sha256=demand.value.ledger_sha256 if demand.present else "",
            pre_contraction_demand_sha256=frozen.value.ledger_sha256 if frozen.present else "",
        ))
    updated = replace(
        plan, kernels_by_rank=by_rank, execution_envelope=envelope,
        subgraph_demand=demand, pre_contraction_demand=frozen,
        structural_aliases=tuple(replace(
            witness, producer=lineage.get(witness.producer) or witness.producer,
            producer_port=output_remap.get((witness.producer, witness.producer_port)) or witness.producer_port,
        ) for witness in plan.structural_aliases),
        sealed_leaf_programs=tuple((key, program) for key, program in plan.sealed_leaf_programs
                                   if key in covered and key not in by_member),
        sealed_region_programs=tuple(sealed_regions.items()),
        capture_segments=tuple(item for item in plan.capture_segments if item[0] in covered),
        rewrite_plan_digest=canonical_sha256((
            plan.rewrite_plan_digest, tuple(regions), tuple(alias_by_key),
            tuple(tuple(kernel.kernel_sha256 for kernel in item.members) for item in contractions),
        )),
    )
    return updated, tuple(pipelines)


def _validate_physical_contraction_order(ranks: Sequence[tuple[int, tuple[PhysicalKernelOp, ...]]]) -> None:
    from graphlib import CycleError, TopologicalSorter

    sorter: TopologicalSorter[tuple[int, str]] = TopologicalSorter()
    for _, kernels in ranks:
        previous: dict[tuple[int, int, int, int], tuple[int, str]] = {}
        for kernel in kernels:
            replica, stage, rank, op_id = kernel.occurrence_key
            stream = replica, rank, stage, kernel.stream_id
            deps = tuple((replica, dep) for dep in (*kernel.data_deps, *kernel.control_deps))
            if stream in previous:
                deps = (*deps, previous[stream])
            key = replica, op_id
            sorter.add(key, *deps)
            previous[stream] = key
    try:
        tuple(sorter.static_order())
    except CycleError as exc:
        raise ModelingError("fuse_region_nonconvex_physical_schedule") from exc


def origin_step_executable(step: StepEvaluation) -> tuple[RankOps, ...]:
    """Read source declarations retained by the evaluated occurrence projection."""
    by_replica: dict[int, dict[str, OpSpec]] = {}
    for row in step.operators:
        if row.op_spec.present:
            spec = row.op_spec.value
            by_replica.setdefault(row.occurrence.replica, {}).setdefault(spec.op_id, spec)
    return tuple(RankOps(replica, tuple(ops.values())) for replica, ops in sorted(by_replica.items()))


def capture_physical_step(step: OriginStepEvaluation) -> PhysicalKernelPlan | None:
    """Bind exact-shape decode capture without rebuilding or padding the workload."""
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR

    plan = step.physical_plan
    envelope = plan.hardware_env.dispatch_envelope
    if not envelope.present or envelope.value.npugraph_issue_ms <= 0 or plan.capture_segments:
        return None
    # Capture selection consumes the sealed request geometry and invocation IDs.
    views = {
        replica: tuple(RequestView(v.request_id, v.q_len, v.context, v.samples, v.phase, padding=v.padding)
                       for v in requests)
        for replica, requests in plan.request_views.items()
    }
    if any(
        not requests or any(view.phase != "decode" or view.padding for view in requests)
        or len({view.q_len for view in requests}) != 1
        for requests in views.values()
    ):
        return None
    case = step.effective_case.value
    runtime = case.runtime
    essence = runtime.engine_feature_essence.value_or(EngineFeatureEssenceIR())
    policy = replace(essence.capture, mode="full", mode_by_phase=(("decode", "full"),),
                     bucket_sets=(), region_overrides=(), fallback_mode="piecewise",
                     eligibility="all_static_device_ops")
    runtime = replace(runtime, engine_feature_essence=Slot.of(replace(essence, capture=policy)))
    executable = tuple(replace(
        entry, ops=CanonicalOriginSpine.bind_capture_regions(entry.ops, views[entry.replica], runtime),
    ) for entry in origin_step_executable(step))
    ranks, segments = CanonicalOriginSpine.project_capture_regions(plan.kernels_by_rank, executable)
    if not segments:
        return None
    mutable_tasks = {
        (entry.replica, op.op_id) for entry in executable for op in entry.ops
        if op.capture_replay.requires_mutable_task_update.value_or(False)
    }
    by_rank = tuple((rank, tuple(
        replace(kernel, capture_eligibility=Slot.of(CaptureEligibility(
            True, kernel.capture_mode, "aclgraph_replay",
            requires_mutable_task_update=(kernel.occurrence_key[0], kernel.occurrence_key[-1]) in mutable_tasks,
        ))) if kernel.capture_mode != "eager" else kernel for kernel in kernels
    )) for rank, kernels in ranks)
    captured = replace(
        plan, kernels_by_rank=by_rank, capture_segments=segments,
        rewrite_plan_digest=canonical_sha256((plan.rewrite_plan_digest, segments)),
    )
    return CanonicalOriginSpine.bind_capture_replay(captured, case, executable)



def private_l2_trial(
    step: OriginStepEvaluation, *, allow_stream_fences: bool, deadline_mono: float | None = None,
) -> PhysicalKernelPlan:
    """Keep a private version in L2 through its sole reader under an ordered replay."""
    from mindie_agent.sim.ir.bindings import canonical_sha256

    plan = step.physical_plan
    hw = plan.hardware_env
    if hw.l2_service_bytes_per_s <= 0:
        return plan
    case = step.effective_case.value
    spine = CanonicalOriginSpine(case, primitive_table=CanonicalOriginSpine._replay_primitive_table(plan))
    dies = {die.rank: die for die in case.machine.dies}
    programs: dict[OccurrenceKey, LeafExecutionProgram] = {}
    sealed = {key for key, _ in (*plan.sealed_leaf_programs, *plan.sealed_region_programs)}
    ranks = []
    for rank, kernels in plan.kernels_by_rank:
        policy = dies[rank].physical_mechanisms.memory_hierarchy
        path = datapath_for_die(dies[rank])
        if not policy.write_allocate or not path.memory_access.present:
            ranks.append((rank, kernels))
            continue
        resident_pairs = {}
        ordered = _ordered_l2_windows(kernels) if not allow_stream_fences else None
        uses = Counter((port.producer_op_id, port.producer_port_name) for kernel in kernels for port in kernel.input_ports)
        for producer, consumer in pairwise(kernels):
            if (
                producer.occurrence_key in programs
                or producer.occurrence_key in sealed or consumer.occurrence_key in sealed
                or _occurrence_scope(producer.occurrence_key) != _occurrence_scope(consumer.occurrence_key)
                or (ordered is not None and producer.occurrence_key not in ordered)
                or producer.stream_id != consumer.stream_id
                or producer.spec.kind not in {"matrix", "vector_norm"} or consumer.spec.kind != "vector_norm"
                or len(producer.output_ports) != 1 or producer.hccl_group.present or consumer.hccl_group.present
            ):
                continue
            output, = producer.output_ports
            key = producer.occurrence_key[-1], output.port_name
            if uses[key] != 1:
                continue
            if not any(
                (port.producer_op_id, port.producer_port_name) == key and _port_signature(port) == _port_signature(output)
                for port in consumer.input_ports
            ):
                continue
            leaves = tuple(_search_leaf_source(kernel, spine, hw, deadline_mono) for kernel in (producer, consumer))
            if any(leaf.memory_delta.persistent_delta_bytes or leaf.total_work.aicpu_ms or leaf.total_work.hccl_bytes
                   or leaf.stream_overlap.wait_events or leaf.stream_overlap.signal_events for leaf in leaves):
                continue
            bound = compile_private_l2_edge(
                leaves[0], leaves[1], output.physical_bytes, usable_bytes=int(policy.effective_l2_bytes),
                memory_access=path.memory_access,
            )
            if bound.present:
                pair = producer.occurrence_key, consumer.occurrence_key
                programs.update(zip(pair, bound.value, strict=True))
                resident_pairs[pair[0]] = pair[1]
        ranks.append((rank, _order_private_l2_windows(kernels, resident_pairs) if allow_stream_fences else kernels))
    if not programs:
        return plan
    _validate_physical_contraction_order(ranks)
    return replace(
        plan, kernels_by_rank=tuple(ranks), sealed_leaf_programs=(*plan.sealed_leaf_programs, *programs.items()),
        rewrite_plan_digest=canonical_sha256((
            plan.rewrite_plan_digest, tuple((key, leaf.program_sha256) for key, leaf in programs.items()),
        )),
    )


def _order_private_l2_windows(
    kernels: Sequence[PhysicalKernelOp], pairs: Mapping[OccurrenceKey, OccurrenceKey],
) -> tuple[PhysicalKernelOp, ...]:
    """Keep foreign streams from evicting a version between its store and load."""
    tails: dict[tuple[tuple[int, int, int], int], str] = {}
    pending: dict[tuple[tuple[int, int, int], int], str] = {}
    result = []
    streams = {kernel.stream_id for kernel in kernels}
    consumers = frozenset(pairs.values())
    for kernel in kernels:
        key = kernel.occurrence_key
        domain = _occurrence_scope(key)
        stream = domain, kernel.stream_id
        predecessor = pending.pop(stream, None)
        fence: tuple[str, ...] = (predecessor,) if predecessor is not None else ()
        if key in pairs:
            fence += tuple(tail for (prefix, sid), tail in tails.items() if prefix == domain and sid != kernel.stream_id)
        if key in consumers:
            for sid in streams - {kernel.stream_id}:
                pending[domain, sid] = key[-1]
        if fence:
            kernel = replace(kernel, control_deps=tuple(dict.fromkeys((*kernel.control_deps, *fence), True)))
        tails[stream] = key[-1]
        result.append(kernel)
    return tuple(result)



def _ordered_l2_windows(kernels: Sequence[PhysicalKernelOp]) -> set[OccurrenceKey]:
    """Find adjacent windows already surrounded by dependency barriers to other streams."""
    if not has_foreign_l2_stream(kernels):
        return {
            producer.occurrence_key for producer, consumer in pairwise(kernels)
            if _occurrence_scope(producer.occurrence_key) == _occurrence_scope(consumer.occurrence_key)
        }
    parents: dict[OccurrenceKey, tuple[OccurrenceKey, ...]] = {}
    previous: dict[tuple[tuple[int, int, int], int], OccurrenceKey] = {}
    for kernel in kernels:
        key = kernel.occurrence_key
        stream = _occurrence_scope(key), kernel.stream_id
        deps = tuple((*_occurrence_scope(key), dependency) for dependency in (*kernel.data_deps, *kernel.control_deps))
        parents[key] = (*deps, previous[stream]) if stream in previous else deps
        previous[stream] = key

    def reaches(source: OccurrenceKey, target: OccurrenceKey) -> bool:
        pending = [target]
        seen = set()
        while pending:
            key = pending.pop()
            if key == source:
                return True
            if key not in seen:
                seen.add(key)
                pending.extend(parents.get(key, ()))
        return False

    previous.clear()
    following: defaultdict[tuple[tuple[int, int, int], int], list[OccurrenceKey]] = defaultdict(list)
    for kernel in reversed(kernels):
        following[_occurrence_scope(kernel.occurrence_key), kernel.stream_id].append(kernel.occurrence_key)
    ordered = set()
    for producer, consumer in pairwise(kernels):
        key, end = producer.occurrence_key, consumer.occurrence_key
        stream = _occurrence_scope(key), producer.stream_id
        following[stream].pop()
        previous[stream] = key
        if producer.stream_id != consumer.stream_id or _occurrence_scope(key) != _occurrence_scope(end):
            continue
        if (
            all(reaches(tail, key) for (domain, sid), tail in previous.items()
                if domain == _occurrence_scope(key) and sid != producer.stream_id)
            and all(reaches(end, rest[-1]) for (domain, sid), rest in following.items()
                    if domain == _occurrence_scope(key) and sid != producer.stream_id and rest)
        ):
            ordered.add(key)
    return ordered


def has_foreign_l2_stream(kernels: Sequence[PhysicalKernelOp]) -> bool:
    streams: dict[tuple[int, int, int], int] = {}
    for kernel in kernels:
        domain = _occurrence_scope(kernel.occurrence_key)
        if streams.setdefault(domain, kernel.stream_id) != kernel.stream_id:
            return True
    return False
