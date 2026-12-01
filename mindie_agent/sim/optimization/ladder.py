# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Five-level ladder, unified single-engine region search, and 4-stage Engine receipts.

[Role] Orchestrate framework + forward-witness CATLASS/DSL/FuseRegion searches on
  one immutable ``PrimitiveTable``, reconcile exact Stream-0 wall attribution
  via ``exposed_observer.attribute_stream0_intervals``, certify primal-dual
  lower bounds, run one-way post-hoc ABI attribution, and produce canonical
  4-stage ``EngineStepReceipt`` records.
[Invariants] Exact integer telescopes (0 ns error), disjoint Stream-0 wall-time
  ownership, bidirectional Equation 7 verification on all accepted ``FuseRegion``
  edits, one-way conserved post-hoc ABI attribution, and monotonic stage
  progression under ``monotonic_optimization``.
[Timeouts & Locks] Search is bounded by oracle budgets and caller trial limits;
  no module locks or external I/O.
[Side-Effect Policy] Read-only evaluation over immutable scenarios and plans.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite import StepCompiler
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.memory import ResidentGrantEntry, ResidentMemoryReceipt
from mindie_agent.sim.schema.scenario import BOUND_SCOPES, BoundScope, DualTrackBoundSummary
from mindie_agent.sim.schema.stack import StackTrack
from mindie_agent.sim.schema.step import (
    CaseInput,
    ComparisonPolicy,
    EngineStepReceipt,
    OpOccurrence,
    ReplayOptions,
    StageCommitStatus,
    StageId,
    StageReceipt,
    StepEvaluation,
    StepRequest,
)

from .abi_attribution import StageTransitionProvenance, attribute_ladder_witness_gains
from .contracts import CatlassKernelSpec, DslKernelSpec, FuseRegionSpec
from .dual_bound import (
    NS_PER_MS,
    DualSubgradientReport,
    OptimalityCertificate,
    _atomic_ops,
    _machine,
    _unique_ops,
    build_dual_inputs_from_scenario,
    certify_global_pre_lowering_bound,
    certify_lower_bound,
)
from .framework_solver import (
    DEFAULT_MAX_TRIALS,
    CandidateSearchStats,
    FrameworkSolveResult,
    _accepted,
    _field,
    _interleave,
    _resolved,
    _search_bases,
    _seed_plans,
    _step,
    _stream_candidates,
    _stream_plan,
    _TrialSearch,
    _verification,
    _wall,
    solve_framework,
)
from .fusion_witness import (
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
    WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
    WITNESS_FAMILY_MOE_BLOCK,
    WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
    WITNESS_FAMILY_SIBLING_PROJECTION,
    WitnessCandidate,
    WitnessRejection,
    _resolve_witness_memory_context,
    _WitnessCompileMemo,
    _WitnessMemoryCache,
    append_witness_operations,
    collect_rewrite_memory_grants,
    generate_forward_witness_candidates,
    materialize_candidate_workspace_grants,
    recompute_witness_memory_receipt,
)

Memory = CanonicalOriginSpine.Memory
ObservedInterval = CanonicalOriginSpine.ObservedInterval
attribute_stream0_intervals = CanonicalOriginSpine.attribute_stream0_intervals
parse_case = CanonicalOriginSpine.parse_case

if TYPE_CHECKING:
    from mindie_agent.sim.rewrite.oracle import FullPlanEvaluation, ScenarioDossier
    from mindie_agent.sim.rewrite.schema import RewritePlan
    from mindie_agent.sim.rewrite.verify import ShippingRegression, VerificationReceipt

FIVE_LEVEL_REPORT_SCHEMA = "mindie-sim.five-level-report/1"
SHIPPING_REGRESSION_TOLERANCE_NS = 1000
DEFAULT_LADDER_TRIALS = 16
_DEFAULT_REPLAY = ReplayOptions()
STEP_WAIT_REGION = "step:wait"
SHIPPING_OVERLAY = "shipping_overlay"
UNIFIED_REGION_STAGES = ("R1_algebraic_and_dsl", "R2_catlass", "R3_stream_retune")
_MAIN_STREAM_INDEX = 0
_AUX_STREAM_INDEX = 1
_COMM_STREAM_INDEX = 2

__all__ = (
    "FIVE_LEVEL_REPORT_SCHEMA",
    "UNIFIED_REGION_STAGES",
    "FiveLevelLadderMetrics",
    "RegionWallAttribution",
    "OrderedTelescopeStep",
    "LooMarginalImpact",
    "FiveLevelWaterfall",
    "FiveLevelReport",
    "UnifiedRegionSolveResult",
    "partition_step_wall_ns",
    "solve_unified_regions",
    "solve_five_level_ladder",
    "solve_target_step_receipt",
)


@dataclass(frozen=True, slots=True)
class FiveLevelLadderMetrics:
    l_star_lean_ns: int
    l_star_hw_ns: int | None
    a_star_dsl_ns: int
    a_star_framework_ns: int
    m_mainline_ns: int
    u_unmerge_ns: int
    delta_shipping_ns: int
    delta_framework_ns: int
    delta_operator_dsl_ns: int
    delta_optimality_gap_ns: int
    certified_gap_pct: float | None
    l_global_ns: int = 0
    bound_scope: BoundScope = "current_op"
    l_cur_ship_ns: int = 0
    l_cur_fused_ns: int = 0
    u_cur_ns: int = 0
    u_fused_ns: int = 0
    fusion_breakthrough_ns: int = 0

    def __post_init__(self) -> None:
        if self.bound_scope not in BOUND_SCOPES:
            raise ModelingError(f"ladder_metrics_bound_scope_invalid:{self.bound_scope!r}")


@dataclass(frozen=True, slots=True)
class RegionWallAttribution:
    region_id: str
    op_ids: tuple[str, ...]
    u_wall_ns: int
    m_wall_ns: int
    fw_wall_ns: int
    dsl_wall_ns: int
    occurrences: tuple[OpOccurrence, ...] = ()


@dataclass(frozen=True, slots=True)
class OrderedTelescopeStep:
    stage_id: str
    before_ns: int
    after_ns: int
    delta_ns: int
    plan_sha256: str
    before_plan_sha256: str = ""
    transition_kind: str = ""
    winning_edits: tuple[Any, ...] = ()
    winning_op_ids: tuple[str, ...] = ()
    winning_occurrence: str = ""
    winning_abi_id: str = ""


@dataclass(frozen=True, slots=True)
class LooMarginalImpact:
    edit_id: str
    opcode: str
    marginal_delta_ns: int


@dataclass(frozen=True, slots=True)
class FiveLevelWaterfall:
    ordered_telescope: tuple[OrderedTelescopeStep, ...]
    loo_impacts: tuple[LooMarginalImpact, ...]
    by_region: tuple[RegionWallAttribution, ...]
    reconciliation_ns: tuple[int, int, int, int]
    shipping_regression: ShippingRegression | None


@dataclass(frozen=True, slots=True)
class UnifiedRegionSolveResult:
    """Single-engine unified region search result (forward witnesses + CATLASS + DSL + stream)."""

    best_plan: RewritePlan
    best_eval: FullPlanEvaluation
    best_wall_ns: int
    catlass_specs: tuple[CatlassKernelSpec, ...]
    dsl_specs: tuple[DslKernelSpec, ...]
    fuse_specs: tuple[FuseRegionSpec, ...]
    stage_history: tuple[tuple[str, int, str], ...]
    tried_candidates: int
    search_stats: CandidateSearchStats = CandidateSearchStats()
    witness_rejections: tuple[WitnessRejection, ...] = ()
    memory_receipt: ResidentMemoryReceipt | None = None
    extra_workspace_grants: tuple[ResidentGrantEntry, ...] = ()
    stage_provenance: tuple[StageTransitionProvenance, ...] = ()


@dataclass(frozen=True, slots=True)
class FiveLevelReport:
    schema: Literal["mindie-sim.five-level-report/1"]
    scenario_digest: str
    ladder: FiveLevelLadderMetrics
    dual_certificate: OptimalityCertificate
    dual_subgradient: DualSubgradientReport
    waterfall: FiveLevelWaterfall
    framework_plan: RewritePlan
    dsl_plan: RewritePlan
    catlass_specs: tuple[CatlassKernelSpec, ...]
    dsl_specs: tuple[DslKernelSpec, ...]
    fuse_specs: tuple[FuseRegionSpec, ...]
    unmerge_eval: StepEvaluation
    mainline_eval: StepEvaluation
    framework_eval: StepEvaluation
    dsl_eval: StepEvaluation
    verification: VerificationReceipt
    global_dual_certificate: OptimalityCertificate
    global_dual_subgradient: DualSubgradientReport
    dual_track_bounds: DualTrackBoundSummary
    search_stats: CandidateSearchStats = CandidateSearchStats()
    primitive_coverage_gaps: tuple[str, ...] = ()
    witness_rejections: tuple[WitnessRejection, ...] = ()


def _occurrence_key(occurrence: OpOccurrence) -> tuple[int, int, int, str]:
    rank = -1 if occurrence.rank is None else occurrence.rank
    return occurrence.replica, occurrence.stage, rank, occurrence.op_id


def _occurrence_label(occurrence: OpOccurrence) -> str:
    replica, stage, rank, op_id = _occurrence_key(occurrence)
    return f"r{replica}.p{stage}.d{rank}:{op_id}"


def _stream_index_for_name(stream_name: str) -> int:
    low = str(stream_name or "main").strip().lower()
    if low == "main":
        return _MAIN_STREAM_INDEX
    if "comm" in low or "hccl" in low:
        return _COMM_STREAM_INDEX
    return _AUX_STREAM_INDEX


def _partition(eval_result: StepEvaluation) -> tuple[tuple[OpOccurrence | None, int], ...]:
    """Partition ``eval_result`` wall time via conserved ``attribute_stream0_intervals``."""
    wall = round(eval_result.span_ms * NS_PER_MS)
    if wall < 0:
        raise ValueError("step span must be nonnegative")
    if wall == 0:
        return ()

    occ_by_id: dict[str, OpOccurrence] = {}
    id_by_occ: dict[OpOccurrence, str] = {}
    intervals: list[ObservedInterval] = []
    rows_indexed: list[tuple[str, Any]] = []
    for idx, row in enumerate(eval_result.operators):
        if row.start_ms is None or row.end_ms is None:
            continue
        start_ns = min(wall, max(0, round(row.start_ms * NS_PER_MS)))
        end_ns = min(wall, max(start_ns, round(row.end_ms * NS_PER_MS)))
        key = str(idx)
        occ_by_id[key] = row.occurrence
        id_by_occ.setdefault(row.occurrence, key)
        rows_indexed.append((key, row))
        stream_name = str(row.stream or "main")
        intervals.append(ObservedInterval(
            occurrence_id=key,
            stream=stream_name,
            stream_index=_stream_index_for_name(stream_name),
            start_ns=start_ns,
            end_ns=end_ns,
            ordinal=int(row.ordinal),
            label=row.occurrence.op_id,
            replica=int(row.occurrence.replica),
        ))

    causal_preds: dict[str, tuple[str, ...]] = {}
    for key, row in rows_indexed:
        preds = tuple(id_by_occ[pred] for pred in row.predecessors if pred in id_by_occ)
        if preds:
            causal_preds[key] = preds

    exposure = attribute_stream0_intervals(
        intervals,
        start_ns=0,
        terminal_ns=wall,
        causal_preds=causal_preds or None,
    )
    out: list[tuple[OpOccurrence | None, int]] = []
    for key, duration in exposure.exposed_ns_by_op.items():
        if duration > 0:
            out.append((occ_by_id[key], int(duration)))
    if exposure.idle_or_wait_ns > 0:
        out.append((None, int(exposure.idle_or_wait_ns)))
    return tuple(out)


def partition_step_wall_ns(eval_result: StepEvaluation) -> tuple[tuple[str, int], ...]:
    """Attribute each interval once along the conserved Stream 0 exposure timeline."""
    wall_by_op: dict[str, int] = defaultdict(int)
    for owner, duration in _partition(eval_result):
        wall_by_op[STEP_WAIT_REGION if owner is None else owner.op_id] += duration
    return tuple(wall_by_op.items())


def _by_region(evaluations):
    parents: dict[tuple[int, int, int, str], tuple[int, int, int, str]] = {}
    occ_by_key: dict[tuple[int, int, int, str], OpOccurrence] = {}
    by_rep_stg_op: dict[tuple[int, int, str], list[tuple[int, int, int, str]]] = defaultdict(list)
    by_rep_op: dict[tuple[int, str], list[tuple[int, int, int, str]]] = defaultdict(list)

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parents[max(a, b)] = min(a, b)

    def register(occ: OpOccurrence) -> tuple[int, int, int, str]:
        key = _occurrence_key(occ)
        if key not in occ_by_key:
            occ_by_key[key] = occ
            by_rep_stg_op[key[0], key[1], key[3]].append(key)
            by_rep_op[key[0], key[3]].append(key)
        root(key)
        return key

    for evaluation in evaluations:
        for row in evaluation.operators:
            register(row.occurrence)

    for evaluation in evaluations:
        for pipeline in evaluation.pipelines:
            owner = register(pipeline.owner)
            if pipeline.member_occurrences:
                for member_occ in pipeline.member_occurrences:
                    join(owner, register(member_occ))
                continue
            rep, stg, rk, _ = owner
            for op_id in (*pipeline.member_op_ids, *pipeline.absorbed_source_op_ids):
                targets = (
                    [k for k in ((rep, stg, rk, op_id), (rep, stg, -1, op_id)) if k in occ_by_key]
                    if rk != -1 else []
                ) or by_rep_stg_op.get((rep, stg, op_id)) or by_rep_op.get((rep, op_id)) or ()
                for target in targets:
                    join(owner, target)

    member_occs: dict[tuple[int, int, int, str], list[OpOccurrence]] = defaultdict(list)
    for key in parents:
        member_occs[root(key)].append(occ_by_key[key])

    partitions = []
    for evaluation in evaluations:
        walls = defaultdict(int)
        for owner, duration in _partition(evaluation):
            region = None if owner is None else root(_occurrence_key(owner))
            walls[region] += duration
        partitions.append(walls)
    regions = []
    for (replica, stage, rank, op), occs in sorted(member_occs.items()):
        ordered = tuple(sorted(dict.fromkeys(occs), key=_occurrence_key))
        names = tuple(sorted({occ.op_id for occ in ordered}))
        regions.append(RegionWallAttribution(
            f"r{replica}.p{stage}.d{rank}:{op}", names,
            *(p[replica, stage, rank, op] for p in partitions),
            occurrences=ordered,
        ))
    if any(None in p for p in partitions):
        regions.append(RegionWallAttribution(STEP_WAIT_REGION, (), *(p[None] for p in partitions), occurrences=()))
    return tuple(regions)


def _ordered_telescope(mainline_ns, framework, dsl):
    before = mainline_ns
    ordered = []
    fw_hist = tuple(framework.stage_history)
    dsl_hist = tuple(dsl.stage_history)
    fw_prov = tuple(getattr(framework, "stage_provenance", ()) or ())
    dsl_prov = tuple(getattr(dsl, "stage_provenance", ()) or ())
    pairs = [
        (entry, fw_prov[idx] if idx < len(fw_prov) else None)
        for idx, entry in enumerate(fw_hist)
    ] + [
        (entry, dsl_prov[idx] if idx < len(dsl_prov) else None)
        for idx, entry in enumerate(dsl_hist)
    ]
    for (stage, after, digest), prov in pairs:
        if prov is not None and prov.stage_id == stage:
            ordered.append(
                OrderedTelescopeStep(
                    stage_id=stage,
                    before_ns=before,
                    after_ns=after,
                    delta_ns=before - after,
                    plan_sha256=digest,
                    before_plan_sha256=prov.before_plan_sha256,
                    transition_kind=prov.transition_kind,
                    winning_edits=prov.winning_edits,
                    winning_op_ids=prov.winning_op_ids,
                    winning_occurrence=prov.winning_occurrence,
                    winning_abi_id=prov.winning_abi_id,
                )
            )
        else:
            ordered.append(OrderedTelescopeStep(stage, before, after, before - after, digest))
        before = after
    assert before == dsl.best_wall_ns
    assert sum(step.delta_ns for step in ordered) == mainline_ns - dsl.best_wall_ns
    return tuple(ordered)


def _shipping_regression(verification, u, m):
    from mindie_agent.sim.rewrite.verify import ShippingRegression

    delta = m - u
    if delta <= SHIPPING_REGRESSION_TOLERANCE_NS:
        return None
    regression = getattr(verification, "shipping_regression", None)
    if regression is not None and regression.loo_culprits:
        return regression
    culprits = ((SHIPPING_OVERLAY, -delta),)
    if regression is not None:
        return replace(regression, loo_culprits=culprits)
    return ShippingRegression(
        delta_ns=delta, loo_culprits=culprits, baseline_u_ns=u, baseline_m_ns=m,
    )


def _shipping_overlay_loo(search, dossier, plan, wall, u, m):
    unmerge, mainline = _seed_plans(dossier)
    if (
        m == u
        or plan.base_graph_sha256 != mainline.base_graph_sha256
        or plan.base_graph_sha256 == unmerge.base_graph_sha256
    ):
        return ()
    rebased = replace(
        plan,
        base_graph_sha256=unmerge.base_graph_sha256,
        framing_sha256=unmerge.framing_sha256,
    )
    if not rebased.edits:
        without = u
    else:
        result = search.try_finalize(rebased)
        if result is None or not _accepted(result):
            return ()
        without = _wall(result)
    return (LooMarginalImpact(SHIPPING_OVERLAY, "ShippingOverlay", without - wall),)


def _candidate_requires_target_synthesis(operations: tuple[Any, ...]) -> bool:
    from mindie_agent.sim.rewrite.schema import FuseRegion, SelectTemplate

    for op in operations:
        if isinstance(op, SelectTemplate) and op.tier in {"K2", "K3"}:
            return True
        if isinstance(op, FuseRegion) and op.fusion_tier in {"K2_epilogue", "K3_dsl_pipeline"}:
            return True
    return False


def _candidate_op_ids(cand: WitnessCandidate) -> tuple[str, ...]:
    """Collect target atom op IDs owned by ``cand`` for workspace interval timing."""
    from mindie_agent.sim.rewrite.schema import FuseRegion, SelectTemplate

    op_ids: list[str] = []
    for operation in cand.operations:
        if isinstance(operation, FuseRegion):
            op_ids.extend(ref.id for ref in operation.members if ref.kind == "atom")
        elif isinstance(operation, SelectTemplate) and operation.target.kind == "atom":
            op_ids.append(operation.target.id)
    return tuple(dict.fromkeys(op_ids))


def _build_plan_candidate_workspace_grants(
    records: tuple[tuple[WitnessCandidate, tuple[str, ...]], ...],
    region_summaries: tuple[Any, ...],
    step_eval: StepEvaluation,
    *,
    case: Any = None,
) -> tuple[tuple[ResidentGrantEntry, ...], WitnessRejection | None]:
    """Delegate candidate HBM workspace grant materialization to the single placed materializer."""
    return materialize_candidate_workspace_grants(records, region_summaries, step_eval, case=case)


class _MemoryGatedTrialSearch(_TrialSearch):
    """``_TrialSearch`` subclass enforcing dynamic ``ResidentMemoryReceipt`` HBM admission before frontier update."""

    def __init__(
        self,
        dossier,
        max_trials: int,
        *,
        workspace_records_by_plan: dict[str, tuple[tuple[WitnessCandidate, tuple[str, ...]], ...]],
        memory_receipt_by_plan: dict[str, ResidentMemoryReceipt],
        extra_grants_by_plan: dict[str, tuple[ResidentGrantEntry, ...]],
        witness_rejections: list[WitnessRejection],
        dual_program=None,
        event_dag=None,
        dual_certificate=None,
    ) -> None:
        super().__init__(
            dossier,
            max_trials,
            dual_program=dual_program,
            event_dag=event_dag,
            dual_certificate=dual_certificate,
        )
        self._workspace_records_by_plan = workspace_records_by_plan
        self._memory_receipt_by_plan = memory_receipt_by_plan
        self._extra_grants_by_plan = extra_grants_by_plan
        self._witness_rejections = witness_rejections
        self._memory_context_cache = _WitnessMemoryCache()

    def memory_context_for(
        self,
        scen: Any,
        lowered_views: Mapping[int, Any] | None,
    ) -> tuple[Memory, ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]]:
        return _resolve_witness_memory_context(
            self._memory_context_cache,
            scen.case,
            scen.step,
            lowered_views,
            occurrence="unified_region_base",
        )

    def resolve_best_receipt(
        self,
        best_digest: str,
        best_extra_grants: tuple[ResidentGrantEntry, ...],
    ) -> ResidentMemoryReceipt | None:
        from mindie_agent.sim.rewrite.oracle import _baseline

        cached = self._memory_receipt_by_plan.get(best_digest)
        if cached is not None or self.best_eval is None:
            return cached
        best_scen = _baseline(self.handle, self.best_plan).scenario
        best_views = getattr(getattr(getattr(best_scen, "atomic_step", None), "graph", None), "request_views", None)
        best_mem, best_base_receipt, best_grants_cache = self.memory_context_for(best_scen, best_views)
        receipt, _ = recompute_witness_memory_receipt(
            best_scen.case,
            best_scen.step,
            plan=self.best_plan,
            applied=self.best_eval.applied,
            region_summaries=self.best_eval.region_summaries,
            step_eval=self.best_eval.step_eval,
            extra_grants=best_extra_grants,
            lowered_views=best_views,
            candidate_id=best_digest,
            occurrence="unified_region_best",
            memory_model=best_mem,
            base_receipt=best_base_receipt,
            receipt_cache=best_grants_cache,
        )
        return receipt

    def finalize(self, plan):
        from mindie_agent.sim.rewrite.oracle import _baseline
        from mindie_agent.sim.rewrite.schema import plan_sha256

        result = super().finalize(plan)
        if result is None or not _accepted(result):
            return result
        digest = plan_sha256(plan)
        records = self._workspace_records_by_plan.get(digest, ())
        scen = _baseline(self.handle, plan).scenario
        lowered_views = getattr(getattr(getattr(scen, "atomic_step", None), "graph", None), "request_views", None)
        cand_grants, place_rej = _build_plan_candidate_workspace_grants(
            records, tuple(getattr(result, "region_summaries", ())), result.step_eval, case=scen.case,
        )
        if place_rej is not None:
            self._witness_rejections.append(place_rej)
            self.rejected += 1
            raise ModelingError(f"{place_rej.reason}:{place_rej.detail}")
        last_cand = records[-1][0] if records else None
        mem_model, base_receipt, grants_cache = self.memory_context_for(scen, lowered_views)
        receipt, oom_rej = recompute_witness_memory_receipt(
            scen.case,
            scen.step,
            plan=plan,
            applied=result.applied,
            region_summaries=result.region_summaries,
            step_eval=result.step_eval,
            extra_grants=cand_grants,
            lowered_views=lowered_views,
            candidate_id=last_cand.candidate_id if last_cand is not None else digest,
            family=last_cand.family if last_cand is not None else "",
            region_ids=last_cand.region_ids if last_cand is not None else (),
            occurrence="unified_region_candidate",
            memory_model=mem_model,
            base_receipt=base_receipt,
            receipt_cache=grants_cache,
        )
        if oom_rej is not None:
            self._witness_rejections.append(oom_rej)
            self.rejected += 1
            raise ModelingError(f"{oom_rej.reason}:{oom_rej.detail}")
        self._memory_receipt_by_plan[digest] = receipt
        self._extra_grants_by_plan[digest] = cand_grants
        return result


def _placed_datapaths_for_scenario(scenario: Any) -> dict[tuple[int, int], DatapathCapabilitySpec]:
    """Derive per-``(replica, stage)`` datapaths from ``PhysicalRankMap.stage_ranks`` & ``die_for_rank``."""
    placed_dps: dict[tuple[int, int], DatapathCapabilitySpec] = {}
    mach = _machine(scenario)
    parallel = getattr(getattr(getattr(scenario, "case", None), "runtime", None), "parallel", None)
    if mach is None or parallel is None or not getattr(mach, "dies", ()):
        return placed_dps
    try:
        placement = mach.validate_placement(parallel)
    except ModelingError:
        return placed_dps
    total_reps = max(1, int(parallel.external_dp) * int(parallel.dp))
    for rep in range(total_reps):
        for stg in range(max(1, int(parallel.pp))):
            stage_ranks = placement.stage_ranks(rep, stg)
            if stage_ranks:
                placed_dps[(rep, stg)] = datapath_for_die(placement.die_for_rank(stage_ranks[0]))
    return placed_dps


def solve_unified_regions(
    dossier: ScenarioDossier,
    fw_result: FrameworkSolveResult,
    *,
    dual_report: DualSubgradientReport | None = None,
    dual_program=None,
    event_dag=None,
    dual_certificate=None,
    max_trials: int = DEFAULT_MAX_TRIALS,
    allow_target_synthesis: bool = True,
) -> UnifiedRegionSolveResult:
    """[Cohesive-Pipeline] Unified single-engine region search driven 100% forward from ``fusion_witness``."""
    del dual_report
    from mindie_agent.sim.rewrite.schema import OpRef, plan_sha256

    all_witness_rejections: list[WitnessRejection] = []
    forward_specs_by_plan: dict[str, tuple[CatlassKernelSpec | DslKernelSpec | FuseRegionSpec, ...]] = {}
    workspace_records_by_plan: dict[str, tuple[tuple[WitnessCandidate, tuple[str, ...]], ...]] = {}
    memory_receipt_by_plan: dict[str, ResidentMemoryReceipt] = {}
    extra_grants_by_plan: dict[str, tuple[ResidentGrantEntry, ...]] = {}
    compile_memo = _WitnessCompileMemo()

    search = _MemoryGatedTrialSearch(
        dossier,
        max_trials,
        workspace_records_by_plan=workspace_records_by_plan,
        memory_receipt_by_plan=memory_receipt_by_plan,
        extra_grants_by_plan=extra_grants_by_plan,
        witness_rejections=all_witness_rejections,
        dual_program=dual_program,
        event_dag=event_dag,
        dual_certificate=dual_certificate,
    )
    search.seed(fw_result.best_plan, fw_result.best_eval)

    def _record_plan_state(
        base_plan: RewritePlan,
        cand_plan: RewritePlan,
        extra_specs: tuple[CatlassKernelSpec | DslKernelSpec | FuseRegionSpec, ...] = (),
        cand: WitnessCandidate | None = None,
    ) -> None:
        base_digest = plan_sha256(base_plan)
        cand_digest = plan_sha256(cand_plan)
        inherited_specs = forward_specs_by_plan.get(base_digest, ())
        if inherited_specs or extra_specs:
            forward_specs_by_plan[cand_digest] = tuple(dict.fromkeys((*inherited_specs, *extra_specs)))
        inherited_ws = workspace_records_by_plan.get(base_digest, ())
        added_ws = ((cand, _candidate_op_ids(cand)),) if cand is not None else ()
        if inherited_ws or added_ws:
            workspace_records_by_plan[cand_digest] = inherited_ws + added_ws

    def candidates(base, scenario, index: int, stage: str):
        ops = _unique_ops(op for _, op in _atomic_ops(scenario))
        paths = tuple(datapath_for_die(device) for device in getattr(_machine(scenario), "dies", ()))
        if index == len(UNIFIED_REGION_STAGES) - 1:
            _, evaluation = search.frontier.get(base.base_graph_sha256, (base, None))
            applied = getattr(evaluation, "applied_plan", getattr(evaluation, "applied", None))
            placed_ops = _unique_ops(applied.executable) if applied is not None else ops
            atomic_ids = {op.op_id for op in ops}
            handles = ()
            if applied is not None:
                handles = tuple(
                    (op_id, OpRef("result_of", edit_id))
                    for edit_id, output in applied.handles
                    for op_id in output
                    if len(output) == 1 and op_id not in atomic_ids
                )
            stream_iter = _stream_candidates(scenario, placed_ops, handles)
            first = next(stream_iter, None)
            search.note_eligible(1 if first is not None else 0)
            if first is not None:
                first_plan = _stream_plan(base, stage, first)
                _record_plan_state(base, first_plan)
                yield first_plan
                for operation in stream_iter:
                    next_plan = _stream_plan(base, stage, operation)
                    _record_plan_state(base, next_plan)
                    yield next_plan
            return
        if not paths:
            return
        placed_dps = _placed_datapaths_for_scenario(scenario)
        primary_dp = next(iter(placed_dps.values()), paths[0])
        aic, aiv = min(p.aic_count for p in paths), min(p.aiv_count for p in paths)
        bottlenecks = dict(getattr(dossier, "bottleneck_ops", ()))
        families = (
            (
                WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
                WITNESS_FAMILY_MOE_BLOCK,
                WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
                WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
            )
            if index == 0
            else (WITNESS_FAMILY_SIBLING_PROJECTION,)
        )
        fw_cands, fw_rejs = generate_forward_witness_candidates(
            scenario,
            datapath=primary_dp,
            aic_budget=aic,
            aiv_budget=aiv,
            families=families,
            bottleneck_ops=bottlenecks,
            placed_datapaths=placed_dps or None,
            compile_memo=compile_memo,
        )
        all_witness_rejections.extend(fw_rejs)
        eligible = (
            fw_cands
            if allow_target_synthesis
            else tuple(c for c in fw_cands if not _candidate_requires_target_synthesis(c.operations))
        )
        search.note_eligible(len(eligible))
        for cand in eligible:
            cand_plan = append_witness_operations(base, stage, cand.operations)
            added_specs = tuple(
                spec for spec in (cand.catlass_spec, cand.dsl_spec, cand.fuse_spec) if spec is not None
            )
            _record_plan_state(base, cand_plan, added_specs, cand=cand)
            yield cand_plan

    for index, stage in enumerate(UNIFIED_REGION_STAGES):
        limit = search.remaining // (len(UNIFIED_REGION_STAGES) - index)
        bases = tuple(_search_bases(dossier, search))
        search.stage(
            stage,
            _interleave(candidates(base, scenario, index, stage) for base, scenario in bases),
            limit,
        )

    best_digest = plan_sha256(search.best_plan)
    best_extra_grants = extra_grants_by_plan.get(best_digest, ())
    best_receipt = search.resolve_best_receipt(best_digest, best_extra_grants)
    specs = list(dict.fromkeys(summary.spec for summary in getattr(search.best_eval, "region_summaries", ())))
    for matched_spec in forward_specs_by_plan.get(best_digest, ()):
        if matched_spec not in specs:
            specs.append(matched_spec)
    return UnifiedRegionSolveResult(
        best_plan=search.best_plan,
        best_eval=search.best_eval,
        best_wall_ns=_wall(search.best_eval),
        catlass_specs=tuple(s for s in specs if isinstance(s, CatlassKernelSpec)),
        dsl_specs=tuple(s for s in specs if isinstance(s, DslKernelSpec)),
        fuse_specs=tuple(s for s in specs if isinstance(s, FuseRegionSpec)),
        stage_history=tuple(search.history),
        tried_candidates=search.tried,
        search_stats=search.stats(),
        witness_rejections=tuple(dict.fromkeys(all_witness_rejections)),
        memory_receipt=best_receipt,
        extra_workspace_grants=best_extra_grants,
        stage_provenance=tuple(search.provenance),
    )


_RECURRENT_WY_ATTN_KINDS = frozenset({"kda", "gdn"})
_WY_CUBE_VERIFY_ABI = "aclnnRecurrentGatedDeltaRuleWyCubeVerify"
_WY_SYNTH_MAX_TRIALS = 2
_WY_FAST_PROBE_TRIAL_LIMIT = 1


def _case_supports_recurrent_wy_target(case: Case, request: StepRequest) -> bool:
    """Return True when speculative decode has AIC Cube units and KDA/GDN layers."""
    if str(request.phase or "").strip().lower() != "decode":
        return False
    if not any(int(getattr(d, "compute_units", 0) or 0) > 0 for d in case.machine.dies):
        return False
    rt_meta = dict(case.runtime.metadata) if case.runtime.metadata else {}
    speculative = (
        int(request.tokens or 0) > 1
        or any(int(getattr(r, "q_len", 1) or 1) > 1 for r in (request.requests or ()))
        or int(rt_meta.get("draft_proposal_tokens", 0) or 0) > 0
        or getattr(case.runtime, "dspark", None) is not None
    )
    if not speculative:
        return False
    if str(getattr(case.model, "attention", "") or "").strip().lower() in _RECURRENT_WY_ATTN_KINDS:
        return True
    return any(
        str(getattr(lp, "attention", "") or "").strip().lower() in _RECURRENT_WY_ATTN_KINDS
        for lp in case.model.layer_plans
    )


def _with_recurrent_wy_flags(case: Case, *, enabled: bool) -> Case:
    """Toggle target-track WY Cube verify + async RecoverSSM commit on ``case``."""
    meta = copy.deepcopy(dict(case.runtime.metadata)) if case.runtime.metadata else {}
    if not enabled:
        if not (meta.get("wy_cube_speculative_verify") or meta.get("async_recover_ssm_commit")):
            return case
        meta["wy_cube_speculative_verify"] = False
        meta["async_recover_ssm_commit"] = False
        return replace(case, runtime=replace(case.runtime, metadata=tuple(meta.items())))
    meta["recover_ssm"] = True
    meta["wy_cube_speculative_verify"] = True
    meta["async_recover_ssm_commit"] = True
    meta["feature_track"] = "target"
    return replace(
        case,
        runtime=replace(case.runtime, recover_ssm=True, metadata=tuple(meta.items())),
    )


def _synthesize_recurrent_wy_target(
    eff_case: Case,
    request: StepRequest,
    *,
    eff_stack_id: str,
    replay: ReplayOptions,
    budget: Any,
    eff_spine: Any,
    primitives: Any,
    primitive_table: PrimitiveTable | None,
    allow_unbound_formula: bool,
    max_trials: int,
    framework_seed: FrameworkSolveResult | None = None,
) -> tuple[Any, Any] | None:
    """Evaluate target-track WY Cube verify + async RecoverSSM commit candidate dossier."""
    from mindie_agent.sim.rewrite.oracle import ScenarioRequest, finalize_plan, prepare_scenario

    if eff_stack_id.strip().lower() == "raw-eager":
        return None
    if not _case_supports_recurrent_wy_target(eff_case, request):
        return None
    target_case = _with_recurrent_wy_flags(eff_case, enabled=True)
    target_dossier = prepare_scenario(
        ScenarioRequest(target_case, request, eff_stack_id, replay, primitive_table=primitive_table),
        budget=budget,
        spine=eff_spine,
        primitives=primitives,
        primitive_table=primitive_table,
        allow_unbound_formula=bool(allow_unbound_formula),
    )
    seed_u_eval = _field(target_dossier, "unmerge_eval", "unmerge")
    seed_m_eval = _field(target_dossier, "mainline_eval", "mainline")
    seed_u_ns = _wall(seed_u_eval)
    seed_m_ns = _wall(seed_m_eval)
    _, best_plan = _seed_plans(target_dossier)
    best_eval = finalize_plan(
        target_dossier.handle, best_plan, budget=budget,
        allow_unbound_formula=bool(allow_unbound_formula),
    )
    best_ns = _wall(best_eval)
    if framework_seed is not None and framework_seed.best_plan.edits:
        try:
            seeded_eval = finalize_plan(
                target_dossier.handle, framework_seed.best_plan, budget=budget,
                allow_unbound_formula=bool(allow_unbound_formula),
            )
        except TimeoutError:
            raise
        except (ModelingError, ValueError, KeyError):
            seeded_eval = None
        if seeded_eval is not None and _accepted(seeded_eval) and (
            not _accepted(best_eval) or _wall(seeded_eval) <= best_ns
        ):
            best_plan = framework_seed.best_plan
            best_eval = seeded_eval
            best_ns = _wall(seeded_eval)
    from mindie_agent.sim.rewrite.schema import plan_sha256

    wy_ops = tuple(
        op.op_id
        for _, op in _atomic_ops(_resolved(target_dossier))
        if "linear" in op.family or "recurrent" in op.family or "gdn" in op.family or "kda" in op.family
    )
    wy_digest = plan_sha256(best_plan)
    fw_before_ns = framework_seed.best_wall_ns if framework_seed is not None else seed_m_ns
    fw_before_digest = plan_sha256(framework_seed.best_plan) if framework_seed is not None else ""
    wy_prov = StageTransitionProvenance(
        stage_id="WY_seed",
        before_ns=fw_before_ns,
        after_ns=best_ns,
        before_plan_sha256=fw_before_digest,
        after_plan_sha256=wy_digest,
        transition_kind="wy_cube_verify",
        winning_edits=(),
        winning_op_ids=wy_ops,
        winning_occurrence=wy_ops[0] if wy_ops else "",
        winning_abi_id=_WY_CUBE_VERIFY_ABI,
    )
    wy_hist_entry = ("WY_seed", best_ns, wy_digest)
    t_fw = FrameworkSolveResult(
        best_plan=best_plan,
        best_eval=best_eval,
        best_wall_ns=best_ns,
        seed_u_ns=seed_u_ns,
        seed_m_ns=seed_m_ns,
        stage_history=(wy_hist_entry,),
        loo_impacts=(),
        tried_candidates=1,
        stage_provenance=(wy_prov,),
    )
    if int(max_trials) <= _WY_FAST_PROBE_TRIAL_LIMIT:
        if not _accepted(best_eval):
            return None
        return target_dossier, UnifiedRegionSolveResult(
            best_plan=best_plan,
            best_eval=best_eval,
            best_wall_ns=best_ns,
            catlass_specs=(),
            dsl_specs=(),
            fuse_specs=(),
            stage_history=(wy_hist_entry,),
            tried_candidates=1,
            stage_provenance=(wy_prov,),
        )
    t_pricing = _build_stage_pricing(
        _resolved(target_dossier),
        primitive_table=_resolve_effective_primitive_table(target_dossier, primitive_table),
    )
    t_unified = solve_unified_regions(
        target_dossier,
        t_fw,
        dual_report=t_pricing,
        max_trials=min(int(max_trials), _WY_SYNTH_MAX_TRIALS),
        allow_target_synthesis=True,
    )
    if not _accepted(t_unified.best_eval):
        return None
    t_unified = replace(
        t_unified,
        stage_history=(wy_hist_entry, *t_unified.stage_history),
        stage_provenance=(wy_prov, *t_unified.stage_provenance),
    )
    return target_dossier, t_unified


def _resolve_effective_primitive_table(dossier: Any, explicit_table: Any) -> PrimitiveTable | None:
    if explicit_table is False:
        return None
    bindings = getattr(getattr(getattr(dossier, "handle", None), "evaluation_context", None), "bindings", None)
    table = explicit_table if explicit_table is not None else getattr(bindings, "primitive_table", None)
    if table is not None and not isinstance(table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(table).__name__}")
    return table


def solve_five_level_ladder(
    case,
    request: StepRequest,
    *,
    spine: StepCompiler | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives=None,
    primitive_table: PrimitiveTable | None = None,
    stack_id: str | None = None,
    max_trials: int = DEFAULT_LADDER_TRIALS,
    allow_unbound_formula: bool = False,
) -> FiveLevelReport:
    """[Cohesive-Pipeline] Solve the five-level Primal-Dual optimization ladder and synthesize Stage-3 targets."""
    from mindie_agent.sim.rewrite.oracle import (
        EvalBudget,
        ScenarioRequest,
        _baseline,
        prepare_scenario,
    )
    from mindie_agent.sim.rewrite.verify import SoundnessInversionError

    base_case = _with_recurrent_wy_flags(parse_case(case), enabled=False)
    eval_budget = EvalBudget(deadline_mono=replay.deadline_mono)
    scenario_request = ScenarioRequest(base_case, request, stack_id or "", replay, primitive_table=primitive_table)
    dossier = prepare_scenario(
        scenario_request,
        budget=eval_budget,
        spine=spine,
        primitives=primitives,
        primitive_table=primitive_table,
        allow_unbound_formula=bool(allow_unbound_formula),
    )
    eff_pt = _resolve_effective_primitive_table(dossier, primitive_table)
    if eff_pt is None:
        raise ModelingError("dual_cert_primitive_table_required")
    eff_rate_mode = "certified_upper_capacity"
    scenario = _resolved(dossier)
    eff_case, eff_stack_id = scenario.case, scenario.stack_id
    pricing = _build_stage_pricing(scenario, primitive_table=eff_pt)
    framework = solve_framework(dossier, dual_report=pricing, max_trials=max_trials)
    dsl = solve_unified_regions(
        dossier,
        framework,
        dual_report=pricing,
        max_trials=max_trials,
        allow_target_synthesis=True,
    )
    dsl_dossier = dossier
    wy_cand = _synthesize_recurrent_wy_target(
        eff_case,
        request,
        eff_stack_id=eff_stack_id,
        replay=replay,
        budget=eval_budget,
        eff_spine=spine,
        primitives=primitives,
        primitive_table=eff_pt,
        allow_unbound_formula=allow_unbound_formula,
        max_trials=max_trials,
        framework_seed=framework,
    )
    if wy_cand is not None and wy_cand[1].best_wall_ns < dsl.best_wall_ns:
        dsl_dossier, dsl = wy_cand

    from mindie_agent.sim.rewrite.schema import FuseRegion, HoistOrDeduplicate

    origin_scenario = _baseline(dossier.handle, dossier.unmerge_plan).scenario
    resolved = _baseline(dsl_dossier.handle, dsl.best_plan).scenario
    binding = dict(applied=dsl.best_eval.applied, region_summaries=dsl.best_eval.region_summaries)
    program, dag, names = build_dual_inputs_from_scenario(
        resolved, primitive_table=eff_pt, rate_mode=eff_rate_mode,
        semantic_origin=origin_scenario, **binding,
    )
    certificate, subgradient = certify_lower_bound(program, dag)
    names_by_index = dict(zip(subgradient.resource_names, names, strict=False))
    subgradient = replace(
        subgradient,
        resource_names=names,
        tight_resources=tuple(names_by_index[name] for name in subgradient.tight_resources),
    )
    lower_bound = certificate.l_star_lean_ns
    hw_bound = lower_bound if eff_pt is not None else None
    ship_scenario = _baseline(dossier.handle, dossier.mainline_plan).scenario
    global_cert, global_subgrad = certify_global_pre_lowering_bound(
        origin_scenario, primitive_table=eff_pt, rate_mode=eff_rate_mode,
    )
    if resolved is ship_scenario and not dsl.best_plan.edits and not dsl.best_eval.region_summaries:
        l_cur_ship = lower_bound
    else:
        ship_prog, ship_dag, _ = build_dual_inputs_from_scenario(
            ship_scenario, primitive_table=eff_pt, rate_mode=eff_rate_mode,
            semantic_origin=origin_scenario,
        )
        l_cur_ship = certify_lower_bound(ship_prog, ship_dag)[0].l_star_lean_ns
    l_global = global_cert.l_star_lean_ns

    u, m = framework.seed_u_ns, framework.seed_m_ns
    a_fw, a_dsl = framework.best_wall_ns, dsl.best_wall_ns
    fw_keeps_ship_cuts = (
        framework.best_plan.base_graph_sha256 == dossier.mainline_plan.base_graph_sha256
        and not any(isinstance(edit.operation, (FuseRegion, HoistOrDeduplicate)) for edit in framework.best_plan.edits)
    )
    u_cur_ns = a_fw if fw_keeps_ship_cuts else m

    if not (0 <= l_global <= l_cur_ship <= u_cur_ns <= m) or (m > 0 and l_global <= 0):
        raise SoundnessInversionError(
            f"theorem1_left_track_violated: l_global={l_global}, l_cur_ship={l_cur_ship}, "
            f"u_cur={u_cur_ns}, t_sim={m}"
        )
    if not (0 <= l_global <= lower_bound <= a_dsl <= a_fw <= min(m, u)) or a_dsl > u_cur_ns:
        raise SoundnessInversionError(
            f"five-level chain violated: l_global={l_global}, lower={lower_bound}, dsl={a_dsl}, "
            f"framework={a_fw}, u_cur={u_cur_ns}, mainline={m}, unmerge={u}"
        )
    ordered_telescope = _ordered_telescope(m, framework, dsl)
    from mindie_agent.sim.backends.abi_registry import default_abi_registry

    attributions = attribute_ladder_witness_gains(
        ordered_telescope=ordered_telescope,
        ship_scenario=ship_scenario,
        resolved_scenario=resolved,
        mainline_step=_step(_field(dossier, "mainline_eval", "mainline")),
        framework_plan=framework.best_plan,
        dsl_plan=dsl.best_plan,
        t_sim_ns=m,
        u_fused_ns=a_dsl,
        abi_registry=default_abi_registry(),
    )
    dual_track_bounds = DualTrackBoundSummary(
        t_sim_ns=m,
        l_global_ns=l_global,
        l_cur_ship_ns=l_cur_ship,
        l_cur_fused_ns=lower_bound,
        u_cur_ns=u_cur_ns,
        u_fused_ns=a_dsl,
        bound_scope="global_pre_lowering",
        attributions=attributions,
    )
    deltas = (u - m, m - a_fw, a_fw - a_dsl, a_dsl - lower_bound)
    assert sum(deltas) == u - lower_bound
    metrics = FiveLevelLadderMetrics(
        lower_bound,
        hw_bound,
        a_dsl,
        a_fw,
        m,
        u,
        *deltas,
        (100 * deltas[-1] / lower_bound) if lower_bound else None,
        l_global_ns=l_global,
        bound_scope="current_op",
        l_cur_ship_ns=l_cur_ship,
        l_cur_fused_ns=lower_bound,
        u_cur_ns=u_cur_ns,
        u_fused_ns=a_dsl,
        fusion_breakthrough_ns=dual_track_bounds.fusion_breakthrough_ns,
    )

    evaluations = tuple(
        replace(ev, stack_id=ev.stack_id or eff_stack_id)
        for ev in (
            _step(_field(dossier, "unmerge_eval", "unmerge")),
            _step(_field(dossier, "mainline_eval", "mainline")),
            _step(framework.best_eval),
            _step(dsl.best_eval),
        )
    )
    regions = _by_region(evaluations)
    reconciliation = tuple(
        sum(getattr(region, name) for region in regions) - wall
        for name, wall in zip(("u_wall_ns", "m_wall_ns", "fw_wall_ns", "dsl_wall_ns"), (u, m, a_fw, a_dsl), strict=False)
    )
    if any(abs(gap) > SHIPPING_REGRESSION_TOLERANCE_NS for gap in reconciliation):
        raise ValueError(f"region wall attribution does not reconcile: {reconciliation}")

    verification = _verification(dsl.best_eval)
    plan = dsl.best_plan
    loo_budget = min(len(plan.edits), max(1, int(max_trials))) if plan.edits else 0
    search = _TrialSearch(dsl_dossier, loo_budget)
    search.seed(plan, dsl.best_eval)
    regression = _shipping_regression(verification, u, m)
    if regression is not None and verification is not None:
        verification = replace(verification, shipping_regression=regression)
    impacts = framework.loo_impacts if plan == framework.best_plan else ()
    if len(impacts) < loo_budget:
        impacts = search.loo(plan, a_dsl, search.remaining)
    opcodes = {edit.edit_id: type(edit.operation).__name__ for edit in plan.edits}
    loo = tuple(LooMarginalImpact(edit_id, opcodes[edit_id], impact) for edit_id, impact in impacts)
    loo += _shipping_overlay_loo(search, dossier, plan, a_dsl, u, m)
    waterfall = FiveLevelWaterfall(
        ordered_telescope,
        loo,
        regions,
        reconciliation,
        regression,
    )
    digest = getattr(dossier, "scenario_digest", None)
    if digest is None:
        digest = _field(_field(dossier, "handle", "scenario"), "scenario_digest", "digest")
    combined_stats = framework.search_stats.merge(dsl.search_stats)
    eval_ctx = getattr(getattr(dossier, "handle", None), "evaluation_context", None)
    bindings = getattr(eval_ctx, "bindings", None)
    coverage_gaps = tuple(bindings.primitive_coverage_gaps) if bindings is not None else ()
    return FiveLevelReport(
        FIVE_LEVEL_REPORT_SCHEMA,
        digest,
        metrics,
        certificate,
        subgradient,
        waterfall,
        framework.best_plan,
        dsl.best_plan,
        dsl.catlass_specs,
        dsl.dsl_specs,
        dsl.fuse_specs,
        *evaluations,
        verification,
        search_stats=combined_stats,
        primitive_coverage_gaps=coverage_gaps,
        global_dual_certificate=global_cert,
        global_dual_subgradient=global_subgrad,
        dual_track_bounds=dual_track_bounds,
        witness_rejections=dsl.witness_rejections,
    )


def _resolve_primitive_table_digest(handle: Any, case: Case, explicit_table: Any) -> str:
    from mindie_agent.sim.rewrite import primitive_table_digest_token

    eval_ctx = getattr(handle, "evaluation_context", None)
    table = (
        getattr(getattr(eval_ctx, "bindings", None), "primitive_table", None)
        or getattr(getattr(eval_ctx, "cost", None), "primitives", None)
        or getattr(eval_ctx, "primitive_table", None)
        or explicit_table
    )
    if isinstance(table, PrimitiveTable):
        return table.canonical_envelope_sha256()
    val = getattr(table, "envelope_sha256", None) or getattr(table, "digest", None)
    if isinstance(val, str) and val.strip():
        return val.strip()
    token = primitive_table_digest_token(table)
    sku = str(getattr(case.machine, "sku", "") or getattr(case.machine, "name", "") or "default")
    payload = json.dumps({"sku": sku, "token": token}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _replica_batch_counts(case: Case, seqs: Any) -> int | tuple[int, ...]:
    """Map scalar or cohort sequence counts onto physical DP replicas via canonical ``cohorts``."""
    if not (isinstance(seqs, (tuple, list)) and seqs):
        return max(0, int(seqs)) if seqs is not None else 1
    per_rep = tuple(max(0, int(s)) for s in seqs)
    dp = max(1, int(case.runtime.parallel.dp))
    if len(per_rep) == dp:
        return per_rep
    if len(set(per_rep)) == 1:
        return per_rep[0]
    cohorts = CanonicalOriginSpine.resolve_cohorts

    groups = tuple(tuple(int(r) for r in g) for g in cohorts(case.runtime.parallel, case.machine))
    if groups and all(len(g) == len(per_rep) for g in groups):
        by_rep = [0] * dp
        for group in groups:
            for pos, rep in enumerate(group):
                if 0 <= rep < dp:
                    by_rep[rep] = per_rep[pos]
        return tuple(by_rep)
    return tuple(
        per_rep[rep] if rep < len(per_rep) else per_rep[-1]
        for rep in range(dp)
    )


def _scalar_shared_prefix_views(
    case: Case,
    request: StepRequest,
    batch_per_dp: int | tuple[int, ...],
    *,
    ctx: int,
    q_tok: int,
) -> tuple[tuple[Any, ...] | None, dict[int, tuple[Any, ...]] | None]:
    """Preserve shared-prefix identity from ``case.workload.requests`` on scalar-batch steps."""
    if getattr(case.runtime, "prefix_cache_mode", "private") != "shared":
        return None, None
    wl_reqs = tuple(getattr(getattr(case, "workload", None), "requests", ()) or ())
    if not wl_reqs:
        return None, None
    if not any(
        (max(0, min(ctx, int(getattr(spec, "prefix_tokens", 0) or 0))) > 0)
        or str(getattr(spec, "prefix_cache_key", "") or "")
        for spec in wl_reqs
    ):
        return None, None
    from mindie_agent.sim.schema.workload import RequestView

    def _make_views(rep: int, count: int) -> tuple[RequestView, ...]:
        views: list[RequestView] = []
        for idx in range(max(0, count)):
            spec = wl_reqs[idx % len(wl_reqs)]
            p_tok = max(0, min(ctx, int(getattr(spec, "prefix_tokens", 0) or 0)))
            p_key = str(getattr(spec, "prefix_cache_key", "") or "")
            views.append(RequestView(
                request_id=f"analysis{rep}:{idx}",
                q_len=q_tok,
                context=ctx,
                samples=(request.phase == "decode"),
                phase=request.phase,
                prefix_tokens=p_tok,
                prefix_cache_key=p_key,
            ))
        return tuple(views)

    if isinstance(batch_per_dp, tuple):
        return None, {rep: _make_views(rep, count) for rep, count in enumerate(batch_per_dp)}
    return _make_views(0, batch_per_dp), None


def _lowered_views_match_batches(
    views_by_replica: Mapping[int, Any],
    total_replicas: int,
    expected_batches: int | tuple[int, ...] | None,
) -> bool:
    """Verify per-replica lowered views agree with explicit ``StepRequest.sequences`` counts."""
    if expected_batches is None:
        return True
    for rep in range(total_replicas):
        if rep not in views_by_replica:
            return False
        expected = (
            expected_batches[rep % len(expected_batches)]
            if isinstance(expected_batches, tuple) else expected_batches
        )
        active_views = sum(
            1 for v in views_by_replica[rep]
            if not getattr(v, "padding", False)
        )
        if active_views != expected:
            return False
    return True


def _compute_resident_memory_receipt(
    case: Case,
    request: StepRequest,
    *,
    lowered_views: Mapping[int, Any] | None = None,
    occurrence: str = "steady",
    extra_grants: tuple[ResidentGrantEntry, ...] = (),
    allocation_context_digest: str = "",
) -> ResidentMemoryReceipt:
    """Forward original request views / per-replica batches directly to ``Memory.resident_memory_receipt``."""
    mem = Memory(case)
    common = dict(
        phase=request.phase,
        occurrence=occurrence,
        extra_grants=extra_grants,
        allocation_context_digest=allocation_context_digest,
    )
    raw_by_replica = getattr(request, "request_views_by_replica", None)
    raw_by_replica = getattr(request, "requests_by_replica", None) if raw_by_replica is None else raw_by_replica
    if raw_by_replica is not None:
        return mem.resident_memory_receipt(request_views_by_replica=raw_by_replica, **common)
    raw_requests = getattr(request, "requests", ()) or ()
    if isinstance(raw_requests, Mapping):
        return mem.resident_memory_receipt(request_views_by_replica=raw_requests, **common)
    raw_views = tuple(raw_requests)
    if raw_views:
        if isinstance(raw_views[0], (tuple, list)):
            return mem.resident_memory_receipt(request_views_by_replica=raw_views, **common)
        return mem.resident_memory_receipt(request_views=raw_views, **common)

    dp = max(1, int(case.runtime.parallel.dp))
    ext_dp = max(1, int(getattr(case.runtime.parallel, "external_dp", 1) or 1))
    total_replicas = dp * ext_dp
    expected_batches = (
        _replica_batch_counts(case, request.sequences)
        if request.sequences is not None else None
    )
    if isinstance(lowered_views, Mapping) and lowered_views:
        if (
            all(rep in lowered_views for rep in range(total_replicas))
            and _lowered_views_match_batches(lowered_views, total_replicas, expected_batches)
        ):
            return mem.resident_memory_receipt(request_views_by_replica=lowered_views, **common)
        cohorts = CanonicalOriginSpine.resolve_cohorts

        groups = tuple(tuple(int(r) for r in g) for g in cohorts(case.runtime.parallel, case.machine))
        src_group = next((g for g in groups if g and all(r in lowered_views for r in g)), None)
        if src_group is not None and all(len(g) == len(src_group) for g in groups):
            expanded = {
                rep: tuple(lowered_views[src_group[pos]])
                for group in groups
                for pos, rep in enumerate(group)
                if 0 <= rep < total_replicas
            }
            if len(expanded) == total_replicas and _lowered_views_match_batches(expanded, total_replicas, expected_batches):
                return mem.resident_memory_receipt(request_views_by_replica=expanded, **common)

    ctx = max(0, int(request.context or 0))
    q_tok = max(1, int(request.tokens or 1))
    seq_len = max(1, ctx + q_tok)
    batch_per_dp = expected_batches if expected_batches is not None else _replica_batch_counts(case, request.sequences)
    shared_views, shared_by_rep = _scalar_shared_prefix_views(
        case, request, batch_per_dp, ctx=ctx, q_tok=q_tok,
    )
    if shared_by_rep is not None:
        return mem.resident_memory_receipt(request_views_by_replica=shared_by_rep, **common)
    if shared_views is not None:
        return mem.resident_memory_receipt(request_views=shared_views, **common)
    return mem.resident_memory_receipt(
        sequence_tokens=seq_len,
        batch_per_dp=batch_per_dp,
        query_tokens=q_tok,
        **common,
    )


def _normalize_view_payload(item: Any) -> Any:
    if is_dataclass(item) and not isinstance(item, type):
        return (type(item).__name__, asdict(item))
    if isinstance(item, Mapping):
        return sorted((str(k), _normalize_view_payload(v)) for k, v in item.items())
    if isinstance(item, (tuple, list)):
        return [_normalize_view_payload(v) for v in item]
    return item


def _stage_memory_allocation_descriptor(
    case: Case, request: StepRequest, *,
    applied: Any = None, region_summaries: tuple[Any, ...] = (),
    step_eval: StepEvaluation | None = None, lowered_views: Mapping[int, Any] | None = None,
    extra_workspace_grants: tuple[ResidentGrantEntry, ...] = (),
) -> tuple[str, tuple[ResidentGrantEntry, ...]]:
    """Digest stage allocation/scratch/HBM-workspace/lifetime/placement state and derive scoped rewrite grants."""
    grants = collect_rewrite_memory_grants(
        applied=applied,
        region_summaries=region_summaries,
        step_eval=step_eval,
        extra_grants=extra_workspace_grants,
    )
    rt = case.runtime
    rt_meta = dict(rt.metadata) if rt.metadata else {}
    req_views = (
        getattr(request, "request_views_by_replica", None)
        or getattr(request, "requests_by_replica", None)
        or getattr(request, "requests", ())
    )
    payload = {
        "parallel": (rt.parallel.dp, rt.parallel.tp, rt.parallel.pp, rt.parallel.ep,
                     rt.parallel.cp, rt.parallel.pcp, int(getattr(rt.parallel, "external_dp", 1) or 1)),
        "dies": [(int(d.rank), int(d.hbm_bytes), tuple(sorted(dict(d.buffers).items()))) for d in case.machine.dies],
        "memory_cfg": (
            float(rt.gpu_memory_utilization), int(rt.kv_block_size), bool(rt.recover_ssm),
            bool(rt.engram_cpu_offload), bool(rt.async_scheduling), dict(rt.memory),
            rt_meta.get("wy_cube_speculative_verify"), rt_meta.get("async_recover_ssm_commit"),
            rt_meta.get("vision_accounting"), rt_meta.get("sparse_kv_offload"), rt_meta.get("rank_token_owners"),
        ),
        "request": (
            request.phase, request.tokens, request.context, request.sequences,
            _normalize_view_payload(req_views), _normalize_view_payload(lowered_views or {}),
        ),
        "grants": [g.to_dict() for g in grants],
        "quant_contracts": [repr(q) for q in getattr(applied, "quant_contracts", ())],
        "hoisted": [list(getattr(applied, "hoisted_load_time_sites", ())), list(getattr(applied, "hoisted_load_time", ()))],
        "aliases": list(getattr(applied, "in_place_aliases", ())),
        "tiles": [(t.replica, t.target_op, t.cohort_split, repr(t.tile_spec)) for t in getattr(applied, "tile_bindings", ())],
        "templates": [(t.replica, t.target_op, t.tier, t.template_id, t.params) for t in getattr(applied, "template_bindings", ())],
        "collectives": [(c.replica, c.target_op, c.mode, c.topology_route) for c in getattr(applied, "collective_rewrites", ())],
        "streams": [(s.rank, s.assignments, s.lanes) for s in getattr(applied, "streams", ())],
        "ops": [(_occurrence_key(r.occurrence), r.stream, r.implementation, r.shape, r.dtype)
                for r in (step_eval.operators if step_eval is not None else ())],
        "pipelines": [(_occurrence_key(p.owner), p.implementation, p.member_op_ids, p.absorbed_source_op_ids)
                      for p in (step_eval.pipelines if step_eval is not None else ())],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
    return digest, grants


def _resolve_stage_memory_receipt(
    case: Case, request: StepRequest, *, stage_id: StageId,
    prev_receipt: ResidentMemoryReceipt | None, prev_alloc_digest: str,
    lowered_views: Mapping[int, Any] | None = None, applied: Any = None,
    region_summaries: tuple[Any, ...] = (), step_eval: StepEvaluation | None = None,
    extra_workspace_grants: tuple[ResidentGrantEntry, ...] = (),
) -> tuple[ResidentMemoryReceipt, str]:
    """Recompute ``ResidentMemoryReceipt`` whenever allocation, scratch, lifetime, or placement digest changes."""
    alloc_digest, extra_grants = _stage_memory_allocation_descriptor(
        case, request, applied=applied, region_summaries=region_summaries,
        step_eval=step_eval, lowered_views=lowered_views,
        extra_workspace_grants=extra_workspace_grants,
    )
    if prev_receipt is not None and alloc_digest == prev_alloc_digest:
        return prev_receipt, alloc_digest
    return _compute_resident_memory_receipt(
        case, request, lowered_views=lowered_views, occurrence=stage_id,
        extra_grants=extra_grants, allocation_context_digest=alloc_digest,
    ), alloc_digest


def _certify_stage_l_star(
    resolved, *, applied=None, region_summaries=(), primitive_table: PrimitiveTable | None = None,
) -> int:
    binding = {"applied": applied, "region_summaries": region_summaries} if applied is not None else {}
    rate_mode = "certified_upper_capacity" if primitive_table is not None else "engine_ceiling"
    prog, dag, _ = build_dual_inputs_from_scenario(
        resolved, primitive_table=primitive_table, rate_mode=rate_mode, **binding,
    )
    cert, _ = certify_lower_bound(prog, dag)
    return int(cert.l_star_lean_ns)


def _build_stage_receipt(
    *,
    stage_id: StageId,
    stack_track: StackTrack,
    step_eval: StepEvaluation,
    scenario_digest: str,
    primitive_table_digest: str,
    plan_digest: str,
    l_star_ns: int,
    memory_receipt: Any,
    stack_id: str = "",
    status: StageCommitStatus = "committed",
    rejection_reason: str = "",
) -> StageReceipt:
    span_ns = max(0, round(step_eval.span_ms * NS_PER_MS))
    existing_pt = str(getattr(step_eval, "primitive_table_digest", "") or "").strip()
    if existing_pt and existing_pt != primitive_table_digest:
        raise ModelingError(
            f"stage_receipt_primitive_table_digest_mismatch:{stage_id}:{existing_pt}!={primitive_table_digest}"
        )
    eff_eval_stack = str(getattr(step_eval, "stack_id", "") or "").strip() or stack_id
    bound_eval = replace(step_eval, primitive_table_digest=primitive_table_digest, stack_id=eff_eval_stack)
    by_occ: dict[str, int] = defaultdict(int)
    idle_ns = 0
    for owner, duration in _partition(bound_eval):
        if owner is None:
            idle_ns += duration
        else:
            by_occ[_occurrence_label(owner)] += duration
    exec_key = hashlib.sha256(
        json.dumps(
            {
                "scenario_digest": scenario_digest,
                "graph_id": bound_eval.graph_id,
                "plan_sha256": plan_digest,
                "primitive_table_digest": primitive_table_digest,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return StageReceipt(
        stage_id=stage_id, stack_track=stack_track, start_tick_ns=0, end_tick_ns=span_ns, span_ns=span_ns,
        l_star_ns=int(l_star_ns), l_star_valid=(status == "committed"),
        execution_key_sha256=exec_key, plan_sha256=plan_digest,
        idle_or_wait_ns=idle_ns, exposed_ns_by_occ=tuple(by_occ.items()),
        committed_case_digest=scenario_digest, status=status,
        primitive_table_digest=primitive_table_digest, step_eval=bound_eval,
        memory_receipt=memory_receipt, rejection_reason=rejection_reason,
    )


def _clone_identity_stage(
    prev: StageReceipt, *, stage_id: StageId, stack_track: StackTrack,
    status: StageCommitStatus = "committed", rejection_reason: str = "",
) -> StageReceipt:
    return replace(
        prev, stage_id=stage_id, stack_track=stack_track,
        l_star_valid=(prev.l_star_valid if status == "committed" else False),
        status=status, rejection_reason=rejection_reason,
    )


def _commit_stage_receipt(
    cand_dossier, plan, step_eval: StepEvaluation, *,
    stage_id: StageId, stack_track: StackTrack, eff_case: Case, request: StepRequest,
    prev_receipt: ResidentMemoryReceipt | None, prev_alloc_digest: str,
    primitive_table: PrimitiveTable | None, pt_digest: str, stack_id: str,
    scenario_digest: str, applied: Any = None, region_summaries: tuple[Any, ...] = (),
    resolved: Any = None, extra_workspace_grants: tuple[ResidentGrantEntry, ...] = (),
) -> tuple[StageReceipt, str]:
    from mindie_agent.sim.rewrite.oracle import _baseline
    from mindie_agent.sim.rewrite.schema import plan_sha256

    scen = resolved if resolved is not None else _baseline(cand_dossier.handle, plan).scenario
    views = getattr(getattr(getattr(scen, "atomic_step", None), "graph", None), "request_views", None)
    mem, alloc_digest = _resolve_stage_memory_receipt(
        getattr(scen, "case", eff_case), request, stage_id=stage_id,
        prev_receipt=prev_receipt, prev_alloc_digest=prev_alloc_digest,
        lowered_views=views, applied=applied, region_summaries=region_summaries, step_eval=step_eval,
        extra_workspace_grants=extra_workspace_grants,
    )
    l_star = _certify_stage_l_star(
        scen, applied=applied, region_summaries=region_summaries, primitive_table=primitive_table,
    )
    return _build_stage_receipt(
        stage_id=stage_id, stack_track=stack_track, step_eval=step_eval,
        scenario_digest=scenario_digest, primitive_table_digest=pt_digest,
        plan_digest=plan_sha256(plan), l_star_ns=l_star, memory_receipt=mem, stack_id=stack_id,
    ), alloc_digest


def _build_stage_pricing(
    base_resolved, *, primitive_table: PrimitiveTable | None = None,
) -> DualSubgradientReport:
    rate_mode = "certified_upper_capacity" if primitive_table is not None else "engine_ceiling"
    prog0, dag0, names0 = build_dual_inputs_from_scenario(
        base_resolved, primitive_table=primitive_table, rate_mode=rate_mode,
    )
    _, pricing = certify_lower_bound(prog0, dag0)
    by_idx = dict(zip(pricing.resource_names, names0, strict=False))
    return replace(pricing, resource_names=names0, tight_resources=tuple(by_idx[k] for k in pricing.tight_resources))


def _evaluate_stage1_ops_config(
    dossier, stage0: StageReceipt, *, stage0_alloc_digest: str, eff_case: Case, request: StepRequest,
    base_resolved, base_track: StackTrack, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int, stack_id: str = "",
) -> tuple[StageReceipt, str, FrameworkSolveResult | None, DualSubgradientReport | None]:
    """Stage 1: optimize merged shipping stack ops/config/collective/stream/prefetch switches."""
    if comparison_policy == "simulation_only" or stack_track == "eager":
        return _clone_identity_stage(stage0, stage_id="stage1_ops_config", stack_track=base_track), stage0_alloc_digest, None, None

    pricing = _build_stage_pricing(base_resolved, primitive_table=primitive_table)
    ship_result = solve_framework(dossier, dual_report=pricing, max_trials=max_trials, track_override="shipping")
    s1_eval = _step(ship_result.best_eval)
    if comparison_policy == "monotonic_optimization" and max(0, round(s1_eval.span_ms * NS_PER_MS)) > stage0.span_ns:
        return _clone_identity_stage(stage0, stage_id="stage1_ops_config", stack_track="shipping"), stage0_alloc_digest, ship_result, pricing
    stage1, s1_alloc_digest = _commit_stage_receipt(
        dossier, ship_result.best_plan, s1_eval, stage_id="stage1_ops_config", stack_track="shipping",
        eff_case=eff_case, request=request, prev_receipt=stage0.memory_receipt, prev_alloc_digest=stage0_alloc_digest,
        applied=ship_result.best_eval.applied, region_summaries=ship_result.best_eval.region_summaries,
        primitive_table=primitive_table, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
    )
    return stage1, s1_alloc_digest, ship_result, pricing


def _evaluate_stage2_framework(
    dossier, stage1: StageReceipt, *, stage1_alloc_digest: str, eff_case: Case, request: StepRequest,
    stage1_result: FrameworkSolveResult | None, pricing: DualSubgradientReport | None,
    base_resolved, base_track: StackTrack, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int, stack_id: str = "",
) -> tuple[StageReceipt, str, FrameworkSolveResult | None, DualSubgradientReport | None]:
    """Stage 2: evaluate unmerged PR ``ManifestBinding`` switches on top of Stage 1."""
    if comparison_policy == "simulation_only" or stack_track not in {"proposed", "target"}:
        return _clone_identity_stage(stage1, stage_id="stage2_unmerged_pr", stack_track=base_track), stage1_alloc_digest, stage1_result, pricing

    eff_pricing = pricing if pricing is not None else _build_stage_pricing(base_resolved, primitive_table=primitive_table)
    seed_pair = (stage1_result.best_plan, stage1_result.best_eval) if stage1_result is not None else None
    framework_result = solve_framework(
        dossier, dual_report=eff_pricing, max_trials=max_trials,
        track_override="proposed", initial_seed=seed_pair, stages=("F1_local_k1",),
    )
    fw_eval = _step(framework_result.best_eval)
    if comparison_policy == "monotonic_optimization" and max(0, round(fw_eval.span_ms * NS_PER_MS)) > stage1.span_ns:
        return _clone_identity_stage(stage1, stage_id="stage2_unmerged_pr", stack_track="proposed"), stage1_alloc_digest, stage1_result or framework_result, eff_pricing
    stage2, s2_alloc_digest = _commit_stage_receipt(
        dossier, framework_result.best_plan, fw_eval, stage_id="stage2_unmerged_pr", stack_track="proposed",
        eff_case=eff_case, request=request, prev_receipt=stage1.memory_receipt, prev_alloc_digest=stage1_alloc_digest,
        applied=framework_result.best_eval.applied, region_summaries=framework_result.best_eval.region_summaries,
        primitive_table=primitive_table, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
    )
    return stage2, s2_alloc_digest, framework_result, eff_pricing


def _evaluate_stage3_target(
    dossier, stage2: StageReceipt, *, stage2_alloc_digest: str,
    framework_result: FrameworkSolveResult | None, pricing: DualSubgradientReport | None,
    ext_plan: RewritePlan | None, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    budget, primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int,
    allow_unbound_formula: bool, stack_id: str = "", eff_case: Case, request: StepRequest,
    allow_wy_synth: bool = True, replay: ReplayOptions = _DEFAULT_REPLAY,
    eff_spine: Any = None, primitives: Any = None,
) -> StageReceipt:
    from mindie_agent.sim.rewrite.oracle import finalize_plan

    if comparison_policy == "simulation_only":
        return _clone_identity_stage(
            stage2, stage_id="stage3_target_after", stack_track=stage2.stack_track,
            status="skipped", rejection_reason="simulation_only_forbids_target_synthesis",
        )
    if stack_track != "target":
        return _clone_identity_stage(
            stage2, stage_id="stage3_target_after", stack_track=stage2.stack_track,
            status="skipped", rejection_reason=f"non_target_track:{stack_track}",
        )
    if ext_plan is not None:
        ext_eval = finalize_plan(
            dossier.handle, ext_plan, budget=budget,
            primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
        )
        if not _accepted(ext_eval):
            return _clone_identity_stage(
                stage2, stage_id="stage3_target_after", stack_track="target",
                status="rejected_by_policy", rejection_reason="external_rewrite_plan_verification_failed",
            )
        ext_step = _step(ext_eval)
        if comparison_policy == "monotonic_optimization" and max(0, round(ext_step.span_ms * NS_PER_MS)) > stage2.span_ns:
            return _clone_identity_stage(stage2, stage_id="stage3_target_after", stack_track="target")
        stage3, _ = _commit_stage_receipt(
            dossier, ext_plan, ext_step, stage_id="stage3_target_after", stack_track="target",
            eff_case=eff_case, request=request, prev_receipt=stage2.memory_receipt, prev_alloc_digest=stage2_alloc_digest,
            applied=ext_eval.applied, region_summaries=ext_eval.region_summaries,
            primitive_table=primitive_table, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
        )
        return stage3
    if framework_result is None:
        raise ModelingError("target_stage_requires_framework_seed")
    cand_dossier, cand_unified = None, None
    if allow_wy_synth:
        wy_cand = _synthesize_recurrent_wy_target(
            eff_case, request, eff_stack_id=stack_id, replay=replay, budget=budget, eff_spine=eff_spine,
            primitives=primitives, primitive_table=primitive_table, allow_unbound_formula=allow_unbound_formula,
            max_trials=max_trials, framework_seed=framework_result,
        )
        if wy_cand is not None and max(0, round(_step(wy_cand[1].best_eval).span_ms * NS_PER_MS)) <= stage2.span_ns:
            cand_dossier, cand_unified = wy_cand
    if cand_unified is None:
        cand_dossier = dossier
        cand_unified = solve_unified_regions(
            dossier, framework_result, dual_report=pricing, max_trials=max_trials, allow_target_synthesis=True,
        )
    u_eval = _step(cand_unified.best_eval)
    if comparison_policy == "monotonic_optimization" and max(0, round(u_eval.span_ms * NS_PER_MS)) > stage2.span_ns:
        return _clone_identity_stage(stage2, stage_id="stage3_target_after", stack_track="target")
    stage3, _ = _commit_stage_receipt(
        cand_dossier, cand_unified.best_plan, u_eval, stage_id="stage3_target_after", stack_track="target",
        eff_case=eff_case, request=request, prev_receipt=stage2.memory_receipt, prev_alloc_digest=stage2_alloc_digest,
        applied=cand_unified.best_eval.applied, region_summaries=cand_unified.best_eval.region_summaries,
        primitive_table=primitive_table, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=cand_dossier.scenario_digest,
        extra_workspace_grants=cand_unified.extra_workspace_grants,
    )
    return stage3


def solve_target_step_receipt(
    case: CaseInput, request: StepRequest, *, spine: StepCompiler | None = None, replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives=None, primitive_table: PrimitiveTable | None = None, stack_id: str | None = None,
    stack_track: StackTrack = "target", comparison_policy: ComparisonPolicy = "monotonic_optimization",
    rewrite_plan: RewritePlan | Mapping[str, Any] | str | Path | None = None,
    max_trials: int = DEFAULT_LADDER_TRIALS, allow_unbound_formula: bool = False,
) -> EngineStepReceipt:
    """Produce the canonical 4-stage ``EngineStepReceipt`` on one shared ``PrimitiveTable``."""
    from mindie_agent.sim.rewrite.oracle import (
        EvalBudget,
        ScenarioRequest,
        _baseline,
        prepare_scenario,
    )
    from mindie_agent.sim.rewrite.schema import load_rewrite_plan

    parsed_case = parse_case(case)
    eff_meta = dict(parsed_case.runtime.metadata)
    caller_has_wy = bool(
        stack_track == "target"
        and eff_meta.get("wy_cube_speculative_verify")
        and eff_meta.get("async_recover_ssm_commit")
    )
    base_case = parsed_case if caller_has_wy else _with_recurrent_wy_flags(parsed_case, enabled=False)
    ext_plan = load_rewrite_plan(rewrite_plan) if rewrite_plan is not None else None
    budget = EvalBudget(deadline_mono=replay.deadline_mono)
    dossier = prepare_scenario(
        ScenarioRequest(base_case, request, stack_id or "", replay, primitive_table=primitive_table),
        budget=budget, spine=spine, primitives=primitives,
        primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
    )
    eff_pt = _resolve_effective_primitive_table(dossier, primitive_table)
    scenario = _resolved(dossier)
    base_case, eff_stack_id = scenario.case, scenario.stack_id
    pt_digest = _resolve_primitive_table_digest(dossier.handle, base_case, eff_pt)
    unmerge_plan, mainline_plan = _seed_plans(dossier)

    base_track: StackTrack = "eager" if stack_track == "eager" else "shipping"
    base_plan = unmerge_plan if stack_track == "eager" else mainline_plan
    base_full = _field(dossier, "unmerge_eval", "unmerge") if stack_track == "eager" else _field(dossier, "mainline_eval", "mainline")
    base_eval = _step(base_full)
    base_resolved = _baseline(dossier.handle, base_plan).scenario
    stage0, stage0_alloc_digest = _commit_stage_receipt(
        dossier, base_plan, base_eval, stage_id="before_merged", stack_track=base_track,
        eff_case=base_case, request=request, prev_receipt=None, prev_alloc_digest="",
        applied=getattr(base_full, "applied", None), region_summaries=getattr(base_full, "region_summaries", ()),
        primitive_table=eff_pt, pt_digest=pt_digest, stack_id=eff_stack_id,
        scenario_digest=dossier.scenario_digest, resolved=base_resolved,
    )
    stage1, stage1_alloc_digest, stage1_result, pricing = _evaluate_stage1_ops_config(
        dossier, stage0, stage0_alloc_digest=stage0_alloc_digest, eff_case=base_case, request=request,
        base_resolved=base_resolved, base_track=base_track, stack_track=stack_track,
        comparison_policy=comparison_policy, primitive_table=eff_pt, pt_digest=pt_digest,
        max_trials=max_trials, stack_id=eff_stack_id,
    )
    stage2, stage2_alloc_digest, framework_result, pricing = _evaluate_stage2_framework(
        dossier, stage1, stage1_alloc_digest=stage1_alloc_digest, eff_case=base_case, request=request,
        stage1_result=stage1_result, pricing=pricing, base_resolved=base_resolved, base_track=base_track,
        stack_track=stack_track, comparison_policy=comparison_policy, primitive_table=eff_pt,
        pt_digest=pt_digest, max_trials=max_trials, stack_id=eff_stack_id,
    )
    stage3 = _evaluate_stage3_target(
        dossier, stage2, stage2_alloc_digest=stage2_alloc_digest, framework_result=framework_result,
        pricing=pricing, ext_plan=ext_plan, stack_track=stack_track, comparison_policy=comparison_policy,
        budget=budget, primitive_table=eff_pt, pt_digest=pt_digest, max_trials=max_trials,
        allow_unbound_formula=allow_unbound_formula, stack_id=eff_stack_id, eff_case=base_case,
        request=request, allow_wy_synth=not caller_has_wy, replay=replay, eff_spine=spine, primitives=primitives,
    )
    last_committed = stage3 if stage3.status == "committed" else stage2
    return EngineStepReceipt(
        scenario_digest=dossier.scenario_digest, primitive_table_digest=pt_digest,
        comparison_policy=comparison_policy, stages=(stage0, stage1, stage2, stage3),
        final_bound_ns=last_committed.l_star_ns,
    )
