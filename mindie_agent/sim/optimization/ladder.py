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

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
)

from mindie_agent.contracts.reconciliation import SuperKernelAdmissionEvidence
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.catalog.config import entry_value
from mindie_agent.sim.catalog.hardware_family import NS_PER_US
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import OccurrenceKey, canonical_sha256
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    MemoryFootprintDelta,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.runtime.engine import (
    check_active_deadline,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite import StepCompiler
from mindie_agent.sim.rewrite.schema import Edit, FuseRegion, OpRef, RewriteOp, StreamSchedule
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, SimulationDeadlineExceeded, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    WireEncoder,
)
from mindie_agent.sim.schema.memory import ResidentGrantEntry, ResidentMemoryReceipt
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.stack import StackTrack
from mindie_agent.sim.schema.step import (
    NS_PER_SECOND,
    CaseInput,
    ComparisonPolicy,
    EngineStepReceipt,
    FusedPipelineDescriptor,
    OperatorSequenceRow,
    OpOccurrence,
    OriginStepEvaluation,
    OriginStepRow,
    ReplayOptions,
    StageCommitStatus,
    StageId,
    StageReceipt,
    StepEvaluation,
    StepRequest,
)
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.contracts import FusedRegionSummary

from .abi_attribution import (
    StageTransitionProvenance,
    TelescopeStepProtocol,
    attribute_ladder_witness_gains,
)
from .contracts import (
    ENGINEERING_COST_TIERS,
    OPTIMIZATION_TIERS,
    CatlassKernelSpec,
    DslKernelSpec,
    FuseRegionSpec,
    MegaKernelFeasibilityProof,
    OptimizationProposal,
    SuperKernelRegionSpec,
    TieredOptimizationLadder,
)
from .dual_bound import (
    NS_PER_MS,
    DualSubgradientReport,
    EventDagSpec,
    OptimalityCertificate,
    ResourceChoiceProgram,
    _atomic_ops,
    _unique_ops,
    build_dual_inputs_from_scenario,
    certify_global_pre_lowering_bound,
    certify_lower_bound,
)
from .framework_solver import (
    DEFAULT_MAX_TRIALS,
    REQUIRED_GATE_COUNT,
    CandidateSearchStats,
    FrameworkSolveBudget,
    FrameworkSolveResult,
    PhysicalContraction,
    SolveBudgetExhausted,
    SolveCoverageReceipt,
    _evaluation_deadline,
    _interleave,
    _reclaim_evaluation_memory,
    _search_bases,
    _stream_candidates,
    _stream_plan,
    _TrialSearch,
    origin_step_executable,
    solve_framework,
)
from .framework_solver import (
    apply_physical_contractions as _legacy_apply_physical_contractions,
)
from .framework_solver import (
    capture_physical_step as _legacy_capture_physical_step,
)
from .framework_solver import (
    contract_physical_region as _legacy_contract_physical_region,
)
from .framework_solver import (
    has_foreign_l2_stream as _legacy_has_foreign_l2_stream,
)
from .framework_solver import (
    private_l2_trial as _legacy_private_l2_trial,
)
from .framework_solver import (
    replay_physical_trial as _legacy_replay_physical_trial,
)
from .fusion_witness import (
    GraphAlias,
    PhysicalRegionSite,
    WitnessCandidate,
    WitnessRejection,
    _ReceiptMemory,
    _reject_oversized_scalar_workspace,
    _resolve_witness_memory_context,
    _WitnessCompileMemo,
    _WitnessMemoryCache,
    append_witness_operations,
    collect_rewrite_memory_grants,
    exact_cse_operations,
    generate_forward_witness_candidates,
    identity_cast_aliases,
    local_physical_regions,
    materialize_candidate_workspace_grants,
    recompute_witness_memory_receipt,
    whole_block_feasibility,
    whole_physical_regions,
)

Memory = CanonicalOriginSpine.Memory
parse_case = CanonicalOriginSpine.parse_case

if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
    from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
    from mindie_agent.sim.rewrite.apply import AppliedPlan, ResolvedScenario
    from mindie_agent.sim.rewrite.oracle import (
        EvalBudget,
        FullPlanEvaluation,
        ScenarioDossier,
        ScenarioHandle,
    )
    from mindie_agent.sim.rewrite.schema import RewritePlan
    from mindie_agent.sim.rewrite.step_compiler import _PrimitiveTrainingStore
    from mindie_agent.sim.rewrite.verify import (
        ShippingRegression,
        VerificationReceipt,
    )

class _PrivateL2Trial(Protocol):
    def __call__(
        self, step: OriginStepEvaluation, *, allow_stream_fences: bool, deadline_mono: float,
    ) -> PhysicalKernelPlan: ...


class _ContractPhysicalRegion(Protocol):
    def __call__(
        self, members: tuple[PhysicalKernelOp, ...],
        users: defaultdict[tuple[str, str], list[tuple[str, TensorPortContract]]],
        leaf_source: Callable[[PhysicalKernelOp], LeafExecutionProgram], hw: ResolvedHardwareEnv,
        datapath: DatapathCapabilitySpec, *, active_parallelism: str, boundaries: tuple[str, ...],
        layouts: tuple[str, ...],
    ) -> PhysicalContraction: ...


class _ApplyPhysicalContractions(Protocol):
    def __call__(
        self, plan: PhysicalKernelPlan, contractions: tuple[PhysicalContraction, ...],
        aliases: tuple[GraphAlias, ...] = (),
    ) -> tuple[PhysicalKernelPlan, tuple[FusedPipelineDescriptor, ...]]: ...


apply_physical_contractions: _ApplyPhysicalContractions = _legacy_apply_physical_contractions
contract_physical_region: _ContractPhysicalRegion = _legacy_contract_physical_region
private_l2_trial: _PrivateL2Trial = _legacy_private_l2_trial
capture_physical_step: Callable[[OriginStepEvaluation], PhysicalKernelPlan | None] = _legacy_capture_physical_step
has_foreign_l2_stream: Callable[[tuple[PhysicalKernelOp, ...]], bool] = _legacy_has_foreign_l2_stream
replay_physical_trial: Callable[
    [OriginStepEvaluation, PhysicalKernelPlan, tuple[FusedPipelineDescriptor, ...], ReplayOptions, FrameworkSolveBudget],
    OriginStepEvaluation,
] = _legacy_replay_physical_trial


FIVE_LEVEL_REPORT_SCHEMA: Literal["mindie-sim.five-level-report/1"] = "mindie-sim.five-level-report/1"
SHIPPING_REGRESSION_TOLERANCE_NS = 1000
DEFAULT_LADDER_TRIALS = 16
_FLOPS_PER_TOP = 10**12
_DEFAULT_REPLAY = ReplayOptions()
STEP_WAIT_REGION = "step:wait"
SHIPPING_OVERLAY = "shipping_overlay"
_ALGEBRAIC_AND_DSL = "R1_algebraic_and_dsl"
_CATLASS = "R2_catlass"
_STREAM_RETUNE = "R3_stream_retune"
UNIFIED_REGION_STAGES = (_ALGEBRAIC_AND_DSL, _CATLASS, _STREAM_RETUNE)
_ALGEBRAIC_WITNESSES_BY_REGION = (
    ("norm_quant_epilogue", {"linear_projection"}),
    ("moe_block", {"moe_block"}),
    ("attention_mla_sparse", {"softmax_attention", "latent_attention"}),
    ("linear_attn_recover_ssm", {"linear_attention", "speculative_control"}),
)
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
    "SuperKernelCandidate",
    "UnifiedRegionSolveResult",
    "partition_step_wall_ns",
    "solve_unified_regions",
    "solve_five_level_ladder",
    "solve_target_step_receipt",
    "solve_tiered_optimization_ladder",
    "summarize_origin_dual_track_bounds",
)


@dataclass(frozen=True, slots=True)
class RegionWallAttribution:
    region_id: str
    op_ids: tuple[str, ...]
    u_wall_ns: int
    m_wall_ns: int
    fw_wall_ns: int
    dsl_wall_ns: int
    occurrences: tuple[OpOccurrence, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "region_id": encode(self.region_id),
            "op_ids": encode(self.op_ids),
            "u_wall_ns": encode(self.u_wall_ns),
            "m_wall_ns": encode(self.m_wall_ns),
            "fw_wall_ns": encode(self.fw_wall_ns),
            "dsl_wall_ns": encode(self.dsl_wall_ns),
            "occurrences": encode(self.occurrences),
        }


@dataclass(frozen=True, slots=True)
class OrderedTelescopeStep(TelescopeStepProtocol):
    stage_id: str
    before_ns: int
    after_ns: int
    delta_ns: int
    plan_sha256: str
    before_plan_sha256: str = ""
    transition_kind: str = ""
    winning_edits: tuple[Edit, ...] = ()
    winning_op_ids: tuple[str, ...] = ()
    winning_occurrence: str = ""
    winning_abi_id: str = ""

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stage_id": encode(self.stage_id),
            "before_ns": encode(self.before_ns),
            "after_ns": encode(self.after_ns),
            "delta_ns": encode(self.delta_ns),
            "plan_sha256": encode(self.plan_sha256),
            "before_plan_sha256": encode(self.before_plan_sha256),
            "transition_kind": encode(self.transition_kind),
            "winning_edits": encode(self.winning_edits),
            "winning_op_ids": encode(self.winning_op_ids),
            "winning_occurrence": encode(self.winning_occurrence),
            "winning_abi_id": encode(self.winning_abi_id),
        }


@dataclass(frozen=True, slots=True)
class LooMarginalImpact:
    edit_id: str
    opcode: str
    marginal_delta_ns: int

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "edit_id": encode(self.edit_id),
            "opcode": encode(self.opcode),
            "marginal_delta_ns": encode(self.marginal_delta_ns),
        }


@dataclass(frozen=True, slots=True)
class FiveLevelWaterfall:
    ordered_telescope: tuple[OrderedTelescopeStep, ...]
    loo_impacts: tuple[LooMarginalImpact, ...]
    by_region: tuple[RegionWallAttribution, ...]
    reconciliation_ns: tuple[int, int, int, int]
    shipping_regression: ShippingRegression | None

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "ordered_telescope": encode(self.ordered_telescope),
            "loo_impacts": encode(self.loo_impacts),
            "by_region": encode(self.by_region),
            "reconciliation_ns": encode(self.reconciliation_ns),
            "shipping_regression": encode(self.shipping_regression),
        }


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

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "schema": encode(self.schema),
            "scenario_digest": encode(self.scenario_digest),
            "ladder": encode(self.ladder),
            "dual_certificate": encode(self.dual_certificate),
            "dual_subgradient": encode(self.dual_subgradient),
            "waterfall": encode(self.waterfall),
            "framework_plan": encode(self.framework_plan),
            "dsl_plan": encode(self.dsl_plan),
            "catlass_specs": encode(self.catlass_specs),
            "dsl_specs": encode(self.dsl_specs),
            "fuse_specs": encode(self.fuse_specs),
            "unmerge_eval": encode(self.unmerge_eval),
            "mainline_eval": encode(self.mainline_eval),
            "framework_eval": encode(self.framework_eval),
            "dsl_eval": encode(self.dsl_eval),
            "verification": encode(self.verification),
            "global_dual_certificate": encode(self.global_dual_certificate),
            "global_dual_subgradient": encode(self.global_dual_subgradient),
            "dual_track_bounds": encode(self.dual_track_bounds),
            "search_stats": encode(self.search_stats),
            "primitive_coverage_gaps": encode(self.primitive_coverage_gaps),
            "witness_rejections": encode(self.witness_rejections),
        }


_T = TypeVar("_T")


def _ordered_unique(values: Iterable[_T]) -> tuple[_T, ...]:
    return tuple({value: None for value in values})


def _slot_value(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def _occurrence_key(occurrence: OpOccurrence) -> tuple[int, int, int, str]:
    rank = occurrence.rank.value_or(-1)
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
    rows_indexed: list[tuple[str, OperatorSequenceRow]] = []
    for idx, row in enumerate(eval_result.operators):
        if row.start_ms.status != "present" or row.end_ms.status != "present":
            continue
        start_ns = min(wall, max(0, round((row.start_ms.value if row.start_ms.status == "present" else None) * NS_PER_MS)))
        end_ns = min(wall, max(start_ns, round((row.end_ms.value if row.end_ms.status == "present" else None) * NS_PER_MS)))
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
        causal_preds=causal_preds,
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


def _by_region(evaluations: tuple[StepEvaluation, ...]) -> tuple[RegionWallAttribution, ...]:
    parents: dict[tuple[int, int, int, str], tuple[int, int, int, str]] = {}
    occ_by_key: dict[tuple[int, int, int, str], OpOccurrence] = {}
    by_rep_stg_op: dict[tuple[int, int, str], list[tuple[int, int, int, str]]] = defaultdict(list)
    by_rep_op: dict[tuple[int, str], list[tuple[int, int, int, str]]] = defaultdict(list)

    def root(key: tuple[int, int, int, str]) -> tuple[int, int, int, str]:
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(a: tuple[int, int, int, str], b: tuple[int, int, int, str]) -> None:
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

    partitions: list[defaultdict[tuple[int, int, int, str] | None, int]] = []
    for evaluation in evaluations:
        walls: defaultdict[tuple[int, int, int, str] | None, int] = defaultdict(int)
        for timed_owner, duration in _partition(evaluation):
            region = None if timed_owner is None else root(_occurrence_key(timed_owner))
            walls[region] += duration
        partitions.append(walls)
    regions = []
    for (replica, stage, rank, op), occs in sorted(member_occs.items()):
        ordered = tuple(sorted(_ordered_unique(occs), key=_occurrence_key))
        names = tuple(sorted({occ.op_id for occ in ordered}))
        regions.append(RegionWallAttribution(
            f"r{replica}.p{stage}.d{rank}:{op}", names,
            partitions[0][replica, stage, rank, op], partitions[1][replica, stage, rank, op],
            partitions[2][replica, stage, rank, op], partitions[3][replica, stage, rank, op],
            occurrences=ordered,
        ))
    if any(None in p for p in partitions):
        regions.append(RegionWallAttribution(
            STEP_WAIT_REGION, (), partitions[0][None], partitions[1][None], partitions[2][None], partitions[3][None],
        ))
    return tuple(regions)


def _ordered_telescope(
    mainline_ns: int, framework: FrameworkSolveResult, dsl: UnifiedRegionSolveResult,
) -> tuple[OrderedTelescopeStep, ...]:
    before = mainline_ns
    ordered = []
    fw_hist = tuple(framework.stage_history)
    dsl_hist = tuple(dsl.stage_history)
    fw_prov = framework.stage_provenance
    dsl_prov = dsl.stage_provenance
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


def _shipping_regression(verification: VerificationReceipt, u: int, m: int) -> ShippingRegression | None:
    from mindie_agent.sim.rewrite.verify import RegressionCulprit, ShippingRegression

    delta = m - u
    if delta <= SHIPPING_REGRESSION_TOLERANCE_NS:
        return None
    regression = verification.shipping_regression
    if regression is not None and regression.loo_culprits:
        return regression
    culprits = (RegressionCulprit(SHIPPING_OVERLAY, -delta),)
    if regression is not None:
        return replace(regression, loo_culprits=culprits)
    return ShippingRegression(
        delta_ns=delta, loo_culprits=culprits, baseline_u_ns=u, baseline_m_ns=m,
    )


def _shipping_overlay_loo(
    search: _TrialSearch, dossier: ScenarioDossier, plan: RewritePlan, wall: int, u: int, m: int,
) -> tuple[LooMarginalImpact, ...]:
    unmerge, mainline = dossier.unmerge_plan, dossier.mainline_plan
    if (
        search.expired()
        or m == u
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
        try_finalize: Callable[[RewritePlan], FullPlanEvaluation | None] = search.try_finalize
        result = try_finalize(rebased)
        if result is None or not _verified_full_replay(result):
            return ()
        without = result.wall_ns
    return (LooMarginalImpact(SHIPPING_OVERLAY, "ShippingOverlay", without - wall),)


def _verified_full_replay(evaluation: FullPlanEvaluation) -> bool:
    receipt = evaluation.verification
    return receipt.scope == "full" and len(receipt.gates) == REQUIRED_GATE_COUNT and receipt.passed


def _candidate_requires_target_synthesis(operations: tuple[RewriteOp, ...]) -> bool:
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
    return _ordered_unique(op_ids)


def _build_plan_candidate_workspace_grants(
    records: tuple[tuple[WitnessCandidate, tuple[str, ...]], ...],
    region_summaries: tuple[FusedRegionSummary, ...],
    step_eval: StepEvaluation,
    *,
    case: Case | None = None,
) -> tuple[tuple[ResidentGrantEntry, ...], WitnessRejection | None]:
    """Delegate candidate HBM workspace grant materialization to the single placed materializer."""
    return materialize_candidate_workspace_grants(records, region_summaries, step_eval, case=case)


class _MemoryGatedTrialSearch(_TrialSearch):
    """``_TrialSearch`` subclass enforcing dynamic ``ResidentMemoryReceipt`` HBM admission before frontier update."""

    remaining: int

    def __init__(
        self,
        dossier: ScenarioDossier,
        max_trials: int,
        *,
        workspace_records_by_plan: dict[str, tuple[tuple[WitnessCandidate, tuple[str, ...]], ...]],
        memory_receipt_by_plan: dict[str, ResidentMemoryReceipt],
        extra_grants_by_plan: dict[str, tuple[ResidentGrantEntry, ...]],
        witness_rejections: list[WitnessRejection],
        dual_program: ResourceChoiceProgram | None = None,
        event_dag: EventDagSpec | None = None,
        dual_certificate: OptimalityCertificate | None = None,
        deadline_mono: float | None = None,
    ) -> None:
        super().__init__(
            dossier,
            max_trials,
            dual_program=dual_program,
            event_dag=event_dag,
            dual_certificate=dual_certificate,
            deadline_mono=deadline_mono,
        )
        self._scenario_handle = dossier.handle
        self._workspace_records_by_plan = workspace_records_by_plan
        self._memory_receipt_by_plan = memory_receipt_by_plan
        self._extra_grants_by_plan = extra_grants_by_plan
        self._witness_rejections = witness_rejections
        self._memory_context_cache = _WitnessMemoryCache()

    def memory_context_for(
        self,
        scen: ResolvedScenario,
        lowered_views: Mapping[int, tuple[RequestView, ...]] | None,
    ) -> tuple[_ReceiptMemory, ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]]:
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
        if cached is not None:
            return cached
        plan: RewritePlan = self.best_plan
        evaluation: FullPlanEvaluation = self.best_eval
        best_scen = _baseline(self._scenario_handle, plan).scenario
        best_views = best_scen.atomic_step.graph.request_views
        best_mem, best_base_receipt, best_grants_cache = self.memory_context_for(best_scen, best_views)
        receipt, _ = recompute_witness_memory_receipt(
            best_scen.case,
            best_scen.step,
            plan=plan,
            applied=evaluation.applied,
            region_summaries=evaluation.region_summaries,
            step_eval=evaluation.step_eval,
            extra_grants=best_extra_grants,
            lowered_views=best_views,
            candidate_id=best_digest,
            occurrence="unified_region_best",
            memory_model=best_mem,
            base_receipt=best_base_receipt,
            receipt_cache=best_grants_cache,
        )
        return receipt

    def finalize(self, plan: RewritePlan) -> FullPlanEvaluation:
        from mindie_agent.sim.rewrite.oracle import _baseline
        from mindie_agent.sim.rewrite.schema import plan_sha256

        finalize: Callable[[RewritePlan], FullPlanEvaluation] = super().finalize
        result = finalize(plan)
        if not _verified_full_replay(result):
            return result
        digest = plan_sha256(plan)
        records = self._workspace_records_by_plan.get(digest, ())
        scen = _baseline(self._scenario_handle, plan).scenario
        lowered_views = scen.atomic_step.graph.request_views
        cand_grants, place_rej = _build_plan_candidate_workspace_grants(
            records, result.region_summaries, result.step_eval, case=scen.case,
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


def _placed_datapaths_for_scenario(scenario: ResolvedScenario) -> dict[tuple[int, int], DatapathCapabilitySpec]:
    """Derive per-``(replica, stage)`` datapaths from ``PhysicalRankMap.stage_ranks`` & ``die_for_rank``."""
    placed_dps: dict[tuple[int, int], DatapathCapabilitySpec] = {}
    mach = scenario.case.machine
    parallel = scenario.case.runtime.parallel
    if not mach.dies:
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
    dual_program: ResourceChoiceProgram | None = None,
    event_dag: EventDagSpec | None = None,
    dual_certificate: OptimalityCertificate | None = None,
    max_trials: int = DEFAULT_MAX_TRIALS,
    allow_target_synthesis: bool = True,
    deadline_mono: float | None = None,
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
        deadline_mono=deadline_mono,
    )
    seed: Callable[[RewritePlan, FullPlanEvaluation], None] = search.seed
    seed(fw_result.best_plan, fw_result.best_eval)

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
            forward_specs_by_plan[cand_digest] = _ordered_unique((*inherited_specs, *extra_specs))
        inherited_ws = workspace_records_by_plan.get(base_digest, ())
        added_ws = ((cand, _candidate_op_ids(cand)),) if cand is not None else ()
        if inherited_ws or added_ws:
            workspace_records_by_plan[cand_digest] = inherited_ws + added_ws

    def candidates(base: RewritePlan, scenario: ResolvedScenario, stage: str) -> Iterator[RewritePlan]:
        ops = _unique_ops(op for _, op in _atomic_ops(scenario))
        paths = tuple(datapath_for_die(device) for device in scenario.case.machine.dies)
        if stage == _STREAM_RETUNE:
            _, evaluation = search.frontier.get(base.base_graph_sha256, (base, None))
            applied = evaluation.applied if evaluation is not None else None
            placed_ops = _unique_ops(applied.executable) if applied is not None else ops
            atomic_ids = {op.op_id for op in ops}
            handles: tuple[tuple[str, OpRef], ...] = ()
            if applied is not None:
                handles = tuple(
                    (op_id, OpRef("result_of", edit_id))
                    for edit_id, output in ((entry.edit_id, entry.op_ids) for entry in applied.handles)
                    for op_id in output
                    if len(output) == 1 and op_id not in atomic_ids
                )
            stream_candidates: Callable[
                [ResolvedScenario, tuple[OpSpec, ...], tuple[tuple[str, OpRef], ...]], Iterator[StreamSchedule],
            ] = _stream_candidates
            make_stream_plan: Callable[[RewritePlan, str, StreamSchedule], RewritePlan] = _stream_plan
            stream_iter = stream_candidates(scenario, placed_ops, handles)
            first = next(stream_iter, None)
            search.note_eligible(1 if first is not None else 0)
            if first is not None:
                first_plan = make_stream_plan(base, stage, first)
                _record_plan_state(base, first_plan)
                yield first_plan
                for operation in stream_iter:
                    next_plan = make_stream_plan(base, stage, operation)
                    _record_plan_state(base, next_plan)
                    yield next_plan
            return
        if not paths:
            return
        regions = scenario.semantic_regions
        if not regions and ops:
            regions = CanonicalOriginSpine.build_semantic_regions(
                ops, parallel=scenario.scenario_contract.parallel.value_or(scenario.case.runtime.parallel),
                quant_plan=scenario.runtime_quant_plan, stack_id=scenario.stack_id,
            )
        families: tuple[str, ...]
        if stage == _CATLASS:
            families = ("sibling_projection",) if any(
                region.kind == "linear_projection" and region.sibling_group_key for region in regions
            ) else ()
        else:
            kinds = {region.kind for region in regions}
            families = tuple(family for family, supported in _ALGEBRAIC_WITNESSES_BY_REGION if kinds & supported)
        if not families:
            return
        placed_dps = _placed_datapaths_for_scenario(scenario)
        primary_dp = next(iter(placed_dps.values()), paths[0])
        aic, aiv = min(p.aic_count for p in paths), min(p.aiv_count for p in paths)
        bottlenecks = {item.op_id: item.duration_ms for item in dossier.bottleneck_ops}
        fw_cands, fw_rejs = generate_forward_witness_candidates(
            scenario,
            datapath=primary_dp,
            aic_budget=aic,
            aiv_budget=aiv,
            families=families,
            bottleneck_ops=bottlenecks,
            placed_datapaths=placed_dps or None,
            compile_memo=compile_memo,
            site_limit=search.remaining,
        )
        all_witness_rejections.extend(fw_rejs)
        eligible = (
            fw_cands
            if allow_target_synthesis
            else tuple(c for c in fw_cands if not _candidate_requires_target_synthesis(c.operations))
        )
        search.note_eligible(len(eligible))
        for cand in eligible:
            # Oracle screening can discard a plan before its placed-memory gate runs.
            if cand.extra_hbm_workspace_bytes > 0 and not cand.placed_hbm_workspaces:
                lowered_views = scenario.atomic_step.graph.request_views
                _, base_receipt, _ = search.memory_context_for(scenario, lowered_views)
                oom_rej = _reject_oversized_scalar_workspace(cand, base_receipt)
                if oom_rej is not None:
                    all_witness_rejections.append(oom_rej)
                    search.generated += 1
                    search.rejected += 1
                    search.rejection_reasons[oom_rej.reason] += 1
                    continue
            cand_plan = append_witness_operations(base, stage, cand.operations)
            added_specs = tuple(
                spec for spec in (cand.catlass_spec, cand.dsl_spec, cand.fuse_spec) if spec is not None
            )
            _record_plan_state(base, cand_plan, added_specs, cand=cand)
            yield cand_plan

    search_bases: Callable[[ScenarioDossier, _TrialSearch], Iterator[tuple[RewritePlan, ResolvedScenario]]] = _search_bases
    interleave: Callable[[Iterable[Iterator[RewritePlan]]], Iterator[RewritePlan]] = _interleave
    search_stage: Callable[[str, Iterable[RewritePlan], int], None] = search.stage
    for index, stage in enumerate(UNIFIED_REGION_STAGES):
        if search.expired():
            break
        limit = search.remaining // (len(UNIFIED_REGION_STAGES) - index)
        bases = tuple(search_bases(dossier, search))
        search_stage(
            stage,
            interleave(candidates(base, scenario, stage) for base, scenario in bases),
            limit,
        )

    best_plan: RewritePlan = search.best_plan
    best_eval: FullPlanEvaluation = search.best_eval
    best_digest = plan_sha256(best_plan)
    best_extra_grants = extra_grants_by_plan.get(best_digest, ())
    best_receipt = search.resolve_best_receipt(best_digest, best_extra_grants)
    specs = list(_ordered_unique(summary.spec.value for summary in best_eval.region_summaries if summary.spec.present))
    for matched_spec in forward_specs_by_plan.get(best_digest, ()):
        if matched_spec not in specs:
            specs.append(matched_spec)
    return UnifiedRegionSolveResult(
        best_plan=best_plan,
        best_eval=best_eval,
        best_wall_ns=best_eval.wall_ns,
        catlass_specs=tuple(s for s in specs if isinstance(s, CatlassKernelSpec)),
        dsl_specs=tuple(s for s in specs if isinstance(s, DslKernelSpec)),
        fuse_specs=tuple(s for s in specs if isinstance(s, FuseRegionSpec)),
        stage_history=tuple(search.history),
        tried_candidates=search.tried,
        search_stats=search.stats(),
        witness_rejections=_ordered_unique(all_witness_rejections),
        memory_receipt=best_receipt,
        extra_workspace_grants=best_extra_grants,
        stage_provenance=tuple(search.provenance),
    )


_RECURRENT_WY_ATTN_KINDS = frozenset({"kda", "gdn"})
_WY_SYNTH_MAX_TRIALS = 2
_WY_FAST_PROBE_TRIAL_LIMIT = 1


def _case_supports_recurrent_wy_target(case: Case, request: StepRequest) -> bool:
    """Return True when speculative decode has AIC Cube units and KDA/GDN layers."""
    if request.phase != "decode" or not any(d.compute_units > 0 for d in case.machine.dies):
        return False
    views = request.requests + tuple(view for _, placed in request.requests_by_replica for view in placed)
    speculative = (
        request.tokens > 1
        or any(not view.padding and view.draft_verify and view.verify_query_len > 1 for view in views)
        or resolve_speculative_proposals(case.runtime) > 0
    )
    return speculative and (
        case.model.attention in _RECURRENT_WY_ATTN_KINDS
        or any(plan.attention in _RECURRENT_WY_ATTN_KINDS for plan in case.model.layer_plans)
    )


def _recurrent_wy_flags(case: Case) -> tuple[bool, bool]:
    fields = case.runtime.metadata
    return (
        entry_value(fields, "wy_cube_speculative_verify").value_or(False) is True,
        entry_value(fields, "async_recover_ssm_commit").value_or(False) is True,
    )


def _with_recurrent_wy_flags(case: Case, *, enabled: bool) -> Case:
    """Bind target-track WY Cube verify and async RecoverSSM commit declarations."""
    if not enabled and not any(_recurrent_wy_flags(case)):
        return case
    overrides: tuple[tuple[str, JsonValue], ...] = (
        ("wy_cube_speculative_verify", enabled), ("async_recover_ssm_commit", enabled),
    )
    if enabled:
        overrides += (("recover_ssm", True), ("feature_track", "target"))
    keys = {key for key, _ in overrides}
    runtime = case.runtime
    fields = tuple((key, val) for key, val in runtime.metadata if key not in keys)
    return replace(case, runtime=replace(
        runtime, recover_ssm=enabled or runtime.recover_ssm, metadata=fields + overrides,
    ))


def _synthesize_recurrent_wy_target(
    eff_case: Case,
    request: StepRequest,
    *,
    eff_stack_id: str,
    replay: ReplayOptions,
    budget: EvalBudget,
    eff_spine: StepCompiler | None,
    primitives: _PrimitiveTrainingStore | None,
    primitive_table: PrimitiveTable | None,
    allow_unbound_formula: bool,
    max_trials: int,
    framework_seed: FrameworkSolveResult | None = None,
) -> tuple[ScenarioDossier, UnifiedRegionSolveResult] | None:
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
    seed_u_ns, seed_m_ns = target_dossier.u_wall_ns, target_dossier.m_wall_ns
    best_plan = target_dossier.mainline_plan
    best_eval = finalize_plan(
        target_dossier.handle, best_plan, budget=budget,
        allow_unbound_formula=bool(allow_unbound_formula),
    )
    best_ns = best_eval.wall_ns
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
        if seeded_eval is not None and _verified_full_replay(seeded_eval) and (
            not _verified_full_replay(best_eval) or seeded_eval.wall_ns <= best_ns
        ):
            best_plan = framework_seed.best_plan
            best_eval = seeded_eval
            best_ns = seeded_eval.wall_ns
    from mindie_agent.sim.rewrite.schema import plan_sha256

    wy_rows = tuple(
        row for row in best_eval.step_eval.operators
        if row.op_spec.present and row.op_spec.value.execution.recurrent.wy_cube_speculative_verify.value_or(False)
    )
    wy_ops = _ordered_unique(row.occurrence.op_id for row in wy_rows)
    wy_abi_id = "recurrent_wy_cube_verify" if wy_rows else ""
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
        winning_abi_id=wy_abi_id,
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
        if not _verified_full_replay(best_eval):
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
        target_dossier.handle.scenario,
        primitive_table=_resolve_effective_primitive_table(target_dossier, primitive_table),
    )
    t_unified = solve_unified_regions(
        target_dossier,
        t_fw,
        dual_report=t_pricing,
        max_trials=min(int(max_trials), _WY_SYNTH_MAX_TRIALS),
        allow_target_synthesis=True,
        deadline_mono=budget.deadline_mono,
    )
    if not _verified_full_replay(t_unified.best_eval):
        return None
    t_unified = replace(
        t_unified,
        stage_history=(wy_hist_entry, *t_unified.stage_history),
        stage_provenance=(wy_prov, *t_unified.stage_provenance),
    )
    return target_dossier, t_unified


def _resolve_effective_primitive_table(dossier: ScenarioDossier, explicit_table: PrimitiveTable | Literal[False] | None) -> PrimitiveTable | None:
    if explicit_table is False:
        return None
    if explicit_table is not None:
        return explicit_table
    return dossier.handle.evaluation_context.bindings.primitive_table


def solve_five_level_ladder(
    case: CaseInput,
    request: StepRequest,
    *,
    spine: StepCompiler | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: _PrimitiveTrainingStore | None = None,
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

    parsed = parse_case(case)
    base_case = _with_recurrent_wy_flags(parsed, enabled=False)
    eval_budget = EvalBudget(deadline_mono=_evaluation_deadline(_slot_value(replay.deadline_mono)))
    scenario_request = ScenarioRequest(base_case, request, stack_id if stack_id is not None else "", replay, primitive_table=primitive_table)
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
    scenario = dossier.handle.scenario
    eff_case, eff_stack_id = scenario.case, scenario.stack_id
    framework = solve_framework(dossier, max_trials=max_trials, deadline_mono=eval_budget.deadline_mono)
    dsl = solve_unified_regions(
        dossier,
        framework,
        max_trials=max_trials,
        allow_target_synthesis=True,
        deadline_mono=eval_budget.deadline_mono,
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
    program, dag, names = build_dual_inputs_from_scenario(
        resolved, primitive_table=eff_pt, rate_mode=eff_rate_mode,
        semantic_origin=origin_scenario, applied=dsl.best_eval.applied,
        region_summaries=dsl.best_eval.region_summaries,
    )
    certificate, subgradient = certify_lower_bound(program, dag)
    names_by_index = dict(zip(subgradient.resource_names, names, strict=True))
    subgradient = replace(
        subgradient,
        resource_names=names,
        tight_resources=tuple(names_by_index[name] for name in subgradient.tight_resources),
    )
    lower_bound = certificate.l_star_lean_ns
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
    l_global = global_cert.l_global_ns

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
    from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry

    t_sim, report_root, report_ship, report_fused = m, l_global, l_cur_ship, lower_bound
    report_u_cur, report_u_fused = u_cur_ns, a_dsl
    attributions = (
        attribute_ladder_witness_gains(
            ordered_telescope=ordered_telescope,
            ship_scenario=ship_scenario,
            resolved_scenario=resolved,
            mainline_step=dossier.mainline_eval,
            framework_plan=framework.best_plan,
            dsl_plan=dsl.best_plan,
            t_sim_ns=t_sim,
            u_fused_ns=report_u_fused,
            abi_registry=resolve_abi_registry(),
        ) if report_u_fused < t_sim else ()
    )
    dual_track_bounds = DualTrackBoundSummary(
        t_sim_ns=t_sim,
        l_global_ns=report_root,
        l_cur_ship_ns=report_ship,
        l_cur_fused_ns=report_fused,
        u_cur_ns=report_u_cur,
        u_fused_ns=report_u_fused,
        attributions=attributions,
    )
    deltas = (u - m, m - a_fw, a_fw - a_dsl, a_dsl - lower_bound)
    assert sum(deltas) == u - lower_bound
    metrics = FiveLevelLadderMetrics(
        lower_bound,
        lower_bound,
        a_dsl,
        a_fw,
        m,
        u,
        *deltas,
        (100 * deltas[-1] / lower_bound) if lower_bound else 0.0,
        l_global_ns=dual_track_bounds.l_global_ns,
        bound_scope="current_op",
        l_cur_ship_ns=dual_track_bounds.l_cur_ship_ns,
        l_cur_fused_ns=dual_track_bounds.l_cur_fused_ns,
        u_cur_ns=dual_track_bounds.u_cur_ns,
        u_fused_ns=dual_track_bounds.u_fused_ns,
        fusion_breakthrough_ns=dual_track_bounds.fusion_breakthrough_ns,
    )

    unmerge_eval, mainline_eval, framework_eval, dsl_eval = (
        replace(ev, stack_id=ev.stack_id or eff_stack_id)
        for ev in (
            dossier.unmerge_eval,
            dossier.mainline_eval,
            framework.best_eval.step_eval,
            dsl.best_eval.step_eval,
        )
    )
    regions = _by_region((unmerge_eval, mainline_eval, framework_eval, dsl_eval))
    reconciliation = (
        sum(region.u_wall_ns for region in regions) - u,
        sum(region.m_wall_ns for region in regions) - m,
        sum(region.fw_wall_ns for region in regions) - a_fw,
        sum(region.dsl_wall_ns for region in regions) - a_dsl,
    )
    if any(abs(gap) > SHIPPING_REGRESSION_TOLERANCE_NS for gap in reconciliation):
        raise ValueError(f"region wall attribution does not reconcile: {reconciliation}")

    verification = dsl.best_eval.verification
    plan = dsl.best_plan
    loo_budget = min(len(plan.edits), max(1, int(max_trials))) if plan.edits else 0
    search = _TrialSearch(dsl_dossier, loo_budget, deadline_mono=eval_budget.deadline_mono)
    seed: Callable[[RewritePlan, FullPlanEvaluation], None] = search.seed
    seed(plan, dsl.best_eval)
    regression = _shipping_regression(verification, u, m)
    if regression is not None:
        verification = replace(verification, shipping_regression=regression)
    impacts = tuple((item.edit_id, item.impact_ns) for item in framework.loo_impacts) if plan == framework.best_plan else ()
    if len(impacts) < loo_budget:
        loo_impacts: Callable[[RewritePlan, int, int], tuple[tuple[str, int], ...]] = search.loo
        remaining: int = search.remaining
        impacts = loo_impacts(plan, a_dsl, remaining)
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
    combined_stats = framework.search_stats.merge(dsl.search_stats)
    coverage_gaps = dossier.handle.evaluation_context.bindings.primitive_coverage_gaps
    return FiveLevelReport(
        FIVE_LEVEL_REPORT_SCHEMA,
        dossier.scenario_digest,
        metrics,
        certificate,
        subgradient,
        waterfall,
        framework.best_plan,
        dsl.best_plan,
        dsl.catlass_specs,
        dsl.dsl_specs,
        dsl.fuse_specs,
        unmerge_eval, mainline_eval, framework_eval, dsl_eval,
        verification,
        search_stats=combined_stats,
        primitive_coverage_gaps=coverage_gaps,
        global_dual_certificate=global_cert,
        global_dual_subgradient=global_subgrad,
        dual_track_bounds=dual_track_bounds,
        witness_rejections=dsl.witness_rejections,
    )


def _resolve_primitive_table_digest(handle: ScenarioHandle, case: Case, explicit_table: PrimitiveTable | Literal[False] | None) -> str:
    from mindie_agent.sim.rewrite import primitive_table_digest_token

    context = handle.evaluation_context
    table = context.bindings.primitive_table or explicit_table
    token = primitive_table_digest_token(table)
    if isinstance(table, PrimitiveTable) and token is not None:
        return token
    return canonical_sha256((case.machine.sku or case.machine.name, token))


def _replica_batch_counts(case: Case, seqs: int | tuple[int, ...] | None) -> int | tuple[int, ...]:
    """Map scalar or cohort sequence counts onto physical DP replicas via canonical ``cohorts``."""
    if not (isinstance(seqs, (tuple, list)) and seqs):
        return max(0, seqs) if isinstance(seqs, int) else 1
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
) -> tuple[tuple[RequestView, ...] | None, dict[int, tuple[RequestView, ...]] | None]:
    """Preserve shared-prefix identity from ``case.workload.requests`` on scalar-batch steps."""
    if case.runtime.prefix_cache_mode != "shared":
        return None, None
    wl_reqs = case.workload.requests
    if not wl_reqs:
        return None, None
    if not any(
        (max(0, min(ctx, spec.prefix_tokens)) > 0)
        or spec.prefix_cache_key
        for spec in wl_reqs
    ):
        return None, None
    def _make_views(rep: int, count: int) -> tuple[RequestView, ...]:
        views: list[RequestView] = []
        for idx in range(max(0, count)):
            spec = wl_reqs[idx % len(wl_reqs)]
            p_tok = max(0, min(ctx, spec.prefix_tokens))
            p_key = spec.prefix_cache_key
            views.append(RequestView.create(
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
    views_by_replica: Mapping[int, tuple[RequestView, ...]],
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
            if not v.padding
        )
        if active_views != expected:
            return False
    return True


class _MemoryReceiptOptions(TypedDict):
    phase: str
    occurrence: str
    extra_grants: tuple[ResidentGrantEntry, ...]
    allocation_context_digest: str


def _compute_resident_memory_receipt(
    case: Case,
    request: StepRequest,
    *,
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None = None,
    occurrence: str = "steady",
    extra_grants: tuple[ResidentGrantEntry, ...] = (),
    allocation_context_digest: str = "",
) -> ResidentMemoryReceipt:
    """Forward original request views / per-replica batches directly to ``Memory.resident_memory_receipt``."""
    mem = Memory(case)
    common: _MemoryReceiptOptions = {
        "phase": request.phase,
        "occurrence": occurrence,
        "extra_grants": extra_grants,
        "allocation_context_digest": allocation_context_digest,
    }
    if request.requests_by_replica:
        placed: dict[int, tuple[RequestView, ...]] = dict(request.requests_by_replica)
        return mem.resident_memory_receipt(request_views_by_replica=placed, **common)
    if request.requests:
        return mem.resident_memory_receipt(request_views=request.requests, **common)
    total_replicas = case.runtime.parallel.dp * case.runtime.parallel.external_dp
    expected_batches = _replica_batch_counts(case, request.sequences)
    if lowered_views:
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
    batch_per_dp = expected_batches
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


def _stage_memory_allocation_descriptor(
    case: Case, request: StepRequest, *,
    applied: AppliedPlan | None = None, region_summaries: tuple[FusedRegionSummary, ...] = (),
    step_eval: StepEvaluation | None = None, lowered_views: Mapping[int, tuple[RequestView, ...]] | None = None,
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
    rewrite_inputs = (
        applied.quant_contracts, applied.hoisted_load_time_sites, applied.hoisted_load_time,
        applied.in_place_aliases, applied.tile_bindings, applied.template_bindings,
        applied.collective_rewrites, applied.streams,
    ) if applied is not None else ()
    operator_inputs = tuple(
        (_occurrence_key(row.occurrence), row.stream, row.implementation, row.shape, row.dtype)
        for row in step_eval.operators
    ) if step_eval is not None else ()
    pipelines = tuple(
        (_occurrence_key(row.owner), row.implementation, row.member_op_ids, row.absorbed_source_op_ids)
        for row in step_eval.pipelines
    ) if step_eval is not None else ()
    digest = canonical_sha256((
        rt.parallel, tuple((d.rank, d.hbm_bytes, d.buffers) for d in case.machine.dies),
        rt.gpu_memory_utilization, rt.kv_block_size, rt.recover_ssm, rt.engram_cpu_offload,
        rt.async_scheduling, rt.memory, _recurrent_wy_flags(case),
        entry_value(rt.metadata, "vision_accounting").value_or(JsonNull.NULL),
        entry_value(rt.metadata, "sparse_kv_offload").value_or(JsonNull.NULL),
        entry_value(rt.metadata, "rank_token_owners").value_or(JsonNull.NULL),
        request.phase, request.tokens, request.context, request.sequences,
        request.requests, request.requests_by_replica, tuple(sorted(lowered_views.items())) if lowered_views else (),
        tuple(grant.to_dict() for grant in grants), rewrite_inputs, operator_inputs, pipelines,
    ))
    return digest, grants


def _resolve_stage_memory_receipt(
    case: Case, request: StepRequest, *, stage_id: StageId,
    prev_receipt: ResidentMemoryReceipt | None, prev_alloc_digest: str,
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None = None, applied: AppliedPlan | None = None,
    region_summaries: tuple[FusedRegionSummary, ...] = (), step_eval: StepEvaluation | None = None,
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


def _certify_root(
    scenario: ResolvedScenario, primitive_table: PrimitiveTable | None, *,
    hardware_env: ResolvedHardwareEnv | None = None,
) -> tuple[OptimalityCertificate, DualSubgradientReport]:
    if primitive_table is not None:
        return certify_global_pre_lowering_bound(
            scenario, primitive_table=primitive_table, rate_mode="certified_upper_capacity", hardware_env=hardware_env,
        )
    program, dag, _ = build_dual_inputs_from_scenario(scenario)
    return certify_lower_bound(program, dag)


def summarize_origin_dual_track_bounds(
    case: Case,
    request: StepRequest,
    origin: EvaluatedOriginReceipt,
    *,
    primitive_table: PrimitiveTable,
    tiered_ladder: TieredOptimizationLadder | None = None,
) -> DualTrackBoundSummary:
    """Use the evaluated incumbent as the feasible witness for both tracks."""
    span_ns = origin.summary.step_span_ns or round(origin.summary.step_span_us * NS_PER_US)
    if tiered_ladder is None:
        from mindie_agent.sim.rewrite.apply import resolve_scenario

        scenario = resolve_scenario(case, request, stack_id=None, primitive_table=primitive_table)
        cert, _ = _certify_root(scenario, primitive_table, hardware_env=origin.hardware_env)
        root_ns = cert.l_global_ns
    else:
        if round(tiered_ladder.l5_step_ms * NS_PER_MS) != span_ns:
            raise ModelingError("dual_track_tiered_origin_span_mismatch")
        root_ns = round(tiered_ladder.hardware_l_star_ms * NS_PER_MS)
    current_ns = max(root_ns, round(origin.summary.l_star_step_us * NS_PER_US))
    return DualTrackBoundSummary(
        t_sim_ns=span_ns,
        l_global_ns=root_ns,
        l_cur_ship_ns=current_ns,
        l_cur_fused_ns=current_ns,
        u_cur_ns=span_ns,
        u_fused_ns=span_ns,
    )


def _build_stage_receipt(
    *,
    stage_id: StageId,
    stack_track: StackTrack,
    step_eval: StepEvaluation,
    scenario_digest: str,
    primitive_table_digest: str,
    plan_digest: str,
    l_star_ns: int,
    memory_receipt: ResidentMemoryReceipt,
    stack_id: str = "",
    status: StageCommitStatus = "committed",
    rejection_reason: str = "",
) -> StageReceipt:
    span_ns = max(0, round(step_eval.span_ms * NS_PER_MS))
    existing_pt = step_eval.primitive_table_digest.strip()
    if existing_pt and existing_pt != primitive_table_digest:
        raise ModelingError(
            f"stage_receipt_primitive_table_digest_mismatch:{stage_id}:{existing_pt}!={primitive_table_digest}"
        )
    eff_eval_stack = step_eval.stack_id.strip() or stack_id
    bound_eval = replace(step_eval, primitive_table_digest=primitive_table_digest, stack_id=eff_eval_stack)
    by_occ: dict[str, int] = defaultdict(int)
    idle_ns = 0
    for owner, duration in _partition(bound_eval):
        if owner is None:
            idle_ns += duration
        else:
            by_occ[_occurrence_label(owner)] += duration
    identity: dict[str, str] = {
                "scenario_digest": scenario_digest,
                "graph_id": bound_eval.graph_id,
                "plan_sha256": plan_digest,
                "primitive_table_digest": primitive_table_digest,
    }
    exec_key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return StageReceipt(
        stage_id=stage_id, stack_track=stack_track, start_tick_ns=0, end_tick_ns=span_ns, span_ns=span_ns,
        l_star_ns=int(l_star_ns), l_star_valid=(status == "committed"),
        execution_key_sha256=exec_key, plan_sha256=plan_digest,
        idle_or_wait_ns=idle_ns, exposed_ns_by_occ=tuple(by_occ.items()),
        committed_case_digest=scenario_digest, status=status,
        primitive_table_digest=primitive_table_digest, step_eval=Slot.of(bound_eval),
        memory_receipt=Slot.of(memory_receipt), rejection_reason=rejection_reason,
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
    cand_dossier: ScenarioDossier, plan: RewritePlan, step_eval: StepEvaluation, *,
    stage_id: StageId, stack_track: StackTrack, request: StepRequest,
    prev_receipt: ResidentMemoryReceipt | None, prev_alloc_digest: str,
    root_l_star_ns: int, pt_digest: str, stack_id: str,
    scenario_digest: str, applied: AppliedPlan | None = None, region_summaries: tuple[FusedRegionSummary, ...] = (),
    resolved: ResolvedScenario | None = None, extra_workspace_grants: tuple[ResidentGrantEntry, ...] = (),
) -> tuple[StageReceipt, str]:
    from mindie_agent.sim.rewrite.oracle import _baseline
    from mindie_agent.sim.rewrite.schema import plan_sha256

    scen = resolved if resolved is not None else _baseline(cand_dossier.handle, plan).scenario
    views = scen.atomic_step.graph.request_views
    mem, alloc_digest = _resolve_stage_memory_receipt(
        scen.case, request, stage_id=stage_id,
        prev_receipt=prev_receipt, prev_alloc_digest=prev_alloc_digest,
        lowered_views=views, applied=applied, region_summaries=region_summaries, step_eval=step_eval,
        extra_workspace_grants=extra_workspace_grants,
    )
    if round(step_eval.span_ms * NS_PER_MS) < root_l_star_ns:
        raise ModelingError("target_step_below_root_certificate")
    return _build_stage_receipt(
        stage_id=stage_id, stack_track=stack_track, step_eval=step_eval,
        scenario_digest=scenario_digest, primitive_table_digest=pt_digest,
        plan_digest=plan_sha256(plan), l_star_ns=root_l_star_ns, memory_receipt=mem, stack_id=stack_id,
    ), alloc_digest


def _build_stage_pricing(
    base_resolved: ResolvedScenario, *, primitive_table: PrimitiveTable | None = None,
) -> DualSubgradientReport:
    rate_mode = "certified_upper_capacity" if primitive_table is not None else "engine_ceiling"
    prog0, dag0, names0 = build_dual_inputs_from_scenario(
        base_resolved, primitive_table=primitive_table, rate_mode=rate_mode,
    )
    _, pricing = certify_lower_bound(prog0, dag0)
    by_idx = dict(zip(pricing.resource_names, names0, strict=True))
    return replace(pricing, resource_names=names0, tight_resources=tuple(by_idx[k] for k in pricing.tight_resources))


def _evaluate_stage1_ops_config(
    dossier: ScenarioDossier, stage0: StageReceipt, *, stage0_alloc_digest: str, eff_case: Case, request: StepRequest,
    base_resolved: ResolvedScenario, base_track: StackTrack, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int, stack_id: str = "",
    controller: FrameworkSolveBudget | None = None,
) -> tuple[StageReceipt, str, FrameworkSolveResult | None, DualSubgradientReport | None]:
    """Stage 1: optimize merged shipping stack ops/config/collective/stream/prefetch switches."""
    if comparison_policy == "simulation_only" or stack_track == "eager":
        return _clone_identity_stage(stage0, stage_id="stage1_ops_config", stack_track=base_track), stage0_alloc_digest, None, None

    pricing = _build_stage_pricing(base_resolved, primitive_table=primitive_table)
    ship_result = solve_framework(dossier, dual_report=pricing, max_trials=max_trials, track_override="shipping", budget_controller=controller)
    if comparison_policy == "monotonic_optimization" and ship_result.upper_bound_eval is not None and ship_result.upper_bound_plan is not None:
        ship_result = replace(
            ship_result, best_plan=ship_result.upper_bound_plan, best_eval=ship_result.upper_bound_eval,
            best_wall_ns=ship_result.upper_bound_eval.wall_ns,
        )
    s1_eval = ship_result.best_eval.step_eval
    if comparison_policy == "monotonic_optimization" and max(0, round(s1_eval.span_ms * NS_PER_MS)) > stage0.span_ns:
        return _clone_identity_stage(stage0, stage_id="stage1_ops_config", stack_track="shipping"), stage0_alloc_digest, None, pricing
    stage1, s1_alloc_digest = _commit_stage_receipt(
        dossier, ship_result.best_plan, s1_eval, stage_id="stage1_ops_config", stack_track="shipping",
        request=request, prev_receipt=_slot_value(stage0.memory_receipt), prev_alloc_digest=stage0_alloc_digest,
        applied=ship_result.best_eval.applied, region_summaries=ship_result.best_eval.region_summaries,
        root_l_star_ns=stage0.l_star_ns, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
    )
    return stage1, s1_alloc_digest, ship_result, pricing


def _evaluate_stage2_framework(
    dossier: ScenarioDossier, stage1: StageReceipt, *, stage1_alloc_digest: str, eff_case: Case, request: StepRequest,
    stage1_result: FrameworkSolveResult | None, pricing: DualSubgradientReport | None,
    base_resolved: ResolvedScenario, base_track: StackTrack, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int, stack_id: str = "",
    controller: FrameworkSolveBudget | None = None,
) -> tuple[StageReceipt, str, FrameworkSolveResult | None, DualSubgradientReport | None]:
    """Stage 2: evaluate unmerged PR ``ManifestBinding`` switches on top of Stage 1."""
    if comparison_policy == "simulation_only" or stack_track not in {"proposed", "target"}:
        return _clone_identity_stage(stage1, stage_id="stage2_unmerged_pr", stack_track=base_track), stage1_alloc_digest, stage1_result, pricing

    eff_pricing = pricing if pricing is not None else _build_stage_pricing(base_resolved, primitive_table=primitive_table)
    seed_pair = (stage1_result.best_plan, stage1_result.best_eval) if stage1_result is not None else None
    framework_result = solve_framework(
        dossier, dual_report=eff_pricing, max_trials=max_trials,
        track_override="proposed", initial_seed=seed_pair, stages=("F1_local_k1",), budget_controller=controller,
    )
    if comparison_policy == "monotonic_optimization" and framework_result.upper_bound_eval is not None and framework_result.upper_bound_plan is not None:
        framework_result = replace(
            framework_result, best_plan=framework_result.upper_bound_plan, best_eval=framework_result.upper_bound_eval,
            best_wall_ns=framework_result.upper_bound_eval.wall_ns,
        )
    fw_eval = framework_result.best_eval.step_eval
    if comparison_policy == "monotonic_optimization" and max(0, round(fw_eval.span_ms * NS_PER_MS)) > stage1.span_ns:
        return _clone_identity_stage(stage1, stage_id="stage2_unmerged_pr", stack_track="proposed"), stage1_alloc_digest, stage1_result, eff_pricing
    stage2, s2_alloc_digest = _commit_stage_receipt(
        dossier, framework_result.best_plan, fw_eval, stage_id="stage2_unmerged_pr", stack_track="proposed",
        request=request, prev_receipt=_slot_value(stage1.memory_receipt), prev_alloc_digest=stage1_alloc_digest,
        applied=framework_result.best_eval.applied, region_summaries=framework_result.best_eval.region_summaries,
        root_l_star_ns=stage1.l_star_ns, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
    )
    return stage2, s2_alloc_digest, framework_result, eff_pricing


def _evaluate_stage3_target(
    dossier: ScenarioDossier, stage2: StageReceipt, *, stage2_alloc_digest: str,
    framework_result: FrameworkSolveResult | None, pricing: DualSubgradientReport | None,
    ext_plan: RewritePlan | None, stack_track: StackTrack, comparison_policy: ComparisonPolicy,
    budget: EvalBudget, primitive_table: PrimitiveTable | None, pt_digest: str, max_trials: int,
    allow_unbound_formula: bool, stack_id: str = "", eff_case: Case, request: StepRequest,
    allow_wy_synth: bool = True, replay: ReplayOptions = _DEFAULT_REPLAY,
    eff_spine: StepCompiler | None = None, primitives: _PrimitiveTrainingStore | None = None,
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
        if not _verified_full_replay(ext_eval):
            return _clone_identity_stage(
                stage2, stage_id="stage3_target_after", stack_track="target",
                status="rejected_by_policy", rejection_reason="external_rewrite_plan_verification_failed",
            )
        ext_step = ext_eval.step_eval
        if comparison_policy == "monotonic_optimization" and max(0, round(ext_step.span_ms * NS_PER_MS)) > stage2.span_ns:
            return _clone_identity_stage(stage2, stage_id="stage3_target_after", stack_track="target")
        stage3, _ = _commit_stage_receipt(
            dossier, ext_plan, ext_step, stage_id="stage3_target_after", stack_track="target",
            request=request, prev_receipt=_slot_value(stage2.memory_receipt), prev_alloc_digest=stage2_alloc_digest,
            applied=ext_eval.applied, region_summaries=ext_eval.region_summaries,
            root_l_star_ns=stage2.l_star_ns, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=dossier.scenario_digest,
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
        if wy_cand is not None and max(0, round(wy_cand[1].best_eval.step_eval.span_ms * NS_PER_MS)) <= stage2.span_ns:
            cand_dossier, cand_unified = wy_cand
    if cand_unified is None or cand_dossier is None:
        cand_dossier = dossier
        cand_unified = solve_unified_regions(
            dossier, framework_result, dual_report=pricing, max_trials=max_trials, allow_target_synthesis=True,
            deadline_mono=budget.deadline_mono,
        )
    u_eval = cand_unified.best_eval.step_eval
    if comparison_policy == "monotonic_optimization" and max(0, round(u_eval.span_ms * NS_PER_MS)) > stage2.span_ns:
        return _clone_identity_stage(stage2, stage_id="stage3_target_after", stack_track="target")
    stage3, _ = _commit_stage_receipt(
        cand_dossier, cand_unified.best_plan, u_eval, stage_id="stage3_target_after", stack_track="target",
        request=request, prev_receipt=_slot_value(stage2.memory_receipt), prev_alloc_digest=stage2_alloc_digest,
        applied=cand_unified.best_eval.applied, region_summaries=cand_unified.best_eval.region_summaries,
        root_l_star_ns=stage2.l_star_ns, pt_digest=pt_digest, stack_id=stack_id, scenario_digest=cand_dossier.scenario_digest,
        extra_workspace_grants=cand_unified.extra_workspace_grants,
    )
    return stage3


def solve_target_step_receipt(
    case: CaseInput, request: StepRequest, *, spine: StepCompiler | None = None, replay: ReplayOptions = _DEFAULT_REPLAY,
    primitives: _PrimitiveTrainingStore | None = None, primitive_table: PrimitiveTable | None = None, stack_id: str | None = None,
    stack_track: StackTrack = "target", comparison_policy: ComparisonPolicy = "monotonic_optimization",
    rewrite_plan: RewritePlan | Mapping[str, PlainJsonValue] | str | Path | None = None,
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
    caller_has_wy = stack_track == "target" and all(_recurrent_wy_flags(parsed_case))
    base_case = parsed_case if caller_has_wy else _with_recurrent_wy_flags(parsed_case, enabled=False)
    ext_plan = load_rewrite_plan(rewrite_plan) if rewrite_plan is not None else None
    controller = FrameworkSolveBudget(
        max_trials + max_trials + len(("before", "proposed")), defer_deadline_until_search=True,
        deadline_mono=_slot_value(replay.deadline_mono),
    )
    budget = EvalBudget(deadline_mono=_evaluation_deadline(_slot_value(replay.deadline_mono)))
    dossier = prepare_scenario(
        ScenarioRequest(base_case, request, stack_id if stack_id is not None else "", replay, primitive_table=primitive_table),
        budget=budget, spine=spine, primitives=primitives,
        primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
    )
    eff_pt = _resolve_effective_primitive_table(dossier, primitive_table)
    scenario = dossier.handle.scenario
    base_case, eff_stack_id = scenario.case, scenario.stack_id
    pt_digest = _resolve_primitive_table_digest(dossier.handle, base_case, eff_pt)
    unmerge_plan, mainline_plan = dossier.unmerge_plan, dossier.mainline_plan

    base_track: StackTrack = "eager" if stack_track == "eager" else "shipping"
    base_plan = unmerge_plan if stack_track == "eager" else mainline_plan
    base_eval = dossier.unmerge_eval if stack_track == "eager" else dossier.mainline_eval
    base_resolved = _baseline(dossier.handle, base_plan).scenario
    root_certificate, _ = _certify_root(scenario, eff_pt)
    stage0, stage0_alloc_digest = _commit_stage_receipt(
        dossier, base_plan, base_eval, stage_id="before_merged", stack_track=base_track,
        request=request, prev_receipt=None, prev_alloc_digest="",
        root_l_star_ns=root_certificate.l_star_lean_ns, pt_digest=pt_digest, stack_id=eff_stack_id,
        scenario_digest=dossier.scenario_digest, resolved=base_resolved,
    )
    controller.begin_search()
    stage1, stage1_alloc_digest, stage1_result, pricing = _evaluate_stage1_ops_config(
        dossier, stage0, stage0_alloc_digest=stage0_alloc_digest, eff_case=base_case, request=request,
        base_resolved=base_resolved, base_track=base_track, stack_track=stack_track,
        comparison_policy=comparison_policy, primitive_table=eff_pt, pt_digest=pt_digest,
        max_trials=max_trials, stack_id=eff_stack_id, controller=controller,
    )
    stage2, stage2_alloc_digest, framework_result, pricing = _evaluate_stage2_framework(
        dossier, stage1, stage1_alloc_digest=stage1_alloc_digest, eff_case=base_case, request=request,
        stage1_result=stage1_result, pricing=pricing, base_resolved=base_resolved, base_track=base_track,
        stack_track=stack_track, comparison_policy=comparison_policy, primitive_table=eff_pt,
        pt_digest=pt_digest, max_trials=max_trials, stack_id=eff_stack_id, controller=controller,
    )
    stage3 = _evaluate_stage3_target(
        dossier, stage2, stage2_alloc_digest=stage2_alloc_digest, framework_result=framework_result,
        pricing=pricing, ext_plan=ext_plan, stack_track=stack_track, comparison_policy=comparison_policy,
        budget=replace(budget, deadline_mono=_evaluation_deadline(budget.deadline_mono, controller.deadline_mono)),
        primitive_table=eff_pt, pt_digest=pt_digest, max_trials=max_trials,
        allow_unbound_formula=allow_unbound_formula, stack_id=eff_stack_id, eff_case=base_case,
        request=request, allow_wy_synth=not caller_has_wy, replay=replay, eff_spine=spine, primitives=primitives,
    )
    last_committed = stage3 if stage3.status == "committed" else stage2
    return EngineStepReceipt(
        scenario_digest=dossier.scenario_digest, primitive_table_digest=pt_digest,
        comparison_policy=comparison_policy, stages=(stage0, stage1, stage2, stage3),
        final_bound_ns=last_committed.l_star_ns,
    )

def _optimization_proposal(
    level: int, category: str, title: str, target: str, members: tuple[str, ...],
    before_ns: int, after_ns: int, root_ns: int, *,
    status: Literal["committed", "retained_parent", "rejected", "unsupported", "unsearched"],
    feasibility: MegaKernelFeasibilityProof | None = None, plan_digest: str = "",
    before_kernels: int = 0, after_kernels: int = 0, hbm_delta: int = 0, flop_delta: int = 0,
) -> OptimizationProposal:
    gain_ns = before_ns - after_ns
    tradeoff: Literal["none", "recompute_saves_hbm", "cache_saves_compute"] = "none"
    if hbm_delta < 0 and (flop_delta > 0 or category in {"identity_cast", "private_l2_intermediate"}):
        tradeoff = "recompute_saves_hbm"
    elif flop_delta < 0 < hbm_delta:
        tradeoff = "cache_saves_compute"
    return OptimizationProposal(
        canonical_sha256((level, category, target, members, plan_digest)),
        OPTIMIZATION_TIERS[level], category, ENGINEERING_COST_TIERS[level], title, target,
        members, after_kernels, before_kernels - after_kernels, max(0, -hbm_delta),
        tradeoff, flop_delta, hbm_delta, before_ns / NS_PER_MS, after_ns / NS_PER_MS,
        root_ns / NS_PER_MS, gain_ns / NS_PER_MS, 100 * gain_ns / before_ns if before_ns else 0.0,
        0, status, feasibility,
    )


def _origin_kernel_totals(step: OriginStepEvaluation) -> tuple[int, int, int]:
    kernels = step.evaluated_origin.kernels
    return len(kernels), sum(round(row.hbm_total_bytes) for row in kernels), sum(
        round(row.useful_flops) for row in kernels
    )


def _witness_level(candidate: WitnessCandidate, scenario: ResolvedScenario) -> int:
    from mindie_agent.sim.rewrite.schema import HoistOrDeduplicate

    if any(isinstance(operation, HoistOrDeduplicate) for operation in candidate.operations):
        return OPTIMIZATION_TIERS.index("l2_graph_redundancy_tradeoffs")
    ids = {
        ref.id for operation in candidate.operations if isinstance(operation, FuseRegion)
        for ref in operation.members
    }
    if ids and candidate.family == "sibling_projection":
        return OPTIMIZATION_TIERS.index("l2_graph_redundancy_tradeoffs")
    if ids and all(
        not (op.flops or op.matrix_flops or op.link_bytes)
        for _, op in _atomic_ops(scenario) if op.op_id in ids
    ):
        return OPTIMIZATION_TIERS.index("l3_local_vector_fusion")
    return OPTIMIZATION_TIERS.index("l4_cross_unit_cv_mc2_fusion")


@dataclass(frozen=True, slots=True)
class SuperKernelCandidate:
    """Compiler-verified logical region placed on one physical rank.

    A DCCI-enabled receipt carries its executable end program. Private
    transaction IDs are ``producer_op_id:output_port``, scoped by this rank
    and replica. Lifetimes use inclusive phase indices and UB residency uses
    the placed ``die:<rank>`` coherence domain.
    """

    region: SuperKernelRegionSpec
    admission: SuperKernelAdmissionEvidence
    rank: int
    dcci_program: Slot[LeafExecutionProgram] = EMPTY_SLOT


def _verify_superkernel_eliminations(
    candidate: SuperKernelCandidate,
    members: tuple[PhysicalKernelOp, ...],
    users: Mapping[tuple[str, str], list[tuple[str, TensorPortContract]]],
    original: tuple[LeafExecutionProgram, ...],
    fused: PhysicalContraction,
) -> None:
    """Reconcile every removed access with a private placed tensor version."""
    replica = members[0].occurrence_key[0]
    positions = {member.occurrence_key[-1]: index for index, member in enumerate(members)}
    budget = fused.program.proof.ub_budget_bytes
    expected: Counter[tuple[int, Literal["read", "write"], int]] = Counter()
    crossing = {key for key, _ in fused.ports}
    for witness in candidate.region.eliminations:
        producer, sep, port_name = witness.transaction_id.rpartition(":")
        if not sep or producer not in positions:
            raise ModelingError("superkernel_elimination_transaction_unknown")
        start = positions[producer]
        outputs = members[start].output_ports
        port = next((output for output in outputs if output.port_name == port_name), None)
        consumers = _ordered_unique(consumer for consumer, _ in users.get((producer, port_name), []))
        if (
            port is None or not consumers or any(consumer not in positions for consumer in consumers)
            or (producer, port_name) in crossing
            or not witness.producer.present or witness.producer.value != (replica, producer)
            or set(witness.consumers) != {(replica, consumer) for consumer in consumers}
            or witness.version != 0 or witness.bytes != port.physical_bytes
        ):
            raise ModelingError("superkernel_elimination_transaction_mismatch")
        last_use = max(positions[consumer] for consumer in consumers)
        if (
            witness.life_lo != start or witness.life_hi != last_use or last_use <= start
            or witness.replacement_residence_id != "ub" or witness.capacity_bytes != budget
            or not witness.coherence_domain.present
            or witness.coherence_domain.value.value != f"die:{candidate.rank}"
        ):
            raise ModelingError("superkernel_elimination_residency_mismatch")
        expected[start, "write", witness.bytes] += 1
        for consumer in consumers:
            expected[positions[consumer], "read", witness.bytes] += 1

    def accesses(leaf: LeafExecutionProgram) -> Counter[DirectionalHbmAccess]:
        events: Counter[DirectionalHbmAccess] = Counter()
        for stage, count in leaf.stage_runs():
            for access in stage.hbm_accesses:
                events[access] += count
        return events

    removed: Counter[tuple[int, Literal["read", "write"], int]] = Counter()
    for index, (before, after) in enumerate(zip(original, fused.program.phases, strict=True)):
        old_access, new_access = accesses(before), accesses(after)
        if new_access - old_access:
            raise ModelingError("superkernel_elimination_unexpected_new_access")
        for access, count in (old_access - new_access).items():
            removed[index, access.direction, access.logical_bytes] += count
    if expected != removed:
        raise ModelingError("superkernel_elimination_inventory_mismatch")


def _lower_superkernel_candidate(
    parent: OriginStepEvaluation, candidate: SuperKernelCandidate,
) -> tuple[PhysicalKernelPlan, tuple[FusedPipelineDescriptor, ...]]:
    """Build a sealed resident region whose timing is owned by the origin evaluator."""
    spec, admission = candidate.region, candidate.admission
    if (
        not spec.compiler_receipt_sha256.present or not spec.dcci_after_kernel_end.present
        or (spec.region_id, spec.abi_symbol, spec.compiler_revision, spec.compiler_receipt_sha256.value,
            spec.dcci_after_kernel_end.value) !=
        (admission.region_id, admission.abi_symbol, admission.compiler_revision, admission.compiler_receipt_sha256,
         admission.dcci_after_kernel_end)
        or bool(admission.dcci_after_kernel_end) != candidate.dcci_program.present
    ):
        raise ModelingError("superkernel_compiler_receipt_mismatch")

    plan = parent.physical_plan
    kernels = next((items for rank, items in plan.kernels_by_rank if rank == candidate.rank), ())
    keys = set(spec.members)
    located = tuple(
        (i, kernel) for i, kernel in enumerate(kernels)
        if (kernel.occurrence_key[0], kernel.occurrence_key[-1]) in keys
    )
    members = tuple(kernel for _, kernel in located)
    if (
        len(members) < 2
        or tuple((item.occurrence_key[0], item.occurrence_key[-1]) for item in members) != spec.members
        or located[-1][0] - located[0][0] + 1 != len(members)
        or len({(item.occurrence_key[0], item.occurrence_key[1], item.stream_id, item.capture_mode) for item in members}) != 1
    ):
        raise ModelingError("superkernel_region_order_or_placement_invalid")
    member_keys = {member.occurrence_key for member in members}
    if plan.execution_envelope.present:
        published = set(plan.execution_envelope.value.logical_roots)
        if any(
            (member.occurrence_key[0], source) in published
            for member in members[:-1] for source in member.source_logical_ids
        ):
            raise ModelingError("superkernel_crossing_publication_unpreserved")
    existing = {key for key, _ in (*plan.sealed_region_programs, *plan.sealed_leaf_programs)}
    if existing & member_keys or any(
        member.hccl_group.present or member.spec.kind in {"cache_commit", "recurrent", "kv_relayout"}
        for member in members
    ):
        raise ModelingError("superkernel_region_effect_or_binding_unsupported")
    # Contiguous FIFO membership on one stream supplies the ordered dependency
    # chain. The standard contraction also checks the resulting quotient DAG.
    case = parent.effective_case.value
    spine = CanonicalOriginSpine(case, primitive_table=CanonicalOriginSpine._replay_primitive_table(plan))
    device = case.machine.validate_placement(case.runtime.parallel).die_for_rank(candidate.rank)
    original = tuple(spine.lower_kernel(member, plan.hardware_env).source for member in members)
    if any(leaf.memory_delta.persistent_delta_bytes for leaf in original):
        raise ModelingError("superkernel_region_persistent_state_unsupported")

    users: defaultdict[tuple[str, str], list[tuple[str, TensorPortContract]]] = defaultdict(list)
    replica, pp_stage, _, _ = members[0].occurrence_key
    for kernel in kernels:
        if kernel.occurrence_key[0] == replica and kernel.occurrence_key[1] == pp_stage:
            for port in kernel.input_ports:
                users[port.producer_op_id, port.producer_port_name].append((kernel.occurrence_key[-1], port))
    leaves = {member.occurrence_key: leaf for member, leaf in zip(members, original, strict=True)}

    def leaf_source(member: PhysicalKernelOp) -> LeafExecutionProgram:
        return leaves[member.occurrence_key]

    contraction = contract_physical_region(
        members, users, leaf_source, plan.hardware_env, datapath_for_die(device),
        active_parallelism=f"TP{case.runtime.parallel.tp}", boundaries=(), layouts=("bound_tensor_ports",),
    )
    _verify_superkernel_eliminations(candidate, members, users, original, contraction)
    if candidate.dcci_program.present:
        end = candidate.dcci_program.value
        if (
            end.occurrence_key != members[-1].occurrence_key or end.emitted_ports or end.native_peer.present
            or end.memory_delta != MemoryFootprintDelta() or end.stream_overlap.wait_events
            or end.stream_overlap.signal_events or end.total_work.hccl_bytes
            or any(stage.allocations or stage.deliveries for stage, _ in end.stage_runs())
            or not any(
                stage.latency_ms > 0 or stage.work.total_hbm_bytes > 0
                or any(term.amount > 0 for term in stage.work.extended)
                for stage, _ in end.stage_runs()
            )
        ):
            raise ModelingError("superkernel_dcci_program_unbound")
        program = contraction.program
        contraction = replace(contraction, program=replace(
            program, phases=(*program.phases, end), handoff_ms=(*program.handoff_ms, 0.0),
        ))
    physical, pipelines = apply_physical_contractions(plan, (contraction,))
    return replace(physical, rewrite_plan_digest=canonical_sha256((physical.rewrite_plan_digest, spec))), pipelines


def solve_tiered_optimization_ladder(
    case: Case, request: StepRequest, candidate: StepEvaluation,
    replay_applied: Callable[[ResolvedScenario, AppliedPlan, ReplayOptions], StepEvaluation], *,
    baseline: StepEvaluation | None = None, replay: ReplayOptions = _DEFAULT_REPLAY,
    rewrite_plan: RewritePlan | None = None, primitive_table: PrimitiveTable | None = None,
    max_trials: int = DEFAULT_LADDER_TRIALS, allow_synthesis: bool = True,
    controller: FrameworkSolveBudget | None = None,
    superkernel_candidates: tuple[SuperKernelCandidate, ...] = (),
) -> tuple[
    OriginStepEvaluation, TieredOptimizationLadder, tuple[FuseRegion, ...], tuple[Edit, ...],
    DualSubgradientReport, SolveCoverageReceipt,
]:
    """[Cohesive-Pipeline] Commit timed physical compositions under one fixed root certificate."""
    from mindie_agent.sim.ir.bindings import canonical_sha256
    from mindie_agent.sim.rewrite.apply import apply_plan, resolve_scenario
    from mindie_agent.sim.rewrite.schema import empty_plan
    from mindie_agent.sim.rewrite.verify import _structure

    if controller is None:
        controller = FrameworkSolveBudget(
            max_trials, defer_deadline_until_search=True, deadline_mono=_slot_value(replay.deadline_mono),
        )
    replay = replace(replay, deadline_mono=EMPTY_SLOT if (raw_deadline_mono := _evaluation_deadline(_slot_value(replay.deadline_mono))) is None else Slot.of(raw_deadline_mono))
    controller.admit_root_certificate(_slot_value(replay.deadline_mono))
    check_active_deadline()
    scenario = resolve_scenario(case, request, stack_id=None, primitive_table=primitive_table)
    if allow_synthesis and max_trials > 0:
        _reclaim_evaluation_memory()
    check_active_deadline()
    initial = baseline if baseline is not None else candidate
    if not isinstance(initial, OriginStepEvaluation) or not isinstance(candidate, OriginStepEvaluation):
        raise ModelingError("tiered_optimization_missing_physical_plan")
    current = initial
    root, pricing = _certify_root(scenario, primitive_table, hardware_env=current.physical_plan.hardware_env)
    root_ns = root.l_star_lean_ns
    baseline_ns = round(current.span_ms * NS_PER_MS)
    if root_ns <= 0 or baseline_ns < root_ns:
        raise ModelingError("tiered_optimization_invalid_root_certificate")
    problem_digest = canonical_sha256((
        scenario.case.model, scenario.case.runtime.parallel, scenario.case.machine, request,
        tuple(scenario.atomic_step.graph.request_views.items()), replay.include_submission, replay.isolated,
    ))
    def consider(
        level: int, trial: OriginStepEvaluation, members: tuple[str, ...], category: str,
        title: str, target: str, *, feasibility: MegaKernelFeasibilityProof | None = None,
    ) -> bool:
        nonlocal current
        old_ns, new_ns = (round(step.span_ms * NS_PER_MS) for step in (current, trial))
        admissible = root_ns <= new_ns <= old_ns and trial.evaluated_origin.memory.fits_hbm
        old_count, old_hbm, old_flops = _origin_kernel_totals(current)
        new_count, new_hbm, new_flops = _origin_kernel_totals(trial)
        proposals.append(_optimization_proposal(
            level, category, title, target, members, old_ns, new_ns, root_ns,
            status=("committed" if new_ns < old_ns else "retained_parent") if admissible else "rejected",
            feasibility=feasibility, plan_digest=trial.graph_id,
            before_kernels=old_count, after_kernels=new_count,
            hbm_delta=new_hbm - old_hbm, flop_delta=new_flops - old_flops,
        ))
        improved = admissible and new_ns < old_ns
        if improved:
            current = trial
        return improved

    proposals: list[OptimizationProposal] = []
    consider(0, candidate, (), "deployment_runtime", "Resolved runtime execution", "step")
    clocks = [round(current.span_ms * NS_PER_MS)]
    plan = empty_plan(scenario.base_graph_sha256, scenario.framing_sha256)
    regions: list[FuseRegion] = []
    unresolved = 0
    verified = 0
    timed_out = False
    reserve_s = 0.0
    if replay.deadline_mono.present:
        # Leave the completed incumbent enough time for projection and export.
        budget = Deadline(replay.deadline_mono.value)
        reserve_s = min(budget.cleanup_grace_s, budget.remaining_s() / 2)
    controller.begin_search(finalization_reserve_s=reserve_s)
    can_search = allow_synthesis and max_trials > 0 and controller.can_spend_eval()

    def replay_deadline() -> float:
        deadline = controller.deadline_mono
        return min(replay.deadline_mono.value_or(deadline), deadline)

    def replay_options() -> ReplayOptions:
        return replace(replay, deadline_mono=Slot.of(replay_deadline()))

    def record_deadline_stop() -> None:
        nonlocal unresolved, timed_out
        timed_out = True
        unresolved += 1

    region_base: OriginStepEvaluation | None = None
    committed_contractions: tuple[PhysicalContraction, ...] = ()

    def solve_regions(level: int) -> None:
        nonlocal current, committed_contractions, unresolved, verified
        deadline = replay_deadline()
        if region_base is None:
            raise ModelingError("region_base_required")
        discovered = _collect_physical_contractions(region_base, scenario, level, deadline)
        groups = []
        occupied: set[OccurrenceKey] = set()
        for group in discovered:
            site = group[0].region
            ids = _ordered_unique(k.occurrence_key[-1] for k in site.members)
            built = tuple(item for placed in group for item in placed.items)
            members = _contraction_members(built)
            intersecting = tuple(item for item in committed_contractions if _contraction_members((item,)) & members)
            layout_matches = {len(placed.region.phases) for placed in group}
            if not built or len(layout_matches) != 1 or any(placed.region.blocking_reasons for placed in group):
                if level == _MEGA_LEVEL:
                    clock = round(current.span_ms * NS_PER_MS)
                    proposals.append(_optimization_proposal(
                        level, site.family, "Whole region blocked", site.region_id, ids, clock, clock, root_ns,
                        status="unsupported", feasibility=_contraction_proof(group, 0),
                    ))
                continue
            if members & occupied or any(not _contraction_members((item,)) <= members for item in intersecting):
                continue
            occupied.update(members)
            groups.append((group, built, members))
        while groups:
            occupied = {key for _, _, members in groups for key in members}
            retained = tuple(item for item in committed_contractions if not _contraction_members((item,)) & occupied)
            composition = (*retained, *(item for _, items, _ in groups for item in items))
            try:
                physical, pipelines = apply_physical_contractions(region_base.physical_plan, composition)
                trial = replay_physical_trial(current, physical, (*region_base.pipelines, *pipelines),
                                              replay_options(), controller)
            except SolveBudgetExhausted:
                unresolved += 1
                break
            except TimeoutError as exc:
                if monotonic() < replay_deadline():
                    raise
                record_degraded("SIM_TIERED_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                                fallback_used="retained_parent")
                record_deadline_stop()
                break
            except ModelingError as exc:
                clock = round(current.span_ms * NS_PER_MS)
                proposals.append(_optimization_proposal(
                    level, "physical_composition", str(exc).partition(":")[0], "step", (), clock, clock, root_ns,
                    status="unsupported",
                ))
                break
            verified += 1
            old_ns, new_ns = (round(step.span_ms * NS_PER_MS) for step in (current, trial))
            improved = root_ns <= new_ns < old_ns and trial.evaluated_origin.memory.fits_hbm
            before_rows = {kernel.occurrence_key: kernel for kernel in current.evaluated_origin.kernels}
            after_rows = {kernel.occurrence_key: kernel for kernel in trial.evaluated_origin.kernels}
            before_exposed, after_exposed = (_physical_exposure(step) for step in (current, trial))
            outside_before_ns, outside_after_ns = old_ns, new_ns
            eligible, trial_proposals = [], []
            for group, items, members in groups:
                site = group[0].region
                ids = _ordered_unique(k.occurrence_key[-1] for k in site.members)
                replaced = members & before_rows.keys()
                replacements = {item.kernel.occurrence_key for item in items}
                before_ns = sum(before_exposed.get(key, 0) for key in replaced)
                after_ns = sum(after_exposed.get(key, 0) for key in replacements)
                outside_before_ns -= before_ns
                outside_after_ns -= after_ns
                hbm_delta = round(sum(after_rows[key].hbm_total_bytes for key in replacements) - sum(
                    before_rows[key].hbm_total_bytes for key in replaced
                ))
                proof = _contraction_proof(group, max(0, -hbm_delta))
                title = ("Whole-MoE Mega-Kernel" if site.family == "moe_block" else "Whole-Attention Mega-Kernel"
                         ) if level == _MEGA_LEVEL else "Resident phase replay"
                regressed = after_ns > before_ns and hbm_delta > 0
                proposal = _optimization_proposal(
                    level, site.family, title, site.region_id, ids, before_ns, after_ns, root_ns,
                    status="committed" if improved and not regressed else "rejected",
                    feasibility=proof, plan_digest=trial.graph_id,
                    before_kernels=len(site.phases) + len(replaced) - len(replacements),
                    after_kernels=len(site.phases), hbm_delta=hbm_delta,
                )
                if regressed:
                    proposals.append(proposal)
                else:
                    eligible.append((group, items, members))
                    trial_proposals.append(proposal)
            if len(eligible) != len(groups):
                # Replay the surviving regions with any superseded parent contractions restored.
                groups = eligible
                del trial
                continue
            proposals.extend(trial_proposals)
            if improved:
                # The wall partition assigns remaining exposure and waits outside the rewritten occurrences.
                if outside_before_ns != outside_after_ns:
                    proposals.append(_optimization_proposal(
                        level, "physical_schedule", "Schedule and wait time outside replaced regions",
                        "step", (), outside_before_ns, outside_after_ns, root_ns,
                        status="committed", plan_digest=trial.graph_id,
                    ))
                current = trial
                committed_contractions = composition
            break

    def try_superkernels() -> None:
        nonlocal unresolved, verified
        from mindie_agent.sim.prediction.runtime.tile_solver import TileInfeasibleError

        for proposed in superkernel_candidates:
            if not controller.can_spend_eval():
                unresolved += 1
                break
            if monotonic() >= replay_deadline():
                record_deadline_stop()
                break
            spec = proposed.region
            members = tuple(op_id for _, op_id in spec.members)
            try:
                physical, pipelines = _lower_superkernel_candidate(current, proposed)
                trial = replay_physical_trial(current, physical, (*current.pipelines, *pipelines),
                                              replay_options(), controller)
            except SolveBudgetExhausted:
                unresolved += 1
                break
            except TimeoutError as exc:
                if monotonic() < replay_deadline():
                    raise
                record_degraded("SIM_TIERED_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                                fallback_used="retained_parent")
                record_deadline_stop()
                break
            except (ModelingError, TileInfeasibleError) as exc:
                clock = round(current.span_ms * NS_PER_MS)
                proposals.append(_optimization_proposal(
                    _GRAPH_LEVEL, "superkernel", str(exc).partition(":")[0], spec.region_id,
                    members, clock, clock, root_ns, status="rejected", plan_digest=canonical_sha256(spec),
                ))
            else:
                verified += 1
                consider(_GRAPH_LEVEL, trial, members, "superkernel", "Verified SuperKernel replay", spec.region_id)

    def try_private_l2(level: int) -> None:
        nonlocal unresolved, verified
        has_foreign_streams = any(has_foreign_l2_stream(kernels) for _, kernels in current.physical_plan.kernels_by_rank)
        for allow_stream_fences in ((False, True) if has_foreign_streams else (False,)):
            if not controller.can_spend_eval():
                break
            try:
                physical = private_l2_trial(
                    current, allow_stream_fences=allow_stream_fences, deadline_mono=replay_deadline(),
                )
            except SimulationDeadlineExceeded:
                record_deadline_stop()
                break
            if physical is not current.physical_plan:
                try:
                    trial = replay_physical_trial(current, physical, current.pipelines, replay_options(), controller)
                except SolveBudgetExhausted:
                    unresolved += 1
                except TimeoutError as exc:
                    if monotonic() < replay_deadline():
                        raise
                    record_degraded("SIM_TIERED_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                                    fallback_used="retained_parent")
                    record_deadline_stop()
                else:
                    verified += 1
                    previous = {key for key, _ in current.physical_plan.sealed_leaf_programs}
                    members = _ordered_unique(key[-1] for key, _ in physical.sealed_leaf_programs if key not in previous)
                    if consider(level, trial, members, "private_l2_intermediate",
                                "Retain private intermediates through last use", "step"):
                        break
                    del trial

    physical_enabled = rewrite_plan is None and can_search
    if physical_enabled and replay.include_submission and (physical := capture_physical_step(current)) is not None:
        try:
            trial = replay_physical_trial(current, physical, current.pipelines, replay_options(), controller)
        except SolveBudgetExhausted:
            unresolved += 1
        except TimeoutError as exc:
            if monotonic() < replay_deadline():
                raise
            record_degraded("SIM_TIERED_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                            fallback_used="retained_parent")
            record_deadline_stop()
        else:
            verified += 1
            consider(0, trial, (), "runtime_aclgraph_decode", "ACLGraph decode capture", "step")
            del trial
    clocks[0] = round(current.span_ms * NS_PER_MS)
    proposals.extend(_runtime_physics_proposals(current, scenario, root_ns))
    if physical_enabled and controller.can_spend_eval():
        path = scenario.datapath
        # Native residual/norm bindings have already absorbed their source operations.
        witnesses, witness_rejections = generate_forward_witness_candidates(
            scenario, datapath=path, aic_budget=path.aic_count, aiv_budget=path.aiv_count,
            placed_datapaths=_placed_datapaths_for_scenario(scenario), site_limit=max_trials,
            executable=origin_step_executable(candidate),
        )
        cse = tuple(WitnessCandidate(
            "exact_cse", "common_subexpression", ("step",), (operation,),
        ) for operation in exact_cse_operations(scenario))
        witnesses = (*cse, *witnesses)
    else:
        witnesses, witness_rejections = (), ()
        unresolved += int(allow_synthesis and max_trials > 0 and not can_search)
    for level in range(1, 4):
        if level == _GRAPH_LEVEL and physical_enabled:
            try_superkernels()
        selected = tuple(witness for witness in witnesses if _witness_level(witness, scenario) == level)
        if committed_contractions or current.physical_plan.rewrite_plan_digest != candidate.physical_plan.rewrite_plan_digest:
            selected = ()
        plans: Iterable[tuple[RewritePlan, str, str, tuple[str, ...], MegaKernelFeasibilityProof | None]]
        if rewrite_plan is not None and level == _rewrite_plan_level(rewrite_plan, scenario):
            plans = ((rewrite_plan, "supplied_rewrite", "", (), None),)
        else:
            plans = (
                (append_witness_operations(plan, OPTIMIZATION_TIERS[level], witness.operations),
                 witness.family, witness.region_ids[0], _candidate_op_ids(witness),
                 witness.fuse_spec.feasibility.value
                 if witness.fuse_spec and witness.fuse_spec.feasibility.present else None)
                for witness in selected
            )
        for trial_plan, category, target, members, proof in plans:
            deadline = replay_deadline()
            if monotonic() >= deadline:
                record_deadline_stop()
                break
            if not controller.can_spend_eval():
                unresolved += 1
                break
            try:
                applied = apply_plan(trial_plan, scenario)
                _structure(scenario, applied)
                replayed = replay_applied(scenario, applied, replace(replay, deadline_mono=Slot.of(deadline)))
                if not isinstance(replayed, OriginStepEvaluation):
                    raise ModelingError("tiered_optimization_requires_origin_step_evaluation")
                trial = replayed
            except SolveBudgetExhausted:
                unresolved += 1
                break
            except TimeoutError:
                if monotonic() < deadline:
                    raise
                timed_out = True
                unresolved += 1
                break
            except ModelingError as exc:
                clock = round(current.span_ms * NS_PER_MS)
                proposals.append(_optimization_proposal(
                    level, category, str(exc).partition(":")[0], target, members, clock, clock, root_ns,
                    status="unsupported", feasibility=proof, plan_digest=trial_plan.base_graph_sha256,
                ))
            else:
                verified += 1
                if consider(level, trial, members, category, "Verified region replay", target, feasibility=proof):
                    plan = trial_plan
                    regions = [edit.operation for edit in trial_plan.edits if isinstance(edit.operation, FuseRegion)]
                del trial
            finally:
                _reclaim_evaluation_memory()
            if rewrite_plan is not None:
                break
        if physical_enabled and not controller.can_spend_eval():
            unresolved += 1
        elif physical_enabled:
            alias_base = current
            if level == 1 and (aliases := identity_cast_aliases(alias_base.physical_plan)):
                try:
                    physical, pipelines = apply_physical_contractions(alias_base.physical_plan, (), aliases)
                    trial = replay_physical_trial(alias_base, physical, alias_base.pipelines + pipelines,
                                                  replay_options(), controller)
                except SolveBudgetExhausted:
                    unresolved += 1
                except TimeoutError as exc:
                    if monotonic() < replay_deadline():
                        raise
                    record_degraded("SIM_TIERED_REPLAY_DEADLINE", str(exc), component="sim.optimization",
                                    fallback_used="retained_parent")
                    record_deadline_stop()
                else:
                    verified += 1
                    consider(level, trial, _ordered_unique(item.kernel.occurrence_key[-1] for item in aliases),
                             "identity_cast", "Elide identical-format casts", "step")
                    del trial
            if level == 1 and controller.can_spend_eval():
                try_private_l2(level)
            elif level in (_VECTOR_LEVEL, _CROSS_UNIT_LEVEL):
                region_base = region_base if committed_contractions else current
                try:
                    solve_regions(level)
                except SimulationDeadlineExceeded:
                    record_deadline_stop()
        clocks.append(round(current.span_ms * NS_PER_MS))
        if level == _CROSS_UNIT_LEVEL:
            proposals.extend(_native_mc2_proposals(current, root_ns))
        if not any(row.tier == OPTIMIZATION_TIERS[level] for row in proposals):
            proposals.append(_optimization_proposal(
                level, "search_coverage",
                "No executable witness found" if can_search else "Synthesis unsearched",
                "step", (), clocks[-1], clocks[-1], root_ns,
                status="unsupported" if can_search else "unsearched",
            ))
    for rejection in _ordered_unique(witness_rejections):
        if not rejection.region_ids:
            continue
        proposals.append(_optimization_proposal(
            3, rejection.family, rejection.reason, rejection.region_ids[0], (),
            clocks[-1], clocks[-1], root_ns, status="rejected", plan_digest=rejection.candidate_id,
        ))
    if physical_enabled and controller.can_spend_eval():
        region_base = region_base if committed_contractions else current
        try:
            solve_regions(_MEGA_LEVEL)
        except SimulationDeadlineExceeded:
            record_deadline_stop()
    elif physical_enabled:
        unresolved += 1
    else:
        for region, members, proof in whole_block_feasibility(scenario):
            proposals.append(_optimization_proposal(
                _MEGA_LEVEL, region.kind,
                "Whole-MoE Mega-Kernel" if region.kind == "moe_block" else "Whole-Attention Mega-Kernel",
                region.region_id, members, clocks[-1], clocks[-1], root_ns,
                status="unsupported", feasibility=proof,
            ))
    if not any(row.tier == OPTIMIZATION_TIERS[_MEGA_LEVEL] for row in proposals):
        clock = round(current.span_ms * NS_PER_MS)
        proposals.append(_optimization_proposal(
            _MEGA_LEVEL, "search_coverage", "Synthesis unsearched", "step", (), clock, clock, root_ns,
            status="unsearched",
        ))
    clocks.append(round(current.span_ms * NS_PER_MS))
    unique: dict[tuple[str, str, str, tuple[str, ...], str, str, str], OptimizationProposal] = {}
    for row in proposals:
        key = (row.tier, row.category, row.target_block, row.replaces_op_ids, row.status, row.title,
               row.proposal_id if row.category == "superkernel" else "")
        unique.setdefault(key, row)
    def proposal_priority(row: OptimizationProposal) -> tuple[float, int, str]:
        return -row.incremental_gain_ms, OPTIMIZATION_TIERS.index(row.tier), row.proposal_id

    ranked = sorted(unique.values(), key=proposal_priority)
    l1, l2, l3, l4, l5 = (clock / NS_PER_MS for clock in clocks)
    ladder = TieredOptimizationLadder(
        problem_digest, canonical_sha256(root), baseline_ns / NS_PER_MS,
        l1, l2, l3, l4, l5, root_ns / NS_PER_MS,
        tuple(replace(row, roi_rank=rank) for rank, row in enumerate(ranked, start=1)),
    )
    coverage = controller.finalize(covered_frontier_count=verified, unresolved_candidates=unresolved)
    if timed_out and coverage.status == "complete":
        coverage = replace(coverage, status="deadline_exceeded")
    return current, ladder, tuple(regions), plan.edits, pricing, coverage


def _rewrite_plan_level(plan: RewritePlan, scenario: ResolvedScenario) -> int:
    from mindie_agent.sim.rewrite.schema import HoistOrDeduplicate

    if all(isinstance(edit.operation, HoistOrDeduplicate) for edit in plan.edits):
        return OPTIMIZATION_TIERS.index("l2_graph_redundancy_tradeoffs")
    return _witness_level(WitnessCandidate(
        "", "", (), tuple(edit.operation for edit in plan.edits if edit.operation is not ...),
    ), scenario)


@dataclass(frozen=True, slots=True)
class _PlacedContractions:
    region: PhysicalRegionSite
    items: tuple[PhysicalContraction, ...]


def _collect_physical_contractions(
    base: OriginStepEvaluation, scenario: ResolvedScenario, level: int, deadline: float,
) -> tuple[tuple[_PlacedContractions, ...], ...]:
    from mindie_agent.sim.prediction.runtime.tile_solver import TileInfeasibleError

    plan = base.physical_plan
    case = base.effective_case.value
    spine = CanonicalOriginSpine(case, primitive_table=CanonicalOriginSpine._replay_primitive_table(plan))

    specs = {(entry.replica, op.op_id): op for entry in origin_step_executable(base) for op in entry.ops}
    paths = {die.rank: datapath_for_die(die) for die in case.machine.dies}
    parallel = case.runtime.parallel
    active = f"TP{parallel.tp}/DCP{parallel.cp}/PCP{parallel.pcp}/EP{parallel.ep}"
    groups: defaultdict[str, list[_PlacedContractions]] = defaultdict(list)

    sealed_leaves = dict(plan.sealed_leaf_programs)

    def leaf_source(kernel: PhysicalKernelOp) -> LeafExecutionProgram:
        if (leaf := sealed_leaves.get(kernel.occurrence_key)) is not None:
            return leaf
        if monotonic() >= deadline:
            raise SimulationDeadlineExceeded("simulation_deadline_exceeded")
        return spine.lower_kernel(kernel, plan.hardware_env).source

    for rank, kernels in plan.kernels_by_rank:
        if not kernels:
            continue
        if monotonic() >= deadline:
            raise SimulationDeadlineExceeded("simulation_deadline_exceeded")
        users: defaultdict[tuple[str, str], list[tuple[str, TensorPortContract]]] = defaultdict(list)
        for kernel in kernels:
            for port in kernel.input_ports:
                users[port.producer_op_id, port.producer_port_name].append((kernel.occurrence_key[-1], port))
        if level == _MEGA_LEVEL:
            sites = whole_physical_regions(scenario, kernels, specs)
        else:
            sites = (
                PhysicalRegionSite(
                    f"r{phase[0].occurrence_key[0]}:{phase[-1].occurrence_key[-1]}",
                    "vector_chain" if level == _VECTOR_LEVEL else "cube_vector",
                    (phase,), layouts=("bound_tensor_ports",),
                )
                for phase in local_physical_regions(kernels, specs, mixed=level == _CROSS_UNIT_LEVEL)
            )
        for site in sites:
            if monotonic() >= deadline:
                raise SimulationDeadlineExceeded("simulation_deadline_exceeded")
            built = []
            if not site.blocking_reasons:
                try:
                    built = [
                        contract_physical_region(
                            phase, users, leaf_source, plan.hardware_env, paths[rank], active_parallelism=active,
                            boundaries=site.boundaries, layouts=site.layouts,
                        )
                        for phase in site.phases if len(phase) > 1
                    ]
                except (ModelingError, TileInfeasibleError) as exc:
                    site = replace(site, blocking_reasons=(str(exc).partition(":")[0],))
            groups[site.region_id].append(_PlacedContractions(site, tuple(built)))
    return tuple(tuple(group) for group in groups.values())


def _contraction_members(items: Iterable[PhysicalContraction]) -> set[OccurrenceKey]:
    return {member.occurrence_key for item in items for member in item.members}


def _capacity_fraction(pair: tuple[int, int]) -> float:
    return pair[0] / pair[1]


def _contraction_proof(group: tuple[_PlacedContractions, ...], eliminated: int) -> MegaKernelFeasibilityProof:

    proofs = tuple(item.program.proof for placed in group for item in placed.items)
    site = group[0].region
    reasons = _ordered_unique(reason for placed in group for reason in placed.region.blocking_reasons)
    if not proofs or reasons:
        if site.inner_proof is not None:
            return replace(site.inner_proof, blocking_reasons=reasons or ("region_no_contractible_partition",))
        return MegaKernelFeasibilityProof(
            False, 0, 0, 0, 0, False, False, "", site.boundaries, bool(site.layouts), site.layouts, 0,
            reasons or ("region_no_contractible_partition",),
        )

    def limiting(pool: str) -> tuple[int, int]:
        peaks = [(peak, budget) for proof in proofs for name, peak, budget in proof.pool_peaks if name == pool]
        return max(peaks, key=_capacity_fraction, default=(0, 0))

    return replace(
        proofs[0], l1_peak_bytes=limiting("l1")[0], l1_budget_bytes=limiting("l1")[1],
        ub_peak_bytes=limiting("ub")[0], ub_budget_bytes=limiting("ub")[1],
        eliminated_intermediate_hbm_bytes=eliminated,
        pool_peaks=_ordered_unique(peak for proof in proofs for peak in proof.pool_peaks),
    )


_GRAPH_LEVEL = OPTIMIZATION_TIERS.index("l2_graph_redundancy_tradeoffs")
_VECTOR_LEVEL = OPTIMIZATION_TIERS.index("l3_local_vector_fusion")
_CROSS_UNIT_LEVEL = OPTIMIZATION_TIERS.index("l4_cross_unit_cv_mc2_fusion")
_MEGA_LEVEL = OPTIMIZATION_TIERS.index("l5_ultimate_mega_kernel")


def _physical_exposure(step: StepEvaluation) -> dict[OccurrenceKey, int]:
    return {
        (owner.replica, owner.stage, owner.rank.value_or(-1), owner.op_id): duration
        for owner, duration in _partition(step) if owner is not None
    }


def _runtime_physics_proposals(
    step: OriginStepEvaluation, scenario: ResolvedScenario, floor_ns: int,
) -> tuple[OptimizationProposal, ...]:
    """Screen deployment alternatives without changing the fixed comparison problem."""
    from mindie_agent.sim.ir.leaf_specs import (
        AttentionKernelSpec,
        CollectiveKernelSpec,
        MatrixKernelSpec,
    )

    clock = step.evaluated_origin.summary.step_span_ns
    kernels = {kernel.occurrence_key: kernel for _, group in step.physical_plan.kernels_by_rank for kernel in group}
    paths = {die.rank: datapath_for_die(die) for die in scenario.case.machine.dies}
    block_time: defaultdict[tuple[tuple[int, int, int], int], int] = defaultdict(int)
    block_comm: defaultdict[tuple[tuple[int, int, int], int], int] = defaultdict(int)
    out = {}
    peaks = dict(step.physical_plan.hardware_env.cube_peaks_tflops)
    for row in step.operators:
        if not isinstance(row, OriginStepRow):
            raise ModelingError("runtime_physics_requires_origin_step_row")
        leaf = row.evaluated_kernel
        kernel = kernels[leaf.occurrence_key]
        spec = kernel.spec
        path = paths[leaf.occurrence_key[2]]
        if row.op_spec.present and row.op_spec.value.execution.lowering.structure_block.text_or() == "attention":
            key = (leaf.occurrence_key[0], leaf.occurrence_key[1], leaf.occurrence_key[2]), row.op_spec.value.layer
            block_time[key] += leaf.exposed_ns
            match spec:
                case CollectiveKernelSpec(collective="allreduce", comm_axis="tp"):
                    block_comm[key] += leaf.exposed_ns
        if (isinstance(spec, AttentionKernelSpec) and spec.sequences and spec.kv_dtype
                and path.hbm_read_bytes_per_s.present and spec.fa_quant_mode == "none"):
            elements = (spec.mla.value.kv_lora_rank + spec.mla.value.qk_rope_head_dim if spec.mla.present else
                        spec.num_kv_heads * (spec.head_dim + (spec.v_head_dim or spec.head_dim)))
            history = sum(ctx - query for query, ctx in spec.sequences)
            read_ns = NS_PER_SECOND * min(leaf.hbm_read_bytes, history * elements * dtype_bytes(spec.kv_dtype))
            if read_ns > leaf.duration_ns * path.hbm_read_bytes_per_s.value - read_ns:
                out["kv_cache_compression"] = "Evaluate C8 KV with an admitted numeric contract"
        if (isinstance(spec, MatrixKernelSpec) and step.request.phase == "decode" and leaf.bound_type == "hbm"
                and spec.compute_dtype in peaks and leaf.hbm_read_bytes > 0 and path.hbm_read_bytes_per_s.present
                and leaf.useful_flops / leaf.hbm_read_bytes <
                peaks[spec.compute_dtype] * _FLOPS_PER_TOP / path.hbm_read_bytes_per_s.value):
            out["multi_token_amortization"] = "Evaluate weight-read reuse with a declared acceptance workload"
    if any(comm > block_time[key] - comm for key, comm in block_comm.items()):
        out["attention_local_tp"] = "Evaluate attention-local TP against the exposed collective cut"
    return tuple(_optimization_proposal(0, category, title, "step", (), clock, clock, floor_ns, status="unsearched")
                 for category, title in out.items())


def _native_mc2_proposals(step: OriginStepEvaluation, floor_ns: int) -> tuple[OptimizationProposal, ...]:
    """Expose communication overlap where the native physical plan has a timed MC2 binding."""
    from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec

    clock = step.evaluated_origin.summary.step_span_ns
    bound: dict[str, str] = {}
    for row in step.operators:
        if not isinstance(row, OriginStepRow):
            raise ModelingError("runtime_physics_requires_origin_step_row")
        spec = row.physical_kernel.spec
        if not isinstance(spec, MoeDispatchKernelSpec) or not row.evaluated_kernel.link_bytes:
            continue
        if spec.stage == "mc2_gemm" or spec.stage == "fused_dispatch_ffn_combine":
            bound.setdefault(spec.variant, row.occurrence.op_id)
    return tuple(_optimization_proposal(
        _CROSS_UNIT_LEVEL, "mc2_overlap", "Bound native communication and compute overlap", target, (target,),
        clock, clock, floor_ns, status="retained_parent", before_kernels=1, after_kernels=1,
    ) for target in bound.values())
