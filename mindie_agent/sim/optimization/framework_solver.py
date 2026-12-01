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

[Role] Propose local, collective, stream and prefetch interventions for replay
  via forward ``fusion_witness`` discovery and one-way post-hoc ``abi_attribution``.
[Invariants] Only a strictly faster full-occurrence, verified replay wins; zero
  ``rewrite.algebra`` imports, zero ``.recipe`` substring matching, and zero
  discovery-time ABI registry probing.
[Timeouts & Locks] Trial counts bound search. The oracle owns replay deadlines.
[Side-Effect Policy] Read-only scenario and plan handling through the rewrite oracle.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import islice, zip_longest
from math import gcd
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.abi import SocArch
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.physical_mechanisms import (
    MAIN_STREAM,
    StreamCoreBudget,
    StreamEvent,
    StreamLane,
    StreamPlan,
)

from .abi_attribution import (
    UNKNOWN_SNAPSHOT_VERSION,
    StageTransitionProvenance,
    _extract_lowering_context,
    _op_ids_from_edit,
    _resolve_soc_arch_and_sku,
    build_abi_query_key_for_boundary,
    classify_abi_query,
)
from .dual_bound import (
    NS_PER_MS,
    DualSubgradientReport,
    _atomic_ops,
    _machine,
    _op_contract_key,
    _unique_ops,
)
from .fusion_witness import generate_forward_witness_candidates

bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
lower_stream_edges = CanonicalOriginSpine.lower_stream_edges
proportional_coupled_placement = CanonicalOriginSpine.proportional_coupled_placement

if TYPE_CHECKING:
    from mindie_agent.sim.rewrite.oracle import FullPlanEvaluation, ScenarioDossier
    from mindie_agent.sim.rewrite.schema import RewritePlan

DEFAULT_MAX_TRIALS = 24
ORACLE_BATCH_SIZE = 8
REQUIRED_GATE_COUNT = 5
_US_PER_SECOND = 1_000_000.0
_MIN_STREAM_OVERLAP_SERVICE_US = 2.0
_MAX_DIFF_WINNING_OPS = 4
_DEFAULT_SHIPPING_STACK_PASSES: frozenset[str] = frozenset({
    "mm_reduce_scatter_fusion",
    "norm_quant_fusion",
})
FRAMEWORK_STAGES = (
    "F1_local_k1", "F2_collective_dbo", "F3_stream_core", "F4_prefetch",
)
__all__ = (
    "CandidateSearchStats", "CoreLatticePoint", "FrameworkSolveResult",
    "generate_gcd_core_lattice", "solve_framework",
)


@dataclass(frozen=True, slots=True)
class CandidateSearchStats:
    """Explicit disclosure of constructive search funnel counts and rejections."""

    eligible_sites: int = 0
    generated_candidates: int = 0
    rejected_candidates: int = 0
    replayed_candidates: int = 0
    rejection_reasons: tuple[tuple[str, int], ...] = ()

    def merge(self, other: CandidateSearchStats) -> CandidateSearchStats:
        reasons = Counter(dict(self.rejection_reasons))
        reasons.update(dict(other.rejection_reasons))
        return CandidateSearchStats(
            eligible_sites=self.eligible_sites + other.eligible_sites,
            generated_candidates=self.generated_candidates + other.generated_candidates,
            rejected_candidates=self.rejected_candidates + other.rejected_candidates,
            replayed_candidates=self.replayed_candidates + other.replayed_candidates,
            rejection_reasons=tuple(sorted(reasons.items())),
        )


@dataclass(frozen=True, slots=True)
class CoreLatticePoint:
    lanes: tuple[StreamLane, ...]
    isolation: Literal["disjoint", "shared_cap"]
    gcd_step: tuple[int, int]

@dataclass(frozen=True, slots=True)
class FrameworkSolveResult:
    best_plan: RewritePlan
    best_eval: FullPlanEvaluation
    best_wall_ns: int
    seed_u_ns: int
    seed_m_ns: int
    stage_history: tuple[tuple[str, int, str], ...]
    loo_impacts: tuple[tuple[str, int], ...]
    tried_candidates: int
    search_stats: CandidateSearchStats = CandidateSearchStats()
    stage_provenance: tuple[StageTransitionProvenance, ...] = ()

def _wave_points(counts, total, step=1):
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
    points = []
    for isolation in ("disjoint", "shared_cap"):
        def emit(budgets):
            lanes = tuple(StreamLane(name, StreamCoreBudget(aic, aiv, isolation))
                          for name, (aic, aiv) in budgets)
            points.append(CoreLatticePoint(lanes, isolation, step))

        for aic, aiv in dict.fromkeys(main_budgets):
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
            for sparse in dict.fromkeys(aux):
                emit((main, ("csa", sparse), ("comm", (0, 0))))
    return tuple(points)

def _field(record, *names):
    for name in names:
        value = getattr(record, name, None)
        if value is not None:
            return value
    raise AttributeError(f"{type(record).__name__} must supply {names[0]}")

def _resolved(dossier):
    value = _field(dossier, "resolved", "resolved_scenario", "scenario", "handle")
    return getattr(value, "resolved", getattr(value, "scenario", value))

def _step(evaluation):
    if hasattr(evaluation, "span_ms") and hasattr(evaluation, "operators"):
        return evaluation
    return _field(evaluation, "evaluation", "step_eval", "step")

def _wall(evaluation):
    wall = getattr(evaluation, "wall_ns", None)
    if wall is None:
        wall = getattr(evaluation, "estimated_wall_ns", None)
    return wall if wall is not None else round(_step(evaluation).span_ms * NS_PER_MS)

def _verification(evaluation):
    return _field(evaluation, "verification", "receipt")

def _accepted(evaluation):
    receipt = _verification(evaluation)
    gates = _field(receipt, "gates", "gate_receipts")
    if hasattr(gates, "values"):
        gates = gates.values()
    gates = tuple(gates)
    return (len(gates) == REQUIRED_GATE_COUNT
            and all(_field(gate, "passed", "ok") for gate in gates)
            and getattr(receipt, "scope", "full") == "full")


def _operation_dependencies(operation):
    from mindie_agent.sim.rewrite.schema import KernelBoundary, OpRef, PortRef

    def visit(value):
        if isinstance(value, OpRef):
            return (value.id,) if value.kind == "result_of" else ()
        if isinstance(value, tuple):
            return tuple(dict.fromkeys(dep for item in value for dep in visit(item)))
        if is_dataclass(value) and (value is operation or isinstance(value, (PortRef, KernelBoundary))):
            return visit(tuple(getattr(value, field.name) for field in fields(value)))
        return ()

    return visit(operation)

def _without_edit(plan, edit_id):
    dependencies = {edit.edit_id: set(edit.after + _operation_dependencies(edit.operation))
                    for edit in plan.edits}
    remove = {edit_id}
    while True:
        dependents = {edit_id for edit_id, after in dependencies.items() if remove & after}
        if dependents <= remove:
            return replace(plan, edits=tuple(edit for edit in plan.edits if edit.edit_id not in remove))
        remove.update(dependents)

def _with_operations(plan, stage, operations):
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
    def __init__(self, dossier, max_trials, *, dual_program=None, event_dag=None, dual_certificate=None):
        from mindie_agent.sim.rewrite.oracle import EvalBudget

        self.handle = _field(dossier, "handle", "scenario")
        self.budget = getattr(dossier, "budget", None) or EvalBudget()
        self.options = dict(dual_program=dual_program, event_dag=event_dag,
                            dual_certificate=dual_certificate)
        self.remaining = max(0, max_trials)
        self.tried = 0
        self.eligible_sites = 0
        self.generated = 0
        self.rejected = 0
        self.replayed = 0
        self.rejection_reasons: Counter[str] = Counter()
        self.history = []
        self.provenance: list[StageTransitionProvenance] = []
        self.seen = set()
        self.frontier = {}

    def stats(self) -> CandidateSearchStats:
        return CandidateSearchStats(
            eligible_sites=self.eligible_sites,
            generated_candidates=self.generated,
            rejected_candidates=self.rejected,
            replayed_candidates=self.replayed,
            rejection_reasons=tuple(sorted(self.rejection_reasons.items())),
        )

    def note_eligible(self, count: int) -> None:
        self.eligible_sites += max(0, int(count))

    def finalize(self, plan):
        from mindie_agent.sim.rewrite.oracle import finalize_plan
        if getattr(self, "best_plan", None) == plan:
            return self.best_eval
        handle_base = getattr(getattr(self.handle, "scenario", None), "base_graph_sha256", None)
        options = self.options if (handle_base is None or plan.base_graph_sha256 == handle_base) else {}
        return finalize_plan(self.handle, plan, budget=self.budget, **options)

    def seed(self, plan, evaluation):
        from mindie_agent.sim.rewrite.schema import plan_sha256

        self.best_plan, self.best_eval = plan, evaluation
        self.seen.add(plan_sha256(plan))
        self.frontier[plan.base_graph_sha256] = (plan, evaluation)

    def try_finalize(self, plan):
        from mindie_agent.sim.rewrite.verify import SoundnessInversionError

        try:
            return self.finalize(plan)
        except SoundnessInversionError:
            raise
        except ModelingError as exc:
            self.rejection_reasons[str(exc).partition(":")[0] or "modeling_error"] += 1
            return None

    def compare(self, plans, limit):
        from mindie_agent.sim.rewrite.oracle import evaluate_rewrites
        from mindie_agent.sim.rewrite.schema import StreamSchedule, plan_sha256

        def unique():
            for plan in plans:
                digest = plan_sha256(plan)
                if digest not in self.seen:
                    self.seen.add(digest)
                    self.generated += 1
                    yield plan

        pending = unique()
        while limit > 0 and self.remaining > 0:
            batch = tuple(islice(pending, min(limit, self.remaining, self.budget.max_candidates, ORACLE_BATCH_SIZE)))
            if not batch:
                return
            limit -= len(batch)
            self.remaining -= len(batch)
            self.tried += len(batch)
            screened = evaluate_rewrites(self.handle, batch, budget=self.budget)
            evaluations = tuple(_field(screened, "candidates", "evaluations", "results"))
            if len(evaluations) != len(batch):
                raise ValueError("oracle did not return one result per candidate")
            ranked = []
            for plan, estimate in zip(batch, evaluations):
                if getattr(estimate, "accepted", True) is False:
                    self.rejected += 1
                    reason = str(getattr(estimate, "reason", "") or getattr(estimate, "status", "rejected"))
                    self.rejection_reasons[reason.partition(":")[0] or "rejected"] += 1
                    continue
                try:
                    estimated_wall = _wall(estimate)
                except AttributeError:
                    self.rejected += 1
                    self.rejection_reasons["missing_wall_estimate"] += 1
                    continue
                ranked.append((estimated_wall, plan_sha256(plan), plan))
            for estimated_wall, _, plan in sorted(ranked):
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

    def _build_transition_provenance(
        self,
        stage_id: str,
        *,
        before_ns: int,
        before_plan,
        before_eval,
        after_ns: int,
        after_plan,
        after_eval,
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
        op_ids = tuple(dict.fromkeys(oid for edit in added_edits for oid in _op_ids_from_edit(edit)))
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

    def record_seed_transition(self, stage_id: str, *, before_ns: int, before_plan, before_eval, transition_kind: str) -> None:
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

    def stage(self, stage_id, plans, limit):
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

    def loo(self, plan, wall_ns, limit, *, consider=False):
        impacts = []
        for edit in islice(plan.edits, min(limit, self.remaining)):
            reduced = _without_edit(plan, edit.edit_id)
            self.remaining -= 1
            self.tried += 1
            result = self.try_finalize(reduced)
            if result is not None and _accepted(result):
                impacts.append((edit.edit_id, _wall(result) - wall_ns))
                if consider and _wall(result) < _wall(self.best_eval):
                    self.seed(reduced, result)
        return tuple(impacts)

def _seed_plans(dossier):
    from mindie_agent.sim.rewrite.schema import empty_plan

    mainline = _field(dossier, "mainline_plan")
    unmerge = getattr(dossier, "unmerge_plan", None)
    if unmerge is None:
        unmerge = empty_plan(base_graph_sha256=mainline.base_graph_sha256,
                             framing_sha256=mainline.framing_sha256)
    return unmerge, mainline


def _search_bases(dossier, search):
    from mindie_agent.sim.rewrite.oracle import ScenarioHandle, _baseline

    seen = []
    for seed in (search.best_plan, *_seed_plans(dossier)):
        plan, _ = search.frontier.get(seed.base_graph_sha256, (seed, None))
        if plan in seen:
            continue
        seen.append(plan)
        scenario = (_baseline(search.handle, plan).scenario
                    if isinstance(search.handle, ScenarioHandle) else _resolved(dossier))
        yield plan, scenario


def _interleave(proposals):
    return (plan for wave in zip_longest(*proposals) for plan in wave if plan is not None)

def _scenario_lowering_plan(scenario):
    for owner in (scenario, getattr(scenario, "mainline_step", None), getattr(scenario, "atomic_step", None)):
        plan = getattr(owner, "stack_lowering_plan", None)
        if plan is not None:
            return plan
    return None


def _diff_winning_ops(before_eval, after_eval) -> tuple[str, ...]:
    """Identify op IDs with at least one occurrence whose isolated duration strictly dropped."""
    before_step, after_step = _step(before_eval), _step(after_eval)
    b_dur: dict[object, float] = defaultdict(float)
    a_dur: dict[object, float] = defaultdict(float)
    for row in before_step.operators:
        b_dur[row.occurrence] += max(0.0, float(row.isolated_ms or 0.0))
    for row in after_step.operators:
        a_dur[row.occurrence] += max(0.0, float(row.isolated_ms or 0.0))
    drop_by_op: dict[str, float] = defaultdict(float)
    for occ, b_ms in b_dur.items():
        delta = b_ms - a_dur.get(occ, 0.0)
        if delta > 0.0:
            drop_by_op[occ.op_id] += delta
    if not drop_by_op:
        return ()
    drops = sorted(
        ((delta, oid) for oid, delta in drop_by_op.items()),
        key=lambda item: (-item[0], item[1]),
    )
    return tuple(oid for _, oid in drops[:_MAX_DIFF_WINNING_OPS])


def _admit_framework_fuse_region(
    region,
    *,
    scenario,
    ops_by_id: Mapping[str, object],
    soc_arch: SocArch,
    sku_id: str,
    stack_version: str,
    eff_track,
    allowed_classes: frozenset[str],
    enabled_passes: frozenset[str],
    manifest_bindings: tuple,
    shipping_bindings: tuple,
    abi_registry,
):
    """Post-hoc one-way read-only ABI admission for one forward-discovered ``FuseRegion``."""
    if not region.kernel_boundaries or not region.kernel_boundaries[0].abi_id:
        return None
    if any(str(ref.id).startswith("rewrite:") for ref in region.members):
        return None
    atom_refs = tuple(ref for ref in region.members if ref.kind == "atom")
    member_ops = tuple(ops_by_id[ref.id] for ref in atom_refs if ref.id in ops_by_id)
    if not member_ops or len(member_ops) != len(atom_refs):
        return None
    abi_id = region.kernel_boundaries[0].abi_id
    query = build_abi_query_key_for_boundary(
        soc_arch=soc_arch,
        sku_id=sku_id,
        stack_version=stack_version,
        abi_id=abi_id,
        target_ops=member_ops,  # type: ignore[arg-type]
        scenario=scenario,
        pr_track=eff_track,
        enabled_passes=enabled_passes,
    )
    category, _, detail = classify_abi_query(
        query,
        abi_registry=abi_registry,
        shipping_bindings=shipping_bindings,
        manifest_bindings=manifest_bindings,
    )
    admitted_tier: Literal["K1_shipping", "K1_proposed_pr"] | None = None
    if (
        "shipping" in allowed_classes
        and category in {"tune", "framework_integration"}
        and detail.startswith("admitted_shipping_")
    ):
        admitted_tier = "K1_shipping"
    elif (
        "proposed_pr" in allowed_classes
        and eff_track in {"proposed", "target"}
        and category == "framework_integration"
        and detail.startswith("admitted_proposed_pr:")
    ):
        admitted_tier = "K1_proposed_pr"
    if admitted_tier is None:
        return None
    return replace(
        region,
        fusion_tier=admitted_tier,
        abi_verdict=None,
        abi_query_digest=query.canonical_digest(),
    )


def _local_operations(
    scenario,
    ops,
    mainline,
    *,
    track_override: str | None,
    bottleneck_ops: Mapping[str, float],
):
    from mindie_agent.sim.backends.abi_registry import default_abi_registry
    from mindie_agent.sim.rewrite.schema import FuseRegion, HoistOrDeduplicate, OpRef

    groups = defaultdict(list)
    if track_override != "proposed":
        for op in ops:
            meta = dict(op.metadata)
            targets = (OpRef("atom", op.op_id),)
            key = _op_contract_key(op, meta)
            if key is not None:
                groups[key].extend(targets)
            if meta.get("load_time"):
                yield HoistOrDeduplicate(targets, "load_time")
            if meta.get("device_group_list_elide_d2h"):
                yield HoistOrDeduplicate(targets, "device_group_list_elide_d2h")
        for targets in groups.values():
            if len(targets) > 1:
                yield HoistOrDeduplicate(tuple(targets), "intra_step")

    lowering_plan = _scenario_lowering_plan(scenario)
    eff_track, enabled_passes, manifest_bindings = _extract_lowering_context(scenario)
    if track_override == "shipping":
        allowed_classes = frozenset({"shipping"})
        eff_track = "shipping"
        manifest_bindings = ()
    elif track_override == "proposed":
        allowed_classes = frozenset({"proposed_pr"})
        eff_track = "proposed"
    else:
        allowed_classes = (
            lowering_plan.allowed_rewrite_classes
            if lowering_plan is not None
            else frozenset({"shipping"})
        )
    if eff_track == "eager":
        return
    if "shipping" not in allowed_classes and not manifest_bindings and not mainline.edits:
        return
    if not enabled_passes:
        enabled_passes = _DEFAULT_SHIPPING_STACK_PASSES

    candidate_regions: list[FuseRegion] = [
        edit.operation
        for edit in mainline.edits
        if not edit.after
        and not _operation_dependencies(edit.operation)
        and isinstance(edit.operation, FuseRegion)
    ]
    devices = getattr(_machine(scenario), "dies", ())
    paths = tuple(datapath_for_die(device) for device in devices)
    if paths:
        fw_cands, _ = generate_forward_witness_candidates(
            scenario,
            datapath=paths[0],
            aic_budget=min(p.aic_count for p in paths),
            aiv_budget=min(p.aiv_count for p in paths),
            bottleneck_ops=bottleneck_ops,
        )
        for cand in fw_cands:
            if len(cand.operations) == 1 and isinstance(cand.operations[0], FuseRegion):
                candidate_regions.append(cand.operations[0])
    if not candidate_regions:
        return

    soc_arch, sku_id = _resolve_soc_arch_and_sku(scenario)
    if soc_arch is None:
        return
    abi_registry = default_abi_registry()
    stack_version = (
        abi_registry.get_snapshot(soc_arch).stack_or_cann_version
        if soc_arch in abi_registry.archs
        else UNKNOWN_SNAPSHOT_VERSION
    )
    ops_by_id = {op.op_id: op for op in ops}
    shipping_bindings = tuple(op.kernel_binding for op in ops if op.kernel_binding is not None)
    yielded_keys: set[tuple[str, tuple[str, ...]]] = set()
    for region in candidate_regions:
        if not region.kernel_boundaries or not region.kernel_boundaries[0].abi_id:
            continue
        key = (region.kernel_boundaries[0].abi_id, tuple(ref.id for ref in region.members))
        if key in yielded_keys:
            continue
        admitted = _admit_framework_fuse_region(
            region,
            scenario=scenario,
            ops_by_id=ops_by_id,
            soc_arch=soc_arch,
            sku_id=sku_id,
            stack_version=stack_version,
            eff_track=eff_track,
            allowed_classes=allowed_classes,
            enabled_passes=enabled_passes,
            manifest_bindings=manifest_bindings,
            shipping_bindings=shipping_bindings,
            abi_registry=abi_registry,
        )
        if admitted is not None:
            yielded_keys.add(key)
            yield admitted

def _collective_operations(ops, dual_report):
    from mindie_agent.sim.rewrite.schema import CollectiveTransform, OpRef, PipelineTiles

    links = () if dual_report is None else tuple(
        name.removeprefix("link:").split("@", 1)[0]
        for name, weight in zip(dual_report.resource_names, dual_report.weights)
        if weight > 0 and name.startswith("link:")
    )
    by_priority = []
    dbo = []
    for op in ops:
        meta = dict(op.metadata)
        ref = OpRef("atom", op.op_id)
        for mode, route in meta.get("collective_transforms", ()):
            by_priority.append((route not in links, op.op_id, mode, route,
                                CollectiveTransform(ref, mode, route)))
        tile = meta.get("dbo_tile_spec", meta.get("tile_pipeline_spec"))
        if op.family in {"grouped_gemm", "grouped_moe", "mc2"}:
            dbo.append(PipelineTiles(ref, tile, cohort_split="dbo_2cohort"))
    ranked = sorted(by_priority, key=lambda entry: entry[:-1])
    yield from (entry[-1] for entry in ranked if not entry[0])
    yield from dbo[:1]
    yield from (entry[-1] for entry in ranked if entry[0])
    yield from dbo[1:]

def _ancestor_bitmasks(ops):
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


def _independent(left, right, by_id, *, bit=None, anc=None):
    if left.stage != right.stage:
        return False
    if bit is not None and anc is not None:
        lid, rid = left.op_id, right.op_id
        return not ((anc[rid] & bit[lid]) or (anc[lid] & bit[rid]))
    for source, target in ((left, right), (right, left)):
        pending, visited = list(target.deps), set()
        while pending:
            op_id = pending.pop()
            if op_id == source.op_id:
                return False
            if op_id in by_id and op_id not in visited:
                visited.add(op_id)
                pending.extend(by_id[op_id].deps)
    return True

def _op_service_us(op, devices) -> float:
    """Estimate active physical service duration (us) from declared die rates and peaks."""
    if not devices:
        return 0.0
    device = devices[0]
    rates = dict(getattr(device, "rates", ()) or ())
    best_us = 0.0
    for amount, role in (
        (float(getattr(op, "hbm_bytes", 0.0) or 0.0), "hbm"),
        (float(getattr(op, "vector_ops", 0.0) or 0.0), "vector"),
        (float(getattr(op, "mte3_bytes", 0.0) or 0.0), "mte3"),
    ):
        rate = float(rates.get(role, 0.0) or 0.0)
        if amount > 0.0 and rate > 0.0:
            best_us = max(best_us, amount / rate * _US_PER_SECOND)
    mte2_bytes = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
    if mte2_bytes > 0.0:
        read_pipe = str(dict(getattr(op, "metadata", ()) or ()).get("read_pipe") or "").strip().lower()
        is_aic_read = (
            read_pipe in {"aic", "mte2_aic"}
            or (not read_pipe and bool(op.matrix_flops or op.flops) and not float(getattr(op, "vector_ops", 0.0) or 0.0))
        )
        if is_aic_read:
            mte2_rate = (
                float(rates.get("mte2_aic", 0.0) or 0.0)
                or float(rates.get("mte2", 0.0) or 0.0)
                or float(rates.get("mte2_aiv", 0.0) or 0.0)
            )
        elif read_pipe in {"aiv", "mte2_aiv"}:
            mte2_rate = (
                float(rates.get("mte2_aiv", 0.0) or 0.0)
                or float(rates.get("mte2", 0.0) or 0.0)
                or float(rates.get("mte2_aic", 0.0) or 0.0)
            )
        else:
            mte2_rate = (
                float(rates.get("mte2_aiv", 0.0) or 0.0)
                or float(rates.get("mte2", 0.0) or 0.0)
                or float(rates.get("mte2_aic", 0.0) or 0.0)
            )
        if mte2_rate > 0.0:
            best_us = max(best_us, mte2_bytes / mte2_rate * _US_PER_SECOND)
    matrix_entries = op.matrix_flops or (((op.dtype, op.flops),) if op.flops else ())
    if matrix_entries:
        cube_us = 0.0
        for dt, flops in matrix_entries:
            amt = float(flops or 0.0)
            if amt <= 0.0:
                continue
            try:
                cube_us += amt / float(device.peak(str(dt or "bf16").lower())) * _US_PER_SECOND
            except ModelingError:
                try:
                    cube_us += amt / float(device.cube_flops_per_s) * _US_PER_SECOND
                except ModelingError:
                    pass
        best_us = max(best_us, cube_us)
    return best_us


def _fifo_concurrent_partners(target, partners, ops, idx_of, by_id, bit, anc):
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
            if j < s_min:
                s_min = j
    return [
        partner for partner in partners
        if partner.op_id != tid
        and partner.stage == t_stage
        and p_max < idx_of[partner.op_id] < s_min
        and _independent(partner, target, by_id, bit=bit, anc=anc)
    ]


def _min_stream_service_us(paths) -> float:
    """Return the minimum active service (us) needed to exceed launch bubble and achieve real overlap."""
    launch_us = 0.0
    for _, path in paths:
        stars = getattr(path, "stars_spec", None)
        if stars is not None:
            launch_us = max(
                launch_us,
                float(getattr(stars, "first_issue_us", 0.0) or 0.0)
                + float(getattr(stars, "issue_interval_us", 0.0) or 0.0),
            )
    return max(launch_us, _MIN_STREAM_OVERLAP_SERVICE_US)


def _stream_candidates(scenario, ops, op_refs=()):
    from mindie_agent.sim.rewrite.schema import OpRef, StreamSchedule

    machine = _machine(scenario)
    devices = getattr(machine, "dies", ())
    if not devices:
        return
    paths = tuple((device.rank, datapath_for_die(device)) for device in devices)
    aic = min(path.aic_count for _, path in paths)
    aiv = min(path.aiv_count for _, path in paths)
    handles = dict(op_refs)
    by_id = {op.op_id: op for op in ops}
    idx_of = {op.op_id: i for i, op in enumerate(ops)}
    bit, anc = _ancestor_bitmasks(ops)
    min_service_us = _min_stream_service_us(paths)
    service_us_by_id = {op.op_id: _op_service_us(op, devices) for op in ops}
    kinds, sparse = {}, set()
    for op in ops:
        meta = dict(op.metadata)
        cube = bool(op.flops or op.matrix_flops or meta.get("requires_aic"))
        vec = bool(op.vector_ops or meta.get("requires_aiv"))
        kinds[op.op_id] = cube, vec
        if meta.get("sparse") or "sparse" in op.family or "indexer" in op.family:
            sparse.add(op.op_id)
    comm = [op for op in ops if op.link_bytes and not any(kinds[op.op_id])]
    cube_ops = [op for op in ops if kinds[op.op_id][0] and not op.link_bytes]
    side = [op for op in ops if not op.link_bytes and (
        op.op_id in sparse or kinds[op.op_id] == (False, True) or
        dict(op.metadata).get("independent_stream")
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
    counts = tuple(sorted({int(value) for op in ops
                          if (value := dict(op.metadata).get("tile_count", 0)) > 0}))

    def prepare_assignment(assignment):
        lane_ids = set(assignment.values()) | {MAIN_STREAM}
        grouped = defaultdict(list)
        for op in ops:
            target = assignment.get(op.op_id, MAIN_STREAM)
            for dep in op.deps:
                source = assignment.get(dep, MAIN_STREAM)
                if dep in by_id and by_id[dep].stage == op.stage and source != target:
                    grouped[dep, source, target].append(op.op_id)
        events = tuple(StreamEvent(f"event_{i}", source, dep, target, tuple(dict.fromkeys(wait)))
                       for i, ((dep, source, target), wait) in enumerate(grouped.items()))
        raw = tuple(assignment.items())
        refs = tuple((handles.get(op_id, OpRef("atom", op_id)), lane) for op_id, lane in raw)
        lane_needs: dict[str, tuple[bool, bool, bool]] = {}
        for op_id, (needs_cube, needs_vec) in kinds.items():
            lane = assignment.get(op_id, MAIN_STREAM)
            prev_c, prev_v, prev_cv = lane_needs.get(lane, (False, False, False))
            lane_needs[lane] = (
                prev_c or needs_cube,
                prev_v or needs_vec,
                prev_cv or (needs_cube and needs_vec),
            )
        return lane_ids, events, raw, refs, lane_needs

    def schedule(prepared, point, edges_verified):
        lane_ids, events, raw, refs, lane_needs = prepared
        lanes = tuple(lane for lane in point.lanes if lane.stream_id in lane_ids)
        if {lane.stream_id for lane in lanes} != lane_ids:
            return None, edges_verified
        try:
            plan = None
            for rank, path in paths:
                plan = StreamPlan(rank, lanes, raw, events)
                owners = bind_stream_owners(plan, path)
                for lane, (needs_cube, needs_vec, needs_both) in lane_needs.items():
                    bound = owners[lane]
                    if (needs_cube and not bound.aic_limit) or (needs_vec and not bound.aiv_limit):
                        return None, edges_verified
                    if needs_both and bound.isolation == "disjoint":
                        proportional_coupled_placement(bound, path, stream_id=lane)
            if not edges_verified and plan is not None:
                lower_stream_edges(ops, plan)
                edges_verified = True
        except ModelingError:
            return None, edges_verified
        return StreamSchedule(lanes, refs, events), edges_verified

    groups = []
    for assignment in layouts:
        prepared = prepare_assignment(assignment)
        with_aux = "csa" in assignment.values()
        points = generate_gcd_core_lattice(aic, aiv, counts, include_three_stream=with_aux)
        for isolation in ("shared_cap", "disjoint"):
            groups.append((prepared, iter(tuple(p for p in points if p.isolation == isolation)), [False]))
    while groups:
        pending = []
        for prepared, points, verified_flag in groups:
            for point in points:
                candidate, verified = schedule(prepared, point, verified_flag[0])
                verified_flag[0] = verified
                if candidate is not None:
                    yield candidate
                    pending.append((prepared, points, verified_flag))
                    break
        groups = pending

def _stream_plan(plan, stage, operation):
    from mindie_agent.sim.rewrite.schema import StreamSchedule

    for edit in reversed(plan.edits):
        if isinstance(edit.operation, StreamSchedule):
            return replace(plan, edits=tuple(
                replace(item, operation=operation,
                        after=tuple(dict.fromkeys(item.after + _operation_dependencies(operation))))
                if item.edit_id == edit.edit_id else item
                for item in plan.edits
            ))
    return _with_operations(plan, stage, (operation,))

def _prefetch_operations(scenario, ops):
    from mindie_agent.sim.rewrite.schema import WeightPrefetch

    paths = (datapath_for_die(device) for device in getattr(_machine(scenario), "dies", ()))
    capacity = min((dict(path.buffers).get("l1", 0) for path in paths), default=0)
    for op in ops:
        for port, anchor, byte_count in dict(op.metadata).get("prefetch_windows", ()):
            if 0 < byte_count <= capacity:
                yield WeightPrefetch(port, anchor, max_bytes=byte_count)

def solve_framework(
    dossier: ScenarioDossier, *, dual_report: DualSubgradientReport | None = None,
    dual_program=None, event_dag=None, dual_certificate=None, max_trials: int = DEFAULT_MAX_TRIALS,
    track_override: str | None = None,
    initial_seed: tuple[Any, Any] | None = None,
    stages: tuple[str, ...] = FRAMEWORK_STAGES,
) -> FrameworkSolveResult:
    from mindie_agent.sim.rewrite.verify import SoundnessInversionError

    search = _TrialSearch(dossier, max_trials, dual_program=dual_program,
                          event_dag=event_dag, dual_certificate=dual_certificate)
    unmerge, mainline = _seed_plans(dossier)
    u_ns = _wall(_field(dossier, "unmerge_eval", "unmerge"))
    m_ns = _wall(_field(dossier, "mainline_eval", "mainline"))
    if initial_seed is not None:
        seed_plan, seed_eval = initial_seed
        search.seed(seed_plan, seed_eval)
    elif track_override == "shipping":
        seed = mainline
        full = search.try_finalize(seed)
        if full is None or not _accepted(full) or _wall(full) > m_ns:
            raise SoundnessInversionError("no fully verified shipping plan meets mainline baseline")
        search.seed(seed, full)
    else:
        seed = mainline if m_ns <= u_ns else unmerge
        full = search.try_finalize(seed)
        if full is None or not _accepted(full) or _wall(full) > min(m_ns, u_ns):
            alternate = unmerge if seed == mainline else mainline
            full = search.try_finalize(alternate)
            seed = alternate
        if full is None or not _accepted(full) or _wall(full) > min(m_ns, u_ns):
            raise SoundnessInversionError("no fully verified plan meets the fastest baseline")
        search.seed(seed, full)
        alternate = unmerge if seed == mainline else mainline
        if alternate != seed:
            other = search.try_finalize(alternate)
            if other is not None and _accepted(other):
                if _wall(other) < _wall(full):
                    search.seed(alternate, other)
                else:
                    search.frontier[alternate.base_graph_sha256] = (alternate, other)

    active_stages = tuple(stages) or FRAMEWORK_STAGES
    loo_quota = search.remaining // (len(active_stages) + 1)
    quota = (search.remaining - loo_quota + len(active_stages) - 1) // len(active_stages)
    before = search.remaining
    if initial_seed is None:
        search.loo(mainline, m_ns, quota // 2, consider=True)
        if _wall(search.best_eval) < m_ns:
            is_unmerge = search.best_plan.base_graph_sha256 != mainline.base_graph_sha256
            search.record_seed_transition(
                "F0_unmerge_rebase" if is_unmerge else "F0_seed_prune",
                before_ns=m_ns,
                before_plan=mainline,
                before_eval=_field(dossier, "mainline_eval", "mainline"),
                transition_kind="unmerge_rebase" if is_unmerge else "seed_prune",
            )

    def proposals(base, scenario, stage):
        entry = search.frontier.get(base.base_graph_sha256)
        base_applied = getattr(entry[1], "applied", None) if entry is not None else None
        if base_applied is not None and getattr(base_applied, "executable", None):
            ops = _unique_ops(op for rank in base_applied.executable for op in rank.ops)
        else:
            ops = _unique_ops(op for _, op in _atomic_ops(scenario))
        if stage == "F3_stream_core":
            stream_iter = _stream_candidates(scenario, ops)
            first = next(stream_iter, None)
            search.note_eligible(1 if first is not None else 0)
            if first is not None:
                yield _stream_plan(base, stage, first)
                for op in stream_iter:
                    yield _stream_plan(base, stage, op)
            return
        operations = tuple(
            _local_operations(
                scenario,
                ops,
                mainline,
                track_override=track_override,
                bottleneck_ops=dict(getattr(dossier, "bottleneck_ops", ()) or ()),
            )
            if stage == "F1_local_k1"
            else _collective_operations(ops, dual_report) if stage == "F2_collective_dbo"
            else _prefetch_operations(scenario, ops)
        )
        search.note_eligible(len(operations))
        yield from (_with_operations(base, stage, (op,)) for op in operations)

    for index, stage in enumerate(active_stages):
        plans = _interleave(proposals(base, scenario, stage) for base, scenario in _search_bases(dossier, search))
        limit = (search.remaining - loo_quota) // (len(active_stages) - index)
        if index == 0:
            limit = max(0, quota - (before - search.remaining))
        search.stage(stage, plans, limit)
    impacts = search.loo(search.best_plan, _wall(search.best_eval), search.remaining)
    return FrameworkSolveResult(search.best_plan, search.best_eval, _wall(search.best_eval),
                                u_ns, m_ns, tuple(search.history), impacts, search.tried,
                                search_stats=search.stats(),
                                stage_provenance=tuple(search.provenance))
