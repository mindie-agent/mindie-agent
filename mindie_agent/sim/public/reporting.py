# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Evaluation-to-export L5b orchestrator outside pure read-only ``mindie_sim.export``.

[Role] Bridge ``PredictionSpine``, ``compose.runtime.resolve_step_contracts``,
  ``optimization.ladder.solve_target_step_receipt``, ``optimization.codesign``,
  ``rewrite.schema.load_rewrite_plan``, and ``stacks.vllm_ascend.speculative``
  into pure read-only ``mindie_sim.export`` views (``ExportBundle``,
  ``OperatorMatrixManifest``, ``BenchPlanV2``) so ``mindie_sim/export/**``
  remains syntactically isolated (``AG018``) from lowering and optimization.
[Invariants]
  * Every bundle and matrix cell executes through the single ``PredictionSpine``
    with resolved ``(ScenarioContract, RuntimeQuantPlan, StackLoweringPlan)``
    contracts; zero duplicate evaluators or re-lowering paths.
  * Never imports ``mindie_sim.api``, ``mindie_sim.solve``, or ``mindie_sim.cli``
    so the L5b call graph stays strictly acyclic.
[Timeouts & Locks] Honors ``ReplayOptions.deadline_mono``; no locks or device
  contexts.
[Side-Effect Policy] Read-only over caller cases and observation paths; delegates
  explicit output writes to ``export.matrix_writer`` only when requested.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from operator import itemgetter
from pathlib import Path
from time import monotonic
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.contracts.ir.types import Phase as PhaseKind
from mindie_agent.contracts.reconciliation import error_percent
from mindie_agent.contracts.stage_e_admission import (
    CertificationScope,
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE
from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.runtime import resolve_case_contracts, resolve_step_contracts
from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.export import export_comparison_xlsx as _publish_comparison_xlsx
from mindie_agent.sim.export import export_msprof_trace as _publish_msprof_trace
from mindie_agent.sim.export.action_plan import ComparisonPlan
from mindie_agent.sim.export.bundle import (
    ExportBundle as ServingExportBundle,
)
from mindie_agent.sim.export.bundle import (
    project_bundle,
    project_feature_track_report,
    resolve_hardware_alias,
)
from mindie_agent.sim.export.matrix_projection import (
    DEFAULT_HISPARSE_TOPK_BUFFER,
    DEFAULT_OUTPUT_TOKENS_BUDGET,
    DEFAULT_PREFILL_CHUNK_CAP,
    DEFAULT_TP,
    FABRIC_ROUTE_LINK_TIERS,
    ROUND_PCT_DIGITS,
    ROUND_US_DIGITS,
    _fabric_v2_cases_for_sku,
    _hardware_machine_direct,
    _MatrixValue,
    _resolve_local_kv_abi_divisor,
    _resolve_model_label,
    _short_digest,
    build_fabric_cases,
    build_hardware_view,
    derive_physical_seq_cliffs,
    finalize_operator_matrix_manifest,
    project_matrix_cell,
    resolve_model_spec_public,
)
from mindie_agent.sim.export.matrix_projection import (
    build_bench_plan as _build_bench_plan_pure,
)
from mindie_agent.sim.export.matrix_projection import (
    build_bench_plans_by_sku as _build_bench_plans_by_sku_pure,
)
from mindie_agent.sim.export.matrix_projection import (
    enumerate_parallel_arms as _enumerate_parallel_arms_pure,
)
from mindie_agent.sim.export.matrix_writer import (
    MatrixExportProjection,
    MatrixExportReceipt,
    prepare_operator_matrix,
)
from mindie_agent.sim.export.matrix_writer import (
    export_operator_matrix as _export_operator_matrix_pure,
)
from mindie_agent.sim.export.xlsx_exporter import XlsxExportSummary, prepare_comparison_xlsx
from mindie_agent.sim.export.xlsx_summary import (
    TamperedSurfaceProjectionError,
    admission_payload,
    project_surface_metrics,
    surface_evidence,
    validate_export_bundle,
    verify_surface_projection,
)
from mindie_agent.sim.hub.evaluator import (
    _reject_diagnostic_input,
    _validate_plan_admission,
    _validate_receipt_plan,
    evaluate_plan,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import seal_execution
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, _validate_case_plan
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    canonical_sha256,
    parse_dtype_code,
)
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, FirstTokenCommitBoundary
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    ParallelTopology,
    SpeculativeContract,
    logical_boundary_sha256,
)
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_SHARDING_CONTRACT, OpShardingContract
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalReplayContext,
)
from mindie_agent.sim.ir.sla_ramp import SolveBudgetController, SolveCoverageReceipt
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Metric,
    Slot,
)
from mindie_agent.sim.optimization.codesign import (
    collect_codesign_opportunities,
    kernel_synthesis_specs,
)
from mindie_agent.sim.optimization.contracts import TieredOptimizationLadder
from mindie_agent.sim.optimization.framework_solver import (
    FrameworkSolveBudget,
    SolveBudgetExhausted,
)
from mindie_agent.sim.optimization.ladder import (
    FiveLevelReport,
    solve_tiered_optimization_ladder,
    summarize_origin_dual_track_bounds,
)
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.evaluation import _resolve_default_primitive_table
from mindie_agent.sim.prediction.execution.dispatch import cohorts
from mindie_agent.sim.prediction.memory_accounting import evaluate_hbm_admissibility
from mindie_agent.sim.prediction.network.sla import _cohort_hw_signature
from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
from mindie_agent.sim.prediction.program.implementation_audit import (
    nested_boundary,
)
from mindie_agent.sim.prediction.runtime.engine import check_active_deadline
from mindie_agent.sim.prediction.runtime.leaf_lowering import LoweredLeafProgram, lower_leaf_program
from mindie_agent.sim.prediction.spine import propagate_receipt_dual_track_bounds
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.public.origin import (
    OriginStepEvaluation,
    OriginStepRow,
    _applied_pipeline_receipts,
    _resolve_case_stack_track,
    _select_final_receipt_stage,
    finalize_evaluation,
)
from mindie_agent.sim.reconciliation.campaign_integrity import (
    verify_campaign_integrity,
    verify_plan_and_occurrence_conservation,
    verify_training_manifest_independence,
)
from mindie_agent.sim.reporting import (
    build_dual_track_bounds_payload,
    prepare_blind_plan,
    prepare_msprof_trace,
    resolve_dual_track_bounds,
)
from mindie_agent.sim.rewrite.apply import AppliedPlan, ResolvedScenario
from mindie_agent.sim.rewrite.dual_cert import DualSubgradientReport
from mindie_agent.sim.rewrite.oracle import compile_applied_origin
from mindie_agent.sim.rewrite.schema import Edit, FuseRegion, RewritePlan, load_rewrite_plan
from mindie_agent.sim.rewrite.step_compiler import _PreparedGraph
from mindie_agent.sim.rewrite.verify import verify_applied_origin_timing
from mindie_agent.sim.schema.bench_matrix import (
    BYTES_PER_GB,
    DEFAULT_SEQ_MIN,
    PCT_SCALE,
    US_PER_SECOND,
    BenchJson,
    BenchPlanV2,
    CampaignManifest,
    CanonicalKernelKey,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    MatrixCellDisposition,
    MatrixSpec,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    ParallelArmSpec,
    ReverseIndexEntry,
    SeqCliffPoint,
    StepSummary,
)
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError, _text, dtype_bytes
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.hardware_links import Link
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    encode_json,
    is_wire_null,
    json_payload,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import GlobalRank, ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.report import (
    DEFAULT_EXPORT_TARGET_TRIALS,
    DEFAULT_GAP_RADAR_TOP_K,
    MIB_BYTES,
    NS_PER_US,
    US_PER_MS,
    ComparisonRequest,
    ExportBundle,
    FabricOperatorCurvePoint,
    OriginReceipt,
    ServingPlanReceipt,
    TraceExportSummary,
    TraceProjection,
    XlsxProjection,
)
from mindie_agent.sim.schema.scenario import CoDesignOpportunity, DualTrackBoundSummary
from mindie_agent.sim.schema.stack import (
    StackTrackSpec,
    _SummarizeCompanion,
    compute_model_checkpoint_fingerprint,
    evaluate_five_tuple_admission,
    load_five_tuple_ledger,
    stack_runtime_policy,
)
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    CaseInput,
    EngineStepReceipt,
    FusedPipelineDescriptor,
    OpOccurrence,
    ReplayOptions,
    StageReceipt,
    StepEvaluation,
    StepRequest,
    StructureRequest,
    resolve_arch_family_tag,
)

from .api_support import (
    _request_admission,
    case_for_sealed_plan,
    compile_origin_step,
    evaluate_origin_step,
    project_origin_step,
    project_origin_structure,
)

_DEFAULT_REPLAY = ReplayOptions()
MAX_CAMPAIGN_JSON_BYTES = 50 * MIB_BYTES

_FABRIC_PROTOCOL_COLLECTIVES: Mapping[
    str, Literal["allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"]
] = MappingProxyType({
    "all_reduce": "allreduce",
    "all_gather": "allgather",
    "reduce_scatter": "reduce_scatter",
    "all_to_all": "alltoall",
    "all_to_all_v": "alltoallv",
})


def project_origin_operator_report(
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, *, case: Case | None = None,
) -> JsonObject:
    """Project per-occurrence work and costs from the evaluated Track A step."""
    bindings = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    rows: list[JsonValue] = []
    isolation: set[tuple[int, int, str, str]] = set()
    verify_surface_projection((receipt,), {"physical_plan_sha256": plan.physical_plan_sha256})
    if case is None:
        case = case_for_sealed_plan(plan.replay_context.value.checkpoint_quant.model_id, plan)
    parallel = case.runtime.parallel
    placement = case.machine.validate_placement(parallel)
    for kernel in receipt.kernels:
        op = bindings[kernel.occurrence_key]
        replica, stage, rank, op_id = kernel.occurrence_key
        duration_ms = kernel.duration_us / US_PER_MS
        rows.append({
            "replica": replica, "stage": stage, "rank": rank,
            "operator": {
                "op_id": op_id, "family": kernel.family, "recipe": kernel.implementation_id,
                "flops": kernel.compute_ops, "vector_ops": kernel.vector_ops,
                "hbm_bytes": kernel.hbm_total_bytes, "link_bytes": kernel.link_bytes,
                "source_logical_ids": list(op.source_logical_ids),
            },
            "program": kernel.implementation_id,
            "basis": {"calibration": receipt.hardware_env.primitive_binding.mode},
            "occurrences": 1, "duration_ms": duration_ms, "total_ms": duration_ms,
        })
        if parallel.ep_spans_dp and op.hccl_group.present:
            group = op.hccl_group.value
            if group.group_id.startswith("ep:"):
                replicas = {placement.coord_for_physical_rank(GlobalRank(die)).replica for die in group.ranks}
                mode = "complete_cohort" if len(replicas) > 1 else "per_replica"
                isolation.add((replica, stage, op_id, mode))
    modes = {item[-1] for item in isolation}
    ordered_isolation: list[tuple[int, int, str, str]] = sorted(isolation)
    return {
        "schema": "mindie-sim.operators/1",
        **wire_mapping(project_json(model_coverage(case.model)), "invalid_model_coverage"),
        "boundary": "sum_of_isolated_device_programs",
        "timing_basis": "evaluated_kernel_occurrences",
        "replicas": [replica for replica, _ in plan.requests_by_replica],
        "cross_dp_transport_isolation": "mixed" if len(modes) > 1 else next(iter(modes), "per_replica"),
        "transport_isolation_signature": sha256(
            json.dumps(ordered_isolation, separators=(",", ":")).encode("utf-8"),
        ).hexdigest(),
        "operator_occurrences": len(rows),
        "operator_sum_ms": sum(kernel.duration_us for kernel in receipt.kernels) / US_PER_MS,
        "operators": rows,
    }


if TYPE_CHECKING:
    from mindie_agent.sim.solve import EfficiencyAnalyzer


_WireValue: TypeAlias = JsonTree
_OccurrenceProjection: TypeAlias = dict[tuple[int, int, str], dict[str, _WireValue]]
_PrimitiveOverride: TypeAlias = PrimitiveTable | Literal[False] | None
_RewriteInput: TypeAlias = RewritePlan | Mapping[str, PlainJsonValue] | str | Path
_TargetResult: TypeAlias = tuple[
    OriginStepEvaluation, TieredOptimizationLadder | None, tuple[CoDesignOpportunity, ...],
    tuple[JsonObject, ...], bool, tuple[str, ...], SolveCoverageReceipt | None,
]


class _SolveTieredLadder(Protocol):
    def __call__(
        self, case: Case, request: StepRequest, candidate: OriginStepEvaluation,
        replay_applied: Callable[[ResolvedScenario, AppliedPlan, ReplayOptions], OriginStepEvaluation], /, *,
        baseline: StepEvaluation | None, replay: ReplayOptions, rewrite_plan: RewritePlan | None,
        primitive_table: PrimitiveTable | None, max_trials: int, allow_synthesis: bool,
        controller: FrameworkSolveBudget,
    ) -> tuple[
        OriginStepEvaluation, TieredOptimizationLadder, tuple[FuseRegion, ...],
        tuple[Edit, ...], DualSubgradientReport, SolveCoverageReceipt,
    ]: ...


class _ProjectPipelineReceipts(Protocol):
    def __call__(
        self, pipelines: Sequence[FusedPipelineDescriptor], /, *, applied_edits: Sequence[JsonObject],
    ) -> tuple[JsonObject, ...]: ...


def _wire_items(value: _WireValue) -> Sequence[_WireValue]:
    if isinstance(value, Sequence):
        return value
    if value is None or value is JsonNull.NULL:
        return ()
    raise TypeError(f"invalid_sequence_value:{type(value).__name__}")


def _wire_int_or(value: _WireValue, default: int) -> int:
    if value is None or value is JsonNull.NULL or not value:
        return default
    if isinstance(value, (str, int, float)):
        return int(value)
    raise TypeError(f"invalid_integer_value:{type(value).__name__}")


def _structure_maps_from_payload(
    payload: Mapping[str, _WireValue],
) -> tuple[_OccurrenceProjection, _OccurrenceProjection]:
    native_by_node: dict[str, dict[str, _WireValue]] = {}
    for call in _wire_items(payload.get("native_calls")):
        if isinstance(call, Mapping) and call.get("node_id"):
            native_by_node[str(call["node_id"])] = dict(call)
    node_by_occ: _OccurrenceProjection = {}
    occ_by_nid: dict[str, tuple[int, int, str]] = {}
    for key in ("nodes", "resource_operators"):
        for node in _wire_items(payload.get(key)):
            if isinstance(node, Mapping) and node.get("op_id"):
                nd = dict(node)
                nid = str(nd.get("node_id") or "")
                if nid and nid in native_by_node:
                    nd["native_call"] = native_by_node[nid]
                occ_key = (_wire_int_or(nd.get("replica"), 0), _wire_int_or(nd.get("stage"), 0), str(nd["op_id"]))
                node_by_occ[occ_key] = nd
                if nid:
                    occ_by_nid[nid] = occ_key
    subgraph_by_occ: _OccurrenceProjection = {}
    for sg in _wire_items(payload.get("subgraphs")):
        if not isinstance(sg, Mapping):
            continue
        sg_dict = dict(sg)
        for node_id in _wire_items(sg_dict.get("node_ids")):
            member_key = occ_by_nid.get(str(node_id))
            if member_key is not None:
                subgraph_by_occ.setdefault(member_key, sg_dict)
    return node_by_occ, subgraph_by_occ


def _remap_link_ranks(lk: Link, rank_swap: Mapping[int, int]) -> Link:
    new_members = tuple(rank_swap.get(int(m), int(m)) for m in lk.members)
    new_rates = tuple((rank_swap.get(r, r), rate) for r, rate in lk.endpoint_rates)
    new_ids = tuple((rank_swap.get(r, r), eid) for r, eid in lk.endpoint_ids)
    return replace(lk, members=new_members, endpoint_rates=new_rates, endpoint_ids=new_ids)


def _cohort_case_for_group(parsed: Case, group: tuple[int, ...], base_group: tuple[int, ...]) -> Case:
    if group == base_group or len(group) != len(base_group):
        return parsed
    p = parsed.runtime.parallel
    stride = max(1, int(p.pp)) * max(1, int(p.tp) * int(p.pcp))
    src_idx = [r * stride + k for r in group for k in range(stride)]
    dst_idx = [r * stride + k for r in base_group for k in range(stride)]
    dies = list(parsed.machine.dies)
    if max(src_idx, default=-1) >= len(dies) or max(dst_idx, default=-1) >= len(dies):
        return parsed
    rank_swap: dict[int, int] = {}
    for d_i, s_i in zip(dst_idx, src_idx, strict=True):
        d_rank, s_rank = int(dies[d_i].rank), int(dies[s_i].rank)
        rank_swap[s_rank] = d_rank
        rank_swap[d_rank] = s_rank
        dies[d_i], dies[s_i] = replace(dies[s_i], rank=d_rank), replace(dies[d_i], rank=s_rank)
    new_links = tuple(_remap_link_ranks(lk, rank_swap) for lk in parsed.machine.links)
    return replace(
        parsed,
        machine=replace(parsed.machine, dies=tuple(dies), links=new_links),
    )


def _distinct_cohort_workloads(
    parsed: Case, step_req: StepRequest,
) -> tuple[tuple[tuple[int, ...], Case, StepRequest], ...]:
    groups = [tuple(int(r) for r in grp) for grp in cohorts(parsed.runtime.parallel, parsed.machine)]
    if len(groups) <= 1:
        return ()
    hw0 = _cohort_hw_signature(parsed, groups[0])
    if step_req.requests:
        seen_hw: list[tuple[Hashable, ...]] = []
        req_slices: list[tuple[tuple[int, ...], Case, StepRequest]] = []
        for grp in groups:
            hw_sig = _cohort_hw_signature(parsed, grp)
            if any(hw_sig == prev for prev in seen_hw):
                continue
            seen_hw.append(hw_sig)
            c_case = parsed if hw_sig == hw0 else _cohort_case_for_group(parsed, grp, groups[0])
            req_slices.append((grp, c_case, step_req))
        return tuple(req_slices) if len(req_slices) > 1 else ()
    dp = max(1, int(parsed.runtime.parallel.dp))
    if isinstance(step_req.sequences, int):
        per_rep = [int(step_req.sequences)] * dp
    else:
        sequence_counts: Callable[[Sequence[int], range], dict[int, int]] = cohort_sequence_counts
        counts = sequence_counts(step_req.sequences, range(dp))
        per_rep = [int(counts[r]) for r in range(dp)]
    seen: list[tuple[tuple[Hashable, ...], tuple[int, ...]]] = []
    slices: list[tuple[tuple[int, ...], Case, StepRequest]] = []
    for grp in groups:
        g_seqs = tuple(per_rep[r] for r in grp)
        if not any(v > 0 for v in g_seqs):
            continue
        hw_sig = _cohort_hw_signature(parsed, grp)
        sig_key = (hw_sig, g_seqs)
        if any(sig_key == prev for prev in seen):
            continue
        seen.append(sig_key)
        c_case = parsed if hw_sig == hw0 else _cohort_case_for_group(parsed, grp, groups[0])
        c_req = replace(step_req, sequences=(g_seqs[0] if len(g_seqs) == 1 else g_seqs))
        slices.append((grp, c_case, c_req))
    if len(slices) <= 1 and (not slices or (slices[0][0] == groups[0] and slices[0][1] is parsed)):
        return ()
    return tuple(slices)


def _evaluate_step_via_spine(
    eval_case: Case,
    step_req: StepRequest,
    *,
    replay: ReplayOptions,
    primitive_table: _PrimitiveOverride,
    streams: tuple[StreamPlan, ...],
) -> tuple[
    OriginStepEvaluation,
    _OccurrenceProjection,
    _OccurrenceProjection,
    Slot[StackTrackSpec],
]:
    if streams:
        raise ModelingError("canonical_step_stream_override_unavailable")
    spine, environment, logical, plan = compile_origin_step(eval_case, step_req, primitive_table=primitive_table)
    receipt = evaluate_origin_step(spine, plan, step_req, replay)
    step_eval = project_origin_step(
        eval_case, step_req, environment, plan, receipt,
        rewritten=plan,
        primitive_table=(spine.primitive_table.value if spine.primitive_table.present else None),
    )
    structure = project_origin_structure(logical, plan, StructureRequest(step_req, native_evidence=True))
    struct_by_occ, subgraph_by_occ = _structure_maps_from_payload(structure.payload)
    _, _, lowering = resolve_step_contracts(eval_case, step_req)
    return _with_native_fusion_lineage(step_eval), struct_by_occ, subgraph_by_occ, lowering.track_spec


def _with_native_fusion_lineage(step_eval: StepEvaluation) -> OriginStepEvaluation:
    if not isinstance(step_eval, OriginStepEvaluation):
        raise ModelingError("reporting_requires_origin_step_evaluation")
    pipelines = list(step_eval.pipelines)
    represented = {pipeline.owner for pipeline in pipelines}
    for row in step_eval.operators:
        if row.occurrence in represented:
            continue
        if not isinstance(row, OriginStepRow):
            raise ModelingError("reporting_requires_origin_step_row")
        ids = _replacement_ids(row.op_spec.value if row.op_spec.present else None) or row.physical_kernel.source_logical_ids
        if len(ids) < 2:
            continue
        owner = row.occurrence
        pipelines.append(FusedPipelineDescriptor(
            owner, row.family, row.implementation, (owner.op_id,), ids, (), row.sources,
            member_occurrences=tuple(OpOccurrence(owner.replica, owner.stage, owner.rank, op_id) for op_id in ids),
        ))
    return replace(step_eval, pipelines=tuple(pipelines))


def _replacement_ids(op: OpSpec | None) -> tuple[str, ...]:
    if op is None:
        return ()
    values = nested_boundary(op).get("replaced_occurrences", ())
    if not isinstance(values, Sequence):
        raise ModelingError("operator_audit_occurrences_expected_sequence")
    ids: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ModelingError("operator_audit_occurrence_expected_text")
        ids.append(value)
    return tuple(ids)


def _compute_va_serving_rules_summary(
    parsed: Case,
    *,
    step_req: StepRequest,
    cache_dtype: str | None,
    summarize: _SummarizeCompanion,
) -> Mapping[str, JsonValue]:
    hw_fam = normalize_hw_family(str(parsed.machine.sku or parsed.machine.name or resolve_arch_family_tag(parsed)))
    spec_tokens = 0
    for key, value in parsed.runtime.metadata:
        if key == "draft_proposal_tokens":
            spec_tokens = _wire_int_or(value, 0)
    inferred = max(0, int(step_req.tokens) - 1) if step_req.phase == "decode" else 0
    proposals = spec_tokens if spec_tokens > 0 else inferred
    p = parsed.runtime.parallel
    seq_count = int(step_req.sequences) if isinstance(step_req.sequences, int) else max(
        (int(v) for v in step_req.sequences), default=1,
    )
    if step_req.requests:
        seq_count = max(1, sum(1 for v in step_req.requests if not v.padding))
    declared_kv = parsed.model.kv_dtype if cache_dtype is None else cache_dtype
    eff_kv = _text(declared_kv, "va_serving_rules_kv_cache_dtype_required").lower()
    return summarize(
        str(parsed.model.name), hw_family=hw_fam,
        tp=int(p.tp), dp=int(p.dp), ep=int(p.ep), pp=int(p.pp),
        target_kv_dtype=eff_kv, proposals=proposals, max_num_seqs=max(1, seq_count),
    )


def _project_verified_edits(edits: Sequence[Edit]) -> tuple[JsonObject, ...]:
    """Render caller edit evidence once the target step has verified the plan."""
    receipts = []
    for edit in edits:
        operation = edit.operation
        record: JsonObject = {
            "edit_id": edit.edit_id,
            "opcode": type(operation).__name__,
            "status": "applied",
            "verified": True,
        }
        if isinstance(operation, FuseRegion):
            record.update(
                members=[member.id for member in operation.members],
                fusion_tier=str(operation.fusion_tier),
                abi_ids=[boundary.abi_id for boundary in operation.kernel_boundaries if boundary.abi_id],
            )
        receipts.append(record)
    return tuple(receipts)


def _run_target_receipt_for_case(
    eval_case: Case,
    step_req: StepRequest,
    *,
    replay: ReplayOptions,
    primitive_table: _PrimitiveOverride,
    ext_plan: RewritePlan | None,
    target_max_trials: int,
    allow_synthesis: bool,
    comparison_baseline: StepEvaluation | None,
    controller: FrameworkSolveBudget,
) -> _TargetResult:
    spine = CanonicalOriginSpine(eval_case, primitive_table=Slot.of(primitive_table)
                                 if isinstance(primitive_table, PrimitiveTable) else EMPTY_SLOT)
    if primitive_table is False:
        raise ModelingError("canonical_step_disable_primitive_table_unavailable")
    invocation = spine.resolve_invocation(step_req)
    environment = invocation.environment
    compiled = spine.compile_invocation(invocation.program, invocation)
    plan = compiled.physical_plan
    bound_table = spine.primitive_table.value if spine.primitive_table.present else None
    native = project_origin_step(
        eval_case, step_req, environment, plan, evaluate_origin_step(spine, plan, step_req, replay),
        rewritten=compiled.executable, primitive_table=bound_table,
    )
    native = _with_native_fusion_lineage(native)
    if not native.evaluated_origin.memory.fits_hbm:
        return native, None, (), (), False, (), None
    baseline = comparison_baseline if _same_fixed_step(comparison_baseline, native) else None
    source_case = compiled.case

    def replay_applied(
        resolved: ResolvedScenario, applied: AppliedPlan, options: ReplayOptions,
    ) -> OriginStepEvaluation:
        def compile_bound(rewritten: _PreparedGraph) -> PhysicalKernelPlan:
            return spine.compile_rewrite_variant(invocation, rewritten, source_case, plan, spine.primitive_table)

        def expand_calls(ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
            return spine.expand_source_calls(ops, source_case.runtime.kernels)

        physical, pipelines = compile_applied_origin(
            plan, resolved, applied, compile_bound=compile_bound,
            expand_calls=expand_calls,
            bind_residual_norm=partial(spine.bind_rewrite_residual_norm, source_case),
        )
        if physical is plan:
            return native
        if not controller.reserve_eval():
            raise SolveBudgetExhausted(controller.finalize(covered_frontier_count=0, unresolved_candidates=1))
        started = monotonic()
        try:
            receipt = evaluate_origin_step(spine, physical, step_req, options)
        finally:
            controller.record_reserved_eval(
                elapsed_ms=(monotonic() - started) * 1000, aggregate_rss_bytes=controller.entry_rss_bytes,
            )
        evaluated = project_origin_step(
            source_case, step_req, environment, physical, receipt,
            rewritten=physical, primitive_table=bound_table,
        )
        if not isinstance(evaluated, OriginStepEvaluation):
            raise ModelingError("reporting_requires_origin_step_evaluation")
        verify_applied_origin_timing(evaluated)
        return _with_native_fusion_lineage(replace(evaluated, tier="should_achieve", pipelines=pipelines))

    solve_ladder: _SolveTieredLadder = solve_tiered_optimization_ladder
    selected, ladder, regions, edits, pricing, coverage = solve_ladder(
        eval_case, step_req, native, replay_applied,
        baseline=baseline, replay=replay, rewrite_plan=ext_plan,
        primitive_table=bound_table or _resolve_default_primitive_table(eval_case),
        max_trials=target_max_trials, allow_synthesis=allow_synthesis, controller=controller,
    )
    co_opps = collect_codesign_opportunities(
        selected.effective_case.value, step_request=step_req, primitive_table=bound_table,
        specs=kernel_synthesis_specs(baseline or native, selected, ladder.proposals),
        fuse_regions=regions,
    )
    restored = selected is baseline and baseline is not native
    project_pipelines: _ProjectPipelineReceipts = _applied_pipeline_receipts
    applied = project_pipelines(selected.pipelines, applied_edits=_project_verified_edits(edits))
    return selected, ladder, co_opps, applied, restored, pricing.tight_resources, coverage


def _same_fixed_step(before: StepEvaluation | None, after: StepEvaluation | None) -> TypeGuard[OriginStepEvaluation]:
    if not isinstance(before, OriginStepEvaluation) or not isinstance(after, OriginStepEvaluation) or before.request != after.request:
        return False
    prior, current = before.effective_case.value, after.effective_case.value
    return (
        prior.model == current.model and prior.machine == current.machine
        and prior.runtime.parallel == current.runtime.parallel
        and before.quant_plan_digest == after.quant_plan_digest
        and before.physical_plan.workload_binding_sha256 == after.physical_plan.workload_binding_sha256
        and before.evaluated_origin.memory.fits_hbm
    )


_BundleT = TypeVar("_BundleT", bound=ExportBundle)


def project_tiered_floor(
    bundle: _BundleT, ladder: Mapping[str, _WireValue], *, tight_resources: tuple[str, ...] | None = None,
) -> _BundleT:
    """Use the common certificate for comparison KPIs while retaining raw origin evidence."""
    floor_ms = ladder["hardware_l_star_ms"]
    if not isinstance(floor_ms, (int, float)):
        raise ModelingError("tiered_optimization_invalid_comparison_floor")
    root_ns = round(floor_ms * NS_PER_MS)
    kpi = bundle.kpi_receipt.value
    if not 0 < root_ns <= kpi.step_span_ns:
        raise ModelingError("tiered_optimization_invalid_comparison_floor")
    return replace(
        bundle, step_l_star_ns=root_ns, step_l_star_lean_us=root_ns / NS_PER_US, step_certificate_valid=True,
        step_tight_resources=(bundle.step_tight_resources if tight_resources is None else tight_resources),
        kpi_receipt=Slot.of(replace(
            kpi, step_l_star_ns=root_ns,
            l_star_attainment_pct=Metric.present(100 * root_ns / kpi.step_span_ns),
            l_star_gap_ratio=Metric.present(kpi.step_span_ns / root_ns),
        )),
    )


@runtime_checkable
class _ReportWithLadder(Protocol):
    @property
    def ladder(self) -> FiveLevelLadderMetrics: ...


class _ReplaceBundleConfig(Protocol):
    def __call__(
        self, bundle: ExportBundle, /, *, effective_config: Mapping[str, _WireValue],
    ) -> ExportBundle: ...


def require_step_report(value: OriginStepEvaluation, request: StepRequest, requested: Case) -> StepEvaluation:
    from .errors import ExtensionError

    if value.request != request:
        raise ExtensionError("extension_step_result_requires_matching_step_evaluation")
    effective = parse_case(value.effective_case.value_or(requested))
    stack = resolve_case_contracts(effective, phase=request.phase, publish_scenario=False)[2].stack_id
    requested_stack = stack if requested == effective else resolve_case_contracts(
        requested, phase=request.phase, publish_scenario=False,
    )[2].stack_id
    ideal = stack == StackReleasePin.IDEAL_TARGET.value
    shipping = request.admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
    if (requested_stack == StackReleasePin.IDEAL_TARGET.value) != ideal:
        raise ExtensionError("extension_step_report_stack_plane_mismatch")
    if ideal != (value.provenance_tier == ProvenanceTier.THEORETICAL_UPPER_BOUND):
        raise ExtensionError("extension_step_report_ideal_provenance_mismatch")
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE if ideal else request.admission_mode
    if value.admission_mode != mode or (shipping and not ideal) != (value.provenance_tier == ProvenanceTier.SEALED_SIMULATION):
        raise ExtensionError("extension_step_report_admission_mismatch")
    if value.five_tuple_key.present:
        key = value.five_tuple_key.value
        if ideal != (key.stack_pin_and_cann == StackReleasePin.IDEAL_TARGET.value):
            raise ExtensionError("extension_step_report_stack_key_mismatch")
        for case in (requested, effective):
            if (key.family, key.model_checkpoint_fingerprint, key.hw_sku) != (
                case.model.name, compute_model_checkpoint_fingerprint(case.model), case.machine.sku or case.machine.name,
            ):
                raise ExtensionError("extension_step_report_case_mismatch")
        ledger = load_five_tuple_ledger()
        if value.scope_sha256 != key.scope.scope_sha256() or value.ledger_sha256 != ledger.ledger_sha256:
            raise ExtensionError("extension_step_report_seal_mismatch")
        decision = evaluate_five_tuple_admission(
            key, admission_mode=mode, runtime_stack=stack, ledger=ledger,
        )
        if decision.provenance_tier != value.provenance_tier:
            raise ExtensionError("extension_step_report_provenance_mismatch")
    elif shipping and not ideal:
        raise ExtensionError("extension_step_report_certification_required")
    for arm in (requested,) if requested == effective else (requested, effective):
        try:
            _validate_export_step(arm, request, value)
        except ModelingError as exc:
            raise ExtensionError(str(exc)) from exc
    if shipping and not ideal:
        for case in (requested,) if requested == effective else (requested, effective):
            _, _, _, plan = compile_origin_step(case, request)
            if plan.execution_envelope.value.five_tuple_key != value.five_tuple_key:
                raise ExtensionError("extension_step_report_certified_scope_mismatch")
    return value


def require_headroom_alignment(simulator: Case, ideal: Case) -> None:
    from mindie_agent.sim.compose import _stage_e_quant_class

    def identity(case: Case) -> tuple[str, str, str, str, str, QuantSpec | None]:
        model = case.model
        quant = replace(model.quant.value, name="", source=(), notes=()) if model.quant.present else None
        return (compute_model_checkpoint_fingerprint(model), _stage_e_quant_class(model),
                model.weight_dtype, model.activation_dtype, model.kv_dtype, quant)

    if (identity(simulator) != identity(ideal) or simulator.machine != ideal.machine
            or simulator.runtime.parallel != ideal.runtime.parallel
            or simulator.runtime.pp_layer_partition != ideal.runtime.pp_layer_partition
            or simulator.workload != ideal.workload):
        raise ModelingError("headroom_arm_identity_mismatch")


def require_headroom_modeler(ideal: Case, request: StepRequest, simulator_role: str) -> None:
    ideal_scenario, _, _ = resolve_step_contracts(ideal, request)
    if ideal_scenario.stack_id != StackReleasePin.IDEAL_TARGET.value:
        raise ModelingError("headroom_modeler_requires_ideal_target")
    if simulator_role != ideal_scenario.deployment_mode:
        raise ModelingError("headroom_arm_deployment_role_mismatch")


def _validate_export_step(case: Case, request: StepRequest, step: StepEvaluation) -> OriginStepEvaluation:
    _reject_diagnostic_input(step)
    if step.provenance_tier == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    if not isinstance(step, OriginStepEvaluation):
        raise ModelingError("reporting_requires_origin_step_evaluation")
    plan, receipt = step.physical_plan, step.evaluated_origin
    _validate_plan_admission(plan)
    _validate_case_plan(case, request, plan)
    _validate_receipt_plan(receipt, plan, request.scope)
    if (step.graph_id != receipt.physical_plan_sha256 or step.stack_id != plan.stack_id
            or step.provenance_tier != receipt.provenance_tier or step.admission_mode != receipt.admission_mode
            or step.five_tuple_key != receipt.five_tuple_key or step.scope_sha256 != receipt.scope_sha256
            or step.ledger_sha256 != receipt.ledger_sha256):
        raise ModelingError("export_receipt_admission_mismatch")
    return step


def evaluate_origin(
    case: CaseInput,
    *,
    request: StepRequest | None = None,
    step_eval: StepEvaluation | None = None,
    engine_step_receipt: EngineStepReceipt | None = None,
    replay: ReplayOptions = _DEFAULT_REPLAY,
    observations_path: str | Path | None = None,
    weight_quant: str | None = None,
    cache_dtype: str | None = None,
    engram_host_offload: bool | None = None,
    include_vision_tower: bool | None = None,
    apply_preset_to_ignored: bool = False,
    apply_target_envelope: bool | None = None,
    target_synthesis: bool = True,
    comparison_baseline: StepEvaluation | None = None,
    target_max_trials: int = DEFAULT_EXPORT_TARGET_TRIALS,
    rewrite_plan: _RewriteInput | None = None,
    allow_unbound_formula: bool = False,
    top_k_radar: int = DEFAULT_GAP_RADAR_TOP_K,
    primitive_table: _PrimitiveOverride = None,
    streams: tuple[StreamPlan, ...] = (),
    handoff_tpot_ms: float | None = None,
    deployment_total_dies: int | None = None,
    pd_pool_summary: Mapping[str, _WireValue] | None = None,
    serve_script_supplied: bool = False,
    five_level_report: FiveLevelReport | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
    include_dual_track_bounds: bool = False,
    t_obs_ns: int | None = None,
    admission_mode: SimulationAdmissionMode | str | None = None,
) -> OriginReceipt:
    """[Cohesive-Pipeline] Evaluate through the spine, then finalize the reporting receipt."""
    _reject_diagnostic_input(case, step_eval, engine_step_receipt, comparison_baseline)
    parsed = case if isinstance(case, Case) else parse_case(dict(case))
    if step_eval is None and engine_step_receipt is not None:
        select_stage: Callable[[EngineStepReceipt], tuple[StageReceipt | None, StageReceipt, bool]] = _select_final_receipt_stage
        _, final_stage, _ = select_stage(engine_step_receipt)
        if not final_stage.step_eval.present:
            raise ModelingError(f"target_stage_missing_step_eval:{final_stage.stage_id}")
        step_eval = final_stage.step_eval.value
    if step_eval is not None:
        step_req = _request_admission(request if request is not None else step_eval.request, admission_mode)
        if step_req != step_eval.request:
            raise ModelingError("export_request_mismatch_step_eval")
        verified_step = _validate_export_step(parsed, step_req, step_eval)
        pt = verified_step.primitive_table
        source_spine = CanonicalOriginSpine(
            parsed, primitive_table=Slot.of(pt.value) if pt.present and isinstance(pt.value, PrimitiveTable) else EMPTY_SLOT,
        )
        source = source_spine.resolve_invocation(step_req)
        source_digest = logical_boundary_sha256(source.program.graph_payload_sha256, source.logical_graph.boundary_roots)
        if source_digest != verified_step.physical_plan.logical_graph_sha256:
            raise ModelingError("export_receipt_logical_graph_mismatch")
    elif request is not None:
        step_req = _request_admission(request, admission_mode)
    else:
        raise ModelingError(
            "missing_explicit_step_request: build_export_bundle requires explicit request or step_eval "
            "(silent decode StepRequest fabrication with 1024 context was deleted)."
        )
    if rewrite_plan is not None and apply_target_envelope is False:
        raise ModelingError("rewrite_plan_conflicts_with_apply_target_envelope_false")
    if engine_step_receipt is not None:
        for stage in engine_step_receipt.stages:
            if stage.step_eval.present and stage.step_eval.value is not step_eval:
                stage_step = stage.step_eval.value
                _reject_diagnostic_input(stage_step)
                if stage_step.request.admission_mode != step_req.admission_mode:
                    raise ModelingError(f"export_stage_admission_mode_mismatch:{stage.stage_id}")
                _validate_export_step(parsed, stage_step.request, stage_step)
    ext_plan = load_rewrite_plan(rewrite_plan) if rewrite_plan is not None else None
    has_explicit_edits = ext_plan is not None and bool(ext_plan.edits)
    track_name = _resolve_case_stack_track(parsed)
    should_synthesize = True if rewrite_plan is not None else (
        apply_target_envelope if apply_target_envelope is not None
        else (track_name == "target" and step_eval is None and engine_step_receipt is None)
    )
    caller_supplied_eval = step_eval is not None or engine_step_receipt is not None
    cohort_workloads = () if caller_supplied_eval else _distinct_cohort_workloads(parsed, step_req)
    eff_case = parsed
    eff_req = step_req
    eff_eval = step_eval
    eff_receipt = engine_step_receipt
    struct_by_occ: _OccurrenceProjection = {}
    subgraph_by_occ: _OccurrenceProjection = {}
    co_opps: tuple[CoDesignOpportunity, ...] = ()
    applied_receipts: tuple[JsonObject, ...] = ()
    reverted = False
    plan_digest = ""
    plan_verified = False
    resolved_track: Slot[StackTrackSpec] = EMPTY_SLOT

    tiered_ladder: TieredOptimizationLadder | None = None
    tight_resources: tuple[str, ...] = ()
    coverage: SolveCoverageReceipt | None = None
    if should_synthesize and eff_receipt is None:
        controller = FrameworkSolveBudget(target_max_trials, defer_deadline_until_search=True)
        candidates = []
        for group, c_case, c_req in cohort_workloads or (((0,), parsed, step_req),):
            result = _run_target_receipt_for_case(
                c_case, c_req, replay=replay, primitive_table=primitive_table,
                ext_plan=ext_plan, target_max_trials=target_max_trials,
                allow_synthesis=target_synthesis, comparison_baseline=comparison_baseline, controller=controller,
            )
            candidates.append((int(round(result[0].span_ms * NS_PER_MS)), -int(group[0]), c_case, result))
        _, _, eff_case, best = max(candidates, key=itemgetter(0, 1))
        eff_eval, tiered_ladder, co_opps, applied_receipts, reverted, tight_resources, coverage = best
        eff_req = eff_eval.request
        plan_digest = eff_eval.physical_plan.rewrite_plan_digest
        plan_verified = tiered_ladder is not None
    if eff_eval is None and eff_receipt is None:
        if cohort_workloads:
            best_eval_item = None
            for grp, c_case, c_req in cohort_workloads:
                c_eval, c_struct, c_sub, c_track = _evaluate_step_via_spine(
                    c_case, c_req, replay=replay, primitive_table=primitive_table, streams=streams,
                )
                key = (int(round(float(c_eval.span_ms) * NS_PER_MS)), -int(grp[0]))
                if best_eval_item is None or key > best_eval_item[0]:
                    best_eval_item = (key, c_case, c_req, c_eval, c_struct, c_sub, c_track)
            assert best_eval_item is not None
            _, eff_case, eff_req, eff_eval, struct_by_occ, subgraph_by_occ, resolved_track = best_eval_item
        else:
            eff_eval, struct_by_occ, subgraph_by_occ, resolved_track = _evaluate_step_via_spine(
                parsed, step_req, replay=replay, primitive_table=primitive_table, streams=streams,
            )

    eff_dual_track = resolve_dual_track_bounds(
        five_level_report=five_level_report,
        dual_track_bounds=dual_track_bounds,
        engine_step_receipt=eff_receipt,
        t_obs_ns=t_obs_ns,
    )
    if eff_dual_track is None and include_dual_track_bounds and primitive_table is not False:
        if not isinstance(eff_eval, OriginStepEvaluation):
            raise ModelingError("dual_track_origin_evidence_required")
        eval_case = eff_eval.effective_case
        if not eval_case.present:
            raise ModelingError("step_evaluation_missing_effective_case")
        bound_table = eff_eval.primitive_table
        eff_pt = primitive_table if primitive_table is not None else (bound_table.value if bound_table.present else None)
        if eff_pt is None:
            eff_pt = _resolve_default_primitive_table(eval_case.value)
        if not isinstance(eff_pt, PrimitiveTable):
            raise ModelingError("dual_cert_primitive_table_required")
        eff_dual_track = resolve_dual_track_bounds(
            dual_track_bounds=summarize_origin_dual_track_bounds(
                eval_case.value, eff_req, eff_eval.evaluated_origin, primitive_table=eff_pt, tiered_ladder=tiered_ladder,
            ),
            t_obs_ns=t_obs_ns,
        )
    if eff_receipt is not None and eff_dual_track is not None:
        eff_receipt = propagate_receipt_dual_track_bounds(
            eff_receipt, dual_track_bounds=eff_dual_track,
        )

    if eff_eval is None:
        raise ModelingError("reporting_requires_step_evaluation")
    eff_eval = _validate_export_step(eff_case, eff_req, eff_eval)
    summarize = stack_runtime_policy(eff_eval.stack_id).speculation.summarize
    va_summary = (
        _compute_va_serving_rules_summary(eff_case, step_req=eff_req, cache_dtype=cache_dtype, summarize=summarize.value)
        if summarize.present else None
    )
    origin = finalize_evaluation(
        eff_case,
        request=eff_req,
        step_eval=eff_eval,
        engine_step_receipt=eff_receipt,
        dual_track_bounds=eff_dual_track,
        observations_path=observations_path,
        weight_quant=weight_quant,
        cache_dtype=cache_dtype,
        engram_host_offload=engram_host_offload,
        include_vision_tower=include_vision_tower,
        apply_preset_to_ignored=apply_preset_to_ignored,
        target_envelope_applied=bool(should_synthesize or eff_receipt is not None),
        rewrite_plan_sha256=plan_digest,
        rewrite_verification_passed=plan_verified,
        applied_edit_receipts=applied_receipts,
        reverted_to_native_baseline=reverted,
        allow_unbound_formula=allow_unbound_formula,
        top_k_radar=top_k_radar,
        primitive_table=None if primitive_table is False else primitive_table,
        handoff_tpot_ms=handoff_tpot_ms,
        deployment_total_dies=deployment_total_dies,
        pd_pool_summary=normalize_json_object(pd_pool_summary) if pd_pool_summary is not None else None,
        serve_script_supplied=serve_script_supplied,
        co_design_opportunities=co_opps,
        va_serving_rules_summary=va_summary,
        struct_by_occ={key: plain_json_object(normalize_json_object(row)) for key, row in struct_by_occ.items()},
        subgraph_by_occ={key: plain_json_object(normalize_json_object(row)) for key, row in subgraph_by_occ.items()},
        fold_archetypes=(not caller_supplied_eval and observations_path is None and not has_explicit_edits),
        five_level_ladder=five_level_report.ladder if isinstance(five_level_report, _ReportWithLadder) else None,
    )
    bundle = origin.bundle
    config: dict[str, _WireValue] = dict(bundle.effective_config)
    config.update(admission_payload(eff_eval.evaluated_origin))
    if tiered_ladder is not None:
        tiered_payload: dict[str, _WireValue] = dict(tiered_ladder.to_dict())
        config["tiered_optimization_ladder"] = tiered_payload
        config["tiered_baseline_origin_sha256"] = (
            comparison_baseline.evaluated_origin.receipt_sha256
            if _same_fixed_step(comparison_baseline, eff_eval) else ""
        )
        config["tiered_root_tight_resources"] = tight_resources
        assert coverage is not None
        coverage_payload: dict[str, _WireValue] = asdict(coverage)
        config["tiered_optimization_coverage"] = coverage_payload
        bundle = project_tiered_floor(bundle, tiered_payload, tight_resources=tight_resources)
    elif engine_step_receipt is not None:
        config["tiered_optimization_status"] = "tiered_evidence_unavailable"
    if not resolved_track.present:
        _, _, lowering = resolve_step_contracts(eff_case, eff_req)
        resolved_track = lowering.track_spec
    if resolved_track.present:
        report = config["feature_track_report"]
        if not isinstance(report, Mapping):
            raise ModelingError("invalid_feature_track_report")
        track_report = project_feature_track_report(report, resolved_track.value)
        config["feature_track_report"] = track_report
    replace_config: _ReplaceBundleConfig = replace
    return replace(origin, bundle=replace_config(bundle, effective_config=config))


class _OriginOptions(TypedDict, total=False):
    admission_mode: SimulationAdmissionMode | str | None
    request: StepRequest | None
    step_eval: StepEvaluation | None
    engine_step_receipt: EngineStepReceipt | None
    replay: ReplayOptions
    observations_path: str | Path | None
    weight_quant: str | None
    cache_dtype: str | None
    engram_host_offload: bool | None
    include_vision_tower: bool | None
    apply_preset_to_ignored: bool
    apply_target_envelope: bool | None
    target_synthesis: bool
    comparison_baseline: StepEvaluation | None
    target_max_trials: int
    rewrite_plan: _RewriteInput | None
    allow_unbound_formula: bool
    top_k_radar: int
    primitive_table: _PrimitiveOverride
    streams: tuple[StreamPlan, ...]
    handoff_tpot_ms: float | None
    deployment_total_dies: int | None
    pd_pool_summary: Mapping[str, _WireValue] | None
    serve_script_supplied: bool
    five_level_report: FiveLevelReport | None
    dual_track_bounds: DualTrackBoundSummary | None
    include_dual_track_bounds: bool
    t_obs_ns: int | None


def build_export_bundle(case: CaseInput | OriginReceipt | ExportBundle, **kwargs: Unpack[_OriginOptions]) -> ExportBundle:
    """Project a finalized origin, or finalize a caller-supplied evaluation."""
    _reject_diagnostic_input(case)
    if isinstance(case, (OriginReceipt, ExportBundle)):
        if kwargs:
            raise ModelingError("origin_receipt_projection_does_not_accept_evaluation_options")
        return _report_bundle(case)
    if kwargs.get("step_eval") is None and kwargs.get("engine_step_receipt") is None:
        raise ModelingError("export_bundle_requires_evaluated_receipt:call evaluate_origin first")
    return _report_bundle(evaluate_origin(case, **kwargs))


def _report_bundle(source: ExportBundle | OriginReceipt) -> ExportBundle:
    bundle = source if isinstance(source, ExportBundle) else project_bundle(source)
    return validate_export_bundle(bundle)


def export_msprof_trace(
    source: ExportBundle | OriginReceipt | TraceProjection,
    output_path: str | Path,
    *,
    include_pipe_lanes: bool = True,
    include_counters: bool = True,
    include_overlap: bool = True,
) -> TraceExportSummary:
    """Publish the sealed trace and its optional ledger as one generation."""
    projection = source if isinstance(source, TraceProjection) else prepare_msprof_trace(
        _report_bundle(source), include_pipe_lanes=include_pipe_lanes,
        include_counters=include_counters, include_overlap=include_overlap,
    )
    return _publish_msprof_trace(projection, output_path)


class _ScriptAudit(Protocol):
    def to_dict(self) -> Mapping[str, _WireValue]: ...


def export_comparison_xlsx(
    before_bundle: ExportBundle | OriginReceipt | XlsxProjection,
    output_path: str | Path,
    *,
    after_bundle: ExportBundle | OriginReceipt | None = None,
    comparison_request: ComparisonRequest | None = None,
    agent_brief_path: str | Path | None = None,
    script_audit: Mapping[str, _WireValue] | _ScriptAudit | None = None,
    comparison_plan: ComparisonPlan | None = None,
) -> XlsxExportSummary:
    """Publish a bilingual workbook and optional brief from sealed evaluation facts."""
    if isinstance(before_bundle, XlsxProjection):
        projection = before_bundle
    else:
        names = None
        if agent_brief_path is not None:
            names = {"comparison_xlsx": Path(output_path).name, "agent_brief_json": Path(agent_brief_path).name}
        projection = prepare_comparison_xlsx(
            _report_bundle(before_bundle), after_bundle=_report_bundle(after_bundle) if after_bundle is not None else None,
            comparison_request=comparison_request, artifact_names=names,
            script_audit=script_audit, comparison_plan=comparison_plan,
        )
    return _publish_comparison_xlsx(projection, output_path, agent_brief_path=agent_brief_path)


def _extract_sla_parallel(best: Mapping[str, _WireValue]) -> Mapping[str, _WireValue]:
    for key in ("decode_parallel", "parallel", "prefill_parallel"):
        cand = best.get(key)
        if isinstance(cand, Mapping) and cand:
            return cand
    return best if any(k in best for k in ("tp", "dp", "ep", "pp")) else {}


class _SolveAutoSla(Protocol):
    def __call__(
        self, model: str | Mapping[str, _WireValue], hardware: str, /, *,
        num_devices: int, topology_preset: str | None, prompt_tokens: int, output_tokens: int,
        ttft_sla_ms: float | None, tpot_sla_ms: float | None, deployment_mode: str,
        layers: int | None, allow_unconstrained_ttft: bool, admission_mode: SimulationAdmissionMode,
    ) -> Mapping[str, _WireValue]: ...


def _solve_auto_sla_arm(
    model_ref: str | Mapping[str, _WireValue],
    sku: str,
    *,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    num_devices: int | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> tuple[ParallelArmSpec | None, str]:
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment

    r_sku, topo_preset = resolve_hardware_alias(sku)
    prof = ascend_profiles().get(r_sku) or {}
    topology, device = prof.get("topology"), prof.get("device")
    default_nd = _wire_int_or(
        num_devices
        or (topology.get("ranks_per_node") if isinstance(topology, Mapping) else None)
        or (device.get("ranks_per_node") if isinstance(device, Mapping) else None),
        DEFAULT_TP,
    )
    solve_sla: _SolveAutoSla = solve_optimal_deployment
    solved = solve_sla(
        model_ref, r_sku,
        num_devices=max(1, default_nd),
        topology_preset=topo_preset,
        prompt_tokens=max(1, int(seq_len)),
        output_tokens=DEFAULT_OUTPUT_TOKENS_BUDGET,
        ttft_sla_ms=ttft_slo_ms,
        tpot_sla_ms=tpot_slo_ms,
        deployment_mode=deployment_mode,
        layers=layers,
        allow_unconstrained_ttft=(ttft_slo_ms is None), admission_mode=admission_mode,
    )
    best = (
        solved.get("best_configuration")
        or solved.get("best_colocated")
        or solved.get("best_pd")
        or solved.get("best")
        or solved.get("recommended")
        or (frontier[0] if (frontier := _wire_items(solved.get("pareto_frontier"))) else None)
    )
    if not isinstance(best, Mapping):
        return None, str(solved.get("limiting_constraint") or solved.get("status") or "auto_sla_infeasible")
    par = _extract_sla_parallel(best)
    if not par:
        return None, "auto_sla_missing_parallel_axes"
    dp = max(1, _wire_int_or(par.get("dp"), 1))
    tp = max(1, _wire_int_or(par.get("tp"), 1))
    ep = max(1, _wire_int_or(par.get("ep"), 1))
    pp = max(1, _wire_int_or(par.get("pp"), 1))
    dcp = max(1, _wire_int_or(par.get("dcp", par.get("cp")), 1))
    pcp = max(1, _wire_int_or(par.get("pcp"), 1))
    nd = max(dp * tp * pp * pcp, _wire_int_or(best.get("used_dies"), default_nd))
    return ParallelArmSpec.create(
        arm_id=f"auto_sla_dp{dp}_tp{tp}_ep{ep}_pp{pp}",
        dp=dp, tp=tp, ep=ep, pp=pp, dcp=dcp, pcp=pcp, num_devices=Slot.of(nd),
        deployment_mode=deployment_mode, auto_sla=False,
    ), "ok"


def enumerate_parallel_arms(
    model: ModelSpec,
    sku: str,
    requested_arms: Sequence[ParallelArmSpec | str] = (),
    *,
    model_ref: str | Mapping[str, _WireValue] | None = None,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    feature_track: str = "shipping",
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, str], ...]]:
    'Expand parallel arms (solving any ``auto_sla`` requests outside ``mindie_agent.sim.export``).'
    resolved_req: list[ParallelArmSpec | str] = []
    skipped_pre: list[dict[str, str]] = []
    for item in requested_arms:
        match item:
            case ParallelArmSpec(auto_sla=True):
                arm_id = item.arm_id
                arm_mode: str | None = item.deployment_mode
                num_devices = item.num_devices.value if item.num_devices.present else None
            case str() if item.strip().lower() == "auto_sla":
                arm_id, arm_mode, num_devices = "auto_sla", None, None
            case _:
                resolved_req.append(item)
                continue
        solved, reason = _solve_auto_sla_arm(
            model_ref if model_ref is not None else {key: plain_json_value(value) for key, value in model.to_dict().items()}, sku,
            deployment_mode=arm_mode or deployment_mode,
            ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms,
            seq_len=seq_len, layers=layers,
            num_devices=num_devices, admission_mode=admission_mode,
        )
        if solved is not None:
            resolved_req.append(solved)
        else:
            skipped_pre.append({"arm_id": arm_id, "reason": reason})
    if requested_arms and not resolved_req:
        return (), tuple(skipped_pre)
    arms, skipped = _enumerate_parallel_arms_pure(
        model, sku, resolved_req,
        deployment_mode=deployment_mode, feature_track=feature_track,
    )
    return arms, (*skipped_pre, *skipped)


def _is_case_record(value: _WireValue) -> TypeGuard[dict[str, _WireValue]]:
    return isinstance(value, dict)


def _case_record_at(record: Mapping[str, _WireValue], key: str) -> dict[str, _WireValue]:
    value = record[key]
    if not _is_case_record(value):
        raise ModelingError(f"matrix_case_record_required:{key}")
    return value


def _compose_cell_case(
    model_input: str | Path | Mapping[str, _WireValue],
    sku: str,
    *,
    arm: ParallelArmSpec,
    phase: PhaseKind,
    seq_len: int,
    concurrency: int,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    topology_preset_override: str | None = None,
) -> tuple[Case, StepRequest]:
    resolved_sku, alias_preset = resolve_hardware_alias(sku)
    topo_preset = topology_preset_override if topology_preset_override is not None else alias_preset
    eff_nd = arm.num_devices.value_or(arm.dp * arm.tp * arm.pp * arm.pcp)
    quant_arg: str | None = None
    va_rec: bool | None = True if spec.quant_policy == "auto_va" else None
    if spec.quant_policy not in {"", "checkpoint", "auto_va"}:
        quant_arg = spec.quant_policy
    prompt_tok = max(1, int(seq_len))
    q_tok = 1 + max(0, int(spec.mtp_proposal_tokens))
    out_tok = q_tok if phase == "decode" else DEFAULT_OUTPUT_TOKENS_BUDGET
    raw_case = compose_case(
        model=model_input, hardware=resolved_sku, topology_preset=topo_preset,
        dp=arm.dp, tp=arm.tp, ep=arm.ep, pp=arm.pp, dcp=arm.dcp, pcp=arm.pcp, sp=arm.sp,
        num_devices=eff_nd, layers=layers, quant=quant_arg, va_recommended=va_rec,
        prompt_tokens=prompt_tok, output_tokens=out_tok, concurrency=max(1, int(concurrency)),
        max_model_len=max(prompt_tok + out_tok + DEFAULT_CACHE_BLOCK_SIZE, DEFAULT_SEQ_MIN * 2),
        mtp_proposal_tokens=int(spec.mtp_proposal_tokens) if phase == "decode" else 0,
        mtp_acceptance_length=spec.mtp_acceptance_length.value if spec.mtp_acceptance_length.present else None,
        ttft_slo_ms=spec.ttft_slo_ms.value if spec.ttft_slo_ms.present else None, tpot_slo_ms=spec.tpot_slo_ms.value if spec.tpot_slo_ms.present else None,
        linear_sharding=arm.linear_sharding,
        graph_capture_mode=("full" if phase == "decode" else "none"),
        feature_track=feature_track, admission_mode=admission_mode,
        deployment_mode=arm.deployment_mode or spec.deployment_mode,
        _stack_phase=str(phase),
    )
    runtime = _case_record_at(raw_case, "runtime")
    if arm.sparse_kv_offload:
        runtime_fields = _case_record_at(runtime, "metadata")
        spine_fields = _case_record_at(runtime_fields, "single_spine")
        inputs = _case_record_at(spine_fields, "contract_inputs")
        _case_record_at(inputs, "requested_options")["sparse_kv_offload"] = True
    model_fields = _case_record_at(raw_case, "model")
    if _wire_int_or(model_fields.get("num_experts"), 0) > 0:
        rt_par = dict(_case_record_at(runtime, "parallel"))
        rt_par["expert_tp"] = int(arm.routed_expert_tp)
        runtime["parallel"] = rt_par
    parsed = parse_case(raw_case)
    if phase == "prefill":
        chunk = min(prompt_tok, DEFAULT_PREFILL_CHUNK_CAP)
        step_req = StepRequest(phase="prefill", tokens=chunk, context=max(0, prompt_tok - chunk),
                               sequences=max(1, int(concurrency)), scope="model", admission_mode=admission_mode)
    else:
        step_req = StepRequest(phase="decode", tokens=q_tok, context=prompt_tok, sequences=max(1, int(concurrency)),
                               scope="model", admission_mode=admission_mode)
    return parsed, step_req


def _matrix_capacity_batch(
    parsed: Case, step: StepRequest, *, phase: PhaseKind, seq_len: int, usable_host_ddr_bytes: int | None,
) -> int:
    """Resolve auto_max within the composed scheduler and resident memory domain."""
    runtime = parsed.runtime
    upper = min(runtime.max_num_seqs, runtime.max_num_batched_tokens // step.tokens)
    lo, hi = 0, upper + 1
    while lo + 1 < hi:
        check_active_deadline()
        batch = (lo + hi) // 2
        receipt, _ = evaluate_hbm_admissibility(
            parsed, phase=phase, seq_len=seq_len, concurrency=batch, usable_host_ddr_bytes=usable_host_ddr_bytes,
        )
        if receipt.admissible:
            lo = batch
        else:
            hi = batch
    return lo


class _MatrixGroups(Protocol):
    def __call__(
        self, axis: str, replica: int, stage: int, /, *,
        sharding: OpShardingContract, metadata: Mapping[str, _MatrixValue] | None,
    ) -> tuple[tuple[int, ...], ...]: ...


class _MatrixCaseTopology(Topology):
    def groups(
        self, axis: str, replica: int, stage: int, *,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        metadata: Mapping[str, _MatrixValue] | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        # Topology reads only scalar rank geometry from the wider projection record.
        groups: _MatrixGroups = partial(super().groups)
        return groups(axis, replica, stage, sharding=sharding, metadata=metadata)


def _evaluate_matrix_cell(
    *,
    model_ref: str | Path | Mapping[str, _WireValue],
    model_id: str,
    sku: str,
    topo_preset: str | None,
    nom_spec: HardwareNominalSpec,
    arm: ParallelArmSpec,
    arm_display_id: str,
    phase: PhaseKind,
    cliff: SeqCliffPoint,
    conc: int | Literal["auto_max"],
    stage: str,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    usable_host_ddr_bytes: int | None,
    admission_mode: SimulationAdmissionMode,
) -> tuple[
    HbmAdmissibilityReceipt,
    StepSummary,
    list[OperatorMatrixRow],
    dict[str, list[ReverseIndexEntry]],
    dict[str, CanonicalKernelKey],
    tuple[tuple[str, ...], tuple[tuple[str, str], ...]] | None,
]:
    cell_id = _short_digest((model_id, sku, topo_preset or "", phase, cliff.seq_len, conc, arm_display_id, stage), "c-")
    requested_concurrency = conc
    concurrency = 1 if requested_concurrency == "auto_max" else requested_concurrency
    parsed_case, step_req = _compose_cell_case(
        model_ref, sku, arm=arm, phase=phase, seq_len=cliff.seq_len,
        concurrency=concurrency, spec=spec, layers=layers, feature_track=feature_track,
        topology_preset_override=topo_preset, admission_mode=admission_mode,
    )
    if requested_concurrency == "auto_max":
        resolved = _matrix_capacity_batch(parsed_case, step_req, phase=phase, seq_len=cliff.seq_len,
                                          usable_host_ddr_bytes=usable_host_ddr_bytes)
        if resolved > 1:
            concurrency = resolved
            parsed_case, step_req = _compose_cell_case(
                model_ref, sku, arm=arm, phase=phase, seq_len=cliff.seq_len, concurrency=concurrency,
                spec=spec, layers=layers, feature_track=feature_track, topology_preset_override=topo_preset,
                admission_mode=admission_mode,
            )
    receipt, _ledger = evaluate_hbm_admissibility(
        parsed_case, phase=phase, seq_len=cliff.seq_len, concurrency=concurrency,
        cell_id=cell_id, usable_host_ddr_bytes=usable_host_ddr_bytes,
    )
    if not receipt.admissible:
        num_dies = max(1, int(arm.num_devices.value_or(arm.dp * arm.tp * arm.pp * arm.pcp)))
        infeasible_step = StepSummary(
            cell_id=cell_id, model_id=model_id, sku=sku, soc_arch=nom_spec.soc_arch,
            phase=phase, seq_len=cliff.seq_len, concurrency=concurrency, parallel_arm=arm_display_id,
            num_dies=num_dies, admissible=False, sim_step_us=Metric.not_applicable(), l_star_step_us=Metric.not_applicable(),
            active_weight_bytes=0, kv_read_bytes=0, new_kv_write_bytes=0,
            total_step_hbm_rw_bytes=0, total_step_cube_flops=0,
            model_mbu_pct=0.0, hbm_bus_util_pct=0.0, step_sim_mfu_pct=0.0,
        )
        return receipt, infeasible_step, [], {}, {}, None
    bundle = evaluate_origin(parsed_case, request=step_req, apply_target_envelope=(stage == "after")).bundle
    cell_rows, cell_rev, cell_keys, step_sum, dag = project_matrix_cell(
        bundle, parsed_case=parsed_case,
        topology=_MatrixCaseTopology(parsed_case.machine, parsed_case.runtime.parallel), step_req=step_req,
        cell_id=cell_id, model_id=model_id, sku=sku, nominal_spec=nom_spec,
        phase=phase, seq_len=cliff.seq_len, cliff_kind=cliff.cliff_kind,
        concurrency=concurrency, arm=arm, arm_display_id=arm_display_id, stage=stage,
    )
    if not bundle.kpi_receipt.present or bundle.kpi_receipt.value.model_mbu_pct.status != "present":
        raise ModelingError(f"matrix_model_traffic_receipt_required:{cell_id}")
    kpis = bundle.kpi_receipt.value
    step_sum = replace(
        step_sum, active_weight_bytes=kpis.active_weight_bytes.value, kv_read_bytes=kpis.kv_read_bytes.value,
        new_kv_write_bytes=kpis.kv_write_bytes.value, model_mbu_pct=kpis.model_mbu_pct.value,
        model_traffic_ranks=kpis.model_traffic_ranks,
        model_hbm_peak_bytes_per_s=kpis.model_hbm_peak_bytes_per_s,
    )
    return receipt, step_sum, cell_rows, cell_rev, cell_keys, dag


def _evaluate_arm_grid(
    *,
    model_ref: str | Path | Mapping[str, _WireValue],
    model_spec: ModelSpec,
    model_id: str,
    r_sku: str,
    topo_preset: str | None,
    nom_spec: HardwareNominalSpec,
    device: Device,
    arm: ParallelArmSpec,
    arm_disp: str,
    spec: MatrixSpec,
    layers: int | None,
    feature_track: str,
    include_abi_rejection: bool,
    usable_host_ddr_bytes: int | None,
    admission_mode: SimulationAdmissionMode,
    cell_dispositions: list[MatrixCellDisposition],
    all_cliffs: list[SeqCliffPoint],
    all_receipts: list[HbmAdmissibilityReceipt],
    all_rows: list[OperatorMatrixRow],
    all_steps: list[StepSummary],
    rev_index: dict[str, list[ReverseIndexEntry]],
    canonical_keys: dict[str, CanonicalKernelKey],
    step_dags: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]],
) -> None:
    abi_div = _resolve_local_kv_abi_divisor(model_spec, arm)
    for conc in spec.concurrencies:
        cliffs = derive_physical_seq_cliffs(
            model_spec, device, arm,
            seq_min=spec.seq_min, seq_max=spec.seq_max, anchor_ladder=spec.anchor_ladder,
            concurrency=1 if conc == "auto_max" else conc, cliff_budget_per_arm=spec.cliff_budget_per_arm,
            auto_physical_cliffs=spec.auto_physical_cliffs,
            sparse_topk_buffer_size=(DEFAULT_HISPARSE_TOPK_BUFFER if arm.sparse_kv_offload else None),
            local_kv_abi_divisor=abi_div, include_abi_rejection=include_abi_rejection,
        )
        all_cliffs.extend(cliffs)
        exec_cliffs = [c for c in cliffs if c.split != "abi_rejection"]
        cells = [(phase, cliff, stage) for phase in spec.phases for cliff in exec_cliffs for stage in spec.stages]
        for phase, cliff, stage in cells:
            receipt, step_sum, cell_rows, cell_rev, cell_keys, dag = _evaluate_matrix_cell(
                model_ref=model_ref, model_id=model_id, sku=r_sku,
                topo_preset=topo_preset, nom_spec=nom_spec,
                arm=arm, arm_display_id=arm_disp, phase=phase, cliff=cliff,
                conc=conc, stage=stage, spec=spec, layers=layers,
                feature_track=feature_track, usable_host_ddr_bytes=usable_host_ddr_bytes, admission_mode=admission_mode,
            )
            cell_dispositions.append(MatrixCellDisposition(
                receipt.cell_id, model_id, r_sku, phase, cliff.seq_len, conc, arm_disp, stage,
                "admitted" if receipt.admissible else "capacity_rejected", receipt.reason,
                Slot.of(step_sum.concurrency) if receipt.admissible else EMPTY_SLOT,
            ))
            all_receipts.append(receipt)
            all_steps.append(step_sum)
            all_rows.extend(cell_rows)
            canonical_keys.update(cell_keys)
            if dag is not None:
                step_dags[step_sum.cell_id] = dag
            for cid, entries in cell_rev.items():
                rev_index[cid].extend(entries)


def load_campaign_manifest(campaign: CampaignManifest | Mapping[str, BenchJson] | str | Path) -> CampaignManifest:
    """Load and cryptographically verify a ``mindie-bench-campaign/1`` manifest."""
    if isinstance(campaign, CampaignManifest):
        campaign = campaign.to_dict(include_seal=True)
    if isinstance(campaign, (str, Path)):
        p = Path(campaign)
        try:
            raw_bytes = p.read_bytes()
        except TimeoutError:
            raise
        except OSError as exc:
            raise ModelingError(f"campaign_read_failed:{p.name}:{exc}") from exc
        if len(raw_bytes) > MAX_CAMPAIGN_JSON_BYTES:
            raise ModelingError(f"campaign_json_too_large:{p.name}")
        raw_map: dict[str, BenchJson] = json.loads(raw_bytes.decode("utf-8"))
        return verify_campaign_integrity(raw_map, base_dir=p.parent, verify_case_raw_sha256=True)
    return verify_campaign_integrity(campaign, verify_case_raw_sha256=True)


def _match_campaign_plan(
    manifest: OperatorMatrixManifest,
    camp_manifest: CampaignManifest,
) -> BenchPlanV2:
    sku = camp_manifest.version_fingerprint.sku
    for include_fab in (False, True):
        plans = _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fab)
        sku_plan = plans.get(sku)
        if sku_plan is not None and camp_manifest.plan_sha256 == sku_plan.plan_sha256:
            return sku_plan
    raise ModelingError(
        f"campaign_plan_mismatch:sku={sku}:plan_sha256={camp_manifest.plan_sha256}"
    )


def _sku_scoped_manifest(manifest: OperatorMatrixManifest, sku: str) -> OperatorMatrixManifest:
    if len(manifest.nominal_specs) <= 1 and all(r.sku == sku for r in manifest.rows):
        return manifest
    sku_rows = tuple(r for r in manifest.rows if r.sku == sku)
    sku_steps = tuple(s for s in manifest.step_summaries if s.sku == sku)
    sku_cids = {r.bench_case_id for r in sku_rows}
    sku_rev = {
        cid: tuple(e for e in entries if e.sku == sku)
        for cid, entries in manifest.reverse_index.items()
        if any(e.sku == sku for e in entries)
    }
    sku_keys = {
        cid: ck for cid, ck in manifest.canonical_keys.items()
        if cid in sku_cids or cid in sku_rev
    }
    sku_nom = {sku: manifest.nominal_specs[sku]} if sku in manifest.nominal_specs else manifest.nominal_specs
    return replace(
        manifest,
        nominal_specs=sku_nom,
        rows=sku_rows,
        step_summaries=sku_steps,
        reverse_index=sku_rev,
        canonical_keys=sku_keys,
    )


def enrich_manifest_with_campaign(
    manifest: OperatorMatrixManifest,
    campaign: CampaignManifest | Mapping[str, BenchJson] | str | Path,
) -> tuple[OperatorMatrixManifest, CampaignManifest]:
    """Verify and attach a ``mindie-bench-campaign/1`` manifest onto a pre-built ``OperatorMatrixManifest``."""
    camp_manifest = load_campaign_manifest(campaign)
    if manifest.campaign_id.present and manifest.campaign_id.value == camp_manifest.campaign_id:
        return manifest, camp_manifest
    sku_plan = _match_campaign_plan(manifest, camp_manifest)
    sku_matrix = _sku_scoped_manifest(manifest, camp_manifest.version_fingerprint.sku)
    verify_training_manifest_independence(camp_manifest)
    verify_plan_and_occurrence_conservation(camp_manifest, sku_plan, matrix=sku_matrix)
    measured = {case.case_id: case for case in camp_manifest.cases if case.status == "ok" and case.qualified}
    rows = []
    for row in manifest.rows:
        observation = measured.get(row.bench_case_id) if row.sku == sku_plan.sku else None
        ape, _ = error_percent(row.per_call_stage0_us, observation.p50_us) if observation else (None, None)
        rows.append(replace(
            row,
            measured_us=Metric.present(observation.p50_us) if observation else Metric.unobserved(),
            measured_p99_us=Metric.present(observation.p99_us) if observation else Metric.unobserved(),
            ape_pct=Metric.present(ape) if ape is not None else Metric.unobserved(),
            env_fingerprint_id=Slot.of(camp_manifest.env_fingerprint_id) if observation else EMPTY_SLOT,
            capture_uri=Slot.of(observation.capture_uri) if observation else EMPTY_SLOT,
        ))
    return replace(manifest, rows=tuple(rows), campaign_id=Slot.of(camp_manifest.campaign_id),
                   env_fingerprint_id=Slot.of(camp_manifest.env_fingerprint_id)), camp_manifest


def build_operator_matrix(
    spec: MatrixSpec,
    *,
    campaign: CampaignManifest | Mapping[str, BenchJson] | str | Path | None = None,
    layers: int | None = None,
    feature_track: str = "shipping",
    include_abi_rejection: bool = False,
    usable_host_ddr_bytes: int | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> OperatorMatrixManifest:
    """[Cohesive-Pipeline] Evaluate a multi-model operator matrix via ``PredictionSpine`` and pure export view."""
    profiles = ascend_profiles()
    nominal_specs: dict[str, HardwareNominalSpec] = {}
    devices_by_sku: dict[str, Device] = {}
    sku_targets: list[tuple[str, str, str | None]] = []
    seen_targets: set[tuple[str, str | None]] = set()
    presets_per_sku: dict[str, set[str | None]] = defaultdict(set)
    for raw_sku in spec.skus:
        r_sku, preset = resolve_hardware_alias(raw_sku)
        if r_sku not in profiles:
            raise ModelingError(f"matrix_unknown_sku:{raw_sku}")
        if (r_sku, preset) not in seen_targets:
            seen_targets.add((r_sku, preset))
            sku_targets.append((raw_sku, r_sku, preset))
            presets_per_sku[r_sku].add(preset)
        if r_sku not in nominal_specs:
            nominal_specs[r_sku] = HardwareNominalSpec.from_ascend_profile(r_sku, profiles[r_sku])
            _m, dev = _hardware_machine_direct(r_sku)
            devices_by_sku[r_sku] = dev

    cell_dispositions: list[MatrixCellDisposition] = []
    all_cliffs: list[SeqCliffPoint] = []
    all_receipts: list[HbmAdmissibilityReceipt] = []
    all_rows: list[OperatorMatrixRow] = []
    all_steps: list[StepSummary] = []
    rev_index: dict[str, list[ReverseIndexEntry]] = defaultdict(list)
    canonical_keys: dict[str, CanonicalKernelKey] = {}
    step_dags: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = {}

    for model_ref in spec.models:
        model_spec = resolve_model_spec_public(model_ref)
        model_id = _resolve_model_label(model_ref, model_spec)
        for raw_sku, r_sku, topo_preset in sku_targets:
            arms, skipped_arms = enumerate_parallel_arms(
                model_spec, raw_sku, spec.parallel_arms,
                model_ref=model_ref, deployment_mode=spec.deployment_mode,
                ttft_slo_ms=spec.ttft_slo_ms.value if spec.ttft_slo_ms.present else None, tpot_slo_ms=spec.tpot_slo_ms.value if spec.tpot_slo_ms.present else None,
                seq_len=spec.seq_min, layers=layers, feature_track=feature_track, admission_mode=admission_mode,
            )
            if spec.parallel_arms and not arms:
                raise ModelingError(f"no_feasible_parallel_arms:{model_id}:{raw_sku}:{skipped_arms}")
            disambig_preset = topo_preset if (topo_preset and len(presets_per_sku[r_sku]) > 1) else None
            for arm in arms:
                arm_disp = f"{arm.arm_id}@{disambig_preset}" if disambig_preset else arm.arm_id
                _evaluate_arm_grid(
                    model_ref=model_ref, model_spec=model_spec, model_id=model_id,
                    r_sku=r_sku, topo_preset=topo_preset, nom_spec=nominal_specs[r_sku],
                    device=devices_by_sku[r_sku], arm=arm, arm_disp=arm_disp, spec=spec,
                    layers=layers, feature_track=feature_track,
                    include_abi_rejection=include_abi_rejection,
                    usable_host_ddr_bytes=usable_host_ddr_bytes, admission_mode=admission_mode,
                    cell_dispositions=cell_dispositions, all_cliffs=all_cliffs, all_receipts=all_receipts,
                    all_rows=all_rows, all_steps=all_steps,
                    rev_index=rev_index, canonical_keys=canonical_keys, step_dags=step_dags,
                )

    manifest = finalize_operator_matrix_manifest(
        spec=spec, nominal_specs=nominal_specs, cliffs=all_cliffs, hbm_receipts=all_receipts,
        rows=all_rows, step_summaries=all_steps, reverse_index=rev_index,
        canonical_keys=canonical_keys, step_dags=step_dags, cell_dispositions=cell_dispositions,
    )
    return enrich_manifest_with_campaign(manifest, campaign)[0] if campaign is not None else manifest


def build_bench_plans_by_sku(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    include_fabric: bool = True,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> dict[str, BenchPlanV2]:
    """Compile per-SKU ``mindie-bench-plan/2`` plans backed by ``build_operator_matrix``."""
    manifest = (
        spec_or_manifest if isinstance(spec_or_manifest, OperatorMatrixManifest)
        else build_operator_matrix(spec_or_manifest, layers=layers, feature_track=feature_track)
    )
    return _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fabric)


def build_bench_plan(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    sku: str | None = None,
    include_fabric: bool = True,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> BenchPlanV2:
    """Compile one ``mindie-bench-plan/2`` plan backed by ``build_operator_matrix``."""
    manifest = (
        spec_or_manifest if isinstance(spec_or_manifest, OperatorMatrixManifest)
        else build_operator_matrix(spec_or_manifest, layers=layers, feature_track=feature_track)
    )
    return _build_bench_plan_pure(
        manifest, sku=sku, include_fabric=include_fabric,
    )


def _balanced_alltoallv_matrix(payload_bytes: int, participants: int) -> tuple[tuple[int, ...], ...]:
    base, rem = divmod(payload_bytes, participants)
    return tuple(
        tuple(base + (1 if ((col - row) % participants) < rem else 0) for col in range(participants))
        for row in range(participants)
    )


_FABRIC_MODEL = ModelSpec(
    name="fabric-probe", layers=0, hidden_size=1, num_heads=1,
    head_dim=1, intermediate_size=1, vocab_size=1,
    activation_dtype="fp32", weight_dtype="fp32", kv_dtype="fp32", compute_dtype="fp32",
)
_FABRIC_QUANT = ResolvedCheckpointQuant(
    _FABRIC_MODEL.name, EMPTY_SLOT, (),
    CacheDtypeBinding(DTypeCode.FP32, EMPTY_SLOT, EMPTY_SLOT, DTypeCode.FP32, DTypeCode.FP32, False, "ND", "none"),
)


def _fabric_replay_case(machine: Hardware, participants: int) -> Case:
    return Case(
        machine, _FABRIC_MODEL, WorkloadSpec._pure_model_sentinel(),
        Software(parallel=ParallelSpec(dp=participants), graph_capture_mode="none"),
    )


def build_fabric_operator_curve_rows(
    nominal_specs: Mapping[str, HardwareNominalSpec],
    *,
    measured_by_case_id: Mapping[str, tuple[float, float]] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> list[FabricOperatorCurvePoint]:
    """Price each fabric invocation on the Hub's typed collective clock."""
    meas_map = measured_by_case_id if measured_by_case_id is not None else {}
    points: list[FabricOperatorCurvePoint] = []
    registry = DefaultLeafFamilyRegistry()

    def lower(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LoweredLeafProgram:
        op.validate_executable_abi()
        return lower_leaf_program(registry.lookup(op).kernel.build_program(op, hw), hw)

    for sku, nom_spec in sorted(nominal_specs.items()):
        machine, _die = _hardware_machine_direct(sku)
        hardware = resolve_hardware_env(machine)
        if hardware.dispatch_envelope.present:
            # The probe includes eager submission. Equal launch terms disable
            # the eager-versus-replay framework proxy for this boundary.
            envelope = hardware.dispatch_envelope.value
            hardware = replace(hardware, primitive_binding=replace(
                hardware.primitive_binding, dispatch_envelope=Slot.of(replace(
                    envelope, npugraph_issue_ms=envelope.host_submit_ms,
                )),
            ))
        if not hardware.fabric.present:
            raise ModelingError(f"fabric_curve_hardware_fabric_missing:{sku}")
        fabric = hardware.fabric.value
        raw_cases = build_fabric_cases(build_hardware_view(sku))
        replay_cases: dict[int, Case] = {}
        v2_cases = _fabric_v2_cases_for_sku(sku, nom_spec.soc_arch)
        for fab, v2_case in zip(raw_cases, v2_cases, strict=True):
            op_type = str(fab["recipe"])
            if op_type not in _FABRIC_PROTOCOL_COLLECTIVES:
                raise ModelingError(f"unknown_fabric_collective:{op_type}")
            coll_name = _FABRIC_PROTOCOL_COLLECTIVES[op_type]
            route = str(fab["route"])
            group_ranks = tuple(
                wire_integer(project_json(rank), "invalid_fabric_group_rank")
                for rank in _wire_items(fab["group_ranks"])
            )
            participants = len(group_ranks)
            payload_b = wire_integer(project_json(fab["fabric_bytes"]), "invalid_fabric_payload_bytes")
            dtype = "fp32"
            if coll_name == "allgather":
                # HCCL takes a local shard. The shape-free Hub spec carries
                # the full buffer and resolves that same shard from it.
                api_bytes = float(payload_b) / participants
                if api_bytes % dtype_bytes(dtype):
                    raise ModelingError(f"fabric_curve_allgather_shards_misaligned:{v2_case.case_id}")
            matrix: tuple[tuple[int, ...], ...] = ()
            splits: tuple[int, ...] = ()
            if coll_name == "alltoallv":
                matrix = _balanced_alltoallv_matrix(payload_b, participants)
                splits = (payload_b,) * participants
            channel = FABRIC_ROUTE_LINK_TIERS[route]
            tier_res = fabric.tier(channel)
            if not tier_res.found:
                raise ModelingError(f"fabric_curve_tier_missing:{sku}:{channel}")
            tier = tier_res.value
            peak_gbps = tier.aggregate_physical_peak_gbps(participants)
            group = HcclCommGroup(
                v2_case.case_id, group_ranks, "RoCE" if route == "inter_node_roce" else "HCCS",
                fabric_tier=tier.tier, link_semantics=tier.semantics,
                effective_rank_peak_gbps=peak_gbps,
            )
            spec = CollectiveKernelSpec(
                collective=coll_name, payload_bytes=payload_b, dtype=parse_dtype_code(dtype),
                payload_matrix_bytes=tuple(tuple(map(float, row)) for row in matrix),
                send_counts=splits, recv_counts=splits,
            )
            symbol = str(v2_case.canonical_key.upstream_abi)
            abi = ResolvedAbiCapability(
                coll_name, symbol.replace("hccl", "Hccl", 1), True, EMPTY_SLOT,
                "hccl", "caller", EMPTY_SLOT,
            )
            kernels = tuple(PhysicalKernelOp(
                (rank, 0, rank, "fab0"), ("fab0",), "collectives", abi, (), (), spec,
                0, Slot.of(group), 0, "eager", (), (),
                capture_eligibility=Slot.of(CaptureEligibility(False, "eager", "device_kernel")),
            ) for rank in group_ranks)
            if participants not in replay_cases:
                replay_cases[participants] = _fabric_replay_case(machine, participants)
            context = PhysicalReplayContext(
                "decode", 1, 0, 0, ParallelTopology(1, participants, 1, 1, False),
                SpeculativeContract("none", 0, 1), _FABRIC_QUANT,
                tuple((rank, "fab0") for rank in group_ranks),
            )
            plan = PhysicalKernelPlan(
                canonical_sha256((group, spec)), hardware, "eager", "",
                tuple((rank, (op,)) for rank, op in zip(group_ranks, kernels, strict=True)), (), (),
                replay_context=Slot.of(context),
            )
            replay_graph = LogicalModelGraph(
                replay_cases[participants].model.name, _FABRIC_QUANT, context.parallel, context.logical_phase,
                context.role, context.batch_size, context.prompt_tokens, context.context_tokens, context.speculative, (),
            )
            plan = replace(plan, logical_graph_sha256=logical_boundary_sha256(
                replay_graph.graph_payload_sha256, context.logical_op_ids,
            ))
            sealed_execution = seal_execution(plan, replay_graph, replay_cases[participants], {}, scope="subgraph")
            scope = CertificationScope(
                encode_json(project_json(context.parallel)), "decode", "eager",
                tuple(sorted((coll_name, route, f"payload_bytes={payload_b}"))), 1,
                (participants, participants), (0, 0), (1, 1),
            )
            key = FiveTupleKey(_FABRIC_MODEL.name, plan.logical_graph_sha256, "fp32", hardware.canonical_sku,
                               plan.stack_id, scope)
            decision = evaluate_five_tuple_admission(key, admission_mode=admission_mode, ledger=load_five_tuple_ledger())
            plan = replace(plan, execution_envelope=Slot.of(replace(
                sealed_execution, admission_mode=decision.admission_mode, provenance_tier=decision.provenance_tier,
                five_tuple_key=Slot.of(key), scope_sha256=decision.scope_sha256, ledger_sha256=decision.ledger_sha256,
            )))
            receipt = evaluate_plan(plan, "subgraph", registry=registry, lower=lower)
            pred_us = receipt.summary.step_span_us
            l_star_us = max(kernel.l_star_us for kernel in receipt.kernels)
            algo_wire_f = sum(kernel.link_bytes for kernel in receipt.kernels) / participants
            dur_s = pred_us / US_PER_SECOND
            peak_b_s = peak_gbps * BYTES_PER_GB
            achieved_bw = algo_wire_f / (dur_s * BYTES_PER_GB)
            comm_bu = algo_wire_f / (dur_s * peak_b_s) * PCT_SCALE
            overhead_us = pred_us - l_star_us
            bound = "Latency Bound" if overhead_us > l_star_us else "Communication Bound"
            meas_pair = meas_map.get(v2_case.case_id)
            points.append(FabricOperatorCurvePoint(
                case_id=v2_case.case_id,
                op_type=op_type,
                kernel_name=str(v2_case.canonical_key.upstream_abi),
                sku=sku,
                soc_arch=nom_spec.soc_arch,
                route=route,
                participants=participants,
                payload_bytes=payload_b,
                algo_wire_bytes=round(algo_wire_f),
                nominal_theo_us=round(l_star_us, ROUND_US_DIGITS),
                predicted_us=round(pred_us, ROUND_US_DIGITS),
                measured_p50_us=(Metric.present(round(float(meas_pair[0]), ROUND_US_DIGITS))) if meas_pair is not None else (Metric.unobserved()),
                measured_p99_us=(Metric.present(round(float(meas_pair[1]), ROUND_US_DIGITS))) if meas_pair is not None else (Metric.unobserved()),
                bound_type=bound,
                achieved_bw_gb_s=round(achieved_bw, ROUND_PCT_DIGITS),
                comm_bw_util_pct=round(comm_bu, ROUND_PCT_DIGITS),
            ))
    return points


def prepare_operator_matrix_export(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest,
    *,
    campaign: CampaignManifest | Mapping[str, BenchJson] | str | Path | None = None,
    plan_only: bool = False,
    compat_v1: bool = False,
    emit_bench_plan: bool = False,
    include_fabric: bool = True,
    layers: int | None = None,
    feature_track: str = "shipping",
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> MatrixExportProjection:
    """Prepare matrix tables and optional acquisition plans before entering the writer."""
    if compat_v1:
        raise ModelingError("matrix_export_requires_v2:use_render_subgraph_plan_v1_compat_for_conversion")
    verified_campaign = None
    if isinstance(spec_or_manifest, OperatorMatrixManifest):
        manifest = spec_or_manifest
        if campaign is not None:
            manifest, verified_campaign = enrich_manifest_with_campaign(manifest, campaign)
    else:
        manifest = build_operator_matrix(
            spec_or_manifest, campaign=campaign, layers=layers, feature_track=feature_track, admission_mode=admission_mode,
        )
    measured = {
        case.case_id: (case.p50_us, case.p99_us)
        for case in verified_campaign.cases if case.status == "ok" and case.qualified
    } if verified_campaign is not None else None
    fabric_points = (
        build_fabric_operator_curve_rows(manifest.nominal_specs, measured_by_case_id=measured, admission_mode=admission_mode)
        if include_fabric and not plan_only else ()
    )
    plans = _build_bench_plans_by_sku_pure(manifest, include_fabric=include_fabric) if plan_only or emit_bench_plan else {}
    return prepare_operator_matrix(
        manifest, plan_only=plan_only, fabric_points=fabric_points,
        plans=tuple(
            (f"{sku}.bench_plan_v2.json", prepare_blind_plan(plan, manifest))
            for sku, plan in sorted(plans.items())
        ),

    )


def export_operator_matrix(
    spec_or_manifest: MatrixSpec | OperatorMatrixManifest | MatrixExportProjection,
    out_dir: str | Path,
    *,
    campaign: CampaignManifest | Mapping[str, BenchJson] | str | Path | None = None,
    plan_only: bool = False,
    compat_v1: bool = False,
    emit_bench_plan_dir: str | Path | None = None,
    include_fabric: bool = True,
    tar_gz: bool = False,
    layers: int | None = None,
    feature_track: str = "shipping",
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> MatrixExportReceipt:
    """Evaluate a matrix specification or write a prepared matrix projection."""
    projection = (
        spec_or_manifest if isinstance(spec_or_manifest, MatrixExportProjection)
        else prepare_operator_matrix_export(
            spec_or_manifest, campaign=campaign, plan_only=plan_only, compat_v1=compat_v1,
            emit_bench_plan=emit_bench_plan_dir is not None, include_fabric=include_fabric,
            layers=layers, feature_track=feature_track, admission_mode=admission_mode,
        )
    )
    return _export_operator_matrix_pure(
        projection, out_dir, emit_bench_plan_dir=emit_bench_plan_dir, tar_gz=tar_gz,
    )


__all__ = (
    "build_bench_plan",
    "build_bench_plans_by_sku",
    "build_dual_track_bounds_payload",
    "build_export_bundle",
    "build_fabric_operator_curve_rows",
    "build_operator_matrix",
    "enumerate_parallel_arms",
    "export_comparison_xlsx",
    "export_msprof_trace",
    "export_operator_matrix",
    "resolve_dual_track_bounds",
    "TamperedSurfaceProjectionError",
    "project_surface_metrics",
    "verify_surface_projection",
)


_SealedWinner = OriginReceipt | ExportBundle | tuple[EvaluatedOriginReceipt, PhysicalKernelPlan]


def _step_scope(scope: ReceiptScope) -> Literal["model", "body"]:
    if scope == "subgraph":
        raise ModelingError("solution_export_subgraph_scope_requires_step_request")
    return scope


def _project_sealed_winner(
    receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, request: StepRequest | None,
    *, case: Case | None = None,
) -> ExportBundle:
    _validate_plan_admission(plan)
    _validate_receipt_plan(receipt, plan, receipt.scope)
    context = plan.replay_context.value
    if request is None:
        if context.logical_phase == "mixed":
            raise ModelingError("solution_export_mixed_phase_requires_step_request")
        phase = "denoise_step" if context.logical_phase == "denoise" else context.logical_phase
        sequences = tuple(sum(not view.padding for view in views) for _, views in plan.requests_by_replica)
        request = StepRequest(
            phase, context.prompt_tokens, context.context_tokens,
            sequences[0] if len(sequences) == 1 else sequences, _step_scope(receipt.scope),
            admission_mode=receipt.admission_mode,
        )
    if case is None:
        case = case_for_sealed_plan(context.checkpoint_quant.model_id, plan)
    _validate_case_plan(case, request, plan)
    table = CanonicalOriginSpine._replay_primitive_table(plan)
    step_eval = project_origin_step(
        case, request, None, plan, receipt, rewritten=plan, primitive_table=table.value if table.present else None,
    )
    return _report_bundle(finalize_evaluation(case, step_eval=step_eval))


_SealedSolutionValue: TypeAlias = _WireValue | StepRequest | ServingPlanReceipt | _SealedWinner


def _sealed_solution_bundle(solution: Mapping[str, _SealedSolutionValue] | _SealedWinner) -> ExportBundle:
    """Project the solver's export_bundle attachment and verify any serving-plan lineage."""
    source: _SealedSolutionValue = solution if not isinstance(solution, Mapping) else None
    serving_plan = None
    request = None
    case = None
    if isinstance(solution, Mapping):
        serving_plan = solution.get("serving_plan")
        source = solution.get("export_bundle", serving_plan)
        request = solution.get("step_request")
        case = solution.get("export_case")
    if isinstance(source, (OriginReceipt, ExportBundle)):
        bundle = _report_bundle(source)
    elif (isinstance(source, tuple) and len(source) == 2
          and isinstance(source[0], EvaluatedOriginReceipt) and isinstance(source[1], PhysicalKernelPlan)):
        if request is not None and not isinstance(request, StepRequest):
            raise ModelingError("solution_export_invalid_step_request")
        parsed = parse_case(wire_mapping(project_json(case), "solution_export_invalid_case")) if case is not None else None
        bundle = _project_sealed_winner(*source, request, case=parsed)
    else:
        raise ModelingError("solution_export_requires_sealed_winner_bundle")
    if isinstance(serving_plan, (ServingPlanReceipt, Mapping)):
        bundle = _attach_serving_plan(bundle, serving_plan)
    return bundle


def _attach_serving_plan(
    bundle: ExportBundle, plan: ServingPlanReceipt | Mapping[str, _WireValue],
    *, receipts: tuple[EvaluatedOriginReceipt, ...] = (),
) -> ExportBundle:
    receipts = receipts or surface_evidence(bundle)
    detail = bundle.representative_detail_ref
    winner: _WireValue
    deployment: _WireValue
    workload: _WireValue
    if isinstance(plan, ServingPlanReceipt):
        winner = plan.winner_origin_sha256
        detail_matches = detail.present and plan.representative_detail_ref == detail.value
        kpis = wire_mapping(project_json(plan.kpi_receipt), "solution_export_kpi_receipt_invalid")
        deployment, workload = plan.resolved_deployment_sha256, plan.workload_binding_sha256
    else:
        winner = plan.get("winner_origin_sha256")
        detail_matches = detail.present and json_payload(plan.get("representative_detail_ref")) == json_payload(detail)
        kpis = wire_mapping(project_json(plan.get("kpi_receipt")), "solution_export_kpi_receipt_invalid")
        deployment, workload = plan.get("resolved_deployment_sha256"), plan.get("workload_binding_sha256")
    if winner != bundle.origin_receipt_sha256:
        raise TamperedSurfaceProjectionError("solution_export_origin_mismatch")
    verify_surface_projection(receipts, plan if isinstance(plan, ServingPlanReceipt) else wire_mapping(
        project_json(plan), "solution_export_serving_plan_invalid",
    ), delivery_bundle=bundle)
    if not detail_matches:
        raise TamperedSurfaceProjectionError("solution_export_representative_detail_mismatch")
    if deployment != bundle.resolved_deployment_sha256 or workload != bundle.workload_binding_sha256:
        raise TamperedSurfaceProjectionError("solution_export_binding_mismatch")
    verify_surface_projection(receipts, bundle)
    if not isinstance(bundle, ServingExportBundle) or bundle.delivery is None or not bundle.kpi_receipt.present:
        raise ModelingError("solution_export_delivery_evidence_required")
    delivery = bundle.delivery
    scalar_claims = ("serving_output_tps_per_die", "input_tps", "passing_output_tps_per_allocated_die", "serving_window_ns")
    expected = wire_mapping(project_json(bundle.kpi_receipt.value), "solution_export_kpi_receipt_invalid")
    trusted = {
        **expected,
        "serving_output_tps_per_die": project_json(delivery.serving_output_tps_per_die),
        "input_tps": project_json(delivery.input_tps),
        "passing_output_tps_per_allocated_die": project_json(delivery.passing_output_tps_per_allocated_die),
        "serving_window_ns": delivery.service_window_ns,
    }
    for key, actual in kpis.items():
        if key in scalar_claims and is_wire_null(actual):
            continue
        if key in trusted and actual != trusted[key]:
            raise TamperedSurfaceProjectionError(f"surface_projection_mismatch:{key}")
    return bundle


def _export_solution_artifacts(
    *,
    model: str | Mapping[str, _WireValue],
    hardware: str | Mapping[str, _WireValue],
    runtime_stack: str | Mapping[str, _WireValue],
    wf_kw: Mapping[str, _WireValue],
    before_solved: Mapping[str, _SealedSolutionValue],
    after_solved: Mapping[str, _SealedSolutionValue] | None,
    prompt_tokens: int,
    output_tokens: int,
    scope: str,
    xlsx_path: str | Path | None,
    trace_path: str | Path | None,
    compare_track: str,
    target_track: str,
    mode: str,
    rewrite_plan: _RewriteInput | None = None,
) -> dict[str, _WireValue]:
    """Lazily emit ``--xlsx`` / ``--trace`` with explicit role-tagged Before/After polarity."""
    del model, hardware, runtime_stack, wf_kw, prompt_tokens, output_tokens
    has_target_after = after_solved is not None
    before_bundle = _sealed_solution_bundle(before_solved)
    after_bundle = before_bundle
    if after_solved is not None:
        after_bundle = _sealed_solution_bundle(after_solved)
    out: dict[str, _WireValue] = {
        "mode": mode, "compare_track": compare_track, "target_track": target_track,
        "phase": after_bundle.phase,
    }
    pd_summary = after_bundle.pd_pool_summary
    if pd_summary.present and pd_summary.value:
        out["pd_pool_summary"] = dict(pd_summary.value)
    if xlsx_path is not None:
        check_active_deadline()
        if has_target_after:
            cmp_req = ComparisonRequest(
                before_case_digest=before_bundle.case_digest,
                after_case_digest=after_bundle.case_digest,
                comparison_policy=(
                    "signed_comparison" if rewrite_plan is not None else "monotonic_optimization"
                ),
                require_model_scope=(scope == "model"),
            )
            receipt = export_comparison_xlsx(
                before_bundle, xlsx_path, after_bundle=after_bundle, comparison_request=cmp_req,
            )
        else:
            receipt = export_comparison_xlsx(after_bundle, xlsx_path)
        out["xlsx"] = receipt.to_dict()
    if trace_path is not None:
        check_active_deadline()
        trace_receipt = export_msprof_trace(after_bundle, trace_path)
        out["trace"] = trace_receipt.to_dict()
    return out


class _SolveArtifactWriter(Protocol):
    def __call__(
        self, *, model: str | Mapping[str, _WireValue], hardware: str | Mapping[str, _WireValue],
        runtime_stack: str | Mapping[str, _WireValue], wf_kw: Mapping[str, _WireValue],
        before_solved: Mapping[str, _SealedSolutionValue], after_solved: Mapping[str, _SealedSolutionValue] | None,
        prompt_tokens: int, output_tokens: int, scope: str, xlsx_path: str | Path | None,
        trace_path: str | Path | None, compare_track: str, target_track: str, mode: str,
        rewrite_plan: _RewriteInput | None = None,
    ) -> dict[str, _WireValue]: ...


class _SolveOptionsWithoutMode(TypedDict, total=False):
    admission_mode: SimulationAdmissionMode
    num_devices: int | None
    prompt_tokens: int | None
    output_tokens: int | None
    tpot_slo_ms: float | None
    ttft_slo_ms: float | None
    mtp_tokens: int | None
    mtp_accept: float | None
    kv_pooling: str | bool | None
    deployment: str | None
    quant: str | Mapping[str, _WireValue] | None
    kv_cache_dtype: str | None
    indexer_kv_dtype: str | None
    topology_preset: str | None
    ranks_per_node: int | None
    layers: int | None
    max_sequences_per_dp: int | None
    ablate_prs: bool
    pool_dram_ratio: float | None
    pool_ssd_ratio: float
    pool_prefix_hit_ratio: float
    ddr_bw_gbps: float | None
    ssd_bw_gbps: float | None
    kv_transfer_bw_gbps: float | None
    kv_transfer_bytes_per_s: float | None
    max_concurrency: int | None
    arrival_rps: float | None
    first_token_boundary: FirstTokenCommitBoundary
    itl_slo_ms: float | None
    budget_s: float | None
    deadline_monotonic: Deadline | float | None
    pinned_parallel: Mapping[str, int] | None
    pinned_prefill_parallel: Mapping[str, int] | None
    pinned_decode_parallel: Mapping[str, int] | None
    raw_eager: bool
    runtime_stack: str | Mapping[str, _WireValue] | None
    optimizations: Sequence[str]
    exclude_optimizations: Sequence[str]
    xlsx_path: str | Path | None
    trace_path: str | Path | None
    compare_track: str | None
    target_track: str | None
    mode: str
    rewrite_plan: _RewriteInput | None
    allow_unbound_formula: bool | None
    primitive_table: PrimitiveTable | None
    artifact_writer: _SolveArtifactWriter | None
    granted_workers: int | None
    jobs: int | str | None
    budget_controller: SolveBudgetController | None
    efficiency_options: Mapping[str, _WireValue] | None
    launch_runtime_binding: Mapping[str, _WireValue] | None
    efficiency_analyzer: EfficiencyAnalyzer | None
    winner_efficiency_projector: Callable[[EvaluatedOriginReceipt, StepRequest], Mapping[str, _WireValue]] | None


class _SolveOptions(_SolveOptionsWithoutMode, total=False):
    deployment_mode: str | None


class _SolveDeployment(Protocol):
    def __call__(
        self, model: str | Mapping[str, _WireValue], hardware: str | Mapping[str, _WireValue], /,
        **kwargs: Unpack[_SolveOptions],
    ) -> dict[str, _WireValue]: ...


def solve_deployment(
    model: str | Mapping[str, _WireValue], hardware: str | Mapping[str, _WireValue] = "a3",
    **kwargs: Unpack[_SolveOptions],
) -> dict[str, _WireValue]:
    """Solve a deployment and publish any requested artifacts."""
    from mindie_agent.sim.solve import solve_deployment as solve

    solve_public: _SolveDeployment = solve

    if "artifact_writer" not in kwargs or kwargs["artifact_writer"] is None:
        kwargs["artifact_writer"] = _export_solution_artifacts
    return solve_public(model, hardware, **kwargs)
