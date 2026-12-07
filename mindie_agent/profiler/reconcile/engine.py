# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconcile one rank's expected step with scoped profiler evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from math import isclose
from pathlib import Path
from statistics import mean
from typing import Literal, get_args

from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.contracts.reconciliation import (
    P90,
    RECONCILIATION_REPORT_SCHEMA_V3,
    AccuracyGateSummary,
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedRegionSpec,
    ExpectedStepPlan,
    Layer1OpDiff,
    Layer2RegionDiff,
    Layer3CommDiff,
    Layer4HostBubbleDiff,
    ObservedCapturePair,
    ObservedKernelRecord,
    ObservedStepBundle,
    ObservedStepSelection,
    OccurrenceKey,
    ReconciliationReport,
    ReconciliationScope,
    StepEvidence,
    error_percent,
    execution_slice_for_capture_mode,
    percentile,
)
from mindie_agent.core.outcome import MindieCoreError

from ..compare.scorecard_3d import score_reconciliation_reports
from .classify import is_superkernel, superkernel_evidence, with_observed_signature
from .comm_and_host import comm_diffs, host_bubble_diff
from .dvfs import apply_piecewise_dvfs, estimate_dvfs
from .ingest import (
    annotate_runner_steps,
    capture_device_rows,
    model_forward_rows,
    restrict_capture,
    seal_ledger,
    select_steady_decode_step,
    terminal_head_indices,
)
from .law5_and_waterfall import (
    build_waterfall,
    grade_accuracy,
    grade_exposed_buckets,
)
from .layers import (
    UNMAPPED,
    extra_regions,
    index_regions,
    op_residual_summaries,
    reconcile_layers,
    region_for,
    region_kind,
    scoped_query_counts,
    scoped_step_phase,
    select_scoped_window,
)
from .op_align import (
    AlignmentOutcome,
    align_kernels_entailed,
    compare_op,
    dense_moe_mismatch,
    extra_op,
)

INLINE_LEDGER_BUDGET_BYTES = 25_000_000
REGION_SHARE_MISMATCH_PP = 5.0
COMM_OVERLAP_MISMATCH_THRESHOLD = 0.05
COMM_BANDWIDTH_CONFLICT_RATIO = 1.05
ExpectedPlanClockReplay = Callable[[ExpectedStepPlan, DvfsEstimate], ExpectedStepPlan]
DvfsReplayMode = Literal["auto", "piecewise", "scalar_callback"]


class ReconciliationCapabilityGap(MindieCoreError):
    """Carry a shared capability record through the structured error path."""

    def __init__(self, *, capability: str, entry: str, kind: str, code: str,
                 message: str, affected_results: tuple[str, ...]) -> None:
        super().__init__(message, error_code=code, reportable=False)
        self.capability = capability
        self.entry = entry
        self.kind = kind
        self.code = code
        self.message = message
        self.affected_results = affected_results
        self.gap = CapabilityGap(
            gap_id=code, code=code, gap_scope="simulation", stack_id="sim_core",
            stack_revision="", feature_or_knob=capability, reason=message,
        )


def _validate_inputs(
    plan: ExpectedStepPlan, bundle: ObservedStepBundle, scope: ReconciliationScope,
    subgraph_ids: tuple[str, ...],
) -> None:
    if scope not in {"model", "body", "subgraph"} or plan.scope != scope or bundle.scope != scope:
        raise ValueError("reconciliation_scope_mismatch")
    if bool(subgraph_ids) != (scope == "subgraph") or set(bundle.subgraph_ids) != set(subgraph_ids):
        raise ValueError("reconciliation_subgraph_ids_mismatch")
    if plan.rank != bundle.rank:
        raise ValueError(f"reconciliation_unknown_rank:{bundle.rank}")
    if set(subgraph_ids) - {region.region_id for region in plan.regions}:
        raise ValueError("reconciliation_unknown_subgraph_id")
    if (plan.capture_mode is not None and execution_slice_for_capture_mode(plan.capture_mode)
            != execution_slice_for_capture_mode(bundle.capture_mode)):
        raise ValueError("reconciliation_capture_mode_mismatch")


def _guard_superkernel(
    captures: tuple[ObservedStepBundle, ...], plan: ExpectedStepPlan | None = None,
) -> None:
    """Require compiler and physical-region evidence (INV-SUPERKERNEL-FEASIBILITY)."""
    modeled = {
        (evidence, kernel.core_type)
        for kernel in (() if plan is None else plan.kernels)
        if (evidence := kernel.superkernel_admission) is not None
        and evidence.abi_symbol.casefold() in {kernel.aclnn_symbol.casefold(), *map(str.casefold, kernel.device_kernel_expansion)}
    }
    for capture in captures:
        for row in capture.kernels:
            if not is_superkernel(row) and row.superkernel_admission is None:
                continue
            evidence = superkernel_evidence(row)
            if evidence is not None and (evidence, row.core_type) in modeled:
                continue
            detail = "missing or invalid compiler receipt" if evidence is None else "no matching physical region"
            raise ReconciliationCapabilityGap(
                capability="SuperKernel", entry="reconcile_four_layer", kind="unmodeled_capability",
                code="reconciliation_superkernel_unmodeled",
                message=f"SuperKernel {row.name!r} (Type={row.kernel_type!r}) has {detail}.",
                affected_results=("reconciliation_report",),
            )


def _step_capture(
    plan: ExpectedStepPlan, capture: ObservedStepBundle, selection: ObservedStepSelection | None,
    accuracy_tier: AccuracyTier,
) -> tuple[ObservedStepBundle, StepEvidence, ObservedStepSelection | None]:
    if selection is not None and capture.scope != "subgraph" and accuracy_tier != "tier1_single_op_2pct":
        indices = set(selection.row_indices)
        rows = tuple(row for index, row in enumerate(capture.kernels)
                     if (row.source_row_index if row.source_row_index is not None else index) in indices)
        if capture.scope == "model":
            rows = model_forward_rows(rows)
        expected = scoped_query_counts(plan.kernels, scoped_step_phase(plan))
        evidence: StepEvidence = "complete" if rows else "unavailable"
        queries = selection.observed_query_tokens
        geometry = selection.ragged_row_geometry
        if rows and geometry is not None:
            if (
                geometry != plan.ragged_row_geometry or queries != len(geometry.valid_mask)
                or (expected and not expected.intersection((queries, sum(geometry.live_widths))))
            ):
                evidence = "query_token_mismatch"
                selection = replace(selection, reason=evidence)
        elif rows and queries is not None and expected and queries not in expected:
            evidence = "query_token_mismatch"
            selection = replace(selection, reason=evidence)
        return restrict_capture(capture, rows), evidence, selection

    def observed_start(row: ObservedKernelRecord) -> int:
        return row.start_ns

    rows = tuple(sorted(map(with_observed_signature, capture.kernels), key=observed_start))
    if any(row.family == "hccl_aicpu_schedule" for row in rows):
        capture = restrict_capture(capture, rows)
        rows = capture.kernels
    if all(row.step is None for row in rows):
        rows = annotate_runner_steps(rows)
    capture = replace(capture, kernels=rows)
    selected, evidence = select_scoped_window(plan, rows)
    if capture.scope == "model" and evidence == "complete" and accuracy_tier != "tier1_single_op_2pct":
        selected = model_forward_rows(selected)
    if evidence != "complete" or len(selected) != len(rows):
        capture = restrict_capture(capture, selected)
    return capture, evidence, None


def _comparison_pair(
    plan: ExpectedStepPlan, pair: ObservedCapturePair | None, selection: ObservedStepSelection | None,
    accuracy_tier: AccuracyTier,
) -> ObservedCapturePair | None:
    if pair is None:
        return None
    eager_selection = (select_steady_decode_step(pair.eager, expected_layers=selection.layer_count)
                       if selection is not None else None)
    graph_selection = (select_steady_decode_step(pair.aclgraph, expected_layers=selection.layer_count)
                       if selection is not None else None)
    eager, eager_evidence, eager_step = _step_capture(plan, pair.eager, eager_selection, accuracy_tier)
    graph, graph_evidence, graph_step = _step_capture(plan, pair.aclgraph, graph_selection, accuracy_tier)
    comparable = (
        eager_step is None and graph_step is None
        or eager_step is not None and graph_step is not None
        and (eager_step.observed_batch_size, eager_step.observed_query_tokens, eager_step.layer_count)
        == (graph_step.observed_batch_size, graph_step.observed_query_tokens, graph_step.layer_count)
    )
    if eager.rank == graph.rank and comparable and eager_evidence == graph_evidence == "complete":
        return replace(pair, eager=eager, aclgraph=graph)
    return None


def _plan_structure_signature(plan: ExpectedStepPlan) -> tuple[object, ...]:
    hardware = plan.hardware
    return (
        hardware.sku_id, hardware.aic_count, hardware.aiv_count,
        hardware.hbm_read_gbps, hardware.hbm_write_gbps, hardware.hbm_rw_alpha,
        hardware.link_bw_gbps_by_tier,
        plan.scope,
        plan.rank,
        plan.capture_mode,
        plan.phase,
        plan.subgraph_ids,
        plan.regions,
        plan.ragged_row_geometry,
        tuple(
            (kernel.occurrence_key, kernel.aclnn_symbol, kernel.family, kernel.core_type,
             kernel.spec_kind, kernel.source_logical_ids, kernel.inputs, kernel.matrix, kernel.attention,
             kernel.collective, kernel.device_kernel_expansion, kernel.fabric_tier,
             kernel.capture_window_id, kernel.device_id, kernel.stream_id, kernel.task_id,
             kernel.parent_edge_id, kernel.correlation_id, kernel.hccl_group_name, kernel.hccl_op_seq,
             kernel.superkernel_admission, kernel.release_ns, kernel.causal_predecessors,
             kernel.fifo_predecessors, kernel.arbitration_predecessors)
            for kernel in sorted(plan.kernels, key=lambda kernel: kernel.occurrence_key)
        ),
    )


def _checked_replay(
    plan: ExpectedStepPlan, clock: DvfsEstimate, replay: ExpectedPlanClockReplay | None,
) -> ExpectedStepPlan:
    if replay is None:
        raise ValueError("reconciliation_observed_clock_replay_required")
    replayed = replay(plan, clock)
    if not replayed.physical_plan_sha256 or _plan_structure_signature(replayed) != _plan_structure_signature(plan):
        raise ValueError("reconciliation_counterfactual_plan_mismatch")
    return replayed


def _clock_plans(
    plan: ExpectedStepPlan, dvfs: DvfsEstimate, replay: ExpectedPlanClockReplay | None, mode: DvfsReplayMode,
) -> tuple[ExpectedStepPlan, ExpectedStepPlan]:
    if mode not in get_args(DvfsReplayMode):
        raise ValueError(f"reconciliation_invalid_dvfs_replay_mode:{mode}")
    source_mhz = plan.hardware.observed_clock_mhz or dvfs.nominal_mhz
    nominal_plan = plan
    if source_mhz != dvfs.nominal_mhz:
        nominal_clock = DvfsEstimate(
            "nominal_fallback", dvfs.nominal_mhz, dvfs.calibration_mhz,
            (ClockIntervalSample(0, dvfs.nominal_mhz),), "nominal counterfactual",
        )
        scalar_nominal = mode == "scalar_callback" or (mode == "auto" and replay is not None)
        nominal_plan = (_checked_replay(plan, nominal_clock, replay) if scalar_nominal
                        else apply_piecewise_dvfs(plan, nominal_clock))

    if all(sample.mhz == source_mhz for sample in dvfs.intervals):
        return nominal_plan, plan
    if all(sample.mhz == dvfs.nominal_mhz for sample in dvfs.intervals):
        return nominal_plan, nominal_plan
    if mode == "piecewise" or (mode == "auto" and (len(dvfs.intervals) > 1 or replay is None)):
        return nominal_plan, apply_piecewise_dvfs(plan, dvfs)
    return nominal_plan, _checked_replay(plan, dvfs, replay)


def _validate_observed_regions(
    observed: tuple[ObservedKernelRecord, ...], regions: dict[str, ExpectedRegionSpec],
    scope: ReconciliationScope, subgraph_ids: tuple[str, ...],
) -> None:
    for row in observed:
        region_id = row.region_id
        if region_id is None:
            continue
        region = regions.get(region_id)
        in_scope = (
            region is not None and (
                scope == "model"
                or scope == "subgraph" and region_id in subgraph_ids
                or scope == "body" and (region.layer >= 0 or (
                    row.family not in {"embedding", "logits", "sampling"} and region_kind(region) != "embedding_logits"
                ))
            )
        )
        if not in_scope:
            raise ValueError(f"reconciliation_observed_region_out_of_scope:{region_id}")


def _op_diffs(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    outcome: AlignmentOutcome, region_ids: dict[OccurrenceKey, str | None], hw: ExpectedHardwareProfile,
) -> tuple[tuple[Layer1OpDiff, ...], dict[int, str]]:
    ops = []
    observed_regions = {}
    for index, pred in enumerate(predicted):
        region_id = region_ids[pred.occurrence_key] or UNMAPPED
        obs_index = outcome.pairs.get(index)
        if obs_index is not None:
            observed_regions[obs_index] = region_id
        ops.append(compare_op(
            pred, observed[obs_index] if obs_index is not None else None, region_id, hw,
            alignment_certification=outcome.certifications[index],
        ))
    extras = extra_regions(observed, observed_regions)
    ops.extend(extra_op(
        observed[index], region,
        alignment_certification="inconsistent_capture_evidence" if outcome.inconsistent else "unmatched",
    ) for index, region in extras.items())
    observed_regions.update(extras)
    return tuple(ops), observed_regions


def _flags(
    ops: tuple[Layer1OpDiff, ...], regions: tuple[Layer2RegionDiff, ...], comms: tuple[Layer3CommDiff, ...],
    host: Layer4HostBubbleDiff, fit_disjoint: bool, pair: ObservedCapturePair | None,
    accuracy: AccuracyGateSummary,
) -> tuple[str, ...]:
    tests = (
        (not fit_disjoint, "fit_evaluation_lineage_overlap"),
        (any(row.fuzzy_match for row in ops), "fuzzy_match"),
        (any(row.l_star_floor_breach for row in ops), "l_star_floor_breach"),
        (any(row.missing_pred_symbols for row in regions), "missing_in_silicon"),
        (any(row.extra_obs_kernels for row in regions), "extra_in_silicon"),
        (any(abs(row.pred_share_pct - row.obs_share_pct) > REGION_SHARE_MISMATCH_PP for row in regions),
         "region_share_mismatch"),
        (any(row.wire_bytes_ratio is not None and not isclose(row.wire_bytes_ratio, 1) for row in comms),
         "collective_wire_bytes_mismatch"),
        (any(abs(row.pred_overlap_ratio - row.obs_overlap_ratio) > COMM_OVERLAP_MISMATCH_THRESHOLD for row in comms),
         "collective_overlap_mismatch"),
        (any(row.link_service_gbps is not None and row.obs_eff_busbw_gbps is not None
             and row.obs_eff_busbw_gbps > COMM_BANDWIDTH_CONFLICT_RATIO * row.link_service_gbps for row in comms),
         "collective_bandwidth_conflict"),
        (host.suspected_driver_wait_bias, "driver_wait_bias_detected"),
        (pair is not None and pair.aclgraph.accounting.uncovered_us > pair.eager.accounting.uncovered_us,
         "aclgraph_host_bubble_regression"),
        (not accuracy.passed, "law5_accuracy_gate_failed"),
    )
    return tuple(flag for failed, flag in tests if failed)


def _accuracy_timings(
    tier: AccuracyTier, ops: tuple[Layer1OpDiff, ...], host: Layer4HostBubbleDiff, comparable_step: bool,
) -> list[tuple[float, float]]:
    if tier != "tier1_single_op_2pct":
        return [(host.pred_step_span_us, host.obs_wall_span_us)] if comparable_step else []
    timings = [(row.pred_duration_us, row.obs_duration_us) for row in ops
               if row.match_status == "matched" and not row.fuzzy_match
               and row.pred_duration_us is not None and row.obs_duration_us]
    if len(ops) != 1 or len(timings) != 1:
        raise ValueError("reconciliation_single_op_evidence_required")
    return timings


def reconcile_four_layer(
    expected_plan: ExpectedStepPlan,
    observed_bundle: ObservedStepBundle,
    *,
    scope: ReconciliationScope,
    subgraph_ids: tuple[str, ...] = (),
    fit_capture_uris: tuple[str, ...] = (),
    paired_captures: ObservedCapturePair | None = None,
    replay_at_clock: ExpectedPlanClockReplay | None = None,
    dvfs_replay_mode: DvfsReplayMode = "auto",
    accuracy_tier: AccuracyTier = "tier2_in_domain_step_6pct",
    ranking_cohort_us: Sequence[tuple[float, float]] = (),
    ledger_directory: Path | None = None,
    ledger_inline_budget_bytes: int = INLINE_LEDGER_BUDGET_BYTES,
    step_selection: ObservedStepSelection | None = None,
    include_scorecard_3d: bool = True,
    schema_version: Literal["mindie-sim.reconciliation-report/2", "mindie-profiler.reconciliation-report/3"] = (
        RECONCILIATION_REPORT_SCHEMA_V3
    ),
) -> ReconciliationReport:
    """Compare a projected expected step with equivalently bounded profiler evidence (INV-ANCHORED-ALIGNMENT-ENTAILMENT)."""
    _validate_inputs(expected_plan, observed_bundle, scope, subgraph_ids)
    captures = (observed_bundle,) if paired_captures is None else (
        observed_bundle, paired_captures.eager, paired_captures.aclgraph,
    )
    _guard_superkernel((observed_bundle,), expected_plan)
    # Only an identical bundle inherits the primary capture's verification.
    _guard_superkernel(tuple(capture for capture in captures[1:] if capture != observed_bundle))
    bundle, step_evidence, selection = _step_capture(
        expected_plan, observed_bundle, step_selection or observed_bundle.step_selection, accuracy_tier,
    )
    pair = _comparison_pair(expected_plan, paired_captures, selection, accuracy_tier)
    dvfs = estimate_dvfs(expected_plan.hardware, bundle)
    nominal_plan, active_plan = _clock_plans(expected_plan, dvfs, replay_at_clock, dvfs_replay_mode)

    observed, ledger = capture_device_rows(bundle)
    bundle = replace(bundle, kernels=observed, non_kernel_records=ledger)
    predicted = active_plan.kernels
    regions = {region.region_id: region for region in active_plan.regions}
    _validate_observed_regions(observed, regions, scope, subgraph_ids)
    by_op = index_regions(active_plan.regions)
    region_ids = {
        row.occurrence_key: region.region_id if (region := region_for(row, by_op)) is not None else None
        for row in predicted
    }
    interior_regions = frozenset(region.region_id for region in regions.values() if region.layer >= 0)
    structure_mismatch = dense_moe_mismatch(predicted, observed)
    outcome = align_kernels_entailed(
        predicted, observed, region_ids, interior_regions=interior_regions,
        terminal_head_indices=terminal_head_indices(observed, predicted),
    )
    hw = active_plan.hardware
    ops, observed_regions = _op_diffs(predicted, observed, outcome, region_ids, hw)
    region_rows = reconcile_layers(ops, regions, observed, observed_regions)
    comms = comm_diffs(predicted, observed, outcome.pairs, hw, bundle.accounting.exposed_comm_us)
    summary = active_plan.summary
    host = host_bubble_diff(summary, predicted, bundle, pair)

    comparable_step = step_evidence == "complete" and structure_mismatch is None and not outcome.inconsistent
    step_ape, step_bias = (error_percent(host.pred_step_span_us, host.obs_wall_span_us)
                           if comparable_step else (None, None))
    op_apes = ([] if structure_mismatch is not None or step_evidence == "query_token_mismatch"
               else [row.ape_pct for row in ops if row.ape_pct is not None])
    fit_uris = set(expected_plan.fit_capture_uris).union(fit_capture_uris)
    fit_digests = {uri.rsplit("/", 1)[-1] for uri in fit_uris}
    supporting = {digest for source in captures for row in source.kernels for digest in row.supporting_capture_sha256s}
    fit_disjoint = fit_digests.isdisjoint(supporting) and all(
        source.capture_sha256 not in fit_digests and source.capture_uri not in fit_uris for source in captures
    )
    waterfall = build_waterfall(nominal_plan.summary, summary, bundle.accounting, predicted, observed, ops)
    accuracy = grade_accuracy(
        accuracy_tier, [] if outcome.inconsistent else _accuracy_timings(accuracy_tier, ops, host, comparable_step),
        ranking=ranking_cohort_us,
    )
    bucket_gates = (grade_exposed_buckets(summary, dict(bundle.exposed_buckets_us), accuracy_tier,
                                          ranking=ranking_cohort_us)
                    if comparable_step and bundle.exposed_buckets_us else ())
    if (not fit_disjoint or not waterfall.passed or host.obs_wall_span_us <= 0
            or (accuracy_tier == "tier1_single_op_2pct" and dvfs.dvfs_estimation_mode == "nominal_fallback")
            or any(not gate.passed for _, gate in bucket_gates)):
        accuracy = replace(accuracy, passed=False)
    flags = (*_flags(ops, region_rows, comms, host, fit_disjoint, pair, accuracy), *waterfall.flags)
    if structure_mismatch is not None:
        flags += (f"dense_moe_structural_mismatch:{structure_mismatch}",)
    if step_evidence != "complete":
        flags += (f"capture_window_{step_evidence}",)
    if paired_captures is not None and pair is None:
        flags += ("capture_pair_window_unavailable",)
    inline_ledger, ledger_sidecar = seal_ledger(ledger, ledger_directory, ledger_inline_budget_bytes)
    report = ReconciliationReport(
        schema_version=schema_version,
        receipt_sha256=active_plan.receipt_sha256,
        physical_plan_sha256=active_plan.physical_plan_sha256,
        hardware_env_sha256=hw.hardware_env_sha256,
        scope=scope,
        sku_id=hw.sku_id,
        driver_version=bundle.driver_version,
        capture_uri=bundle.capture_uri,
        capture_sha256=bundle.capture_sha256,
        disjoint_from_fit_lineage=fit_disjoint,
        layer1_ops=ops,
        layer2_regions=region_rows,
        layer3_comms=comms,
        layer4_host_bubble=host,
        overall_step_ape_pct=step_ape,
        overall_step_signed_bias_pct=step_bias,
        overall_op_mape_pct=mean(op_apes) if op_apes else None,
        overall_op_p90_ape_pct=percentile(op_apes, P90),
        regression_flags=flags,
        dvfs=dvfs,
        waterfall=waterfall,
        accuracy_gate=accuracy,
        non_kernel_records=inline_ledger,
        non_kernel_sidecar=ledger_sidecar,
        exposed_bucket_gates=bucket_gates,
        op_residuals=op_residual_summaries(ops),
        supporting_capture_sha256s=tuple(sorted(supporting)),
        decode_step_selection=selection,
        alignment_inconsistent=outcome.inconsistent,
        qwen4_exp_sync=bundle.qwen4_exp_sync,
    )
    if include_scorecard_3d:
        scorecard = score_reconciliation_reports((report,), top_k=None, source_label=bundle.capture_uri)
        report = replace(report, scorecard_3d=scorecard)
    return report
