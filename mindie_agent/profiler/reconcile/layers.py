# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve physical region membership and compare semantic subtotals."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from heapq import heappop, heappush
from math import prod
from operator import itemgetter

from mindie_agent.contracts.cann_op_taxonomy import strip_cann_host_api_prefix
from mindie_agent.contracts.reconciliation import (
    ExpectedKernelSpec,
    ExpectedRegionSpec,
    ExpectedStepPlan,
    Layer1OpDiff,
    Layer2RegionDiff,
    ObservedKernelRecord,
    OpResidualSummary,
    ReconciliationStepPhase,
    StepEvidence,
    error_percent,
    percentile,
)

from .classify import DEFAULT_HCCL_SHADOW_TOLERANCE_NS, hccl_wrapper_pairs, union_ns
from .law5_and_waterfall import P95

UNMAPPED = "unmapped_extra"
RUNNER_HOUSEKEEPING = frozenset({
    "prepare_prefill_inputs_kernel", "prepare_pos_seq_lens_kernel", "post_update_kernel",
})
_NS_PER_US = 1_000
_PERCENT_SCALE = 100
_REGION_KINDS = {
    "latent_attention": "attention_mla_dsa", "softmax_attention": "attention_mla_dsa",
    "linear_attention": "linear_gdn_kda", "moe_block": "moe_gmm_routing",
    "norm_residual": "norm_quant_residual", "speculative_control": "spec_draft_verify",
    "reshard_collective": "comm_collective",
}


def _window_key(row: ObservedKernelRecord) -> tuple[str, tuple[int, int] | str] | None:
    step = (row.step.bounds_ns or row.step.step_id) if row.step is not None else ""
    return (row.capture_window_id, step) if row.capture_window_id or step else None


def _attention_phase(row: ObservedKernelRecord) -> ReconciliationStepPhase | None:
    # These two CANN entrypoints encode phase in the ABI. FIA is shared.
    labels = f"{row.name} {row.kernel_type}".casefold()
    if "promptflashattention" in labels:
        return "prefill"
    if "increflashattention" in labels:
        return "decode"
    return None


def _embedding_tokens(row: ObservedKernelRecord) -> int | None:
    if (strip_cann_host_api_prefix(row.name).casefold().startswith("embedding") and row.input_shapes
            and len(row.input_shapes) > 1 and row.input_shapes[1]):
        return prod(row.input_shapes[1])
    return None


def scoped_step_phase(plan: ExpectedStepPlan) -> ReconciliationStepPhase | None:
    if plan.phase is not None:
        return plan.phase
    phases = {
        kernel.attention.phase for kernel in plan.kernels if kernel.attention is not None
        and kernel.attention.phase in ("prefill", "decode", "mixed")
    }
    return "mixed" if len(phases) > 1 else next(iter(phases), None)


def scoped_query_counts(
    kernels: tuple[ExpectedKernelSpec, ...], phase: ReconciliationStepPhase | None,
) -> set[int]:
    return {kernel.attention.query_tokens for kernel in kernels
            if kernel.attention is not None and kernel.attention.phase == phase}


def select_scoped_window(
    plan: ExpectedStepPlan, rows: tuple[ObservedKernelRecord, ...],
) -> tuple[tuple[ObservedKernelRecord, ...], StepEvidence]:
    """Select scoped evidence across interleaved windows (INV-WINDOW-GROUP)."""
    expected = scoped_step_phase(plan)
    query_counts = scoped_query_counts(plan.kernels, expected)
    has_boundaries = any(row.step is not None or row.capture_window_id for row in rows)
    if not has_boundaries:
        tagged = tuple((row, phase) for row in rows if (phase := _attention_phase(row)) is not None)
        observed_phases = {phase for _, phase in tagged}
        if expected is None and not observed_phases:
            return rows, "complete"
        if len(observed_phases) == 1 and (expected is None or expected in observed_phases):
            # An exclusive ABI can prove its own phase. Shared ops still need an iteration boundary.
            return tuple(row for row, _ in tagged), "partial"
        return (), "unavailable"

    grouped: dict[tuple[str, tuple[int, int] | str], list[ObservedKernelRecord]] = {}
    for row in rows:
        key = _window_key(row)
        if key is None:
            continue
        grouped.setdefault(key, []).append(row)

    candidates: list[tuple[tuple[bool, bool, bool], tuple[ObservedKernelRecord, ...]]] = []
    capture_phases = set()
    for window_rows in grouped.values():
        window = tuple(window_rows)
        metadata = {row.step for row in window if row.step is not None}
        phases = {step.phase for step in metadata if step.phase is not None}
        if not phases and any(step.bounds_ns is not None for step in metadata):
            # A phase-specific attention call cannot resolve an ambiguous runner batch.
            continue
        phases.update(phase for row in window if (phase := _attention_phase(row)) is not None)
        capture_phases.update(phases)
        if len(phases) > 1 or (expected is not None and expected not in phases):
            continue
        counts = {step.query_tokens for step in metadata if step.query_tokens is not None}
        if not counts:
            tokens = next((count for row in window if (count := _embedding_tokens(row)) is not None), None)
            counts = {tokens} if tokens is not None else set()
        bounds = (min(row.start_ns for row in window), max(row.interval_ns[1] for row in window))
        complete = bool(metadata) and all(step.complete and step.bounds_ns in (None, bounds) for step in metadata)
        matches = bool(counts & query_counts)
        mismatch = bool(counts and query_counts and not matches)
        candidates.append(((not mismatch, complete, matches), window))
    if not candidates or (expected is None and len(capture_phases) > 1):
        return (), "unavailable"
    (compatible, complete, _), window = max(candidates, key=itemgetter(0))
    if not compatible:
        return window, "query_token_mismatch"
    return window, "complete" if complete else "partial"


def index_regions(regions: tuple[ExpectedRegionSpec, ...]) -> dict[tuple[int, str], ExpectedRegionSpec]:
    return {(region.stage, key): region for region in regions for key in region.op_ids}


def region_for(kernel: ExpectedKernelSpec, by_op: Mapping[tuple[int, str], ExpectedRegionSpec]) -> ExpectedRegionSpec | None:
    _, stage, _, key = kernel.occurrence_key
    direct = by_op.get((stage, key))
    if direct is not None:
        return direct
    sources = {by_op[stage, source] for source in kernel.source_logical_ids if (stage, source) in by_op}
    return next(iter(sources)) if len(sources) == 1 else None


def region_kind(region: ExpectedRegionSpec) -> str:
    if region.layer < 0 and region.kind in {"embedding_table", "embedding_logits"}:
        return "embedding_logits"
    return _REGION_KINDS.get(region.kind, region.kind)


def extra_regions(observed: tuple[ObservedKernelRecord, ...], matched: Mapping[int, str]) -> dict[int, str]:
    """Attribute extras to the shortest measured region window enclosing the event."""
    windows: dict[str, tuple[int, int]] = {}
    for index, region in matched.items():
        if region == UNMAPPED:
            continue
        start, stop = observed[index].interval_ns
        left, right = windows.get(region, (start, stop))
        windows[region] = min(left, start), max(right, stop)
    # Sweep start times. Two heaps surface the shortest active window and expire old ones.
    ordered = iter(sorted((left, right, region) for region, (left, right) in windows.items()))
    upcoming = next(ordered, None)
    active: list[tuple[int, int, str]] = []
    result = {}
    for index, obs in enumerate(observed):
        start, stop = obs.interval_ns
        while upcoming is not None and upcoming[0] <= start:
            left, right, region = upcoming
            heappush(active, (right - left, right, region))
            upcoming = next(ordered, None)
        while active and active[0][1] <= start:
            heappop(active)
        if index not in matched:
            enclosing = active[0][2] if active and active[0][1] >= stop else _enclosing(active, stop)
            housekeeping = obs.family == "sampling" or obs.name.removeprefix("_") in RUNNER_HOUSEKEEPING
            result[index] = obs.region_id or (UNMAPPED if housekeeping else enclosing)
    return result


def _enclosing(active: list[tuple[int, int, str]], stop: int) -> str:
    return min((entry for entry in active if entry[1] >= stop), default=(0, 0, UNMAPPED))[2]


def reconcile_layers(
    ops: tuple[Layer1OpDiff, ...], regions: Mapping[str, ExpectedRegionSpec],
    observed: tuple[ObservedKernelRecord, ...], observed_regions: Mapping[int, str],
) -> tuple[Layer2RegionDiff, ...]:
    groups: defaultdict[str, list[Layer1OpDiff]] = defaultdict(list)
    for op in ops:
        groups[op.semantic_region].append(op)
    totals = {
        key: (sum(op.pred_duration_ns for op in values if op.pred_duration_ns is not None),
              sum(op.obs_duration_ns for op in values if op.obs_duration_ns is not None))
        for key, values in groups.items()
    }
    model_ids = {key for key in groups if key in regions and regions[key].layer >= 0}
    pred_total = sum(totals[key][0] for key in model_ids)
    obs_total = sum(totals[key][1] for key in model_ids)
    shadows, _ = hccl_wrapper_pairs(observed, endpoint_tolerance_ns=DEFAULT_HCCL_SHADOW_TOLERANCE_NS)
    dropped: set[int] = set()
    for wrapper_idx, child_idx in shadows.items():
        w_reg, c_reg = observed_regions[wrapper_idx], observed_regions[child_idx]
        if w_reg in (c_reg, UNMAPPED):
            dropped.add(wrapper_idx)
        else:
            dropped.add(child_idx)
    measured: defaultdict[str, list[ObservedKernelRecord]] = defaultdict(list)
    for index, row in enumerate(observed):
        rows = measured[observed_regions[index]]
        if index not in dropped and row.family != "hccl_aicpu_schedule":
            rows.append(row)
    return tuple(
        _with_busy_intervals(
            _region_diff(key, values, regions.get(key), totals[key],
                         (pred_total, obs_total) if key in model_ids else (0, 0)),
            measured.get(key),
        )
        for key, values in groups.items()
    )


def _with_busy_intervals(diff: Layer2RegionDiff, rows: list[ObservedKernelRecord] | None) -> Layer2RegionDiff:
    if rows is None:
        return diff
    compute: list[tuple[int, int]] = []
    comm: list[tuple[int, int]] = []
    for row in rows:
        if row.core_type == "LAUNCH":
            continue
        start, stop = row.interval_ns
        if stop <= start:
            continue
        is_comm = (row.collective_kind is not None or row.core_type == "HCCL"
                   or row.family in {"collective", "moe_transport"})
        (comm if is_comm else compute).append((start, stop))
    spans = compute + comm
    busy = union_ns(spans)
    span = max(stop for _, stop in spans) - min(start for start, _ in spans) if spans else 0
    activity = sum(stop - start for start, stop in spans)
    return replace(
        diff, obs_busy_union_us=busy / _NS_PER_US, obs_wall_span_us=span / _NS_PER_US,
        obs_overlap_saved_us=max(0, activity - busy) / _NS_PER_US,
        obs_compute_busy_us=union_ns(compute) / _NS_PER_US, obs_comm_busy_us=union_ns(comm) / _NS_PER_US,
    )


def _region_diff(
    key: str, ops: list[Layer1OpDiff], region: ExpectedRegionSpec | None,
    durations_ns: tuple[int, int], model_totals_ns: tuple[int, int],
) -> Layer2RegionDiff:
    pred_ns, obs_ns = durations_ns
    pred_total_ns, obs_total_ns = model_totals_ns
    pred, obs = pred_ns / _NS_PER_US, obs_ns / _NS_PER_US
    ape, bias = error_percent(pred, obs)
    return Layer2RegionDiff(
        region.layer if region is not None and region.layer >= 0 else None,
        region_kind(region) if region is not None else UNMAPPED,
        sum(op.pred_aclnn_symbol is not None for op in ops), sum(op.obs_kernel_name is not None for op in ops),
        sum(op.match_status == "matched" for op in ops),
        tuple(op.pred_aclnn_symbol for op in ops
              if op.match_status == "missing_in_silicon" and op.pred_aclnn_symbol is not None),
        tuple(op.obs_kernel_name for op in ops
              if op.match_status == "extra_in_silicon" and op.obs_kernel_name is not None),
        pred, obs, ape, bias, pred_ns / pred_total_ns * _PERCENT_SCALE if pred_total_ns else 0.0,
        obs_ns / obs_total_ns * _PERCENT_SCALE if obs_total_ns else 0.0, key,
    )


def op_residual_summaries(ops: tuple[Layer1OpDiff, ...]) -> tuple[OpResidualSummary, ...]:
    samples: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for row in ops:
        if row.pred_aclnn_symbol and row.ape_pct is not None:
            samples[row.pred_aclnn_symbol, row.family].append(row.ape_pct)
    summaries = []
    for (symbol, family), errors in sorted(samples.items()):
        p50, p95 = percentile(errors, 0.5), percentile(errors, P95)
        assert p50 is not None and p95 is not None
        summaries.append(OpResidualSummary(symbol, family, len(errors), p50, p95, max(errors)))
    return tuple(summaries)
