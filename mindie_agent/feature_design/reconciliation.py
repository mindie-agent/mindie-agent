# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Conserve the device timeline separately from inclusive kernel comparisons."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from mindie_agent.contracts.feature_trace import ReconciledWindow, TraceSource
from mindie_agent.contracts.reconciliation import ObservedKernelRecord

from .alignment import Category, Match, Projection, SourceScope, align, category, project
from .domain import PhaseName
from .graph import Record
from .tails import TIERS

SCHEMA: Literal["mindie-feature-trace-reconciliation/1"] = "mindie-feature-trace-reconciliation/1"
FUSION = "implementation_fusion_tax_ns"
DEGRADATION = "uncalibrated_hardware_degradation_ns"
ALERT = "premise_falsification_alert"


@dataclass(frozen=True, slots=True)
class Span:
    row: ObservedKernelRecord
    bucket: Category
    start: int
    end: int
    exposed: int
    gap: int
    clipped: bool

    def report(self) -> Record:
        x = self.row
        return {
            "source_row": x.source_row_index,
            "device": x.device_id,
            "stream": x.stream_id,
            "task": x.task_id,
            "name": x.name,
            "kernel_type": x.kernel_type,
            "family": x.family,
            "category": self.bucket,
            "core": x.core_type,
            "collective_kind": x.collective_kind,
            "group_size": x.group_size,
            "wire_bytes": x.wire_bytes,
            "payload_bytes": x.payload_bytes,
            "input_shapes": [list(s) for s in x.input_shapes] if x.input_shapes else [],
            "input_dtypes": list(x.input_dtypes),
            "input_formats": list(x.input_formats),
            "blocks": x.pmu.blocks if x.pmu else None,
            "step_id": x.step.step_id if x.step else None,
            "step_inferred": bool(x.step and x.step.inferred),
            "supporting_capture_sha256s": list(x.supporting_capture_sha256s),
            "raw_interval_ns": list(x.interval_ns),
            "clipped": self.clipped,
            "start_ns": self.start,
            "end_ns": self.end,
            "observed_ns": self.end - self.start,
            "exposed_ns": self.exposed,
            "gap_before_ns": self.gap,
        }


def timeline(
    rows: Sequence[ObservedKernelRecord], projection: Projection, bounds: tuple[int, int]
) -> list[Span]:
    """Earliest start owns an overlap. Compare the full kernel before charging its exposed suffix."""
    start, stop = bounds
    result = []
    cursor = start
    for row in sorted(rows, key=lambda r: (r.start_ns, r.interval_ns[1], r.stream_id, r.task_id)):
        a, b = row.interval_ns
        left, right = max(start, a), min(stop, b)
        if left >= right:
            raise ValueError("nonpositive event after clipping")
        result.append(
            Span(
                row,
                category(row, projection),
                left,
                right,
                max(0, right - max(left, cursor)),
                max(0, left - cursor),
                (a, b) != (left, right),
            )
        )
        cursor = max(right, cursor)
    return result


@dataclass(frozen=True, slots=True)
class Theory:
    ids: tuple[tuple[int, ...], ...]
    times: tuple[int, int, int]
    missing: tuple[str, ...]

    def report(self, observed: int) -> Record:
        return {
            "jobs": [list(level) for level in self.ids],
            "optimistic_ns": self.times[0],
            "median_ns": None if self.missing else self.times[1],
            "conservative_ns": None if self.missing else self.times[2],
            "uncalibrated_lanes": list(self.missing),
            "delta_ns": [
                observed - t if not (i and self.missing) else None for i, t in enumerate(self.times)
            ],
        }


def theory(p: Projection, ids: tuple[tuple[int, ...], ...], *, before: bool = False) -> Theory:
    used = {k for group in ids for j in group for k, _ in p.jobs[j]["work"]}
    gaps = p.before_unmeasured if before else p.unmeasured
    missing = tuple(name for k, name in gaps.items() if k in used)
    a, b, c = (
        sum((p.jobs[x]["before_ns"] if before else p.jobs[x]["scenario_ns"])[i] for x in level)
        for i, level in enumerate(ids)
    )
    if p.calibrated and not before:
        c = max(c, sum(p.jobs[x]["scenario_ns"][2] for x in ids[1]))
    if not a <= b <= c:
        raise ValueError("the selected operator slices do not form a monotone interval")
    return Theory(ids, (a, b, c), missing)


def _hypotheses(kind: Category) -> list[str]:
    if kind in ("attention", "selection", "mla_expand"):
        return ["kv_or_index_resident_in_l2", "shorter_visible_history", "mla_weights_absorbed"]
    if kind in ("all_reduce", "all_to_all", "all_gather", "reduce_scatter", "link"):
        return ["smaller_effective_group", "local_route_or_skipped_exchange", "fewer_rounds"]
    if kind in ("grouped_matmul", "fused_moe", "shared_expert"):
        return ["fewer_active_experts", "different_replica_assignment", "omitted_shared_branch"]
    return ["cached_weights", "projection_absorbed_or_skipped", "different_precision_or_scope"]


@dataclass(frozen=True, slots=True)
class Charge:
    match: Match
    observed: int
    exposed: int
    estimate: Theory
    reason: str
    fusion: int
    degradation: int
    deficit: int
    before: Theory
    before_reason: str
    unexplained_before: int
    unexplained: int

    def report(self) -> Record:
        return {
            "category": self.match.category,
            "events": list(self.match.events),
            "alignment": self.match.alignment,
            "observed_ns": self.observed,
            "exposed_ns": self.exposed,
            "theory": self.estimate.report(self.observed),
            "reason": self.reason,
            "baseline_theory": self.before.report(self.observed),
            "baseline_reason": self.before_reason,
            "unexplained_before_ns": self.unexplained_before,
            "unexplained_ns": self.unexplained,
            "resolved_ns": self.unexplained_before - self.unexplained,
            FUSION: self.fusion,
            DEGRADATION: self.degradation,
            ALERT: bool(self.deficit),
            "premise_deficit_ns": self.deficit,
            "hypotheses": _hypotheses(self.match.category) if self.deficit else [],
        }


def _charge(projection: Projection, rows: Sequence[Span], match: Match) -> Charge:
    spans = [rows[i] for i in match.events]
    observed = sum(x.end - x.start for x in spans)
    exposed = sum(x.exposed for x in spans)
    estimate = theory(projection, match.jobs)
    before = theory(projection, match.jobs, before=True)

    def classify(t: Theory) -> tuple[str, int]:
        low, _, high = t.times
        if any(x.clipped for x in spans):
            return "clipped", 0
        if match.alignment in ("unmapped", "partial"):
            return match.alignment, 0
        if observed < low:
            return ALERT, 0
        if t.missing:
            # Unknown excess has no measured upper endpoint yet. Keep the
            # part above the hard floor separate from attributed slow time.
            return "uncalibrated_lane", min(exposed, observed - low)
        if observed <= high:
            return "within_envelope", 0
        if match.category in ("vector", "extra_copy") or (
            match.category == "host_dma" and len(spans) > 1
        ):
            return "implementation_fusion_tax", 0
        if match.alignment == "occurrence" and len(spans) == 1:
            return "uncalibrated_hardware_degradation", min(exposed, observed - high)
        return "unresolved_group_excess", 0

    previous, old = classify(before)
    reason, remaining = classify(estimate)
    if before.times[0] != estimate.times[0] or remaining > old:
        raise ValueError("calibration changed the physical floor or increased unexplained excess")
    fusion = (
        min(exposed, observed - estimate.times[2]) if reason == "implementation_fusion_tax" else 0
    )
    degradation = remaining if reason == "uncalibrated_hardware_degradation" else 0
    deficit = estimate.times[0] - observed if reason == ALERT else 0
    return Charge(
        match,
        observed,
        exposed,
        estimate,
        reason,
        fusion,
        degradation,
        deficit,
        before,
        previous,
        old,
        remaining,
    )


def _combined(bills: Sequence[Charge]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(k for x in bills for k in x.match.jobs[j]) for j in range(len(TIERS)))


def _sum_prices(p: Projection, bills: Sequence[Charge]) -> Theory:
    # Each occurrence owns its own interval hull. Preserve additivity when
    # different occurrences attain the maximum at different shapes.
    total = theory(p, _combined(bills))
    a, b, _ = total.times
    return Theory(total.ids, (a, b, sum(x.estimate.times[2] for x in bills)), total.missing)


def _sums(bills: Sequence[Charge]) -> Record:
    return {
        "activity_ns": sum(b.observed for b in bills),
        "busy_ns": sum(b.exposed for b in bills),
        "unexplained_before_ns": sum(b.unexplained_before for b in bills),
        "unexplained_ns": sum(b.unexplained for b in bills),
        "resolved_ns": sum(b.unexplained_before - b.unexplained for b in bills),
        FUSION: sum(b.fusion for b in bills),
        DEGRADATION: sum(b.degradation for b in bills),
        ALERT: any(b.deficit for b in bills),
        "premise_deficit_ns": sum(b.deficit for b in bills),
        "remaining_busy_ns": sum(b.exposed - b.fusion - b.degradation for b in bills),
    }


def reconcile_events(
    design: Record,
    plan_id: int,
    rows: tuple[ObservedKernelRecord, ...],
    source: TraceSource,
    phase: PhaseName,
    scope: SourceScope,
    first: int,
    stop: int,
    bounds: tuple[int, int],
) -> ReconciledWindow:
    plans = cast(list[Record], design["plans"])
    if type(plan_id) is not int or not 0 <= plan_id < len(plans) or "points" not in plans[plan_id]:
        raise ValueError("select a priced design plan, not an inadmissible configuration")
    plan = plans[plan_id]
    window = source["window"]
    repeats = len({r.step.step_id for r in rows if r.step}) if window["unit"] == "steps" else 1
    projection = project(design, plan, phase, first, stop, repeats)
    events = timeline(rows, projection, bounds)
    excerpt = scope == "excerpt"
    matches = align(projection, tuple(x.bucket for x in events), excerpt)
    bills = [_charge(projection, events, m) for m in matches]
    categories: dict[Category, list[int]] = defaultdict(list)
    for i, b in enumerate(bills):
        categories[b.match.category].append(i)
    summary = []
    for kind, indices in categories.items():
        selected = [bills[i] for i in indices]
        cost = _sum_prices(projection, selected)
        summary.append(
            {
                "category": kind,
                "charges": indices,
                "theory": cost.report(sum(b.observed for b in selected)),
                **_sums(selected),
            }
        )
    left, right = bounds
    total = right - left
    busy = sum(x.exposed for x in events)
    activity = sum(x.end - x.start for x in events)
    internal = sum(x.gap for x in events) - events[0].gap
    host = 0 if excerpt else internal
    estimate = _sum_prices(projection, bills) if excerpt else theory(projection, projection.roots)
    comparison = busy if excerpt else total
    lower = estimate.times[0]
    return {
        "schema": SCHEMA,
        "design": design,
        "plan": plan_id,
        "decision_id": str(plan["decision_id"]),
        "source": source,
        "interval_ns": [left, right],
        "repeats": repeats,
        "events": [event.report() for event in events],
        "charges": [b.report() for b in bills],
        "categories": summary,
        "end_to_end": {
            "basis": "matched_serial_excerpt" if excerpt else scope,
            "observed_ns": comparison,
            "theory": estimate.report(comparison),
            "wall_ns": total,
            "overlap_ns": activity - busy,
            "host_launch_bubble_ns": host,
            "unobserved_ns": total - busy - host,
            "internal_gap_ns": internal,
            "device_gap_only": True,
            "window_below_floor": not excerpt and comparison < lower,
            **_sums(bills),
        },
        "alerts": [
            {
                "charge": i,
                "priority": "high",
                "deficit_ns": b.deficit,
                "hypotheses": _hypotheses(b.match.category),
            }
            for i, b in enumerate(bills)
            if b.deficit
        ],
        "host_bubble": {
            "candidate_intervals_ns": []
            if excerpt
            else [[event.start - event.gap, event.start] for event in events[1:] if event.gap],
            "observed_ns": host,
            "optimization_candidates": ["acl_graph", "graph_sink", "remove_host_sync"]
            if host
            else [],
        },
        "window_alerts": (
            [
                {
                    "priority": "high",
                    "deficit_ns": lower - comparison,
                    "hypotheses": [
                        "check_phase_and_layer_coverage",
                        "check_skipped_or_cached_work",
                    ],
                }
            ]
            if not excerpt and comparison < lower
            else []
        ),
    }
