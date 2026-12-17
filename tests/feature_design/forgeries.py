# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Produce a single contradictory field per portable decision or trace certificate."""

from __future__ import annotations

from typing import cast

from mindie_agent.feature_design.api import solve, solve_envelope
from mindie_agent.integrations.api import reconcile_feature_trace

from .cases import A5, Record, cast_case, dense_case, mixed_case, obj, routed_case
from .trace_cases import capture

POSITIVES = ("dense", "infeasible", "cast", "node", "routed", "mixed", "screened")
# All replacements reach Lean as well-formed closed propositions.
CHANGES: dict[str, tuple[str, str, object]] = {
    "raw_p05": ("dense", "hardware.lanes.0.source.p05.0", 7373586301537148),
    "p99": ("dense", "hardware.lanes.0.source.p99.0", 2),
    "rate_direction": ("dense", "hardware.lanes.0.conservative", 1600000000001),
    "latency_direction": ("dense", "hardware.lanes.13.conservative", 0),
    "work": ("dense", "ledger.jobs.0.work.0.1", 1),
    "median_price": ("dense", "ledger.jobs.0.scenario_ns.1", 20971),
    "monotone": ("dense", "plans.0.points.conservative.timing.prefill_ns", 1),
    "pass": ("dense", "plans.0.points.median.timing.fits", False),
    "exclusion_risk": ("infeasible", "plans.0.physical_violation_probability.1", 2),
    "status": ("cast", "plans.1.can", "robust_witness"),
    "missing": ("cast", "plans.2.uncalibrated_lanes", []),
    "threshold": ("cast", "plans.1.thresholds.single_lane.0.threshold", 1461811971769),
    "recovery": ("cast", "plans.1.thresholds.joint_recovery_per_mille", 396),
    "mandatory": ("cast", "joint.must.for_robust.forced_mechanisms.quantization", "W4A8_DYNAMIC"),
    "dominance": ("cast", "joint.worth.pareto", [1]),
    "cover": ("cast", "plans.0.multiplicity", 2),
    "mass": ("routed", "ledger.rank_tails.0.bound.probability.0", 2),
    "tail": ("routed", "ledger.rank_tails.0.bound.upper", 8192),
    "risk": ("routed", "ledger.rank_tails.0.bound.risk.1", 24),
    "hits": ("routed", "ledger.rank_tails.0.peak_hits.2", 8540),
    "prefix_failure": ("routed", "plans.0.commits.failed_prefixes.1.upper", 1),
    "mtp_gain": ("routed", "plans.0.thresholds.mtp.2.minimum_per_mille", 45),
    "mtp_commits": ("routed", "plans.0.commits.tokens_per_request.2.0", 0),
    "joint_member": ("mixed", "plans.0.thresholds.joint_lanes.0.target", 1),
    "duration": ("layer", "events.0.observed_ns", 1),
    "overlap": ("layer", "end_to_end.overlap_ns", 1),
    "wall": ("layer", "end_to_end.wall_ns", 1632083),
    "bubble": ("layer", "end_to_end.host_launch_bubble_ns", 4894),
    "gap_bound": ("layer", "host_bubble.candidate_intervals_ns.0.0", 0),
    "tax": ("layer", "charges.0.implementation_fusion_tax_ns", 1),
    "degradation": ("layer", "end_to_end.uncalibrated_hardware_degradation_ns", 0),
    "window": ("layer", "source.window.stop", 3),
    "category": ("layer", "categories.0.activity_ns", 12),
    "delta": ("kimi", "charges.0.theory.delta_ns.2", -1),
    "reason": ("kimi", "charges.0.reason", "within_envelope"),
    "ledger_join": ("kimi", "charges.0.theory.jobs.0.0", 0),
    "alert": ("kimi_expand", "charges.0.premise_falsification_alert", False),
    "lost_alert": ("kimi_expand", "alerts", []),
    "unmeasured_price": ("fused_unsealed", "charges.0.theory.conservative_ns", 573667),
    "wrong_gap": ("fused_unsealed", "charges.0.theory.uncalibrated_lanes", ["eager_d2h_sync_ns"]),
}


def decision(kind: str) -> Record:
    if kind == "cast":
        return solve(cast_case())
    if kind == "screened":
        return solve(
            cast_case()
            | dict(hardware=dict(devices=2, sku=A5, hbm_bytes=4096), space=dict(prune=True))
        )
    if kind == "node":
        return solve(
            cast_case() | dict(envelope=dict(fabric_scope="d2d_intra_node", latency_quantile="p99"))
        )
    if kind == "routed":
        return solve(routed_case())
    if kind == "mixed":
        return solve(mixed_case())
    if kind == "dense":
        return solve_envelope(dense_case())
    if kind == "infeasible":
        return solve_envelope(dense_case() | dict(slo=dict(ttft_ns=100, tpot_ns=1)))
    return dict(reconcile_feature_trace(*capture(kind)))


def corrupt(kind: str) -> Record:
    case, path, change = CHANGES[kind]
    record = decision(case)
    link: object = record
    *prefix, last = path.split(".")
    for key in prefix:
        link = cast(list[object], link)[int(key)] if key.isdigit() else obj(link)[key]
    if last.isdigit():
        row = cast(list[object], link)
        assert row[int(last)] != change
        row[int(last)] = change
    else:
        target = obj(link)
        assert target[last] != change
        target[last] = change
    return record
