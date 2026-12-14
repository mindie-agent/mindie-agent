# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only JSON projections of an immutable modeling result.

[Role] Preserve integer-nanosecond accounting and independently replayed alternatives.
[Invariants] Projections never assign a gain to an unrun candidate, sum independent
  changes, or turn a hardware lower bound into a proposed execution time.
[Timeouts & Locks] Linear in the result. No shared state.
[Side-Effect Policy] No file writes, hardware lookups or calls into the simulator.
"""

from __future__ import annotations

import hashlib

from mindie_agent.sim.ir.modeling_contracts import (
    BoundSummary,
    FusionOpportunity,
    ModelingReport,
    OptimizationOpportunity,
)
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue

MODEL_SCHEMA = "mindie-sim.modeling/1"
_Opportunity = FusionOpportunity | OptimizationOpportunity


def _bound_payload(summary: BoundSummary, *, compact: bool) -> JsonObject:
    gaps = summary.gaps
    result: JsonObject = {
        "scope": summary.scope,
        "l_hw_global_ns": summary.l_hw_global_ns,
        "l_arch_practical_ns": summary.l_arch_practical_ns,
        "critical_path_ns": summary.critical_path_ns,
        "critical_task_count": len(summary.critical_task_ids),
        "realized_path_ns": summary.realized_path_ns,
        "gaps": {
            "capacity_ns": gaps.capacity_ns, "dependency_ns": gaps.dependency_ns,
            "contention_ns": gaps.contention_ns, "wait_ns": gaps.wait_ns,
        },
        "total_gap_ns": gaps.total_ns,
        "resource_count": len(summary.resources),
    }
    if not compact:
        result["resources"] = [
            {"resource": row.row_name, "capacity_source": row.capacity_source,
             "upper_evidence_ref": row.upper_evidence_ref,
             "hardware_ns": row.hardware_ns, "installed_ns": row.installed_ns}
            for row in summary.resources
        ]
        certificate = summary.farkas
        result["farkas"] = {
            "scale_d": certificate.scale_d, "lambda_num": list(certificate.lambda_num),
            "mu_num": list(certificate.mu_num), "lower_bound_ns": certificate.lower_bound_ns,
        }
        result["critical_task_ids"] = list(summary.critical_task_ids)
    return result


def fusion_key(item: FusionOpportunity) -> str:
    return hashlib.sha256("\0".join(kernel.value for kernel in item.kernel_ids).encode()).hexdigest()


def intervention_label(item: OptimizationOpportunity) -> str:
    if item.intervention == "compiled_plan":
        return item.kind.value
    return f"{item.kind.value} · {item.intervention}"


def _kind(item: _Opportunity) -> str:
    return "fusion" if isinstance(item, FusionOpportunity) else item.kind.value


def _gain(item: _Opportunity) -> JsonObject:
    return {
        "kind": _kind(item),
        "intervention": item.intervention if isinstance(item, OptimizationOpportunity) else "ub_residency",
        "before_ns": item.before_ns,
        "after_ns": item.after_ns,
        "delta_ns": item.before_ns - item.after_ns,
        "delta_ms": item.delta_ms,
    }


def _opportunity(item: _Opportunity, *, compact: bool) -> JsonObject:
    result = _gain(item)
    displayed = item.kernel_ids[:2] if compact else item.kernel_ids
    result["kernel_count"] = len(item.kernel_ids)
    result["kernel_ids"] = [key.value for key in displayed]
    if isinstance(item, FusionOpportunity):
        proof = item.proof
        result.update(
            difficulty=item.difficulty, launches_saved=item.launches_saved,
            eliminated_intermediate_hbm_bytes=proof.eliminated_intermediate_hbm_bytes,
        )
        if not compact:
            result["proof"] = {
                "pipeline_sram_fits": proof.pipeline_sram_fits,
                "double_buffered": proof.double_buffered,
                "l1_peak_bytes": proof.l1_peak_bytes,
                "l1_budget_bytes": proof.l1_budget_bytes,
                "ub_peak_bytes": proof.ub_peak_bytes,
                "ub_budget_bytes": proof.ub_budget_bytes,
                "parallelism_safe": proof.parallelism_safe,
                "active_parallelism": proof.active_parallelism,
                "respected_collective_boundaries": list(proof.respected_collective_boundaries),
                "varlen_seqlen_safe": proof.varlen_seqlen_safe,
                "supported_layouts": list(proof.supported_layouts),
                "pool_peaks": [
                    {"pool": name, "peak_bytes": peak, "budget_bytes": budget}
                    for name, peak, budget in proof.pool_peaks
                ],
            }
    return result


def ranked_opportunities(report: ModelingReport) -> tuple[_Opportunity, ...]:
    """Stable order by simulated saving on the same baseline."""
    def order(item: _Opportunity) -> tuple[int, str]:
        return item.after_ns, _kind(item)

    items: tuple[_Opportunity, ...] = (*report.fusion_opportunities, *report.optimization_opportunities)
    return tuple(sorted(items, key=order))


def _plugin_sections(items: tuple[_Opportunity, ...]) -> JsonObject:
    """Keep the three plugin entry keys, referencing only observed alternatives."""
    ranking: list[JsonValue] = []
    kernel_actions: list[JsonValue] = []
    codesign: list[JsonValue] = []
    for position, item in enumerate(items, 1):
        ranking.append({"rank": position, **_gain(item)})
        if isinstance(item, FusionOpportunity):
            codesign.append({
                "kind": "mega_fusion", "rank": position, "delta_ms": item.delta_ms,
                "eliminated_intermediate_hbm_bytes": item.proof.eliminated_intermediate_hbm_bytes,
                "launches_saved": item.launches_saved, "difficulty": item.difficulty,
            })
            kernel_actions.append({
                "category": "new_fused_kernel", "rank": position, "card_id": f"fusion-{fusion_key(item)[:12]}",
                "kernel": " + ".join(key.value for key in item.kernel_ids),
                "expected_gain_ms": item.delta_ms, "difficulty": item.difficulty,
            })
        else:
            codesign.append({"rank": position, **_gain(item)})
    return {
        "tiered_optimization_ladder": {"independent_replays": ranking},
        "codesign_opportunities": codesign,
        "kernel_actions": kernel_actions,
    }


def modeling_payload(report: ModelingReport, *, opportunity_limit: int | None = None) -> JsonObject:
    """Use a bounded opportunity prefix for compact, disk-free summaries."""
    compact = opportunity_limit is not None
    if opportunity_limit is not None and (type(opportunity_limit) is not int or opportunity_limit < 0):
        raise ValueError("modeling_invalid_opportunity_limit")
    ranked = ranked_opportunities(report)
    items = ranked[:opportunity_limit]
    limitations: list[JsonValue] = [
        "The hardware bound covers schedules of the issued work only.",
        "Deltas are independent simulated replays. Combining them requires a new replay.",
        "Attribution follows one terminal chain. Concurrent grants are counted once.",
    ]
    if report.fusion_evaluated < report.fusion_candidates or report.optimization_evaluated < report.optimization_candidates:
        limitations.append("Some candidates were not replayed. Their savings are unknown.")
    if not (report.fusion_evaluated or report.optimization_evaluated):
        limitations.append("No counterfactual replay was evaluated.")
    if compact:
        limitations.append("The compact projection omits event identities, row certificates and detailed SRAM proofs.")
    return {
        "schema": MODEL_SCHEMA, "primitive_table_sha256": report.primitive_table_sha256,
        "physical_plan_sha256": report.physical_plan_sha256, "origin_receipt_sha256": report.origin_receipt_sha256,
        "t_sim_ns": report.t_sim_ns,
        "attribution": {
            "by_resource_ns": {kind.value: value for kind, value in report.attribution.by_resource_ns if value},
            "interval_count": len(report.attribution.intervals),
        },
        "bounds": _bound_payload(report.bounds, compact=compact),
        "fusion_candidates": report.fusion_candidates, "fusion_evaluated": report.fusion_evaluated,
        "optimization_candidates": report.optimization_candidates,
        "optimization_evaluated": report.optimization_evaluated,
        "opportunity_count": len(ranked), "opportunities_truncated": len(items) != len(ranked),
        "fusion_opportunities": [_opportunity(item, compact=compact) for item in items if isinstance(item, FusionOpportunity)],
        "optimization_opportunities": [
            _opportunity(item, compact=compact) for item in items if isinstance(item, OptimizationOpportunity)
        ],
        "limitations": limitations,
        **_plugin_sections(items),
    }
