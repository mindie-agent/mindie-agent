# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Classify production viability from measured shape and resource constraints."""

from __future__ import annotations

import math

from mindie_agent.contracts.ir.types import Phase
from mindie_agent.sim.ir.feature_plan import CaptureBoundaryPolicy, EngineFeatureEssenceIR
from mindie_agent.sim.ir.total_values import Metric, scalar_present
from mindie_agent.sim.ir.workload_distribution import (
    FeatureProductionViability,
    ProductionViabilityKind,
    WorkloadMode,
)
from mindie_agent.sim.workload.prefix_cache import PrefixCacheLookup

__all__ = ["evaluate_feature_production_viability"]


def evaluate_feature_production_viability(
    feature_id: str, *, workload_mode: WorkloadMode, phase: Phase,
    capture: CaptureBoundaryPolicy | EngineFeatureEssenceIR | None = None,
    aclgraph_pad_waste_pct: float = 0.0, graph_fallback_rate_pct: float = 0.0,
    shape_variance_cv: float = 0.0, moe_routing_skew: float = 1.0,
    dcp_topk_recall: float | None = None, sparse_indexer_recall_floor: float | None = None,
    hybrid_prefix_reuse: bool = False, prefix_lookup: PrefixCacheLookup | None = None,
    hbm_headroom_bytes: int | None = None, max_padding_waste_pct: float = 20.0,
    max_graph_fallback_rate_pct: float = 10.0, max_shape_variance_cv: float = .25,
    max_moe_routing_skew: float = 1.5,
) -> FeatureProductionViability:
    """Classify one feature for a phase. MoE skew is peak load divided by mean load.

    Padding and fallback are percentages on a 0–100 scale. Recall and its floor
    are fractions. Capture metrics apply to the feature and phase being assessed.
    """
    if isinstance(capture, EngineFeatureEssenceIR):
        engine = capture
        capture_policy = engine.capture
    else:
        engine = None
        capture_policy = capture or CaptureBoundaryPolicy()
    if sparse_indexer_recall_floor is None:
        sparse_indexer_recall_floor = engine.fusions.sparse_indexer_recall_floor if engine else .99
    if (any(not 0 <= value <= 100 for value in (
            aclgraph_pad_waste_pct, graph_fallback_rate_pct, max_padding_waste_pct, max_graph_fallback_rate_pct,
        )) or any(not math.isfinite(value) or value < 0 for value in (shape_variance_cv, max_shape_variance_cv))
            or any(not math.isfinite(value) or value < 1 for value in (moe_routing_skew, max_moe_routing_skew))
            or not 0 <= sparse_indexer_recall_floor <= 1
            or (dcp_topk_recall is not None and not 0 <= dcp_topk_recall <= 1)):
        raise ValueError("invalid_physical_viability_measurement")

    mode = next((mode for p, mode in reversed(capture_policy.mode_by_phase) if p == phase), capture_policy.mode)
    if phase == "prefill":
        bucket_sets = tuple(bucket for bucket in capture_policy.bucket_sets if bucket.units in {"tokens", "requests"})
    elif phase == "decode":
        bucket_sets = tuple(bucket for bucket in capture_policy.bucket_sets if bucket.units in {"requests", "verify_slots"})
    else:
        bucket_sets = capture_policy.bucket_sets
    fixed_buckets = any(
        not bucket.allow_ragged and (bucket.buckets or bucket.shape_signature_buckets
                                    or bucket.padding in {"fixed_bucket_list", "pad_to_max_batch"})
        for bucket in bucket_sets
    )

    capture_limits: list[str] = []
    if mode != "eager":
        if aclgraph_pad_waste_pct > max_padding_waste_pct:
            capture_limits.append("capture_padding_waste")
        if graph_fallback_rate_pct > max_graph_fallback_rate_pct:
            capture_limits.append("capture_fallback_rate")
        if (shape_variance_cv > max_shape_variance_cv and (phase in {"prefill", "mixed"} or not bucket_sets)
                and not any(bucket.allow_ragged for bucket in bucket_sets)):
            capture_limits.append("capture_shape_variance")

    reasons = list(capture_limits)
    if moe_routing_skew > max_moe_routing_skew:
        reasons.append("moe_routing_skew")
    if dcp_topk_recall is not None and dcp_topk_recall < sparse_indexer_recall_floor:
        reasons.append("sparse_indexer_recall_below_floor")
    if dcp_topk_recall is None and engine and engine.fusions.sparse_indexer_topk:
        reasons.append("sparse_indexer_recall_unmeasured")
    if hybrid_prefix_reuse and (
        prefix_lookup is None or not prefix_lookup.hit_pages or prefix_lookup.rejection_reason is not None
        or not prefix_lookup.recurrent_snapshots or any(
            snapshot.token_boundary != prefix_lookup.first_replayed_token
            for snapshot in prefix_lookup.recurrent_snapshots
        )
    ):
        reasons.append("hybrid_prefix_recurrent_snapshot_unavailable")
    if hbm_headroom_bytes is not None and hbm_headroom_bytes <= 0:
        reasons.append("hbm_headroom_exhausted")

    viability: ProductionViabilityKind = "production_ready"
    if workload_mode == "ideal_fixed":
        viability = "fixed_length_benchmark_only"
        reasons.insert(0, "ideal_fixed_workload")
    elif phase == "prefill" and fixed_buckets and any(
        limit in capture_limits for limit in ("capture_padding_waste", "capture_fallback_rate")
    ):
        viability = "fixed_length_benchmark_only"
    elif reasons:
        viability = "conditional_variable_length"
    return FeatureProductionViability(
        feature_id, viability, aclgraph_pad_waste_pct, graph_fallback_rate_pct,
        shape_variance_cv, ", ".join(reasons) or "physical_constraints_satisfied",
        (scalar_present(dcp_topk_recall) if dcp_topk_recall is not None
         else Metric.unobserved() if engine and engine.fusions.sparse_indexer_topk else Metric.not_applicable()),
    )
