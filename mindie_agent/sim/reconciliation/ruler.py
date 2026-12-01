# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only reconciliation of one explicitly scoped profiler capture."""

from math import isclose
from statistics import mean

from mindie_agent.sim.ir import canonical_sha256
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan

from .comm_reconciler import comm_diffs
from .contracts import CapturePair, ProfilerCapture, ReconciliationReport
from .host_bubble_reconciler import host_bubble_diff, scoped_summary
from .layer_reconciler import (
    UNMAPPED,
    extra_regions,
    index_regions,
    region_diffs,
    region_for,
    region_kind,
)
from .op_reconciler import align_kernels, compare_op, error_percent, extra_op


def _p90(values: list[float]) -> float:
    values = sorted(values)
    position = (len(values) - 1) * 0.9
    lower = int(position)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)


def _select(receipt, plan, capture, scope, subgraph_ids):
    if scope not in {"model", "body", "subgraph"} or receipt.scope != scope or capture.scope != scope:
        raise ValueError("reconciliation_scope_mismatch")
    if bool(subgraph_ids) != (scope == "subgraph") or set(capture.subgraph_ids) != set(subgraph_ids):
        raise ValueError("reconciliation_subgraph_ids_mismatch")
    planned = dict(plan.kernels_by_rank)
    if capture.rank not in planned:
        raise ValueError(f"reconciliation_unknown_rank:{capture.rank}")
    physical = {op.occurrence_key: op for op in planned[capture.rank]}
    regions = {region.region_id: region for region in plan.semantic_regions}
    if set(subgraph_ids) - regions.keys():
        raise ValueError("reconciliation_unknown_subgraph_id")
    by_op = index_regions(plan.semantic_regions)
    membership = {key: region_for(op, by_op) for key, op in physical.items()}
    allowed = {key for key in physical if _in_scope(membership[key], scope, subgraph_ids, physical[key].family)}
    predicted = tuple(sorted((row for row in receipt.kernels if row.occurrence_key in allowed),
                             key=lambda row: row.start_us))
    return physical, regions, membership, predicted


def _in_scope(region, scope, subgraph_ids, family):
    if scope == "subgraph":
        return region is not None and region.region_id in subgraph_ids
    if scope == "body":
        if region is not None and region.layer >= 0:
            return True
        return (family not in {"embedding", "logits", "sampling"}
                and (region is None or region_kind(region) != "embedding_logits"))
    return True


def _op_diffs(predicted, observed, alignment, membership, hw):
    ops = []
    observed_regions = {}
    for index, pred in enumerate(predicted):
        region = membership[pred.occurrence_key]
        region_id = region.region_id if region is not None else UNMAPPED
        obs_index = alignment.get(index)
        if obs_index is not None:
            observed_regions[obs_index] = region_id
        ops.append(compare_op(pred, observed[obs_index] if obs_index is not None else None, region_id, hw))
    ops.extend(extra_op(observed[index], region) for index, region in extra_regions(observed, observed_regions).items())
    return tuple(ops)


def _flags(ops, regions, comms, host, fit_disjoint, pair, step_ape):
    tests = (
        (not fit_disjoint, "fit_evaluation_lineage_overlap"),
        (any(row.fuzzy_match for row in ops), "fuzzy_match"),
        (any(row.l_star_floor_breach for row in ops), "l_star_floor_breach"),
        (any(row.missing_pred_symbols for row in regions), "missing_in_silicon"),
        (any(row.extra_obs_kernels for row in regions), "extra_in_silicon"),
        (any(abs(row.pred_share_pct - row.obs_share_pct) > 5 for row in regions), "region_share_mismatch"),
        (any(row.wire_bytes_ratio is not None and not isclose(row.wire_bytes_ratio, 1) for row in comms),
         "collective_wire_bytes_mismatch"),
        (any(abs(row.pred_overlap_ratio - row.obs_overlap_ratio) > 0.05 for row in comms),
         "collective_overlap_mismatch"),
        (any(row.link_service_gbps is not None and row.obs_eff_busbw_gbps is not None
             and row.obs_eff_busbw_gbps > 1.05 * row.link_service_gbps for row in comms), "collective_bandwidth_conflict"),
        (host.suspected_driver_wait_bias, "driver_wait_bias_detected"),
        (pair is not None and pair.aclgraph.accounting.uncovered_us > pair.eager.accounting.uncovered_us,
         "aclgraph_host_bubble_regression"),
        (step_ape is not None and step_ape > 15, "step_error_exceeds_band"),
    )
    return tuple(flag for failed, flag in tests if failed)


def reconcile_four_layer(
    receipt: EvaluatedOriginReceipt, plan: PhysicalKernelPlan, capture: ProfilerCapture, *,
    scope: ReceiptScope, subgraph_ids: tuple[str, ...] = (), fit_capture_uris: tuple[str, ...],
    paired_captures: CapturePair | None = None,
) -> ReconciliationReport:
    """Compare a step receipt and its plan to an equivalently bounded capture on one rank."""
    plan_hash = canonical_sha256(plan)
    if receipt.physical_plan_sha256 != plan_hash or plan.hardware_env != receipt.hardware_env:
        raise ValueError("reconciliation_receipt_plan_mismatch")
    step_capture = receipt.step_capture_summary
    if step_capture is not None and step_capture.capture_mode != capture.capture_mode:
        raise ValueError("reconciliation_capture_mode_mismatch")
    hw = receipt.hardware_env
    physical, regions, membership, predicted = _select(receipt, plan, capture, scope, subgraph_ids)
    observed = tuple(sorted(capture.kernels, key=lambda row: row.start_ns))
    for row in observed:
        if row.region_id is not None and (row.region_id not in regions or not _in_scope(
            regions[row.region_id], scope, subgraph_ids, row.family,
        )):
            raise ValueError(f"reconciliation_observed_region_out_of_scope:{row.region_id}")
    alignment = align_kernels(predicted, physical, observed)
    ops = _op_diffs(predicted, observed, alignment, membership, hw)
    region_rows = region_diffs(ops, regions)
    comms = comm_diffs(predicted, physical, observed, alignment, hw, capture.accounting.exposed_comm_us)
    summary = receipt.summary
    if scope == "subgraph" and predicted:
        start = min(row.start_us for row in predicted)
        span = max(row.start_us + row.duration_us for row in predicted) - start
        summary = scoped_summary(summary, predicted, span)
    host = host_bubble_diff(summary, predicted, capture, paired_captures)
    step_ape, step_bias = error_percent(host.pred_step_span_us, host.obs_wall_span_us)
    op_apes = [row.ape_pct for row in ops if row.ape_pct is not None]
    fit_uris = set(fit_capture_uris)
    fit_digests = {uri.rsplit("/", 1)[-1] for uri in fit_uris}
    captures = (capture,) if paired_captures is None else (capture, paired_captures.eager, paired_captures.aclgraph)
    fit_disjoint = all(row.capture_sha256 not in fit_digests and row.capture_uri not in fit_uris for row in captures)
    flags = _flags(ops, region_rows, comms, host, fit_disjoint, paired_captures, step_ape)
    return ReconciliationReport(
        "mindie-sim.reconciliation-report/2", canonical_sha256(receipt), plan_hash, canonical_sha256(hw),
        scope, hw.canonical_sku, capture.driver_version, capture.capture_uri, capture.capture_sha256,
        fit_disjoint, ops, region_rows, comms, host, step_ape, step_bias,
        mean(op_apes) if op_apes else None, _p90(op_apes) if op_apes else None, flags,
    )
