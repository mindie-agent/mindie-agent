# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare exposed host bubbles and paired eager/ACLGraph timing."""

from dataclasses import replace
from statistics import median

from mindie_agent.sim.hub.roofline import _union
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, StepSummaryMetrics

from .contracts import CapturePair, Layer4HostBubbleDiff, ProfilerCapture


def _speedup(eager_us: float, graph_us: float) -> float | None:
    return eager_us / graph_us if graph_us else None


def host_bubble_diff(summary: StepSummaryMetrics, kernels: tuple[EvaluatedKernelReceipt, ...],
                     capture: ProfilerCapture, pair: CapturePair | None) -> Layer4HostBubbleDiff:
    accounting = capture.accounting
    intervals = [(round(row.start_us * 1000), round((row.start_us + row.duration_us) * 1000))
                 for row in kernels if row.core_type != "LAUNCH"]
    busy_us = _union(intervals) / 1000
    waits = [row.wait_us for row in capture.kernels if row.wait_us is not None]
    wait = median(waits) if waits else None
    pred_speedup = obs_speedup = None
    if pair is not None:
        if (pair.eager.capture_mode != "eager" or pair.aclgraph.capture_mode == "eager"
            or any((item.scope, item.rank, item.subgraph_ids) != (capture.scope, capture.rank, capture.subgraph_ids)
                   for item in (pair.eager, pair.aclgraph))):
            raise ValueError("reconciliation_capture_pair_boundary_mismatch")
        pred_speedup = _speedup(pair.pred_eager_step_us, pair.pred_aclgraph_step_us)
        obs_speedup = _speedup(pair.eager.accounting.wall_span_us, pair.aclgraph.accounting.wall_span_us)
    return Layer4HostBubbleDiff(
        capture.capture_mode, summary.step_span_us, accounting.wall_span_us, busy_us, accounting.busy_union_us,
        summary.exposed_host_bubble_us, accounting.uncovered_us, accounting.largest_internal_bubble_us,
        accounting.underfeed_bubble_ratio, accounting.exposed_aicpu_us, wait, pred_speedup, obs_speedup,
        capture.capture_mode != "eager" and wait is not None and wait > 150,
        summary.host_dispatch_work_us, accounting.host_dispatch_gap_us,
    )


def scoped_summary(summary: StepSummaryMetrics, kernels: tuple[EvaluatedKernelReceipt, ...],
                   span_us: float) -> StepSummaryMetrics:
    intervals = [(round(row.start_us * 1000), round((row.start_us + row.duration_us) * 1000))
                 for row in kernels if row.core_type != "LAUNCH"]
    return replace(summary, step_span_us=span_us, l_star_step_us=0.0, host_dispatch_work_us=0.0,
                   exposed_host_bubble_us=max(0.0, span_us - _union(intervals) / 1000))
