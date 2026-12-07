# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare collective traffic, exposed device intervals and host bubbles."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from math import isfinite
from statistics import median

from mindie_agent.contracts.reconciliation import (
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepSummary,
    Layer3CommDiff,
    Layer4HostBubbleDiff,
    ObservedCapturePair,
    ObservedKernelRecord,
    ObservedStepBundle,
    ReconciliationCollectiveKind,
)
from mindie_agent.profiler.sources.comm_normalize import decompose_cross_rank_entry_skew

from .classify import union_ns
from .op_align import predicted_collective

_NS_PER_US = 1_000
_BYTES_PER_US_PER_GBPS = 1_000
_ALLREDUCE_TRAVERSALS = 2
_DRIVER_WAIT_BIAS_US = 150

_CommKey = tuple[ReconciliationCollectiveKind, str, int]
_Interval = tuple[int, int]


def _predicted_key(kernel: ExpectedKernelSpec) -> _CommKey | None:
    group = kernel.collective
    if group is None or group.group_size <= 0 or (kernel.core_type != "HCCL" and kernel.link_bytes <= 0):
        return None
    kind = ("pcp_dcp" if kernel.spec_kind == "collective" and group.comm_axis in {"pcp", "dcp"}
            else predicted_collective(kernel))
    return (kind, group.fabric_tier, group.group_size) if kind else None


def _payload_bytes(row: ObservedKernelRecord, size: int) -> int | None:
    if row.payload_is_shard:
        return row.payload_bytes * size if row.payload_bytes is not None and size > 0 else None
    return row.payload_bytes


def _wire_bytes(row: ObservedKernelRecord, kind: ReconciliationCollectiveKind, size: int) -> Fraction | int | None:
    if row.wire_bytes is not None:
        return row.wire_bytes
    payload = _payload_bytes(row, size)
    if payload is None:
        return None
    if kind in {"pp_p2p", "direct_peer"}:
        return payload
    if size > 0 and kind in {"allreduce", "allgather", "reducescatter", "alltoall"}:
        traversals = _ALLREDUCE_TRAVERSALS if kind == "allreduce" else 1
        return Fraction(payload * traversals * (size - 1), size)
    return None


def _sum_measured(values: Iterable[Fraction | int | None]) -> float | None:
    measured = tuple(values)
    return float(sum(value for value in measured if value is not None)) if measured and None not in measured else None


def _peer_durations(row: ObservedKernelRecord) -> tuple[float, ...]:
    durations = row.rank_durations_us
    if len(durations) > 1 and all(isfinite(value) and value > 0 for value in durations):
        return durations
    return ()


def _compare(
    key: _CommKey, pred: Sequence[ExpectedKernelSpec], obs: Sequence[ObservedKernelRecord],
    pred_compute: list[_Interval], obs_compute: list[_Interval], hardware: ExpectedHardwareProfile,
    reported_exposed: float | None,
) -> Layer3CommDiff:
    kind, tier, size = key
    pred_intervals = [row.interval_ns for row in pred]
    obs_intervals = [row.interval_ns for row in obs]
    pred_total = union_ns(pred_intervals) / _NS_PER_US
    obs_total = union_ns(obs_intervals) / _NS_PER_US
    pred_exposed = (union_ns(pred_intervals + pred_compute) - union_ns(pred_compute)) / _NS_PER_US
    obs_exposed = reported_exposed
    if obs_exposed is None:
        obs_exposed = (union_ns(obs_intervals + obs_compute) - union_ns(obs_compute)) / _NS_PER_US
    pred_wire = sum(row.link_bytes for row in pred)
    obs_wire = _sum_measured(_wire_bytes(row, row.collective_kind or kind, size) for row in obs)
    payload = _sum_measured(_payload_bytes(row, size) for row in obs)
    peers = [_peer_durations(row) for row in obs]
    skew, rank_count = max(
        ((max(durations) / median(durations), len(durations))
         for row, durations in zip(obs, peers, strict=True)
         if durations and (not row.rank_csv_evidence or size <= 0 or len(durations) == size)),
        default=(None, None),
    )
    wire_est = entry_skew = None
    if any(peers):
        estimates = [
            decompose_cross_rank_entry_skew(row.duration_us, durations)
            for row, durations in zip(obs, peers, strict=True)
        ]
        # Group bandwidth uses additive per-call service. Wall overlap remains interval-based.
        wire_est = sum(wire for wire, _ in estimates)
        entry_skew = sum(skew_us for _, skew_us in estimates)
    service_us = obs_total if wire_est is None else wire_est
    return Layer3CommDiff(
        kind, tier, size, pred_wire, int(payload) if payload is not None else None,
        obs_wire / pred_wire if obs_wire is not None and pred_wire else None,
        pred_total, obs_total, pred_exposed, obs_exposed,
        1 - pred_exposed / pred_total if pred_total else 0.0,
        1 - obs_exposed / obs_total if obs_total else 0.0,
        pred_wire / (pred_total * _BYTES_PER_US_PER_GBPS) if pred_total else None,
        obs_wire / (service_us * _BYTES_PER_US_PER_GBPS) if obs_wire is not None and service_us else None,
        skew, next((bandwidth for fabric, bandwidth in hardware.link_bw_gbps_by_tier if fabric == tier), None), rank_count,
        wire_est_us=wire_est, entry_skew_us=entry_skew,
    )


def comm_diffs(
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...],
    alignment: Mapping[int, int], hardware: ExpectedHardwareProfile,
    observed_exposed_us: float,
) -> tuple[Layer3CommDiff, ...]:
    pred_groups: defaultdict[_CommKey, list[ExpectedKernelSpec]] = defaultdict(list)
    obs_groups: defaultdict[_CommKey, list[ObservedKernelRecord]] = defaultdict(list)
    obs_keys = {}
    pred_compute, obs_compute = [], []
    for index, kernel in enumerate(predicted):
        key = _predicted_key(kernel)
        if key is None:
            if kernel.core_type not in {"LAUNCH", "AICPU", "HCCL"}:
                pred_compute.append(kernel.interval_ns)
            continue
        pred_groups[key].append(kernel)
        if index in alignment:
            obs_keys[alignment[index]] = key
    for index, row in enumerate(observed):
        kind = row.collective_kind
        key = obs_keys.get(index)
        if key is None and kind is not None:
            key = (kind, row.fabric_tier or "none", row.group_size or 0)
        if key is not None:
            expected_kind, tier, size = key
            # Context parallelism is an axis from the plan. The capture labels the wire operation.
            obs_groups[expected_kind, row.fabric_tier or tier, row.group_size or size].append(row)
        elif row.family != "collective" and row.core_type not in {"LAUNCH", "AICPU", "HCCL"}:
            obs_compute.append(row.interval_ns)
    groups = pred_groups.keys() | obs_groups.keys()
    return tuple(_compare(key, pred_groups.get(key, []), obs_groups.get(key, []), pred_compute, obs_compute, hardware,
                          observed_exposed_us if key in obs_groups and len(obs_groups) == 1 else None)
                 for key in sorted(groups))


def _speedup(eager_us: float, graph_us: float) -> float | None:
    return eager_us / graph_us if graph_us else None


def host_bubble_diff(
    summary: ExpectedStepSummary, kernels: tuple[ExpectedKernelSpec, ...],
    bundle: ObservedStepBundle, pair: ObservedCapturePair | None,
) -> Layer4HostBubbleDiff:
    accounting = bundle.accounting
    intervals = [row.interval_ns for row in kernels if row.core_type != "LAUNCH"]
    busy_us = union_ns(intervals) / _NS_PER_US
    device = [row.interval_ns for row in bundle.kernels if row.core_type != "LAUNCH"]
    origin = bundle.trace_origin_ns
    if origin is None:
        origin = min((start for start, _ in device), default=0)
    end = origin + round(accounting.wall_span_us * _NS_PER_US)
    waits_on_device = [
        (max(origin, row.start_ns), min(end, row.start_ns + row.duration_ns))
        for row in bundle.non_kernel_records if row.record_kind == "event_wait" and row.duration_ns > 0
    ]
    exposed_wait_us = (union_ns(device + waits_on_device) - union_ns(device)) / _NS_PER_US
    waits = [row.wait_us for row in bundle.kernels if row.wait_us is not None]
    wait = median(waits) if waits else None
    pred_speedup = obs_speedup = None
    if pair is not None:
        if (pair.eager.capture_mode != "eager" or pair.aclgraph.capture_mode == "eager"
            or any((item.scope, item.rank, item.subgraph_ids) != (bundle.scope, bundle.rank, bundle.subgraph_ids)
                   for item in (pair.eager, pair.aclgraph))):
            raise ValueError("reconciliation_capture_pair_boundary_mismatch")
        pred_speedup = _speedup(pair.pred_eager_step_us, pair.pred_aclgraph_step_us)
        obs_speedup = _speedup(pair.eager.accounting.wall_span_us, pair.aclgraph.accounting.wall_span_us)
    return Layer4HostBubbleDiff(
        bundle.capture_mode, summary.step_span_us, accounting.wall_span_us, busy_us, accounting.busy_union_us,
        summary.exposed_host_bubble_us, max(0.0, accounting.uncovered_us - exposed_wait_us), accounting.largest_internal_bubble_us,
        accounting.underfeed_bubble_ratio, accounting.exposed_aicpu_us, wait, pred_speedup, obs_speedup,
        bundle.capture_mode != "eager" and wait is not None and wait > _DRIVER_WAIT_BIAS_US,
        summary.host_dispatch_work_us, accounting.host_dispatch_gap_us, exposed_wait_us,
    )
