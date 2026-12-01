# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare collective traffic and exposed device intervals by fabric tier."""

from collections import defaultdict
from fractions import Fraction
from statistics import median

from mindie_agent.sim.hub.roofline import _union
from mindie_agent.sim.ir import OccurrenceKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

from .contracts import CollectiveKind, Layer3CommDiff, ObservedKernel

_KINDS: dict[str, CollectiveKind] = {
    "allgather": "allgather", "allreduce": "allreduce", "reducescatter": "reducescatter",
    "alltoallv": "alltoallv", "alltoall": "alltoall", "moedistributedispatch": "mc2_dispatch",
    "mc2dispatch": "mc2_dispatch", "moedistributecombine": "mc2_combine", "mc2combine": "mc2_combine",
    "matmulallreduce": "matmul_allreduce", "sendrecv": "pp_p2p", "send": "pp_p2p", "recv": "pp_p2p",
    "broadcast": "broadcast", "directpeer": "direct_peer",
}
CommKey = tuple[CollectiveKind, str, int]
Interval = tuple[int, int]


def _collective(*labels: str) -> CollectiveKind | None:
    tokens = tuple(label.casefold().replace("_", "") for label in labels)
    return next((kind for token in tokens for name, kind in _KINDS.items() if token == name
                 or token.startswith((f"hcom{name}", f"hccl{name}", f"aclnn{name}"))), None)


def observed_collective(row: ObservedKernel) -> CollectiveKind | None:
    return row.collective_kind or _collective(row.kernel_type, row.name)


def _predicted_key(kernel: EvaluatedKernelReceipt, op: PhysicalKernelOp) -> CommKey | None:
    group = op.hccl_group
    if group is None or (kernel.core_type != "HCCL" and not kernel.link_bytes):
        return None
    if op.spec.kind == "collective":
        kind = "pcp_dcp" if op.spec.comm_axis in {"pcp", "dcp"} else _collective(op.spec.collective)
    else:
        kind = _collective(kernel.family, kernel.aclnn_symbol)
    return (kind, group.fabric_tier or kernel.fabric_tier, len(group.ranks)) if kind else None


def _wire_bytes(row: ObservedKernel, kind: CollectiveKind, size: int) -> Fraction | int | None:
    if row.wire_bytes is not None:
        return row.wire_bytes
    if row.payload_bytes is None:
        return None
    if kind == "pp_p2p":
        return row.payload_bytes
    if size > 0 and kind in {"allreduce", "allgather", "reducescatter", "alltoall"}:
        traversals = 2 if kind == "allreduce" else 1
        return Fraction(row.payload_bytes * traversals * (size - 1), size)
    return None


def _sum_measured(values) -> float | None:
    values = tuple(values)
    return float(sum(values)) if values and None not in values else None


def _compare(key: CommKey, pred, obs, pred_compute, obs_compute, hw, reported_exposed) -> Layer3CommDiff:
    kind, tier, size = key
    pred_intervals = [(round(row.start_us * 1000), round((row.start_us + row.duration_us) * 1000)) for row in pred]
    obs_intervals = [row.interval_ns for row in obs]
    pred_total = _union(pred_intervals) / 1000
    obs_total = _union(obs_intervals) / 1000
    pred_exposed = (_union(pred_intervals + pred_compute) - _union(pred_compute)) / 1000
    obs_exposed = (_union(obs_intervals + obs_compute) - _union(obs_compute)) / 1000 if reported_exposed is None else reported_exposed
    pred_wire = sum(row.link_bytes for row in pred)
    obs_wire = _sum_measured(_wire_bytes(row, kind, size) for row in obs)
    payload = _sum_measured(row.payload_bytes for row in obs)
    skew = [max(row.rank_durations_us) / median(row.rank_durations_us) for row in obs
            if len(row.rank_durations_us) > 1 and median(row.rank_durations_us) > 0]
    return Layer3CommDiff(
        kind, tier, size, pred_wire, int(payload) if payload is not None else None,
        obs_wire / pred_wire if obs_wire is not None and pred_wire else None,
        pred_total, obs_total, pred_exposed, obs_exposed,
        1 - pred_exposed / pred_total if pred_total else 0.0,
        1 - obs_exposed / obs_total if obs_total else 0.0,
        pred_wire / (pred_total * 1000) if pred_total else None,
        obs_wire / (obs_total * 1000) if obs_wire is not None and obs_total else None,
        max(skew, default=None), next((link.bw_gbps for link in hw.links if link.fabric_tier == tier), None),
    )


def comm_diffs(
    predicted: tuple[EvaluatedKernelReceipt, ...], physical: dict[OccurrenceKey, PhysicalKernelOp],
    observed: tuple[ObservedKernel, ...], alignment: dict[int, int], hw: ResolvedHardwareEnv,
    observed_exposed_us: float,
) -> tuple[Layer3CommDiff, ...]:
    pred_groups = defaultdict(list)
    obs_groups = defaultdict(list)
    obs_keys = {}
    pred_compute, obs_compute = [], []
    for index, kernel in enumerate(predicted):
        key = _predicted_key(kernel, physical[kernel.occurrence_key])
        if key is None:
            if kernel.core_type not in {"LAUNCH", "AICPU", "HCCL"}:
                pred_compute.append((round(kernel.start_us * 1000), round((kernel.start_us + kernel.duration_us) * 1000)))
            continue
        pred_groups[key].append(kernel)
        if index in alignment:
            obs_keys[alignment[index]] = key
    for index, row in enumerate(observed):
        kind = observed_collective(row)
        key = obs_keys.get(index)
        if key is not None or kind is not None:
            expected_kind, tier, size = key or (kind, "none", 0)
            obs_groups[row.collective_kind or expected_kind, row.fabric_tier or tier, row.group_size or size].append(row)
        elif row.core_type not in {"LAUNCH", "AICPU", "HCCL"}:
            obs_compute.append(row.interval_ns)
    groups = pred_groups.keys() | obs_groups.keys()
    return tuple(_compare(key, pred_groups.get(key, ()), obs_groups.get(key, ()), pred_compute, obs_compute, hw,
                          observed_exposed_us if key in obs_groups and len(obs_groups) == 1 else None)
                 for key in sorted(groups))
