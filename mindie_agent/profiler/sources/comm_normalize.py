# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Normalize communication evidence without depending on a capture format."""

from collections.abc import Sequence
from dataclasses import replace
from math import isfinite
from re import IGNORECASE, compile

from mindie_agent.contracts.reconciliation import ObservedKernelRecord, ObservedNonKernelRecord

DEFAULT_HCCL_SHADOW_TOLERANCE_NS = 500
_WRAPPER_IDENTITY = compile(r"hcom_.*?_+([a-z0-9-]+)_([0-9]+)_[0-9]+_?", IGNORECASE)


def strip_hccl_aicpu_schedule_rows(
    rows: Sequence[ObservedKernelRecord], bundle_capture_sha256: str, rank: int,
) -> tuple[tuple[ObservedKernelRecord, ...], tuple[ObservedNonKernelRecord, ...]]:
    """Move HCCL scheduler shadows to the ledger while retaining their full intervals."""
    device = []
    ledger = []
    for row in rows:
        if row.family == "hccl_aicpu_schedule":
            start, end = row.interval_ns
            ledger.append(ObservedNonKernelRecord(
                "hccl_aicpu_schedule", row.name, row.capture_window_id or bundle_capture_sha256, rank, row.device_id,
                row.stream_id, row.task_id, row.event_gen, row.parent_edge_id, start, end - start,
            ))
        else:
            device.append(row)
    return tuple(device), tuple(ledger)


def parse_hccl_wrapper_identity(name: str) -> tuple[str, int | None]:
    """Read the group and operation sequence from the numbered HCCL name suffix."""
    match = _WRAPPER_IDENTITY.fullmatch(name.strip())
    return (match[1], int(match[2])) if match else ("", None)


def merge_hccl_aiv_wrapper_pair(wrapper: ObservedKernelRecord, child: ObservedKernelRecord) -> ObservedKernelRecord:
    """Use the paired AIV interval and carry wrapper telemetry and attribution onto it."""
    group = child.hccl_group_name or wrapper.hccl_group_name
    seq = child.hccl_op_seq if child.hccl_op_seq is not None else wrapper.hccl_op_seq
    if not group or seq is None:
        for label in (wrapper.name, wrapper.kernel_type, child.kernel_type, child.name):
            parsed_group, parsed_seq = parse_hccl_wrapper_identity(label)
            if parsed_seq is not None:
                group = group or parsed_group
                if seq is None:
                    seq = parsed_seq
                break
    payload = child if child.payload_bytes is not None else wrapper
    return replace(
        child,
        family=child.family or wrapper.family,
        collective_kind=child.collective_kind or wrapper.collective_kind,
        wait_us=child.wait_us if (child.wait_us or 0) > 0 else wrapper.wait_us,
        wire_bytes=child.wire_bytes if child.wire_bytes is not None else wrapper.wire_bytes,
        payload_bytes=payload.payload_bytes,
        payload_is_shard=payload.payload_is_shard,
        supporting_capture_sha256s=tuple(dict.fromkeys(
            (*child.supporting_capture_sha256s, *wrapper.supporting_capture_sha256s),
        )),
        hccl_group_name=group,
        hccl_op_seq=seq,
        fabric_tier=child.fabric_tier or wrapper.fabric_tier,
        group_size=child.group_size if child.group_size is not None else wrapper.group_size,
        rank_durations_us=child.rank_durations_us or wrapper.rank_durations_us,
        rank_csv_evidence=child.rank_csv_evidence if child.rank_durations_us else wrapper.rank_csv_evidence,
        parent_edge_id=child.parent_edge_id or wrapper.parent_edge_id,
        correlation_id=child.correlation_id or wrapper.correlation_id,
        region_id=child.region_id if child.region_id is not None else wrapper.region_id,
        step=child.step or wrapper.step,
        hccl_wrapper_capture_binding=(wrapper.capture_window_id, wrapper.stream_id, wrapper.task_id)
        if wrapper.capture_window_id and wrapper.stream_id >= 0 and wrapper.task_id >= 0
        else child.hccl_wrapper_capture_binding,
    )


def decompose_cross_rank_entry_skew(
    local_duration_us: float, rank_durations_us: Sequence[float],
) -> tuple[float, float]:
    """Estimate wire service from the fastest peer. Without valid peers, use local time."""
    if not rank_durations_us or any(not isfinite(value) or value <= 0 for value in rank_durations_us):
        return local_duration_us, 0.0
    wire_est_us = min(rank_durations_us)
    return wire_est_us, max(0.0, local_duration_us - wire_est_us)
