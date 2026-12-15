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

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from math import isfinite
from re import IGNORECASE, compile
from typing import Literal

from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE,
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_W4A8,
)
from mindie_agent.contracts.communication import CollectiveKind
from mindie_agent.contracts.reconciliation import (
    ObservedKernelRecord,
    ObservedNonKernelRecord,
    ReconciliationCollectiveKind,
    classify_observed_kernel_signature,
)
from mindie_agent.core.ascend_communication import vendor_operation
from mindie_agent.core.trace_structure import CATEGORICAL_SAMPLER_KERNELS

from .events import ClockDomain, Event

DEFAULT_HCCL_SHADOW_TOLERANCE_NS = 500
CommEventRole = Literal["physical_comm", "hccl_aicpu_schedule_shadow", "non_comm"]

FUSED_QKV_ROTARY_KERNELS = frozenset({
    "split_qkv_rmsnorm_rope_kernel",
    "split_qkv_rmsnorm_rope_simt_kernel",
    "split_qkv_rmsnorm_mrope_kernel",
})
_WRAPPER_IDENTITY = compile(r"hcom_.*?_+([a-z0-9-]+)_([0-9]+)_[0-9]+_?", IGNORECASE)
_PP_DIRECTION = compile(
    r"(?:hccl|hcom_?)(?P<direction>send|recv|receive)(?:_+(?:[0-9]+(?:_[0-9]+)*|[a-z0-9-]+_[0-9]+_[0-9]+)?)?_?",
)
_NUMBERED_HCCL_AICPU_KERNEL = compile(r"hcom_[a-z0-9_]+_aicpukernel_[a-z0-9_-]+", IGNORECASE)
_COMM_TRANSPORTS = frozenset({"communication", "hccl", "hccs", "rdma", "roce", "pcie", "sio", "ub"})
_FUSED_FFN = frozenset(
    abi.casefold().removeprefix("aclnn")
    for abi in (DISPATCH_FFN_COMBINE, DISPATCH_FFN_COMBINE_BF16, DISPATCH_FFN_COMBINE_W4A8)
)


def pp_direction(*labels: str) -> Literal["send", "receive"] | None:
    """Read point-to-point direction from a host symbol, type, or numbered HCCL name."""
    for label in labels:
        if match := _PP_DIRECTION.fullmatch(label.strip().casefold()):
            return "send" if match["direction"] == "send" else "receive"
    return None


def classify_comm_event_role(
    name: str,
    op_type: str = "",
    core: str = "",
    table: str = "",
    transport: str = "",
) -> CommEventRole:
    """Identify physical communication and HCCL AICPU scheduler intervals."""
    family, collective = classify_observed_kernel_signature(name, op_type)
    if _NUMBERED_HCCL_AICPU_KERNEL.fullmatch(name.strip()):
        return "physical_comm"
    if family == "hccl_aicpu_schedule":
        return "hccl_aicpu_schedule_shadow"
    # The transport family also includes whole FFNs. Only an independent
    # communication record can expose their communication time.
    if (
        family == "moe_transport"
        and collective is None
        and table.strip().casefold() != "communication_op"
        and any(
            label.strip().rsplit(".", 1)[-1].casefold().removeprefix("aclnn").replace("_", "") in _FUSED_FFN
            for label in (name, op_type)
        )
    ):
        return "non_comm"
    if (
        family in {"collective", "moe_transport"}
        or collective is not None
        or pp_direction(op_type, name)
        or table.strip().casefold() == "communication_op"
        or core.strip().casefold() in {"hccl", "communication"}
        or (name.strip().casefold() == "aivkernel" and op_type.strip().casefold().startswith(("hcom", "hccl")))
    ):
        return "physical_comm"
    transport = transport.strip().casefold()
    if transport in _COMM_TRANSPORTS:
        return "physical_comm"
    if transport == "sdma":
        # SDMA also moves local memory. A transport tag alone cannot turn a compute or memcpy op into HCCL.
        if family == "sdma" and op_type.strip().casefold() == "sdma":
            family, _ = classify_observed_kernel_signature(name, "")
        if family in {"unknown", "sdma"} and not any(
            label.strip().casefold().removeprefix("aclrt").startswith("memcpy") for label in (name, op_type)
        ):
            return "physical_comm"
    return "non_comm"


def capture_compute_family(name: str, kernel_type: str) -> Literal["rotary", "sampling"] | None:
    """Resolve the exact captured compute labels that take precedence over collective inference."""
    labels = {name.strip().casefold(), kernel_type.strip().casefold()}
    if labels & FUSED_QKV_ROTARY_KERNELS:
        return "rotary"
    if labels & CATEGORICAL_SAMPLER_KERNELS:
        return "sampling"
    return None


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


CollectiveCallIdentity = tuple[CollectiveKind, str, str, int | str]


def collective_call_identity(
    operation: str, kind: CollectiveKind, communicator: str | None, sequence: int | None,
) -> CollectiveCallIdentity | None:
    """Require a communicator and per-call evidence before comparing peer durations."""
    parsed_group, parsed_seq = parse_hccl_wrapper_identity(operation)
    if sequence is not None and parsed_seq is not None and sequence != parsed_seq:
        return None
    group = (communicator or parsed_group).casefold()
    call: int | str | None = sequence if sequence is not None else parsed_seq
    if call is None:
        call = vendor_operation(operation)
    if group and call is not None:
        # Keep the encoded group even when an exporter supplies an external communicator name.
        return kind, group, parsed_group.casefold() or group, call
    return None


def hccl_wrapper_pairs(
    rows: Sequence[ObservedKernelRecord], *, endpoint_tolerance_ns: int = DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
) -> tuple[dict[int, int], set[int]]:
    """Match HCCL wrappers to unique AIV children by identity and endpoints.

    A nonzero tolerance also allows kind inference and cross-stream matches.
    """
    return _hccl_wrapper_pairs(rows, endpoint_tolerance_ns)


def match_hccl_wrapper_event_pairs(
    events: Sequence[Event], *, endpoint_tolerance_ns: int = DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
) -> tuple[dict[int, int], set[int]]:
    """Return wrapper-to-child indices and ambiguous wrapper indices in an event sequence.

    Matches stay within the same rank, capture, clock and device. A zero tolerance
    requires the same stream when the wrapper stream is known.
    """
    return _hccl_wrapper_pairs(events, endpoint_tolerance_ns)


_EventScope = tuple[str, int | None, str, str, ClockDomain]
_WrapperKey = tuple[str | _EventScope, int | str, str, ReconciliationCollectiveKind]


def _hccl_wrapper_pairs(
    rows: Sequence[ObservedKernelRecord | Event], endpoint_tolerance_ns: int,
) -> tuple[dict[int, int], set[int]]:
    wrappers: defaultdict[_WrapperKey, list[int]] = defaultdict(list)
    children: defaultdict[_WrapperKey, list[int]] = defaultdict(list)
    identities: dict[int, tuple[str, int | None]] = {}
    directions: dict[int, Literal["send", "receive"] | None] = {}
    for index, row in enumerate(rows):
        op_type = row.kernel_type if isinstance(row, ObservedKernelRecord) else row.op_type
        name, kernel_type = row.name.casefold(), op_type.casefold()
        kind = row.collective_kind if isinstance(row, ObservedKernelRecord) else None
        is_child = name == "aivkernel" and (
            kernel_type.startswith(("hcom", "hccl")) or (kernel_type in {"", "n/a"} and kind is not None)
        )
        is_wrapper = name.startswith("hcom") and "_aicpukernel" not in name
        if not (is_child or is_wrapper):
            continue
        direction = pp_direction(op_type) if is_child else pp_direction(op_type, row.name)
        if (
            kind is None
            and (endpoint_tolerance_ns or isinstance(row, Event))
            and capture_compute_family(row.name, op_type) is None
        ):
            family, kind = classify_observed_kernel_signature(row.name, op_type)
            if kind is None and family != "hccl_aicpu_schedule" and direction:
                kind = "pp_p2p"
        if kind is None:
            continue
        group, seq = parse_hccl_wrapper_identity(op_type if is_child else row.name)
        key: _WrapperKey
        if isinstance(row, ObservedKernelRecord):
            key = (row.capture_window_id, row.device_id, row.parent_edge_id, kind)
            group = row.hccl_group_name or group
            seq = row.hccl_op_seq if row.hccl_op_seq is not None else seq
        else:
            source = row.locator.get("source")
            # CSV adapters retain source IDs only for sampled rows but supply the locator on every row.
            capture = source if isinstance(source, str) and source else row.capture_id or row.source_id or ""
            scope = (row.rank_id, row.rank_index, row.source_kind, capture, row.clock)
            key = (scope, row.device_id, "", kind)
        (children if is_child else wrappers)[key].append(index)
        identities[index] = group, seq
        directions[index] = direction

    joined: dict[int, int] = {}
    ambiguous: set[int] = set()
    for key in wrappers.keys() & children.keys():
        ordered = sorted((rows[index].start_ns, index) for index in children[key])
        starts = [start for start, _ in ordered]
        options = {}
        for wrapper in wrappers[key]:
            row = rows[wrapper]
            start, stop = row.start_ns, _end_ns(row)
            direction = directions[wrapper]
            left = bisect_left(starts, start - endpoint_tolerance_ns)
            right = bisect_right(starts, start + endpoint_tolerance_ns)
            group, seq = identities[wrapper]
            options[wrapper] = [
                child for _, child in ordered[left:right]
                if abs(_end_ns(rows[child]) - stop) <= endpoint_tolerance_ns
                and (endpoint_tolerance_ns or row.stream_id in (-1, "", "-1", rows[child].stream_id))
                and (direction is None or directions[child] in (None, direction))
                and (not group or not identities[child][0] or identities[child][0] == group)
                and (seq is None or identities[child][1] in (None, seq))
            ]
        uses = Counter(child for matches in options.values() for child in matches)
        for wrapper, matches in options.items():
            if len(matches) == 1 and uses[matches[0]] == 1:
                joined[wrapper] = matches[0]
            elif matches:
                ambiguous.add(wrapper)
    return joined, ambiguous


def _end_ns(row: ObservedKernelRecord | Event) -> int:
    return row.interval_ns[1] if isinstance(row, ObservedKernelRecord) else row.end_ns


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
