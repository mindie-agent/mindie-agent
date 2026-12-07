# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decode Ascend communication measurements before binding them to a capture."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any

from mindie_agent.contracts.communication import (
    CollectiveKind,
    CollectiveMeasurement,
    SampledLink,
    Transit,
)

_MAX_SIDECAR_BYTES = 64 * 1024 * 1024
_US_NS = 1_000
_MS_NS = 1_000_000
_MB_BYTES = 1_000_000
COLLECTIVE_MATCH_NS = 1_000
_LAUNCH_CHILD = "hccllaunchaicpukernel"


@lru_cache(maxsize=4096)
def collective_kind(name: str) -> CollectiveKind | None:
    raw = name.casefold().split("@", 1)[0]
    prefixed = raw.startswith(("hcom", "hccl"))
    if prefixed:
        raw = raw[4:].replace("_", "")
    for kind in ("allreduce", "allgather", "reducescatter", "alltoallv",
                 "alltoall", "broadcast", "send", "recv"):
        if raw == kind or raw.startswith(kind + "_") or (prefixed and raw.startswith(kind)):
            return kind
    if prefixed and raw.startswith("receive"):
        return "recv"
    return None


def is_launch_child(name: str, *, core: str = "") -> bool:
    folded = name.casefold()
    return (
        folded == _LAUNCH_CHILD
        or (folded == "aivkernel" and core.casefold() in {"communication", "hccl"})
        or (folded.endswith("aicpukernel") and collective_kind(name) is not None)
    )


def vendor_operation(name: str) -> str | None:
    """Recognize per-call vendor IDs and reject names that only denote a kind."""
    operation = name.split("@", 1)[0]
    if collective_kind(operation) and re.search(r"_\d+_\d+_\d+$", operation):
        return operation
    return None


def _object(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected an object")
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate communication field or operation {key!r}")
        result[key] = value
    return result


def _load(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(_MAX_SIDECAR_BYTES + 1)
    if len(raw) > _MAX_SIDECAR_BYTES:
        raise ValueError("communication sidecar exceeds the byte limit")
    return _object(json.loads(raw, parse_float=Decimal, object_pairs_hook=_unique_pairs), path.name)


def _decimal(value: object, field: str) -> Decimal:
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{field}: expected a non-negative number") from exc
    if not number.is_finite() or number < 0:
        raise ValueError(f"{field}: expected a finite non-negative number")
    return number


def _scaled(value: object, unit: int, field: str) -> int:
    return round(_decimal(value, field) * unit)


def _optional_scaled(fields: Mapping[str, Any], name: str, unit: int = 1) -> int | None:
    value = fields.get(name)
    return _scaled(value, unit, name) if value is not None else None


def _transit(transport: str, fields: dict) -> Transit:
    size = _scaled(fields.get("Transit Size(MB)"), _MB_BYTES, "Transit Size(MB)")
    time = _scaled(fields.get("Transit Time(ms)"), _MS_NS, "Transit Time(ms)")
    rate = fields.get("Bandwidth(GB/s)")
    histogram = _object(fields.get("Size Distribution", {}), "Size Distribution")
    packets = 0
    for packet_size, counts in histogram.items():
        if not isinstance(counts, list) or len(counts) != 2 or type(counts[0]) is not int or counts[0] < 0:
            raise ValueError("Size Distribution: expected a packet count and transit duration")
        packets += _scaled(packet_size, _MB_BYTES, "packet size") * counts[0]
    return Transit(transport, size, time, float(_decimal(rate, "Bandwidth(GB/s)")) if rate is not None else None,
                   packets if histogram else None)


def _scoped_rows(doc: dict) -> Iterator[tuple[str, str, Any]]:
    for scope, value in doc.items():
        if not scope.casefold().startswith("step"):
            raise ValueError(f"{scope}: expected an Ascend communication step")
        categories = _object(value, scope)
        if not categories or categories.keys() - {"collective", "p2p"}:
            raise ValueError(f"{scope}: expected p2p or collective sections")
        for category, operations in categories.items():
            for name, fields in _object(operations, category).items():
                if name.casefold().split("@", 1)[0] != "total op info":
                    yield scope, name, fields


def read_communication(path: Path) -> tuple[CollectiveMeasurement, ...]:
    """Read operation totals. Vendor MB is decimal and converted exactly once."""
    doc = _load(path)
    if doc and all(key.casefold().startswith("step") for key in doc):
        rows = _scoped_rows(doc)
    else:
        rows = ((None, name, fields) for name, fields in doc.items()
                if name.casefold().split("@", 1)[0] != "total op info")
    result = []
    for scope, name, raw in rows:
        op, _, communicator = name.partition("@")
        kind = collective_kind(op)
        if kind is None:
            raise ValueError(f"{name}: unknown collective operation")
        fields = _object(raw, name)
        time = _object(fields.get("Communication Time Info"), "Communication Time Info")
        bandwidth = _object(fields.get("Communication Bandwidth Info", {}), "Communication Bandwidth Info")
        transits = tuple(_transit(transport, _object(link, transport)) for transport, link in bandwidth.items()
                         if transport.casefold() != "local")
        result.append(CollectiveMeasurement(
            kind, op, communicator or None, scope,
            _scaled(time.get("Start Timestamp(us)"), _US_NS, "Start Timestamp(us)"),
            _scaled(time.get("Elapse Time(ms)"), _MS_NS, "Elapse Time(ms)"),
            _optional_scaled(time, "Wait Time(ms)", _MS_NS),
            tuple(item for item in transits if item.bytes or item.duration_ns),
            payload_bytes=_optional_scaled(fields, "payload_bytes"),
            wire_bytes=_optional_scaled(fields, "wire_bytes"),
        ))
    return tuple(result)


def read_sampled_links(path: Path) -> tuple[SampledLink, ...]:
    """Read sampled matrix edges separately from operation totals."""
    links = []
    for scope, sample, edges in _scoped_rows(_load(path)):
        for edge, raw in _object(edges, sample).items():
            if not re.fullmatch(r"\d+-\d+", edge):
                raise ValueError(f"{edge}: expected a directed rank pair")
            source_rank, peer_rank = map(int, edge.split("-"))
            fields = _object(raw, edge)
            transport = fields.get("Transport Type")
            if not isinstance(transport, str) or not transport:
                raise ValueError(f"{edge}: missing Transport Type")
            operation = fields.get("Op Name")
            if operation is not None and not isinstance(operation, str):
                raise ValueError(f"{edge}: expected an operation name")
            links.append(SampledLink(scope, sample, source_rank, peer_rank, operation, _transit(transport, fields)))
    return tuple(links)


def trace_communication(events: Iterable[Mapping[str, Any]]) -> Iterator[CollectiveMeasurement]:
    """Decode vendor device collectives from an already bounded trace stream."""
    for event in events:
        if event.get("ph") != "X":
            continue
        args = _object(event.get("args", {}), "trace event args")
        name = event.get("name")
        if not isinstance(name, str):
            continue
        op, _, embedded_communicator = name.partition("@")
        kind = collective_kind(op)
        if kind is None:
            continue
        device = str(event.get("cat", "")).casefold().replace("_", " ")
        wire = _optional_scaled(args, "wire_bytes")
        payload = _optional_scaled(args, "payload_bytes")
        count = _optional_scaled(args, "count")
        if not (wire is not None or payload is not None or count is not None
                or device in {"hccl", "communication", "kernel", "ascend kernel", "device kernel", "npu kernel"}
                or "Task Type" in args and "Stream Id" in args):
            continue
        shard = False
        dtype = str(args.get("data_type", "")).casefold().removeprefix("dt_").removeprefix("hccl_data_type_")
        widths = {"int8": 1, "uint8": 1, "int16": 2, "fp16": 2, "float16": 2, "bfloat16": 2, "bf16": 2,
                  "int32": 4, "float32": 4, "fp32": 4, "int64": 8, "float64": 8}
        if payload is None and count is not None and dtype in widths:
            payload = count * widths[dtype]
            shard = kind in {"allgather", "reducescatter"}
            rank_size = _optional_scaled(args, "rank_size")
            if shard and rank_size:
                payload *= rank_size
                shard = False
        communicator = args.get("communicator", embedded_communicator or None)
        yield CollectiveMeasurement(
            kind, op, str(communicator) if communicator is not None else None, None,
            _scaled(event.get("ts"), _US_NS, "trace ts"), _scaled(event.get("dur"), _US_NS, "trace dur"),
            _optional_scaled(args, "wait_ns"), payload_bytes=payload, payload_is_shard=shard, wire_bytes=wire,
        )


def matching_intervals(
    start_ns: int, end_ns: int, windows: Sequence[tuple[int, int]],
) -> Iterator[tuple[int, int]]:
    if not windows:
        if end_ns > start_ns:
            yield start_ns, end_ns
        return
    for start, end in windows:
        left, right = max(start_ns, start), min(end_ns, end)
        if left < right:
            yield left, right
