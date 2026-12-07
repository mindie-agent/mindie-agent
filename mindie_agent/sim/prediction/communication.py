# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Message-level useful and physical wire accounting.

[Role] Keep collective message boundaries when expanding physical transactions.
[Invariants] Granules and framing belong to a declared link, never a model name.
  Rounding happens per message before aggregation; each hop reframes its useful
  payload independently. No transaction declaration retains continuous bytes.
[Timeouts & Locks] Pure bounded arithmetic; no packet or iteration history.
[Side-Effect Policy] Immutable records; no I/O or engine mutation.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from mindie_agent.sim.schema.hardware_links import MessageFlow as MessageFlow


class _ResourceWork(TypedDict):
    useful_bytes: float
    wire_bytes: float
    transactions: int | None
    transaction_payload_bytes: NotRequired[int]
    transaction_wire_bytes: NotRequired[int]


class _CommunicationReport(TypedDict):
    boundary: str
    useful_bytes: float
    routed_useful_bytes: float
    wire_bytes: float
    capacity_byte_service: float
    resource_boundary: str
    messages: int
    setup_ms: float
    path_latency_ms: float
    useful_bytes_by_rank: dict[str, float]
    resources: dict[str, _ResourceWork]


@dataclass(frozen=True)
class RoutedHop:
    resource: str
    useful_bytes: float
    wire_bytes: float
    transactions: int | None
    transaction_frame: tuple[int, int] | None
    latency_ms: float
    additional_resources: tuple[str, ...] = ()

    @property
    def demand(self) -> dict[str, float]:
        """One transmission simultaneously occupies all path capacities."""
        return {name: self.wire_bytes for name in (self.resource, *self.additional_resources)}


@dataclass(frozen=True)
class RoutedMessage:
    flow: MessageFlow
    hops: tuple[RoutedHop, ...]


@dataclass(frozen=True)
class CommunicationWork:
    """One replica's sending ranks; routed totals count every physical hop."""

    useful_by_rank: Mapping[int, float]
    useful_by_resource: Mapping[str, float]
    wire_by_resource: Mapping[str, float]
    transactions_by_resource: Mapping[str, int | None]
    transaction_frames: Mapping[str, tuple[int, int]]
    messages: int
    setup_ms: float
    routed_useful_bytes: float = 0
    physical_wire_bytes: float = 0
    path_latency_ms: float = 0.0

    def to_dict(self) -> _CommunicationReport:
        resources: dict[str, _ResourceWork] = {}
        for name, wire in self.wire_by_resource.items():
            row: _ResourceWork = {
                "useful_bytes": self.useful_by_resource[name],
                "wire_bytes": wire,
                "transactions": self.transactions_by_resource[name],
            }
            if name in self.transaction_frames:
                row["transaction_payload_bytes"], row["transaction_wire_bytes"] = self.transaction_frames[name]
            resources[name] = row
        return {
            "boundary": "sending_ranks_in_replica",
            "useful_bytes": sum(self.useful_by_rank.values()),
            "routed_useful_bytes": self.routed_useful_bytes,
            "wire_bytes": self.physical_wire_bytes,
            "capacity_byte_service": sum(self.wire_by_resource.values()),
            "resource_boundary": "simultaneous_capacity_demands_not_additional_transmissions",
            "messages": self.messages,
            "setup_ms": self.setup_ms,
            "path_latency_ms": self.path_latency_ms,
            "useful_bytes_by_rank": {str(rank): value for rank, value in self.useful_by_rank.items()},
            "resources": resources,
        }
