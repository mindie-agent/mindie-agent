# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Normalized Ascend collective and sampled-link evidence."""

from dataclasses import dataclass
from typing import Literal

CollectiveKind = Literal[
    "allreduce", "allgather", "reducescatter", "alltoallv", "alltoall", "broadcast", "send", "recv",
]


@dataclass(frozen=True, slots=True)
class Transit:
    transport: str
    bytes: int
    duration_ns: int
    reported_gb_s: float | None = None
    packet_bytes: int | None = None

    @property
    def gb_s(self) -> float | None:
        return self.bytes / self.duration_ns if self.duration_ns else None


@dataclass(frozen=True, slots=True)
class CollectiveMeasurement:
    kind: CollectiveKind
    operation: str
    communicator: str | None
    scope: str | None
    start_ns: int
    duration_ns: int
    wait_ns: int | None = None
    transits: tuple[Transit, ...] = ()
    payload_bytes: int | None = None
    payload_is_shard: bool = False
    wire_bytes: int | None = None
    launch_child_count: int = 0
    hccl_op_seq: int | None = None

    @property
    def end_ns(self) -> int:
        return self.start_ns + self.duration_ns


@dataclass(frozen=True, slots=True)
class SampledLink:
    scope: str
    sample: str
    source_rank: int
    peer_rank: int
    operation: str | None
    transit: Transit


@dataclass(frozen=True, slots=True)
class RankPlacement:
    rank_id: str
    device: int | None
    local_rank: int | None
    replica: int | None
    basis: str
