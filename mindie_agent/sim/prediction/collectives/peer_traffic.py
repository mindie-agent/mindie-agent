# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit directed peer payloads for collective transport.

[Role] Parse immutable forward/transpose peer traffic declarations used by
  topology accounting and causal PairwiseGroup transport.
[Invariants] The index is physical-group-relative rank order. Uniform peers
  retain O(N) source totals and split only over off-diagonal peers. Matrix
  declarations retain only the supplied explicit cells. Transposed reads the
  reversed original cell; it never swaps stored row totals. All payloads are
  finite and nonnegative, and matrix diagonals carry no network traffic.
[Timeouts & Locks] Pure bounded arithmetic; no I/O, timers or locks.
[Side-Effect Policy] Immutable values; no filesystem, engine or global mutation.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.schema.common import ModelingError

_DIRECTIONS = frozenset({"forward", "transpose"})
_KINDS = frozenset({"uniform_peers", "matrix", "two_tier"})


def _number(value: JsonValue | None, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(reason)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(reason) from None
    if not math.isfinite(result) or result < 0:
        raise ValueError(reason)
    return result


@dataclass(frozen=True)
class PeerTraffic:
    """One physical group's declared directed payloads."""

    kind: str
    size: int
    values: tuple[float, ...]
    direction: str = "forward"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue], size: int) -> PeerTraffic:
        if (not isinstance(size, int) or isinstance(size, bool) or size < 1):
            raise ModelingError(f"peer_traffic_group_size_invalid:{size}")
        if not isinstance(raw, Mapping):
            raise ModelingError("peer_traffic_must_be_mapping")
        allowed = {"kind", "source_bytes", "payload_bytes", "ranks_per_node",
                   "intra_row_bytes", "inter_row_bytes", "intra_share",
                   "inter_share", "direction"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ModelingError(f"peer_traffic_unknown_field:{unknown[0]}")
        kind = raw.get("kind")
        if not isinstance(kind, str) or kind not in _KINDS:
            raise ModelingError(f"peer_traffic_kind_unsupported:{kind}")
        direction = raw.get("direction", "forward")
        if not isinstance(direction, str) or direction not in _DIRECTIONS:
            raise ModelingError(
                f"peer_traffic_direction_unsupported:{direction}")

        def values(items: JsonValue, label: str) -> tuple[float, ...]:
            if not isinstance(items, (list, tuple)) or len(items) != size:
                raise ModelingError(f"peer_traffic_{label}_shape_invalid:{size}")
            return tuple(_number(value, f"peer_traffic_{label}_value_invalid:{value}")
                         for value in items)

        try:
            if kind == "uniform_peers":
                if "payload_bytes" in raw:
                    raise ModelingError(
                        "peer_traffic_uniform_peers_forbids_payload_bytes")
                if "source_bytes" not in raw:
                    raise ModelingError("peer_traffic_source_bytes_required")
                source = values(raw["source_bytes"], "source_bytes")
                if size == 1 and any(source):
                    raise ModelingError(
                        "peer_traffic_singleton_requires_zero_source_bytes")
                return cls(kind, size, source, direction)

            if kind == "two_tier":
                if "payload_bytes" in raw:
                    raise ModelingError("peer_traffic_two_tier_forbids_dense_fields")
                rpn = raw.get("ranks_per_node")
                if not isinstance(rpn, int) or isinstance(rpn, bool) or not 1 <= rpn <= size:
                    raise ModelingError(f"peer_traffic_ranks_per_node_invalid:{rpn}")
                if "source_bytes" in raw:
                    source = values(raw["source_bytes"], "source_bytes")
                    if size == 1 and any(source):
                        raise ModelingError("peer_traffic_singleton_requires_zero_source_bytes")
                    intra_s = _number(raw.get("intra_share", 0.0), "peer_traffic_intra_share_invalid")
                    inter_s = _number(raw.get("inter_share", 0.0), "peer_traffic_inter_share_invalid")
                    if any(source) and rpn == 1 and intra_s:
                        raise ModelingError("peer_traffic_two_tier_singleton_node_forbids_intra_bytes")
                    if any(source) and size <= rpn and inter_s:
                        raise ModelingError("peer_traffic_two_tier_single_node_forbids_inter_bytes")
                    return cls(kind, size, (float(rpn), intra_s, inter_s, *source), direction)
                intra = _number(raw.get("intra_row_bytes"), "peer_traffic_intra_row_bytes_invalid")
                inter = _number(raw.get("inter_row_bytes"), "peer_traffic_inter_row_bytes_invalid")
                if rpn == 1 and intra:
                    raise ModelingError("peer_traffic_two_tier_singleton_node_forbids_intra_bytes")
                if size <= rpn and inter:
                    raise ModelingError("peer_traffic_two_tier_single_node_forbids_inter_bytes")
                return cls(kind, size, (float(rpn), intra, inter), direction)

            if "source_bytes" in raw:
                raise ModelingError("peer_traffic_matrix_forbids_source_bytes")
            rows = raw.get("payload_bytes")
            if not isinstance(rows, (list, tuple)) or len(rows) != size:
                raise ModelingError(f"peer_traffic_matrix_shape_invalid:{size}")
            cells = []
            for source_index, row in enumerate(rows):
                if not isinstance(row, (list, tuple)) or len(row) != size:
                    raise ModelingError(
                        f"peer_traffic_matrix_shape_invalid:{size}")
                for destination, value in enumerate(row):
                    cell = _number(
                        value,
                        f"peer_traffic_payload_value_invalid:{value}")
                    if source_index == destination and cell:
                        raise ModelingError(
                            f"peer_traffic_diagonal_must_be_zero:{source_index}")
                    cells.append(cell)
            return cls(kind, size, tuple(cells), direction)
        except ModelingError:
            raise
        except ValueError as error:
            raise ModelingError(str(error)) from None

    def _index(self, index: int, label: str) -> int:
        if (not isinstance(index, int) or isinstance(index, bool)
                or not 0 <= index < self.size):
            raise ModelingError(f"peer_traffic_{label}_index_invalid:{index}")
        return index

    def payload(self, source_index: int, destination_index: int) -> float:
        """Useful bytes from one physical-group-relative source to destination."""
        source = self._index(source_index, "source")
        destination = self._index(destination_index, "destination")
        if source == destination or self.size == 1:
            return 0.0
        forward = self.direction == "forward"
        if self.kind == "uniform_peers":
            owner = source if forward else destination
            return self.values[owner] / (self.size - 1)
        if self.kind == "two_tier":
            rpn = int(self.values[0])
            orig_src = source if forward else destination
            if len(self.values) == 3 + self.size:
                row_b = self.values[3 + orig_src]
                intra_row = row_b * self.values[1]
                inter_row = row_b * self.values[2]
            else:
                intra_row, inter_row = self.values[1], self.values[2]
            node_peers = min(rpn, self.size - (orig_src // rpn) * rpn)
            if (source // rpn) == (destination // rpn):
                return intra_row / (node_peers - 1) if node_peers > 1 else 0.0
            inter_peers = self.size - node_peers
            return inter_row / inter_peers if inter_peers > 0 else 0.0
        original_source, original_destination = (
            (source, destination) if forward else (destination, source))
        return self.values[original_source * self.size + original_destination]

    def row_total(self, source_index: int) -> float:
        """Total off-diagonal useful bytes sent by one forward/transpose source."""
        source = self._index(source_index, "source")
        if self.size == 1:
            return 0.0
        if self.kind == "uniform_peers":
            if self.direction == "forward":
                return self.values[source]
            return (math.fsum(value for index, value in enumerate(self.values)
                              if index != source) / (self.size - 1))
        if self.kind == "two_tier":
            if self.direction == "transpose":
                return math.fsum(
                    self.payload(source, destination)
                    for destination in range(self.size)
                    if destination != source
                )
            rpn = int(self.values[0])
            node_peers = min(rpn, self.size - (source // rpn) * rpn)
            if len(self.values) == 3 + self.size:
                row_b = self.values[3 + source]
                intra = row_b * self.values[1] if node_peers > 1 else 0.0
                inter = row_b * self.values[2] if self.size > node_peers else 0.0
                return intra + inter
            intra = self.values[1] if node_peers > 1 else 0.0
            inter = self.values[2] if self.size > node_peers else 0.0
            return intra + inter
        if self.direction == "forward":
            return math.fsum(
                self.values[source * self.size + destination]
                for destination in range(self.size) if destination != source)
        return math.fsum(
            self.values[original_source * self.size + source]
            for original_source in range(self.size)
            if original_source != source)

    def transposed(self) -> PeerTraffic:
        """Read the reversed original cell without materializing a dense uniform."""
        return PeerTraffic(
            self.kind, self.size, self.values,
            "transpose" if self.direction == "forward" else "forward",
        )


def _declared_peer_traffic(
    metadata: Mapping[str, JsonValue | Mapping[str, JsonValue]], size: int,
) -> PeerTraffic | None:
    match metadata:
        case {"peer_traffic": Mapping() as traffic}:
            return PeerTraffic.from_mapping(traffic, size)
        case {"peer_traffic": _}:
            raise ModelingError("peer_traffic_must_be_mapping")
    return None


def _peer_totals_match(actual: float, declared: float) -> bool:
    return math.isclose(actual, declared, abs_tol=1e-9, rel_tol=1e-12)


def _peer_declared_volume(peer: PeerTraffic, metadata: Mapping[str, JsonValue], index: int) -> float:
    """A representative source invocation may declare the whole-group mean."""
    match metadata:
        case {"peer_volume_basis": declared}:
            basis = declared
        case _:
            basis = "per_rank"
    if basis == "per_rank":
        return peer.row_total(index)
    if basis == "group_mean":
        return math.fsum(peer.row_total(i) for i in range(peer.size)) / peer.size
    raise ModelingError(f"peer_traffic_volume_basis_unknown:{basis}")
