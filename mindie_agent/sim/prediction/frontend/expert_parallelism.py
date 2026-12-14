# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Size logical expert-parallel exchange traffic from declared routes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from typing import TYPE_CHECKING, SupportsFloat, SupportsIndex

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CommunicatorId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract, PeerTraffic, PeerTrafficRow
from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

if TYPE_CHECKING:
    from typing import NotRequired, Protocol, TypedDict

    from mindie_agent.sim.ir.leaf_linkage import TokenRouteWitness
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.stack import StackValue

    class _Transport(Protocol):
        @property
        def eplb_peak_to_avg(self) -> float: ...

    class _ExchangeOptions(TypedDict):
        eplb: float
        ep_alltoall: bool
        overlap: float
        ranks_per_node: int
        ep: NotRequired[int]

    _PeerMatrix = tuple[tuple[float, ...], ...]
    _TrafficValue = StackValue | Mapping[str, "_TrafficValue"] | Sequence["_TrafficValue"]


_UPSTREAM_SOURCE_REV = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/token_dispatcher.py",
        source_sha256="6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/moe_comm_method.py",
        source_sha256="b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
    ),
)

EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_PEER_TRAFFIC = PeerTraffic()

_NO_EP_OVERLAP = 0.0
_VOLUME_EPS = 1e-12
_INT_ROW_TOL = 1e-9
_EXPLICIT_ROUTING_BASES = frozenset({
    "explicit_token_routing_integer",
    "source_force_eplb_masked_integer_counts",
})

def _hypergeometric_node_hit_prob(total_items: int, node_items: int, top_k: int) -> float:
    """Exact P(at least one of top_k distinct draws hits a node of size node_items)."""
    k = max(0, int(top_k))
    if k <= 0 or node_items <= 0 or total_items <= 0:
        return 0.0
    other = total_items - node_items
    if k > other or total_items <= node_items:
        return 1.0
    return 1.0 - (math.comb(other, k) / math.comb(total_items, k))


def _rank_expert_counts(ep: int, num_experts: int | None = None) -> tuple[list[int], int]:
    """Return ``(rank_experts, total_experts)`` matching contiguous ``expert_slot_plan``."""
    size = int(ep)
    total_e = int(num_experts) if (num_experts is not None and int(num_experts) > 0) else size
    if total_e == size:
        return [1] * size, total_e
    base, rem = divmod(total_e, size)
    return [base + (1 if r < rem else 0) for r in range(size)], total_e


def _node_rank_and_expert_sizes(
    ep: int, ranks_per_node: int, num_experts: int | None = None,
) -> tuple[list[int], list[int], int]:
    """Return (rank_sizes_per_node, expert_counts_per_node, total_experts)."""
    rpn = max(1, min(int(ep), int(ranks_per_node)))
    nodes = max(1, math.ceil(int(ep) / rpn))
    rank_sizes = [min(rpn, int(ep) - idx * rpn) for idx in range(nodes)]
    rank_experts, total_e = _rank_expert_counts(ep, num_experts=num_experts)
    if total_e == int(ep):
        return rank_sizes, list(rank_sizes), total_e
    node_experts: list[int] = []
    offset = 0
    for size in rank_sizes:
        node_experts.append(sum(rank_experts[offset:offset + size]))
        offset += size
    return rank_sizes, node_experts, total_e


def _expected_remote_nodes_hit(
    ep: int, ranks_per_node: int, top_k: int, *, num_experts: int | None = None,
) -> float:
    """Expected distinct remote nodes hit per token under uniform top-k expert draws."""
    if ep <= 1 or top_k <= 0:
        return 0.0
    rank_sizes, node_experts, total_e = _node_rank_and_expert_sizes(
        ep, ranks_per_node, num_experts=num_experts,
    )
    if len(rank_sizes) <= 1:
        return 0.0
    hit_probs = [_hypergeometric_node_hit_prob(total_e, e_n, top_k) for e_n in node_experts]
    total_hit = math.fsum(hit_probs)
    return math.fsum(
        (size / float(ep)) * (total_hit - prob)
        for size, prob in zip(rank_sizes, hit_probs, strict=True)
    )


def _expected_intra_hops_per_assignment(
    ep: int, ranks_per_node: int, *, num_experts: int | None = None,
) -> float:
    """Exact probability an assignment requires an intra-node hop across (possibly uneven) nodes."""
    if ep <= 1:
        return 0.0
    rank_sizes, node_experts, total_e = _node_rank_and_expert_sizes(
        ep, ranks_per_node, num_experts=num_experts,
    )
    if total_e <= 0:
        return 0.0
    return math.fsum(
        (float(e_n) / float(total_e)) * (float(s_n - 1) / float(s_n))
        for s_n, e_n in zip(rank_sizes, node_experts, strict=True)
        if s_n > 1
    )


def _validate_eplb(value: JsonValue | tuple[str, ...]) -> float:
    try:
        if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
            raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("eplb_peak_to_avg_invalid") from exc
    if not math.isfinite(result) or result < 1.0:
        raise ModelingError("eplb_peak_to_avg_must_be_at_least_one")
    return result


def _validate_overlap(value: JsonValue | tuple[str, ...]) -> float:
    try:
        if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
            raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("ep_overlap_ratio_invalid") from exc
    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise ModelingError("ep_overlap_ratio_must_be_in_0_1")
    return result


def ep_group_exchange_volume(tokens: float, hidden_size: int, top_k: int, *,
                        ep: int, ranks_per_node: int, dtype_bytes_val: float,
                        eplb_peak_to_avg: float = 1.0,
                        num_experts: int | None = None) -> float:
    """Inter-node group volume with exact hypergeometric remote-node deduplication."""
    ratio = _validate_eplb(eplb_peak_to_avg)
    rpn = max(1, int(ranks_per_node))
    nodes = max(1, math.ceil(ep / rpn))
    if nodes <= 1 or ep <= 1 or tokens <= 0:
        return 0.0
    expected_remote = _expected_remote_nodes_hit(
        ep, rpn, top_k, num_experts=num_experts,
    )
    return (float(tokens) * float(hidden_size) * float(dtype_bytes_val)
            * expected_remote * ratio)


def ep_intra_node_volume(tokens: float, hidden_size: int, top_k: int, *,
                        ep: int, ranks_per_node: int, dtype_bytes_val: float,
                        eplb_peak_to_avg: float = 1.0,
                        num_experts: int | None = None) -> float:
    """Intra-node scatter volume across (possibly uneven) node groups."""
    ratio = _validate_eplb(eplb_peak_to_avg)
    if ep <= 1 or tokens <= 0:
        return 0.0
    hop_prob = _expected_intra_hops_per_assignment(
        ep, ranks_per_node, num_experts=num_experts,
    )
    if hop_prob <= 0.0:
        return 0.0
    return (float(tokens) * float(hidden_size) * float(dtype_bytes_val)
            * float(top_k) * hop_prob * ratio)


def standard_alltoall_volume(tokens: float, hidden_size: int, top_k: int, *,
                             ep: int, dtype_bytes_val: float,
                             eplb_peak_to_avg: float = 1.0) -> float:
    """Flat AllToAll assignment volume with a uniform remote fraction."""
    ratio = _validate_eplb(eplb_peak_to_avg)
    if ep <= 1 or tokens <= 0:
        return 0.0
    return (float(tokens) * float(hidden_size) * float(dtype_bytes_val)
            * float(top_k) * (float(ep - 1) / float(ep)) * ratio)


def resolve_exchange_options(
    runtime: Software | None, transport: _Transport | None, *, layer_scope: str = "body",
) -> _ExchangeOptions:
    """Resolve EPLB/DeepEP options independent of a payload selector."""
    kernels = runtime.kernels if runtime is not None else {}
    cfg = kernels.get("moe_transport") or {}
    if not isinstance(cfg, Mapping):
        raise ModelingError("moe_transport_requires_mapping")
    transport_config: Mapping[str, JsonValue | tuple[str, ...]] = cfg
    scopes = transport_config.get("layer_scopes")
    if scopes is not None:
        if (not isinstance(scopes, (list, tuple)) or not scopes
                or any(scope not in {"body", "draft"} for scope in scopes)):
            raise ModelingError("moe_transport_layer_scopes_require_declared_model_scopes")
        if layer_scope not in scopes:
            return {"eplb": 1.0, "ep_alltoall": False, "overlap": 0.0, "ranks_per_node": 0}
    sharding = runtime.sharding_overrides if runtime is not None else None
    eplb_default: JsonValue | tuple[str, ...] = (
        sharding.eplb_peak_to_avg.value
        if sharding is not None and sharding.eplb_peak_to_avg.present else 1.0
    )
    overlap_default: JsonValue | tuple[str, ...] = (
        sharding.ep_overlap_ratio.value
        if sharding is not None and sharding.ep_overlap_ratio.present else _NO_EP_OVERLAP
    )
    eplb_raw: JsonValue | tuple[str, ...] = lookup_or(
        transport_config, "eplb_peak_to_avg", lookup_or(transport_config, "ep_ratio", eplb_default),
    )
    eplb: JsonValue | tuple[str, ...] = transport.eplb_peak_to_avg if transport is not None else eplb_raw
    overlap = lookup_or(transport_config, "ep_overlap_ratio", overlap_default)
    ranks = lookup_or(transport_config, "ranks_per_node", sharding.ep_ranks_per_node if sharding is not None else 0)
    try:
        rank_value = ranks or 0
        if not isinstance(rank_value, (str, int, float)):
            raise TypeError("expected numeric ranks per node")
        ranks = int(rank_value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("ep_ranks_per_node_invalid") from exc
    if ranks < 0:
        raise ModelingError("ep_ranks_per_node_invalid")
    ep = runtime.parallel.ep if runtime is not None else 0
    options: _ExchangeOptions = {
        "eplb": _validate_eplb(eplb),
        "ep_alltoall": transport_config.get("mode") == "ep_alltoall" or (sharding.enable_ep_alltoall if sharding is not None else False),
        "overlap": _validate_overlap(overlap),
        "ranks_per_node": ranks,
    }
    if ep > 0:
        options["ep"] = ep
    return options


def ep_exchange_factor(
    *, options: _ExchangeOptions, ep: int, top_k: int, tokens: float, hidden: int,
    dtype_bytes_val: float, num_experts: int | None = None,
) -> float:
    """ep_alltoall group+intra deduplication ratio over a flat AllToAll (bytes conserved)."""
    if not options["ep_alltoall"]:
        return 1.0
    ranks_per_node = options["ranks_per_node"] or ep
    if ep <= ranks_per_node:
        return 1.0
    eff_tokens = max(1.0, float(tokens))
    group = ep_group_exchange_volume(
        eff_tokens, hidden, top_k, ep=ep, ranks_per_node=ranks_per_node,
        dtype_bytes_val=dtype_bytes_val, eplb_peak_to_avg=1.0, num_experts=num_experts,
    )
    intra = ep_intra_node_volume(
        eff_tokens, hidden, top_k, ep=ep, ranks_per_node=ranks_per_node,
        dtype_bytes_val=dtype_bytes_val, eplb_peak_to_avg=1.0, num_experts=num_experts,
    )
    standard = standard_alltoall_volume(
        eff_tokens, hidden, top_k, ep=ep, dtype_bytes_val=dtype_bytes_val,
        eplb_peak_to_avg=1.0)
    return (group + intra) / max(standard, _VOLUME_EPS)


def _ep_alltoall_peer_traffic_matrix(total_bytes: float, *, ep: int,
                                ranks_per_node: int, top_k: int,
                                num_experts: int | None = None) -> PeerTraffic:
    """Exact expected relay peer matrix matching the average of exact ep_alltoall routes."""
    size = int(ep)
    rpn = max(1, min(size, int(ranks_per_node)))
    rank_sizes, node_experts, total_e = _node_rank_and_expert_sizes(
        size, rpn, num_experts=num_experts,
    )
    nodes = len(rank_sizes)
    w_intra = float(top_k) * _expected_intra_hops_per_assignment(
        size, rpn, num_experts=num_experts,
    )
    hit_probs = [_hypergeometric_node_hit_prob(total_e, e_n, top_k) for e_n in node_experts]
    w_group = (
        _expected_remote_nodes_hit(size, rpn, top_k, num_experts=num_experts)
        if nodes > 1 else 0.0
    )
    w_total = max(w_intra + w_group, _VOLUME_EPS)
    total_all_ranks = float(total_bytes) * float(size)
    intra_total = total_all_ranks * (w_intra / w_total)
    inter_total = total_all_ranks - intra_total
    cells = [[0.0] * size for _ in range(size)]
    intra_weight_sum = math.fsum(
        float(e_n) * float(s_n - 1) / float(s_n)
        for s_n, e_n in zip(rank_sizes, node_experts, strict=True) if s_n > 1
    )
    inter_weight_sum = math.fsum(
        float(rank_sizes[s_node]) * hit_probs[d_node]
        for s_node in range(nodes)
        for d_node in range(nodes) if d_node != s_node
    )
    rank_experts, _ = _rank_expert_counts(size, num_experts=num_experts)
    for src in range(size):
        src_node = src // rpn
        lane = src % rpn
        s_n = rank_sizes[src_node]
        e_n = node_experts[src_node]
        if s_n > 1 and e_n > 0 and intra_weight_sum > 0.0:
            node_intra = intra_total * ((float(e_n) * float(s_n - 1) / float(s_n)) / intra_weight_sum)
            denom = float((s_n - 1) * e_n)
            node_start = src_node * rpn
            for dst in range(node_start, node_start + s_n):
                if dst != src and rank_experts[dst] > 0:
                    cells[src][dst] = node_intra * (float(rank_experts[dst]) / denom)
        if nodes > 1 and inter_weight_sum > 0.0:
            for dst_node in range(nodes):
                if dst_node == src_node or hit_probs[dst_node] <= 0.0:
                    continue
                relay = min(size - 1, dst_node * rpn + lane)
                if relay != src:
                    cells[src][relay] = inter_total * (hit_probs[dst_node] / inter_weight_sum)
    return _matrix_traffic(tuple(tuple(row) for row in cells))


def _matrix_traffic(matrix: _PeerMatrix, traffic: PeerTraffic = _EMPTY_PEER_TRAFFIC) -> PeerTraffic:
    return replace(
        traffic, model=Slot.of("matrix"), cells=(),
        rows=tuple(PeerTrafficRow(rank, row) for rank, row in enumerate(matrix)),
    )


def _transpose_matrix(cells: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    size = len(cells)
    return tuple(tuple(cells[dst][src] for dst in range(size)) for src in range(size))


def _ep_alltoall_exact_stage_matrices(
    routes: tuple[TokenRouteWitness, ...], *,
    ep: int, ranks_per_node: int, row_bytes: float, is_combine: bool,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...] | None]:
    """Build exact causal stage matrices: (single, None) or (stage1, stage2) for relays."""
    size = int(ep)
    rpn = max(1, min(size, int(ranks_per_node)))
    inter = [[0.0] * size for _ in range(size)]
    intra = [[0.0] * size for _ in range(size)]
    has_two_hop = False
    def token_key(route: TokenRouteWitness) -> tuple[int, int]:
        return route.source_rank, route.token_index

    for (src, _), token_routes in groupby(sorted(routes, key=token_key), key=token_key):
        src_node = src // rpn
        by_node: dict[int, list[int]] = {}
        for route in token_routes:
            dst = route.destination_rank
            by_node.setdefault(dst // rpn, []).append(dst)
        for dst_node, dests in by_node.items():
            if dst_node == src_node:
                for dst in dests:
                    if dst != src:
                        intra[src][dst] += float(row_bytes)
            else:
                relay = min(size - 1, dst_node * rpn + (src % rpn))
                if relay != src:
                    inter[src][relay] += float(row_bytes)
                for dst in dests:
                    if dst != relay:
                        intra[relay][dst] += float(row_bytes)
                        if relay != src:
                            has_two_hop = True
    if not has_two_hop:
        combined = [
            [inter[s][d] + intra[s][d] for d in range(size)]
            for s in range(size)
        ]
        if is_combine:
            return _transpose_matrix(combined), None
        return tuple(tuple(row) for row in combined), None
    if is_combine:
        # Reverse causal order: intra-node gather into relay first, then inter-node return.
        return _transpose_matrix(intra), _transpose_matrix(inter)
    # Forward causal order: inter-node transfer to relay first, then intra-node fanout.
    return tuple(tuple(row) for row in inter), tuple(tuple(row) for row in intra)


def _resolve_exact_row_bytes_logical(
    node: LogicalOpNode, source: Mapping[str, StackValue] | None = None,
) -> float | None:
    memory = node.execution.memory
    row_bytes = memory.row_bytes if memory.row_bytes.present else memory.payload_row_bytes
    if row_bytes.present:
        return row_bytes.value
    if source is not None:
        value = lookup_or(source, "row_bytes", lookup_or(source, "payload_row_bytes", None))
        if isinstance(value, (int, float)):
            return float(value)
    shape = node_primary_shape(node)
    if shape:
        return float(shape[-1] * dtype_bytes(node_primary_dtype(node).value))
    return None


def _exchange_sharding_logical(node: LogicalOpNode, options: _ExchangeOptions) -> OpShardingContract:
    if not options["ep_alltoall"]:
        return node.sharding
    return replace(node.sharding, ep_transport_mode=Slot.of(True), ep_overlap_ratio=Slot.of(options["overlap"]))


def _exact_stage_node_logical(
    node: LogicalOpNode, matrix: _PeerMatrix, *, traffic: PeerTraffic, options: _ExchangeOptions,
    suffix: str = "", deps: tuple[str, ...] | None = None, stage_role: str = "",
) -> LogicalOpNode:
    sharding = _exchange_sharding_logical(node, options)
    moe = node.execution.moe
    collective_id = sharding.collective_id
    if suffix and collective_id.present:
        collective_id = Slot.of(CommunicatorId(collective_id.value.value + suffix))
    return replace(
        node, op_id=node.op_id + suffix, data_deps=node.data_deps if deps is None else deps,
        sharding=replace(
            sharding, peer_traffic=Slot.of(_matrix_traffic(matrix, traffic)), collective_id=collective_id,
            ep_alltoall_relay_stage=Slot.of(op_enums.parse_comm_stage(stage_role)) if stage_role else sharding.ep_alltoall_relay_stage,
        ),
        execution=replace(node.execution, moe=replace(moe, eplb_peak_to_avg=Slot.of(options["eplb"]))),
    )


def _node_uniform_exchange_bytes(node: LogicalOpNode, *, ep: int) -> float:
    if ep <= 1:
        return 0.0
    source_rows = node.execution.token_work.source_rows.value_or(0.0)
    row_bytes = _resolve_exact_row_bytes_logical(node) or 0.0
    if source_rows > 0.0 and row_bytes > 0.0:
        partitions = max(1, node.sharding.local_tp_degree.value_or(1))
        if node.execution.moe.ffn_role == Slot.of("expert_dispatch"):
            return source_rows * row_bytes * (ep - 1) / ep / partitions
        return source_rows * row_bytes * (ep - 1) / ep
    if node.logical_inputs:
        return float(node.logical_inputs[0].logical_bytes) * (ep - 1) / ep
    return 0.0


def _scale_peer_traffic(traffic: PeerTraffic, factor: float) -> PeerTraffic:
    return replace(
        traffic,
        source_bytes=tuple(value * factor for value in traffic.source_bytes),
        rows=tuple(replace(
            row, payload_bytes=tuple(value * factor for value in row.payload_bytes),
            scale_bytes=tuple(value * factor for value in row.scale_bytes),
        ) for row in traffic.rows),
        cells=tuple(replace(
            cell, payload_bytes=round(cell.payload_bytes * factor),
            protocol_bytes=round(cell.protocol_bytes * factor), frames=round(cell.frames * factor),
        ) for cell in traffic.cells),
    )


_UNSCALED_MATRIX_KEYS = frozenset({"ranks_per_node", "intra_share", "inter_share"})


def _scale_matrix(value: _TrafficValue, factor: float) -> _TrafficValue:
    """Scale a peer matrix at the existing overlap wire boundary."""
    match value:
        case Mapping():
            record: Mapping[str, _TrafficValue] = value
            return {
                key: (item if key in _UNSCALED_MATRIX_KEYS else _scale_matrix(item, factor))
                for key, item in record.items()
            }
        case tuple():
            tuple_items: Sequence[_TrafficValue] = value
            return tuple(_scale_matrix(item, factor) for item in tuple_items)
        case list():
            list_items: Sequence[_TrafficValue] = value
            return [_scale_matrix(item, factor) for item in list_items]
        case bool():
            return value
        case int() | float():
            return float(value) * factor
        case _:
            return value


def _continuous_hypergeom_hit_prob(total_items: float, hit_items: float, top_k: int) -> float:
    """Continuous generalization of ``1 - C(E - m, k) / C(E, k)`` for expected node hits."""
    k = max(0, int(top_k))
    if k <= 0 or hit_items <= 0.0 or total_items <= 0.0:
        return 0.0
    if k == 1:
        return min(1.0, hit_items / total_items)
    other = total_items - hit_items
    if other < float(k) or total_items <= hit_items:
        return 1.0
    log_ratio = (
        math.lgamma(other + 1.0) - math.lgamma(other - float(k) + 1.0)
        - math.lgamma(total_items + 1.0) + math.lgamma(total_items - float(k) + 1.0)
    )
    return max(0.0, min(1.0, -math.expm1(log_ratio)))


def _ep_alltoall_matrix_stage_matrices(
    matrix: _PeerMatrix, *, ep: int, ranks_per_node: int, top_k: int, is_combine: bool,
    eplb: float = 1.0, num_experts: int | None = None,
    row_bytes: float | None, valid_rows_by_rank: tuple[int, ...],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...] | None]:
    """Decompose a directed peer matrix into causal ep_alltoall inter/intra relay stages."""
    size = min(int(ep), len(matrix))
    rpn = max(1, min(size, int(ranks_per_node)))
    rank_sizes, node_experts, total_e = _node_rank_and_expert_sizes(
        size, rpn, num_experts=num_experts,
    )
    nodes = len(rank_sizes)
    fwd = [
        [float(matrix[d][s] if is_combine else matrix[s][d]) for d in range(size)]
        for s in range(size)
    ]
    inter = [[0.0] * size for _ in range(size)]
    intra = [[0.0] * size for _ in range(size)]
    has_two_hop = False
    for src in range(size):
        src_node = src // rpn
        lane = src % rpn
        src_tokens = (
            float(valid_rows_by_rank[src])
            if 0 <= src < len(valid_rows_by_rank) and valid_rows_by_rank[src] > 0
            else 0.0
        )
        for dst_node in range(nodes):
            node_start = dst_node * rpn
            node_end = min(size, node_start + rank_sizes[dst_node])
            if dst_node == src_node:
                for dst in range(node_start, node_end):
                    if dst != src and fwd[src][dst] > 0.0:
                        intra[src][dst] += fwd[src][dst] * eplb
                continue
            node_bytes = math.fsum(fwd[src][dst] for dst in range(node_start, node_end))
            if node_bytes <= 0.0:
                continue
            relay = min(size - 1, node_start + lane)
            max_dest_bytes = max(fwd[src][dst] for dst in range(node_start, node_end))
            min_relay_bytes = (
                min(max_dest_bytes, src_tokens * float(row_bytes))
                if (src_tokens > 0.0 and row_bytes and row_bytes > 0.0)
                else max_dest_bytes
            )
            if top_k <= 1:
                inter_bytes = node_bytes
            elif src_tokens > 0.0 and row_bytes and row_bytes > 0.0:
                expected_hits = node_bytes / (src_tokens * float(row_bytes))
                eff_node_e = min(float(total_e), max(0.0, expected_hits * float(total_e) / float(top_k)))
                p_hit = _continuous_hypergeom_hit_prob(float(total_e), eff_node_e, top_k)
                inter_bytes = min(node_bytes, src_tokens * float(row_bytes) * p_hit)
            else:
                e_n = node_experts[dst_node]
                uniform_hits = float(top_k) * float(e_n) / float(max(1, total_e))
                dedup = (
                    _hypergeometric_node_hit_prob(total_e, e_n, top_k) / uniform_hits
                    if uniform_hits > 0.0 else 1.0
                )
                inter_bytes = node_bytes * min(1.0, dedup)
            inter_bytes = max(inter_bytes, min_relay_bytes)
            if relay != src:
                inter[src][relay] += inter_bytes * eplb
            for dst in range(node_start, node_end):
                if dst != relay and fwd[src][dst] > 0.0:
                    intra[relay][dst] += fwd[src][dst] * eplb
                    if relay != src:
                        has_two_hop = True
    if not has_two_hop:
        combined = [
            [inter[s][d] + intra[s][d] for d in range(size)]
            for s in range(size)
        ]
        if is_combine:
            return _transpose_matrix(combined), None
        return tuple(tuple(row) for row in combined), None
    if is_combine:
        return _transpose_matrix(intra), _transpose_matrix(inter)
    return tuple(tuple(row) for row in inter), tuple(tuple(row) for row in intra)


def _is_matrix_stage_path(
    node: LogicalOpNode, options: _ExchangeOptions, *, ep: int,
) -> tuple[bool, bool, PeerTraffic, int]:
    moe = node.execution.moe
    traffic = node.sharding.peer_traffic.value_or(PeerTraffic())
    has_peer_matrix = traffic.model == Slot.of("matrix")
    is_exact_matrix = has_peer_matrix and (
        moe.routing_basis.text_or("") in _EXPLICIT_ROUTING_BASES
        or node.sharding.traffic_model.text_or("") in _EXPLICIT_ROUTING_BASES
    )
    raw_rpn = lookup_or(options, "ranks_per_node", 0)
    rpn = raw_rpn if isinstance(raw_rpn, int) else 0
    return is_exact_matrix or (has_peer_matrix and options["ep_alltoall"] and 0 < rpn < ep), is_exact_matrix, traffic, rpn


def scale_exchange_stages_logical(
    node: LogicalOpNode, factor: float, options: _ExchangeOptions, *, ep: int = 1, top_k: int = 1,
    is_combine: bool = False, num_experts: int | None = None, uniform_exchange_bytes: float | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Scale SSA exchange traffic and split causal two-stage ep_alltoall relays when needed."""
    if factor == 1.0 and not options["ep_alltoall"] and options["eplb"] == 1.0:
        return (node,)
    moe = node.execution.moe
    sharding = _exchange_sharding_logical(node, options)
    use_matrix_path, is_exact_matrix, traffic, rpn = _is_matrix_stage_path(node, options, ep=ep)
    if use_matrix_path:
        stage1 = tuple(row.payload_bytes for row in traffic.rows)
        stage2 = None
        if options["ep_alltoall"] and 0 < rpn < ep:
            row_bytes = _resolve_exact_row_bytes_logical(node)
            realization = moe.routing_realization.value if moe.routing_realization.present else None
            exact_route = realization.ordered_routes if realization is not None and is_exact_matrix else ()
            if exact_route and row_bytes is not None:
                stage1, stage2 = _ep_alltoall_exact_stage_matrices(
                    exact_route, ep=ep, ranks_per_node=rpn,
                    row_bytes=row_bytes, is_combine=is_combine,
                )
            elif not is_exact_matrix:
                transport = node.execution.transport.value_or(EMPTY_TRANSPORT)
                mc2_phase = transport.mc2_phase.value if transport.mc2_phase.present else None
                valid_rows_by_rank = mc2_phase.source_token_mask.value_or(()) if mc2_phase is not None else ()
                stage1, stage2 = _ep_alltoall_matrix_stage_matrices(
                    stage1, ep=ep, ranks_per_node=rpn, top_k=top_k,
                    is_combine=is_combine, eplb=float(options["eplb"]),
                    num_experts=num_experts, row_bytes=row_bytes,
                    valid_rows_by_rank=valid_rows_by_rank,
                )
        if stage2 is not None:
            first_suffix = ".intra" if is_combine else ".inter"
            first_role = "intra_gather" if is_combine else "inter_relay"
            second_role = "inter_return" if is_combine else "intra_fanout"
            first_node = _exact_stage_node_logical(
                node, stage1, traffic=traffic, options=options,
                suffix=first_suffix, stage_role=first_role,
            )
            second_node = _exact_stage_node_logical(
                node, stage2, traffic=traffic, options=options,
                deps=tuple({dep: None for dep in (*node.data_deps, first_node.op_id)}),
                stage_role=second_role,
            )
            return (first_node, second_node)
        return (_exact_stage_node_logical(node, stage1, traffic=traffic, options=options),)
    peer_traffic = sharding.peer_traffic
    transport_slot = node.execution.transport
    if peer_traffic.present:
        peer_traffic = Slot.of(_scale_peer_traffic(peer_traffic.value, factor))
    elif options["ep_alltoall"] and not is_combine and 0 < rpn < ep and ep % rpn == 0:
        base_bytes = (
            uniform_exchange_bytes if uniform_exchange_bytes is not None
            else _node_uniform_exchange_bytes(node, ep=ep)
        )
        peer_traffic = Slot.of(_ep_alltoall_peer_traffic_matrix(
            base_bytes * factor, ep=ep, ranks_per_node=rpn, top_k=top_k, num_experts=num_experts,
        ))
        transport = transport_slot.value_or(EMPTY_TRANSPORT)
        if not transport.peer_volume_basis.present:
            transport_slot = Slot.of(replace(transport, peer_volume_basis=Slot.of("group_mean")))
    return (replace(
        node,
        sharding=replace(sharding, peer_traffic=peer_traffic),
        execution=replace(
            node.execution, moe=replace(moe, eplb_peak_to_avg=Slot.of(options["eplb"])),
            transport=transport_slot,
        ),
    ),)
