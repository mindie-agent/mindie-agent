# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MoE expert placement, balanced routing, EPLB and routing realizations.

[Role] Compute expert-parallel token routing distributions, EPLB slot maps,
  and deterministic routing realizations for MoE layers.
[Invariants] Conserves total routed token assignments across EP ranks.
[Timeouts & Locks] Pure deterministic placement; no I/O or locks.
[Side-Effect Policy] Read-only."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction
from functools import lru_cache
from math import comb, gcd
from typing import Protocol, TypeAlias

from mindie_agent.sim.ir.comm_group_algebra import force_eplb_communicator_eligible
from mindie_agent.sim.ir.leaf_linkage import TokenRouteWitness
from mindie_agent.sim.ir.op_domain_contracts import ExpertAssignmentLedger
from mindie_agent.sim.ir.op_enums import MoeCommMode
from mindie_agent.sim.ir.stack_protocol import ForceEplbSourceDescriptor
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonValue,
    JsonValue,
)
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    WireFields,
    is_json_object,
    is_wire_null,
    wire_flag,
    wire_text,
)
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.runtime_features import split_routing_features
from mindie_agent.sim.schema.workload import RequestView


class _SourceGeometry(Protocol):
    @property
    def owner(self) -> int: ...

    @property
    def valid(self) -> tuple[int, ...]: ...

    @property
    def allocated(self) -> tuple[int, ...]: ...

_RoutingConfigValue: TypeAlias = "JsonValue | FrozenJsonValue"
_RoutingValue: TypeAlias = "_RoutingConfigValue | None | Mapping[str, _RoutingValue] | Sequence[_RoutingValue]"
_RoutingView: TypeAlias = RequestView | Mapping[str, _RoutingConfigValue]


class _Recipe(StrEnum):
    ALLTOALL = "alltoall"
    ALLGATHER = "allgather"
    TP_JOIN = "tp_join_reduce"
    LOCAL = "local_expert_reduce"


class _ForceSource(StrEnum):
    ALLGATHER = "ascend_allgather_force_eplb"
    ALLTOALL = "ascend_alltoall_force_eplb"
    DP_EP = "ascend_dp_ep"
    MC2_TP = "ascend_mc2_tp"
    SP_MC2 = "ascend_sp_mc2"


class _Caller(StrEnum):
    OFF = "off"
    DP_EP = "dp_ep"
    MC2_TP = "mc2_tp"
    SP_MC2 = "sp_mc2"


class _Protocol(StrEnum):
    V2 = "arch22_v2_caller"
    FULLMESH = "arch35_fullmesh"


class _Partition(StrEnum):
    MC2_TP_SLICE = "ascend_mc2_tp_slice"
    RIGHT_TO_TP = "right_to_tp"


class _Policy(StrEnum):
    BALANCED = "balanced"
    EXPLICIT = "realizations"
    INVALID = "invalid"


_LOCAL_RECIPES = frozenset({_Recipe.ALLTOALL, _Recipe.TP_JOIN, _Recipe.LOCAL})
_SOURCE_ERROR = "force_eplb_source_requires_explicit_ascend_sp_mc2_global_bs0"


def _source(value: JsonValue, path: str) -> _ForceSource:
    if not is_json_object(value) or value.keys() != {"kind", "global_bs"}:
        raise ModelingError(_SOURCE_ERROR)
    descriptor = WireFields(value, path)
    batch = descriptor.declared("global_bs").value
    kind = descriptor.declared("kind").value
    if type(batch) is not int or batch != 0 or not isinstance(kind, str):
        raise ModelingError(_SOURCE_ERROR)
    try:
        return _ForceSource(kind)
    except ValueError as exc:
        raise ModelingError(_SOURCE_ERROR) from exc


@dataclass(frozen=True, slots=True)
class _RoutingPolicy:
    policy: _Policy
    source: Slot[_ForceSource]
    native: Slot[_Protocol]
    partitioned: bool
    mc2_tp_slice: bool
    sequence_parallel: bool

    @classmethod
    def decode(cls, kernels: JsonObject, routing: JsonObject) -> _RoutingPolicy:
        logical = WireFields(routing, "routing")
        if routing.keys() == {"policy"} and logical.declared("policy").value == _Policy.BALANCED:
            policy = _Policy.BALANCED
        elif not routing or routing.keys() == {_Policy.EXPLICIT.value}:
            policy = _Policy.EXPLICIT
        else:
            policy = _Policy.INVALID
        row = WireFields.from_tree(kernels, "kernels", fields=(
            "force_eplb_source", "native_moe_protocol", "moe_token_partition", "sequence_parallel",
        ))
        raw_source = row.declared("force_eplb_source")
        source = raw_source.map(lambda value: _source(value, "force_eplb_source"))
        native = row.declared("native_moe_protocol").value_or(JsonNull.NULL)
        protocol: Slot[_Protocol] = EMPTY_SLOT
        if is_json_object(native):
            tag = WireFields(native, "native_moe_protocol").declared("kind")
            protocol = next((Slot.of(p) for p in _Protocol if p == tag.value_or(JsonNull.NULL)), EMPTY_SLOT)
        partition = row.declared("moe_token_partition").value_or(JsonNull.NULL)
        sliced = (is_json_object(partition) and WireFields(partition, "moe_token_partition").declared("kind")
                  == Slot.of(_Partition.MC2_TP_SLICE.value))
        sequence = row.declared("sequence_parallel").value_or(JsonNull.NULL)
        return cls(policy, source, protocol, not is_wire_null(partition) and bool(partition), sliced,
                   not is_wire_null(sequence) and bool(sequence))


@dataclass(frozen=True, slots=True)
class LocalRoutingInputs:
    """Route facts that are available to a local expert bank."""

    topk_ids: tuple[tuple[int, ...], ...] | None = None
    source_owners: tuple[int, ...] = ()
    rank: int | None = None
    tokens: int | None = None
    ep: int | None = None
    shortcut_rows: int = 0


def _rank_rows(counts: tuple[int, ...], ep: int, rank: int) -> tuple[int, ...]:
    """Expert rows owned by one EP rank.

    Stride across the ledger when ``ep`` does not exceed the expert count.
    When more ranks than experts (replicated draft experts, for example 16
    experts under EP32/EP64), split that expert's rows across
    ``ep // len(counts)`` replicas so the rank ledger conserves the total.
    """
    width = len(counts)
    if ep <= width:
        return counts[rank::ep]
    expert = rank % width
    replicas = 1 + (ep - 1 - expert) // width
    rep = rank // width
    return (counts[expert] // replicas + int(rep < counts[expert] % replicas),)


@dataclass(frozen=True)
class BalancedRouting:
    expert_rows: tuple[int, ...]
    local_expert_rows: tuple[int, ...]
    ep: int
    source_partitions: int
    global_tokens: int
    valid_local_tokens: int
    padded_local_tokens: int
    representative_rank: int = 0
    represented_ranks: tuple[int, ...] = (0,)
    expected_rows: Fraction | None = None
    shortcut_expert_rows: tuple[int, ...] = ()

    def local_routing_inputs(self) -> LocalRoutingInputs:
        return LocalRoutingInputs(
            rank=self.representative_rank, ep=self.ep, shortcut_rows=sum(self.shortcut_expert_rows),
        )

    @property
    def rows(self) -> int:
        return sum(self.local_expert_rows)

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return tuple(sum(_rank_rows(self.expert_rows, self.ep, rank))
                     for rank in range(self.ep))

    @property
    def active(self) -> int:
        return sum(value > 0 for value in self.local_expert_rows)

    @property
    def basis(self) -> str:
        return "forced_balanced_integer_counts"

    def _expert_ids(self) -> tuple[int, ...]:
        """Strided expert ids, or the one replicated expert when EP is wider."""
        count = len(self.expert_rows)
        if self.ep <= count:
            return tuple(range(self.representative_rank, count, self.ep))
        return (self.representative_rank % count,)

    def to_dict(self) -> dict[str, _RoutingValue]:
        return {
            "basis": self.basis, "global_tokens": self.global_tokens,
            "global_expert_rows": self.expert_rows,
            **({"shortcut_expert_rows": self.shortcut_expert_rows}
               if self.shortcut_expert_rows else {}),
            "local_expert_rows": self.local_expert_rows,
            "representative_expert_ids": self._expert_ids(),
            "expert_placement": "strided_ep", "matrix_groups": self.active,
            "rows_per_active_expert": (self.rows // self.active
                                       if self.active and len(set(self.local_expert_rows) - {0}) == 1
                                       else None),
            "row_classes": tuple(sorted(Counter(self.local_expert_rows).items())),
            "rank_assignment_rows": tuple(sum(_rank_rows(self.expert_rows, self.ep, rank))
                                          for rank in range(self.ep)),
            "representative_rank": self.representative_rank,
            "represented_ep_ranks": self.represented_ranks,
            "rank_timing_assumption": ("exact_physical_rank" if len(self.represented_ranks) == 1
                                       else "heaviest_local_tp_shard_upper_bound"),
            "cohort_counts_basis": "exact_integer_expert_assignment_ledger",
            "expected_rows_per_expert": (float(self.expected_rows)
                                         if self.expected_rows is not None else None),
            "valid_local_tokens": self.valid_local_tokens,
            "padded_local_tokens": self.padded_local_tokens,
            "source_partitions": self.source_partitions,
            "communication_assumption": "uniform_peer_payload",
            "token_identities": "not_declared",
        }


class ExpertCounts(Protocol):
    @property
    def expert_rows(self) -> tuple[int, ...]: ...


def expert_assignment_ledger(realization: ExpertCounts | None) -> Slot[ExpertAssignmentLedger]:
    """Carry the frontend's realized integer counts to the operator."""
    match realization:
        case BalancedRouting():
            return Slot.of(ExpertAssignmentLedger(
                "forced_balanced_integer_counts", realization.global_tokens,
                realization.expert_rows, realization.local_expert_rows, realization.rank_assignment_rows,
                "strided_ep", "uniform_peer_payload", shortcut_expert_rows=realization.shortcut_expert_rows,
                rank_expert_rows=tuple(_rank_rows(realization.expert_rows, realization.ep, rank)
                                       for rank in range(realization.ep)),
            ))
        case SourceForceEplb():
            allocated = sum(realization.allocated_by_rank) if realization.allocated_by_rank else (
                realization.allocated_tokens_per_rank * realization.ep
            )
            return Slot.of(ExpertAssignmentLedger(
                "source_force_eplb_masked_integer_counts", realization.valid_global_tokens,
                realization.expert_rows, realization.local_expert_rows, tuple(sum(bank) for bank in realization.rank_expert_rows),
                "contiguous_ep", "source_cursor_and_active_mask_exact_integer_matrix",
                rank_expert_rows=realization.rank_expert_rows, peer_assignment_rows=realization.peer_assignments,
                valid_token_rank_counts=realization.valid_tokens_per_rank, allocated_global_tokens=Slot.of(allocated),
            ))
        case ContinuousBalancedRouting():
            allocated = sum(realization.allocated_by_rank) if realization.allocated_by_rank else realization.valid_global_tokens
            return Slot.of(ExpertAssignmentLedger(
                "continuous_balanced_integer_counts", realization.valid_global_tokens,
                realization.expert_rows, realization.local_expert_rows, tuple(sum(bank) for bank in realization.rank_expert_rows),
                "contiguous_ep", "continuous_cursor_exact_integer_matrix",
                rank_expert_rows=realization.rank_expert_rows, peer_assignment_rows=realization.peer_assignments,
                valid_token_rank_counts=realization.valid_tokens_per_rank, allocated_global_tokens=Slot.of(allocated),
            ))
        case GroupedBalancedRouting():
            allocated = sum(realization.allocated_by_rank) if realization.allocated_by_rank else realization.valid_global_tokens
            return Slot.of(ExpertAssignmentLedger(
                "grouped_balanced_integer_counts", realization.valid_global_tokens,
                realization.expert_rows, realization.local_expert_rows, tuple(sum(bank) for bank in realization.rank_expert_rows),
                "contiguous_ep", "grouped_token_destination_exact_matrix",
                rank_expert_rows=realization.rank_expert_rows, peer_assignment_rows=realization.peer_assignments,
                valid_token_rank_counts=realization.valid_tokens_per_rank, allocated_global_tokens=Slot.of(allocated),
            ))
        case ExplicitTokenRouting():
            return Slot.of(ExpertAssignmentLedger(
                "explicit_token_routing_integer", realization.tokens,
                realization.expert_rows, realization.local_expert_rows, realization.rank_assignment_rows,
                "explicit", "integer_token_source_to_physical_ep_destination",
                rank_expert_rows=realization.rank_expert_rows, peer_assignment_rows=realization.peer_assignments,
            ))
        case _:
            return EMPTY_SLOT


def balanced_realization(
    runtime: Software,
    layer: LayerPlan,
    *,
    tokens: int,
    valid_tokens: int,
    global_tokens: int | None,
    token_shards: int = 1,
    valid_source_tokens: int | None = None,
    replica: int = 0,
    owner: int | None = None,
) -> BalancedRouting:
    p = runtime.parallel
    if runtime.moe_recipe not in _LOCAL_RECIPES:
        raise ModelingError("balanced_routing_requires_pcp1_unchunked_alltoall")
    ep_tp_w = max(1, p.tp // p.etp)
    ep_spans_pcp = p.pcp > 1 and p.ep > p.dp * ep_tp_w
    ep_intra_w = ep_tp_w * p.pcp if ep_spans_pcp else ep_tp_w
    ep_spans_dp = p.ep > ep_intra_w
    width = max(1, p.ep // ep_intra_w) if ep_spans_dp else 1
    if width > 1 and global_tokens is None:
        raise ModelingError("balanced_routing_requires_complete_dp_cohort:use_target_graphs")
    total = tokens * token_shards if global_tokens is None else global_tokens
    if token_shards != 1 and (
            token_shards != p.tp or (owner is None and total < tokens * token_shards)):
        raise ModelingError("balanced_routing_sequence_shards_require_complete_cohort")
    assignments = total * layer.top_k
    # Round robin spans the router's entire bank. Only learned experts own
    # weight slots and receive routed GEMM rows.
    experts = layer.num_experts
    pool = experts + layer.zero_expert_num
    q, r = divmod(assignments, pool)
    counts = tuple(q + (index < r) for index in range(experts))
    shortcuts = tuple(q + (index < r) for index in range(experts, pool))
    local_ep = min(ep_intra_w, p.ep)
    first = (replica % width) * local_ep if ep_spans_dp else 0
    ranks = tuple(range(first, first + local_ep))
    if owner is not None:
        owner_idx = int(owner)
        if not 0 <= owner_idx < p.ep:
            raise ModelingError(f"balanced_routing_owner_out_of_range:{owner_idx}:{p.ep}")
        ranks = (owner_idx,)
    def assignment_rows(rank: int) -> int:
        return sum(_rank_rows(counts, p.ep, rank))

    representative = max(ranks, key=assignment_rows)
    local_rows = _rank_rows(counts, p.ep, representative)
    # PCP prefill tokens are already split across PCP ranks. Dividing by the
    # PCP-extended local EP width would shrink dispatch/combine a second time.
    return BalancedRouting(
        counts, local_rows, p.ep,
        max(1, min(p.tp, p.ep) // token_shards), total,
        (valid_tokens * token_shards if valid_source_tokens is None
         else valid_source_tokens), tokens * token_shards,
        representative, ranks,
        Fraction(sum(counts), p.ep), shortcut_expert_rows=shortcuts)


def cohort_padded_tokens(groups: Iterable[Iterable[RequestView]], runtime: Software) -> int:
    """Count every router row, including declared per-replica capture padding."""
    from mindie_agent.sim.prediction.graph import GraphPolicy

    kernels = WireFields.from_tree(runtime.kernels, "kernels", fields=("sequence_parallel",))
    sp = kernels.declared("sequence_parallel").value_or(JsonNull.NULL)
    pad = is_json_object(sp) and WireFields(sp, "sequence_parallel").declared("padding") == Slot.of(_Partition.RIGHT_TO_TP.value)
    total = 0
    for views in groups:
        expanded = tuple(replace(v, q_len=v.q_len + v.draft_proposal_tokens) for v in views)
        valid = sum(v.q_len for v in expanded)
        bucket, _ = GraphPolicy().select(expanded, runtime) if expanded else (None, "none")
        physical = max(valid, bucket or 0)
        if pad:
            physical += (-physical) % runtime.parallel.tp
        total += physical
    return total


_CURSOR_SOURCE = SourceRef(
    "vllm-project/vllm-ascend",
    "8c30e4f491f73cba737a1dacc522894e437cdf3d",
    "vllm_ascend/ops/fused_moe/force_eplb.py",
    "",
)
_MASK_SOURCE = SourceRef(_CURSOR_SOURCE.repository, _CURSOR_SOURCE.revision,
                         "vllm_ascend/ascend_forward_context.py", "")
_MASK_SLICE_SOURCE = SourceRef(_CURSOR_SOURCE.repository, _CURSOR_SOURCE.revision,
                               "vllm_ascend/ops/fused_moe/prepare_finalize.py", "")
_DISPATCH_MASK_SOURCE = SourceRef(_CURSOR_SOURCE.repository, _CURSOR_SOURCE.revision,
                                  "vllm_ascend/ops/fused_moe/token_dispatcher.py", "")
SOURCE = {
    "repository": _CURSOR_SOURCE.repository,
    "revision": _CURSOR_SOURCE.revision,
    "cursor": f"{_CURSOR_SOURCE.relative_path}:130-142",
    "mask": f"{_MASK_SOURCE.relative_path}:217-226",
    "mask_slice": f"{_MASK_SLICE_SOURCE.relative_path}:273-284",
    "dispatch_mask": f"{_DISPATCH_MASK_SOURCE.relative_path}:127-144,177-186",
    "capture_binary_identity": "not_established; explicit_source_scenario",
}


@dataclass(frozen=True, slots=True)
class SourceForceEplb:
    expert_rows: tuple[int, ...]
    rank_expert_rows: tuple[tuple[int, ...], ...]
    traffic: tuple[tuple[int, ...], ...]
    valid_tokens_per_rank: tuple[int, ...]
    allocated_tokens_per_rank: int
    top_k: int
    ep: int
    valid_global_tokens: int
    representative_rank: int = 0
    source_partitions: int = 1
    allocated_by_rank: tuple[()] | tuple[int, *tuple[int, ...]] = ()
    transport: MoeCommMode = "alltoall"
    caller_mode: str = "source_cursor"

    @property
    def communicator(self) -> tuple[int, ...]:
        return tuple(range(self.ep))

    @property
    def sources(self) -> tuple[ForceEplbSourceDescriptor, ...]:
        allocated = self.allocated_by_rank or (self.allocated_tokens_per_rank,) * self.ep
        return tuple(
            ForceEplbSourceDescriptor(rank, rows, valid, self.top_k, self.transport,
                                      self.ep, len(self.expert_rows) // self.ep)
            for rank, (rows, valid) in enumerate(zip(allocated, self.valid_tokens_per_rank, strict=True))
        )

    @property
    def peer_assignments(self) -> tuple[tuple[int, ...], ...]:
        return self.traffic

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return tuple(sum(row) for row in self.rank_expert_rows)

    def local_routing_inputs(self) -> LocalRoutingInputs:
        return LocalRoutingInputs(ep=self.ep)

    @property
    def local_expert_rows(self) -> tuple[int, ...]:
        return self.rank_expert_rows[self.representative_rank]

    @property
    def valid_local_tokens(self) -> int:
        return self.valid_tokens_per_rank[self.representative_rank]

    @property
    def rows(self) -> int:
        return sum(self.local_expert_rows)

    @property
    def active(self) -> int:
        return sum(count > 0 for count in self.local_expert_rows)

    @property
    def basis(self) -> str:
        return "source_force_eplb_masked_integer_counts"

    def payload_matrix(
        self,
        row_bytes: int | float,
        *,
        reverse: bool = False,
    ) -> tuple[tuple[int | float, ...], ...]:
        """Local cells have source work but never consume a network link."""
        return tuple(tuple(0 if src == dst else row_bytes * (
            self.peer_assignments[dst][src] if reverse else self.peer_assignments[src][dst])
            for dst in range(self.ep)) for src in range(self.ep))

    def to_dict(self) -> dict[str, _RoutingValue]:
        banks = len(self.local_expert_rows)
        return {
            "basis": self.basis, "source": SOURCE,
            "expert_placement": "contiguous_ep",
            "communicator": self.communicator,
            "transport": self.transport,
            "caller_mode": self.caller_mode,
            "allocated_by_rank": tuple(source.allocated_rows for source in self.sources),
            "global_expert_rows": self.expert_rows,
            "local_expert_rows": self.local_expert_rows,
            "rank_expert_rows": self.rank_expert_rows,
            "rank_assignment_rows": tuple(sum(row) for row in self.rank_expert_rows),
            "peer_assignment_rows": self.peer_assignments,
            "representative_expert_ids": tuple(range(self.representative_rank * banks,
                                                      (self.representative_rank + 1) * banks)),
            "representative_rank": self.representative_rank,
            "rank_timing_assumption": "declared_physical_rank_compute; complete_peer_network",
            "matrix_groups": self.active,
            "row_classes": tuple(sorted(Counter(self.local_expert_rows).items())),
            "valid_global_tokens": self.valid_global_tokens,
            "allocated_global_tokens": (sum(self.allocated_by_rank) if self.allocated_by_rank
                                        else self.allocated_tokens_per_rank * self.ep),
            "valid_local_tokens": self.valid_local_tokens,
            "source_local_rows": self.allocated_tokens_per_rank,
            "valid_tokens_per_rank": self.valid_tokens_per_rank,
            "allocated_tokens_per_rank": self.allocated_tokens_per_rank,
            "top_k": self.top_k,
            "ep": self.ep,
            "source_partitions": self.source_partitions,
            "communication_assumption": "source_cursor_and_active_mask_exact_integer_matrix",
            "cursor": "(allocated_local_rows*top_k+1)*source_rank + local_assignment",
            "mask": "contiguous_global_valid_prefix; global_bs=0",
        }

    def token_order(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Expand the declared cursor/mask into concrete local top-k rows.

        The expansion is derived from the same source cursor and valid-prefix
        mask as :func:`ledger`; it is not a captured token identity.  It gives
        T12 a concrete occurrence while the source scenario label remains.
        """
        banks = len(self.expert_rows) // self.ep
        rows = []
        for source, count in enumerate(self.valid_tokens_per_rank):
            for token in range(count):
                ids = []
                width = (self.allocated_by_rank[source] if self.allocated_by_rank
                         else self.allocated_tokens_per_rank)
                for slot in range(self.top_k):
                    cursor = (width * self.top_k + 1) * source + token * self.top_k + slot
                    destination = cursor % self.ep
                    bank = (cursor // self.ep) % banks
                    ids.append(destination * banks + bank)
                rows.append((source, tuple(ids)))
        counts = [0] * len(self.expert_rows)
        peer = [[0] * self.ep for _ in range(self.ep)]
        for source, ordered_ids in rows:
            for expert in ordered_ids:
                counts[expert] += 1
                peer[source][expert // banks] += 1
        if tuple(counts) != self.expert_rows:
            raise ModelingError("source_force_eplb_token_order_expert_rows_mismatch")
        if tuple(tuple(row) for row in peer) != self.peer_assignments:
            raise ModelingError("source_force_eplb_token_order_peer_mismatch")
        return tuple(rows)

    def deduplicated_peer_traffic(self) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
        """Return exact deduplicated ``(src, token, dst)`` matrix and per-rank combine reductions."""
        allocated = self.allocated_by_rank or (self.allocated_tokens_per_rank,) * self.ep
        starts = tuple((allocated[src] * self.top_k + 1) * src for src in range(self.ep))
        return _deduplicated_cursor_traffic(
            self.ep, self.top_k, self.valid_tokens_per_rank, starts, self.peer_assignments,
        )

    def link_locality(self, rank_to_node: Sequence[int]) -> LinkLocalityCounts:
        """Split directed peer slot counts into local, intra-node remote, and cross-node remote."""
        return link_locality_counts(self.peer_assignments, rank_to_node)

    def token_route_witnesses(self) -> tuple[TokenRouteWitness, ...]:
        """Expand the declared cursor/mask into conserved ``TokenRouteWitness`` records."""
        banks = len(self.expert_rows) // self.ep
        witnesses: list[TokenRouteWitness] = []
        for tok_idx, (source, ordered_ids) in enumerate(self.token_order()):
            for choice, expert in enumerate(ordered_ids):
                witnesses.append(TokenRouteWitness(
                    source, tok_idx, choice, expert // banks, expert % banks, len(witnesses),
                ))
        return tuple(witnesses)

    def typed_occurrence(
        self,
        *,
        payload_scale_producer: Mapping[str, _RoutingConfigValue],
        native_top_k: int = 1,
    ) -> dict[str, _RoutingValue]:
        """One concrete source occurrence for a T12 typed-call binding."""
        if type(native_top_k) is not int or native_top_k < 1:
            raise ModelingError("source_force_eplb_native_top_k_invalid")
        order = self.token_order()
        banks = len(self.expert_rows) // self.ep
        return {
            "basis": self.basis,
            "source": SOURCE,
            "capture_identity": SOURCE["capture_binary_identity"],
            "source_owners": tuple(source for source, _ids in order),
            "communicator": self.communicator,
            "transport": self.transport,
            "caller_mode": self.caller_mode,
            "allocated_by_rank": tuple(source.allocated_rows for source in self.sources),
            "token_order": tuple(ids for _source, ids in order),
            "token_order_basis": "derived_from_source_cursor",
            "expert_placement": tuple(
                (expert // banks, expert % banks)
                for expert in range(len(self.expert_rows))),
            "source_destination_rows": self.peer_assignments,
            "destination_bank_rows": self.rank_expert_rows,
            "expert_rows": self.expert_rows,
            "valid_tokens_per_rank": self.valid_tokens_per_rank,
            "allocated_tokens_per_rank": self.allocated_tokens_per_rank,
            "representative_rank": self.representative_rank,
            "model_top_k": self.top_k,
            "native_top_k": native_top_k,
            "payload_scale_producer": dict(payload_scale_producer),
        }


FORCE_LEDGER_CACHE_SIZE = 128

class _ForceLedger(Protocol):
    def __call__(
        self, experts: int, ep: int, top_k: int, allocated_local_tokens: int,
        valid_global_tokens: int, tp: int = ..., valid_by_rank: tuple[int, ...] | None = ...,
        allocated_by_rank: tuple[int, ...] | None = ..., owner: int = ...,
    ) -> SourceForceEplb: ...


_cache_force_ledger: Callable[[_ForceLedger], _ForceLedger] = lru_cache(maxsize=FORCE_LEDGER_CACHE_SIZE)


@_cache_force_ledger
def ledger(
    experts: int,
    ep: int,
    top_k: int,
    allocated_local_tokens: int,
    valid_global_tokens: int,
    tp: int = 0,
    valid_by_rank: tuple[int, ...] | None = None,
    allocated_by_rank: tuple[int, ...] | None = None,
    owner: int = 0,
) -> SourceForceEplb:
    """Count source cursor residues without expanding token/expert assignments."""
    allocated_by_rank = allocated_by_rank or ()
    if top_k <= 0:
        raise ModelingError("source_force_eplb_requires_positive_routing_width")
    if allocated_local_tokens <= 0:
        raise ModelingError("source_force_eplb_requires_positive_allocated_tokens")
    if (ep <= 0 or experts % ep or not 0 < top_k <= experts
            or not 0 <= valid_global_tokens <= (sum(allocated_by_rank) if allocated_by_rank
                                                else allocated_local_tokens * ep)):
        raise ModelingError("source_force_eplb_requires_divisible_banks_and_bounded_valid_prefix")
    banks = experts // ep
    if not 0 <= owner < ep or (allocated_by_rank and not valid_by_rank):
        raise ModelingError("source_force_eplb_invalid_rank_ownership")
    if valid_by_rank:
        valid = valid_by_rank
        if (len(valid) != ep or len(allocated_by_rank) != ep
                or allocated_by_rank[owner] != allocated_local_tokens
                or sum(valid) != valid_global_tokens
                or any(not 0 <= n <= w for n, w in zip(valid, allocated_by_rank, strict=True))):
            raise ModelingError("source_force_eplb_invalid_rank_ownership")
    elif 0 < tp < ep and ep % tp == 0:
        groups = ep // tp
        base, extra = divmod(valid_global_tokens, groups)
        valid = tuple(max(0, min(allocated_local_tokens, base + (d < extra)
                                 - t * allocated_local_tokens))
                      for d in range(groups) for t in range(tp))
    else:
        valid = tuple(max(0, min(allocated_local_tokens,
                                valid_global_tokens - src * allocated_local_tokens)) for src in range(ep))
    expert_counts = [0] * experts
    traffic = [[0] * ep for _ in range(ep)]
    for src, rows in enumerate(valid):
        rounds, tail = divmod(rows * top_k, experts)
        width = allocated_by_rank[src] if allocated_by_rank else allocated_local_tokens
        start = ((width * top_k + 1) * src) % experts
        for residue in range(experts):
            count = rounds + ((residue - start) % experts < tail)
            dest, bank = residue % ep, residue // ep
            expert_counts[dest * banks + bank] += count
            traffic[src][dest] += count
    return SourceForceEplb(tuple(expert_counts),
                          tuple(tuple(expert_counts[r*banks:(r+1)*banks]) for r in range(ep)),
                          tuple(map(tuple, traffic)), valid, allocated_local_tokens,
                          top_k, ep, sum(valid), representative_rank=owner,
                          allocated_by_rank=(allocated_by_rank[0], *allocated_by_rank[1:]) if allocated_by_rank else ())


def _deduplicated_cursor_traffic(
    ep: int,
    top_k: int,
    valid_by_rank: tuple[int, ...],
    starts_by_rank: tuple[int, ...],
    peer_assignments: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Compute exact deduplicated ``(src, token, dst)`` matrix and per-rank combine reductions."""
    period = ep // gcd(top_k, ep)
    unique = min(top_k, ep)
    dedup = [[0] * ep for _ in range(ep)]
    for src, (rows, start_s) in enumerate(zip(valid_by_rank, starts_by_rank, strict=True)):
        if rows <= 0:
            continue
        cycles, rem = divmod(rows, period)
        for step in range(period):
            weight = cycles + int(step < rem)
            if weight <= 0:
                continue
            rank_start = (start_s + step * top_k) % ep
            for offset in range(unique):
                dedup[src][(rank_start + offset) % ep] += weight
    dedup_rows = tuple(tuple(row) for row in dedup)
    reductions = tuple(
        valid_by_rank[rank] * max(0, unique - 1)
        + sum(peer_assignments[src][rank] - dedup_rows[src][rank] for src in range(ep))
        for rank in range(ep)
    )
    return dedup_rows, reductions


@dataclass(frozen=True, slots=True)
class LinkLocalityCounts:
    """Split directed peer slot counts into local, intra-node remote, and cross-node remote."""

    local_self: int
    same_node_remote: int
    cross_node_remote: int


def link_locality_counts(
    peer_assignments: Sequence[Sequence[int]],
    rank_to_node: Sequence[int],
) -> LinkLocalityCounts:
    """Classify a directed peer assignment matrix by explicit rank-to-node placement."""
    peers = len(peer_assignments)
    if len(rank_to_node) != peers or any(len(row) != peers for row in peer_assignments):
        raise ModelingError("routing_link_locality_placement_mismatch")
    local_self = same_node = cross_node = 0
    for src, row in enumerate(peer_assignments):
        for dst, amount in enumerate(row):
            if amount < 0:
                raise ModelingError("routing_link_locality_negative_count")
            if src == dst:
                local_self += amount
            elif rank_to_node[src] == rank_to_node[dst]:
                same_node += amount
            else:
                cross_node += amount
    return LinkLocalityCounts(local_self, same_node, cross_node)


@dataclass(frozen=True, slots=True)
class ContinuousBalancedRouting:
    """Conditional strongly-balanced MoE routing assumption using continuous phase cursor.

    Strictly separate from the real framework ``enable_force_eplb`` switch: uses cursor
    ``phase + top_k * (prefix[s] + t) + j`` across valid tokens without enabling Force-EPLB.
    """

    expert_rows: tuple[int, ...]
    rank_expert_rows: tuple[tuple[int, ...], ...]
    traffic: tuple[tuple[int, ...], ...]
    valid_tokens_per_rank: tuple[int, ...]
    allocated_by_rank: tuple[int, ...]
    top_k: int
    ep: int
    valid_global_tokens: int
    phase: int = 0
    representative_rank: int = 0

    @property
    def peer_assignments(self) -> tuple[tuple[int, ...], ...]:
        return self.traffic

    @property
    def local_expert_rows(self) -> tuple[int, ...]:
        return self.rank_expert_rows[self.representative_rank]

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return tuple(sum(row) for row in self.rank_expert_rows)

    @property
    def valid_local_tokens(self) -> int:
        return self.valid_tokens_per_rank[self.representative_rank]

    @property
    def rows(self) -> int:
        return sum(self.local_expert_rows)

    @property
    def active(self) -> int:
        return sum(count > 0 for count in self.local_expert_rows)

    @property
    def basis(self) -> str:
        return "continuous_balanced_integer_counts"

    def local_routing_inputs(self) -> LocalRoutingInputs:
        return LocalRoutingInputs(rank=self.representative_rank, ep=self.ep)

    def _starts_by_rank(self) -> tuple[int, ...]:
        starts: list[int] = []
        prefix = 0
        for rows in self.valid_tokens_per_rank:
            starts.append(self.phase + self.top_k * prefix)
            prefix += rows
        return tuple(starts)

    def deduplicated_peer_traffic(self) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
        """Return exact deduplicated ``(src, token, dst)`` matrix and per-rank combine reductions."""
        return _deduplicated_cursor_traffic(
            self.ep, self.top_k, self.valid_tokens_per_rank, self._starts_by_rank(), self.peer_assignments,
        )

    def link_locality(self, rank_to_node: Sequence[int]) -> LinkLocalityCounts:
        """Split directed peer slot counts into local, intra-node remote, and cross-node remote."""
        return link_locality_counts(self.peer_assignments, rank_to_node)

    def token_order(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Expand the continuous-phase cursor into concrete local top-k rows."""
        banks = len(self.expert_rows) // self.ep
        rows: list[tuple[int, tuple[int, ...]]] = []
        prefix = 0
        for source, count in enumerate(self.valid_tokens_per_rank):
            for token in range(count):
                ids: list[int] = []
                base = self.phase + self.top_k * (prefix + token)
                for slot in range(self.top_k):
                    cursor = base + slot
                    destination = cursor % self.ep
                    bank = (cursor // self.ep) % banks
                    ids.append(destination * banks + bank)
                rows.append((source, tuple(ids)))
            prefix += count
        return tuple(rows)

    def token_route_witnesses(self) -> tuple[TokenRouteWitness, ...]:
        """Expand the continuous-phase cursor into conserved ``TokenRouteWitness`` records."""
        banks = len(self.expert_rows) // self.ep
        witnesses: list[TokenRouteWitness] = []
        for tok_idx, (source, ordered_ids) in enumerate(self.token_order()):
            for choice, expert in enumerate(ordered_ids):
                witnesses.append(TokenRouteWitness(
                    source, tok_idx, choice, expert // banks, expert % banks, len(witnesses),
                ))
        return tuple(witnesses)

    def payload_matrix(
        self,
        row_bytes: int | float,
        *,
        reverse: bool = False,
    ) -> tuple[tuple[int | float, ...], ...]:
        """Local cells have source work but never consume a network link."""
        return tuple(
            tuple(
                0 if src == dst else row_bytes * (
                    self.peer_assignments[dst][src] if reverse else self.peer_assignments[src][dst]
                )
                for dst in range(self.ep)
            )
            for src in range(self.ep)
        )


def continuous_balanced_ledger(
    experts: int,
    ep: int,
    top_k: int,
    valid_by_rank: tuple[int, ...],
    *,
    allocated_by_rank: tuple[int, ...] | None = None,
    phase: int = 0,
    owner: int = 0,
) -> ContinuousBalancedRouting:
    """Count continuous-phase strongly-balanced routing without expanding all tokens.

    Uses cursor ``c = phase + top_k * (prefix[s] + t) + j``, mapping ``d = c mod ep``
    and ``e = d * (experts // ep) + ((c // ep) mod (experts // ep))``.
    Guarantees ``max(expert_rows) - min(expert_rows) <= 1``.
    """
    if ep <= 0 or experts <= 0 or experts % ep != 0 or not 0 < top_k <= experts:
        raise ModelingError("continuous_balanced_invalid_expert_geometry")
    if phase < 0 or not 0 <= owner < ep or len(valid_by_rank) != ep:
        raise ModelingError("continuous_balanced_invalid_rank_or_phase")
    if any(type(v) is not int or v < 0 for v in valid_by_rank):
        raise ModelingError("continuous_balanced_invalid_valid_counts")
    alloc = valid_by_rank if allocated_by_rank is None else allocated_by_rank
    if len(alloc) != ep or any(
        type(a) is not int or a < v for v, a in zip(valid_by_rank, alloc, strict=True)
    ):
        raise ModelingError("continuous_balanced_invalid_allocated_counts")
    banks = experts // ep
    expert_counts = [0] * experts
    traffic = [[0] * ep for _ in range(ep)]
    prefix = 0
    for src, rows in enumerate(valid_by_rank):
        rounds, tail = divmod(rows * top_k, experts)
        start = (phase + top_k * prefix) % experts
        for residue in range(experts):
            count = rounds + int((residue - start) % experts < tail)
            dest, bank = residue % ep, residue // ep
            expert_counts[dest * banks + bank] += count
            traffic[src][dest] += count
        prefix += rows
    return ContinuousBalancedRouting(
        expert_rows=tuple(expert_counts),
        rank_expert_rows=tuple(tuple(expert_counts[r * banks : (r + 1) * banks]) for r in range(ep)),
        traffic=tuple(tuple(row) for row in traffic),
        valid_tokens_per_rank=valid_by_rank,
        allocated_by_rank=alloc,
        top_k=top_k,
        ep=ep,
        valid_global_tokens=sum(valid_by_rank),
        phase=phase,
        representative_rank=owner,
    )


@dataclass(frozen=True, slots=True)
class GroupedBalancedRouting:
    """Deterministic strongly-balanced grouped top-k allocation preserving per-token destination sets."""

    expert_rows: tuple[int, ...]
    rank_expert_rows: tuple[tuple[int, ...], ...]
    traffic: tuple[tuple[int, ...], ...]
    deduplicated_traffic: tuple[tuple[int, ...], ...]
    deduplicated_combine_reductions: tuple[int, ...]
    ordered_routes: tuple[TokenRouteWitness, ...]
    valid_tokens_per_rank: tuple[int, ...]
    allocated_by_rank: tuple[int, ...]
    top_k: int
    ep: int
    groups_used: int
    max_groups: int
    valid_global_tokens: int
    representative_rank: int = 0

    @property
    def peer_assignments(self) -> tuple[tuple[int, ...], ...]:
        return self.traffic

    @property
    def local_expert_rows(self) -> tuple[int, ...]:
        return self.rank_expert_rows[self.representative_rank]

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return tuple(sum(row) for row in self.rank_expert_rows)

    @property
    def basis(self) -> str:
        return "grouped_balanced_integer_counts"

    def deduplicated_peer_traffic(self) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
        return self.deduplicated_traffic, self.deduplicated_combine_reductions

    def token_route_witnesses(self) -> tuple[TokenRouteWitness, ...]:
        return self.ordered_routes


def grouped_balanced_ledger(
    experts: int,
    ep: int,
    top_k: int,
    valid_by_rank: tuple[int, ...],
    *,
    groups_used: int,
    max_groups: int,
    allocated_by_rank: tuple[int, ...] | None = None,
    owner: int = 0,
) -> GroupedBalancedRouting:
    """Construct a legal strongly-balanced grouped top-k routing ledger with per-token destination sets.

    Each token selects ``groups_used`` distinct destination groups (``<= max_groups``),
    taking ``top_k // groups_used`` experts per selected group. Preserves both slot matrix
    ``M`` and deduplicated ``(src, token, dst)`` matrix so token-deduplicating transports
    distinguish group fan-out even when expert histograms and ``M`` are identical.
    """
    if ep <= 0 or experts <= 0 or experts % ep != 0 or not 0 < top_k <= experts:
        raise ModelingError("grouped_balanced_invalid_expert_geometry")
    banks = experts // ep
    if not 1 <= groups_used <= min(max_groups, ep) or top_k % groups_used != 0:
        raise ModelingError("grouped_balanced_invalid_group_fanout")
    width = top_k // groups_used
    if banks % width != 0 or width > banks:
        raise ModelingError("grouped_balanced_invalid_experts_per_group")
    if not 0 <= owner < ep or len(valid_by_rank) != ep or any(type(v) is not int or v < 0 for v in valid_by_rank):
        raise ModelingError("grouped_balanced_invalid_valid_counts")
    alloc = valid_by_rank if allocated_by_rank is None else allocated_by_rank
    if len(alloc) != ep or any(
        type(a) is not int or a < v for v, a in zip(valid_by_rank, alloc, strict=True)
    ):
        raise ModelingError("grouped_balanced_invalid_allocated_counts")

    expert_counts = [0] * experts
    peer_rows = [[0] * ep for _ in range(ep)]
    dedup_rows = [[0] * ep for _ in range(ep)]
    witnesses: list[TokenRouteWitness] = []
    source_combine_reductions = [0] * ep
    tok_idx = 0
    for src, count in enumerate(valid_by_rank):
        for _ in range(count):
            dest_set: set[int] = set()
            for j in range(top_k):
                visit = tok_idx * groups_used + j // width
                dst = visit % ep
                local = ((visit // ep) * width + j % width) % banks
                expert_counts[dst * banks + local] += 1
                peer_rows[src][dst] += 1
                dest_set.add(dst)
                witnesses.append(TokenRouteWitness(src, tok_idx, j, dst, local, len(witnesses)))
            for dst in dest_set:
                dedup_rows[src][dst] += 1
            source_combine_reductions[src] += max(0, len(dest_set) - 1)
            tok_idx += 1
    combine_reductions = tuple(
        source_combine_reductions[rank]
        + sum(peer_rows[src][rank] - dedup_rows[src][rank] for src in range(ep))
        for rank in range(ep)
    )
    return GroupedBalancedRouting(
        expert_rows=tuple(expert_counts),
        rank_expert_rows=tuple(tuple(expert_counts[r * banks : (r + 1) * banks]) for r in range(ep)),
        traffic=tuple(tuple(row) for row in peer_rows),
        deduplicated_traffic=tuple(tuple(row) for row in dedup_rows),
        deduplicated_combine_reductions=combine_reductions,
        ordered_routes=tuple(witnesses),
        valid_tokens_per_rank=valid_by_rank,
        allocated_by_rank=alloc,
        top_k=top_k,
        ep=ep,
        groups_used=groups_used,
        max_groups=max_groups,
        valid_global_tokens=sum(valid_by_rank),
        representative_rank=owner,
    )


def independent_topk_peak(experts_per_rank: tuple[int, ...], tokens: int, top_k: int) -> Fraction:
    """Expected peak rank load under independent uniform expert subsets."""
    experts = sum(experts_per_rank)
    if not experts_per_rank or min(experts_per_rank) <= 0 or tokens <= 0 or not 0 < top_k <= experts:
        raise ModelingError("source_force_eplb_invalid_pgf_geometry")
    coefficients: dict[tuple[int, ...], int] = {(): 1}
    for bank in experts_per_rank:
        coefficients = {
            (*loads, local): weight * comb(bank, local)
            for loads, weight in coefficients.items()
            for local in range(min(bank, top_k - sum(loads)) + 1)
        }
    one = tuple((loads, weight) for loads, weight in coefficients.items() if sum(loads) == top_k)
    distribution = {tuple(0 for _ in experts_per_rank): 1}
    for _ in range(tokens):
        expanded: Counter[tuple[int, ...]] = Counter()
        for loads, weight in distribution.items():
            for local, choices in one:
                expanded[tuple(a + b for a, b in zip(loads, local, strict=True))] += weight * choices
        distribution = dict(expanded)
    return Fraction(sum(max(loads) * weight for loads, weight in distribution.items()),
                    sum(distribution.values()))


def select(
    runtime: Software,
    layer: LayerPlan,
    *,
    tokens: int,
    valid_tokens: int,
    global_tokens: int | None,
    token_shards: int,
    valid_source_tokens: int | None,
    replica: int,
    source_geometry: _SourceGeometry | None = None,
) -> SourceForceEplb | None:
    logical, _ = split_routing_features(runtime.routing)
    return _select_source(
        _RoutingPolicy.decode(runtime.kernels, logical), runtime, layer, tokens=tokens, valid_tokens=valid_tokens,
        global_tokens=global_tokens, token_shards=token_shards, valid_source_tokens=valid_source_tokens,
        replica=replica, source_geometry=source_geometry,
    )


def _select_source(
    config: _RoutingPolicy,
    runtime: Software,
    layer: LayerPlan,
    *,
    tokens: int,
    valid_tokens: int,
    global_tokens: int | None,
    token_shards: int,
    valid_source_tokens: int | None,
    replica: int,
    source_geometry: _SourceGeometry | None = None,
) -> SourceForceEplb | None:
    if not config.source.present:
        return None
    if tokens <= 0:
        raise ModelingError("source_force_eplb_requires_positive_allocated_tokens")
    if layer.top_k <= 0:
        raise ModelingError("source_force_eplb_requires_positive_routing_width")
    if layer.zero_expert_num > 0:
        raise ModelingError("source_force_eplb_unsupported_for_zero_experts")
    p = runtime.parallel
    if not force_eplb_communicator_eligible(tp=p.tp, dp=p.dp, ep=p.ep, pcp=p.pcp, dcp=p.cp, expert_tp=p.etp):
        raise ModelingError(f"source_force_eplb_dcp_incompatible:dcp={p.cp}:tp={p.tp}:dp={p.dp}:pcp={p.pcp}")
    source = config.source.value

    def bind(rows: SourceForceEplb, transport: MoeCommMode, caller: str) -> SourceForceEplb:
        return replace(rows, transport=transport, caller_mode=caller)

    explicit_allgather = source is _ForceSource.ALLGATHER
    explicit_alltoall = source is _ForceSource.ALLTOALL
    dp_ep_mc2 = source is _ForceSource.DP_EP
    if dp_ep_mc2 and not config.native.present:
        raise ModelingError("source_force_eplb_requires_explicit_dp_ep_mc2_caller")
    if explicit_allgather or explicit_alltoall or dp_ep_mc2:
        if (config.policy is not _Policy.BALANCED or p.dp < 1 or p.ep < 2
                or replica < 0
                or runtime.moe_recipe not in {_Recipe.ALLGATHER, _Recipe.ALLTOALL}):
            raise ModelingError("source_force_eplb_requires_balanced_allgather_caller")
        transport: MoeCommMode = "mc2" if dp_ep_mc2 else "allgather" if explicit_allgather else "alltoall"
        caller = _Caller.DP_EP.value if dp_ep_mc2 else transport
        if not explicit_allgather and runtime.moe_recipe != _Recipe.ALLTOALL:
            raise ModelingError("source_force_eplb_requires_alltoall_communicator")
        if source_geometry is not None:
            g = source_geometry
            return bind(ledger(layer.num_experts, p.ep, layer.top_k, g.allocated[g.owner],
                               sum(g.valid), p.tp, g.valid, g.allocated, g.owner), transport, caller)
        if p.ep_spans_pcp:
            group = p.ep_group_coords(replica)
            owner = next(index for index, (source, _, lane) in enumerate(group) if source == replica and lane == 0)
            total = global_tokens if global_tokens is not None else tokens * len(group)
        else:
            owner = replica * min(p.tp, p.ep) % p.ep
            total = global_tokens if global_tokens is not None else tokens * p.dp
        if not 0 <= valid_tokens <= tokens or total < tokens:
            raise ModelingError("source_force_eplb_requires_declared_caller_valid_prefix")
        rows, extra = divmod(total - tokens, p.ep - 1)
        allocated = tuple(
            tokens if rank == owner else rows + int((rank - (rank > owner)) < extra)
            for rank in range(p.ep)
        )
        valid = tuple(valid_tokens if rank == owner else width for rank, width in enumerate(allocated))
        return bind(ledger(layer.num_experts, p.ep, layer.top_k, tokens, sum(valid),
                           p.tp, valid, allocated, owner), transport, caller)
    if source is _ForceSource.MC2_TP:
        if (config.policy is not _Policy.BALANCED or p.dp < 1 or p.ep < p.tp
                or p.ep % p.tp != 0 or p.ep < 2 or p.pcp < 1
                or p.pp < 1 or replica < 0
                or runtime.moe_recipe != _Recipe.ALLTOALL or token_shards != 1
                or not config.mc2_tp_slice or config.sequence_parallel):
            raise ModelingError("source_force_eplb_requires_explicit_mc2_tp_caller")
        if source_geometry is not None:
            g = source_geometry
            return bind(ledger(layer.num_experts, p.ep, layer.top_k, g.allocated[g.owner],
                               sum(g.valid), p.tp, g.valid, g.allocated, g.owner), "mc2", _Caller.MC2_TP.value)
        if (global_tokens not in (None, tokens, tokens * (p.ep // p.tp))
                or not 0 < valid_tokens <= tokens):
            raise ModelingError("source_force_eplb_requires_declared_caller_valid_prefix")
        return bind(ledger(layer.num_experts, p.ep, layer.top_k,
                           (tokens + p.tp - 1) // p.tp, valid_tokens * (p.ep // p.tp), p.tp), "mc2", _Caller.MC2_TP.value)
    if source is not _ForceSource.SP_MC2:
        raise ModelingError(_SOURCE_ERROR)
    if (config.policy is not _Policy.BALANCED or p.dp < 1 or p.ep < p.tp
            or p.ep % p.tp != 0 or p.ep < 2 or p.pcp < 1
            or p.pp < 1 or replica < 0
            or runtime.moe_recipe != _Recipe.ALLTOALL or token_shards != p.tp
            or config.partitioned or config.native != Slot.of(_Protocol.FULLMESH)):
        raise ModelingError("source_force_eplb_requires_sp_dp1_ep_tp_mc2_alltoall")
    if source_geometry is not None:
        g = source_geometry
        return bind(ledger(layer.num_experts, p.ep, layer.top_k, g.allocated[g.owner],
                           sum(g.valid), p.tp, g.valid, g.allocated, g.owner), "mc2", _Caller.SP_MC2.value)
    if (valid_source_tokens is None
            or global_tokens not in (None, tokens * p.tp, tokens * p.ep)
            or valid_tokens != min(tokens, valid_source_tokens)):
        raise ModelingError("source_force_eplb_requires_explicit_sp_valid_prefix")
    return bind(ledger(layer.num_experts, p.ep, layer.top_k, tokens,
                       valid_source_tokens * (p.ep // p.tp), p.tp), "mc2", _Caller.SP_MC2.value)


_BASE_KEYS = {"scope", "layer", "phase", "tokens", "expert_rows"}


@dataclass(frozen=True, slots=True)
class RoutingRealization:
    scope: str
    layer: int
    phase: str
    tokens: int
    expert_rows: tuple[int, ...]
    #: Explicit token -> expert identities. ``None`` retains histogram-only
    #: realizations; a source needing ids must not invent this mapping.
    topk_ids: tuple[tuple[int, ...], ...] | None = None

    def local_routing_inputs(self) -> LocalRoutingInputs:
        return LocalRoutingInputs(topk_ids=self.topk_ids, tokens=self.tokens)

    @property
    def local_expert_rows(self) -> tuple[int, ...]:
        # Explicit histograms currently declare an EP=1 scenario; every bank
        # belongs to this rank. Forced-balance cohorts supply their own slice.
        return self.expert_rows

    @property
    def rows(self) -> int:
        return sum(self.expert_rows)

    @property
    def active(self) -> int:
        return sum(value > 0 for value in self.expert_rows)

    @property
    def basis(self) -> str:
        return "declared_integer_counts"

    def to_dict(self) -> dict[str, _RoutingValue]:
        payload: dict[str, _RoutingValue] = {
            "basis": "declared_integer_counts", "scope": self.scope,
            "layer": self.layer, "phase": self.phase, "tokens": self.tokens,
            "expert_rows": self.expert_rows,
            "expert_ids": tuple(range(len(self.expert_rows))),
            "reuse": "same_scope_layer_phase_tokens",
        }
        if self.topk_ids is not None:
            payload["topk_ids"] = self.topk_ids
        return payload


def _explicit_topk_ids(
    value: _RoutingConfigValue,
    *,
    tokens: int,
    top_k: int,
    experts: int,
    rows: Sequence[int],
) -> tuple[tuple[int, ...], ...] | None:
    """Validate ids against the exact declared histogram without inference."""
    if not isinstance(value, (list, tuple)):
        raise ModelingError("routing_realization_topk_ids_must_be_2d_sequence")
    if len(value) != tokens:
        raise ModelingError(
            "routing_realization_topk_ids_must_match_tokens:"
            f"{len(value)}!={tokens}")
    counts = [0] * experts
    result = []
    for token, row in enumerate(value):
        if not isinstance(row, (list, tuple)):
            raise ModelingError(
                f"routing_realization_topk_ids_row_must_be_sequence:{token}")
        if len(row) != top_k:
            raise ModelingError(
                "routing_realization_topk_ids_must_match_top_k:"
                f"{token}:{len(row)}!={top_k}")
        seen: set[int] = set()
        ids: list[int] = []
        for expert in row:
            if type(expert) is not int or not 0 <= expert < experts:
                raise ModelingError(
                    "routing_realization_topk_ids_must_be_expert_identities:"
                    f"{token}:{expert!r}")
            if expert in seen:
                raise ModelingError(
                    f"routing_realization_topk_ids_duplicate_expert:{token}:{expert}")
            seen.add(expert)
            counts[expert] += 1
            ids.append(expert)
        result.append(tuple(ids))
    if tuple(counts) != rows:
        raise ModelingError(
            "routing_realization_topk_ids_must_agree_with_expert_rows:"
            f"{tuple(counts)}!={rows}")
    return tuple(result)


def _balanced_ep_owner(
    parallel: ParallelSpec,
    physical_rank: int,
    *,
    replica: int = 0,
    machine: Hardware | None = None,
) -> int:
    """Resolve one explicit physical rank to its EP-group shard index ``0..ep-1``."""
    from mindie_agent.sim.schema.parallel import GlobalRank, ReplicaLocalRank

    del replica
    rank = int(physical_rank)
    ep = max(1, int(parallel.ep))
    if machine is not None:
        rank_map = machine.validate_placement(parallel)
        try:
            return int(rank_map.coord_for_physical_rank(GlobalRank(rank)).ep_rank)
        except ModelingError as exc:
            raise ModelingError(f"balanced_routing_physical_rank_unknown:{rank}") from exc
    table = parallel.rank_table
    if table.present:
        for group in table.value:
            if rank in group:
                return tuple(int(item) for item in group).index(rank)
        raise ModelingError(f"balanced_routing_physical_rank_unknown:{rank}")
    if ep <= 1:
        return 0
    tp = max(1, int(parallel.tp))
    pcp = max(1, int(parallel.pcp))
    pp = max(1, int(parallel.pp))
    stage_slot, lane = divmod(rank, tp * pcp)
    rep, stage = divmod(stage_slot, pp)
    lane_typed = ReplicaLocalRank(lane)
    coords = parallel.ep_group_coords(rep, stage, lane_typed)
    return int(coords.index((rep, stage, lane_typed)))


_EXPLICIT_SELECTOR_KEYS = frozenset({
    "requests", "request_views", "expert_placement", "source_owners", "source_owner", "query_position",
})
_EXPLICIT_KEYS = _BASE_KEYS | _EXPLICIT_SELECTOR_KEYS | {
    "topk_ids", "replica", "representative_rank", "cohort",
}
_SCENARIO_ERROR = "routing_realization_requires_scope_layer_phase_tokens_counts"
_CONFIG_ERROR = "routing_configuration_requires_explicit_realizations"


def _request_id(value: JsonValue, _path: str) -> str:
    return str(value)


@dataclass(frozen=True, slots=True)
class _Selector:
    phase: str
    tokens: Slot[int]
    replica: Slot[int]
    position: Slot[int]
    cohort: bool

    @classmethod
    def decode(cls, row: WireFields) -> _Selector:
        return cls(row.optional("phase", wire_text).text_or(""), row.optional("tokens", _routing_int),
                   row.optional("replica", _routing_int), row.optional("query_position", _routing_int),
                   row.optional("cohort", wire_flag).value_or(False))

    def matches(self, phase: str, tokens: int, replica: int, positions: frozenset[int]) -> bool:
        if self.phase != phase:
            return False
        if not self.cohort and (self.replica.value_or(replica) != replica or self.tokens.value_or(-1) != tokens):
            return False
        return not self.position.present or self.position.value in positions


@dataclass(frozen=True, slots=True)
class _RequestKey:
    request_id: str
    position: Slot[int]

    @classmethod
    def decode(cls, row: WireFields) -> _RequestKey:
        value = row.declared("query_position").value_or(JsonNull.NULL)
        if not is_wire_null(value) and type(value) is not int:
            raise ModelingError("explicit_token_routing_query_position_invalid")
        return cls(row.optional("request_id", _request_id).text_or(""),
                   Slot.of(value) if type(value) is int else EMPTY_SLOT)

    def matches(self, actual: Mapping[str, _QueryView]) -> bool:
        return self.request_id in actual and (
            not self.position.present or actual[self.request_id].context.value_or(-1) == self.position.value
        )


_RequestRows: TypeAlias = tuple[tuple[_RequestKey, WireFields], ...]


def _request_keys(row: WireFields) -> Slot[_RequestRows]:
    key = "requests" if "requests" in row.data else "request_views"
    raw = row.declared(key).value_or(JsonNull.NULL)
    if is_wire_null(raw):
        return EMPTY_SLOT
    records = _routing_array(raw, "explicit_token_routing_requests_must_be_sequence")
    result: list[tuple[_RequestKey, WireFields]] = []
    for record in records:
        if not is_json_object(record):
            raise ModelingError("explicit_token_routing_request_must_be_mapping")
        entry = WireFields(record, "request")
        result.append((_RequestKey.decode(entry), entry))
    return Slot.of(tuple(result))


def _decode_explicit(
    declarations: Sequence[WireFields], *, runtime: Software, layer: LayerPlan, phase: str, valid_tokens: int,
    views: Iterable[_RoutingView] | None, replica: int, physical_rank: int | None, query_position: int | None,
    machine: Hardware | None,
) -> Slot[_ExplicitInputs]:
    actual = _norm_views(views)
    positions = {view.context.value_or(-1) for view in actual.values()}
    if query_position is not None:
        positions.add(query_position)
    visible = frozenset(positions)
    # Select by logical rows, never by the capacity of the captured graph.
    selected: list[tuple[_Selector, WireFields, Slot[_RequestRows]]] = []
    phase_declared = False
    for row in declarations:
        selector = _Selector.decode(row)
        phase_declared |= selector.phase == phase
        if not selector.matches(phase, valid_tokens, replica, visible):
            continue
        requests = _request_keys(row)
        if requests.present and (not actual or not all(key.matches(actual) for key, _ in requests.value)):
            continue
        selected.append((selector, row, requests))
    if len(selected) > 1:
        raise ModelingError("routing_realization_ambiguous_query_position_or_source")
    if not selected:
        if runtime.parallel.ep > 1 and valid_tokens > 0 and phase_declared:
            raise ModelingError("routing_realization_requires_matching_explicit_token_ledger")
        return EMPTY_SLOT
    selector, row, requests = selected[0]
    rank = physical_rank
    if rank is not None and runtime.parallel.ep > 1:
        rank = _balanced_ep_owner(runtime.parallel, rank, replica=replica, machine=machine)
    return Slot.of(_decode_inputs(row, selector, requests, actual, layer.num_experts, valid_tokens, replica, rank))


def _scoped_declarations(routing: JsonObject, layer: LayerPlan) -> tuple[list[WireFields], list[WireFields]]:
    """Validate the envelope once and bind only payloads for the selected scope and layer."""
    table = WireFields.from_tree(routing, "routing", fields=("realizations",))
    declarations = _routing_array(table.declared("realizations").value_or([]), _CONFIG_ERROR)
    explicit: list[WireFields] = []
    histograms: list[WireFields] = []
    for declaration in declarations:
        if not is_json_object(declaration) or declaration.keys() - _EXPLICIT_KEYS:
            raise ModelingError(_SCENARIO_ERROR)
        row = WireFields(declaration, "realization")
        if row.text("scope") != layer.scope or row.declared("layer") != Slot.of(layer.index):
            continue
        if _EXPLICIT_SELECTOR_KEYS.intersection(declaration):
            explicit.append(row)
        else:
            histograms.append(row)
    return explicit, histograms


def _select_histogram_realization(
    matching: Sequence[WireFields],
    *,
    runtime: Software,
    layer: LayerPlan,
    phase: str,
    tokens: int,
    valid_tokens: int,
    global_tokens: int | None,
) -> RoutingRealization:
    local_caller = runtime.moe_recipe == _Recipe.LOCAL
    # PCP splits queries before this histogram is applied, and PP only places
    # layers. Neither changes the local top-k ledger, so both may compose.
    if (
        (runtime.parallel.ep != 1 and not local_caller)
        or runtime.parallel.pcp < 1
        or runtime.parallel.pp < 1
        or runtime.moe_recipe not in _LOCAL_RECIPES
    ):
        raise ModelingError("routing_realization_requires_ep1_pcp1_unchunked_alltoall")
    if layer.router_groups > 1 and layer.router_group_topk < layer.router_groups:
        raise ModelingError("routing_realization_requires_unrestricted_expert_groups")
    if tokens != valid_tokens or global_tokens not in (None, tokens):
        raise ModelingError("routing_realization_requires_unpadded_local_tokens")
    selected = [
        item for item in matching
        if item.text("phase") == phase and item.declared("tokens") == Slot.of(tokens)
    ]
    if len(selected) != 1:
        raise ModelingError(
            f"routing_realization_requires_one_matching_scenario:"
            f"{layer.scope}:{layer.index}:{phase}:{tokens}"
        )
    item = selected[0]
    reason = "routing_realization_must_conserve_integer_topk_assignments"
    rows = _integer_values(_routing_array(item.declared("expert_rows").value_or(JsonNull.NULL), reason), reason)
    if (
        type(item.data["tokens"]) is not int
        or type(item.data["layer"]) is not int
        or len(rows) != layer.num_experts
        or any(not 0 <= count <= tokens for count in rows)
        or sum(rows) != tokens * layer.top_k
    ):
        raise ModelingError("routing_realization_must_conserve_integer_topk_assignments")
    topk_ids = None
    raw_ids = item.declared("topk_ids")
    if raw_ids.present:
        topk_ids = _explicit_topk_ids(
            raw_ids.value,
            tokens=tokens,
            top_k=layer.top_k,
            experts=layer.num_experts,
            rows=rows,
        )
    return RoutingRealization(layer.scope, layer.index, phase, tokens, rows, topk_ids)


def select_realization(
    runtime: Software,
    layer: LayerPlan,
    *,
    phase: str,
    tokens: int,
    valid_tokens: int,
    global_tokens: int | None = None,
    token_shards: int = 1,
    valid_source_tokens: int | None = None,
    replica: int = 0,
    views: Iterable[_RoutingView] | None = None,
    physical_rank: int | None = None,
    query_position: int | None = None,
    source_geometry: _SourceGeometry | None = None,
    explicit_physical_rank: bool = False,
    machine: Hardware | None = None,
) -> BalancedRouting | SourceForceEplb | RoutingRealization | ExplicitTokenRouting | None:
    raw, _ = split_routing_features(runtime.routing)
    # INV-FORCE-EPLB-AND-SPEC-COMMIT: an explicit caller cannot fall through to balanced routing.
    config = _RoutingPolicy.decode(runtime.kernels, raw)
    if not config.source.present and runtime.sharding_overrides.force_eplb_mode != _Caller.OFF.value:
        raise ModelingError("source_force_eplb_requires_caller_descriptor")
    forced = _select_source(
        config, runtime, layer, tokens=tokens, valid_tokens=valid_tokens,
        global_tokens=global_tokens, token_shards=token_shards,
        valid_source_tokens=valid_source_tokens, replica=replica, source_geometry=source_geometry,
    )
    if forced is not None:
        transport = runtime.sharding_overrides.force_eplb_transport
        if transport and transport != forced.transport:
            raise ModelingError("source_force_eplb_transport_mismatch")
        return forced
    if config.policy is _Policy.BALANCED:
        owner = (
            source_geometry.owner if source_geometry is not None
            else _balanced_ep_owner(
                runtime.parallel, int(physical_rank), replica=int(replica), machine=machine,
            ) if explicit_physical_rank and physical_rank is not None
            else None
        )
        return balanced_realization(
            runtime, layer, tokens=tokens, valid_tokens=valid_tokens,
            global_tokens=global_tokens, token_shards=token_shards,
            valid_source_tokens=valid_source_tokens, replica=replica, owner=owner,
        )
    if config.policy is not _Policy.EXPLICIT:
        raise ModelingError(_CONFIG_ERROR)
    explicit, plain = _scoped_declarations(raw, layer)
    if explicit:
        inputs = _decode_explicit(
            explicit, runtime=runtime, layer=layer, phase=phase, valid_tokens=valid_tokens, views=views,
            replica=replica, physical_rank=physical_rank, query_position=query_position, machine=machine,
        )
        return _explicit_routing(inputs.value, layer, phase, replica) if inputs.present else None
    if not plain:
        return None
    return _select_histogram_realization(
        plain,
        runtime=runtime,
        layer=layer,
        phase=phase,
        tokens=tokens,
        valid_tokens=valid_tokens,
        global_tokens=global_tokens,
    )



@dataclass(frozen=True, slots=True)
class ExplicitTokenRouting:
    """Exact source-token assignments and physical EP peer cells.

    The ledger carries logical top-k expert identity, the logical->physical
    expert placement, and one physical EP source owner per token.  It is not a
    statistical moment: peer_assignments are integer full-frame assignment
    counts and payload_matrix is their local-diagonal-free byte projection.
    """
    scope: str
    layer: int
    phase: str
    tokens: int
    topk_ids: tuple[tuple[int, ...], ...]
    expert_placement: tuple[tuple[int, int], ...]
    source_owners: tuple[int, ...]
    expert_rows: tuple[int, ...]
    rank_expert_rows: tuple[tuple[int, ...], ...]
    peer_assignments: tuple[tuple[int, ...], ...]
    representative_rank: int = 0
    replica: int = 0
    request_ids: tuple[str, ...] = ()
    query_positions: tuple[int, ...] = ()
    basis: str = "explicit_token_routing_integer"

    def local_routing_inputs(self) -> LocalRoutingInputs:
        return LocalRoutingInputs(
            topk_ids=self.topk_ids, source_owners=self.source_owners, rank=self.representative_rank,
            tokens=self.tokens, ep=self.ep,
        )

    @property
    def local_expert_rows(self) -> tuple[int, ...]:
        if 0 <= self.representative_rank < len(self.rank_expert_rows):
            return self.rank_expert_rows[self.representative_rank]
        return tuple(0 for _ in range(len(self.expert_rows) // max(1, len(self.peer_assignments))))

    @property
    def traffic(self) -> tuple[tuple[int, ...], ...]:
        return self.peer_assignments

    @property
    def ep(self) -> int:
        return len(self.peer_assignments)

    @property
    def local_weight_expert_ids(self) -> tuple[int, ...]:
        """Contiguous weight-bank slots owned by the representative rank."""
        return tuple(range(len(self.local_expert_rows)))

    @property
    def representative_expert_ids(self) -> tuple[int, ...]:
        """Logical expert ids in this rank's bank, ordered by physical bank."""
        placed = sorted(
            (bank, expert) for expert, (rank, bank) in enumerate(self.expert_placement)
            if rank == self.representative_rank)
        return tuple(expert for _bank, expert in placed)

    @property
    def rows(self) -> int:
        return sum(self.local_expert_rows)

    @property
    def active(self) -> int:
        return sum(value > 0 for value in self.local_expert_rows)

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return tuple(sum(row[destination] for row in self.peer_assignments)
                     for destination in range(len(self.peer_assignments)))

    @property
    def valid_local_tokens(self) -> int:
        return sum(1 for owner in self.source_owners
                   if owner == self.representative_rank)

    @property
    def source_partitions(self) -> int:
        return 1

    def payload_matrix(
        self,
        row_bytes: int | float,
        *,
        reverse: bool = False,
    ) -> tuple[tuple[int, ...], ...]:
        """Integer assignment cells as physical bytes; self cells are local."""
        size = len(self.peer_assignments)
        return tuple(tuple(0 if src == dst else int(row_bytes) * (
            self.peer_assignments[dst][src] if reverse else
            self.peer_assignments[src][dst])
            for dst in range(size)) for src in range(size))

    def receipt(self) -> dict[str, _RoutingValue]:
        """Immutable consumed-object coverage for profiler/caller checks."""
        return {
            "basis": self.basis, "scope": self.scope, "layer": self.layer,
            "phase": self.phase, "tokens": self.tokens,
            "request_ids": self.request_ids,
            "query_positions": self.query_positions,
            "source_owners": self.source_owners,
            "expert_placement": self.expert_placement,
            "representative_rank": self.representative_rank,
            "rank_assignment_rows": self.rank_assignment_rows,
            "rows": self.rows, "active": self.active,
            "valid_local_tokens": self.valid_local_tokens,
            "topk_ids": self.topk_ids,
            "peer_assignments": self.peer_assignments,
        }

    def to_dict(self) -> dict[str, _RoutingValue]:
        return {
            "basis": self.basis, "scope": self.scope, "layer": self.layer,
            "phase": self.phase, "tokens": self.tokens,
            "global_tokens": self.tokens,
            "expert_rows": self.expert_rows,
            "global_expert_rows": self.expert_rows,
            "expert_ids": tuple(range(len(self.expert_rows))),
            "expert_placement": self.expert_placement,
            "source_owners": self.source_owners,
            "topk_ids": self.topk_ids,
            "rank_expert_rows": self.rank_expert_rows,
            "peer_assignments": self.peer_assignments,
            "rank_assignment_rows": self.rank_assignment_rows,
            "rows": self.rows, "active": self.active,
            "local_expert_rows": self.local_expert_rows,
            "local_weight_expert_ids": self.local_weight_expert_ids,
            "representative_expert_ids": self.representative_expert_ids,
            "valid_local_tokens": self.valid_local_tokens,
            "valid_global_tokens": self.tokens,
            "representative_rank": self.representative_rank,
            "replica": self.replica,
            "request_ids": self.request_ids,
            "query_positions": self.query_positions,
            "source_partitions": self.source_partitions,
            "rank_timing_assumption": "declared_physical_rank_compute",
            "token_identities": "explicit",
            "expert_rows_basis": "explicit_token_route",
            "reuse": "explicit_token_routing_positions",
            "communication_assumption": "integer_token_source_to_physical_ep_destination",
        }


def _routing_array(value: JsonValue, reason: str) -> Sequence[JsonValue]:
    if isinstance(value, (list, tuple)):
        return value
    raise ModelingError(reason)


def _routing_int(value: JsonValue, _path: str = "") -> int:
    if isinstance(value, (str, int, float)):
        return int(value)
    raise ModelingError("routing_realization_requires_integer_field")


def _integer_values(values: Sequence[_RoutingConfigValue], reason: str) -> tuple[int, ...]:
    result = []
    for item in values:
        if type(item) is not int:
            raise ModelingError(reason)
        result.append(item)
    return tuple(result)


def _routing_ranges(value: JsonValue, _path: str) -> tuple[tuple[int, int], ...]:
    reason = "explicit_token_routing_request_ranges_must_be_pairs"
    result = []
    for entry in _routing_array(value, reason):
        pair = _routing_array(entry, reason)
        if len(pair) != 2:
            raise ModelingError(reason)
        result.append((_routing_int(pair[0]), _routing_int(pair[1])))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _QueryView:
    q_len: Slot[int]
    context: Slot[int]
    ranges: tuple[tuple[int, int], ...]


def _norm_views(views: Iterable[_RoutingView] | None) -> dict[str, _QueryView]:
    """Consume each view once so selection and ledger validation share identical query geometry."""
    result: dict[str, _QueryView] = {}
    for view in views or ():
        if isinstance(view, RequestView):
            result[view.request_id] = _QueryView(Slot.of(view.q_len), Slot.of(view.context), view.query_ranges)
            continue
        row = WireFields.from_tree(view, "request_view", fields=("request_id", "q_len", "context", "query_ranges"))
        request_id = row.optional("request_id", _request_id)
        if request_id.present:
            result[request_id.value] = _QueryView(
                row.optional("q_len", _routing_int), row.optional("context", _routing_int),
                row.optional("query_ranges", _routing_ranges).value_or(()),
            )
    return result


_EXPLICIT_LEDGER_CACHE_SIZE = 128
_ExplicitLedgerResult = tuple[
    tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], int, int,
]
_ExplicitLedger = Callable[
    [tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...], tuple[int, ...], int, int],
    _ExplicitLedgerResult,
]
_cache_explicit_ledger: Callable[[_ExplicitLedger], _ExplicitLedger] = lru_cache(maxsize=_EXPLICIT_LEDGER_CACHE_SIZE)


@_cache_explicit_ledger
def _explicit_ledger(
    topk: tuple[tuple[int, ...], ...], placement: tuple[tuple[int, int], ...],
    source_owners: tuple[int, ...], experts: int, top_k: int,
) -> _ExplicitLedgerResult:
    """Build the shared cohort matrix once; per-replica projection is cheap."""
    if type(experts) is not int or experts < 1 or type(top_k) is not int or top_k < 1:
        raise ModelingError("explicit_token_routing_requires_positive_expert_geometry")
    if len(source_owners) != len(topk):
        raise ModelingError(
            "explicit_token_routing_source_owner_count_must_match_tokens:"
            f"{len(source_owners)}!={len(topk)}")
    ranks = sorted({rank for rank, _bank in placement})
    ep = max(ranks) + 1 if ranks else 1
    if ranks and ranks != list(range(ep)):
        raise ModelingError("explicit_token_routing_physical_ranks_must_be_contiguous")
    if ep > experts or experts % ep:
        raise ModelingError(
            "explicit_token_routing_requires_divisible_physical_expert_banks:"
            f"{experts}%{ep}")
    local = experts // ep
    occupied = set()
    for expert, (rank, bank) in enumerate(placement):
        if not 0 <= bank < local:
            raise ModelingError(
                f"explicit_token_routing_bank_out_of_range:{expert}:{bank}")
        if (rank, bank) in occupied:
            raise ModelingError(
                f"explicit_token_routing_duplicate_physical_bank:{rank}:{bank}")
        occupied.add((rank, bank))
    rank_rows = [[0] * local for _ in range(ep)]
    expert_rows = [0] * experts
    peer = [[0] * ep for _ in range(ep)]
    for token, ids in enumerate(topk):
        if len(ids) != top_k:
            raise ModelingError(
                f"explicit_token_routing_topk_row_length_mismatch:{token}")
        seen = set()
        src = source_owners[token]
        if type(src) is not int or not 0 <= src < ep:
            raise ModelingError(f"explicit_token_routing_source_owner_out_of_ep:{src}")
        for expert in ids:
            if type(expert) is not int or not 0 <= expert < experts:
                raise ModelingError(
                    f"explicit_token_routing_logical_expert_invalid:{token}:{expert!r}")
            if expert in seen:
                raise ModelingError(
                    f"explicit_token_routing_duplicate_expert:{token}:{expert}")
            seen.add(expert)
            rank, bank = placement[expert]
            dst = rank
            expert_rows[expert] += 1
            rank_rows[dst][bank] += 1
            peer[src][dst] += 1
    return (tuple(expert_rows), tuple(tuple(row) for row in rank_rows),
            tuple(tuple(row) for row in peer), ep, local)


def _normalize_placement(placement_raw: JsonValue, experts: int) -> tuple[tuple[int, int], ...]:
    """Resolve the accepted rank / (rank, bank) shorthand once.

    The original interface accepts ``[0, [0, 1], 1, ...]`` as well as all
    ``(rank, bank)`` pairs.  An omitted bank means the expert's position in
    its local contiguous bank.  Binding must produce one concrete table so
    validation, exported local ids and every consumer see the same physical
    slots; leaving ``None`` in the stored tuple makes later sorting or slot
    comparison depend on the caller.
    """
    placements = _routing_array(placement_raw, "explicit_token_routing_expert_placement_pair_required")
    if len(placements) != experts:
        raise ModelingError("explicit_token_routing_expert_placement_length_mismatch")
    parsed = []
    for value in placements:
        rank: JsonValue
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ModelingError("explicit_token_routing_expert_placement_pair_required")
            rank, bank = value
        else:
            rank, bank = value, None
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ModelingError("explicit_token_routing_physical_rank_invalid")
        if rank < 0:
            raise ModelingError("explicit_token_routing_physical_rank_invalid")
        if bank is not None:
            if isinstance(bank, bool) or not isinstance(bank, int):
                raise ModelingError("explicit_token_routing_physical_bank_invalid")
            if bank < 0:
                raise ModelingError("explicit_token_routing_physical_bank_invalid")
        parsed.append((rank, bank))
    ranks = sorted({rank for rank, _bank in parsed})
    ep = max(ranks) + 1 if ranks else 1
    if ranks != list(range(ep)):
        raise ModelingError("explicit_token_routing_physical_ranks_must_be_contiguous")
    if ep > experts or experts % ep:
        raise ModelingError(
            "explicit_token_routing_requires_divisible_physical_expert_banks:"
            f"{experts}%{ep}")
    local = experts // ep
    concrete = []
    for expert, (rank, bank) in enumerate(parsed):
        slot = expert % local if bank is None else bank
        if slot >= local:
            raise ModelingError(
                f"explicit_token_routing_bank_out_of_range:{expert}:{slot}")
        concrete.append((rank, slot))
    return tuple(concrete)


_TopK: TypeAlias = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class _RequestRoute:
    request_id: str
    position: Slot[int]
    context: Slot[int]
    query_ranges: tuple[tuple[int, int], ...]
    topk: _TopK
    owners: Slot[tuple[int, ...]]

    def validate(self, view: _QueryView) -> None:
        if view.q_len.present and view.q_len.value != len(self.topk):
            raise ModelingError(f"explicit_token_routing_request_q_len_mismatch:{self.request_id}")
        if self.position.present and view.context.present and self.position != view.context:
            raise ModelingError(f"explicit_token_routing_query_position_mismatch:{self.request_id}")
        if self.context.present and view.context.present and self.context != view.context:
            raise ModelingError(f"explicit_token_routing_request_context_mismatch:{self.request_id}")
        if self.query_ranges and view.ranges and self.query_ranges != view.ranges:
            raise ModelingError(f"explicit_token_routing_request_ranges_mismatch:{self.request_id}")


@dataclass(frozen=True, slots=True)
class _Assignments:
    topk: _TopK
    owners: tuple[int, ...]
    missing_owner: bool
    request_ids: tuple[str, ...] = ()
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _ExplicitInputs:
    assignments: _Assignments
    placement: tuple[tuple[int, int], ...]
    representative: int


def _owner(value: JsonValue, _path: str) -> int:
    if type(value) is not int:
        raise ModelingError(f"explicit_token_routing_source_owner_out_of_ep:{value}")
    return value


def _topk_rows(ids: Sequence[JsonValue], reason: str, *, single: bool) -> _TopK:
    if single:
        return (_integer_values(ids, reason),)
    return tuple(_integer_values(_routing_array(row, reason), reason) for row in ids)


def _request_route(key: _RequestKey, row: WireFields, default_owner: Slot[int]) -> _RequestRoute:
    request_id = key.request_id
    if not request_id:
        raise ModelingError("explicit_token_routing_request_id_required")
    q_len = row.declared("q_len").value_or(JsonNull.NULL)
    if type(q_len) is not int or q_len < 0:
        raise ModelingError("explicit_token_routing_request_q_len_invalid")
    position = key.position
    if "query_position" not in row.data:
        start = row.declared("query_start").value_or(JsonNull.NULL)
        if not is_wire_null(start):
            if type(start) is not int:
                raise ModelingError("explicit_token_routing_query_position_invalid")
            position = Slot.of(start)
    reason = f"explicit_token_routing_request_topk_rows_required:{request_id}"
    ids = _routing_array(row.declared("topk_ids").value_or(JsonNull.NULL), reason)
    single = q_len == 1 and bool(ids) and all(type(item) is int for item in ids)
    if len(ids) != q_len and not single:
        raise ModelingError(reason)
    topk = _topk_rows(ids, f"explicit_token_routing_request_topk_shape_invalid:{request_id}", single=single)
    per_row = row.declared("source_owners").value_or(JsonNull.NULL)
    if not is_wire_null(per_row):
        if not isinstance(per_row, list) or len(per_row) != q_len:
            raise ModelingError(f"explicit_token_routing_request_source_owner_count_mismatch:{request_id}")
        owners = Slot.of(_integer_values(per_row, f"explicit_token_routing_source_owner_out_of_ep:{request_id}"))
    else:
        name = "source_owner" if "source_owner" in row.data else "source_rank"
        owner = row.optional(name, _owner)
        if not owner.present:
            owner = default_owner
        owners = owner.map(lambda value: (value,) * q_len)
    return _RequestRoute(request_id, position, row.optional("context", _routing_int),
                         row.optional("query_ranges", _routing_ranges).value_or(()), topk, owners)


def _request_assignments(
    requests: tuple[_RequestRoute, ...], actual: Mapping[str, _QueryView], replica: int, fallback: Slot[tuple[int, ...]],
) -> _Assignments:
    ids: list[str] = []
    positions: list[int] = []
    owners: list[int] = []
    topk: list[tuple[int, ...]] = []
    missing = False
    for request in requests:
        request.validate(actual[request.request_id])
        size = len(request.topk)
        if request.owners.present:
            owners.extend(request.owners.value)
        elif fallback.present:
            owners.extend(fallback.value[len(topk):len(topk) + size])
        elif size:
            owners.extend((replica,) * size)
            missing = True
        ids.extend((request.request_id,) * size)
        positions.extend((request.position.value_or(-1),) * size)
        topk.extend(request.topk)
    return _Assignments(tuple(topk), tuple(owners), missing, tuple(ids), tuple(positions))


def _decode_assignments(
    row: WireFields, requests: Slot[_RequestRows], actual: Mapping[str, _QueryView], replica: int,
) -> _Assignments:
    raw = row.declared("source_owners").value_or(JsonNull.NULL)
    if requests.present:
        default = row.optional("source_owner", _owner)
        routes = tuple(_request_route(key, fields, default) for key, fields in requests.value)
        fallback: Slot[tuple[int, ...]] = EMPTY_SLOT
        if not is_wire_null(raw) and any(route.topk and not route.owners.present for route in routes):
            size = sum(len(route.topk) for route in routes)
            if type(raw) is int:
                fallback = Slot.of((raw,) * size)
            elif isinstance(raw, list) and len(raw) == size:
                fallback = Slot.of(_integer_values(raw, "explicit_token_routing_source_owner_out_of_ep"))
            else:
                length = len(raw) if isinstance(raw, list) else type(raw).__name__
                raise ModelingError(f"explicit_token_routing_source_owner_count_must_match_tokens:{length}!={size}")
        return _request_assignments(routes, actual, replica, fallback)
    reason = "explicit_token_routing_topk_ids_required"
    ids = _routing_array(row.declared("topk_ids").value_or(JsonNull.NULL), reason)
    topk = _topk_rows(ids, reason, single=bool(ids) and all(type(item) is int for item in ids))
    if is_wire_null(raw):
        owner = row.optional("source_owner", _routing_int)
        return _Assignments(topk, (owner.value_or(replica),) * len(topk), not owner.present)
    if type(raw) is int:
        return _Assignments(topk, (raw,) * len(topk), False)
    owners = _routing_array(raw, "explicit_token_routing_source_owners_must_be_sequence")
    return _Assignments(topk, tuple(map(_routing_int, owners)), False)


def _decode_inputs(
    row: WireFields, selector: _Selector, requests: Slot[_RequestRows], actual: Mapping[str, _QueryView],
    experts: int, tokens: int, replica: int, physical_rank: int | None,
) -> _ExplicitInputs:
    assignments = _decode_assignments(row, requests, actual, replica)
    total = len(assignments.topk)
    expected = selector.tokens.value_or(total) if selector.cohort else tokens
    if total != expected:
        raise ModelingError(f"explicit_token_routing_token_count_mismatch:{total}!={expected}")
    placement = _normalize_placement(row.declared("expert_placement").value_or([]), experts)
    if assignments.missing_owner and any(rank for rank, _bank in placement):
        raise ModelingError("explicit_token_routing_source_owner_required_for_ep")
    representative = physical_rank
    if representative is None:
        representative = row.optional("representative_rank", _routing_int).value_or(selector.replica.value_or(replica))
    return _ExplicitInputs(assignments, placement, representative)


def _explicit_routing(inputs: _ExplicitInputs, layer: LayerPlan, phase: str, replica: int) -> ExplicitTokenRouting:
    """Project one validated cohort ledger onto the selected EP rank."""
    rows = inputs.assignments
    expert_rows, rank_rows, peer, ep, _local = _explicit_ledger(
        rows.topk, inputs.placement, rows.owners, layer.num_experts, layer.top_k,
    )
    if not 0 <= inputs.representative < ep:
        raise ModelingError("explicit_token_routing_representative_rank_invalid")
    return ExplicitTokenRouting(
        layer.scope, layer.index, phase, len(rows.topk), rows.topk, inputs.placement, rows.owners,
        expert_rows, rank_rows, peer, inputs.representative, replica, rows.request_ids, rows.positions,
    )
