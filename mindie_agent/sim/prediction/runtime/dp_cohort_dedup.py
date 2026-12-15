# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Symmetric homogeneous DP-cohort deduplication for multi-replica execution.

[Role] Detect provably symmetric homogeneous ``dp > 1`` cohorts in
  ``graph_costs``, execute one canonical DP replica
  while preserving exact cross-DP collective contention width (EP, DCP, PCP,
  Local-TP, MC2), and conserve cluster-wide work/service/timeline accounting.
[Invariants] Fail-closed: any rank-asymmetric workload skew, differing
  ``RequestView``/``LogicalOpNode``/contracts (including ``peer_traffic``,
  ``source_force_eplb``, ``source_token_mask``), heterogeneous hardware die
  signature, asymmetric external release time, active memory ledger, offload
  policy, readiness/participant observation, stream plan, or bounded event
  trace disables deduplication and falls back transparently to full
  multi-replica simulation.  When deduplicated, per-step ``duration_ms`` and
  conserved cluster work/bytes match full multi-replica expansion to ``< 1e-9``.
[Timeouts & Locks] Pure bounded in-memory structural checks and dict scaling;
  no threads, locks, sleeps or I/O.
[Side-Effect Policy] Read-only over input ``LogicalIterationWork``/``LogicalOpNode`` graphs;
  mutates only the owning ``Engine`` accounting structures on
  explicit post-pass calls.
"""
from __future__ import annotations

import dataclasses
import os
import re
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence, Sized
from typing import TYPE_CHECKING, Protocol, TypeVar, runtime_checkable

from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import NativeSelection
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.hardware_links import Link
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

if TYPE_CHECKING:
    from ..program.stages import NativeProgram
    from .engine import Engine
    from .engine_types import Event
    from .host_submission import ScheduledIteration

_ReplicaInputs = Mapping[int, Mapping[str, "Event"]]
_RequestAliases = Mapping[str, str]
_ResourceSignature = tuple[float, int, str]
_LinkClass = tuple[str | int, ...]
_DirKey = TypeVar("_DirKey", str, _LinkClass)
_RankSignature = tuple[
    str, int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...],
    tuple[tuple[int, float], ...], tuple[tuple[int, float], ...],
]


class _CohortTopology(Protocol):
    @property
    def links(self) -> Mapping[str, Link]: ...
    @property
    def namespace(self) -> str: ...
    @property
    def has_shared_contention(self) -> bool: ...

    def ranks(self, replica: int, stage: int) -> tuple[int, ...]: ...
    def groups(self, axis: str, replica: int, stage: int) -> tuple[tuple[int, ...], ...]: ...
    def link_rail(self, link_name: str) -> int | str: ...


class _CohortPlacement(Protocol):
    @property
    def case(self) -> Case: ...
    @property
    def engine(self) -> Engine: ...
    @property
    def topology(self) -> _CohortTopology: ...


class _DedupEligibilityView(_CohortPlacement, Protocol):
    @property
    def stage_dies(self) -> Mapping[tuple[int, int], tuple[Device, ...]]: ...
    @property
    def stage_names(self) -> Mapping[tuple[int, int], Mapping[str, str]]: ...
    @property
    def readiness_report(self) -> Sized | None: ...
    @property
    def participant_profile(self) -> Sized | None: ...
    @property
    def stream_owners(self) -> Sized: ...
    @property
    def stream_quota_by_res(self) -> Sized: ...
    @property
    def stars_queues(self) -> Sized: ...
    @property
    def offload_policy(self) -> Hashable | None: ...
    @property
    def _joint_collective_trace(self) -> Sized | None: ...


class _DedupCost(Protocol):
    @property
    def counts(self) -> dict[str, int]: ...


class _DedupAccounting(Protocol):
    @property
    def work(self) -> dict[str, float]: ...
    @property
    def recipes_used(self) -> dict[str, int]: ...
    @property
    def cost(self) -> _DedupCost: ...


class _LogicalIterationWork(Protocol):
    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]: ...
    @property
    def plan(self) -> IterationPlan: ...
    @property
    def stage_count(self) -> int: ...
    @property
    def valid_tokens(self) -> int: ...
    @property
    def padded_tokens(self) -> int: ...
    @property
    def graph_bucket(self) -> Slot[int]: ...
    @property
    def mode(self) -> str: ...
    @property
    def replay_scope(self) -> str: ...
    @property
    def selections(self) -> tuple[NativeSelection, ...]: ...


@runtime_checkable
class _NativePeerShape(Protocol):
    @property
    def peer_count(self) -> int: ...
    def start_with_handles(self, engine: Engine, name: str, ready: Event) -> Event: ...


@runtime_checkable
class _RouteMatrix(Protocol):
    @property
    def route_matrix(self) -> Sequence[Sequence[int]]: ...


@runtime_checkable
class _RouteFrames(Protocol):
    def frames_for(self, rank: int) -> Mapping[int, int] | Sequence[tuple[int, int]]: ...


@runtime_checkable
class _RouteByteMatrix(Protocol):
    @property
    def route_matrix_bytes(self) -> Sequence[Sequence[float]]: ...


@runtime_checkable
class _RoutePayload(Protocol):
    def payload_bytes(self, source: int, destination: int) -> float: ...


@runtime_checkable
class _PayloadBasis(Protocol):
    def payload_basis_for(self, rank: int) -> str: ...


@runtime_checkable
class _LocalFrames(Protocol):
    def local_frames_for(self, rank: int) -> int: ...

_ENV_TOGGLE = "MINDIE_SIM_DP_DEDUP"
_FALSE_TOKENS = frozenset({"0", "off", "false", "no"})
_SYMMETRIC_LINK_SEMANTICS = frozenset({"per_pair", "per_port", "fully_connected", "mesh"})
_PORT_SEMANTICS = frozenset({"per_port", "fully_connected", "mesh"})
_MIN_DEDUP_REPLICAS = 2
_CANONICAL_INDEX = 0
_BYTE_RECIPROCITY_REL_TOL = 1e-9
_BYTE_SIG_ROUND_DIGITS = 6
_NATIVE_MC2_FAMILIES = frozenset({"mc2_protocol", "mc2_transport"})
_PAIR_RE = re.compile(r"^(?P<pfx>.+):pair(?P<src>\d+)>(?P<dst>\d+)$")
_PORT_RE = re.compile(r"^(?P<pfx>.+):(?P<dir>tx|rx):port(?P<rk>\d+)$")
_UB_INJ_RE = re.compile(r"^(?P<pfx>.*)ub_inj:(?P<dir>tx|rx):r(?P<rk>\d+)$")


def dp_dedup_enabled() -> bool:
    """True unless explicitly disabled via ``MINDIE_SIM_DP_DEDUP=0``."""
    raw = os.environ.get(_ENV_TOGGLE, "1").strip().lower()
    return raw not in _FALSE_TOKENS


def _norm_str(value: str, self_prefix: str, req_map: _RequestAliases) -> str:
    out = value.replace(self_prefix, "__self__:") if self_prefix and self_prefix in value else value
    if req_map:
        mapped = req_map.get(out)
        if mapped is not None:
            return mapped
        for raw_id, alias in req_map.items():
            if raw_id in out:
                out = out.replace(raw_id, alias)
    return out


def _values_symmetric(
    v0: JsonValue,
    vr: JsonValue,
    self0: str,
    req0: _RequestAliases,
    self_r: str,
    req_r: _RequestAliases,
) -> bool:
    """Compare canonical causal fields using replica-relative names."""
    if v0 == vr:
        return True
    match v0:
        case str():
            match vr:
                case str():
                    return _norm_str(v0, self0, req0) == _norm_str(vr, self_r, req_r)
        case list():
            match vr:
                case list():
                    return len(v0) == len(vr) and all(
                        _values_symmetric(a, b, self0, req0, self_r, req_r) for a, b in zip(v0, vr, strict=True)
                    )
        case dict():
            match vr:
                case dict():
                    return v0.keys() == vr.keys() and all(
                        _values_symmetric(value, vr[key], self0, req0, self_r, req_r) for key, value in v0.items()
                    )
    return False


def _replica_req_map(work: _LogicalIterationWork) -> dict[str, str]:
    return {view.request_id: f"__req_{idx}__" for idx, view in enumerate(work.plan.requests) if view.request_id}


def _request_view_signature(view: RequestView) -> RequestView:
    """Structural signature of one RequestView ignoring its request_id."""
    return dataclasses.replace(view, request_id="")


_FieldT = TypeVar("_FieldT")


def _field_symmetric(
    v0: _FieldT, vr: _FieldT, self0: str, req0: _RequestAliases, self_r: str, req_r: _RequestAliases,
) -> bool:
    if v0 == vr:
        return True
    return _values_symmetric(canonical_json_value(v0), canonical_json_value(vr), self0, req0, self_r, req_r)


def _nodes_symmetric(
    n0: LogicalOpNode,
    nr: LogicalOpNode,
    self0: str,
    req0: _RequestAliases,
    self_r: str,
    req_r: _RequestAliases,
) -> bool:
    """Direct slotted comparison of LogicalOpNode causal fields without semantic_projection()."""
    if n0 is nr:
        return True
    if (
        n0.op_id != nr.op_id or n0.semantic_kind != nr.semantic_kind or n0.layer_idx != nr.layer_idx
        or n0.role != nr.role or n0.data_deps != nr.data_deps or n0.control_deps != nr.control_deps
        or n0.quant_role != nr.quant_role or n0.stage != nr.stage or n0.stream != nr.stream
        or n0.source_boundary != nr.source_boundary or n0.is_component_exit != nr.is_component_exit
        or n0.published_call_output_port != nr.published_call_output_port or n0.native_layer_id != nr.native_layer_id
        or n0.speculative_role != nr.speculative_role or n0.kv_pointwise_kind != nr.kv_pointwise_kind
        or n0.input_producers != nr.input_producers or len(n0.requests) != len(nr.requests)
        or len(n0.contraction_members) != len(nr.contraction_members)
    ):
        return False
    if any(_norm_str(a, self0, req0) != _norm_str(b, self_r, req_r) for a, b in zip(n0.requests, nr.requests, strict=True)):
        return False
    s0, sr = n0.sharding, nr.sharding
    if s0 != sr:
        s0 = dataclasses.replace(s0, group_ranks=tuple(range(len(s0.group_ranks))), ep_rank=Slot.of(0) if s0.ep_rank.present else EMPTY_SLOT)
        sr = dataclasses.replace(sr, group_ranks=tuple(range(len(sr.group_ranks))), ep_rank=Slot.of(0) if sr.ep_rank.present else EMPTY_SLOT)
    sem0, semr = n0.semantics, nr.semantics
    if sem0 != semr:
        if sem0.present and isinstance(sem0.value, CollectiveSemantics) and sem0.value.ordered_group_ranks:
            sem0 = Slot.of(dataclasses.replace(sem0.value, ordered_group_ranks=tuple(range(len(sem0.value.ordered_group_ranks)))))
        if semr.present and isinstance(semr.value, CollectiveSemantics) and semr.value.ordered_group_ranks:
            semr = Slot.of(dataclasses.replace(semr.value, ordered_group_ranks=tuple(range(len(semr.value.ordered_group_ranks)))))
    for a, b in (
        (n0.logical_inputs, nr.logical_inputs), (n0.logical_outputs, nr.logical_outputs),
        (n0.source_bindings, nr.source_bindings), (n0.logical_attrs, nr.logical_attrs),
        (n0.ports, nr.ports), (n0.quant, nr.quant), (s0, sr),
        (n0.execution, nr.execution), (n0.capture, nr.capture), (sem0, semr),
    ):
        if not _field_symmetric(a, b, self0, req0, self_r, req_r):
            return False
    return all(_nodes_symmetric(m0, mr, self0, req0, self_r, req_r) for m0, mr in zip(n0.contraction_members, nr.contraction_members, strict=True))


def _ops_symmetric(
    op0: LogicalOpNode,
    op_r: LogicalOpNode,
    self0: str,
    req0: _RequestAliases,
    self_r: str,
    req_r: _RequestAliases,
) -> bool:
    """Compare causal declarations while allowing replica-local request and rank names."""
    return _nodes_symmetric(op0, op_r, self0, req0, self_r, req_r)

def _stage_hardware_signature(
    execution: _DedupEligibilityView, replica: int,
) -> tuple[tuple[int, tuple[tuple[Hashable, ...], ...], tuple[tuple[str, float, int, str], ...]], ...]:
    """Exact per-stage die count and Engine resource tuple for one replica."""
    pp, engine = max(1, int(execution.case.runtime.parallel.pp)), execution.engine
    return tuple(
        (
            len(tuple(execution.topology.ranks(replica, stage))),
            tuple(d.resource_signature for d in execution.stage_dies.get((replica, stage), ())),
            tuple(
                (role, engine.resources[rname].rate, engine.resources[rname].units, engine.resources[rname].policy)
                for role, rname in sorted(execution.stage_names.get((replica, stage), {}).items())
                if rname in engine.resources
            ),
        )
        for stage in range(pp)
    )


def _external_input_signature(
    engine: Engine, mapping: Mapping[str, Event],
) -> tuple[tuple[str, bool, float, float] | tuple[str, str, int], ...]:
    if not mapping:
        return ()
    out: list[tuple[str, bool, float, float] | tuple[str, str, int]] = []
    for key in sorted(mapping):
        ev = mapping[key]
        if ev.time is not None:
            out.append((key, True, float(ev.time), 0.0))
        else:
            task = engine._tasks.get(ev.sequence)
            if task is None:
                out.append((key, "unresolved_promise", ev.sequence))
            elif task.remaining or task.waiting or task.acquire or task.callback.present or task.start_callback.present:
                out.append((key, "unresolved_task", ev.sequence))
            else:
                eff_start = float(task.event.started) if task.event.started is not None else float(task.release)
                out.append((key, False, eff_start, float(task.latency)))
    return tuple(out)


def _work_symmetry_signature(
    work: _LogicalIterationWork,
) -> tuple[str, str, int, int, int, Slot[int], int, tuple[NativeSelection, ...], tuple[RequestView, ...]]:
    views = tuple(_request_view_signature(v) for v in work.plan.requests)
    return (
        work.mode, work.replay_scope, work.stage_count,
        work.valid_tokens, work.padded_tokens, work.graph_bucket,
        len(work.nodes), work.selections, views,
    )


def _rank_topology_profile(
    topology: _CohortTopology, engine: Engine, ranks: tuple[int, ...],
) -> tuple[tuple[str, str, str, int, int, float, float,
                 tuple[tuple[_ResourceSignature, ...], ...],
                 tuple[tuple[_ResourceSignature, ...], ...]], ...]:
    """Per-replica interconnect profile verifying identical link rates, rails & fanout."""
    rank_set = set(ranks)
    entries = []
    for link in topology.links.values():
        touched = [rk for rk in link.members if rk in rank_set]
        if not touched:
            continue
        tx_rates = [() if (r := engine.resources.get(f"{topology.namespace}link:{link.name}:tx:port{rk}")) is None else ((r.rate, r.units, r.policy),) for rk in touched]
        rx_rates = [() if (r := engine.resources.get(f"{topology.namespace}link:{link.name}:rx:port{rk}")) is None else ((r.rate, r.units, r.policy),) for rk in touched]
        entries.append((
            link.semantics, link.channel, repr(topology.link_rail(link.name)), len(link.members), len(touched),
            float(link.capacity_bytes_per_ms), link.latency_us, tuple(sorted(tx_rates, key=repr)), tuple(sorted(rx_rates, key=repr)),
        ))
    entries.sort()
    return tuple(entries)


def _dag_reachability_masks(nodes: Sequence[LogicalOpNode]) -> tuple[list[int], list[int]]:
    """Exact ancestor and descendant bitmasks for one replica's SSA op DAG."""
    n = len(nodes)
    id_to_idx = {node.op_id: idx for idx, node in enumerate(nodes)}
    preds_by_idx: list[list[int]] = [[] for _ in range(n)]
    succs_by_idx: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    in_order = True
    for idx, node in enumerate(nodes):
        for dep in (*node.data_deps, *node.control_deps):
            pred = id_to_idx.get(dep)
            if pred is None or pred == idx:
                continue
            preds_by_idx[idx].append(pred)
            succs_by_idx[pred].append(idx)
            indeg[idx] += 1
            if pred > idx:
                in_order = False
    if in_order:
        order = list(range(n))
    else:
        order = [idx for idx in range(n) if indeg[idx] == 0]
        head = 0
        while head < len(order):
            cur = order[head]
            head += 1
            for nxt in succs_by_idx[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    order.append(nxt)
        if len(order) < n:
            order = list(range(n))
    anc = [0] * n
    for idx in order:
        bits = 0
        for pred in preds_by_idx[idx]:
            bits |= anc[pred] | (1 << pred)
        anc[idx] = bits
    desc = [0] * n
    for idx in reversed(order):
        d_bits = desc[idx] | (1 << idx)
        for pred in preds_by_idx[idx]:
            desc[pred] |= d_bits
    return anc, desc


def _bytes_close(lhs: float, rhs: float) -> bool:
    return abs(lhs - rhs) <= _BYTE_RECIPROCITY_REL_TOL * max(1.0, abs(lhs), abs(rhs))


def _replica_pair_blocks_reciprocal(
    matrix: Sequence[Mapping[int, int]],
    byte_rows: Sequence[Mapping[int, float]],
    has_byte_matrix: bool,
    base1: int,
    base2: int,
    local_k: int,
) -> bool:
    """True when cross-replica directed block (r1 -> r2) matches (r2 -> r1) by local position."""
    for u0 in range(local_k):
        src12 = base1 + u0
        src21 = base2 + u0
        for v0 in range(local_k):
            dst12 = base2 + v0
            dst21 = base1 + v0
            if matrix[src12].get(dst12, 0) != matrix[src21].get(dst21, 0):
                return False
            if has_byte_matrix and not _bytes_close(
                byte_rows[src12].get(dst12, 0.0), byte_rows[src21].get(dst21, 0.0),
            ):
                return False
    return True


def _intra_replica_block_matches(
    matrix: Sequence[Mapping[int, int]],
    byte_rows: Sequence[Mapping[int, float]],
    has_byte_matrix: bool,
    base: int,
    local_k: int,
) -> bool:
    """True when replica ``base`` has the same intra-replica directed flows as replica 0."""
    for u0 in range(local_k):
        for v0 in range(local_k):
            if u0 == v0:
                continue
            if matrix[base + u0].get(base + v0, 0) != matrix[u0].get(v0, 0):
                return False
            if has_byte_matrix and not _bytes_close(
                byte_rows[base + u0].get(base + v0, 0.0), byte_rows[u0].get(v0, 0.0),
            ):
                return False
    return True


def _matrices_are_replica_reciprocal(
    matrix: Sequence[Mapping[int, int]],
    byte_rows: Sequence[Mapping[int, float]],
    has_byte_matrix: bool,
    width: int,
    local_k: int,
) -> bool:
    """True when cross-replica blocks are reciprocal, intra-blocks isomorphic, and per-rank totals match."""
    if width <= 0 or local_k <= 0 or width % local_k != 0:
        return False
    n_replicas = width // local_k
    for r1 in range(n_replicas):
        base1 = r1 * local_k
        for r2 in range(r1 + 1, n_replicas):
            if not _replica_pair_blocks_reciprocal(
                matrix, byte_rows, has_byte_matrix, base1, r2 * local_k, local_k,
            ):
                return False
    if local_k > 1:
        for rep in range(1, n_replicas):
            if not _intra_replica_block_matches(
                matrix, byte_rows, has_byte_matrix, rep * local_k, local_k,
            ):
                return False
    if n_replicas <= 1:
        return True
    col_f = [0] * width
    col_b = [0.0] * width if has_byte_matrix else None
    for src, row in enumerate(matrix):
        for dst, frames in row.items():
            if src != dst and frames > 0:
                col_f[dst] += frames
    if col_b is not None:
        for src, row_b in enumerate(byte_rows):
            for dst, b_val in row_b.items():
                if src != dst and b_val > 0.0:
                    col_b[dst] += b_val
    for pos in range(local_k):
        ref_rf, ref_cf = sum(matrix[pos].values()), col_f[pos]
        ref_rb = sum(byte_rows[pos].values()) if col_b is not None else 0.0
        ref_cb = col_b[pos] if col_b is not None else 0.0
        for rep in range(1, n_replicas):
            rk = rep * local_k + pos
            if sum(matrix[rk].values()) != ref_rf or col_f[rk] != ref_cf:
                return False
            if col_b is not None and not (
                _bytes_close(sum(byte_rows[rk].values()), ref_rb) and _bytes_close(col_b[rk], ref_cb)
            ):
                return False
    return True


def _mc2_matrices_reciprocal(
    route_matrix: tuple[tuple[int, ...], ...],
    route_bytes: tuple[tuple[float, ...], ...],
    ep_width: int,
    local_k: int,
    *,
    reverse: bool,
) -> bool:
    """Validate replica-block reciprocity and per-rank totals."""
    if not route_matrix and not route_bytes:
        return True
    if route_matrix and (len(route_matrix) != ep_width or any(len(row) != ep_width for row in route_matrix)):
        return False
    if route_bytes and len(route_bytes) != ep_width:
        return False
    matrix: list[dict[int, int]] = [{} for _ in range(ep_width)]
    if route_matrix:
        for u in range(ep_width):
            row = route_matrix[u]
            for v in range(ep_width):
                val = int(route_matrix[v][u] if reverse else row[v])
                if u != v and val > 0:
                    matrix[u][v] = val
        n_replicas = ep_width // local_k
        for pos in range(local_k):
            ref_diag = int(route_matrix[pos][pos])
            for rep in range(1, n_replicas):
                rk = rep * local_k + pos
                if int(route_matrix[rk][rk]) != ref_diag:
                    return False
    byte_rows: list[dict[int, float]] = [{} for _ in range(ep_width)]
    if route_bytes:
        for u in range(ep_width):
            row_b = route_bytes[u]
            if len(row_b) != ep_width:
                return False
            for v in range(ep_width):
                b_val = float(row_b[v] or 0.0)
                if u != v and b_val > 0.0:
                    byte_rows[u][v] = b_val
    return _matrices_are_replica_reciprocal(
        matrix, byte_rows, bool(route_bytes), ep_width, local_k,
    )


def _mc2_op_can_run_canonical(
    execution: _CohortPlacement,
    node: LogicalOpNode,
    r0: int,
    source_stage: int,
    *,
    can_r0_only: bool,
    replicas: tuple[int, ...],
) -> bool:
    """True only when an MC2 op is guaranteed to execute canonical r0-only."""
    if not can_r0_only or len(replicas) < _MIN_DEDUP_REPLICAS or not execution.topology.links:
        return False
    route = node.execution.moe.moe_route
    if not route.present:
        return False
    geometry = route.value
    r0_ranks = tuple(execution.topology.ranks(r0, source_stage))
    local_k = len(r0_ranks)
    ep_width = geometry.world_size.value_or(node.sharding.ep.value_or(0))
    if local_k <= 0 or ep_width <= 1 or ep_width % local_k != 0:
        return False
    peer_replicas = replicas
    ep_groups = tuple(execution.topology.groups("ep", r0, source_stage))
    r0_rank_set = set(r0_ranks)
    ep_group = next((grp for grp in ep_groups if r0_rank_set & set(grp)), ())
    if ep_group:
        ep_rank_set = {int(rk) for rk in ep_group}
        matched = tuple(
            r for r in replicas
            if any(int(rk) in ep_rank_set for rk in execution.topology.ranks(r, source_stage))
        )
        if matched:
            peer_replicas = matched
    if len(peer_replicas) * local_k != ep_width:
        return False
    for rep in peer_replicas:
        if len(execution.topology.ranks(rep, source_stage)) != local_k:
            return False
    assignments = geometry.assignments
    if assignments and tuple(row.index for row in assignments) != tuple(range(ep_width)):
        return False
    peer = node.sharding.peer_traffic.value if node.sharding.peer_traffic.present else None
    route_bytes: tuple[tuple[float, ...], ...] = ()
    if peer is not None:
        if peer.cells or peer.source_bytes or tuple(row.source_rank for row in peer.rows) != tuple(range(ep_width)):
            return False
        if any(row.scale_bytes and len(row.scale_bytes) != len(row.payload_bytes) for row in peer.rows):
            return False
        route_bytes = tuple(
            tuple(payload + scale for payload, scale in zip(row.payload_bytes, row.scale_bytes, strict=True))
            if row.scale_bytes else row.payload_bytes
            for row in peer.rows
        )
        if peer.direction == "transpose":
            if any(len(row) != ep_width for row in route_bytes):
                return False
            route_bytes = tuple(tuple(row[column] for row in route_bytes) for column in range(ep_width))
    return _mc2_matrices_reciprocal(
        tuple(row.counts for row in assignments), route_bytes, ep_width, local_k,
        reverse=geometry.route_reverse.value_or(False),
    )


def _has_unsynced_peer_die_overlap(
    execution: _CohortPlacement,
    nodes0: tuple[LogicalOpNode, ...],
    r0: int,
    *,
    replicas: tuple[int, ...] = (),
    requires_peer_collectives: bool = False,
) -> bool:
    """True when multi-stream r0 ops can genuinely overlap synthesized peer cohorts."""
    if len({node.stream for node in nodes0}) <= 1:
        return False
    can_r0_only = can_dedup_collective_to_canonical(
        execution.topology, execution.engine, requires_peer_collectives=requires_peer_collectives,
    )
    stage_non_barrier: defaultdict[int, int] = defaultdict(int)
    stage_stream_non_barrier: defaultdict[tuple[int, str], int] = defaultdict(int)
    collectives: list[tuple[int, LogicalOpNode, int, str, bool, bool]] = []
    for idx, node in enumerate(nodes0):
        if node.semantic_kind != "barrier":
            bit = 1 << idx
            stage_non_barrier[node.stage] |= bit
            stage_stream_non_barrier[(node.stage, node.stream)] |= bit
        has_group_axis = node.sharding.group_axis.present or node.sharding.comm_axis.present
        source_stage = node.sharding.source_stage.value_or(node.stage)
        is_mc2 = node.semantic_kind in _NATIVE_MC2_FAMILIES or node.execution.moe.moe_transport_kind.text_or("") == "mc2"
        if is_mc2 or has_group_axis:
            collectives.append((idx, node, source_stage, node.stream, is_mc2, has_group_axis))
    if not collectives:
        return False
    anc, desc = _dag_reachability_masks(nodes0)
    for idx, node, source_stage, stream, is_mc2, has_group_axis in collectives:
        other_mask = stage_non_barrier[source_stage] & ~stage_stream_non_barrier[(source_stage, stream)]
        if not (other_mask & ~(anc[idx] | desc[idx] | (1 << idx))):
            continue
        if not can_r0_only and (is_mc2 or has_group_axis):
            return True
        if is_mc2 and not _mc2_op_can_run_canonical(
            execution, node, r0, source_stage, can_r0_only=can_r0_only, replicas=replicas,
        ):
            return True
    return False


def _has_megamoe_cross_dp_group(nodes: Sequence[LogicalOpNode]) -> bool:
    """Fail-closed on fused MegaMoE ops whose peer RX links require full cohort."""
    for node in nodes:
        is_megamoe = (
            node.execution.moe.megamoe_geometry.present
            or node.execution.lowering.implementation.value_or("") == "megamoe"
        )
        if is_megamoe and (
            node.sharding.group_axis.present
            or node.sharding.comm_axis.present
            or node.sharding.wire_bytes.value_or(0.0) > 0.0
        ):
            return True
    return False


@dataclasses.dataclass(frozen=True)
class CohortDedupEligibility:
    """Typed DP-cohort deduplication eligibility without global side-channels."""

    symmetric: bool
    requires_peer_collectives: bool = False
    reason: str = ""

    def __bool__(self) -> bool:
        return self.symmetric


def evaluate_dp_cohort_dedup(
    execution: _DedupEligibilityView,
    works: Mapping[int, _LogicalIterationWork],
    *,
    external_inputs: _ReplicaInputs | None = None,
    emitted_tokens: Mapping[str, int] | Mapping[int, Mapping[str, int]] | None = None,
    memory_bindings: Sized | None = None,
    state_accesses: Sized | None = None,
) -> CohortDedupEligibility:
    """Fail-closed typed check that all DP replicas in ``works`` are strictly symmetric."""
    if not dp_dedup_enabled() or len(works) < _MIN_DEDUP_REPLICAS:
        return CohortDedupEligibility(False, reason="disabled_or_singleton")
    engine = execution.engine
    external_inputs = external_inputs or {}
    if (execution.readiness_report or execution.participant_profile or execution.stream_owners
            or execution.stream_quota_by_res or execution.stars_queues or execution.offload_policy is not None
            or execution._joint_collective_trace is not None or engine.memory.present or engine._memory_grants
            or engine._trace_maxlen > 0 or engine._wave_recorder.present):
        return CohortDedupEligibility(False, reason="execution_state_active")
    if emitted_tokens is not None or memory_bindings is not None or state_accesses is not None:
        return CohortDedupEligibility(False, reason="per_replica_io_bindings")

    replicas = tuple(sorted(works))
    r0 = replicas[_CANONICAL_INDEX]
    w0 = works[r0]
    if w0.mode != "graph":
        return CohortDedupEligibility(False, reason="non_graph_mode")
    nodes0 = w0.nodes
    requires_peer_collectives = _has_megamoe_cross_dp_group(nodes0)
    if _has_unsynced_peer_die_overlap(
        execution, nodes0, r0, replicas=replicas, requires_peer_collectives=requires_peer_collectives,
    ):
        return CohortDedupEligibility(False, reason="unsynced_peer_die_overlap")

    w0_sig = _work_symmetry_signature(w0)
    hw0 = _stage_hardware_signature(execution, r0)
    ext0 = _external_input_signature(engine, external_inputs.get(r0, {}))
    pp = max(1, int(execution.case.runtime.parallel.pp))
    ranks0 = tuple(rk for stg in range(pp) for rk in execution.topology.ranks(r0, stg))
    topo0 = _rank_topology_profile(execution.topology, engine, ranks0)
    self0 = f"analysis{r0}:"
    req_map0 = _replica_req_map(w0)

    for rep in replicas[1:]:
        wr = works[rep]
        if _work_symmetry_signature(wr) != w0_sig:
            return CohortDedupEligibility(False, reason="work_signature_mismatch")
        if _stage_hardware_signature(execution, rep) != hw0:
            return CohortDedupEligibility(False, reason="hardware_signature_mismatch")
        if _external_input_signature(engine, external_inputs.get(rep, {})) != ext0:
            return CohortDedupEligibility(False, reason="external_input_mismatch")
        ranks_r = tuple(rk for stg in range(pp) for rk in execution.topology.ranks(rep, stg))
        if _rank_topology_profile(execution.topology, engine, ranks_r) != topo0:
            return CohortDedupEligibility(False, reason="topology_profile_mismatch")
        rep_prefix = f"analysis{rep}:"
        req_map_r = _replica_req_map(wr)
        for op0, op_r in zip(nodes0, wr.nodes, strict=True):
            if not _ops_symmetric(op0, op_r, self0, req_map0, rep_prefix, req_map_r):
                return CohortDedupEligibility(False, reason="op_asymmetry")
    return CohortDedupEligibility(True, requires_peer_collectives=requires_peer_collectives)


def is_symmetric_dp_cohort(
    execution: _DedupEligibilityView,
    works: Mapping[int, _LogicalIterationWork],
    *,
    external_inputs: _ReplicaInputs | None = None,
    emitted_tokens: Mapping[str, int] | Mapping[int, Mapping[str, int]] | None = None,
    memory_bindings: Sized | None = None,
    state_accesses: Sized | None = None,
) -> bool:
    """Boolean convenience wrapper over ``evaluate_dp_cohort_dedup``."""
    return evaluate_dp_cohort_dedup(
        execution, works, external_inputs=external_inputs, emitted_tokens=emitted_tokens,
        memory_bindings=memory_bindings, state_accesses=state_accesses,
    ).symmetric


def _row_frame_map(raw: Mapping[int, int] | Sequence[tuple[int, int]], peer_count: int) -> dict[int, int]:
    """Normalize a rank's outgoing directed frame map ``dst -> frames``."""
    out: dict[int, int] = {}
    items = raw.items() if isinstance(raw, Mapping) else (raw or ())
    for peer, frames in items:
        p_idx = int(peer)
        f_cnt = int(frames)
        if 0 <= p_idx < peer_count and f_cnt > 0:
            out[p_idx] = out.get(p_idx, 0) + f_cnt
    return out


def is_symmetric_native_program(
    program: NativeProgram,
    peer_count: int,
    *,
    local_rank_count: int = 1,
) -> bool:
    """True iff ``program`` is strictly reciprocal and isomorphic across all EP peers.

    Verifies full directed edge reciprocity ``M[u][v] == M[v][u]`` (rejecting
    directed cycles such as ``0->1->2->0`` that pass histogram-only checks),
    identical per-rank local frames/basis, and isomorphic intra/cross-replica
    slices when ``local_rank_count > 1``.
    """
    inner = program.program
    if not isinstance(inner, _NativePeerShape):
        return False
    width = int(inner.peer_count)
    if width <= 0 or width != int(peer_count):
        return False
    local_k = max(1, int(local_rank_count))
    if width % local_k != 0:
        return False
    route_bytes = inner.route_matrix_bytes if isinstance(inner, _RouteByteMatrix) else ()
    payload = inner if isinstance(inner, _RoutePayload) else None
    has_byte_matrix = bool(route_bytes) or payload is not None
    if isinstance(inner, _RouteMatrix) and inner.route_matrix:
        if not isinstance(inner, _RouteFrames):
            return False
        matrix = [_row_frame_map(inner.frames_for(rk), width) for rk in range(width)]
    else:
        matrix = [{} for _ in range(width)]
        if not has_byte_matrix:
            return True
    # 1) Replica-block reciprocity M[r1*K+u0][r2*K+v0] == M[r2*K+u0][r1*K+v0]
    #    (reduces to M[u][v] == M[v][u] when local_k == 1; rejects directed cycles).
    byte_rows: list[dict[int, float]] = [{} for _ in range(width)]
    if has_byte_matrix:
        for u in range(width):
            for v in range(width):
                if u == v:
                    continue
                if payload is not None:
                    b_uv = float(payload.payload_bytes(u, v) or 0.0)
                else:
                    b_uv = float(route_bytes[u][v] or 0.0)
                if b_uv > 0.0:
                    byte_rows[u][v] = b_uv
    if not _matrices_are_replica_reciprocal(matrix, byte_rows, has_byte_matrix, width, local_k):
        return False

    # 2) Identical per-rank basis, local frames, and off-diagonal frame/byte histograms.
    def _rank_sig(rk: int) -> _RankSignature:
        rep_base = (rk // local_k) * local_k
        rep_end = rep_base + local_k
        intra = tuple(sorted(
            (dst - rep_base, f) for dst, f in matrix[rk].items()
            if dst != rk and rep_base <= dst < rep_end
        ))
        cross = tuple(sorted(
            (dst % local_k, f) for dst, f in matrix[rk].items()
            if dst != rk and not (rep_base <= dst < rep_end)
        ))
        intra_b = tuple(sorted(
            (dst - rep_base, round(b, _BYTE_SIG_ROUND_DIGITS)) for dst, b in byte_rows[rk].items()
            if dst != rk and rep_base <= dst < rep_end
        ))
        cross_b = tuple(sorted(
            (dst % local_k, round(b, _BYTE_SIG_ROUND_DIGITS)) for dst, b in byte_rows[rk].items()
            if dst != rk and not (rep_base <= dst < rep_end)
        ))
        basis = str(inner.payload_basis_for(rk)) if isinstance(inner, _PayloadBasis) else ""
        loc = int(inner.local_frames_for(rk)) if isinstance(inner, _LocalFrames) else 0
        return (basis, loc, intra, cross, intra_b, cross_b)

    n_replicas = width // local_k
    for pos in range(local_k):
        ref_sig = _rank_sig(pos)
        for rep in range(1, n_replicas):
            if _rank_sig(rep * local_k + pos) != ref_sig:
                return False
    return True


def can_dedup_collective_to_canonical(
    topology: _CohortTopology,
    engine: Engine,
    *,
    requires_peer_collectives: bool = False,
) -> bool:
    """True when all topology links are symmetric full-duplex and peer collectives are uncoupled."""
    if requires_peer_collectives:
        return False
    if topology.has_shared_contention:
        return False
    ns = topology.namespace
    for link in topology.links.values():
        if link.semantics not in _SYMMETRIC_LINK_SEMANTICS:
            return False
        if link.semantics in _PORT_SEMANTICS:
            for rk in link.members:
                tx = engine.resources.get(f"{ns}link:{link.name}:tx:port{rk}")
                rx = engine.resources.get(f"{ns}link:{link.name}:rx:port{rk}")
                if tx is not None and rx is not None and tx.rate != rx.rate:
                    return False
    return True


def mirror_deduplicated_step(step0: ScheduledIteration, replica: int, work: _LogicalIterationWork) -> ScheduledIteration:
    """Build a peer replica's ScheduledIteration sharing canonical events."""
    req_ids_0 = [v.request_id for v in work.plan.requests]

    def _remap_events(mapping: Mapping[str, Event]) -> dict[str, Event]:
        if not mapping:
            return {}
        vals = list(mapping.values())
        if len(vals) == len(req_ids_0):
            return dict(zip(req_ids_0, vals, strict=True))
        return dict(mapping)

    return dataclasses.replace(
        step0,
        replica=replica,
        commits=_remap_events(step0.commits),
        host_results=_remap_events(step0.host_results),
        client_deliveries=_remap_events(step0.client_deliveries),
        declared_commits=_remap_events(step0.declared_commits),
        fallback_commits=_remap_events(step0.fallback_commits),
    )


def scale_dedup_accounting(
    execution: _DedupAccounting,
    base_work: Mapping[str, float],
    base_recipes: Mapping[str, int],
    base_cost_counts: Mapping[str, int],
    factor: int,
) -> None:
    """Conserve cluster-wide aggregate work, recipe counts, and cost counts."""
    if factor <= 1:
        return
    extra = factor - 1
    for key, before in base_work.items():
        delta = execution.work[key] - before
        if delta:
            execution.work[key] += delta * extra
    for key, cur in list(execution.recipes_used.items()):
        delta = cur - base_recipes.get(key, 0)
        if delta:
            execution.recipes_used[key] = cur + delta * extra
    for key, cur in list(execution.cost.counts.items()):
        delta = cur - base_cost_counts.get(key, 0)
        if delta:
            execution.cost.counts[key] = cur + delta * extra


def _build_link_mirror_classes(
    topology: _CohortTopology, cohort_ranks: frozenset[int],
) -> dict[str, tuple[str, str, str, str, int, str]]:
    """Map each topology link name to its symmetric mirror equivalence class."""
    by_partition: dict[tuple[frozenset[int], str, str, str, str], list[str]] = {}
    meta_by_name: dict[str, tuple[frozenset[int], str, str, str, str]] = {}
    for link_name, link in topology.links.items():
        part_key = (frozenset(int(m) for m in link.members), link.channel, link.scope.value_or(""), link.semantics, repr(topology.link_rail(link_name)))
        meta_by_name[link_name] = part_key
        by_partition.setdefault(part_key, []).append(link_name)
    for names in by_partition.values():
        if len(names) > 1:
            names.sort()
    return {
        link_name: (
            channel, scope, semantics, rail_repr, len(members),
            link_name if cohort_ranks and cohort_ranks <= members else f"part:{by_partition[(members, channel, scope, semantics, rail_repr)].index(link_name)}",
        )
        for link_name, (members, channel, scope, semantics, rail_repr) in meta_by_name.items()
    }


def _link_mirror_class(pfx: str, link_classes: Mapping[str, tuple[str, str, str, str, int, str]]) -> _LinkClass:
    """Classify a link resource prefix preserving channel, scope, rail, and partition identity."""
    if "link:" not in pfx:
        return (pfx,)
    ns_part, link_name = pfx.rsplit("link:", 1)
    cls = link_classes.get(link_name)
    return (ns_part, link_name) if cls is None else (ns_part, *cls)


def _mirror_replica_resources(
    engine: Engine, topology: _CohortTopology, r0: int, peers: tuple[int, ...], pp: int, *, mirror_links: bool,
) -> None:
    """Mirror canonical die-local, UB die-injection, and symmetric link counters onto peer ranks."""
    src_tag, serviced, busy = f"@r{r0}:", engine.serviced, engine.busy_ms
    for res_name, amt in list(serviced.items()):
        if not amt or src_tag not in res_name:
            continue
        b_val = busy.get(res_name, 0.0)
        for rep in peers:
            dst_name = res_name.replace(src_tag, f"@r{rep}:", 1)
            if dst_name in serviced:
                serviced[dst_name], busy[dst_name] = amt, b_val
    r0_ranks = tuple(rk for s in range(pp) for rk in topology.ranks(r0, s))
    if not r0_ranks or (not mirror_links and len(r0_ranks) <= 1):
        return
    all_ranks_by_rep = {rep: tuple(rk for s in range(pp) for rk in topology.ranks(rep, s)) for rep in (r0, *peers)}
    link_classes = _build_link_mirror_classes(topology, frozenset(rk for rks in all_ranks_by_rep.values() for rk in rks))
    port_by_class: dict[tuple[_LinkClass, str, int, float], tuple[float, float]] = {}
    pair_by_class: dict[tuple[_LinkClass, float], tuple[float, float]] = {}
    intra_pair_by_pos: dict[tuple[_LinkClass, int, int, float], tuple[float, float]] = {}
    ub_inj_by_pos: dict[tuple[str, str, int, float], tuple[float, float]] = {}
    resources = engine.resources
    rank_to_rep_pos = {rk: (rep, pos) for rep, rks in all_ranks_by_rep.items() for pos, rk in enumerate(rks)}
    r0_pos = {rk: pos for pos, rk in enumerate(r0_ranks)}

    def _record_dir(
        table: dict[tuple[_DirKey, str, int, float], tuple[float, float]],
        key_head: _DirKey, direction: str, rk_id: int, rate_val: float, amt: float, b_val: float,
    ) -> None:
        if direction == "rx" and mirror_links:
            info = rank_to_rep_pos.get(rk_id)
            if info is not None:
                k = (key_head, "rx", info[1], rate_val)
                prev = table.get(k)
                table[k] = (amt, b_val) if prev is None else (prev[0] + amt, prev[1] + b_val)
        elif rk_id in r0_pos:
            table[(key_head, direction, r0_pos[rk_id], rate_val)] = (amt, b_val)

    for res_name, amt in list(serviced.items()):
        if not amt:
            continue
        res_obj = resources.get(res_name)
        rate_val, b_val = float(res_obj.rate) if res_obj is not None else 0.0, busy.get(res_name, 0.0)
        if m_ub := _UB_INJ_RE.match(res_name):
            gd = m_ub.groupdict("")
            _record_dir(ub_inj_by_pos, gd["pfx"], gd["dir"], int(gd["rk"]), rate_val, amt, b_val)
        elif "link:" not in res_name:
            continue
        elif m_port := _PORT_RE.match(res_name):
            gd = m_port.groupdict("")
            _record_dir(port_by_class, _link_mirror_class(gd["pfx"], link_classes), gd["dir"], int(gd["rk"]), rate_val, amt, b_val)
        elif m_pair := _PAIR_RE.match(res_name):
            gd = m_pair.groupdict("")
            src_rk, dst_rk = int(gd["src"]), int(gd["dst"])
            if src_rk in r0_pos:
                lclass = _link_mirror_class(gd["pfx"], link_classes)
                if dst_rk in r0_pos:
                    intra_pair_by_pos[(lclass, r0_pos[src_rk], r0_pos[dst_rk], rate_val)] = (amt, b_val)
                elif mirror_links:
                    pair_by_class.setdefault((lclass, rate_val), (amt, b_val))
    if not (port_by_class or pair_by_class or intra_pair_by_pos or ub_inj_by_pos):
        return
    for res_name in list(serviced):
        res_obj = resources.get(res_name)
        rate_val = float(res_obj.rate) if res_obj is not None else 0.0
        if m_ub := _UB_INJ_RE.match(res_name):
            gd = m_ub.groupdict("")
            direction, info = gd["dir"], rank_to_rep_pos.get(int(gd["rk"]))
            if (
                info is not None
                and (info[0] != r0 or (direction == "rx" and mirror_links))
                and (val := ub_inj_by_pos.get((gd["pfx"], direction, info[1], rate_val))) is not None
            ):
                serviced[res_name], busy[res_name] = val
        elif "link:" not in res_name:
            continue
        elif m_port := _PORT_RE.match(res_name):
            gd = m_port.groupdict("")
            direction, info = gd["dir"], rank_to_rep_pos.get(int(gd["rk"]))
            if info is not None and (info[0] != r0 or (direction == "rx" and mirror_links)):
                lclass = _link_mirror_class(gd["pfx"], link_classes)
                if (val := port_by_class.get((lclass, direction, info[1], rate_val))) is not None:
                    serviced[res_name], busy[res_name] = val
        elif (m_pair := _PAIR_RE.match(res_name)) and serviced[res_name] == 0.0:
            gd = m_pair.groupdict("")
            src_info, dst_info = rank_to_rep_pos.get(int(gd["src"])), rank_to_rep_pos.get(int(gd["dst"]))
            if src_info is None or dst_info is None or (src_info[0] == r0 and dst_info[0] == r0):
                continue
            lclass = _link_mirror_class(gd["pfx"], link_classes)
            val = (
                intra_pair_by_pos.get((lclass, src_info[1], dst_info[1], rate_val))
                if src_info[0] == dst_info[0] else (pair_by_class.get((lclass, rate_val)) if mirror_links else None)
            )
            if val is not None:
                serviced[res_name], busy[res_name] = val
