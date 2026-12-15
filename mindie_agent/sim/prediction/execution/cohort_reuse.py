# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Homogeneous cohort proof, replica rebinding and bounded quotient eligibility.

[Role]
  Separate two optimizations: immutable semantic template reuse (always safe
  after an isomorphism proof, with normal cohort traffic binding left to the
  caller) and an execution quotient (only for a proved symmetric domain).
  Everything unproved keeps full execution and reports the reason.

[Invariants]
  * Template reuse never removes participants, link work or reverse traffic.
  * A quotient proof requires identical per-rank structure, requests, state
    generations, supplies/caps and a peer-flow-preserving placement.
  * ``require`` needs template proof only; an unproved quotient still retains
    full execution rather than inventing a rank-zero run.

[Timeouts & Locks]
  Bounded by cohort size x operators; no I/O or locks.

[Side-Effect Policy]
  Returns immutable graphs/proofs; the caller owns the cache and Engine.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.bindings import NodeId, canonical_json_value
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.graph import GraphKey, SemanticGraphCache, semantic_graph_key
from mindie_agent.sim.prediction.program.physical_key import normalize_graph_value
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.device_input import DispatchSyncSpec, StarsSpec, SubtileWaveSpec
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.parallel import ParallelSpec, local_tp_groups

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.topology import Topology
    from mindie_agent.sim.schema.hardware import Hardware, PhysicalRankMap
    from mindie_agent.sim.schema.runtime_contracts import Case, Software

RANK_GROUP = 1
REUSE_OFF = "off"
REUSE_AUTO = "auto"
REUSE_REQUIRE = "require"
REUSE_MODES = frozenset({REUSE_OFF, REUSE_AUTO, REUSE_REQUIRE})
RANK_TOKEN = re.compile(r"@r(\d+)")
_TRIE_END = ""
_CONTRACT_KEY_MEMO_LIMIT = 4096
_EMPTY_REQUEST_SLOTS: Mapping[str, str] = MappingProxyType({})
_T = TypeVar("_T")
_Selection = TypeVar("_Selection")
_CacheState = TypeVar("_CacheState")
_Trie: TypeAlias = dict[str, "_Trie | bool"]
_Tree: TypeAlias = "Hashable | Mapping[str, _Tree] | Sequence[_Tree] | Set[_Tree]"
_LogicalGraph: TypeAlias = tuple[LogicalOpNode, ...]
_RankGroupsCache: TypeAlias = dict[tuple[int, int, int], tuple[tuple[int, ...], ...]]
_RankKey = TypeVar("_RankKey", bound=int | str)
_RankPlacement: TypeAlias = "Mapping[_RankKey, int | str] | Iterable[tuple[_RankKey, int | str]]"


@dataclass(frozen=True, slots=True)
class _NormCtx:
    pattern: re.Pattern[str] | None
    slots: Mapping[str, str]
    prefix: str = ""
    rank_slots: Mapping[int, str] | None = None


_EMPTY_NORM_CTX = _NormCtx(None, _EMPTY_REQUEST_SLOTS, "", None)


@runtime_checkable
class _HasNodes(Protocol):
    @property
    def nodes(self) -> Iterable[LogicalOpNode]: ...


@runtime_checkable
class _CaseContext(Protocol):
    @property
    def machine(self) -> Hardware: ...

    @property
    def runtime(self) -> Software: ...


@runtime_checkable
class _PlacementProvider(Protocol):
    @property
    def validate_placement(self) -> Callable[[ParallelSpec], PhysicalRankMap]: ...


@runtime_checkable
class _HomogeneousHardware(Protocol):
    @property
    def homogeneous(self) -> bool: ...


def _homogeneous_or_false(value: _T) -> bool:
    return isinstance(value, _HomogeneousHardware) and bool(value.homogeneous)


def _provides_placement(value: _T) -> bool:
    return isinstance(value, _PlacementProvider)


_LogicalPlan: TypeAlias = Iterable[LogicalOpNode] | _HasNodes


def _trie_regex_body(node: _Trie) -> str:
    """Emit a deterministic, non-backtracking prefix-trie regex expression."""
    has_end = _TRIE_END in node
    branches = sorted((key, child) for key, child in node.items() if isinstance(child, dict))
    if not branches:
        return ""
    parts: list[str] = []
    for ch, child in branches:
        tail = _trie_regex_body(child)
        parts.append(re.escape(ch) + tail)
    body = parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"
    if has_end:
        return f"(?:{body})?" if len(parts) == 1 and len(parts[0]) > 1 else f"{body}?"
    return body


def _field_name(pair: tuple[str, _T]) -> str:
    return pair[0]


def _compile_token_pattern(tokens: Sequence[str]) -> re.Pattern[str] | None:
    """Compile whole-request tokens into one O(len(text)) prefix-trie matcher."""
    trie: _Trie = {}
    for raw in tokens:
        token = str(raw)
        if not token:
            continue
        cursor = trie
        for ch in token:
            child = cursor.setdefault(ch, {})
            assert isinstance(child, dict)
            cursor = child
        cursor[_TRIE_END] = True
    if not trie:
        return None
    return re.compile(r"(?<![\w@])(?:" + _trie_regex_body(trie) + r")(?![\w@])")


@dataclass(frozen=True)
class CohortReuseProof:
    homogeneous: bool
    reasons: tuple[str, ...] = ()
    template_reused: bool = False
    execution_quotient: bool = False
    fallback_reason: str = ""
    replicas: int = 0


@dataclass(frozen=True, slots=True)
class PreparedLogicalCohort:
    """Prepared pure-SSA replica graphs and isomorphism/quotient proof."""

    graphs: Mapping[int, _LogicalGraph]
    proof: CohortReuseProof
    template_reused: bool
    execution_quotient: bool
    fallback_reason: str
    cache_stats: Mapping[str, int] = field(default_factory=dict)


PreparedCohort = PreparedLogicalCohort


def _nodes(value: _LogicalPlan) -> _LogicalGraph:
    return tuple(value.nodes) if isinstance(value, _HasNodes) else tuple(value)


def _node_wire_bytes(node: LogicalOpNode) -> float:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    work = node.execution.lowering.resource_work
    return float(work.value.hccl_bytes) if work.present else 0.0


@_bounded_lru_cache(maxsize=_CONTRACT_KEY_MEMO_LIMIT)
def _cached_logical_contract_key(node_ref: IdentityKey[LogicalOpNode]) -> tuple[Hashable, ...]:
    node = node_ref.value
    sharding = node.sharding
    if sharding.collective_id.present or sharding.reverse_of_collective.present:
        sharding = replace(sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT)
    sections = (
        ("semantics", node.semantics, EMPTY_SLOT),
        ("logical_attrs", node.logical_attrs, EMPTY_LOGICAL_OP_ATTRIBUTES),
        ("ports", node.ports, EMPTY_OP_PORT_CONTRACT),
        ("quant", node.quant, EMPTY_OP_QUANT_CONTRACT),
        ("sharding", sharding, EMPTY_OP_SHARDING_CONTRACT),
        ("execution", node.execution, EMPTY_OP_EXECUTION_CONTRACT),
    )
    key: list[Hashable] = [
        (name, normalize_graph_value(canonical_json_value(value), node.stage, node.layer_idx))
        for name, value, empty in sections if value != empty
    ]
    capture = node.capture
    if capture.present:
        decl = capture.value
        if decl.layer.present:
            decl = replace(decl, layer=Slot.of(decl.layer.value - node.layer_idx))
        key.append(("capture", normalize_graph_value(canonical_json_value(decl), node.stage, node.layer_idx)))
    return tuple(key)


def _logical_contract_key(node: LogicalOpNode) -> tuple[Hashable, ...]:
    return _cached_logical_contract_key(IdentityKey(node))


def _nodes_causally_equal(left: LogicalOpNode, right: LogicalOpNode) -> bool:
    """Compare slotted SSA causal fields directly without ``semantic_projection()``."""
    if left is right:
        return True
    if left.contraction_members or right.contraction_members:
        if len(left.contraction_members) != len(right.contraction_members):
            return False
        if not all(
            _nodes_causally_equal(a, b)
            for a, b in zip(left.contraction_members, right.contraction_members, strict=True)
        ):
            return False
        return replace(left, provenance=right.provenance, contraction_members=right.contraction_members) == right
    return replace(left, provenance=right.provenance) == right


_SKIP_NORM_META_KEYS = frozenset({"rank", "ep_rank", "routing_price_owner", "group_ranks", "replica"})
_REBIND_ATOMIC = (int, float, bool, type(None))


def _common_prefix(tokens: Sequence[str]) -> str:
    non_empty = [t for t in tokens if t]
    if not non_empty:
        return ""
    pfx = non_empty[0]
    for tok in non_empty[1:]:
        while pfx and not tok.startswith(pfx):
            pfx = pfx[:-1]
        if not pfx:
            break
    return pfx


def _slot_value(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


def _freeze_slot(slot: Slot[_T]) -> Hashable:
    return (type(slot), (("entries", _freeze_attr(slot.entries)),))


def _freeze_attr(value: _T) -> Hashable:
    """Freeze hardware/invocation records in declared field order for cohort signatures."""
    members: tuple[tuple[str, Hashable], ...]
    match value:
        case SourceRef():
            members = tuple(value.to_dict().items())
        case StarsSpec():
            members = tuple((name, _freeze_attr(item)) for name, item in value.to_dict().items())
        case InvocationTiming():
            members = (
                ("startup_ms", value.startup_ms),
                ("minimum_ms", value.minimum_ms),
                ("provenance", _freeze_attr(value.provenance)),
            )
        case SubtileWaveSpec():
            members = (
                ("native_mode", value.native_mode), ("tile_m", value.tile_m), ("tile_n", value.tile_n),
                ("tile_k", value.tile_k), ("independently_issuable_m", value.independently_issuable_m),
                ("owner_groups", value.owner_groups), ("cube_k", _freeze_slot(value.cube_k)),
            )
        case DispatchSyncSpec():
            members = (
                ("stars", _freeze_attr(value.stars)), ("host_submit_service", value.host_submit_service),
                ("d2h_channel", value.d2h_channel), ("split_host_service", value.split_host_service),
            )
        case Mapping():
            mapping: Mapping[str, _Tree] = value
            return tuple(sorted(((str(key), _freeze_attr(item)) for key, item in mapping.items()),
                                key=_field_name))
        case tuple() | list():
            items: Sequence[_Tree] = value
            return tuple(_freeze_attr(item) for item in items)
        case set() | frozenset():
            contents: Set[_Tree] = value
            return tuple(sorted((_freeze_attr(item) for item in contents), key=repr))
        case _:
            if _check_hashable(value):
                return value
            raise AssertionError("unreachable after hashing the signature value")
    return type(value), members


def _check_hashable(value: _T) -> TypeGuard[Hashable]:
    if type(value) not in _REBIND_ATOMIC and type(value) is not str:
        hash(value)
    return True


def _request_slot_map_logical(graph: Sequence[LogicalOpNode]) -> _NormCtx:
    """Map one SSA graph's distinct request IDs to canonical first-appearance slots."""
    req_ids = _request_ids_logical(graph)
    if not req_ids:
        return _EMPTY_NORM_CTX
    slots = {req: f"@req{idx}" for idx, req in enumerate(req_ids)}
    return _NormCtx(_compile_token_pattern(req_ids), slots, _common_prefix(req_ids))


def _plain_text(value: _T) -> TypeGuard[str]:
    return type(value) is str


def _plain_sequence(value: _T) -> TypeGuard[Sequence[_Tree]]:
    return type(value) in (tuple, list)


def _plain_record(value: _T) -> TypeGuard[Mapping[str, _Tree]]:
    return type(value) is dict


def _sequence(value: _T) -> TypeGuard[Sequence[_Tree]]:
    return isinstance(value, (tuple, list))


def _set_members(value: _T) -> TypeGuard[set[_Tree] | frozenset[_Tree]]:
    return isinstance(value, (set, frozenset))


def _atomic(value: _T) -> TypeGuard[int | float | None]:
    return type(value) in _REBIND_ATOMIC


def _normalized(value: _Tree, ctx: _NormCtx = _EMPTY_NORM_CTX) -> _Tree:
    if _atomic(value):
        return value
    if _plain_text(value):
        if ctx.slots and value in ctx.slots:
            return ctx.slots[value]
        if "@r" in value:
            if ctx.rank_slots is not None:
                rslots = ctx.rank_slots

                def _rank_repl(match: re.Match[str]) -> str:
                    rank = int(match[0][2:])
                    return f"@r_local_{rslots[rank]}" if rank in rslots else match[0]

                text = RANK_TOKEN.sub(_rank_repl, value)
            else:
                text = RANK_TOKEN.sub("@r*", value)
        else:
            text = value
        if ctx.pattern is not None and (not ctx.prefix or ctx.prefix in text):
            def _req_repl(match: re.Match[str]) -> str:
                return ctx.slots[match.group()]

            text = ctx.pattern.sub(_req_repl, text)
        return text
    if isinstance(value, Mapping):
        return tuple(sorted(
            ((str(k), _normalized(v, ctx)) for k, v in value.items() if str(k) not in _SKIP_NORM_META_KEYS),
            key=_field_name))
    if _sequence(value):
        return tuple(_normalized(item, ctx) for item in value)
    if _set_members(value):
        return tuple(sorted((_normalized(item, ctx) for item in value), key=repr))
    return value


def _dep_signature(deps: tuple[str, ...], ctx: _NormCtx, producer_index: Mapping[str, int] | None) -> _Tree:
    if producer_index is not None:
        return tuple(
            ("internal", producer_index[dep]) if dep in producer_index else ("external", _normalized(dep, ctx))
            for dep in deps)
    return _normalized(deps, ctx)


def _slot_lookup(mapping: Mapping[_T, _T], key: _T) -> _T:
    if key in mapping:
        return mapping[key]
    return key


def _node_signature_logical(
    node: LogicalOpNode, ctx: _NormCtx = _EMPTY_NORM_CTX, producer_index: Mapping[str, int] | None = None,
) -> tuple[_Tree, ...]:
    """Direct slotted SSA node hash signature (zero ``semantic_projection()``)."""
    prods = tuple(
        (idx, ("internal", producer_index[p]) if (producer_index is not None and p in producer_index)
         else ("external", _normalized(p, ctx)), port)
        for idx, p, port in node.input_producers)
    members = tuple(_node_signature_logical(m, ctx, producer_index) for m in node.contraction_members)
    return (
        _normalized(node.op_id, ctx), node.semantic_kind, node.role, node.stage, node.quant_role,
        node.logical_inputs, node.logical_outputs, node.native_layer_id, node.source_bindings,
        node.is_component_exit, node.published_call_output_port, node.source_boundary, node.stream,
        node.speculative_role, node.kv_pointwise_kind,
        _dep_signature(node.data_deps, ctx, producer_index), _dep_signature(node.control_deps, ctx, producer_index),
        prods, _normalized(_logical_contract_key(node), ctx),
        tuple(_slot_lookup(ctx.slots, r) for r in node.requests) if ctx.slots else node.requests, members,
    )


def _values_isomorphic(v0: _Tree, vr: _Tree, c0: _NormCtx, cr: _NormCtx) -> bool:
    """Short-circuit structural equality matching per-graph slot-normalized values."""
    if _atomic(v0) and _atomic(vr):
        return v0 == vr
    if _plain_text(v0) and _plain_text(vr):
        return _normalized(v0, c0) == _normalized(vr, cr)
    if _plain_sequence(v0) and _plain_sequence(vr):
        if len(v0) != len(vr):
            return False
        for a, b in zip(v0, vr, strict=True):
            if type(a) in _REBIND_ATOMIC and type(b) in _REBIND_ATOMIC:
                if a != b:
                    return False
            elif not _values_isomorphic(a, b, c0, cr):
                return False
        return True
    if _plain_record(v0) and _plain_record(vr):
        keys0 = {str(k) for k in v0 if str(k) not in _SKIP_NORM_META_KEYS}
        if keys0 != {str(k) for k in vr if str(k) not in _SKIP_NORM_META_KEYS}:
            return False
        for k in keys0:
            a, b = v0[k], vr[k]
            if type(a) in _REBIND_ATOMIC and type(b) in _REBIND_ATOMIC:
                if a != b:
                    return False
            elif not _values_isomorphic(a, b, c0, cr):
                return False
        return True
    return _normalized(v0, c0) == _normalized(vr, cr)


def _deps_isomorphic(
    deps0: tuple[str, ...], deps_r: tuple[str, ...], c0: _NormCtx, cr: _NormCtx,
    seen0: Mapping[str, int] | None, seen_r: Mapping[str, int] | None,
) -> bool:
    if len(deps0) != len(deps_r):
        return False
    diff_ctx = c0.slots != cr.slots or c0.rank_slots != cr.rank_slots
    if seen0 is not None and seen_r is not None:
        for d0, dr in zip(deps0, deps_r, strict=True):
            s0, sr = str(d0), str(dr)
            in0, in_r = s0 in seen0, sr in seen_r
            if in0 != in_r or (in0 and seen0[s0] != seen_r[sr]):
                return False
            if not in0 and (s0 != sr or diff_ctx) and not _values_isomorphic(s0, sr, c0, cr):
                return False
        return True
    return True if (deps0 == deps_r and not diff_ctx) else _values_isomorphic(deps0, deps_r, c0, cr)


def _producers_isomorphic(
    p0: tuple[tuple[int, str, str], ...], pr: tuple[tuple[int, str, str], ...], c0: _NormCtx, cr: _NormCtx,
    seen0: Mapping[str, int] | None, seen_r: Mapping[str, int] | None,
) -> bool:
    if len(p0) != len(pr):
        return False
    diff_ctx = c0.slots != cr.slots or c0.rank_slots != cr.rank_slots
    for (idx0, prod0, port0), (idxr, prodr, portr) in zip(p0, pr, strict=True):
        if idx0 != idxr or port0 != portr:
            return False
        if seen0 is not None and seen_r is not None:
            in0, in_r = prod0 in seen0, prodr in seen_r
            if in0 != in_r or (in0 and seen0[prod0] != seen_r[prodr]):
                return False
            if in0:
                continue
        if (prod0 != prodr or diff_ctx) and not _values_isomorphic(prod0, prodr, c0, cr):
            return False
    return True


def _nodes_isomorphic_logical(
    n0: LogicalOpNode, nr: LogicalOpNode, c0: _NormCtx, cr: _NormCtx, *,
    req_slots_r: Mapping[str, str] | None = None,
    seen0: Mapping[str, int] | None = None, seen_r: Mapping[str, int] | None = None,
) -> bool:
    """Direct slotted SSA structural isomorphism check (zero ``semantic_projection()``)."""
    eff_req_r = cr.slots if req_slots_r is None else req_slots_r
    ranks_differ = c0.rank_slots != cr.rank_slots
    if (n0.op_id != nr.op_id or c0.slots != cr.slots or ranks_differ) and not _values_isomorphic(n0.op_id, nr.op_id, c0, cr):
        return False
    if not _deps_isomorphic(n0.data_deps, nr.data_deps, c0, cr, seen0, seen_r):
        return False
    if (n0.control_deps or nr.control_deps) and not _deps_isomorphic(n0.control_deps, nr.control_deps, c0, cr, seen0, seen_r):
        return False
    if (n0.input_producers or nr.input_producers) and not _producers_isomorphic(
        n0.input_producers, nr.input_producers, c0, cr, seen0, seen_r):
        return False
    if n0 is nr and c0.slots == eff_req_r and not ranks_differ:
        return True
    if (
        n0.semantic_kind != nr.semantic_kind or n0.role != nr.role or n0.stage != nr.stage
        or n0.quant_role != nr.quant_role or n0.logical_inputs != nr.logical_inputs
        or n0.logical_outputs != nr.logical_outputs or n0.native_layer_id != nr.native_layer_id
        or n0.source_bindings != nr.source_bindings or n0.is_component_exit != nr.is_component_exit
        or n0.published_call_output_port != nr.published_call_output_port
        or n0.source_boundary != nr.source_boundary or n0.stream != nr.stream
        or n0.speculative_role != nr.speculative_role or n0.kv_pointwise_kind != nr.kv_pointwise_kind
        or len(n0.requests) != len(nr.requests) or len(n0.contraction_members) != len(nr.contraction_members)
    ):
        return False
    if n0.requests and tuple(_slot_lookup(c0.slots, r) for r in n0.requests) != tuple(_slot_lookup(eff_req_r, r) for r in nr.requests):
        return False
    if n0.contraction_members and not all(
        _nodes_isomorphic_logical(m0, mr, c0, cr, req_slots_r=eff_req_r, seen0=seen0, seen_r=seen_r)
        for m0, mr in zip(n0.contraction_members, nr.contraction_members, strict=True)
    ):
        return False
    if (
        c0.slots == cr.slots and not ranks_differ
        and n0.semantics == nr.semantics and n0.logical_attrs == nr.logical_attrs
        and n0.ports == nr.ports and n0.quant == nr.quant and n0.sharding == nr.sharding
        and n0.execution == nr.execution and n0.capture == nr.capture
    ):
        return True
    return _values_isomorphic(_logical_contract_key(n0), _logical_contract_key(nr), c0, cr)


def _graph_signature_logical(nodes: Sequence[LogicalOpNode], ctx: _NormCtx = _EMPTY_NORM_CTX) -> tuple[Hashable, ...]:
    seen_producers: dict[str, int] = {}
    sigs: list[tuple[_Tree, ...]] = []
    for idx, node in enumerate(nodes):
        sigs.append(_node_signature_logical(node, ctx, producer_index=seen_producers))
        seen_producers[node.op_id] = idx
    return tuple(sigs)


def _replica_hardware_signature(
    case: _CaseContext, replica: int, placement: PhysicalRankMap,
) -> tuple[Hashable, ...]:
    """Physical die, datapath capability, and incident link signature for quotient verification."""
    from mindie_agent.sim.schema.datapath import _arch_capability_key, datapath_for_devices

    parallel = case.runtime.parallel
    pp = max(1, int(parallel.pp))
    links = case.machine.links or ()
    transfer_channels = case.machine.transfer_channels or ()
    stage_sigs = []
    rank_to_pos: dict[int, int] = {}
    for stage in range(pp):
        ranks = placement.stage_ranks(int(replica), stage)
        for rk in ranks:
            if int(rk) not in rank_to_pos:
                rank_to_pos[int(rk)] = len(rank_to_pos)
        dies = tuple(placement.die_for_rank(rank) for rank in ranks)
        stage_rank_set = frozenset(int(d.rank) for d in dies)
        compute_arch, datapath = datapath_for_devices(
            dies, links=links, transfer_channels=transfer_channels,
        )
        ub_edges = datapath.ub_peer_edges or ()
        in_stage_ub = sum(1 for src, dst in ub_edges if src in stage_rank_set and dst in stage_rank_set)
        out_stage_ub = sum(1 for src, dst in ub_edges if src in stage_rank_set and dst not in stage_rank_set)
        dp_sig = datapath._signature((in_stage_ub, out_stage_ub))
        arch_sig = (
            _arch_capability_key(compute_arch),
            tuple(
                (rt.name, rt.provides, _freeze_attr(rt.conditions))
                for rt in compute_arch.runtimes
            ),
        )
        die_sig = tuple(
            (str(d.sku), d.rates, d.buffers, d.compute_peaks, d.compute_peak_aliases, d.service_modes,
             d.store_queues, d.work_units, d.resource_units, d.buffer_units, float(d.launch_us),
             _freeze_attr(d.kernel_invocations), d.memory_access, d.hbm_read_bytes_per_s, d.hbm_write_bytes_per_s,
             d.hbm_rw_alpha, int(d.simt_ub_carveout_bytes), _freeze_attr(d.subtile_wave),
             _freeze_slot(d.dispatch_sync), d.physical_mechanisms.signature)
            for d in dies)
        stage_sigs.append((die_sig, dp_sig, arch_sig))
    replica_ranks = frozenset(rank_to_pos)
    link_sigs = []
    for link in links:
        members = tuple(int(m) for m in link.members)
        if not any(m in replica_ranks for m in members):
            continue
        is_intra = all(m in replica_ranks for m in members)
        local_pos = tuple(sorted(rank_to_pos[m] for m in members if m in rank_to_pos))
        local_eps = tuple(sorted(
            (rank_to_pos[int(rk)], float(rate))
            for rk, rate in link.endpoint_rates
            if int(rk) in rank_to_pos
        ))
        link_sigs.append((
            is_intra, local_pos, len(members), str(link.channel), str(link.protocol),
            str(link.semantics), str(link.scope), float(link.capacity_bytes_per_ms),
            link.peak_capacity_bytes_per_ms, float(link.bw_utilization), float(link.latency_us),
            int(link.switch_hops), link.switch_hop_latency_us.entries, link.switch_capacity_bytes_per_ms,
            link.transaction_bytes, int(link.alignment_bytes), int(link.protocol_overhead_bytes),
            link.protocol_bands, local_eps,
        ))
    link_sigs.sort(key=repr)
    return (tuple(stage_sigs), tuple(link_sigs))


def _cohort_hardware_homogeneous(case: _CaseContext | None, ordered_keys: Sequence[int]) -> bool:
    """Verify all participating cohort replicas share identical physical service supply."""
    if len(ordered_keys) <= 1:
        return True
    if not isinstance(case, _CaseContext):
        return True
    machine = case.machine
    runtime = case.runtime
    if machine is None or runtime is None or not _provides_placement(machine):
        return True
    try:
        placement = machine.validate_placement(runtime.parallel)
        base_sig = _replica_hardware_signature(case, int(ordered_keys[0]), placement)
        return all(
            _replica_hardware_signature(case, int(rep), placement) == base_sig
            for rep in ordered_keys[1:]
        )
    except (ModelingError, IndexError, KeyError):
        return _homogeneous_or_false(machine)


def _replica_local_rank_slots(
    case: _CaseContext | None, replica: int, topology: Topology | None = None,
) -> dict[int, str] | None:
    if not isinstance(case, _CaseContext) or case.machine is None or case.runtime is None:
        return None
    from mindie_agent.sim.prediction.topology import Topology

    parallel = case.runtime.parallel
    topo = topology if topology is not None else Topology(case.machine, parallel)
    slots: dict[int, str] = {}
    for stage in range(parallel.pp):
        for rank in topo.ranks(replica, stage):
            slots.setdefault(int(rank), str(len(slots)))
    return slots or None


def _collect_rank_tokens(value: _Tree, out: set[int]) -> None:
    """Collect integer rank ids cited via ``@r<N>`` in normalized fields."""
    if _atomic(value):
        return
    if _plain_text(value):
        if "@r" in value:
            out.update(int(m[0][2:]) for m in RANK_TOKEN.finditer(value))
        return
    if _plain_sequence(value) or _set_members(value):
        for item in value:
            _collect_rank_tokens(item, out)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) not in _SKIP_NORM_META_KEYS:
                _collect_rank_tokens(item, out)


def _graph_rank_tokens_logical(nodes: Sequence[LogicalOpNode]) -> set[int]:
    """Scan one SSA replica graph for any ``@r<N>`` rank tokens in structural fields."""
    tokens: set[int] = set()
    for node in nodes:
        for text in (node.op_id, *node.data_deps, *node.control_deps, *(p for _, p, _ in node.input_producers)):
            if "@r" in text:
                _collect_rank_tokens(text, tokens)
        _collect_rank_tokens(_logical_contract_key(node), tokens)
        if node.contraction_members:
            tokens.update(_graph_rank_tokens_logical(node.contraction_members))
    return tokens


def prove_homogeneous_cohort_logical(
    case: _CaseContext | None, plans: Mapping[int, _LogicalPlan], *,
    selected_implementations: Mapping[int, _Selection] | None = None,
    initial_cache_states: Mapping[int, _CacheState] | None = None,
) -> CohortReuseProof:
    """Prove structural isomorphism of a complete pure-SSA replica cohort."""
    if not isinstance(plans, Mapping) or not plans:
        return CohortReuseProof(False, ("cohort_empty",), replicas=0)
    replicas, ordered_keys = len(plans), sorted(plans)
    ordered = [_nodes(plans[key]) for key in ordered_keys]
    reasons: list[str] = []
    if any(len(graph) != len(ordered[0]) for graph in ordered[1:]):
        reasons.append("asymmetric_replica_graph")
    elif len(ordered) > 1:
        base_nodes = ordered[0]
        base_ctx, tokens0 = _request_slot_map_logical(base_nodes), _graph_rank_tokens_logical(base_nodes)
        shared_topo = rank_slots0 = None
        if isinstance(case, _CaseContext) and case.machine is not None and case.runtime is not None:
            from mindie_agent.sim.prediction.topology import Topology
            shared_topo = Topology(case.machine, case.runtime.parallel)
            rank_slots0 = _replica_local_rank_slots(case, int(ordered_keys[0]), shared_topo)
        for rep_key, graph in zip(ordered_keys[1:], ordered[1:], strict=True):
            rep_ctx = _request_slot_map_logical(graph)
            if len(base_ctx.slots) != len(rep_ctx.slots):
                reasons.append("asymmetric_replica_graph")
                break
            meta_slots = {**base_ctx.slots, **rep_ctx.slots} if base_ctx.slots else rep_ctx.slots
            meta_ctx = (
                _NormCtx(_compile_token_pattern(tuple(meta_slots)), meta_slots, _common_prefix(tuple(meta_slots)))
                if meta_slots != rep_ctx.slots else rep_ctx
            )
            tokens_r = _graph_rank_tokens_logical(graph)
            if not tokens0 and not tokens_r:
                c0, cr = base_ctx, meta_ctx
            else:
                rslots_r = _replica_local_rank_slots(case, int(rep_key), shared_topo)
                eff_r = (
                    rank_slots0
                    if (rank_slots0 is not None and rslots_r is not None and rank_slots0 != rslots_r
                        and tokens_r and not (tokens_r & rslots_r.keys()) and (tokens_r & rank_slots0.keys()))
                    else rslots_r
                )
                c0, cr = replace(base_ctx, rank_slots=rank_slots0), replace(meta_ctx, rank_slots=eff_r)
            seen0: dict[str, int] = {}
            seen_r: dict[str, int] = {}
            is_iso = True
            for idx, (n0, nr) in enumerate(zip(base_nodes, graph, strict=True)):
                if not _nodes_isomorphic_logical(n0, nr, c0, cr, req_slots_r=rep_ctx.slots, seen0=seen0, seen_r=seen_r):
                    is_iso = False
                    break
                seen0[n0.op_id] = seen_r[nr.op_id] = idx
            if not is_iso:
                reasons.append("asymmetric_replica_graph")
                break
    if selected_implementations is not None:
        selections = [selected_implementations.get(key) for key in ordered_keys]
        if any(item != selections[0] for item in selections[1:]):
            reasons.append("asymmetric_implementation_selection")
    if initial_cache_states is not None:
        states = [initial_cache_states.get(key) for key in ordered_keys]
        if any(item != states[0] for item in states[1:]):
            reasons.append("asymmetric_cache_state")
    if reasons:
        return CohortReuseProof(False, tuple(reasons), replicas=replicas)
    quotient = True
    if not _cohort_hardware_homogeneous(case, ordered_keys):
        quotient = False
        reasons.append("heterogeneous_replica_hardware")
    for node in ordered[0]:
        if node.source_boundary:
            quotient = False
            reasons.append("source_bound_collective")
        if _node_wire_bytes(node) > 0:
            quotient = False
            reasons.append("shared_link_demand")
        tr = node.execution.transport
        if (tr.present and tr.value.mc2_phase.present) or node.execution.fusion.fusion_group_key.present:
            quotient = False
            reasons.append("fused_source_mechanism")
    return CohortReuseProof(
        True, tuple({r: None for r in reasons}), template_reused=True, execution_quotient=quotient,
        fallback_reason="" if quotient else "full_execution_retained", replicas=replicas)


prove_homogeneous_cohort = prove_homogeneous_cohort_logical


def _request_binding_pattern(binding: Mapping[str, str]) -> re.Pattern[str] | None:
    """One whole-request matcher for nested metadata string leaves."""
    if not binding:
        return None
    return _compile_token_pattern(tuple(str(key) for key in binding if str(key)))


def _rebind_request_text(
    value: str, pattern: re.Pattern[str], binding: Mapping[str, str], prefix: str,
) -> str:
    if prefix and prefix not in value:
        return value
    if value in binding:
        return binding[value]

    def rebind_request(match: re.Match[str]) -> str:
        return binding[match.group()]

    return pattern.sub(rebind_request, value)


def _rank_map(
    case: Case, replica: int, *, template_replica: int = 0, topology: Topology | None = None,
) -> dict[int, int]:
    from mindie_agent.sim.prediction.topology import Topology

    parallel = case.runtime.parallel
    topo = topology if topology is not None else Topology(case.machine, parallel)
    mapping: dict[int, int] = {}
    for stage in range(max(1, int(parallel.pp))):
        base = topo.ranks(int(template_replica), stage)
        target = topo.ranks(int(replica), stage)
        mapping.update({int(left): int(right)
                        for left, right in zip(base, target, strict=True)})
    return mapping


def _rebind_group_ranks(
    raw_group: tuple[int, ...], width: int, stride: int, stage: int,
    replica: int, rank_map: Mapping[int, int],
    case: Case | None, topology: Topology | None, local_groups_cache: _RankGroupsCache,
) -> tuple[tuple[int, ...], Topology | None]:
    if raw_group and all(rank in rank_map for rank in raw_group):
        return tuple(rank_map[rank] for rank in raw_group), topology
    if case is not None and width > 1:
        if topology is None:
            from mindie_agent.sim.prediction.topology import Topology
            topology = Topology(case.machine, case.runtime.parallel)
        anchor = topology.ranks(int(replica), stage)[0]
        cache_key = (stage, width, stride)
        groups = local_groups_cache.get(cache_key)
        if groups is None:
            groups = local_tp_groups(
                case.machine, case.runtime.parallel,
                stage=stage, width=width, stride=stride)
            local_groups_cache[cache_key] = groups
        return next((group for group in groups if anchor in group), raw_group), topology
    mapped = tuple(rank_map.get(rank, rank) for rank in raw_group)
    return (mapped if len(set(mapped)) == len(raw_group) else raw_group), topology


def _ep_owner_map(
    case: Case | None,
    rank_map: Mapping[int, int],
    replica: int,
    template_replica: int,
) -> dict[int, int]:
    """Map template EP-local ordinals to target replica EP-local ordinals."""
    if case is None or not rank_map:
        return dict(rank_map)
    from mindie_agent.sim.prediction.execution.rank_ledger import ep_groups

    parallel = case.runtime.parallel
    owner_by_rank: dict[int, int] = {}
    for group_replica in {template_replica: None, replica: None}:
        for stage in range(parallel.pp):
            _, groups = ep_groups(parallel, case.machine, group_replica, stage)
            for group in groups:
                for ordinal, rank in enumerate(group):
                    owner_by_rank[int(rank)] = ordinal
    try:
        return {owner_by_rank[left]: owner_by_rank[right] for left, right in rank_map.items()}
    except KeyError as exc:
        raise ModelingError(f"cohort_ep_owner_rank_unassigned:{exc}") from exc


def rebind_replica_graph_logical(
    template: Sequence[LogicalOpNode], *, replica: int, placement: _RankPlacement[_RankKey] | None,
    request_binding: Mapping[str, str] | None,
    state_bindings: Mapping[str, str] | None,
    physical_rank: int | None = None,
    case: Case | None = None,
    template_replica: int = 0,
    topology: Topology | None = None,
    local_groups_cache: _RankGroupsCache | None = None,
) -> _LogicalGraph:
    """Rebind rank/request/state identities of one pure-SSA semantic template."""
    rank_placement: dict[_RankKey, int | str] = dict(placement or ())
    rank_map = {int(key): int(value) for key, value in rank_placement.items()}
    ep_map = _ep_owner_map(case, rank_map, replica, template_replica)
    fallback = int(replica if physical_rank is None else physical_rank)
    requests = {str(key): str(value) for key, value in dict(request_binding or ()).items()}
    request_pattern = _request_binding_pattern(requests)
    request_prefix = _common_prefix(tuple(requests)) if requests else ""
    states = dict(state_bindings or ())
    groups_cache = {} if local_groups_cache is None else local_groups_cache

    def _rebind_ident(text: str) -> str:
        out = text
        if "@r" in out:
            if rank_map:
                def rebind_rank(match: re.Match[str]) -> str:
                    rank = int(match[0][2:])
                    return f"@r{lookup_or(rank_map, rank, rank)}"

                out = RANK_TOKEN.sub(rebind_rank, out)
            else:
                out = RANK_TOKEN.sub(f"@r{fallback}", out)
        if request_pattern is not None:
            out = _rebind_request_text(out, request_pattern, requests, request_prefix)
        return out

    def rebind_id(identifier: NodeId) -> NodeId:
        return NodeId(_rebind_ident(identifier.value))

    def rebind_id_slot(identifier: Slot[NodeId]) -> Slot[NodeId]:
        return Slot.of(rebind_id(identifier.value)) if identifier.present else identifier

    def rebind_geometry(geometry: TensorGeometry) -> TensorGeometry:
        version = geometry.data_version
        if version.present and str(version.value) in states:
            version = Slot.of(states[str(version.value)])
        return replace(geometry, producer=rebind_id_slot(geometry.producer), data_version=version)

    def _map_int(mapping: Mapping[int, int], key: int) -> int:
        return _slot_lookup(mapping, key)

    def _map_req(name: str) -> str:
        return _slot_lookup(requests, name)

    def _rebind_node(node: LogicalOpNode) -> LogicalOpNode:
        nonlocal topology
        op_id, sharding, ports, execution = _rebind_ident(node.op_id), node.sharding, node.ports, node.execution
        if sharding.group_ranks:
            group, topology = _rebind_group_ranks(
                sharding.group_ranks, sharding.local_tp_width.value_or(1), sharding.local_tp_stride.value_or(1),
                sharding.source_stage.value_or(node.stage), replica, rank_map, case, topology, groups_cache)
            sharding = replace(sharding, group_ranks=group)
        if sharding.ep_rank.present:
            sharding = replace(sharding, ep_rank=Slot.of(_map_int(ep_map, sharding.ep_rank.value)))
        inputs, controls = ports.input_bindings, ports.control_edges
        ports = replace(
            ports,
            input_bindings=Slot.of(tuple(replace(e, producer=rebind_id(e.producer)) for e in inputs.value)) if inputs.present else EMPTY_SLOT,
            control_edges=Slot.of(tuple(replace(e, predecessor=rebind_id(e.predecessor), rewritten_from=rebind_id_slot(e.rewritten_from))
                                        for e in controls.value)) if controls.present else EMPTY_SLOT,
            alias_of=rebind_id_slot(ports.alias_of), activation_producer=rebind_id_slot(ports.activation_producer),
            payload_producer=rebind_id_slot(ports.payload_producer), topk_ids_producer=rebind_id_slot(ports.topk_ids_producer),
            tensor_inputs=tuple(rebind_geometry(i) for i in ports.tensor_inputs),
            tensor_outputs=tuple(rebind_geometry(i) for i in ports.tensor_outputs),
            source_views=tuple(rebind_geometry(i) for i in ports.source_views),
            input_port_versions=tuple(rebind_geometry(i) for i in ports.input_port_versions),
            output_port_aliases=tuple(rebind_geometry(i) for i in ports.output_port_aliases))
        operands, lowering, moe, memory, token = execution.operands, execution.lowering, execution.moe, execution.memory, execution.token_work
        if operands.present:
            opnd = operands.value
            operands = Slot.of(replace(
                opnd, activation_scale_producer=rebind_id_slot(opnd.activation_scale_producer),
                group_list_producer=rebind_id_slot(opnd.group_list_producer),
                inverse_index_producer=rebind_id_slot(opnd.inverse_index_producer),
                activation_input_segments=tuple(replace(s, producer=rebind_id(s.producer)) for s in opnd.activation_input_segments)))
        if lowering.occurrence.present:
            occ = lowering.occurrence.value
            phys = occ.rank
            lowering = replace(lowering, occurrence=Slot.of(replace(
                occ, op_id=rebind_id(occ.op_id), replica=Slot.of(replica) if occ.replica.present else EMPTY_SLOT,
                rank=Slot.of(_map_int(rank_map, phys.value)) if phys.present else EMPTY_SLOT)))
        if moe.routing_price_owner.present:
            moe = replace(moe, routing_price_owner=Slot.of(_map_int(ep_map, moe.routing_price_owner.value)))
        if memory.memory_accesses:
            memory = replace(memory, memory_accesses=tuple(replace(a, buffer=_rebind_ident(a.buffer)) for a in memory.memory_accesses))
        token = replace(
            token, selected_request_ids=tuple(_map_req(n) for n in token.selected_request_ids),
            media_tokens_by_request=tuple(replace(i, request_id=_map_req(i.request_id)) for i in token.media_tokens_by_request),
            selected_tokens_by_request=tuple(replace(i, request_id=_map_req(i.request_id)) for i in token.selected_tokens_by_request))
        members = tuple(_rebind_node(m) for m in node.contraction_members) if node.contraction_members else ()
        return replace(
            node, op_id=op_id, data_deps=tuple(_rebind_ident(d) for d in node.data_deps),
            control_deps=tuple(_rebind_ident(d) for d in node.control_deps),
            input_producers=tuple((i, _rebind_ident(p), pt) for i, p, pt in node.input_producers),
            requests=tuple(_map_req(r) for r in node.requests), ports=ports, sharding=sharding,
            execution=replace(execution, lowering=lowering, moe=moe, memory=memory, operands=operands, token_work=token),
            contraction_members=members)

    return tuple(_rebind_node(node) for node in template)


rebind_replica_graph = rebind_replica_graph_logical


def _request_ids_logical(graph: Sequence[LogicalOpNode]) -> tuple[str, ...]:
    return tuple({request: None for node in graph for request in node.requests})


def _cohort_cache_key_logical(
    case: Case, template_nodes: _LogicalGraph, replica_keys: tuple[int, ...],
    rank_map: Mapping[int, int], proof: CohortReuseProof,
) -> GraphKey:
    tpl_ctx = replace(_request_slot_map_logical(template_nodes),
                      rank_slots={int(rk): str(idx) for idx, rk in enumerate(sorted(rank_map))})
    return semantic_graph_key(
        case, None, scope="cohort",
        selection_signature=(proof.reasons, replica_keys, _graph_signature_logical(template_nodes, tpl_ctx)))


def prepare_cohort_graphs_logical(
    case: Case, plans: Mapping[int, _LogicalPlan], *, reuse: str,
    graph_cache: SemanticGraphCache[_LogicalGraph] | None = None,
) -> PreparedLogicalCohort:
    """Prepare full or template-reused pure-SSA cohort graphs without dropping traffic."""
    mode = str(reuse)
    if mode not in REUSE_MODES:
        raise ModelingError(f"homogeneous_graph_reuse_unsupported:{reuse}")
    graphs = {int(replica): _nodes(value) for replica, value in plans.items()}
    if mode == REUSE_OFF:
        return PreparedLogicalCohort(
            graphs, CohortReuseProof(False, ("reuse_off",), fallback_reason="reuse_off", replicas=len(graphs)),
            False, False, "reuse_off")
    proof = prove_homogeneous_cohort_logical(case, graphs)
    if mode == REUSE_REQUIRE and not proof.template_reused:
        raise ModelingError("homogeneous_graph_reuse_proof_required:" + ",".join(proof.reasons))
    if not proof.template_reused:
        return PreparedLogicalCohort(graphs, proof, False, False, ",".join(proof.reasons) or "proof_failed")
    from mindie_agent.sim.prediction.topology import Topology

    shared_topology = Topology(case.machine, case.runtime.parallel)
    local_groups_cache: _RankGroupsCache = {}
    template_rep = min(graphs)
    request_ids = {r: _request_ids_logical(g) for r, g in graphs.items()}
    rank_maps = {r: _rank_map(case, r, template_replica=template_rep, topology=shared_topology) for r in graphs}
    ranks_by_replica = {r: (min(m.values()) if m else int(r)) for r, m in rank_maps.items()}
    cache_stats: Mapping[str, int] = {}
    if graph_cache is not None:
        key = _cohort_cache_key_logical(case, graphs[template_rep], tuple(sorted(graphs)), rank_maps[template_rep], proof)
        template = graph_cache.get_or_build(key, lambda: graphs[template_rep])
        cache_stats = graph_cache.stats()
    else:
        template = graphs[template_rep]
    template_req_ids = _request_ids_logical(template)
    rebound: dict[int, _LogicalGraph] = {}
    for replica in sorted(graphs):
        replica_requests = request_ids[replica]
        if replica == template_rep and replica_requests == template_req_ids:
            rebound[replica] = tuple(template)
            continue
        req_binding = (dict(zip(template_req_ids, replica_requests, strict=True))
                       if len(template_req_ids) == len(replica_requests) else {})
        candidate = rebind_replica_graph_logical(
            template, replica=replica, placement=rank_maps[replica], request_binding=req_binding,
            state_bindings=None, physical_rank=_slot_lookup(ranks_by_replica, replica), case=case,
            template_replica=template_rep, topology=shared_topology, local_groups_cache=local_groups_cache)
        actual = graphs[replica]
        if len(candidate) == len(actual) and all(_nodes_causally_equal(a, b) for a, b in zip(candidate, actual, strict=True)):
            rebound[replica] = tuple(replace(a, provenance=b.provenance) for a, b in zip(candidate, actual, strict=True))
        else:
            rebound[replica] = actual
    return PreparedLogicalCohort(rebound, proof, True, proof.execution_quotient, proof.fallback_reason, cache_stats)


prepare_cohort_graphs = prepare_cohort_graphs_logical
