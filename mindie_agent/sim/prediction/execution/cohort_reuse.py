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

from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.graph import SemanticGraphCache, semantic_graph_key
from mindie_agent.sim.prediction.program.physical_key import operator_contract_key
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.device_input import DispatchSyncSpec, StarsSpec, SubtileWaveSpec
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OpSpec,
    OwnerMemoryResidency,
    OwnerScheduleSpec,
    SerialPhaseSpec,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ParallelSpec, local_tp_groups

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.topology import Topology
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.hardware import Hardware, PhysicalRankMap

RANK_GROUP = 1
REUSE_OFF = "off"
REUSE_AUTO = "auto"
REUSE_REQUIRE = "require"
REUSE_MODES = frozenset({REUSE_OFF, REUSE_AUTO, REUSE_REQUIRE})
RANK_TOKEN = re.compile(r"@r(\d+)")
_TRIE_END = ""
_EMPTY_REQUEST_SLOTS: Mapping[str, str] = MappingProxyType({})
_T = TypeVar("_T")
_Selection = TypeVar("_Selection")
_CacheState = TypeVar("_CacheState")
_Trie: TypeAlias = dict[str, "_Trie | bool"]
_Tree: TypeAlias = "Hashable | Mapping[str, _Tree] | Sequence[_Tree] | Set[_Tree] | _RebuildableMapping"
_OpGraph: TypeAlias = tuple[OpSpec, ...]
_RankGroupsCache: TypeAlias = dict[tuple[int, int, int], tuple[tuple[int, ...], ...]]
_RankKey = TypeVar("_RankKey", bound=int | str)
_RankPlacement: TypeAlias = "Mapping[_RankKey, int | str] | Iterable[tuple[_RankKey, int | str]]"


class _RebuildableMapping(Protocol):
    """Constructor contract for mapping subclasses in live operator fields."""

    def __init__(self, pairs: Iterable[tuple[str, _Tree]], /) -> None: ...

    def items(self) -> Iterable[tuple[str, _Tree]]: ...


@runtime_checkable
class _HasOps(Protocol):
    @property
    def ops(self) -> Iterable[OpSpec]: ...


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


_Plan: TypeAlias = Iterable[OpSpec] | _HasOps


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


@dataclass(frozen=True)
class PreparedCohort:
    graphs: Mapping[int, _OpGraph]
    proof: CohortReuseProof
    template_reused: bool
    execution_quotient: bool
    fallback_reason: str
    cache_stats: Mapping[str, int] = field(default_factory=dict)


def _ops(value: _Plan) -> _OpGraph:
    if isinstance(value, _HasOps):
        return tuple(value.ops)
    return tuple(value)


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
    """Freeze the declared fields in their original order for the cohort signature."""
    members: tuple[tuple[str, Hashable], ...]
    match value:
        case TensorPrecisionABI():
            members = (
                ("linear_method", value.linear_method),
                ("input_dtype", value.input_dtype),
                ("weight_dtype", value.weight_dtype),
                ("output_dtype", value.output_dtype),
                ("compute_dtype", value.compute_dtype),
                ("accum_dtype", value.accum_dtype),
                ("weight_layout", value.weight_layout),
                ("weight_block", _freeze_attr(value.weight_block)),
                ("weight_scale_dtype", value.weight_scale_dtype),
                ("weight_scale_bytes", value.weight_scale_bytes),
                ("weight_quant", value.weight_quant),
                ("abi_signature", value.abi_signature),
                ("act_group_size", value.act_group_size),
                ("act_scale_dtype", value.act_scale_dtype),
                ("act_scale_pack", value.act_scale_pack),
                ("explicit_cast_on_entry", value.explicit_cast_on_entry),
                ("explicit_cast_on_exit", value.explicit_cast_on_exit),
                ("activation_quant_mode", value.activation_quant_mode),
                ("weight_offset_dtype", value.weight_offset_dtype),
            )
        case KernelBinding():
            members = (
                ("kernel_id", value.kernel_id),
                ("backend", value.backend),
                ("arch_family", value.arch_family),
                ("submodule", value.submodule),
                ("macro_module", value.macro_module),
                ("readiness", value.readiness),
                ("source_ref", _freeze_slot(value.source_ref)),
                ("recipe_id", value.recipe_id),
                ("template_id", value.template_id),
            )
        case SourceRef():
            members = tuple(value.to_dict().items())
        case OwnerScheduleSpec():
            members = (
                ("owner_kind", value.owner_kind),
                ("tiling_strategy", value.tiling_strategy),
                ("parallel_axis", value.parallel_axis),
                ("work_tiles", value.work_tiles),
                ("launched_owners", value.launched_owners),
                ("active_owners", value.active_owners),
                ("total_owners", value.total_owners),
                ("max_tiles_per_owner", value.max_tiles_per_owner),
                ("residency", _freeze_attr(value.residency)),
                ("serial_phases", _freeze_attr(value.serial_phases)),
                ("dispatch_envelope_source", value.dispatch_envelope_source),
            )
        case OwnerMemoryResidency() | SerialPhaseSpec() | StarsSpec():
            members = tuple((name, _freeze_attr(item)) for name, item in value.to_dict().items())
        case InvocationTiming():
            members = (
                ("startup_ms", value.startup_ms),
                ("minimum_ms", value.minimum_ms),
                ("provenance", _freeze_attr(value.provenance)),
            )
        case SubtileWaveSpec():
            members = (
                ("native_mode", value.native_mode),
                ("tile_m", value.tile_m),
                ("tile_n", value.tile_n),
                ("tile_k", value.tile_k),
                ("independently_issuable_m", value.independently_issuable_m),
                ("owner_groups", value.owner_groups),
                ("cube_k", _freeze_slot(value.cube_k)),
            )
        case DispatchSyncSpec():
            members = (
                ("stars", _freeze_attr(value.stars)),
                ("host_submit_service", value.host_submit_service),
                ("d2h_channel", value.d2h_channel),
                ("split_host_service", value.split_host_service),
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


def _request_slot_map(graph: Sequence[OpSpec]) -> tuple[dict[str, str], re.Pattern[str] | None, str]:
    """Map one graph's distinct request IDs to canonical first-appearance slots."""
    req_ids = _request_ids(graph)
    if not req_ids:
        return {}, None, ""
    slots = {req: f"@req{idx}" for idx, req in enumerate(req_ids)}
    return slots, _compile_token_pattern(req_ids), _common_prefix(req_ids)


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


def _normalized(
    value: _Tree,
    request_pattern: re.Pattern[str] | None = None,
    request_slots: Mapping[str, str] = _EMPTY_REQUEST_SLOTS,
    request_prefix: str = "",
    local_rank_slots: Mapping[int, str] | None = None,
) -> _Tree:
    if _atomic(value):
        return value
    if _plain_text(value):
        if request_slots and value in request_slots:
            return request_slots[value]
        if "@r" in value:
            if local_rank_slots is not None:
                def normalize_rank(match: re.Match[str]) -> str:
                    rank = int(match.group(RANK_GROUP))
                    return f"@r_local_{local_rank_slots[rank]}" if rank in local_rank_slots else match.group(0)

                text = RANK_TOKEN.sub(normalize_rank, value)
            else:
                text = RANK_TOKEN.sub("@r*", value)
        else:
            text = value
        if request_pattern is not None and (not request_prefix or request_prefix in text):
            def normalize_request(match: re.Match[str]) -> str:
                return request_slots[match.group()]

            text = request_pattern.sub(normalize_request, text)
        return text
    if isinstance(value, Mapping):
        return tuple(sorted(
            ((str(key), _normalized(item, request_pattern, request_slots, request_prefix, local_rank_slots))
             for key, item in value.items()
             if str(key) not in _SKIP_NORM_META_KEYS),
            key=_field_name))
    if _sequence(value):
        return tuple(
            _normalized(item, request_pattern, request_slots, request_prefix, local_rank_slots)
            for item in value
        )
    if _set_members(value):
        return tuple(sorted(
            (_normalized(item, request_pattern, request_slots, request_prefix, local_rank_slots)
             for item in value),
            key=repr))
    return value


def _op_signature(
    op: OpSpec,
    request_pattern: re.Pattern[str] | None = None,
    request_slots: Mapping[str, str] = _EMPTY_REQUEST_SLOTS,
    request_prefix: str = "",
    local_rank_slots: Mapping[int, str] | None = None,
    producer_index: Mapping[str, int] | None = None,
) -> tuple[_Tree, ...]:
    op_requests = tuple(op.requests or ())
    raw_deps = tuple(op.deps or ())
    dep_sig: _Tree
    if producer_index is not None:
        dep_sig = tuple(
            ("internal", producer_index[str(dep)]) if str(dep) in producer_index
            else ("external", _normalized(
                str(dep), request_pattern, request_slots, request_prefix, local_rank_slots,
            ))
            for dep in raw_deps
        )
    else:
        dep_sig = _normalized(
            raw_deps, request_pattern, request_slots, request_prefix, local_rank_slots,
        )
    return (
        _normalized(
            str(op.op_id),
            request_pattern, request_slots, request_prefix, local_rank_slots,
        ),
        str(op.family), str(op.recipe),
        str(op.phase), int(op.stage),
        str(op.dtype), str(op.layout),
        tuple(op.semantic_shape or ()),
        tuple(op.local_shape or ()),
        tuple(op.padded_shape or ()),
        tuple(op.launch_shape or ()),
        float(op.flops or 0),
        float(op.hbm_bytes or 0),
        float(op.mte2_bytes or 0),
        float(op.mte3_bytes or 0),
        float(op.vector_ops or 0),
        float(op.link_bytes or 0),
        str(op.link_scope or ""),
        str(op.source_boundary),
        tuple(op.returns or ()),
        str(op.stream or ""),
        _freeze_attr(_slot_value(op.precision_abi)),
        _freeze_attr(_slot_value(op.kernel_binding)),
        _freeze_attr(_slot_value(op.owner_schedule)),
        op.port_precision_reqs,
        str(op.coverage or ""),
        dep_sig,
        _normalized(
            operator_contract_key(op),
            request_pattern, request_slots, request_prefix, local_rank_slots,
        ),
        _normalized(
            op.matrix_flops_typed or op.matrix_flops,
            request_pattern, request_slots, request_prefix, local_rank_slots,
        ),
        tuple(request_slots.get(str(r), str(r)) for r in op_requests) if request_slots else op_requests,
    )


def _values_isomorphic(
    v0: _Tree,
    vr: _Tree,
    pat0: re.Pattern[str] | None,
    slots0: Mapping[str, str],
    pfx0: str,
    pat_r: re.Pattern[str] | None,
    slots_r: Mapping[str, str],
    pfx_r: str,
    rank_slots0: Mapping[int, str] | None = None,
    rank_slots_r: Mapping[int, str] | None = None,
) -> bool:
    """Short-circuit structural equality matching per-graph slot-normalized values."""
    if _atomic(v0) and _atomic(vr):
        return v0 == vr
    if _plain_text(v0) and _plain_text(vr):
        return (
            _normalized(v0, pat0, slots0, pfx0, rank_slots0)
            == _normalized(vr, pat_r, slots_r, pfx_r, rank_slots_r)
        )
    if _plain_sequence(v0) and _plain_sequence(vr):
        if len(v0) != len(vr):
            return False
        for a, b in zip(v0, vr, strict=True):
            if type(a) in _REBIND_ATOMIC and type(b) in _REBIND_ATOMIC:
                if a != b:
                    return False
            elif not _values_isomorphic(
                a, b, pat0, slots0, pfx0, pat_r, slots_r, pfx_r, rank_slots0, rank_slots_r,
            ):
                return False
        return True
    if _plain_record(v0) and _plain_record(vr):
        keys0 = {str(k) for k in v0 if str(k) not in _SKIP_NORM_META_KEYS}
        keys_r = {str(k) for k in vr if str(k) not in _SKIP_NORM_META_KEYS}
        if keys0 != keys_r:
            return False
        for k in keys0:
            a, b = v0[k], vr[k]
            if type(a) in _REBIND_ATOMIC and type(b) in _REBIND_ATOMIC:
                if a != b:
                    return False
            elif not _values_isomorphic(
                a, b, pat0, slots0, pfx0, pat_r, slots_r, pfx_r, rank_slots0, rank_slots_r,
            ):
                return False
        return True
    return (
        _normalized(v0, pat0, slots0, pfx0, rank_slots0)
        == _normalized(vr, pat_r, slots_r, pfx_r, rank_slots_r)
    )


def _deps_isomorphic(
    deps0: tuple[str, ...],
    deps_r: tuple[str, ...],
    pat0: re.Pattern[str] | None,
    slots0: Mapping[str, str],
    pfx0: str,
    pat_r: re.Pattern[str] | None,
    slots_r: Mapping[str, str],
    pfx_r: str,
    seen0: Mapping[str, int] | None,
    seen_r: Mapping[str, int] | None,
    rank_slots0: Mapping[int, str] | None = None,
    rank_slots_r: Mapping[int, str] | None = None,
) -> bool:
    if len(deps0) != len(deps_r):
        return False
    ranks_differ = rank_slots0 != rank_slots_r
    if seen0 is not None and seen_r is not None:
        for d0, dr in zip(deps0, deps_r, strict=True):
            s0, sr = str(d0), str(dr)
            in0, in_r = s0 in seen0, sr in seen_r
            if in0 != in_r:
                return False
            if in0:
                if seen0[s0] != seen_r[sr]:
                    return False
            elif (s0 != sr or slots0 != slots_r or ranks_differ) and not _values_isomorphic(
                s0, sr, pat0, slots0, pfx0, pat_r, slots_r, pfx_r,
                rank_slots0, rank_slots_r,
            ):
                return False
        return True
    if deps0 != deps_r or slots0 != slots_r or ranks_differ:
        return _values_isomorphic(
            deps0, deps_r, pat0, slots0, pfx0, pat_r, slots_r, pfx_r,
            rank_slots0, rank_slots_r,
        )
    return True


def _ops_isomorphic(
    op0: OpSpec,
    op_r: OpSpec,
    pat0: re.Pattern[str] | None,
    slots0: Mapping[str, str],
    pfx0: str,
    pat_r: re.Pattern[str] | None,
    slots_r: Mapping[str, str],
    pfx_r: str,
    *,
    req_slots_r: Mapping[str, str] | None = None,
    seen0: Mapping[str, int] | None = None,
    seen_r: Mapping[str, int] | None = None,
    rank_slots0: Mapping[int, str] | None = None,
    rank_slots_r: Mapping[int, str] | None = None,
) -> bool:
    """Structural isomorphism check enforcing request bijection, producer wiring, and typed ABI equality."""
    eff_req_r = slots_r if req_slots_r is None else req_slots_r
    ranks_differ = rank_slots0 != rank_slots_r
    id0 = str(op0.op_id)
    id_r = str(op_r.op_id)
    if (id0 != id_r or slots0 != slots_r or ranks_differ) and not _values_isomorphic(
        id0, id_r, pat0, slots0, pfx0, pat_r, slots_r, pfx_r,
        rank_slots0, rank_slots_r,
    ):
        return False
    deps0 = tuple(op0.deps or ())
    deps_r = tuple(op_r.deps or ())
    if not _deps_isomorphic(
        deps0, deps_r, pat0, slots0, pfx0, pat_r, slots_r, pfx_r,
        seen0, seen_r, rank_slots0, rank_slots_r,
    ):
        return False
    if op0 is op_r and slots0 == eff_req_r and not ranks_differ:
        return True
    req0 = tuple(op0.requests or ())
    req_r = tuple(op_r.requests or ())
    if (
        str(op0.family) != str(op_r.family)
        or str(op0.recipe) != str(op_r.recipe)
        or str(op0.phase) != str(op_r.phase)
        or int(op0.stage) != int(op_r.stage)
        or str(op0.dtype) != str(op_r.dtype)
        or str(op0.layout) != str(op_r.layout)
        or tuple(op0.semantic_shape or ()) != tuple(op_r.semantic_shape or ())
        or tuple(op0.local_shape or ()) != tuple(op_r.local_shape or ())
        or tuple(op0.padded_shape or ()) != tuple(op_r.padded_shape or ())
        or tuple(op0.launch_shape or ()) != tuple(op_r.launch_shape or ())
        or float(op0.flops or 0) != float(op_r.flops or 0)
        or float(op0.hbm_bytes or 0) != float(op_r.hbm_bytes or 0)
        or float(op0.mte2_bytes or 0) != float(op_r.mte2_bytes or 0)
        or float(op0.mte3_bytes or 0) != float(op_r.mte3_bytes or 0)
        or float(op0.vector_ops or 0) != float(op_r.vector_ops or 0)
        or float(op0.link_bytes or 0) != float(op_r.link_bytes or 0)
        or str(op0.link_scope or "") != str(op_r.link_scope or "")
        or str(op0.source_boundary) != str(op_r.source_boundary)
        or tuple(op0.returns or ()) != tuple(op_r.returns or ())
        or str(op0.stream or "") != str(op_r.stream or "")
        or _slot_value(op0.precision_abi) != _slot_value(op_r.precision_abi)
        or _slot_value(op0.kernel_binding) != _slot_value(op_r.kernel_binding)
        or _slot_value(op0.owner_schedule) != _slot_value(op_r.owner_schedule)
        or (op0.port_precision_reqs)
        != (op_r.port_precision_reqs)
        or str(op0.coverage or "") != str(op_r.coverage or "")
        or len(req0) != len(req_r)
    ):
        return False
    if req0 and tuple(slots0.get(str(r), str(r)) for r in req0) != tuple(eff_req_r.get(str(r), str(r)) for r in req_r):
        return False
    if not _values_isomorphic(
        operator_contract_key(op0), operator_contract_key(op_r),
        pat0, slots0, pfx0, pat_r, slots_r, pfx_r, rank_slots0, rank_slots_r,
    ):
        return False
    mf0 = op0.matrix_flops_typed or op0.matrix_flops
    mf_r = op_r.matrix_flops_typed or op_r.matrix_flops
    return (mf0 == mf_r and slots0 == slots_r and not ranks_differ) or _values_isomorphic(
        mf0, mf_r, pat0, slots0, pfx0, pat_r, slots_r, pfx_r,
        rank_slots0, rank_slots_r,
    )


def _graph_signature(
    ops: Sequence[OpSpec],
    request_pattern: re.Pattern[str] | None = None,
    request_slots: Mapping[str, str] = _EMPTY_REQUEST_SLOTS,
    request_prefix: str = "",
    local_rank_slots: Mapping[int, str] | None = None,
) -> tuple[Hashable, ...]:
    seen_producers: dict[str, int] = {}
    sigs: list[tuple[_Tree, ...]] = []
    for idx, op in enumerate(ops):
        sigs.append(_op_signature(
            op, request_pattern, request_slots, request_prefix,
            local_rank_slots, producer_index=seen_producers,
        ))
        seen_producers[str(op.op_id)] = idx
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
            (
                str(d.sku), d.rates, d.buffers, d.compute_peaks, d.compute_peak_aliases,
                d.service_modes, d.store_queues, d.work_units, d.resource_units,
                d.buffer_units, float(d.launch_us), _freeze_attr(d.kernel_invocations),
                d.memory_access, d.hbm_read_bytes_per_s, d.hbm_write_bytes_per_s,
                d.hbm_rw_alpha, int(d.simt_ub_carveout_bytes),
                _freeze_attr(d.subtile_wave), _freeze_slot(d.dispatch_sync),
                d.physical_mechanisms.signature,
            )
            for d in dies
        )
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
            is_intra,
            local_pos,
            len(members),
            str(link.channel),
            str(link.protocol),
            str(link.semantics),
            str(link.scope),
            float(link.capacity_bytes_per_ms),
            link.peak_capacity_bytes_per_ms,
            float(link.bw_utilization),
            float(link.latency_us),
            int(link.switch_hops),
            link.switch_hop_latency_us.entries,
            link.switch_capacity_bytes_per_ms,
            link.transaction_bytes,
            int(link.alignment_bytes),
            int(link.protocol_overhead_bytes),
            link.protocol_bands,
            local_eps,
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
            for match in RANK_TOKEN.finditer(value):
                out.add(int(match.group(RANK_GROUP)))
        return
    if _plain_sequence(value):
        for item in value:
            _collect_rank_tokens(item, out)
        return
    if _plain_record(value):
        for key, item in value.items():
            if str(key) not in _SKIP_NORM_META_KEYS:
                _collect_rank_tokens(item, out)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) not in _SKIP_NORM_META_KEYS:
                _collect_rank_tokens(item, out)
        return
    if _set_members(value):
        for item in value:
            _collect_rank_tokens(item, out)


def _graph_rank_tokens(ops: Sequence[OpSpec]) -> set[int]:
    """Scan one replica graph for any ``@r<N>`` rank tokens in structural fields."""
    tokens: set[int] = set()
    for op in ops:
        op_id = op.op_id
        if op_id and "@r" in str(op_id):
            _collect_rank_tokens(str(op_id), tokens)
        for dep in op.deps or ():
            s_dep = str(dep)
            if "@r" in s_dep:
                _collect_rank_tokens(s_dep, tokens)
        mf = op.matrix_flops or ()
        if mf:
            _collect_rank_tokens(mf, tokens)
        _collect_rank_tokens(operator_contract_key(op), tokens)
    return tokens


def prove_homogeneous_cohort(
    case: _CaseContext | None, plans: Mapping[int, _Plan], *,
    selected_implementations: Mapping[int, _Selection] | None = None,
    initial_cache_states: Mapping[int, _CacheState] | None = None,
) -> CohortReuseProof:
    """Prove structural isomorphism of a complete replica cohort."""
    if not isinstance(plans, Mapping) or not plans:
        return CohortReuseProof(False, ("cohort_empty",), replicas=0)
    replicas = len(plans)
    ordered_keys = sorted(plans)
    ordered = [_ops(plans[key]) for key in ordered_keys]
    reasons: list[str] = []
    if any(len(graph) != len(ordered[0]) for graph in ordered[1:]):
        reasons.append("asymmetric_replica_graph")
    elif len(ordered) > 1:
        base_ops = ordered[0]
        slots0, pat0, pfx0 = _request_slot_map(base_ops)
        tokens0 = _graph_rank_tokens(base_ops)
        shared_topo = None
        rank_slots0 = None
        if isinstance(case, _CaseContext) and case.machine is not None and case.runtime is not None:
            from mindie_agent.sim.prediction.topology import Topology
            shared_topo = Topology(case.machine, case.runtime.parallel)
            rank_slots0 = _replica_local_rank_slots(case, int(ordered_keys[0]), shared_topo)
        for rep_key, graph in zip(ordered_keys[1:], ordered[1:], strict=True):
            slots_r, pat_r, pfx_r = _request_slot_map(graph)
            if len(slots0) != len(slots_r):
                reasons.append("asymmetric_replica_graph")
                break
            meta_slots_r = {**slots0, **slots_r} if slots0 else slots_r
            if meta_slots_r != slots_r:
                meta_tokens_r = tuple(meta_slots_r)
                meta_pat_r = _compile_token_pattern(meta_tokens_r)
                meta_pfx_r = _common_prefix(meta_tokens_r)
            else:
                meta_pat_r, meta_pfx_r = pat_r, pfx_r
            tokens_r = _graph_rank_tokens(graph)
            if not tokens0 and not tokens_r:
                eff_rank_slots0 = None
                eff_rank_slots_r = None
            else:
                rank_slots_r = _replica_local_rank_slots(case, int(rep_key), shared_topo)
                eff_rank_slots0 = rank_slots0
                if (
                    rank_slots0 is not None
                    and rank_slots_r is not None
                    and rank_slots0 != rank_slots_r
                    and tokens_r
                    and not (tokens_r & rank_slots_r.keys())
                    and (tokens_r & rank_slots0.keys())
                ):
                    eff_rank_slots_r = rank_slots0
                else:
                    eff_rank_slots_r = rank_slots_r
            seen0: dict[str, int] = {}
            seen_r: dict[str, int] = {}
            is_iso = True
            for idx, (o0, o_r) in enumerate(zip(base_ops, graph, strict=True)):
                if not _ops_isomorphic(
                    o0, o_r, pat0, slots0, pfx0,
                    meta_pat_r, meta_slots_r, meta_pfx_r,
                    req_slots_r=slots_r, seen0=seen0, seen_r=seen_r,
                    rank_slots0=eff_rank_slots0, rank_slots_r=eff_rank_slots_r,
                ):
                    is_iso = False
                    break
                seen0[str(o0.op_id)] = idx
                seen_r[str(o_r.op_id)] = idx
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
    template_reused = not reasons
    if not template_reused:
        return CohortReuseProof(False, tuple(reasons), replicas=replicas)
    quotient = True
    if not _cohort_hardware_homogeneous(case, ordered_keys):
        quotient = False
        reasons.append("heterogeneous_replica_hardware")
    for op in ordered[0]:
        if op.source_boundary:
            quotient = False
            reasons.append("source_bound_collective")
        if float(op.link_bytes or 0) > 0:
            quotient = False
            reasons.append("shared_link_demand")
        transport = op.execution.transport
        if (transport.present and transport.value.mc2_phase.present
                or op.execution.fusion.fusion_group_key.present):
            quotient = False
            reasons.append("fused_source_mechanism")
    unique_reasons = tuple({reason: None for reason in reasons})
    return CohortReuseProof(
        True, unique_reasons, template_reused=True,
        execution_quotient=quotient,
        fallback_reason=("" if quotient else "full_execution_retained"),
        replicas=replicas,
    )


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


def rebind_replica_graph(
    template: Sequence[OpSpec], *, replica: int, placement: _RankPlacement[_RankKey] | None,
    request_binding: Mapping[str, str] | None,
    state_bindings: Mapping[str, str] | None,
    physical_rank: int | None = None,
    case: Case | None = None,
    template_replica: int = 0,
    topology: Topology | None = None,
    local_groups_cache: _RankGroupsCache | None = None,
) -> _OpGraph:
    """Rebind rank/request/state identities of one semantic template."""
    rank_placement: dict[_RankKey, int | str] = dict(placement or ())
    rank_map = {int(key): int(value) for key, value in rank_placement.items()}
    ep_map = _ep_owner_map(case, rank_map, replica, template_replica)
    fallback = int(replica if physical_rank is None else physical_rank)
    requests = {str(key): str(value)
                for key, value in dict(request_binding or ()).items()}
    request_pattern = _request_binding_pattern(requests)
    request_prefix = _common_prefix(tuple(requests)) if requests else ""
    states = dict(state_bindings or ())
    groups_cache = {} if local_groups_cache is None else local_groups_cache
    def _rebind_ident(text: str) -> str:
        out = text
        if "@r" in out:
            if rank_map:
                def rebind_rank(match: re.Match[str]) -> str:
                    return f"@r{rank_map.get(int(match.group(RANK_GROUP)), int(match.group(RANK_GROUP)))}"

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

    rebound = []
    for op in template:
        op_id = _rebind_ident(op.op_id)
        sharding = op.sharding
        if sharding.group_ranks:
            group, topology = _rebind_group_ranks(
                sharding.group_ranks, sharding.local_tp_width.value_or(1),
                sharding.local_tp_stride.value_or(1), sharding.source_stage.value_or(op.stage),
                replica, rank_map, case, topology, groups_cache)
            sharding = replace(sharding, group_ranks=group)
        if sharding.ep_rank.present:
            rank = sharding.ep_rank.value
            sharding = replace(sharding, ep_rank=Slot.of(ep_map.get(rank, rank)))
        ports = op.ports
        inputs = ports.input_bindings
        controls = ports.control_edges
        ports = replace(
            ports,
            input_bindings=Slot.of(tuple(replace(entry, producer=rebind_id(entry.producer))
                                         for entry in inputs.value)) if inputs.present else EMPTY_SLOT,
            control_edges=Slot.of(tuple(replace(
                edge, predecessor=rebind_id(edge.predecessor), rewritten_from=rebind_id_slot(edge.rewritten_from),
            ) for edge in controls.value)) if controls.present else EMPTY_SLOT,
            alias_of=rebind_id_slot(ports.alias_of),
            activation_producer=rebind_id_slot(ports.activation_producer),
            payload_producer=rebind_id_slot(ports.payload_producer),
            topk_ids_producer=rebind_id_slot(ports.topk_ids_producer),
            tensor_inputs=tuple(rebind_geometry(item) for item in ports.tensor_inputs),
            tensor_outputs=tuple(rebind_geometry(item) for item in ports.tensor_outputs),
            source_views=tuple(rebind_geometry(item) for item in ports.source_views),
            input_port_versions=tuple(rebind_geometry(item) for item in ports.input_port_versions),
            output_port_aliases=tuple(rebind_geometry(item) for item in ports.output_port_aliases),
        )
        execution = op.execution
        operands = execution.operands
        if operands.present:
            operand = operands.value
            operands = Slot.of(replace(
                operand,
                activation_scale_producer=rebind_id_slot(operand.activation_scale_producer),
                group_list_producer=rebind_id_slot(operand.group_list_producer),
                inverse_index_producer=rebind_id_slot(operand.inverse_index_producer),
                activation_input_segments=tuple(replace(segment, producer=rebind_id(segment.producer))
                                                for segment in operand.activation_input_segments),
            ))
        lowering = execution.lowering
        occurrence = lowering.occurrence
        if occurrence.present:
            value = occurrence.value
            physical = value.rank
            lowering = replace(lowering, occurrence=Slot.of(replace(
                value, op_id=rebind_id(value.op_id),
                replica=Slot.of(replica) if value.replica.present else EMPTY_SLOT,
                rank=Slot.of(rank_map.get(physical.value, physical.value)) if physical.present else EMPTY_SLOT,
            )))
        moe = execution.moe
        owner = moe.routing_price_owner
        if owner.present:
            moe = replace(moe, routing_price_owner=Slot.of(ep_map.get(owner.value, owner.value)))
        token = execution.token_work
        token = replace(
            token,
            selected_request_ids=tuple(requests.get(name, name) for name in token.selected_request_ids),
            media_tokens_by_request=tuple(replace(item, request_id=requests.get(item.request_id, item.request_id))
                                          for item in token.media_tokens_by_request),
            selected_tokens_by_request=tuple(replace(item, request_id=requests.get(item.request_id, item.request_id))
                                             for item in token.selected_tokens_by_request),
        )
        rebound.append(replace(
            op, op_id=op_id, deps=tuple(_rebind_ident(dep) for dep in op.deps),
            requests=tuple(requests.get(request, request) for request in op.requests),
            ports=ports, sharding=sharding,
            execution=replace(execution, lowering=lowering, moe=moe, operands=operands, token_work=token),
        ))
    return tuple(rebound)


def _request_ids(graph: Sequence[OpSpec]) -> tuple[str, ...]:
    requests = (str(request) for op in graph for request in (op.requests or ()))
    return tuple({request: None for request in requests})



def prepare_cohort_graphs(
    case: Case, plans: Mapping[int, _Plan], *, reuse: str,
    graph_cache: SemanticGraphCache[_OpGraph] | None = None,
) -> PreparedCohort:
    """Prepare full or template-reused cohort graphs without dropping traffic."""
    mode = str(reuse)
    if mode not in REUSE_MODES:
        raise ModelingError(f"homogeneous_graph_reuse_unsupported:{reuse}")
    graphs = {int(replica): _ops(value) for replica, value in plans.items()}
    if mode == REUSE_OFF:
        proof = CohortReuseProof(
            False, ("reuse_off",), fallback_reason="reuse_off",
            replicas=len(graphs))
        return PreparedCohort(graphs, proof, False, False, "reuse_off")
    proof = prove_homogeneous_cohort(case, graphs)
    if mode == REUSE_REQUIRE and not proof.template_reused:
        raise ModelingError(
            "homogeneous_graph_reuse_proof_required:" + ",".join(proof.reasons))
    if not proof.template_reused:
        return PreparedCohort(graphs, proof, False, False,
                              ",".join(proof.reasons) or "proof_failed")
    from mindie_agent.sim.prediction.topology import Topology

    shared_topology = Topology(case.machine, case.runtime.parallel)
    local_groups_cache: _RankGroupsCache = {}
    template_rep = min(graphs)
    request_ids = {replica: _request_ids(graph)
                   for replica, graph in graphs.items()}
    rank_maps = {
        replica: _rank_map(
            case, replica, template_replica=template_rep, topology=shared_topology,
        )
        for replica in graphs
    }
    ranks_by_replica = {
        replica: (min(mapping.values()) if mapping else int(replica))
        for replica, mapping in rank_maps.items()
    }
    cache_stats = {}
    if graph_cache is not None:
        tpl_slots, tpl_pat, tpl_pfx = _request_slot_map(graphs[template_rep])
        tpl_rank_slots = {
            int(rk): str(idx)
            for idx, rk in enumerate(sorted(rank_maps[template_rep]))
        }
        key = semantic_graph_key(
            case, None, scope="cohort",
            selection_signature=(proof.reasons, tuple(sorted(graphs)),
                                 _graph_signature(
                                     graphs[template_rep], tpl_pat, tpl_slots, tpl_pfx,
                                     local_rank_slots=tpl_rank_slots)))
        template = graph_cache.get_or_build(key, lambda: graphs[template_rep])
        cache_stats = graph_cache.stats()
    else:
        template = graphs[template_rep]
    template_req_ids = _request_ids(template)
    rebound: dict[int, _OpGraph] = {}
    for replica in sorted(graphs):
        replica_requests = request_ids[replica]
        if replica == template_rep and replica_requests == template_req_ids:
            rebound[replica] = tuple(template)
            continue
        request_binding = (
            dict(zip(template_req_ids, replica_requests, strict=True))
            if len(template_req_ids) == len(replica_requests)
            else {})
        candidate = rebind_replica_graph(
            template, replica=replica, placement=rank_maps[replica],
            request_binding=request_binding, state_bindings=None,
            physical_rank=ranks_by_replica.get(replica, replica),
            case=case, template_replica=template_rep, topology=shared_topology,
            local_groups_cache=local_groups_cache)
        # Prefer the actual replica graph when the template cannot represent its bindings.
        actual = graphs[replica]
        if len(candidate) == len(actual) and all(
            left.semantic_projection() == right.semantic_projection()
            for left, right in zip(candidate, actual, strict=True)
        ):
            rebound[replica] = tuple(replace(left, provenance=right.provenance, notes=right.notes)
                                     for left, right in zip(candidate, actual, strict=True))
        else:
            rebound[replica] = actual
    return PreparedCohort(
        rebound, proof, True, proof.execution_quotient,
        proof.fallback_reason, cache_stats)
