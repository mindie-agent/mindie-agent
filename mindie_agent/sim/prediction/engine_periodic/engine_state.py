# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static and dynamic parts of the Engine frontier.

[Role] Split, validate and freeze the restricted Engine state shape.
[Invariants] The static key preserves real scalar types. Every changed dynamic
  field is validated and retained with its original type.
[Timeouts & Locks] Bounded by the supplied frontier. No locks or I/O.
[Side-Effect Policy] Builds immutable values and adjusts only caller-provided counters.
"""
from __future__ import annotations

import math
from typing import Literal, TypeAlias, TypeGuard

from mindie_agent.core.memo_scope import _bounded_lru_cache

from .snapshots import (
    _EMPTY_TUPLE_NODE,
    _FALSE_NODE,
    _INT_TUPLE_MAX_LEN,
    _NONE_NODE,
    _SMALL_INT_LIMIT,
    _SMALL_INT_NODES,
    _TRUE_NODE,
    _TUPLE_BASE_SIZE,
    _TUPLE_PTR_SIZE,
    _ZERO_FLOAT_NODE,
    FrozenNode,
    IntNode,
    PeriodicContractError,
    ScalarNode,
    StructuralTuple,
    StructuralValue,
    TupleNode,
    _all_exact_ints,
    _freeze_int_tuple,
    _freeze_snapshot,
    _is_exact_tuple,
    _measure_retained,
)

_StrNode: TypeAlias = tuple[Literal["str"], str]
_NumericNode: TypeAlias = IntNode | tuple[Literal["float"], float]
_Placement: TypeAlias = tuple[tuple[str, tuple[int, ...]], ...]
_EngineTupleKey: TypeAlias = tuple["_EngineTupleKey | str | int", ...]
EngineStaticKey: TypeAlias = tuple[
    tuple[_EngineTupleKey, int, tuple[tuple[_StrNode, _NumericNode], ...], _EngineTupleKey, bool, ScalarNode],
    ...,
]
EngineDynamicInput: TypeAlias = tuple[StructuralTuple, StructuralTuple, StructuralTuple, StructuralTuple, StructuralTuple]

_ENGINE_STATE_FIELDS = 5
_DYNAMIC_TASK_FIELDS = 4
_STATIC_TASK_NODE_OVERHEAD = 4
_PAIR_NODE_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * 2
_SINGLE_NODE_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE
_REMAINING_ENTRY_SIZE = _PAIR_NODE_SIZE * 3
_TASK_NODE_BASE_SIZE = _PAIR_NODE_SIZE * 2
_BLOCKED_EMPTY_TASK_SIZE = (
    _TUPLE_BASE_SIZE + _PAIR_NODE_SIZE + _SINGLE_NODE_SIZE + _TASK_NODE_BASE_SIZE
)
_BLOCKED_EMPTY_TASK_NODES: tuple[TupleNode, ...] = tuple(
    ("tuple", (_EMPTY_TUPLE_NODE, _SMALL_INT_NODES[w], _ZERO_FLOAT_NODE, _NONE_NODE))
    for w in range(_SMALL_INT_LIMIT)
)
_PERIODIC_KEY_ARITY = 5
_OPAQUE_KEY_ARITY = 2
_STATIC_TASK_FIELDS = 6
_STATIC_NODE_CACHE_LIMIT = 512
_INTERN_STR_MAX_LEN = 64
_CAP_ENTRY_NODES = 3
_PLACEMENT_PAIR_NODES = 3
_TASK_SCALAR_NODES = 3
_SIX_TUPLE_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * _STATIC_TASK_FIELDS
_FIVE_TUPLE_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * _PERIODIC_KEY_ARITY
_PAIR_BODY_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * _OPAQUE_KEY_ARITY


@_bounded_lru_cache(maxsize=_STATIC_NODE_CACHE_LIMIT)
def _intern_str_node(text: str) -> _StrNode:
    """Share canonical ``("str", text)`` leaves for short resource/kind labels."""
    return ("str", text)


def _str_node(text: str) -> _StrNode:
    """Intern only short labels so rejected oversized payloads never linger in caches."""
    return _intern_str_node(text) if len(text) <= _INTERN_STR_MAX_LEN else ("str", text)


def _clear_engine_state_caches() -> None:
    """Release all process-local canonical node caches on ``reset_state_caches()``."""
    _intern_str_node.cache_clear()
    _freeze_placement_pair.cache_clear()
    _freeze_placement_tuple.cache_clear()
    _freeze_int_tuple.cache_clear()


@_bounded_lru_cache(maxsize=_STATIC_NODE_CACHE_LIMIT)
def _freeze_placement_pair(resource: str, units: tuple[int, ...]) -> TupleNode:
    """Cache canonical placement entry ``("tuple", (("str", r), ("tuple", ints)))``."""
    units_node = (
        _EMPTY_TUPLE_NODE
        if not units
        else (
            _freeze_int_tuple(units)
            if len(units) <= _INT_TUPLE_MAX_LEN
            else (
                "tuple",
                tuple(
                    _SMALL_INT_NODES[u] if 0 <= u < _SMALL_INT_LIMIT else ("int", u)
                    for u in units
                ),
            )
        )
    )
    return ("tuple", (_str_node(resource), units_node))


@_bounded_lru_cache(maxsize=_STATIC_NODE_CACHE_LIMIT)
def _freeze_placement_tuple(placement: _Placement) -> TupleNode:
    """Cache canonical placement tuple after exact-type validation."""
    if not placement:
        return _EMPTY_TUPLE_NODE
    return ("tuple", tuple(_freeze_placement_pair(r, u) for r, u in placement))


def _freeze_static_key_node(
    key: StructuralTuple, seen: set[int],
) -> tuple[FrozenNode, int, int]:
    """Freeze a validated task key and return ``(node, node_count, retained_bytes)``."""
    kn = len(key)
    n1: _StrNode | IntNode
    if kn == _OPAQUE_KEY_ARITY and type(key[0]) is str and type(key[1]) is str:
        n0 = _str_node(key[0])
        n1 = _str_node(key[1])
        added = _PAIR_NODE_SIZE + _PAIR_BODY_SIZE
        if id(n0) not in seen:
            added += _measure_retained(n0, seen=seen)
        if id(n1) not in seen:
            added += _measure_retained(n1, seen=seen)
        return ("tuple", (n0, n1)), _OPAQUE_KEY_ARITY + 1, added
    if (
        kn == _PERIODIC_KEY_ARITY
        and type(key[0]) is str
        and type(key[1]) is int
        and type(key[2]) is int
        and type(key[3]) is int
        and type(key[4]) is str
    ):
        v1, v2, v3 = key[1], key[2], key[3]
        n0 = _str_node(key[0])
        n1 = _SMALL_INT_NODES[v1] if 0 <= v1 < _SMALL_INT_LIMIT else ("int", v1)
        n2 = _SMALL_INT_NODES[v2] if 0 <= v2 < _SMALL_INT_LIMIT else ("int", v2)
        n3 = _SMALL_INT_NODES[v3] if 0 <= v3 < _SMALL_INT_LIMIT else ("int", v3)
        n4 = _str_node(key[4])
        added = _PAIR_NODE_SIZE + _FIVE_TUPLE_SIZE
        for leaf in (n0, n1, n2, n3, n4):
            if id(leaf) not in seen:
                added += _measure_retained(leaf, seen=seen)
        return ("tuple", (n0, n1, n2, n3, n4)), _PERIODIC_KEY_ARITY + 1, added
    sub = [0]
    node = _freeze_snapshot(key, path="template.key", counter=sub)
    return node, sub[0], _measure_retained(node, seen=seen)


def _freeze_static_caps_node(
    caps: StructuralTuple, seen: set[int],
) -> tuple[FrozenNode, int, int]:
    """Freeze validated task caps and return ``(node, node_count, retained_bytes)``."""
    if not caps:
        added = _measure_retained(_EMPTY_TUPLE_NODE, seen=seen) if id(_EMPTY_TUPLE_NODE) not in seen else 0
        return _EMPTY_TUPLE_NODE, 1, added
    sub_caps: list[TupleNode] = []
    nodes = 1
    added = _PAIR_NODE_SIZE
    for pair in caps:
        cname, camt = _static_cap_pair(pair)
        k_node = _str_node(cname)
        a_node: _NumericNode
        if type(camt) is int:
            a_node = (
                _SMALL_INT_NODES[camt]
                if 0 <= camt < _SMALL_INT_LIMIT
                else ("int", camt)
            )
        else:
            a_node = (
                _ZERO_FLOAT_NODE
                if (camt == 0.0 and not math.copysign(1.0, camt) < 0.0)
                else ("float", camt)
            )
        sub_caps.append(("tuple", (k_node, a_node)))
        nodes += _CAP_ENTRY_NODES
        added += _PAIR_NODE_SIZE + _PAIR_BODY_SIZE
        if id(k_node) not in seen:
            added += _measure_retained(k_node, seen=seen)
        if id(a_node) not in seen:
            added += _measure_retained(a_node, seen=seen)
    inner = tuple(sub_caps)
    added += _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(inner)
    return ("tuple", inner), nodes, added


def _cacheable_placement(placement: StructuralTuple) -> TypeGuard[_Placement]:
    for pair in placement:
        if not _is_exact_tuple(pair) or len(pair) != 2:
            return False
        resource, units = pair
        if (
            type(resource) is not str
            or len(resource) > _INTERN_STR_MAX_LEN
            or not _is_exact_tuple(units)
            or len(units) > _INT_TUPLE_MAX_LEN
            or not _all_exact_ints(units)
        ):
            return False
    return True


def _freeze_static_placement_node(
    placement: StructuralTuple, seen: set[int],
) -> tuple[FrozenNode, int, int]:
    """Freeze validated task placement and return ``(node, node_count, retained_bytes)``."""
    if not placement:
        added = _measure_retained(_EMPTY_TUPLE_NODE, seen=seen) if id(_EMPTY_TUPLE_NODE) not in seen else 0
        return _EMPTY_TUPLE_NODE, 1, added
    if not _cacheable_placement(placement):
        sub = [0]
        node = _freeze_snapshot(placement, path="template.placement", counter=sub)
        return node, sub[0], _measure_retained(node, seen=seen)
    pl_nodes = 1 + sum(_PLACEMENT_PAIR_NODES + len(units) for _, units in placement)
    pl_node = _freeze_placement_tuple(placement)
    added = _measure_retained(pl_node, seen=seen) if id(pl_node) not in seen else 0
    return pl_node, pl_nodes, added


def _freeze_static_owner_node(owner: StructuralValue, seen: set[int]) -> tuple[ScalarNode, int]:
    """Freeze validated scalar owner and return ``(node, retained_bytes)``."""
    node: ScalarNode
    if owner is None:
        node = _NONE_NODE
    else:
        if type(owner) is str:
            node = _str_node(owner)
        elif type(owner) is int:
            node = _SMALL_INT_NODES[owner] if 0 <= owner < _SMALL_INT_LIMIT else ("int", owner)
        elif type(owner) is bool:
            node = _TRUE_NODE if owner else _FALSE_NODE
        elif type(owner) is float:
            node = (
                _ZERO_FLOAT_NODE
                if (owner == 0.0 and not math.copysign(1.0, owner) < 0.0)
                else ("float", owner)
            )
        elif type(owner) is bytes:
            node = ("bytes", owner)
        else:
            raise PeriodicContractError("periodic_engine_static_invalid:owner")
    added = _measure_retained(node, seen=seen) if id(node) not in seen else 0
    return node, added


def _freeze_engine_static(static: StructuralTuple, counter: list[int]) -> tuple[TupleNode, int, set[int]]:
    """Freeze a validated Engine static tuple and return ``(snapshot, retained_bytes, seen)``."""
    nodes = 1
    seen: set[int] = set()
    # Account for the shared tag string ``"tuple"`` once, matching ``_measure_retained``.
    retained = _measure_retained("tuple", seen=seen)
    frozen_tasks: list[TupleNode] = []
    for task in static:
        key, priority, caps, placement, coupled, owner = _static_task_fields(task)
        if not _is_exact_tuple(key) or not _is_exact_tuple(caps) or not _is_exact_tuple(placement):
            raise PeriodicContractError("periodic_engine_static_task_invalid")
        nodes += _TASK_SCALAR_NODES
        key_node, k_nodes, k_bytes = _freeze_static_key_node(key, seen)
        nodes += k_nodes
        retained += k_bytes
        prio_node = (
            _SMALL_INT_NODES[priority]
            if 0 <= priority < _SMALL_INT_LIMIT
            else ("int", priority)
        )
        if id(prio_node) not in seen:
            retained += _measure_retained(prio_node, seen=seen)
        caps_node, c_nodes, c_bytes = _freeze_static_caps_node(caps, seen)
        nodes += c_nodes
        retained += c_bytes
        pl_node, p_nodes, p_bytes = _freeze_static_placement_node(placement, seen)
        nodes += p_nodes
        retained += p_bytes
        coupled_node = _TRUE_NODE if coupled else _FALSE_NODE
        if id(coupled_node) not in seen:
            retained += _measure_retained(coupled_node, seen=seen)
        owner_node, o_bytes = _freeze_static_owner_node(owner, seen)
        nodes += 1
        retained += o_bytes + _PAIR_NODE_SIZE + _SIX_TUPLE_SIZE
        frozen_tasks.append(
            ("tuple", (key_node, prio_node, caps_node, pl_node, coupled_node, owner_node))
        )
    tasks_tuple = tuple(frozen_tasks)
    retained += _PAIR_NODE_SIZE + (_TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(tasks_tuple))
    counter[0] += nodes
    return ("tuple", tasks_tuple), retained, seen


def _freeze_engine_dynamic(
    value: StructuralValue, counter: list[int] | None = None,
    sizes: list[int] | None = None,
) -> TupleNode:
    """Validate and freeze the known engine dynamic residue in one pass.

    ``sizes`` accumulates the real retained size of the frozen tree as it is
    produced.  A historical engine frame therefore knows its byte cost without
    a second recursive ``sys.getsizeof`` walk over the same nodes.
    """
    if not _is_exact_tuple(value) or len(value) != _ENGINE_STATE_FIELDS:
        raise PeriodicContractError("periodic_engine_dynamic_shape_invalid")
    task_dynamic, runs, allocations, pools, releases = value
    if not all(_is_exact_tuple(part) for part in (runs, allocations, pools, releases)) or not _is_exact_tuple(task_dynamic):
        raise PeriodicContractError("periodic_engine_dynamic_part_invalid")
    if counter is not None:
        counter[0] += _ENGINE_STATE_FIELDS

    track_size = sizes is not None
    added_size = 0
    seen_blocked_mask = 0
    frozen_tasks: list[TupleNode] = []
    for entry in task_dynamic:
        if not _is_exact_tuple(entry) or len(entry) != _DYNAMIC_TASK_FIELDS:
            raise PeriodicContractError("periodic_engine_task_dynamic_invalid")
        remaining, waiting, release, start = entry
        if (
            remaining == ()
            and type(remaining) is tuple
            and type(waiting) is int
            and 0 <= waiting < _SMALL_INT_LIMIT
            and type(release) is float
            and release == 0.0
            and not math.copysign(1.0, release) < 0.0
            and start is None
        ):
            frozen_tasks.append(_BLOCKED_EMPTY_TASK_NODES[waiting])
            if track_size:
                bit = 1 << waiting
                if not (seen_blocked_mask & bit):
                    seen_blocked_mask |= bit
                    added_size += _BLOCKED_EMPTY_TASK_SIZE
            if counter is not None:
                counter[0] += _DYNAMIC_TASK_FIELDS
            continue
        if not _is_exact_tuple(remaining):
            raise PeriodicContractError("periodic_engine_remaining_invalid")
        rem_node: TupleNode
        if remaining:
            frozen_remaining: list[TupleNode] = []
            for pair in remaining:
                if not _is_exact_tuple(pair) or len(pair) != 2:
                    raise PeriodicContractError("periodic_engine_remaining_pair_invalid")
                key, amount = pair
                if type(key) is not str:
                    raise PeriodicContractError("periodic_engine_remaining_key_invalid")
                amt_node: _NumericNode
                if type(amount) is float:
                    if not math.isfinite(amount):
                        raise PeriodicContractError("periodic_engine_remaining_value_invalid")
                    amt_node = ("float", amount)
                elif type(amount) is int:
                    amt_node = _SMALL_INT_NODES[amount] if 0 <= amount < _SMALL_INT_LIMIT else ("int", amount)
                else:
                    raise PeriodicContractError("periodic_engine_remaining_value_invalid")
                frozen_remaining.append(("tuple", (("str", key), amt_node)))
            rem_tuple = tuple(frozen_remaining)
            rem_node = ("tuple", rem_tuple)
            n_rem = len(rem_tuple)
            if counter is not None:
                counter[0] += n_rem * 2
            if track_size:
                added_size += n_rem * _REMAINING_ENTRY_SIZE + _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * n_rem
        else:
            rem_node = _EMPTY_TUPLE_NODE
            if track_size:
                added_size += _TUPLE_BASE_SIZE
        if type(waiting) is not int or waiting < 0:
            raise PeriodicContractError("periodic_engine_waiting_invalid")
        wait_node: IntNode = _SMALL_INT_NODES[waiting] if waiting < _SMALL_INT_LIMIT else ("int", waiting)
        rel_node: ScalarNode
        if release is None:
            rel_node = _NONE_NODE
            if track_size:
                added_size += _SINGLE_NODE_SIZE
        else:
            if type(release) is float:
                if not math.isfinite(release):
                    raise PeriodicContractError("periodic_engine_offset_invalid")
                rel_node = _ZERO_FLOAT_NODE if (release == 0.0 and not math.copysign(1.0, release) < 0.0) else ("float", release)
            elif type(release) is int:
                rel_node = _SMALL_INT_NODES[release] if 0 <= release < _SMALL_INT_LIMIT else ("int", release)
            else:
                raise PeriodicContractError("periodic_engine_offset_invalid")
            if track_size:
                added_size += _PAIR_NODE_SIZE
        start_node: ScalarNode
        if start is None:
            start_node = _NONE_NODE
            if track_size:
                added_size += _SINGLE_NODE_SIZE
        else:
            if type(start) is float:
                if not math.isfinite(start):
                    raise PeriodicContractError("periodic_engine_offset_invalid")
                start_node = _ZERO_FLOAT_NODE if (start == 0.0 and not math.copysign(1.0, start) < 0.0) else ("float", start)
            elif type(start) is int:
                start_node = _SMALL_INT_NODES[start] if 0 <= start < _SMALL_INT_LIMIT else ("int", start)
            else:
                raise PeriodicContractError("periodic_engine_offset_invalid")
            if track_size:
                added_size += _PAIR_NODE_SIZE
        frozen_tasks.append(("tuple", (rem_node, wait_node, rel_node, start_node)))
        if track_size:
            added_size += _TASK_NODE_BASE_SIZE
        if counter is not None:
            counter[0] += _DYNAMIC_TASK_FIELDS
    if sizes is not None:
        sizes[0] += added_size
    frozen_tail = tuple(
        _freeze_snapshot(part, path="engine_dynamic_tail", counter=counter,
                         sizes=sizes)
        for part in (runs, allocations, pools, releases))
    # Charge exactly the reference-only containers this function creates on
    # the retained path: the task tuple, its tag wrapper, the concatenated
    # body and the outer result.  Leaves were charged above.
    tasks_tuple = tuple(frozen_tasks)
    tasks_wrapper: TupleNode = ("tuple", tasks_tuple)
    body = (tasks_wrapper,) + frozen_tail
    result: TupleNode = ("tuple", body)
    if sizes is not None:
        sizes[0] += (
            (_TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(tasks_tuple))
            + _PAIR_NODE_SIZE
            + (_TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(body))
            + _PAIR_NODE_SIZE
        )
    return result


def _engine_scalar_key(value: StructuralValue, counter: list[int], *, path: str) -> ScalarNode:
    """Type-exact scalar key used by the restricted Engine static schema."""
    counter[0] += 1
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        if not math.isfinite(value):
            raise PeriodicContractError(
                f"periodic_engine_static_invalid:{path}")
        return ("float", value)
    if type(value) is str:
        return ("str", value)
    if type(value) is bytes:
        return ("bytes", value)
    raise PeriodicContractError(f"periodic_engine_static_invalid:{path}")


def _static_cap_pair(pair: StructuralValue) -> tuple[str, int | float]:
    if not _is_exact_tuple(pair) or len(pair) != 2:
        raise PeriodicContractError("periodic_engine_static_caps_invalid")
    name, amount = pair
    if type(name) is not str:
        raise PeriodicContractError("periodic_engine_static_caps_invalid")
    if type(amount) is int or (type(amount) is float and math.isfinite(amount)):
        return name, amount
    raise PeriodicContractError("periodic_engine_static_caps_invalid")


def _engine_caps_key(
    value: StructuralValue, counter: list[int],
) -> tuple[tuple[_StrNode, _NumericNode], ...]:
    if not _is_exact_tuple(value):
        raise PeriodicContractError("periodic_engine_static_caps_invalid")
    result: list[tuple[_StrNode, _NumericNode]] = []
    for pair in value:
        name, amount = _static_cap_pair(pair)
        amount_key: _NumericNode = ("int", amount) if type(amount) is int else ("float", amount)
        result.append((("str", name), amount_key))
        counter[0] += 2
    return tuple(result)


def _engine_tuple_key(value: StructuralValue, counter: list[int]) -> _EngineTupleKey:
    """Exact key for small tuple identity/placement fields of the static schema."""
    if not _is_exact_tuple(value):
        raise PeriodicContractError("periodic_engine_static_key_invalid")
    if not value:
        counter[0] += 1
        return ()
    if type(value[0]) is int and _all_exact_ints(value):
        # Exact-int fast path cannot collide with tuple-node elements.
        counter[0] += len(value) + 1
        return ("ints", value)
    result: list[_EngineTupleKey] = []
    for item in value:
        if _is_exact_tuple(item):
            result.append(_engine_tuple_key(item, counter))
        elif type(item) is int:
            result.append(_SMALL_INT_NODES[item] if 0 <= item < _SMALL_INT_LIMIT else ("int", item))
            counter[0] += 1
        elif type(item) is str:
            result.append(("str", item))
            counter[0] += 1
        else:
            raise PeriodicContractError("periodic_engine_static_key_invalid")
    counter[0] += 1
    return tuple(result)


def _engine_task_key(value: StructuralValue, counter: list[int]) -> _EngineTupleKey:
    """Fast-path exact key for Engine task keys (periodic 5-tuple or opaque 2-tuple)."""
    if _is_exact_tuple(value):
        n = len(value)
        if n == _OPAQUE_KEY_ARITY and type(value[0]) is str and type(value[1]) is str:
            counter[0] += _OPAQUE_KEY_ARITY + 1
            return (("str", value[0]), ("str", value[1]))
        if (
            n == _PERIODIC_KEY_ARITY
            and type(value[0]) is str
            and type(value[1]) is int
            and type(value[2]) is int
            and type(value[3]) is int
            and type(value[4]) is str
        ):
            v1, v2, v3 = value[1], value[2], value[3]
            counter[0] += _PERIODIC_KEY_ARITY + 1
            return (
                ("str", value[0]),
                _SMALL_INT_NODES[v1] if 0 <= v1 < _SMALL_INT_LIMIT else ("int", v1),
                _SMALL_INT_NODES[v2] if 0 <= v2 < _SMALL_INT_LIMIT else ("int", v2),
                _SMALL_INT_NODES[v3] if 0 <= v3 < _SMALL_INT_LIMIT else ("int", v3),
                ("str", value[4]),
            )
    return _engine_tuple_key(value, counter)


def _engine_placement_key(value: StructuralValue, counter: list[int]) -> _EngineTupleKey:
    """Fast-path exact key for Engine placement ``((resource, (unit, ...)), ...)``."""
    if not _is_exact_tuple(value):
        raise PeriodicContractError("periodic_engine_static_key_invalid")
    if not value:
        counter[0] += 1
        return ()
    result: list[_EngineTupleKey] = []
    for pair in value:
        if (
            _is_exact_tuple(pair)
            and len(pair) == 2
            and type(pair[0]) is str
            and _is_exact_tuple(units := pair[1])
        ):
            if not units:
                result.append((("str", pair[0]), ()))
                counter[0] += _OPAQUE_KEY_ARITY + 1
                continue
            if _all_exact_ints(units):
                result.append((_str_node(pair[0]), ("ints", units)))
                counter[0] += len(units) + _OPAQUE_KEY_ARITY + 1
                continue
        return _engine_tuple_key(value, counter)
    counter[0] += 1
    return tuple(result)


def _static_task_fields(
    task: StructuralValue,
) -> tuple[StructuralValue, int, StructuralValue, StructuralValue, bool, StructuralValue]:
    if not _is_exact_tuple(task) or len(task) != _STATIC_TASK_FIELDS:
        raise PeriodicContractError("periodic_engine_static_task_invalid")
    key, priority, caps, placement, coupled, owner = task
    if type(priority) is not int or type(coupled) is not bool:
        raise PeriodicContractError("periodic_engine_static_task_invalid")
    return key, priority, caps, placement, coupled, owner


def _engine_static_key(static: StructuralValue, counter: list[int]) -> EngineStaticKey:
    """Build the reusable exact lookup key for the restricted Engine static part.

    It validates the known schema directly and tags every scalar with its real
    builtin type, so equal-looking ``bool``/``int``/``float`` values can never
    share a key.  A hit therefore needs no canonical-tree rebuild: the cached
    fixed tree is returned as-is.
    """
    if not _is_exact_tuple(static):
        raise PeriodicContractError("periodic_engine_static_shape_invalid")
    result = []
    for task in static:
        key, priority, caps, placement, coupled, owner = _static_task_fields(task)
        result.append((
            _engine_task_key(key, counter),
            priority,
            () if (_is_exact_tuple(caps) and not caps) else _engine_caps_key(caps, counter),
            _engine_placement_key(placement, counter),
            coupled,
            _engine_scalar_key(owner, counter, path="owner"),
        ))
        counter[0] += _STATIC_TASK_NODE_OVERHEAD
    return tuple(result)


def split_engine_state(state: StructuralTuple) -> tuple[StructuralTuple, EngineDynamicInput] | None:
    """Split the current Engine structural 5-tuple into static/dynamic parts.

    The known form is the T04 adapter's tile-index-independent state:
    ``(tasks, runs, allocations, pools, releases)`` with each task
    ``(key, remaining, waiting, release, start, priority, caps, placement,
    coupled, owner)``.  The static fields are interned; only remaining/waiting/
    release/start plus the small runs/allocations/pools/releases part is
    validated on every frame.  A shape outside this contract returns ``None``.
    The interner validates static fields before hashing the canonical key.
    """
    if type(state) is not tuple or len(state) != _ENGINE_STATE_FIELDS:
        return None
    tasks, runs, allocations, pools, releases = state
    if not (
        _is_exact_tuple(tasks)
        and _is_exact_tuple(runs)
        and _is_exact_tuple(allocations)
        and _is_exact_tuple(pools)
        and _is_exact_tuple(releases)
    ):
        return None
    static_parts = []
    dynamic_parts = []
    for task in tasks:
        if not _is_exact_tuple(task) or len(task) != 10:
            return None
        (key, remaining, waiting, release, start, priority, caps, placement, coupled, owner) = task
        static_parts.append((key, priority, caps, placement, coupled, owner))
        dynamic_parts.append((remaining, waiting, release, start))
    static = tuple(static_parts)
    dynamic = (tuple(dynamic_parts), runs, allocations, pools, releases)
    return static, dynamic
