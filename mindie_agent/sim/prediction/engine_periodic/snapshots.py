# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validation and exact comparison of periodic snapshots.

[Role] Validate structural values and freeze them for periodic evidence.
[Invariants] Structural equality compares concrete types and exact values.
  The floating-point tolerance applies only to measured quantities.
[Timeouts & Locks] Validation depth is bounded. No locks or I/O.
[Side-Effect Policy] Owns frozen values and adjusts only caller-provided counters.
"""
from __future__ import annotations

import math
import struct
import sys
from collections.abc import Hashable, Iterable, Mapping, Sequence, Set
from inspect import isabstract, isclass
from typing import Literal, Protocol, TypeAlias, TypeGuard, TypeVar

from mindie_agent.core.memo_scope import _bounded_lru_cache


class _StructuralMapping(Protocol):
    def items(self) -> Iterable[tuple[Hashable, StructuralValue]]: ...


# Hashable covers the Engine adapter's tuple elements and interval keys.
# Validation below still rejects opaque values and enforces exact container types.
StructuralValue: TypeAlias = Hashable | Sequence["StructuralValue"] | _StructuralMapping | Set["StructuralValue"] | None
StructuralTuple: TypeAlias = tuple[StructuralValue, ...]
Scalar: TypeAlias = bool | int | float | str | bytes | None
IntNode: TypeAlias = tuple[Literal["int"], int]
ScalarNode: TypeAlias = (
    tuple[Literal["none"]]
    | tuple[Literal["bool"], bool]
    | IntNode
    | tuple[Literal["float"], float]
    | tuple[Literal["str"], str]
    | tuple[Literal["bytes"], bytes]
)
TupleNode: TypeAlias = tuple[Literal["tuple"], tuple["FrozenNode", ...]]
FrozenNode: TypeAlias = (
    ScalarNode
    | TupleNode
    | tuple[Literal["list", "set", "frozenset"], tuple["FrozenNode", ...]]
    | tuple[Literal["dict"], tuple[tuple["FrozenNode", "FrozenNode"], ...]]
    | tuple[Literal["mapping"], type[_StructuralMapping], tuple[tuple["FrozenNode", "FrozenNode"], ...]]
)

_T = TypeVar("_T")


def _is_exact_tuple(value: _T) -> TypeGuard[StructuralTuple]:
    return type(value) is tuple


def _is_sequence(value: _T) -> TypeGuard[tuple[StructuralValue, ...] | list[StructuralValue]]:
    return isinstance(value, (tuple, list))


def _is_exact_list(value: _T) -> TypeGuard[list[StructuralValue]]:
    return type(value) is list


def _is_exact_set(value: _T) -> TypeGuard[Set[StructuralValue]]:
    return type(value) is set


def _is_exact_frozenset(value: _T) -> TypeGuard[frozenset[StructuralValue]]:
    return type(value) is frozenset


def _is_class(value: _T) -> bool:
    return isclass(value)


def _is_mapping_class(value: _T) -> TypeGuard[type[_StructuralMapping]]:
    return isclass(value) and issubclass(value, Mapping)


def _is_mapping(value: _T) -> TypeGuard[Mapping[Hashable, StructuralValue]]:
    return isinstance(value, Mapping)


def _is_set(value: _T) -> TypeGuard[Set[StructuralValue]]:
    return isinstance(value, (set, frozenset))


def _all_exact_ints(value: StructuralTuple) -> TypeGuard[tuple[int, ...]]:
    return all(type(item) is int for item in value)


class PeriodicContractError(ValueError):
    """The caller supplied an unsafe or incomplete periodic contract."""


# Only floating measurement rounding may be tolerated.  Structural values never
# use this tolerance; they go through ``structural_equal`` below.
_ULP_SLOP = 0
_MAX_CLOCK_REL_TOL = 1e-9
_MAX_STATE_DEPTH = 64
# A canonical tree adds a tagged tuple around every input container, so its
# depth is bounded by roughly twice the validated input depth.
_MAX_CANONICAL_DEPTH = 2 * _MAX_STATE_DEPTH + 8
_TEMPLATE_REPR_LIMIT = 256
_MAPPING_ENTRY_OVERHEAD = 64
_TUPLE_BASE_SIZE = sys.getsizeof(())
_TUPLE_PTR_SIZE = sys.getsizeof((None,)) - _TUPLE_BASE_SIZE
_NONE_NODE: tuple[Literal["none"]] = ("none",)
_TRUE_NODE: tuple[Literal["bool"], bool] = ("bool", True)
_FALSE_NODE: tuple[Literal["bool"], bool] = ("bool", False)
_ZERO_FLOAT_NODE: tuple[Literal["float"], float] = ("float", 0.0)
_EMPTY_TUPLE_NODE: TupleNode = ("tuple", ())
_SMALL_INT_LIMIT = 256
_SMALL_INT_NODES: tuple[IntNode, ...] = tuple(("int", i) for i in range(_SMALL_INT_LIMIT))
_INT_TUPLE_CACHE_LIMIT = 512
_INT_TUPLE_MAX_LEN = 64
_PAIR_TUPLE_SIZE = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * 2


@_bounded_lru_cache(maxsize=_INT_TUPLE_CACHE_LIMIT)
def _freeze_int_tuple(value: tuple[int, ...]) -> tuple[Literal["tuple"], tuple[IntNode, ...]]:
    """Cache canonical tagged form for small all-exact-int tuples (e.g. placements)."""
    return (
        "tuple",
        tuple(
            _SMALL_INT_NODES[item] if 0 <= item < _SMALL_INT_LIMIT else ("int", item)
            for item in value
        ),
    )


def _is_int(value: _T) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(name: str, value: StructuralValue, *, minimum: int = 0) -> int:
    if not _is_int(value) or value < minimum:
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    return value


def _require_float(
    name: str,
    value: StructuralValue,
    *,
    positive: bool = False,
    allow_infinite: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    number = float(value)
    if math.isnan(number) or (math.isinf(number) and not allow_infinite):
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    if positive and number <= 0:
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    return number


def _require_run_id(value: Hashable, *, name: str = "run_id") -> int | str:
    # The frozen interface uses ``complete.sequence`` as the run id.  Keeping
    # this to concrete scalar keys avoids an accidental opaque/unhashable id.
    if not isinstance(value, (int, str)) or isinstance(value, bool):
        raise PeriodicContractError(f"periodic_{name}_invalid:{value!r}")
    return value


def _check_structural(
    value: StructuralValue,
    *,
    path: str = "normalized_state",
    depth: int = 0,
    counter: list[int] | None = None,
) -> None:
    """Reject opaque state so identity cannot silently degrade to a digest."""
    if counter is not None:
        counter[0] += 1
    if depth > _MAX_STATE_DEPTH:
        raise PeriodicContractError(f"periodic_state_too_deep:{path}")
    if value is None or isinstance(value, (bool, str, bytes)):
        return
    if _is_int(value):
        return
    if isinstance(value, float):
        if math.isnan(value):
            raise PeriodicContractError(f"periodic_state_nan:{path}")
        return
    if _is_sequence(value):
        for index, item in enumerate(value):
            _check_structural(item, path=f"{path}[{index}]", depth=depth + 1, counter=counter)
        return
    if _is_mapping(value):
        for key, item in value.items():
            _check_structural(key, path=f"{path}.key", depth=depth + 1, counter=counter)
            _check_structural(item, path=f"{path}[{key!r}]", depth=depth + 1, counter=counter)
        return
    if _is_set(value):
        for item in value:
            _check_structural(item, path=f"{path}{{item}}", depth=depth + 1, counter=counter)
        return
    raise PeriodicContractError(f"periodic_state_opaque:{path}:{type(value).__name__}")


def _clock_rel_tol(
    clock_scale: float, span: float, *, slop: int = _ULP_SLOP,
) -> float:
    """Dimensionless Wilkinson relative tolerance from clock-scale ULP jitter."""
    if (
        clock_scale <= 0.0
        or span <= 0.0
        or not (math.isfinite(clock_scale) and math.isfinite(span))
    ):
        return 0.0
    return min(_MAX_CLOCK_REL_TOL, (slop * math.ulp(clock_scale)) / span)


def _numeric_close(
    first: float,
    second: float,
    *,
    clock_scale: float = 0.0,
    rel_tol: float = 0.0,
    slop: int = _ULP_SLOP,
) -> bool:
    """Equality for measured floats, allowing only a few representation ulps."""
    if first == second:
        return struct.pack("<d", first) == struct.pack("<d", second)
    if slop == 0 and rel_tol == 0.0:
        return False
    if not (math.isfinite(first) and math.isfinite(second)):
        return False
    val_scale = max(abs(first), abs(second))
    tol = slop * math.ulp(max(val_scale, abs(clock_scale)))
    if rel_tol > 0.0:
        tol = max(tol, rel_tol * val_scale)
    return abs(first - second) <= tol


def _structural_equal(first: StructuralValue, second: StructuralValue) -> bool:
    """Exact typed structural equality.

    Python ``==`` is deliberately not used as a shortcut: ``True``, ``1`` and
    ``1.0`` are distinct typed values, and the same mutable container may be
    observed at two different times.  Containers are compared recursively by
    exact type/content; sets and mappings are matched without relying on
    Python hash/equality merging.
    """
    if type(first) is not type(second):
        return False
    kind = type(first)
    if first is None:
        return True
    if kind is bool or kind is int or kind is str or kind is bytes:
        return first == second
    if type(first) is float and type(second) is float:
        if math.isnan(first) or math.isnan(second):
            return False
        return struct.pack("<d", first) == struct.pack("<d", second)
    if _is_class(first):
        return first is second
    if (_is_exact_tuple(first) or _is_exact_list(first)) and _is_sequence(second):
        return len(first) == len(second) and all(
            _structural_equal(left, right)
            for left, right in zip(first, second, strict=True))
    if _is_mapping(first) and _is_mapping(second):
        if len(first) != len(second):
            return False
        unmatched = list(second.items())
        for key, value in first.items():
            for index, (other_key, other_value) in enumerate(unmatched):
                if (_structural_equal(key, other_key)
                        and _structural_equal(value, other_value)):
                    del unmatched[index]
                    break
            else:
                return False
        return True
    if _is_set(first) and _is_set(second):
        if len(first) != len(second):
            return False
        unmatched_items = list(second)
        for item in first:
            for index, other in enumerate(unmatched_items):
                if _structural_equal(item, other):
                    del unmatched_items[index]
                    break
            else:
                return False
        return True
    return False


def structural_equal(first: StructuralValue, second: StructuralValue) -> bool:
    """Public, exact structural comparison used by the detector and tests."""
    _check_structural(first)
    _check_structural(second)
    return _structural_equal(first, second)


def _first_difference(first: StructuralValue, second: StructuralValue, path: str = "state") -> str | None:
    """Return the first unequal structural component for adapter diagnostics."""
    if first is second:
        return None
    if _is_mapping(first) or _is_mapping(second):
        if not (_is_mapping(first) and _is_mapping(second)):
            return f"{path}:mapping_type"
        if first.keys() != second.keys():
            left_keys = sorted(map(repr, first.keys() - second.keys()))
            right_keys = sorted(map(repr, second.keys() - first.keys()))
            return f"{path}.keys:left_only={left_keys[:4]}:right_only={right_keys[:4]}"
        for key in first:
            found = _first_difference(first[key], second[key], f"{path}[{key!r}]")
            if found is not None:
                return found
        return None
    if _is_set(first) or _is_set(second):
        if not (_is_set(first) and _is_set(second)):
            return f"{path}:set_type"
        if first != second:
            return f"{path}:set_value"
        return None
    if type(first) is not type(second):
        return f"{path}:type:{type(first).__name__}!={type(second).__name__}"
    if _is_sequence(first) and _is_sequence(second):
        if len(first) != len(second):
            return f"{path}.length:{len(first)}!={len(second)}"
        for index, (left, right) in enumerate(zip(first, second, strict=True)):
            found = _first_difference(left, right, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if first != second:
        return f"{path}:{first!r}!={second!r}"
    return None


def structural_difference(first: StructuralValue, second: StructuralValue) -> str | None:
    """Public first-difference diagnostic; values are already validated."""
    _check_structural(first)
    _check_structural(second)
    return _first_difference(first, second)



def _measure_retained(value: StructuralValue, *, seen: set[int] | None = None) -> int:
    """Approximate bytes owned by a validated value graph.

    Shared sub-objects inside one observation are counted once.  The result is
    a retention lower bound used for cache admission, not an RSS measurement.
    """
    if seen is None:
        seen = set()
    ident = id(value)
    if ident in seen:
        return 0
    seen.add(ident)
    if _is_exact_tuple(value):
        size = _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(value)
        for item in value:
            size += _measure_retained(item, seen=seen)
        return size
    try:
        size = sys.getsizeof(value)
    except TypeError:  # pragma: no cover - builtin state only
        size = 0
    if _is_exact_list(value) or _is_exact_set(value) or _is_exact_frozenset(value):
        for item in value:
            size += _measure_retained(item, seen=seen)
    elif _is_mapping(value):
        # ``MappingProxyType`` only reports its own small wrapper size, so the
        # payload/table share is charged per entry here.  Keys and values are
        # measured once per shared identity.
        size += _MAPPING_ENTRY_OVERHEAD * len(value)
        for key, item in value.items():
            size += _measure_retained(key, seen=seen)
            size += _measure_retained(item, seen=seen)
    return size


def _check_canonical_snapshot(
    value: StructuralValue, *, path: str = "template", depth: int = 0,
) -> None:
    """Reject anything that is not an internally tagged immutable type tree.

    ``from_validated`` is a public factory for an already validated snapshot.
    Rechecking its tags/container identities here keeps an external caller from
    bypassing the interner's type-exact boundary by supplying a raw builtin tree
    in the snapshot slot.
    """
    if depth > _MAX_CANONICAL_DEPTH:
        raise PeriodicContractError(f"periodic_snapshot_too_deep:{path}")
    if not _is_exact_tuple(value) or not value:
        raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
    tag = value[0]
    if type(tag) is not str:
        raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
    if tag == "none":
        if len(value) != 1:
            raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
        return
    if tag in {"bool", "int", "float", "str", "bytes"}:
        if len(value) != 2:
            raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
        payload = value[1]
        expected = {
            "bool": bool,
            "int": int,
            "float": float,
            "str": str,
            "bytes": bytes,
        }[tag]
        if type(payload) is not expected:
            raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
        if type(payload) is float and math.isnan(payload):
            raise PeriodicContractError(f"periodic_snapshot_nan:{path}")
        return
    if tag in {"tuple", "list"}:
        if len(value) != 2 or not _is_exact_tuple(items := value[1]):
            raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
        for index, item in enumerate(items):
            _check_canonical_snapshot(
                item, path=f"{path}[{index}]", depth=depth + 1)
        return
    if tag == "dict" or tag == "mapping":
        if tag == "dict":
            if len(value) != 2 or not _is_exact_tuple(items := value[1]):
                raise PeriodicContractError(
                    f"periodic_template_snapshot_invalid:{path}")
        else:
            # The real emitted class is retained for exact type identity.  Its
            # metaclass may legitimately be ``ABCMeta`` (e.g. UserDict), so the
            # check is "class object and a concrete Mapping subclass", never
            # ``type(cls) is type``.  A forged tag cannot smuggle in ``dict``
            # or an unrelated/abstract class.
            cls = value[1] if len(value) == 3 else None
            if (
                len(value) != 3
                or not _is_mapping_class(cls)
                or cls is dict
                or isabstract(cls)
                or not _is_exact_tuple(items := value[2])
            ):
                raise PeriodicContractError(
                    f"periodic_template_snapshot_invalid:{path}")
        for index, pair in enumerate(items):
            if not _is_exact_tuple(pair) or len(pair) != 2:
                raise PeriodicContractError(
                    f"periodic_template_snapshot_invalid:{path}[{index}]")
            _check_canonical_snapshot(
                pair[0], path=f"{path}[{index}].key", depth=depth + 1)
            _check_canonical_snapshot(
                pair[1], path=f"{path}[{index}].value", depth=depth + 1)
        return
    if tag in {"set", "frozenset"}:
        if len(value) != 2 or not _is_exact_tuple(items := value[1]):
            raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")
        for index, item in enumerate(items):
            _check_canonical_snapshot(
                item, path=f"{path}{{item}}[{index}]", depth=depth + 1)
        return
    raise PeriodicContractError(f"periodic_template_snapshot_invalid:{path}")


def _snapshot_pair_key(pair: tuple[FrozenNode, FrozenNode]) -> str:
    return repr(pair[0])


def _freeze_snapshot(
    value: StructuralValue, *, path: str = "snapshot", depth: int = 0,
    counter: list[int] | None = None, sizes: list[int] | None = None,
) -> FrozenNode:
    """Deep-freeze a validated value into an immutable typed canonical form.

    Every container carries an explicit type tag; bool/int/float are separate
    tags.  The returned tree contains only tuples and immutable scalars, so a
    later caller mutation cannot rewrite history and canonical ``==`` cannot
    merge Python-equal but differently typed values.

    ``sizes`` optionally accumulates the real ``sys.getsizeof`` total of the
    produced tree.  The tree is being built anyway, so charging each new node
    there costs one C call per node and lets a historical frame report its
    retained bytes without a second recursive pass over the same nodes.
    """
    if depth > _MAX_STATE_DEPTH:
        raise PeriodicContractError(f"periodic_snapshot_too_deep:{path}")
    if counter is not None:
        counter[0] += 1
    kind = type(value)
    result: FrozenNode
    if value is None:
        result = _NONE_NODE
    elif type(value) is bool:
        result = _TRUE_NODE if value else _FALSE_NODE
    elif type(value) is int:
        result = _SMALL_INT_NODES[value] if 0 <= value < _SMALL_INT_LIMIT else ("int", value)
    elif type(value) is float:
        if math.isnan(value):
            raise PeriodicContractError(f"periodic_snapshot_nan:{path}")
        result = _ZERO_FLOAT_NODE if (value == 0.0 and not math.copysign(1.0, value) < 0.0) else ("float", value)
    elif type(value) is str:
        result = ("str", value)
    elif type(value) is bytes:
        result = ("bytes", value)
    elif _is_exact_tuple(value):
        if not value:
            result = _EMPTY_TUPLE_NODE
        elif len(value) <= _INT_TUPLE_MAX_LEN and type(value[0]) is int:
            if _all_exact_ints(value):
                result = _freeze_int_tuple(value)
                if counter is not None:
                    counter[0] += len(value)
                if sizes is not None:
                    sizes[0] += _PAIR_TUPLE_SIZE * (len(value) + 1)
                return result
            result = ("tuple", tuple(
                _freeze_snapshot(item, path=f"{path}[{index}]", depth=depth + 1,
                                 counter=counter, sizes=sizes)
                for index, item in enumerate(value)))
        else:
            result = ("tuple", tuple(
                _freeze_snapshot(item, path=f"{path}[{index}]", depth=depth + 1,
                                 counter=counter, sizes=sizes)
                for index, item in enumerate(value)))
    elif _is_exact_list(value):
        result = ("list", tuple(
            _freeze_snapshot(item, path=f"{path}[{index}]", depth=depth + 1,
                             counter=counter, sizes=sizes)
            for index, item in enumerate(value)))
    elif _is_mapping(value):
        items = [
            (_freeze_snapshot(key, path=f"{path}.key", depth=depth + 1,
                              counter=counter, sizes=sizes),
             _freeze_snapshot(item, path=f"{path}[{key!r}]", depth=depth + 1,
                              counter=counter, sizes=sizes))
            for key, item in value.items()
        ]
        items.sort(key=_snapshot_pair_key)
        # Preserve the concrete mapping class in the canonical key.
        result = ("dict", tuple(items)) if kind is dict else ("mapping", type(value), tuple(items))
    elif _is_exact_set(value):
        result = ("set", tuple(sorted(
            (_freeze_snapshot(item, path=f"{path}{{item}}", depth=depth + 1,
                              counter=counter, sizes=sizes)
             for item in value),
            key=repr)))
    elif _is_exact_frozenset(value):
        result = ("frozenset", tuple(sorted(
            (_freeze_snapshot(item, path=f"{path}{{item}}", depth=depth + 1,
                              counter=counter, sizes=sizes)
             for item in value),
            key=repr)))
    else:
        raise PeriodicContractError(
            f"periodic_snapshot_opaque:{path}:{kind.__name__}")
    if sizes is not None:
        sizes[0] += _TUPLE_BASE_SIZE + _TUPLE_PTR_SIZE * len(result)
    return result
