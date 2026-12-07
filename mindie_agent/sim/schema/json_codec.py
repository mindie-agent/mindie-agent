# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable JSON snapshots and hash-consed wire values."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from math import copysign, isfinite
from typing import TypeAlias, TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .json_wire import JsonNull, project_json
from .json_wire import JsonObject as JsonObject
from .json_wire import JsonValue as JsonValue
from .json_wire import json_payload as json_payload

FrozenJsonValue: TypeAlias = (
    "JsonNull | bool | int | float | str | tuple[FrozenJsonValue, ...] | FrozenJsonMapping"
)
FrozenJsonObject: TypeAlias = Mapping[str, FrozenJsonValue]


class FrozenJsonMapping(Mapping[str, FrozenJsonValue]):
    """Picklable immutable JSON mapping safe under spawn multiprocessing."""

    __slots__ = ("_data",)

    def __init__(
        self, items: FrozenJsonObject | Sequence[tuple[str, FrozenJsonValue]] = (), /,
    ) -> None:
        self._data = dict(items)

    def __getitem__(self, key: str) -> FrozenJsonValue:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenJsonMapping({self._data!r})"

    def __reduce__(self) -> tuple[type[FrozenJsonMapping], tuple[tuple[tuple[str, FrozenJsonValue], ...]]]:
        return FrozenJsonMapping, (tuple(self._data.items()),)


def freeze_json_pairs(value: JsonValue) -> FrozenJsonValue:
    """Snapshot legacy records encoded as sorted pairs so they remain hashable."""
    if isinstance(value, dict):
        return tuple((key, freeze_json_pairs(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(map(freeze_json_pairs, value))
    return value


def freeze_json(value: JsonValue | FrozenJsonValue, /) -> FrozenJsonValue:
    """Snapshot a wire value without sharing mutable containers."""
    if type(value) is dict:
        return FrozenJsonMapping({str(key): freeze_json(item) for key, item in value.items()})
    if type(value) is list or type(value) is tuple:
        return tuple(map(freeze_json, value))
    if type(value) is str or type(value) is int or type(value) is bool or value is JsonNull.NULL:
        return value
    return _freeze_json(project_json(value))


def _freeze_json(value: JsonValue) -> FrozenJsonValue:
    if isinstance(value, dict):
        return FrozenJsonMapping({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze_json, value))
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"non_finite_json_float:{value!r}")
    return value


# Scalar kinds stay distinct even when Python equality conflates them.
InternToken: TypeAlias = tuple[str, JsonNull | bool | int | float | str]
InternKey: TypeAlias = tuple[InternToken, ...] | tuple[tuple[str, InternToken], ...]
JsonIntern: TypeAlias = dict[InternKey, FrozenJsonValue]
JsonIdentityMemo: TypeAlias = dict[int, tuple[JsonValue, FrozenJsonValue]]


def _intern_token(value: FrozenJsonValue) -> InternToken:
    if isinstance(value, (FrozenJsonMapping, tuple)):
        return ("container", id(value))
    if isinstance(value, float):
        return ("negative_float" if copysign(1.0, value) < 0 else "float", value)
    return (type(value).__name__, value)


def _freeze_interned(value: JsonValue, intern: JsonIntern, memo: JsonIdentityMemo) -> FrozenJsonValue:
    if not isinstance(value, (dict, list)):
        return _freeze_json(value)
    identity = id(value)
    cached = memo.get(identity)
    if cached is not None and cached[0] is value:
        return cached[1]
    candidate: FrozenJsonValue
    key: InternKey
    if isinstance(value, dict):
        entries = tuple((name, _freeze_interned(item, intern, memo)) for name, item in value.items())
        key = (("mapping", ("kind", "mapping")), *((name, _intern_token(item)) for name, item in entries))
        result = intern.get(key)
        if result is None:
            candidate = FrozenJsonMapping(entries)
            result = intern.setdefault(key, candidate)
    else:
        items = tuple(_freeze_interned(item, intern, memo) for item in value)
        key = (("kind", "array"), *map(_intern_token, items))
        result = intern.setdefault(key, items)
    memo[identity] = (value, result)
    return result


def freeze_json_dedup(
    value: JsonValue, /, *, intern: JsonIntern | tuple[()] = (), id_memo: JsonIdentityMemo | tuple[()] = (),
) -> FrozenJsonValue:
    """Snapshot a wire tree and share structurally identical subtrees."""
    return _freeze_interned(
        value, intern if isinstance(intern, dict) else {}, id_memo if isinstance(id_memo, dict) else {},
    )


_Field = TypeVar("_Field")


def declared_field(entries: Sequence[tuple[str, _Field]], name: str) -> Slot[_Field]:
    """Look up a declaration with the same last-wins order as the wire record."""
    for key, value in reversed(entries):
        if key == name:
            return Slot.of(value)
    return EMPTY_SLOT
