# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Freeze, intern and project domain values for JSON serialization.

[Role] Own the generic wire projection of mappings and dataclasses.
[Invariants] Honor field wire metadata and reject non-finite floats.
[Timeouts & Locks] In-memory recursion over the supplied value only.
[Side-Effect Policy] Never mutate the supplied value.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from fractions import Fraction
from pathlib import Path
from typing import TypeAlias

JsonValue: TypeAlias = (
    "None | bool | int | float | str | tuple[JsonValue, ...] "
    "| Mapping[str, JsonValue]"
)
JsonObject: TypeAlias = Mapping[str, JsonValue]


class FrozenJsonMapping(Mapping[str, JsonValue]):
    """Picklable immutable JSON object mapping safe under ``spawn`` multiprocessing."""

    __slots__ = ("_data", "_deep_frozen")

    def __init__(
        self,
        items: Mapping[str, JsonValue] | Sequence[tuple[str, JsonValue]] = (),
        /,
        *,
        _deep_frozen: bool = False,
    ) -> None:
        self._data = dict(items)
        self._deep_frozen = bool(_deep_frozen)

    def __getitem__(self, key: str) -> JsonValue:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, FrozenJsonMapping):
            return self._data == other._data
        return super().__eq__(other)

    def __repr__(self) -> str:
        return f"FrozenJsonMapping({self._data!r})"

    def __reduce__(self):
        return (FrozenJsonMapping, (tuple(self._data.items()),))


def _intern_token(value: JsonValue) -> object:
    val_type = type(value)
    if val_type is float:
        return (float, value, math.copysign(1.0, value))
    if value is None or val_type in (bool, int, str):
        return (val_type, value)
    return id(value)


def _freeze_json_interned(
    value: object,
    intern: dict[object, JsonValue],
    id_memo: dict[int, tuple[object, JsonValue]],
) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non_finite_json_float:{value!r}")
        return value
    if isinstance(value, FrozenJsonMapping) and value._deep_frozen:
        return value
    oid = id(value)
    cached = id_memo.get(oid)
    if cached is not None and cached[0] is value:
        return cached[1]
    if isinstance(value, Fraction):
        key: object = ("M", ("numerator", (int, value.numerator)), ("denominator", (int, value.denominator)))
        out = intern.get(key)
        if out is None:
            out = FrozenJsonMapping(
                {"numerator": value.numerator, "denominator": value.denominator},
                _deep_frozen=True,
            )
            intern[key] = out
        id_memo[oid] = (value, out)
        return out
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        raw_items = [
            (f.name, _freeze_json_interned(getattr(value, f.name), intern, id_memo))
            for f in fields(value)
            if f.metadata.get("wire", True)
        ]
        key = ("M", *((k, _intern_token(v)) for k, v in raw_items))
        out = intern.get(key)
        if out is None:
            out = FrozenJsonMapping(raw_items, _deep_frozen=True)
            intern[key] = out
        id_memo[oid] = (value, out)
        return out
    if isinstance(value, Mapping):
        raw_items = [
            (str(k), _freeze_json_interned(item, intern, id_memo))
            for k, item in value.items()
        ]
        key = ("M", *((k, _intern_token(v)) for k, v in raw_items))
        out = intern.get(key)
        if out is None:
            out = FrozenJsonMapping(raw_items, _deep_frozen=True)
            intern[key] = out
        id_memo[oid] = (value, out)
        return out
    if isinstance(value, (tuple, list)):
        items = tuple(_freeze_json_interned(item, intern, id_memo) for item in value)
        key = ("T", *(_intern_token(v) for v in items))
        out = intern.get(key)
        if out is None:
            out = items
            intern[key] = out
        id_memo[oid] = (value, out)
        return out
    if isinstance(value, (set, frozenset)):
        items = tuple(
            _freeze_json_interned(item, intern, id_memo)
            for item in sorted(value, key=repr)
        )
        key = ("T", *(_intern_token(v) for v in items))
        out = intern.get(key)
        if out is None:
            out = items
            intern[key] = out
        id_memo[oid] = (value, out)
        return out
    raise TypeError(f"unsupported_json_value:{type(value).__name__}")


def freeze_json_dedup(
    value: object,
    /,
    *,
    intern: dict[object, JsonValue] | None = None,
    id_memo: dict[int, tuple[object, JsonValue]] | None = None,
) -> JsonValue:
    """Freeze JSON-compatible trees while hash-consing identical immutable subtrees."""
    eff_intern: dict[object, JsonValue] = {} if intern is None else intern
    eff_memo: dict[int, tuple[object, JsonValue]] = {} if id_memo is None else id_memo
    return _freeze_json_interned(value, eff_intern, eff_memo)


def freeze_json(value: object, /) -> JsonValue:
    """Recursively freeze arbitrary JSON-compatible values into immutable types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non_finite_json_float:{value!r}")
        return value
    if isinstance(value, FrozenJsonMapping) and value._deep_frozen:
        return value
    if isinstance(value, Fraction):
        return FrozenJsonMapping(
            {"numerator": value.numerator, "denominator": value.denominator},
            _deep_frozen=True,
        )
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return FrozenJsonMapping(
            {
                f.name: freeze_json(getattr(value, f.name))
                for f in fields(value)
                if f.metadata.get("wire", True)
            },
            _deep_frozen=True,
        )
    if isinstance(value, Mapping):
        return FrozenJsonMapping(
            {str(key): freeze_json(item) for key, item in value.items()},
            _deep_frozen=True,
        )
    if isinstance(value, (tuple, list)):
        return tuple(freeze_json(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(freeze_json(item) for item in sorted(value, key=repr))
    raise TypeError(f"unsupported_json_value:{type(value).__name__}")


def json_payload(value: object, /) -> object:
    """Convert frozen domain dataclasses and immutable proxies into plain JSON objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non_finite_json_float:{value!r}")
        return value
    if isinstance(value, Fraction):
        return {
            "numerator": value.numerator,
            "denominator": value.denominator,
        }
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: json_payload(getattr(value, f.name))
            for f in fields(value)
            if f.metadata.get("wire", True)
        }
    if isinstance(value, Mapping):
        return {str(key): json_payload(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_payload(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_payload(item) for item in sorted(value, key=repr)]
    raise TypeError(f"unsupported_json_payload:{type(value).__name__}")
