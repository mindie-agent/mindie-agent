# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bound temporary memo tables to a synchronous operation and its nested calls."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from typing import Generic, ParamSpec, Protocol, TypeVar, cast

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")

_Result_co = TypeVar("_Result_co", covariant=True)


class _Cached(Protocol[_Params, _Result_co]):
    def __call__(self, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result_co: ...
    def cache_clear(self) -> None: ...


class _CacheDecorator(Protocol):
    def __call__(self, fn: Callable[_Params, _Result], /) -> _Cached[_Params, _Result]: ...


class _CacheFactory(Protocol):
    def __call__(self, maxsize: int) -> _CacheDecorator: ...


# Preserve the decorated signature, which the stdlib cache stub erases.
_bounded_lru_cache: _CacheFactory = lru_cache


_tables: ContextVar[dict[object, object] | None] = ContextVar("operation_memos", default=None)


@dataclass(frozen=True, slots=True, eq=False)
class IdentityKey(Generic[_Value]):
    """Retain an immutable input and compare it by identity instead of by value."""

    value: _Value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IdentityKey) and self.value is other.value


class ScopedMemo(Generic[_Key, _Value]):
    """A typed key for a memo table. Only the active operation owns its entries."""

    __slots__ = ()

    def table(self) -> dict[_Key, _Value]:
        tables = _tables.get()
        if tables is None:
            return {}
        return cast(dict[_Key, _Value], tables.setdefault(self, {}))


def memoized_operation(fn: Callable[_Params, _Result]) -> Callable[_Params, _Result]:
    @wraps(fn)
    def run(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        if _tables.get() is not None:
            return fn(*args, **kwargs)
        token = _tables.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _tables.reset(token)

    return run


def clear_operation_memos() -> None:
    if (tables := _tables.get()) is not None:
        tables.clear()
