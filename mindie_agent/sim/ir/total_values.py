# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Total values for evidence, discovery, and optional domain contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Generic, Literal, Never, TypeAlias, TypeVar

_T_co = TypeVar("_T_co", covariant=True)
_K = TypeVar("_K")
# Bind fallback types through the receiver while keeping these containers covariant.
T = TypeVar("T")
Status = Literal["present", "unobserved", "not_applicable"]


@dataclass(frozen=True, slots=True)
class Metric(Generic[_T_co]):
    status: Status
    samples: tuple[_T_co, ...]

    def __post_init__(self) -> None:
        if self.status not in ("present", "unobserved", "not_applicable"):
            raise ValueError("metric_status_invalid")
        if len(self.samples) != int(self.status == "present"):
            raise ValueError("metric_cardinality_invalid")

    @property
    def value(self) -> _T_co:
        if self.status != "present":
            raise ValueError(f"metric_value_unavailable:{self.status}")
        return self.samples[0]

    @staticmethod
    def present(value: T) -> Metric[T]:
        return Metric("present", (value,))

    @classmethod
    def unobserved(cls) -> Metric[_T_co]:
        return cls("unobserved", ())

    @classmethod
    def not_applicable(cls) -> Metric[_T_co]:
        return cls("not_applicable", ())


ScalarMetric: TypeAlias = Metric[float]
IntMetric: TypeAlias = Metric[int]
TextMetric: TypeAlias = Metric[str]


def scalar_present(value: float, *, nonnegative: bool = True) -> ScalarMetric:
    if isinstance(value, bool) or not isfinite(value) or (nonnegative and value < 0):
        raise ValueError("scalar_metric_value_invalid")
    return Metric.present(float(value))


def int_present(value: int, *, nonnegative: bool = True) -> IntMetric:
    if type(value) is not int or (nonnegative and value < 0):
        raise ValueError("int_metric_value_invalid")
    return Metric.present(value)


def text_present(value: str) -> TextMetric:
    return Metric.present(value)


@dataclass(frozen=True, slots=True)
class LookupResult(Generic[_T_co]):
    matches: tuple[_T_co, ...] = ()

    def __post_init__(self) -> None:
        if len(self.matches) > 1:
            raise ValueError("non_unique_lookup")

    @property
    def found(self) -> bool:
        return bool(self.matches)

    @property
    def value(self) -> _T_co:
        if not self.found:
            raise KeyError("lookup_miss")
        return self.matches[0]

    def value_or(self: LookupResult[T], default: T) -> T:
        return self.matches[0] if self.matches else default

    @staticmethod
    def find(index: Mapping[_K, T], key: _K) -> LookupResult[T]:
        """Look up an optional member of an already decoded index, retaining absence."""
        if key in index:
            return LookupResult.hit(index[key])
        return _LOOKUP_MISS

    @staticmethod
    def hit(value: T) -> LookupResult[T]:
        return LookupResult((value,))

    @classmethod
    def miss(cls) -> LookupResult[_T_co]:
        if cls is LookupResult:
            return _LOOKUP_MISS
        return cls()


_LOOKUP_MISS: LookupResult[Never] = LookupResult()


@dataclass(frozen=True, slots=True)
class Slot(Generic[_T_co]):
    entries: tuple[_T_co, ...] = ()

    def __post_init__(self) -> None:
        if len(self.entries) > 1:
            raise ValueError("multiple_slot_entries")
        if self.entries and self.entries[0] is None:
            raise ValueError("slot_none_entry")

    @property
    def present(self) -> bool:
        return bool(self.entries)

    @property
    def value(self) -> _T_co:
        entries = self.entries
        if not entries:
            raise ValueError("slot_empty")
        return entries[0]

    def value_or(self: Slot[T], default: T) -> T:
        return self.entries[0] if self.entries else default

    def text_or(self: Slot[str], default: str = "") -> str:
        return self.entries[0] if self.entries else default

    def map(self, transform: Callable[[_T_co], T]) -> Slot[T]:
        return Slot.of(transform(self.value)) if self.present else EMPTY_SLOT

    @staticmethod
    def of(value: T) -> Slot[T]:
        return Slot((value,))

    @classmethod
    def empty(cls) -> Slot[_T_co]:
        if cls is Slot:
            return EMPTY_SLOT
        return cls()


EMPTY_SLOT: Slot[Never] = Slot()


class NullToken(Enum):
    NULL = "json_null_token"


JsonNull = NullToken
JsonValue: TypeAlias = JsonNull | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


def metric_v1_value(metric: Metric[JsonValue]) -> JsonValue:
    """Project evidence onto the original nullable JSON field."""
    return metric.value if metric.status == "present" else JsonNull.NULL
