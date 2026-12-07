# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit overrides at the simulator input boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T", covariant=True)
U = TypeVar("U")


@dataclass(frozen=True, slots=True)
class Override(Generic[T]):
    entries: tuple[T, ...] = ()

    def __post_init__(self) -> None:
        if len(self.entries) > 1:
            raise ValueError("multiple_override_values")

    @property
    def specified(self) -> bool:
        return bool(self.entries)

    @property
    def value(self) -> T:
        if not self.specified:
            raise ValueError("unspecified_override")
        return self.entries[0]

    def value_or(self, default: U) -> T | U:
        return self.value if self.specified else default

    @staticmethod
    def of(value: U) -> Override[U]:
        return Override((value,))

    @classmethod
    def unspecified(cls) -> Override[T]:
        return cls()
