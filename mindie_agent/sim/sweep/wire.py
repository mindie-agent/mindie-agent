# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decode optional fields of sweep input and checkpoint records at the wire boundary.

[Role] Keep normalized sweep records out of the prediction graph.
[Invariants] Absence, explicit null and zero have distinct representations.
[Timeouts & Locks] Field decoding is synchronous and lock-free.
[Side-Effect Policy] Input records are read-only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    decode_slot,
    wire_integer,
    wire_mapping,
    wire_number_field,
)

_T = TypeVar("_T")


def _flag(value: JsonValue, field: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(f"boolean_required:{field}")
    return value


def _text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"string_required:{field}")
    return value


@dataclass(frozen=True, slots=True)
class SweepFields:
    """Schema codecs for normalized topology declarations and result rows."""

    data: JsonObject
    path: str

    def declared(self, key: str) -> Slot[JsonValue]:
        return Slot.of(self.data[key]) if key in self.data else EMPTY_SLOT

    def optional(self, key: str, decode: Callable[[JsonValue, str], _T]) -> Slot[_T]:
        return decode_slot(self.declared(key).value_or(JsonNull.NULL), decode, f"{self.path}.{key}")

    def flag(self, key: str, default: bool = False) -> bool:
        return self.optional(key, _flag).value_or(default)

    def integer(self, key: str, default: int = 0) -> int:
        return self.optional(key, wire_integer).value_or(default)

    def number(self, key: str, default: float = 0.0) -> float:
        return wire_number_field(self.data, key).value_or(default)

    def text(self, key: str, default: str = "") -> str:
        return self.optional(key, _text).value_or(default)

    def section(self, key: str) -> JsonObject:
        return self.optional(key, wire_mapping).value_or({})
