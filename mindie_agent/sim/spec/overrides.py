# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Three-state sentinel overrides for L0 ``SimulationSpec`` declarations.

[Role] Distinguish an omitted field (``UNSET``) from explicit falsy declarations
  such as ``False``, ``0``, ``""``, or ``()`` without verbose wrapper boxes.
[Invariants] ``UNSET`` is a singleton enum value; ``is_unset(False)`` and
  ``is_unset(0)`` are always ``False``.
[Timeouts & Locks] Pure stdlib singleton predicates; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from enum import Enum
from typing import Final, TypeAlias, TypeGuard, TypeVar, Union

_T = TypeVar("_T")


class UnsetType(Enum):
    """Singleton marker type representing an omitted specification field."""

    UNSET = "UNSET"

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Final[UnsetType] = UnsetType.UNSET
Maybe: TypeAlias = Union[_T, UnsetType]  # noqa: UP007


def is_unset(value: _T | UnsetType) -> TypeGuard[UnsetType]:
    """Return ``True`` solely for the ``UNSET`` sentinel (never ``False`` or ``0``)."""
    return value is UNSET


def is_set(value: _T | UnsetType) -> TypeGuard[_T]:
    """Return ``True`` for any explicitly provided value, including ``False`` and ``0``."""
    return value is not UNSET


def resolve_or(value: _T | UnsetType, default: _T) -> _T:
    """Return ``value`` when explicitly set, otherwise ``default``."""
    if value is UNSET:
        return default
    return value


__all__ = [
    "Maybe",
    "UNSET",
    "UnsetType",
    "is_set",
    "is_unset",
    "resolve_or",
]
