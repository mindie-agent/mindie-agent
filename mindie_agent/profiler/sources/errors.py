# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical exception hierarchy for ``mindie_profiler``.

[Role]
  Provide the zero-dependency profiler exception hierarchy so low-level
  value validation, snapshot, SQL, and event modules share exact exception
  types without import cycles.

[Invariants]
  * Pure Python stdlib leaf module with zero internal package imports.
  * Preserves the exact inheritance tree: ``ProfilerError(RuntimeError)``,
    ``ProfilerSchemaError``, ``ProfilerQueryError``, ``ProfilerUsageError``,
    and ``ProfilerLockTimeoutError(ProfilerQueryError)``.

[Timeouts & Locks]
  Import-time class definitions only; no I/O, locks, or timeouts.

[Side-Effect Policy]
  Strictly pure in-memory definitions.
"""

from __future__ import annotations


class ProfilerError(RuntimeError):
    """Base class for explicit, user-actionable profiler failures."""


class ProfilerSchemaError(ProfilerError):
    """The source schema is unknown or lacks required verified columns."""


class ProfilerQueryError(ProfilerError):
    """A bounded read failed, timed out, or exceeded its row budget."""


class ProfilerUsageError(ProfilerError):
    """The request cannot be honoured without inventing step/rank context."""


class ProfilerLockTimeoutError(ProfilerQueryError):
    """A bounded cross-process or thread lock timed out or could not be acquired."""


__all__ = [
    "ProfilerError",
    "ProfilerLockTimeoutError",
    "ProfilerQueryError",
    "ProfilerSchemaError",
    "ProfilerUsageError",
]
