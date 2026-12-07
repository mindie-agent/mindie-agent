# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 outcome states, submission states, exit codes, monotonic deadlines, and core errors.

[Role] Pure leaf primitives with zero internal core imports.
[Invariants]
- OutcomeState is strictly tri-state (succeeded/failed/unknown); never introduces local self-locking states.
- Deadline uses time.monotonic() and enforces outer_timeout >= sum(inner_budgets) + cleanup_grace.
- All exceptions carry structured error_code, remediation, reportable, and ExitCode.
"""

from __future__ import annotations

import builtins
import math
import time
from collections import deque
from collections.abc import Collection, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import cast

try:
    from enum import StrEnum
except ImportError:

    class StrEnum(str, Enum):  # type: ignore[no-redef]  # noqa: UP042
        """Python 3.8-3.10 compatibility shim for enum.StrEnum (used in remote zipapps)."""

        def __str__(self) -> str:
            value: object = self.value
            return str(value)

__all__ = (
    "Deadline",
    "DrvFSUnsupportedError",
    "EffectState",
    "ExitCode",
    "LockContentionError",
    "MindieCoreError",
    "OutcomeState",
    "PreconditionError",
    "StateCorruptError",
    "SubmissionState",
    "TimeoutBudgetError",
    "iter_causal_chain",
    "normalize_exit_code",
)


class OutcomeState(StrEnum):
    """Tri-state terminal outcome classification (no local self-locking states)."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class EffectState(StrEnum):
    """Side-effect causality state distinguishing preflight, completed, failed, and unknown writes."""

    NOT_APPLIED = "not_applied"
    COMPLETED = "completed"
    FAILED = "failed"
    UNKNOWN = "unknown"


class SubmissionState(StrEnum):
    """External side-effect boundary state supporting reconciliation before retry."""

    NOT_SENT = "not_sent"
    IN_FLIGHT = "in_flight"
    COMMITTED = "committed"
    UNCERTAIN = "uncertain"


class ExitCode(IntEnum):
    """Unified CLI exit codes across all MindIE-Agent subsystems."""

    OK = 0
    RUNTIME_ERROR = 1
    USAGE_ERROR = 2
    DOMAIN_GATE_3 = 3
    DOMAIN_GATE_4 = 4
    PRECONDITION_DENIED = 10
    UNCERTAIN = 11
    LOCK_DEFERRED = 11
    CANCELLED = 130


def normalize_exit_code(
    code: int | ExitCode | None, *, allowed: Collection[int] = frozenset(ExitCode),
) -> int:
    """Map an omitted code to success and unsupported codes to runtime failure."""
    value = 0 if code is None else int(code)
    return value if value in allowed else int(ExitCode.RUNTIME_ERROR)


def iter_causal_chain(error: BaseException) -> Iterator[BaseException]:
    """Visit causes and contexts breadth first, once per exception identity."""
    base_exception_group: type[BaseExceptionGroup[BaseException]] | tuple[()] = ()
    with suppress(AttributeError):  # BaseExceptionGroup is unavailable in older remote runtimes.
        base_exception_group = cast("type[BaseExceptionGroup[BaseException]]", builtins.BaseExceptionGroup)
    pending = deque([error])
    seen = {id(error)}
    while pending:
        current = pending.popleft()
        yield current
        related: tuple[BaseException | None, ...] = (current.__cause__, current.__context__)
        if base_exception_group and isinstance(current, base_exception_group):
            related += current.exceptions
        for underlying in related:
            if underlying is not None and id(underlying) not in seen:
                seen.add(id(underlying))
                pending.append(underlying)


class MindieCoreError(Exception):
    """Base class for structured, expected core errors."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        remediation: str = "",
        reportable: bool = True,
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
        effect_state: EffectState | None = None,
        retryable: bool = False,
        native_escape_hint: str | None = None,
        reconcile_command: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.remediation = remediation
        self.reportable = reportable
        self.exit_code = exit_code
        self.effect_state = effect_state
        self.retryable = retryable
        self.native_escape_hint = native_escape_hint
        self.reconcile_command = reconcile_command


class DrvFSUnsupportedError(MindieCoreError):
    """Raised when writable runtime or SQLite WAL is attempted on WSL2 DrvFS (9p/drvfs)."""

    def __init__(self, path: Path, mount_fs: str) -> None:
        resolved = Path(path)
        super().__init__(
            f"Refusing writable runtime/SQLite WAL on WSL2 DrvFS ({mount_fs}): {resolved}",
            error_code="DRVFS_UNSUPPORTED",
            remediation=(
                "Move MINDIE_DATA_HOME / target path to native Linux filesystem "
                "(e.g. ~/.local/share/mindie-agent) instead of /mnt/<drive>."
            ),
            reportable=False,
            exit_code=ExitCode.PRECONDITION_DENIED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.path = resolved
        self.mount_fs = mount_fs


class LockContentionError(MindieCoreError):
    """Raised on non-blocking or timed-out lock contention; always reportable=False."""

    def __init__(
        self,
        lock_path: Path,
        message: str = "Lock busy",
        *,
        holder_pid: int | None = None,
    ) -> None:
        resolved = Path(lock_path)
        suffix = f" (holder_pid={holder_pid})" if holder_pid is not None else ""
        super().__init__(
            f"{message}: {resolved}{suffix}",
            error_code="LOCK_DEFERRED",
            remediation="Another mindie-agent operation holds this lock; retry once it completes.",
            reportable=False,
            exit_code=ExitCode.LOCK_DEFERRED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=True,
        )
        self.lock_path = resolved
        self.holder_pid = holder_pid


class PreconditionError(MindieCoreError):
    """Raised when an environment or input precondition fails (reportable=False)."""

    def __init__(self, error_code: str, message: str, remediation: str) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=ExitCode.PRECONDITION_DENIED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )


class StateCorruptError(MindieCoreError):
    """Raised on corrupt persistent state JSON; Loud Fail without overwriting disk state."""

    def __init__(
        self,
        path: Path | str,
        original_error: str,
        *,
        remediation: str | None = None,
    ) -> None:
        resolved = Path(path)
        super().__init__(
            f"Persistent state file is corrupt ({resolved}): {original_error}",
            error_code="STATE_CORRUPT",
            remediation=(
                remediation
                or f"Inspect, back up, or repair corrupt state file without blind overwrite: {resolved}"
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.path = resolved
        self.original_error = original_error


class TimeoutBudgetError(MindieCoreError):
    """Raised when timeout budget arithmetic violates outer >= sum(inner) + cleanup_grace."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            error_code="TIMEOUT_BUDGET_INVALID",
            remediation="Ensure outer_timeout >= sum(inner_budgets) + cleanup_grace (grace >= 5s).",
            reportable=True,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )


@dataclass(frozen=True, slots=True)
class Deadline:
    """Monotonic deadline enforcing timeout budget arithmetic."""

    deadline_monotonic: float
    cleanup_grace_s: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadline_monotonic):
            raise TimeoutBudgetError(f"deadline_monotonic must be finite, got {self.deadline_monotonic!r}")
        if not math.isfinite(self.cleanup_grace_s) or self.cleanup_grace_s < 0.0:
            raise TimeoutBudgetError(
                f"cleanup_grace_s must be finite and >= 0, got {self.cleanup_grace_s!r}"
            )

    @classmethod
    def from_timeout(cls, timeout_s: float, *, cleanup_grace_s: float = 5.0) -> Deadline:
        """Create a monotonic deadline timeout_s seconds from now."""
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise TimeoutBudgetError(f"timeout_s must be finite and >= 0, got {timeout_s!r}")
        if not math.isfinite(cleanup_grace_s) or cleanup_grace_s < 0.0:
            raise TimeoutBudgetError(
                f"cleanup_grace_s must be finite and >= 0, got {cleanup_grace_s!r}"
            )
        return cls(
            deadline_monotonic=time.monotonic() + timeout_s,
            cleanup_grace_s=cleanup_grace_s,
        )

    def remaining_s(self, *, now: float | None = None) -> float:
        """Return remaining seconds clamped to >= 0.0."""
        current = time.monotonic() if now is None else now
        return max(0.0, self.deadline_monotonic - current)

    @classmethod
    def from_monotonic(cls, value: Deadline | float) -> Deadline:
        """Coerce an absolute deadline without reserving cleanup time."""
        if isinstance(value, cls):
            return value
        timestamp = float(cast(float, value))
        if not math.isfinite(timestamp):
            raise ValueError(f"deadline_monotonic must be finite, got {value!r}")
        return cls(timestamp, cleanup_grace_s=0.0)

    def tighter(self, other: Deadline) -> Deadline:
        """Choose the earlier absolute deadline, preferring the override on a tie."""
        return other if other.deadline_monotonic <= self.deadline_monotonic else self

    def is_expired(self, *, now: float | None = None) -> bool:
        """Return True when the deadline has elapsed."""
        current = time.monotonic() if now is None else now
        return current >= self.deadline_monotonic

    def sub_deadline(self, inner_timeout_s: float, *, cleanup_grace_s: float = 5.0) -> Deadline:
        """Derive a child deadline preserving cleanup_grace_s within remaining outer budget."""
        if not math.isfinite(inner_timeout_s) or inner_timeout_s <= 0.0:
            raise TimeoutBudgetError(
                f"inner_timeout_s must be finite and > 0, got {inner_timeout_s!r}"
            )
        if not math.isfinite(cleanup_grace_s) or cleanup_grace_s < 0.0:
            raise TimeoutBudgetError(
                f"cleanup_grace_s must be finite and >= 0, got {cleanup_grace_s!r}"
            )
        now = time.monotonic()
        reserve_s = max(self.cleanup_grace_s, cleanup_grace_s)
        max_child_deadline = self.deadline_monotonic - reserve_s
        if max_child_deadline <= now:
            outer_rem = max(0.0, self.deadline_monotonic - now)
            raise TimeoutBudgetError(
                f"Insufficient outer remaining budget ({outer_rem:.3f}s) to reserve "
                f"cleanup_grace_s={reserve_s:.3f}s for child deadline"
            )
        child_deadline = min(now + inner_timeout_s, max_child_deadline)
        return Deadline(deadline_monotonic=child_deadline, cleanup_grace_s=cleanup_grace_s)

    @staticmethod
    def assert_budget_invariant(
        outer_timeout_s: float,
        inner_budgets_s: Sequence[float],
        *,
        cleanup_grace_s: float = 5.0,
    ) -> None:
        """Enforce outer_timeout_s >= sum(inner_budgets_s) + cleanup_grace_s and grace >= 5.0."""
        if not math.isfinite(outer_timeout_s) or outer_timeout_s <= 0.0:
            raise TimeoutBudgetError(
                f"outer_timeout_s must be finite and > 0, got {outer_timeout_s!r}"
            )
        if not math.isfinite(cleanup_grace_s) or cleanup_grace_s < 5.0:
            raise TimeoutBudgetError(
                f"cleanup_grace_s must be finite and >= 5.0s, got {cleanup_grace_s!r}"
            )
        total_inner = 0.0
        for budget in inner_budgets_s:
            if not math.isfinite(budget) or budget < 0.0:
                raise TimeoutBudgetError(
                    f"inner budget must be finite and >= 0, got {budget!r}"
                )
            total_inner += budget
        required = total_inner + cleanup_grace_s
        if outer_timeout_s < required:
            raise TimeoutBudgetError(
                f"Timeout budget violation: outer_timeout_s={outer_timeout_s:.3f}s < "
                f"sum(inner_budgets_s)={total_inner:.3f}s + cleanup_grace_s={cleanup_grace_s:.3f}s "
                f"(required >= {required:.3f}s)"
            )
