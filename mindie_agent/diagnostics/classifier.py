# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic P1.8 fault classifier (8 never-reportable categories, 32-node BFS, zero str(exc)).

[Role] Classifies exceptions strictly from exception types, allowlisted structured attributes,
and OS errno without ever reading str(exc), repr(exc), or exc.args text.
[Invariants]
- Strictly forbidden from calling str(exc), repr(exc), format(exc), or inspecting exc.args.
- Bounded BFS inspects at most 32 nodes across __cause__, __context__ (when not suppressed),
  and BaseExceptionGroup.exceptions, setting chain_truncated=True on overflow.
- Always distinguishes TimeoutError before OSError (TimeoutError is connectivity, never
  treated as a generic OSError with errno/diagnostic_path).
- diagnostic_path only accepts explicit allowlisted logical labels matching ^[a-z][a-z0-9_.-]{0,63}$.
[Timeouts & Locks] Pure in-memory classification; zero locks, zero I/O.
[Side-Effect Policy] Zero side effects.
"""

from __future__ import annotations

import asyncio
import errno as errno_mod
import http.client
import re
import socket
import ssl
from itertools import islice

from mindie_agent.core.outcome import DrvFSUnsupportedError, iter_causal_chain
from mindie_agent.diagnostics.api import FaultCategory, FaultClassification

__all__ = (
    "MAX_BFS_NODES",
    "NEVER_REPORTABLE_CATEGORIES",
    "is_reportable_category",
    "public_os_attributes",
    "update_failure_policy",
)

MAX_BFS_NODES = 32

_NEVER_REPORTABLE: frozenset[str] = frozenset(
    {
        "caller",
        "cancelled",
        "business",
        "connectivity",
        "credentials",
        "permission",
        "disabled",
        "prerequisite",
    }
)
NEVER_REPORTABLE_CATEGORIES: frozenset[str] = _NEVER_REPORTABLE

_VALID_CATEGORIES: frozenset[str] = _NEVER_REPORTABLE | frozenset({"internal", "contract"})
_DIAGNOSTIC_PATH_TAG_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_REASON_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

_PREREQ_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno_mod, "ENOSPC", None),
        getattr(errno_mod, "EROFS", None),
        getattr(errno_mod, "EMFILE", None),
        getattr(errno_mod, "ENFILE", None),
        getattr(errno_mod, "EDQUOT", None),
    )
    if isinstance(code, int)
)
_PERM_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno_mod, "EACCES", None),
        getattr(errno_mod, "EPERM", None),
    )
    if isinstance(code, int)
)
_PREREQ_CODES: dict[str, str] = {
    "busy": "resource_busy",
    "deferred": "operation_deferred",
    "prerequisite": "prerequisite_unmet",
    "drvfs_unsupported": "drvfs_unsupported",
    "queue_full": "outbox_queue_full",
    "outbox_corrupted": "outbox_corrupted",
    "DRVFS_UNSUPPORTED": "drvfs_unsupported",
    "LOCK_DEFERRED": "lock_deferred",
}
_OWNED_REQUIRED_MODULES: frozenset[str] = frozenset({"mindie_agent", "yaml", "packaging"})
_INT32_MIN = -(2**31)
_INT32_MAX = (2**31) - 1


def is_reportable_category(category: str) -> bool:
    """Return True iff category is an internal/contract reportable category."""
    return category not in _NEVER_REPORTABLE and category in ("internal", "contract")


def _safe_int32(val: object) -> int | None:
    if type(val) is int and _INT32_MIN <= val <= _INT32_MAX:
        return val
    return None


def _safe_reason(val: object, default: str) -> str:
    if isinstance(val, str):
        norm = val.strip().lower().replace("-", "_")
        if _REASON_CODE_RE.fullmatch(norm):
            return norm
    return default


def public_os_attributes(exc: BaseException) -> tuple[int | None, str | None]:
    """Extract safe int32 errno and allowlisted logical diagnostic_path (never for TimeoutError)."""
    if isinstance(exc, TimeoutError):
        return None, None
    if not isinstance(exc, OSError):
        return None, None

    err = _safe_int32(getattr(exc, "errno", None))
    raw_tag = getattr(exc, "diagnostic_path", None)
    diag_path = (
        raw_tag
        if isinstance(raw_tag, str) and _DIAGNOSTIC_PATH_TAG_RE.fullmatch(raw_tag) is not None
        else None
    )
    return err, diag_path


def _classify_single_node(
    exc: BaseException,
) -> tuple[int, FaultCategory, str, bool, int | None, str | None]:
    """Return (priority, category, reason_code, reportable, errno, diagnostic_path) for one node."""
    cls_name = type(exc).__name__
    raw_cat = getattr(exc, "category", None)
    cat_str = raw_cat if isinstance(raw_cat, str) and raw_cat in _VALID_CATEGORIES else None
    raw_code = getattr(exc, "code", None)
    if not isinstance(raw_code, str):
        raw_code = getattr(exc, "error_code", None)
    raw_reason = getattr(exc, "reason_code", None)

    # Always check TimeoutError BEFORE OSError!
    os_errno: int | None = None
    diag_path: str | None = None
    if not isinstance(exc, TimeoutError) and isinstance(exc, OSError):
        os_errno, diag_path = public_os_attributes(exc)

    # Priority 1: Cancelled
    if (
        isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
        or cat_str == "cancelled"
        or cls_name in ("CancelledError", "TaskCancelledError")
    ):
        return (1, "cancelled", "operation_cancelled", False, None, None)

    # Priority 2: Credentials / TLS cert verification
    if (
        isinstance(exc, ssl.SSLCertVerificationError)
        or "CertVerification" in cls_name
        or "CertificateError" in cls_name
        or cat_str == "credentials"
    ):
        reason = _safe_reason(raw_reason, "tls_certificate_verification_failed")
        return (2, "credentials", reason, False, os_errno, diag_path)

    # Priority 3: Connectivity / Timeout / Transport (explicitly before generic OSError)
    if (
        isinstance(
            exc,
            (
                TimeoutError,
                ssl.SSLError,
                socket.gaierror,
                ConnectionError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
            ),
        )
        or "DNS" in cls_name
        or "Resolver" in cls_name
        or cat_str == "connectivity"
    ):
        reason = _safe_reason(raw_reason, "network_or_transport_failure")
        return (3, "connectivity", reason, False, os_errno, diag_path)

    # Priority 4: Permission
    if (
        isinstance(exc, PermissionError)
        or (os_errno is not None and os_errno in _PERM_ERRNOS)
        or cat_str == "permission"
    ):
        reason = _safe_reason(raw_reason, "filesystem_or_os_permission_denied")
        return (4, "permission", reason, False, os_errno, diag_path)

    # Priority 5: Prerequisite / DrvFS / disk/FD exhaustion / lock busy
    if isinstance(exc, DrvFSUnsupportedError):
        return (5, "prerequisite", "drvfs_unsupported", False, os_errno, diag_path)
    if isinstance(raw_code, str) and raw_code in _PREREQ_CODES:
        return (5, "prerequisite", _PREREQ_CODES[raw_code], False, os_errno, diag_path)
    if os_errno is not None and os_errno in _PREREQ_ERRNOS:
        reason = _errno_prereq_reason(os_errno)
        return (5, "prerequisite", reason, False, os_errno, diag_path)
    if cat_str == "prerequisite":
        reason = _safe_reason(raw_reason or raw_code, "prerequisite_unmet")
        return (5, "prerequisite", reason, False, os_errno, diag_path)

    # Priority 6: Remaining _NEVER_REPORTABLE categories & user target / explicit non-reportable
    if getattr(exc, "_mindie_user_target_error", False) is True:
        return (6, "caller", "user_target_failure", False, os_errno, diag_path)
    if cat_str is not None and cat_str in _NEVER_REPORTABLE:
        typed_cat: FaultCategory = cat_str  # type: ignore[assignment]
        reason = _safe_reason(raw_reason or raw_code, f"{cat_str}_error")
        return (6, typed_cat, reason, False, os_errno, diag_path)
    if getattr(exc, "reportable", None) is False:
        reason = _safe_reason(raw_reason or raw_code, "non_reportable_precondition")
        return (6, "prerequisite", reason, False, os_errno, diag_path)

    # Priority 7: Owned / core runtime dependency ImportError
    if isinstance(exc, ImportError):
        mod_name = getattr(exc, "name", None)
        if isinstance(mod_name, str) and mod_name:
            top_pkg = mod_name.split(".", 1)[0]
            if top_pkg in _OWNED_REQUIRED_MODULES:
                return (7, "internal", "runtime_dependency_missing", True, None, None)

    # Priority 8: Explicit contract violation
    if cat_str == "contract":
        reason = _safe_reason(raw_reason or raw_code, "contract_violation")
        return (8, "contract", reason, True, os_errno, diag_path)

    # Priority 9: Default internal failure
    reason = _safe_reason(raw_reason, "update_internal_failure")
    return (9, "internal", reason, True, os_errno, diag_path)


def _errno_prereq_reason(err: int) -> str:
    mapping = {
        getattr(errno_mod, "ENOSPC", -1): "disk_space_exhausted",
        getattr(errno_mod, "EROFS", -2): "filesystem_read_only",
        getattr(errno_mod, "EMFILE", -3): "process_fd_limit_reached",
        getattr(errno_mod, "ENFILE", -4): "system_fd_limit_reached",
        getattr(errno_mod, "EDQUOT", -5): "disk_quota_exceeded",
    }
    return mapping.get(err, "os_prerequisite_failure")


def update_failure_policy(exc: BaseException) -> FaultClassification:
    """Deterministically classify exc via <=32-node BFS without ever reading str(exc)."""
    chain = iter_causal_chain(exc)
    nodes = list(islice(chain, MAX_BFS_NODES))
    truncated = next(chain, None) is not None

    best_prio = 100
    best_cat: FaultCategory = "internal"
    best_reason = "update_internal_failure"
    best_reportable = True
    best_errno: int | None = None
    best_diag_path: str | None = None

    for node in nodes:
        prio, cat, reason, reportable, err, diag_path = _classify_single_node(node)
        if prio < best_prio:
            best_prio = prio
            best_cat = cat
            best_reason = reason
            best_reportable = reportable
            best_errno = err
            best_diag_path = diag_path
        else:
            if best_errno is None and err is not None:
                best_errno = err
            if best_diag_path is None and diag_path is not None:
                best_diag_path = diag_path

    if best_cat in _NEVER_REPORTABLE:
        best_reportable = False

    return FaultClassification(
        category=best_cat,
        reason_code=best_reason,
        reportable=best_reportable,
        errno=best_errno,
        diagnostic_path=best_diag_path,
        nodes_inspected=len(nodes),
        chain_truncated=truncated,
    )
