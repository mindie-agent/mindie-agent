# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Honest failure continuation escape routes, 5-category internal telemetry, and lazy hygiene.

[Invariants]
- ContinuationRoute.allow_blind_resubmit is ALWAYS False whenever resources_released is not True,
  submission_state == "uncertain", or unreleased_leases is non-empty.
- Never imports diagnostics/profiler/sim/check/mcp; emits internal bug telemetry strictly through
  Layer-1 core.observability.emit_event inversion.
- Lazy hygiene never touches active cache/config/lock files and bounds work to <=64 entries.
[Timeouts & Locks] Zero blocking I/O or network calls; O(1) projection and bounded local cleanup.
[Side-Effect Policy] project_continuation is pure; lazy_cleanup_stale_files deletes only expired
temporary artifacts under $MINDIE_DATA_HOME/state.
"""

from __future__ import annotations

import os
import shlex
import time
from pathlib import Path
from typing import Literal

from mindie_agent.coord.api import (
    DEFAULT_HOST_STATE_DIR,
    ContinuationRoute,
    SubmissionState,
)
from mindie_agent.core.api import emit_event, generate_op_id, resolve_data_home
from mindie_agent.core.observability import record_degraded
from mindie_agent.remote.api import TargetSpec
from mindie_agent.remote.ssh_pool import render_shell_ssh_cmd

__all__ = (
    "CoordTelemetryKind",
    "build_native_ssh_cmd",
    "lazy_cleanup_stale_files",
    "project_continuation",
    "record_coord_event",
)

ContinuationAction = Literal[
    "retry_safe", "inspect_remote", "reclaim_or_wait", "manual_ssh_escape", "fix_config"
]

CoordTelemetryKind = Literal[
    "parser_anomaly",
    "host_queue_protocol_error",
    "rollback_incomplete",
    "probe_hbm_fallback_failure",
    "state_dir_permission_error",
]

_CONFIG_ERROR_CODES: frozenset[str] = frozenset(
    {
        "MACHINES_JSON_CORRUPT",
        "MACHINES_SCHEMA_INVALID",
        "MACHINE_NOT_FOUND",
        "MACHINE_ALIAS_INVALID",
        "protocol_version_unsupported",
        "schema_version_mismatch",
        "host_state_dir_sticky_protected_regular",
        "reserved_env_override",
        "invalid_request",
    }
)

_CONTENTION_ERROR_CODES: frozenset[str] = frozenset(
    {
        "orphaned_busy",
        "lease_busy",
        "compile_budget_insufficient",
        "queue_timeout",
        "epoch_mismatch",
        "fence_mismatch",
        "reclaim_confirmation_required",
    }
)

_CLEANUP_MAX_ENTRIES = 64
_DEFAULT_STALE_TMP_AGE_S = 86400.0


def build_native_ssh_cmd(
    host: str,
    *,
    port: int = 22,
    user: str = "root",
    remote_cmd: str = "npu-smi info",
    container_name: str | None = None,
) -> str:
    """Build a directly runnable native SSH escape command with shell-safe quoting."""
    target = TargetSpec(host=host.strip() or "<host>", port=port, user=user.strip() or "root")
    return render_shell_ssh_cmd(
        target, remote_cmd.strip() or "npu-smi info", container_name=container_name or None,
    )


def project_continuation(
    *,
    error_code: str | None,
    submission_state: SubmissionState,
    resources_released: bool | None,
    host: str,
    port: int = 22,
    user: str = "root",
    lease_id: str | None = None,
    job_id: str | None = None,
    container_name: str | None = None,
    unreleased_leases: tuple[str, ...] = (),
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    remediation: str | None = None,
) -> ContinuationRoute:
    """Project an honest ContinuationRoute preserving resource-release & resubmission invariants."""
    effective_released: bool | None = (
        None if submission_state == "uncertain" else resources_released
    )
    has_unreleased = bool(unreleased_leases) or (effective_released is not True)

    if submission_state == "uncertain":
        inspect_cmd = (
            f"npu-smi info; ls -la {shlex.quote(host_state_dir)}/queue.sqlite3 2>/dev/null"
        )
        action: ContinuationAction = "inspect_remote"
        allow_resubmit = False
        default_remediation = (
            "Remote submission outcome is uncertain; inspect remote HostQueue state and "
            "reconcile any active lease or job before retrying."
        )
        remote_cmd = inspect_cmd
    elif error_code in _CONFIG_ERROR_CODES:
        action = "fix_config"
        allow_resubmit = False
        remote_cmd = f"ls -ld {shlex.quote(host_state_dir)}"
        default_remediation = (
            f"Resolve configuration/protocol precondition ({error_code}) before re-running."
        )
    elif error_code in _CONTENTION_ERROR_CODES or has_unreleased:
        if error_code in _CONTENTION_ERROR_CODES:
            action = "reclaim_or_wait"
            remote_cmd = "npu-smi info; ss -ltnH"
            default_remediation = (
                "Target resources are busy or held by an existing lease; wait for release, "
                "inspect with `mindie-agent lease status`, or explicitly reclaim."
            )
        else:
            action = "inspect_remote" if (lease_id or unreleased_leases) else "manual_ssh_escape"
            remote_cmd = "npu-smi info; ss -ltnH"
            default_remediation = (
                "One or more remote leases could not be confirmed released; inspect and "
                "reconcile remote state before resubmitting."
            )
        allow_resubmit = False
    elif effective_released is True and submission_state in ("not_sent", "confirmed"):
        action = "retry_safe"
        allow_resubmit = True
        remote_cmd = "npu-smi info"
        default_remediation = (
            "All remote reservations are confirmed released (or never sent); retrying is safe."
        )
    else:
        action = "manual_ssh_escape"
        allow_resubmit = False
        remote_cmd = "npu-smi info"
        default_remediation = (
            "Use the native SSH escape command to inspect the target host directly."
        )

    # Hard invariant guard: never allow blind resubmit when release is unconfirmed.
    if effective_released is not True or submission_state == "uncertain" or unreleased_leases:
        allow_resubmit = False

    escape_cmd = build_native_ssh_cmd(
        host,
        port=port,
        user=user,
        remote_cmd=remote_cmd,
        container_name=container_name,
    )
    return ContinuationRoute(
        action=action,
        allow_blind_resubmit=allow_resubmit,
        lease_id=lease_id,
        job_id=job_id,
        resources_released=effective_released,
        submission_state=submission_state,
        native_escape_cmd=escape_cmd,
        remediation=remediation or default_remediation,
        unreleased_leases=tuple(unreleased_leases),
    )


def record_coord_event(
    kind: CoordTelemetryKind,
    *,
    op_id: str | None = None,
    host_alias: str = "",
    error_code: str = "",
    detail: str = "",
) -> str:
    """Emit one of the 5 coord internal bug telemetry events via core.observability inversion."""
    resolved_op_id = op_id or generate_op_id()
    fields: list[tuple[str, str]] = [("category", kind)]
    if host_alias:
        fields.append(("host_alias", host_alias))
    if error_code:
        fields.append(("error_code", error_code))
    if detail:
        fields.append(("detail", detail[:512]))
    emit_event(f"coord.{kind}", resolved_op_id, tuple(fields))
    return resolved_op_id


def lazy_cleanup_stale_files(
    *,
    state_dir: Path | None = None,
    max_age_s: float = _DEFAULT_STALE_TMP_AGE_S,
    now: float | None = None,
) -> int:
    """Best-effort bounded sweep of stale temporary files under $MINDIE_DATA_HOME/state."""
    target_dir = state_dir if state_dir is not None else (resolve_data_home() / "state")
    if not target_dir.is_dir():
        return 0
    cutoff = (time.time() if now is None else now) - max(0.0, max_age_s)
    removed = 0
    scanned = 0
    try:
        with os.scandir(target_dir) as entries:
            for entry in entries:
                if scanned >= _CLEANUP_MAX_ENTRIES:
                    break
                scanned += 1
                if not (entry.name.endswith(".tmp") and entry.name.startswith(".")):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except TimeoutError:
                    raise
                except OSError as exc:
                    record_degraded("continuation_stat_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                    continue
                if st.st_mtime < cutoff:
                    try:
                        Path(entry.path).unlink(missing_ok=True)
                        removed += 1
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        record_degraded("continuation_unlink_failed", f"{entry.name}: errno={exc.errno}")
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("continuation_scan_failed", f"errno={exc.errno}")
    return removed
