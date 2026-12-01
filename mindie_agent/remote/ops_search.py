# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Fast remote search primitives (`remote_glob` & `remote_grep`) with sensitive filtering.

[Invariants]
- Zero direct subprocess.* calls and zero raw os.kill(pid, 0).
- `remote_glob` delegates to in-process `rpc_worker` `glob` with real-time directory-scoped
  `.gitignore` pruning, escaping-symlink rejection, and O(limit + offset) bounded heap.
- `remote_grep` delegates to `rpc_worker` `grep` for ripgrep JSON results and coverage diagnostics.
- Default sensitive credential exclusions (`.env`, `*.pem`, `*.key`, `id_rsa*`, `id_ed25519*`,
  `.aws/**`, `.gcp/**`, `credentials.json`, `.netrc`) enforced whenever `include_sensitive=False`.

[Timeouts & Locks]
- RPC calls bounded by explicit monotonic Deadline; supports cascading CancellationToken.

[Side-Effect Policy]
- Strictly read-only remote inspection.
"""

from __future__ import annotations

import fnmatch
import posixpath
from typing import Any

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    DegradedReason,
    EffectState,
    ExitCode,
    OutcomeState,
    SubmissionState,
    ToolResult,
    start_span,
)
from mindie_agent.remote.api import (
    RemoteError,
    RemoteGlobRequest,
    RemoteGrepRequest,
)
from mindie_agent.remote.ops_files import (
    ensure_rpc_pool,
    result_from_remote_error,
    result_from_rpc_failure,
)
from mindie_agent.remote.ssh_pool import RpcConnectionPool
from mindie_agent.remote.target import (
    endpoint_key_for_target,
    resolve_target,
    validate_remote_path,
)

__all__ = (
    "DEFAULT_SENSITIVE_PATTERNS",
    "is_sensitive_rel_path",
    "remote_glob",
    "remote_grep",
)

DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    ".aws",
    ".aws/**",
    ".gcp",
    ".gcp/**",
    "credentials.json",
    ".netrc",
)


def is_sensitive_rel_path(rel_path: str) -> bool:
    """Return True if a POSIX relative path matches default credential/key exclusion rules."""
    norm = rel_path.lstrip("/")
    parts = norm.split("/")
    if ".aws" in parts or ".gcp" in parts:
        return True
    name = posixpath.basename(norm)
    for pat in DEFAULT_SENSITIVE_PATTERNS:
        if pat.endswith("/**"):
            if pat[:-3] in parts:
                return True
        elif fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(norm, pat):
            return True
    return False


def remote_glob(
    req: RemoteGlobRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Fast in-process remote glob with real-time `.gitignore` pruning & sensitive exclusion."""
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    with start_span("remote.glob") as span:
        op_id = span.op_id
        if not req.pattern or not req.pattern.strip():
            return ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                submission=SubmissionState.NOT_SENT,
                is_error=True,
                exit_code=ExitCode.USAGE_ERROR,
                error_code="glob_empty_pattern",
                message="glob pattern must be non-empty",
                reportable=False,
                effect_state=EffectState.NOT_APPLIED,
            )
        try:
            spec = resolve_target(req.target)
            raw_path = req.path or spec.cwd or spec.root or "/"
            norm_path = validate_remote_path(raw_path, root=spec.root, cwd=spec.cwd)
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "glob",
                {
                    "pattern": req.pattern,
                    "path": norm_path,
                    "root": spec.root,
                    "limit": req.limit,
                    "offset": req.offset,
                    "respect_gitignore": req.respect_gitignore,
                    "excludes": list(req.excludes),
                    "extensions": list(req.extensions),
                    "max_depth": req.max_depth,
                    "entry_type": req.entry_type,
                    "hidden": req.hidden,
                    "include_sensitive": req.include_sensitive,
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_glob_failed")

        res = dict(resp.result)
        res["target_key"] = endpoint_key_for_target(spec)
        if res.get("incomplete"):
            return ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                payload=res,
                submission=SubmissionState.COMMITTED,
                is_error=True,
                exit_code=ExitCode.RUNTIME_ERROR,
                error_code="remote_glob_incomplete",
                message="Glob could not cover every requested path",
                reportable=False,
                effect_state=EffectState.FAILED,
            )
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )


def remote_grep(
    req: RemoteGrepRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Search with ripgrep and propagate incomplete remote coverage."""
    budget = deadline if deadline is not None else Deadline.from_timeout(90.0)
    with start_span("remote.grep") as span:
        op_id = span.op_id
        if not req.pattern:
            return ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                submission=SubmissionState.NOT_SENT,
                is_error=True,
                exit_code=ExitCode.USAGE_ERROR,
                error_code="grep_empty_pattern",
                message="grep pattern must be non-empty",
                reportable=False,
                effect_state=EffectState.NOT_APPLIED,
            )
        try:
            spec = resolve_target(req.target)
            raw_path = req.path or spec.cwd or spec.root or "/"
            norm_path = validate_remote_path(raw_path, root=spec.root, cwd=spec.cwd)
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "grep",
                {
                    "pattern": req.pattern,
                    "path": norm_path,
                    "root": spec.root,
                    "glob": req.glob,
                    "includes": list(req.includes),
                    "excludes": list(req.excludes),
                    "respect_gitignore": req.respect_gitignore,
                    "output_mode": str(req.output_mode),
                    "case_insensitive": req.case_insensitive,
                    "fixed_strings": req.fixed_strings,
                    "context_lines": req.context_lines,
                    "context_before": req.context_before,
                    "context_after": req.context_after,
                    "hidden": req.hidden,
                    "include_sensitive": req.include_sensitive,
                    "sort_by_mtime": req.sort_by_mtime,
                    "limit": req.limit,
                    "offset": req.offset,
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_grep_failed")

        res = dict(resp.result)
        res["target_key"] = endpoint_key_for_target(spec)
        if res.get("incomplete"):
            rg_rc = res.get("rg_exit_code")
            stderr_diag = str(res.get("stderr") or "").strip()
            detail = stderr_diag or f"rg exited with code {rg_rc}"
            return ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                payload=res,
                submission=SubmissionState.COMMITTED,
                is_error=True,
                exit_code=ExitCode.RUNTIME_ERROR,
                error_code="remote_grep_incomplete",
                message=f"Remote grep incomplete (rg exit {rg_rc}): {detail}",
                reportable=False,
                effect_state=EffectState.FAILED,
                degraded=True,
                degraded_reasons=(
                    DegradedReason(
                        code="rg_search_incomplete",
                        component="remote.ops_search",
                        fallback_used="partial_results",
                        original_error=detail[:512],
                        impact="Search encountered errors and did not complete cleanly across all paths",
                    ),
                ),
            )
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
