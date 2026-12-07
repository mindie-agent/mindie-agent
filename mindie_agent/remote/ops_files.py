# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Unified 4 MiB tiered remote file primitives (`remote_read`, `remote_write`, `remote_edit`, `remote_ls`).

[Invariants]
- Zero direct subprocess.* calls and zero raw os.kill(pid, 0).
- `remote_read` routes <= 4 MiB single-pass hash / image RPC_BIN in 1 RTT and > 4 MiB large
  stream / reverse-seek tail / ArtifactStream cleanly, recording ReadLedgerEntry under Receipt Honesty.
- `remote_write` & `remote_edit` inline prior-read fingerprint (expected_sha256 / expected_stat)
  into the single 64-bucket-locked RPC mutation (2 RTT -> 1 RTT, eliminating TOCTOU).
- Local read-ledger persistence failures never flip a succeeded primary remote operation into
  `is_error=True` (INV-REM-04 Receipt Honesty via `attach_receipt_warning`).

[Timeouts & Locks]
- RPC calls bounded by explicit monotonic Deadline; local read ledger writes use `target.py` locks.

[Side-Effect Policy]
- Mutates remote filesystem only via validated paths inside `rpc_worker` 64-bucket locks and updates
  local lightweight `read_ledger.json` index.
"""

from __future__ import annotations

import base64
import functools
import time
from pathlib import Path
from typing import Any

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    ExitCode,
    InputRepairHint,
    OutcomeState,
    SubmissionState,
    ToolResult,
    attach_receipt_warning,
    start_span,
)
from mindie_agent.core.cli_kit import fold_head_tail_text
from mindie_agent.remote.api import (
    MAX_READ_BYTES_CAP,
    PREVIEW_HEAD_BYTES,
    PREVIEW_TAIL_BYTES,
    AuthError,
    CommandPolicyError,
    PathPolicyError,
    ReadLedgerEntry,
    RemoteEditRequest,
    RemoteError,
    RemoteLsRequest,
    RemoteReadRequest,
    RemoteWriteRequest,
    RpcResponse,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.artifact_stream import remote_read_bytes, validate_direct_read_path
from mindie_agent.remote.media_image import render_image
from mindie_agent.remote.ssh_pool import RpcConnectionPool, get_rpc_pool
from mindie_agent.remote.target import (
    endpoint_key_for_target,
    get_read_entry,
    record_read_entry,
    resolve_target,
    validate_remote_path,
)

__all__ = (
    "build_head_tail_preview",
    "ensure_rpc_pool",
    "fold_repeated_lines",
    "get_rpc_worker_source",
    "get_subreaper_daemon_source",
    "remote_edit",
    "remote_ls",
    "remote_read",
    "remote_write",
    "result_from_remote_error",
    "result_from_rpc_failure",
)


@functools.lru_cache(maxsize=1)
def get_rpc_worker_source() -> str:
    """Lazily read standalone pure-stdlib `rpc_worker.py` payload source (cached once)."""
    return Path(__file__).resolve().with_name("rpc_worker.py").read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1)
def get_subreaper_daemon_source() -> str:
    """Lazily read standalone pure-stdlib `subreaper_daemon.py` payload source (cached once)."""
    return Path(__file__).resolve().with_name("subreaper_daemon.py").read_text(encoding="utf-8")


def ensure_rpc_pool(pool: RpcConnectionPool | None = None) -> RpcConnectionPool:
    """Return supplied pool or global singleton wired with `get_rpc_worker_source`."""
    rpc_pool = pool if pool is not None else get_rpc_pool()
    if getattr(rpc_pool, "_worker_source_provider", None) is None:
        rpc_pool._worker_source_provider = get_rpc_worker_source
    return rpc_pool


def fold_repeated_lines(text: str) -> str:
    """Collapse runs of >2 consecutive identical lines into 2 lines + repetition summary."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run_len = j - i
        if run_len > 2:
            out.append(line)
            out.append(line)
            out.append(f"... (repeated {run_len - 2} more times)\n")
        else:
            out.extend(lines[i:j])
        i = j
    return "".join(out)


def build_head_tail_preview(
    text: str,
    *,
    head_bytes: int = PREVIEW_HEAD_BYTES,
    tail_bytes: int = PREVIEW_TAIL_BYTES,
) -> tuple[str, bool, int]:
    """Return `(preview_text, truncated, omitted_bytes)` using UTF-8-safe head+tail folding."""
    preview, truncated, omitted = fold_head_tail_text(
        text, head_bytes=head_bytes, tail_bytes=tail_bytes,
    )
    return fold_repeated_lines(preview), truncated, omitted


_REMOTE_USAGE_CODES = frozenset({"invalid_target", "target_port_required", "invalid_write_mode", "invalid_edit_request"})


def _remote_failure_payload(
    code: str, exit_code: ExitCode, details: dict[str, Any] | None,
) -> dict[str, Any] | None:
    payload: dict[str, Any] = {"details": details} if details else {}
    if code in _REMOTE_USAGE_CODES:
        # MCP forwards the remote payload in its error details.
        payload["exit_code"] = int(exit_code)
    return payload or None


def _effect_state_for_failure(sub: SubmissionState) -> tuple[EffectState, str | None]:
    if sub is SubmissionState.NOT_SENT:
        return (EffectState.NOT_APPLIED, None)
    if sub is SubmissionState.UNCERTAIN:
        return (
            EffectState.UNKNOWN,
            "Verify remote file/process state via `mindie-agent remote read` or SSH before retrying.",
        )
    return (EffectState.FAILED, None)


def result_from_remote_error(op_id: str, exc: RemoteError) -> ToolResult[dict[str, Any]]:
    hints: tuple[InputRepairHint, ...] = ()
    if exc.input_repair:
        hints = (
            InputRepairHint(
                field=str(exc.input_repair.get("field", "target")),
                problem=str(exc.input_repair.get("problem", exc.message)),
                expected=str(exc.input_repair.get("expected", "")),
                suggestion=str(exc.input_repair.get("suggestion", "")),
                example=exc.input_repair.get("example"),
            ),
        )
    eff_state, reconcile_cmd = _effect_state_for_failure(exc.submission_state)
    if isinstance(exc, UncertainSubmissionError) or exc.submission_state is SubmissionState.UNCERTAIN:
        exit_code = ExitCode.UNCERTAIN
    elif isinstance(exc, (CommandPolicyError, PathPolicyError, AuthError)):
        exit_code = ExitCode.PRECONDITION_DENIED
    elif exc.code in _REMOTE_USAGE_CODES:
        exit_code = ExitCode.USAGE_ERROR
    else:
        exit_code = ExitCode.RUNTIME_ERROR
    return ToolResult(
        outcome=exc.outcome,
        op_id=op_id,
        payload=_remote_failure_payload(exc.code, exit_code, exc.details),
        submission=exc.submission_state,
        is_error=True,
        exit_code=exit_code,
        error_code=exc.code,
        message=exc.message,
        input_repair=hints,
        reportable=exit_code in (ExitCode.RUNTIME_ERROR, ExitCode.UNCERTAIN),
        effect_state=eff_state,
        original_error=exc.message,
        reconcile_command=reconcile_cmd,
        retryable=False,
    )


def result_from_rpc_failure(op_id: str, resp: RpcResponse, default_code: str) -> ToolResult[dict[str, Any]]:
    code = resp.error_code or default_code
    msg = resp.error_message or f"Remote RPC op failed: {code}"
    sub = resp.submission_state
    outcome = OutcomeState.UNKNOWN if sub is SubmissionState.UNCERTAIN else OutcomeState.FAILED
    if sub is SubmissionState.UNCERTAIN:
        exit_code = ExitCode.UNCERTAIN
    elif code in _REMOTE_USAGE_CODES:
        exit_code = ExitCode.USAGE_ERROR
    elif code in (
        "path_policy_error",
        "path_escape",
        "sensitive_path_blocked",
        "refuse_overwrite_symlink",
        "dangling_symlink",
        "prior_read_required",
        "concurrent_modification_conflict",
        "file_already_exists",
    ):
        exit_code = ExitCode.PRECONDITION_DENIED
    else:
        exit_code = ExitCode.RUNTIME_ERROR
    eff_state, reconcile_cmd = _effect_state_for_failure(sub)
    non_reportable_dep = code == "grep_dependency_unavailable"
    remediation = (
        "Install ripgrep (rg) on the remote host PATH, or search using `remote_bash` (`grep -rnE`)."
        if non_reportable_dep
        else None
    )
    return ToolResult(
        outcome=outcome,
        op_id=op_id,
        payload=_remote_failure_payload(code, exit_code, resp.error_details),
        submission=sub,
        is_error=True,
        exit_code=exit_code,
        error_code=code,
        message=msg,
        remediation=remediation,
        reportable=(exit_code is ExitCode.RUNTIME_ERROR) and not non_reportable_dep,
        effect_state=eff_state,
        original_error=msg,
        reconcile_command=reconcile_cmd,
        retryable=False,
    )


def _record_ledger_with_honesty(
    result: ToolResult[dict[str, Any]],
    *,
    spec: TargetSpec,
    norm_path: str,
    size: int,
    ino: int,
    mtime_ns: int,
    sha256: str | None,
    state_dir: Path | None,
) -> ToolResult[dict[str, Any]]:
    """Record local ReadLedgerEntry while preserving Receipt Honesty on local disk failure."""
    entry = ReadLedgerEntry(
        endpoint_key=endpoint_key_for_target(spec),
        path=norm_path,
        size=size,
        ino=ino,
        mtime_ns=mtime_ns,
        sha256=sha256,
        recorded_at=time.time(),
    )
    try:
        record_read_entry(entry, state_dir=state_dir)
        return result
    except TimeoutError:
        raise
    except OSError as exc:
        return attach_receipt_warning(
            result,
            f"Local read_ledger update failed (remote op succeeded): {exc}",
        )


def remote_read(
    req: RemoteReadRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Unified 4 MiB tiered read (single-pass hash / tail seek / 1-RTT image RPC_BIN)."""
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    with start_span("remote.read") as span:
        op_id = span.op_id
        try:
            spec = resolve_target(req.target)
            norm_path = validate_direct_read_path(req.path, root=spec.root, cwd=spec.cwd)
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "read",
                {
                    "path": norm_path,
                    "root": spec.root,
                    "offset": req.offset,
                    "limit": req.limit,
                    "max_chars": req.max_chars,
                    "byte_offset": req.byte_offset,
                    "max_bytes": req.max_bytes,
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_read_failed")

        res = dict(resp.result)
        ep_key = endpoint_key_for_target(spec)

        # Lightweight image branch
        if res.get("kind") == "image":
            try:
                if res.get("needs_stream", False):
                    raw_img, _ = remote_read_bytes(
                        spec,
                        norm_path,
                        max_bytes=MAX_READ_BYTES_CAP,
                        pool=rpc_pool,
                        deadline=budget,
                    )
                    transport = "artifact_stream"
                else:
                    raw_img = resp.binary_data
                    transport = "rpc_bin"
                rendered = render_image(
                    raw_img,
                    max_edge=req.max_edge,
                    region=req.region,
                    deadline=budget,
                )
            except RemoteError as exc:
                return result_from_remote_error(op_id, exc)

            img_payload: dict[str, Any] = {
                "kind": "image",
                "path": norm_path,
                "target_key": ep_key,
                "mime": rendered.mime,
                "format": rendered.format,
                "width": rendered.width,
                "height": rendered.height,
                "original_width": rendered.original_width,
                "original_height": rendered.original_height,
                "size_bytes": len(rendered.data),
                "resized": rendered.resized,
                "cropped": rendered.cropped,
                "backend": rendered.backend,
                "transport": transport,
                "degraded_warning": rendered.degraded_warning,
                "base64_data": base64.b64encode(rendered.data).decode("ascii"),
            }
            return ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=img_payload,
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )

        res["target_key"] = ep_key
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
        return _record_ledger_with_honesty(
            tool_res,
            spec=spec,
            norm_path=norm_path,
            size=int(res.get("size", 0)),
            ino=int(res.get("ino", 0)),
            mtime_ns=int(res.get("mtime_ns", 0)),
            sha256=res.get("sha256"),
            state_dir=state_dir,
        )


def _inline_read_assertion_params(
    spec: TargetSpec,
    norm_path: str,
    *,
    require_prior_read: bool,
    expected_sha256: str | None,
    state_dir: Path | None,
) -> dict[str, Any]:
    """Lookup local ReadLedgerEntry once to inline read-before-write fingerprint (1 RTT, 0 TOCTOU)."""
    if not require_prior_read and expected_sha256 is None:
        return {
            "require_prior_read": False,
            "has_prior_read": False,
            "expected_sha256": None,
            "expected_stat": None,
        }

    ep_key = endpoint_key_for_target(spec)
    ledger_entry: ReadLedgerEntry | None = None
    try:
        ledger_entry = get_read_entry(ep_key, norm_path, state_dir=state_dir)
    except TimeoutError:
        raise
    except OSError:
        ledger_entry = None

    eff_sha = expected_sha256
    eff_stat: list[int] | None = None
    if eff_sha is None and ledger_entry is not None:
        if ledger_entry.sha256 is not None:
            eff_sha = ledger_entry.sha256
        else:
            eff_stat = [ledger_entry.ino, ledger_entry.size, ledger_entry.mtime_ns]

    return {
        "require_prior_read": require_prior_read,
        "has_prior_read": ledger_entry is not None,
        "expected_sha256": eff_sha,
        "expected_stat": eff_stat,
    }


def remote_write(
    req: RemoteWriteRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Atomic 64-bucket-locked write (`overwrite`/`create_only`/`append`) with inline prior-read check."""
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    with start_span("remote.write") as span:
        op_id = span.op_id
        try:
            spec = resolve_target(req.target)
            norm_path = validate_remote_path(req.path, root=spec.root, cwd=spec.cwd)
            assertion = _inline_read_assertion_params(
                spec,
                norm_path,
                require_prior_read=req.require_prior_read,
                expected_sha256=req.expected_sha256,
                state_dir=state_dir,
            )
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "write",
                {
                    "path": norm_path,
                    "root": spec.root,
                    "content": req.content,
                    "mode": str(req.mode),
                    "create_dirs": req.create_dirs,
                    **assertion,
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_write_failed")

        res = dict(resp.result)
        res["target_key"] = endpoint_key_for_target(spec)
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
        return _record_ledger_with_honesty(
            tool_res,
            spec=spec,
            norm_path=norm_path,
            size=int(res.get("size", 0)),
            ino=int(res.get("ino", 0)),
            mtime_ns=int(res.get("mtime_ns", 0)),
            sha256=res.get("sha256"),
            state_dir=state_dir,
        )


def remote_edit(
    req: RemoteEditRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Atomic single-hunk or sequential multi-edit (`edits[]` + `line_delta`) inside 64-bucket lock."""
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    with start_span("remote.edit") as span:
        op_id = span.op_id
        has_single = req.old_string is not None or req.new_string is not None
        has_multi = len(req.edits) > 0
        invalid_message = None
        if has_single and has_multi:
            invalid_message = "Specify either (old_string, new_string) OR edits[], not both"
        elif not has_single and not has_multi:
            invalid_message = "Must specify (old_string, new_string) or non-empty edits[]"
        elif has_single and (req.old_string is None or req.new_string is None):
            invalid_message = "Both old_string and new_string are required for single-hunk edit"
        if invalid_message is not None:
            return result_from_remote_error(op_id, RemoteError("invalid_edit_request", invalid_message))

        if has_single:
            edits_payload = [
                {
                    "old_string": req.old_string,
                    "new_string": req.new_string,
                    "replace_all": req.replace_all,
                    "start_line": req.start_line,
                    "end_line": req.end_line,
                }
            ]
        else:
            edits_payload = [
                {
                    "old_string": h.old_string,
                    "new_string": h.new_string,
                    "replace_all": h.replace_all,
                    "start_line": h.start_line,
                    "end_line": h.end_line,
                }
                for h in req.edits
            ]

        try:
            spec = resolve_target(req.target)
            norm_path = validate_remote_path(req.path, root=spec.root, cwd=spec.cwd)
            assertion = _inline_read_assertion_params(
                spec,
                norm_path,
                require_prior_read=req.require_prior_read,
                expected_sha256=req.expected_sha256,
                state_dir=state_dir,
            )
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "edit",
                {
                    "path": norm_path,
                    "root": spec.root,
                    "edits": edits_payload,
                    "normalize_crlf": req.normalize_crlf,
                    **assertion,
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_edit_failed")

        res = dict(resp.result)
        res["target_key"] = endpoint_key_for_target(spec)
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
        return _record_ledger_with_honesty(
            tool_res,
            spec=spec,
            norm_path=norm_path,
            size=int(res.get("size", 0)),
            ino=int(res.get("ino", 0)),
            mtime_ns=int(res.get("mtime_ns", 0)),
            sha256=res.get("sha256"),
            state_dir=state_dir,
        )


def remote_ls(
    req: RemoteLsRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    cancel_token: CancellationToken | None = None,
) -> ToolResult[dict[str, Any]]:
    """Observed, endpoint-pinned streaming directory listing via `rpc_worker` `ls` (1 RTT <30ms)."""
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    with start_span("remote.ls") as span:
        op_id = span.op_id
        try:
            spec = resolve_target(req.target)
            raw_path = req.path or spec.cwd or spec.root or "/"
            norm_path = validate_remote_path(raw_path, root=spec.root, cwd=spec.cwd)
            rpc_pool = ensure_rpc_pool(pool)
            resp = rpc_pool.call_builtin(
                spec,
                "ls",
                {
                    "path": norm_path,
                    "root": spec.root,
                    "all": req.all,
                    "max_depth": req.max_depth,
                    "limit": req.limit,
                    "ignore_globs": list(req.ignore_globs),
                },
                deadline=budget,
                cancel_token=cancel_token,
            )
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        if not resp.ok:
            return result_from_rpc_failure(op_id, resp, "remote_ls_failed")

        res = dict(resp.result)
        res["target_key"] = endpoint_key_for_target(spec)
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
