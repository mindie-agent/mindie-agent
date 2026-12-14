# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Route MCP tools through schema guards, bounded deadlines, and the in-process kernel."""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import threading
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any

from mindie_agent.core import api as core_api
from mindie_agent.core.cli_kit import to_json_compatible
from mindie_agent.core.redact import redact_text_local
from mindie_agent.mcp import api as mcp_api
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.knowledge_delivery import body_budget, finish_delivery, pending_delivery
from mindie_agent.mcp.remote_results import finish_remote_bash, remote_result_fields, unwrap_remote
from mindie_agent.mcp.schemas import FORBIDDEN_HOST_CONTROLS, job_stop_timeout_s, lookup_repair_hint

__all__ = ("InProcessKernelExecutor", "MCPRouter", "active_cancel_token", "active_request_context", "expose_admin_enabled")

_ACTIVE_CTX: ContextVar[core_api.RequestContext | None] = ContextVar("mindie_mcp_active_ctx", default=None)
_ACTIVE_CANCEL: ContextVar[core_api.CancellationToken | None] = ContextVar("mindie_mcp_active_cancel", default=None)


def active_request_context() -> core_api.RequestContext | None: return _ACTIVE_CTX.get()
def active_cancel_token() -> core_api.CancellationToken | None: return _ACTIVE_CANCEL.get()
def expose_admin_enabled(env: Mapping[str, str] | None = None) -> bool: return (os.environ if env is None else env).get("MINDIE_MCP_EXPOSE_ADMIN", "0").strip() == "1"


def _compute_deadline(op: mcp_api.KernelOp, meta: mcp_api.ToolMetadata) -> core_api.Deadline:
    if isinstance(op, (mcp_api.RemoteBashOp, mcp_api.RemoteJobOp)):
        wait_ms = op.yield_ms if isinstance(op, mcp_api.RemoteBashOp) else op.wait_ms
        inner_s = max(meta.default_timeout_s, wait_ms / 1000.0)
        if isinstance(op, mcp_api.RemoteJobOp) and op.action == "stop":
            inner_s = job_stop_timeout_s(meta, op.grace_ms or 0)
        if inner_s > meta.max_timeout_s:
            raise mcp_api.KernelExecutionError(f"Requested timeout {inner_s:.1f}s exceeds {meta.max_timeout_s:.1f}s ceiling", error_code="invalid_timeout_budget", submission_state=core_api.SubmissionState.NOT_SENT, outcome=core_api.OutcomeState.FAILED, reportable=False)
        if isinstance(op, mcp_api.RemoteBashOp) and op.timeout_ms is not None and op.timeout_ms > 0:
            inner_s = min(inner_s, max(1.0, op.timeout_ms / 1000.0))
        return core_api.Deadline.from_timeout(timeout_s=min(inner_s + meta.cleanup_grace_s, 630.0), cleanup_grace_s=meta.cleanup_grace_s)
    return core_api.Deadline.from_timeout(timeout_s=min(meta.default_timeout_s + meta.cleanup_grace_s, 630.0), cleanup_grace_s=meta.cleanup_grace_s)


def _apply_receipt_honesty(result: mcp_api.KernelResult, *, op_id: str, on_receipt: Callable[[mcp_api.KernelResult], None] | None) -> mcp_api.KernelResult:
    if on_receipt is None:
        return result
    try:
        on_receipt(result)
        return result
    except TimeoutError as exc:
        err: BaseException = exc
    except OSError as exc:
        err = exc
    except Exception as exc:
        err = exc
    env = core_api.ToolResult(outcome=core_api.OutcomeState.SUCCEEDED, op_id=op_id, payload=result, is_error=False)
    warning = f"Local receipt accounting failed: {redact_text_local(str(err))}"
    if result.receipt_warning:
        warning = f"{result.receipt_warning}; {warning}"
    warned = core_api.attach_receipt_warning(env, warning)
    return dataclasses.replace(result, receipt_unconfirmed=warned.receipt_unconfirmed, receipt_warning=warned.receipt_warning)


def _text_result(res: core_api.ToolResult[dict[str, Any]], payload: dict[str, Any]) -> mcp_api.RemoteTextResult: return mcp_api.RemoteTextResult(payload=payload, **remote_result_fields(res))
def _check_reserved_keys(args, props, canonical_op):
    for key in args:
        if isinstance(key, str) and key.startswith("_mindie_") and key not in props:
            code, hint = lookup_repair_hint(canonical_op, key)
            raise mcp_api.AdapterInputError(f"Reserved internal key {key!r} is not accepted on this tool", error_code=code, input_repair=hint)
    for key in args:
        if key in FORBIDDEN_HOST_CONTROLS:
            code, hint = lookup_repair_hint(canonical_op, key)
            raise mcp_api.AdapterInputError(f"{key!r} is a forbidden host-local control or secret parameter", error_code=code, input_repair=hint)


def _sync_error_trace(err_resp: Mapping[str, Any], exc: BaseException) -> None:
    if core_api.get_active_trace() is None:
        return
    content, body = err_resp.get("content"), {}
    if isinstance(content, list) and content and isinstance(content[0], Mapping) and isinstance(content[0].get("text"), str):
        try:
            parsed = json.loads(content[0]["text"])
            body = parsed if isinstance(parsed, Mapping) else {}
        except ValueError:
            body = {}
    out = core_api.OutcomeState.UNKNOWN if body.get("outcome") == "unknown" else core_api.OutcomeState.FAILED
    eff = core_api.EffectState(body["effect_state"]) if body.get("effect_state") in ("not_applied", "failed", "unknown", "completed") else (core_api.EffectState.UNKNOWN if out is core_api.OutcomeState.UNKNOWN else core_api.EffectState.FAILED)
    core_api.set_trace_outcome(out, error_code=str(body.get("error_code") or type(exc).__name__), original_error=str(body.get("original_error") or exc), effect_state=eff)


class InProcessKernelExecutor:
    """In-process MCP router dispatching to ``mindie_agent.remote`` and ``mindie_agent.knowledge``."""

    def __init__(self, *, kb_engine: Any = None, rpc_pool: Any = None) -> None:
        self._kb_engine, self._rpc_pool, self._kb_lock = kb_engine, rpc_pool, threading.Lock()

    def _get_kb_engine(self) -> Any:
        with self._kb_lock:
            if self._kb_engine is None:
                from mindie_agent.knowledge.query_engine import create_read_engine
                self._kb_engine = create_read_engine(enable_session_dedup=True)
            return self._kb_engine

    def execute(self, op: mcp_api.KernelOp, ctx: core_api.RequestContext) -> mcp_api.KernelResult:
        if isinstance(op, mcp_api.KbQueryOp):
            from mindie_agent.knowledge.api import KbQueryRequest
            kw = dataclasses.asdict(op)
            kw["token_budget"] = body_budget(op, ctx.op_id)
            resp = self._get_kb_engine().kb_query(KbQueryRequest(**kw))
            return mcp_api.KbResult(op_id=ctx.op_id, payload=to_json_compatible(resp), truncated=not resp.budget_met or bool(resp.budget_excluded))
        if isinstance(op, mcp_api.KbExplainOp):
            from mindie_agent.knowledge.api import KbExplainRequest
            kw = dataclasses.asdict(op)
            kw["token_budget"] = body_budget(op, ctx.op_id)
            resp = self._get_kb_engine().kb_explain(KbExplainRequest(**kw))
            return mcp_api.KbResult(op_id=ctx.op_id, payload=to_json_compatible(resp), truncated=not resp.budget_met or bool(resp.budget_excluded))
        return self._execute_remote(op, ctx)

    def _execute_remote(self, op: mcp_api.KernelOp, ctx: core_api.RequestContext) -> mcp_api.KernelResult:
        from mindie_agent import remote as rem
        kw: dict[str, Any] = {"pool": self._rpc_pool, "deadline": ctx.deadline, "cancel_token": ctx.cancel_token}
        if isinstance(op, mcp_api.RemoteReadOp):
            r, p = unwrap_remote(op, rem.remote_read(rem.RemoteReadRequest(path=op.path, target=op.target, offset=op.offset, limit=op.limit, max_chars=op.max_chars, byte_offset=op.byte_offset), **kw))
            if p["kind"] == "image":
                data = p.pop("base64_data")
                return mcp_api.RemoteImageResult(mime_type=p["mime"], data_base64=data, metadata=p, **remote_result_fields(r))
            return _text_result(r, p)
        if isinstance(op, mcp_api.RemoteWriteOp):
            return _text_result(*unwrap_remote(op, rem.remote_write(rem.RemoteWriteRequest(path=op.path, content=op.content, target=op.target, mode=rem.WriteMode(op.mode), create_dirs=op.create_dirs, require_prior_read=bool(op.require_prior_read), expected_sha256=op.expected_sha256), **kw)))
        if isinstance(op, mcp_api.RemoteEditOp):
            hunks = tuple(rem.EditHunk(e.old_string, e.new_string, e.replace_all) for e in op.edits)
            return _text_result(*unwrap_remote(op, rem.remote_edit(rem.RemoteEditRequest(path=op.path, target=op.target, old_string=op.old_string, new_string=op.new_string, replace_all=op.replace_all, edits=hunks, start_line=op.start_line, end_line=op.end_line, normalize_crlf=op.normalize_crlf, require_prior_read=bool(op.require_prior_read), expected_sha256=op.expected_sha256), **kw)))
        if isinstance(op, mcp_api.RemoteApplyPatchOp):
            return _text_result(*unwrap_remote(op, rem.remote_apply_patch(rem.RemoteApplyPatchRequest(patch=op.patch, target=op.target), **kw)))
        if isinstance(op, mcp_api.RemoteGlobOp):
            et = "dir" if op.entry_type == "directory" else op.entry_type
            req = rem.RemoteGlobRequest(
                pattern=op.pattern, target=op.target, path=op.path, limit=op.limit, offset=op.offset,
                respect_gitignore=op.respect_gitignore, excludes=op.excludes,
                extensions=op.extensions, max_depth=op.max_depth, entry_type=et,
            )
            return _text_result(*unwrap_remote(op, rem.remote_glob(req, **kw)))
        if isinstance(op, mcp_api.RemoteGrepOp):
            req = rem.RemoteGrepRequest(
                pattern=op.pattern, target=op.target, path=op.path, glob=op.glob,
                includes=op.includes, excludes=op.excludes, respect_gitignore=op.respect_gitignore,
                output_mode=rem.GrepOutputMode(op.output_mode), case_insensitive=op.case_insensitive,
                fixed_strings=op.fixed_strings, context_lines=op.context_lines,
                limit=op.limit, offset=op.offset,
            )
            return _text_result(*unwrap_remote(op, rem.remote_grep(req, **kw)))
        if isinstance(op, mcp_api.RemoteLsOp):
            return _text_result(*unwrap_remote(op, rem.remote_ls(rem.RemoteLsRequest(target=op.target, path=op.path, all=op.all, max_depth=op.max_depth, limit=op.limit, ignore_globs=op.ignore_globs), **kw)))
        if isinstance(op, mcp_api.RemoteBashOp):
            cmd = f"{shlex.quote(op.shell)} {'-lc' if op.login else '-c'} {shlex.quote(op.command)}" if op.shell else op.command
            result = rem.remote_bash(rem.RemoteBashRequest(command=cmd, target=op.target, cwd=op.cwd, yield_ms=op.yield_ms, timeout_ms=op.timeout_ms, tty=op.tty, interactive=op.interactive, confirm=op.confirm, description=op.description), **kw)
            return finish_remote_bash(op, result, pool=self._rpc_pool, cancel_token=ctx.cancel_token)
        if isinstance(op, mcp_api.RemoteJobOp):
            req = rem.RemoteJobRequest(
                action=rem.JobAction(op.action), target=op.target, job_id=op.job_id,
                wait_ms=op.wait_ms, cursor=op.cursor, stderr_cursor=op.stderr_cursor, chars=op.chars, eof=op.eof,
                tail_lines=op.tail_lines, grace_ms=op.grace_ms, confirm=op.confirm,
                filter=op.filter, full=op.full, active_only=op.active_only,
            )
            r, p = unwrap_remote(op, rem.remote_job(req, **kw))
            return mcp_api.RemoteJobResult(action=op.action, payload=p, **remote_result_fields(r))
        if isinstance(op, mcp_api.RemoteAdminOp):
            r, p = unwrap_remote(op, rem.dispatch_remote_admin(op.action, op.target, {"remote_path": op.remote_path, "local_path": op.local_path, "overwrite": op.overwrite}, pool=self._rpc_pool, deadline=ctx.deadline))
            return mcp_api.RemoteAdminResult(action=op.action, payload=p, **remote_result_fields(r))
        raise mcp_api.KernelExecutionError(f"Unsupported KernelOp {type(op).__name__}", error_code="unsupported_op")


class MCPRouter:
    """Zero-binding metadata router dispatching tools/list and tools/call (<250L)."""

    def __init__(self, *, executor: mcp_api.KernelExecutor | None = None, on_receipt: Callable[[mcp_api.KernelResult], None] | None = None) -> None:
        self._executor: mcp_api.KernelExecutor = executor if executor is not None else InProcessKernelExecutor()
        self._on_receipt, self._session, self._adapter = on_receipt, None, None
        self._tools, self._metadata, self._schema_props = (), {}, {}

    @property
    def session(self) -> mcp_api.ResolvedHostSession | None: return self._session
    @property
    def adapter(self) -> mcp_api.HarnessAdapter | None: return self._adapter

    def bind_session(self, session: mcp_api.ResolvedHostSession, adapter: mcp_api.HarnessAdapter | None = None) -> None:
        if self._session is not None:
            return
        resolved = adapter if adapter is not None else get_adapter(session.family, dialect=session.dialect)
        self._session, self._adapter = session, resolved
        self._tools = resolved.list_tools(surface=session.surface, expose_admin=session.expose_admin)
        self._metadata = resolved.tool_metadata(surface=session.surface, expose_admin=session.expose_admin)
        self._schema_props = {t["name"]: t["inputSchema"].get("properties", {}) for t in self._tools}

    def list_tools(self) -> tuple[dict[str, Any], ...]: return self._tools
    def tool_meta(self, tool_name: str) -> mcp_api.ToolMetadata | None: return self._metadata.get(tool_name)

    def select_lane(self, tool_name: str, args: Mapping[str, Any]) -> mcp_api.LaneKind:
        meta = self._metadata.get(tool_name)
        if meta is None or meta.read_only:
            return "read"
        if meta.readonly_actions:
            action = args.get(meta.action_param)
            if (isinstance(action, str) and action.strip().lower() in meta.readonly_actions) or (action is None and meta.implicit_read_when_chars_empty and not (args.get("chars") or args.get("eof"))):
                return "read"
        return "mut"

    def call_tool(self, tool_name: str, args: Mapping[str, Any], *, cancel_token: core_api.CancellationToken | None = None, op_id: str | None = None) -> dict[str, Any]:
        assert self._session is not None and self._adapter is not None, "Session must be bound before call_tool"
        adapter, op, eff_op_id = self._adapter, None, op_id or core_api.generate_op_id()
        try:
            if not isinstance(args, Mapping):
                raise mcp_api.AdapterInputError("Tool arguments must be a JSON object", error_code="invalid_argument")
            meta = self._metadata.get(tool_name)
            props = self._schema_props.get(tool_name, {})
            canonical_op = meta.canonical_op if meta is not None else ""
            _check_reserved_keys(args, props, canonical_op)
            if meta is None:
                hint = core_api.InputRepairHint(field="name", problem="unknown_tool", expected="tool name", suggestion="Call tools/list.")
                raise mcp_api.AdapterInputError(f"Unknown tool {tool_name!r}", error_code="unknown_tool", input_repair=hint)
            op = adapter.adapt_in(tool_name, args)
            ctx = core_api.RequestContext(op_id=eff_op_id, deadline=_compute_deadline(op, meta), surface="mcp", host_id=self._session.host_id, cwd=None, cancel_token=cancel_token)
            t_ctx, t_can = _ACTIVE_CTX.set(ctx), _ACTIVE_CANCEL.set(cancel_token)
            try:
                with pending_delivery(op) as pending:
                    res = _apply_receipt_honesty(self._executor.execute(op, ctx), op_id=ctx.op_id, on_receipt=self._on_receipt)
            finally:
                _ACTIVE_CANCEL.reset(t_can)
                _ACTIVE_CTX.reset(t_ctx)
            response = adapter.adapt_out(op, res)
            finish_delivery(op, pending, response)
            core_api.set_trace_outcome(core_api.OutcomeState.SUCCEEDED, effect_state=res.effect_state)
            return response
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            err_resp = adapter.adapt_error(tool_name, exc, op=op, op_id=eff_op_id, args=args if isinstance(args, Mapping) else None)
            _sync_error_trace(err_resp, exc)
            return err_resp
