# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate remote domain receipts before projecting them to MCP results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    OutcomeState,
    SubmissionState,
    ToolResult,
)
from mindie_agent.mcp import api

if TYPE_CHECKING:
    from mindie_agent.remote.ssh_pool import RpcConnectionPool


def _invalid(res: ToolResult[dict[str, Any]], message: str) -> api.KernelExecutionError:
    return api.KernelExecutionError(
        message,
        error_code="REMOTE_RESULT_INVALID",
        submission_state=res.submission,
        outcome=OutcomeState.UNKNOWN,
        effect_state=EffectState.UNKNOWN,
    )


def _required_fields(op: api.KernelOp, payload: Mapping[str, Any]) -> dict[str, type | tuple[type, ...]]:
    if isinstance(op, api.RemoteReadOp):
        if payload.get("kind") == "image":
            return {"kind": str, "path": str, "mime": str, "base64_data": str}
        return {"kind": str, "path": str, "content": str, "truncated": bool}
    if isinstance(op, api.RemoteWriteOp):
        return {"path": str, "bytes_written": int, "sha256": (str, type(None))}
    if isinstance(op, api.RemoteEditOp):
        return {"path": str, "replacements": int, "sha256": (str, type(None))}
    if isinstance(op, api.RemoteApplyPatchOp):
        return {"files_changed": list}
    if isinstance(op, api.RemoteGlobOp):
        return {"matches": list, "total_matched": int, "truncated": bool}
    if isinstance(op, api.RemoteGrepOp):
        results_key = {"content": "matches", "files": "files", "count": "counts"}[op.output_mode]
        return {results_key: list, "total_matches": int, "output_mode": str, "truncated": bool}
    if isinstance(op, api.RemoteLsOp):
        return {"entries": list, "count": int, "truncated": bool}
    if isinstance(op, api.RemoteBashOp):
        return {"mode": str, "state": str, "job_id": str, "stdout": str, "stderr": str, "exit_code": (int, type(None))}
    if isinstance(op, api.RemoteJobOp):
        if op.action == "list":
            return {"jobs": list, "count": int, "truncated": bool}
        if op.action == "stdin":
            return {"written_chars": int, "eof_deferred": bool, "buffered_bytes": int}
        fields: dict[str, type | tuple[type, ...]] = {"job_id": str, "state": str}
        if op.action == "output":
            fields.update(stdout=str, stderr=str, cursor=int, eof=bool, truncated=bool)
        return fields
    if isinstance(op, api.RemoteAdminOp):
        if op.action == "auth_status":
            return {"profiles": list, "count": int} if op.target is None else {"configured": bool, "auth_id": str}
        if op.action == "probe":
            return {"target_key": str, "status": str, "candidates": (tuple, list)}
        if op.action == "artifact_pull":
            return {"local_path": str, "files_transferred": int, "total_bytes": int}
        return {"results": list}
    raise AssertionError(f"Missing remote result contract for {type(op).__name__}")


def unwrap_remote(
    op: api.KernelOp, res: ToolResult[dict[str, Any]],
) -> tuple[ToolResult[dict[str, Any]], dict[str, Any]]:
    if res.is_error or res.outcome is not OutcomeState.SUCCEEDED:
        raise api.KernelExecutionError(
            res.message or res.error_code or "Remote operation failed",
            error_code=res.error_code or "remote_error",
            submission_state=res.submission,
            outcome=res.outcome,
            effect_state=res.effect_state,
            reportable=res.reportable,
            input_repair=res.input_repair[0] if res.input_repair else None,
            details=res.payload if isinstance(res.payload, Mapping) else None,
        )
    if not isinstance(res.payload, Mapping):
        raise _invalid(res, "Successful remote operation did not return an object payload.")
    payload = res.payload
    for key, expected in _required_fields(op, payload).items():
        value = payload.get(key)
        if key not in payload or not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
            raise _invalid(res, f"Remote result field {key!r} is missing or invalid.")
    if isinstance(op, api.RemoteReadOp) and payload["kind"] not in ("text", "image"):
        raise _invalid(res, "Remote read result has an unsupported content kind.")
    if isinstance(op, api.RemoteGrepOp) and payload["output_mode"] != op.output_mode:
        raise _invalid(res, "Remote grep result does not match the requested output mode.")
    if isinstance(op, api.RemoteJobOp) and op.action not in ("list", "stdin"):
        from mindie_agent.remote.api import JobLifecycleState

        try:
            JobLifecycleState(payload["state"])
        except ValueError as exc:
            raise _invalid(res, "Remote job result has an invalid job state.") from exc
        if payload["job_id"] != op.job_id:
            raise _invalid(res, "Remote job result does not identify the requested job.")
    return res, dict(payload)


def remote_result_fields(res: ToolResult[dict[str, Any]]) -> dict[str, Any]:
    return {
        "op_id": res.op_id,
        "receipt_warning": res.receipt_warning,
        "receipt_unconfirmed": res.receipt_unconfirmed,
        "degraded": res.degraded,
        "degraded_reasons": res.degraded_reasons,
        "effect_state": res.effect_state if res.effect_state is not None else EffectState.UNKNOWN,
    }


def finish_remote_bash(
    op: api.RemoteBashOp,
    res: ToolResult[dict[str, Any]],
    *,
    pool: RpcConnectionPool | None,
    cancel_token: CancellationToken | None,
) -> api.RemoteExecResult:
    if cancel_token is not None and cancel_token.is_cancelled:
        if res.submission is SubmissionState.UNCERTAIN:
            # An uncertain bash submission carries the supervisor's job ID.
            assert res.payload is not None
            cleanup = _stop_cancelled_bash(op, res.payload["job_id"], pool)
            res = replace(res, payload={**res.payload, "cancellation_cleanup": cleanup})
        elif res.outcome is OutcomeState.SUCCEEDED:
            _, payload = unwrap_remote(op, res)
            if payload["mode"] == "background" and payload["state"] == "running":
                job_id = payload["job_id"]
                raise api.KernelExecutionError(
                    "Remote bash cancelled before returning its background job",
                    error_code="rpc_cancelled_in_flight",
                    submission_state=SubmissionState.UNCERTAIN,
                    outcome=OutcomeState.UNKNOWN,
                    details={"job_id": job_id, "cancellation_cleanup": _stop_cancelled_bash(op, job_id, pool)},
                )
    return _exec_result(*unwrap_remote(op, res))


def _stop_cancelled_bash(op: api.RemoteBashOp, job_id: str, pool: RpcConnectionPool | None) -> dict[str, Any]:
    from mindie_agent import remote

    # Cancelling the RPC closes the wait socket. The supervisor still owns the job.
    # Stop it on the control lane using a fresh budget independent of the cancelled call.
    req = remote.RemoteJobRequest(action=remote.JobAction.STOP, target=op.target, job_id=job_id, grace_ms=100)
    try:
        stopped = remote.remote_job(req, pool=pool, deadline=Deadline.from_timeout(5.0))
    except TimeoutError:
        return {"error_code": "timeout"}
    if stopped.is_error:
        return {"error_code": stopped.error_code}
    assert stopped.payload is not None
    return {"state": stopped.payload["state"], "drained_clean": stopped.payload["drained_clean"]}


def _exec_result(res: ToolResult[dict[str, Any]], payload: dict[str, Any]) -> api.RemoteExecResult:
    from mindie_agent.remote.api import JobLifecycleState

    if payload["mode"] not in ("fast_done", "background") or not payload["job_id"].strip():
        raise _invalid(res, "Remote bash receipt has an invalid mode or job id.")
    try:
        state = JobLifecycleState(payload["state"])
    except ValueError as exc:
        raise _invalid(res, "Remote bash receipt has an invalid job state.") from exc

    status: Literal["completed", "running", "killed", "timed_out"]
    fields = remote_result_fields(res)
    if state in (JobLifecycleState.PREPARED, JobLifecycleState.RUNNING, JobLifecycleState.STOPPING):
        if payload["mode"] != "background" or res.effect_state is None:
            raise _invalid(res, "Acknowledged background execution requires a typed effect state.")
        status = "running"
        if res.effect_state is EffectState.COMPLETED:
            # The remote call has completed its acknowledgement. The job is still active.
            fields["effect_state"] = EffectState.UNKNOWN
    elif payload.get("timed_out") is True:
        status = "timed_out"
    elif state is JobLifecycleState.KILLED:
        status = "killed"
    elif state in (JobLifecycleState.COMPLETED, JobLifecycleState.FAILED) and payload["exit_code"] is not None:
        status = "completed"
    else:
        raise _invalid(res, "Remote bash receipt does not confirm an active or terminal job.")

    return api.RemoteExecResult(
        status=status, exit_code=payload["exit_code"], job_id=payload["job_id"],
        stdout=payload["stdout"], stderr=payload["stderr"], truncated=payload.get("truncated") is True,
        payload=payload, **fields,
    )
