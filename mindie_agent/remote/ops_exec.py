# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Remote command execution, 5-in-1 job control, gated lease jobs, probe, and admin dispatch.

[Invariants]
- Zero direct subprocess.* calls and zero raw os.kill(pid, 0).
- `remote_bash` and `remote_job(action="stdin")` ALWAYS pass through pure-memory `<0.2ms`
  `command_policy.check_command()` BEFORE any remote dispatch (0 RTT interception).
- Non-zero remote command exit codes keep `outcome=OutcomeState.SUCCEEDED`, `is_error=False`,
  `exit_code=ExitCode.OK` (INV-REM-04); local `jobs_index.json` persistence failures attach
  `receipt_unconfirmed=True` + `receipt_warning` without flipping primary success.
- `remote_job(action="list")` paginates the local tracked index before remote observation.
  Scoped lists contact the selected target even for an empty page. Batch failures retain usable rows.
- `dispatch_remote_admin` strictly restricts actions to read-only/artifact whitelist
  `{"probe", "artifact_manifest", "artifact_pull", "artifact_push", "auth_status"}` and never
  exposes `auth setup` or plaintext passwords.

[Timeouts & Locks]
- Never imposes a short default hard-kill `timeout_ms` when caller omits `timeout_ms`.
- Enforces `drain_ms >= grace_ms + 3000` on job stop.

[Side-Effect Policy]
- Dispatches managed commands to remote `subreaper_daemon` via `rpc_worker` and persists
  lightweight job handles in local `jobs_index.json` only (zero local job log mirroring).
"""

from __future__ import annotations

import concurrent.futures
import json
import shlex
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    ExitCode,
    LockContentionError,
    OutcomeState,
    StateCorruptError,
    SubmissionState,
    ToolResult,
    attach_receipt_warning,
    generate_op_id,
    record_degraded,
    start_span,
)
from mindie_agent.core.result import build_error_result
from mindie_agent.remote.api import (
    SUBREAPER_EXIT_HOOK_TIMEOUT_MS,
    SUBREAPER_STOP_DRAIN_S,
    SUBREAPER_STOP_GRACE_S,
    ContainerMode,
    JobAction,
    JobLifecycleState,
    JobOutputChunk,
    LeaseAttachment,
    RemoteBashRequest,
    RemoteError,
    RemoteJobRequest,
    RemoteJobState,
    RemoteProbeResult,
    RpcResponse,
    SshDiagnoseReport,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.artifact_stream import (
    artifact_manifest,
    artifact_pull,
    artifact_push,
)
from mindie_agent.remote.auth import auth_status
from mindie_agent.remote.command_policy import check_command
from mindie_agent.remote.ops_files import (
    ensure_rpc_pool,
    get_subreaper_daemon_source,
    result_from_remote_error,
    result_from_rpc_failure,
)
from mindie_agent.remote.ssh_pool import (
    RpcConnectionPool,
    diagnose_connection,
)
from mindie_agent.remote.target import (
    endpoint_key_for_target,
    load_job_records,
    resolve_job_endpoint,
    resolve_target,
    upsert_job_state,
    validate_remote_path,
)

__all__ = (
    "REMOTE_ADMIN_ALLOWED_ACTIONS",
    "diagnose_remote_connection",
    "dispatch_remote_admin",
    "go_gated_job",
    "prepare_gated_job",
    "remote_bash",
    "remote_job",
    "remote_probe",
    "run_remote_python_json",
    "stop_remote_job",
)

REMOTE_ADMIN_ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "probe",
        "artifact_manifest",
        "artifact_pull",
        "artifact_push",
        "auth_status",
    }
)

_TERMINAL_STATES: frozenset[JobLifecycleState] = frozenset(
    {
        JobLifecycleState.COMPLETED,
        JobLifecycleState.FAILED,
        JobLifecycleState.KILLED,
    }
)
_JOB_LIST_PAGE_SIZE = 25

_SEEDED_SUBREAPER_LOCK = threading.Lock()
_SEEDED_SUBREAPER_KEYS: set[str] = set()


def _background_wakeup_fields(job_id: str, target: str | None) -> dict[str, Any]:
    wait_cmd = f"mindie-agent remote job wait --job-id {shlex.quote(job_id)}"
    if target:
        wait_cmd += f" --target {shlex.quote(target)}"
    wait_cmd += " --json"
    return {
        "automatic_notification": False,
        "host_wakeup": False,
        "wait_command": wait_cmd,
        "wakeup_note": (
            "Remote background jobs do NOT auto-wake an ended agent turn. "
            "Await completion via action='wait' inside this turn, or run wait_command "
            "(or launch 'mindie-agent remote bash'/'lease run'/'lease compile' directly) "
            "inside your host's native background shell for automatic host wakeup."
        ),
    }


def _resolve_target_arg(target: str | TargetSpec | None) -> TargetSpec:
    if isinstance(target, TargetSpec):
        return target
    return resolve_target(target)


def _serialize_lease_attachment(la: LeaseAttachment | None) -> dict[str, Any] | None:
    if la is None:
        return None
    out: dict[str, Any] = {
        "host_queue_script": la.host_queue_script,
        "host_state_dir": la.host_state_dir,
        "db_path": la.db_path,
        "lease_id": la.lease_id,
        "coordination_epoch": la.coordination_epoch,
        "fence_token": la.fence_token,
        "protocol_version": la.protocol_version,
        "heartbeat_interval_s": la.heartbeat_interval_s,
        "service_ports": list(la.service_ports),
        "allow_external_busy": la.allow_external_busy,
        "stop_grace_s": la.stop_grace_s,
        "stop_drain_s": la.stop_drain_s,
    }
    if la.expected_phy_ids:
        out["expected_phy_ids"] = [int(p) for p in la.expected_phy_ids]
    return out


def _serialize_exit_hook(hook: SubreaperExitHook) -> dict[str, Any]:
    return {
        "hook_id": hook.hook_id,
        "kind": hook.kind,
        "db_path": hook.db_path,
        "lease_id": hook.lease_id,
        "coordination_epoch": hook.coordination_epoch,
        "fence_token": hook.fence_token,
        "host_queue_script": hook.host_queue_script,
        "quiet": hook.quiet,
        "timeout_ms": hook.timeout_ms,
    }


def _parse_job_state(data: dict[str, Any], *, default_target_key: str) -> RemoteJobState:
    raw_state = str(data.get("state") or "unknown")
    try:
        lifecycle = JobLifecycleState(raw_state)
    except ValueError:
        lifecycle = JobLifecycleState.UNKNOWN
    hooks_receipt = (
        dict(data["exit_hooks_receipt"])
        if isinstance(data.get("exit_hooks_receipt"), dict)
        else None
    )
    raw_clean = data.get("drained_clean")
    if isinstance(raw_clean, bool):
        drained_clean: bool | None = raw_clean
    elif hooks_receipt is not None and isinstance(hooks_receipt.get("drained_clean"), bool):
        drained_clean = bool(hooks_receipt["drained_clean"])
    else:
        drained_clean = None
    return RemoteJobState(
        job_id=str(data.get("job_id") or ""),
        target_key=str(data.get("target_key") or default_target_key),
        state=lifecycle,
        exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
        pid=int(data["pid"]) if data.get("pid") is not None else None,
        start_ticks=int(data["start_ticks"]) if data.get("start_ticks") is not None else None,
        boot_id=str(data["boot_id"]) if data.get("boot_id") is not None else None,
        job_token=str(data["job_token"]) if data.get("job_token") is not None else None,
        promoted_to_disk=bool(data.get("promoted_to_disk", False)),
        tty=bool(data.get("tty", False)),
        has_stdin_fifo=bool(data.get("has_stdin_fifo", False)),
        stdout_logical_bytes=int(data.get("stdout_logical_bytes", 0)),
        stderr_logical_bytes=int(data.get("stderr_logical_bytes", 0)),
        stdout_truncated_head_bytes=int(data.get("stdout_truncated_head_bytes", 0)),
        stderr_truncated_head_bytes=int(data.get("stderr_truncated_head_bytes", 0)),
        started_at=float(data["started_at"]) if data.get("started_at") is not None else None,
        finished_at=float(data["finished_at"]) if data.get("finished_at") is not None else None,
        stale_warning=str(data["stale_warning"]) if data.get("stale_warning") is not None else None,
        exit_hooks_receipt=hooks_receipt,
        drained_clean=drained_clean,
        lease_error=data.get("lease_error"),
        lease_heartbeat_error=data.get("lease_heartbeat_error"),
    )


def _parse_output_chunk(data: dict[str, Any]) -> JobOutputChunk:
    raw_state = str(data.get("state") or "unknown")
    try:
        lifecycle = JobLifecycleState(raw_state)
    except ValueError:
        lifecycle = JobLifecycleState.UNKNOWN
    hooks_receipt = (
        dict(data["exit_hooks_receipt"])
        if isinstance(data.get("exit_hooks_receipt"), dict)
        else None
    )
    raw_clean = data.get("drained_clean")
    if isinstance(raw_clean, bool):
        drained_clean: bool | None = raw_clean
    elif hooks_receipt is not None and isinstance(hooks_receipt.get("drained_clean"), bool):
        drained_clean = bool(hooks_receipt["drained_clean"])
    else:
        drained_clean = None
    return JobOutputChunk(
        job_id=str(data.get("job_id") or ""),
        state=lifecycle,
        stdout=str(data.get("stdout") or ""),
        stderr=str(data.get("stderr") or ""),
        cursor=int(data.get("cursor", 0)),
        eof=bool(data.get("eof", False)),
        truncated=bool(data.get("truncated", False)),
        truncated_head_bytes=int(data.get("truncated_head_bytes", 0)),
        preview_omitted_bytes=int(data.get("preview_omitted_bytes", 0)),
        exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
        filter_applied=str(data["filter_applied"]) if data.get("filter_applied") is not None else None,
        stderr_cursor=(
            int(data["stderr_cursor"]) if data.get("stderr_cursor") is not None else None
        ),
        drained_clean=drained_clean,
        exit_hooks_receipt=hooks_receipt,
    )


def _call_subreaper(
    rpc_pool: RpcConnectionPool,
    spec: TargetSpec,
    sub_op: str,
    params: dict[str, Any],
    *,
    lane_control: bool,
    deadline: Deadline,
    cancel_token: CancellationToken | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> RpcResponse:
    ep_key = endpoint_key_for_target(spec)
    payload = dict(params)
    if subreaper_run_dir is not None:
        payload["subreaper_run_dir"] = subreaper_run_dir
    if subreaper_jobs_dir is not None:
        payload["subreaper_jobs_dir"] = subreaper_jobs_dir

    with _SEEDED_SUBREAPER_LOCK:
        # Batch observation has a single RPC budget, including on a fresh worker.
        needs_seed = sub_op == "batch_status" or ep_key not in _SEEDED_SUBREAPER_KEYS
    if needs_seed and "subreaper_script" not in payload and "subreaper_source" not in payload:
        payload["subreaper_source"] = get_subreaper_daemon_source()

    resp = rpc_pool.call_builtin(
        spec,
        f"subreaper.{sub_op}",
        payload,
        lane_control=lane_control,
        deadline=deadline,
        cancel_token=cancel_token,
    )
    if (
        not resp.ok
        and sub_op != "batch_status"
        and resp.error_code in (
            "subreaper_script_missing", "subreaper_lease_gate_unsupported", "subreaper_observation_unsupported",
        )
        and "subreaper_source" not in payload
    ):
        payload["subreaper_source"] = get_subreaper_daemon_source()
        resp = rpc_pool.call_builtin(
            spec,
            f"subreaper.{sub_op}",
            payload,
            lane_control=lane_control,
            deadline=deadline,
            cancel_token=cancel_token,
        )
    if resp.ok:
        with _SEEDED_SUBREAPER_LOCK:
            _SEEDED_SUBREAPER_KEYS.add(ep_key)
    return resp


def _upsert_job_with_honesty(
    result: ToolResult[dict[str, Any]],
    job_state: RemoteJobState,
    *,
    target: TargetSpec,
    state_dir: Path | None,
) -> ToolResult[dict[str, Any]]:
    try:
        upsert_job_state(job_state, target=target, state_dir=state_dir)
        return result
    except TimeoutError:
        raise
    except (OSError, RemoteError, StateCorruptError, LockContentionError, ValueError) as exc:
        return attach_receipt_warning(
            result,
            f"Local jobs_index update failed (remote job op succeeded): {exc}",
        )


def remote_bash(
    req: RemoteBashRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> ToolResult[dict[str, Any]]:
    """Execute remote shell command via FastLane (`exec_fast`) with automatic in-place backgrounding."""
    default_timeout_s = max(60.0, (req.yield_ms / 1000.0) + 30.0)
    budget = deadline if deadline is not None else Deadline.from_timeout(default_timeout_s)
    with start_span("remote.bash") as span:
        op_id = span.op_id
        try:
            # 1. 0-RTT pure-memory command policy check
            check_command(req.command, confirm=req.confirm)
            # 2. Target resolution & root boundary validation
            spec = resolve_target(req.target)
            raw_cwd = req.cwd or spec.cwd or spec.root or "/"
            norm_cwd = validate_remote_path(raw_cwd, root=spec.root, cwd=spec.cwd)
            ep_key = endpoint_key_for_target(spec)
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        try:
            rpc_pool = ensure_rpc_pool(pool)
            resp = _call_subreaper(
                rpc_pool,
                spec,
                "exec_fast",
                {
                    "job_id": job_id,
                    "command": req.command,
                    "cwd": norm_cwd,
                    "yield_ms": max(0, int(req.yield_ms)),
                    "timeout_ms": req.timeout_ms,
                    "tty": req.tty,
                    "interactive": req.interactive,
                    "runtime_env_file": spec.runtime_env_file,
                    "description": req.description,
                    "target_key": ep_key,
                },
                lane_control=False,
                deadline=budget,
                cancel_token=cancel_token,
                subreaper_run_dir=subreaper_run_dir,
                subreaper_jobs_dir=subreaper_jobs_dir,
            )
        except RemoteError as exc:
            failure = result_from_remote_error(op_id, exc)
        else:
            failure = None if resp.ok else result_from_rpc_failure(op_id, resp, "remote_bash_failed")

        if failure is not None:
            if failure.submission is SubmissionState.UNCERTAIN:
                return replace(
                    failure,
                    payload={**(failure.payload or {}), "job_id": job_id, "target_key": ep_key},
                    reconcile_command=(
                        f"mindie-agent remote job status --job-id {job_id}"
                        + (f" --target {shlex.quote(req.target)}" if req.target else "")
                    ),
                )
            return failure

        res = dict(resp.result)
        res.setdefault("target_key", ep_key)
        mode = str(res.get("mode") or "fast_done")
        if mode == "background":
            job_state = _parse_job_state(res, default_target_key=ep_key)
            res.update(_background_wakeup_fields(job_state.job_id, req.target))

        # INV-REM-04: Non-zero command exit code is NOT a tool transport error!
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=res,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
        if mode == "background":
            return _upsert_job_with_honesty(tool_res, job_state, target=spec, state_dir=state_dir)
        return tool_res


@dataclass(frozen=True, slots=True)
class _JobListFailure:
    target_key: str
    result: ToolResult[dict[str, Any]]
    job_id: str | None = None


def _decode_batch_job(
    job: RemoteJobState, statuses: dict[str, Any], errors: dict[str, Any],
) -> RemoteJobState:
    job_id = job.job_id
    if job_id in errors:
        if job_id in statuses:
            raise ValueError("Job appears in both statuses and errors")
        error = errors[job_id]
        code, message = error["error_code"], error["error"]
        if not isinstance(code, str) or not isinstance(message, str):
            raise ValueError("Expected a job error code and message")
        raise RemoteError(code, message, submission_state=SubmissionState.COMMITTED)

    raw = statuses[job_id]
    if raw is None:
        raise RemoteError(
            "job_not_found", f"Tracked job {job_id!r} was not found on the target",
            submission_state=SubmissionState.COMMITTED,
        )
    if raw["job_id"] != job_id or raw["target_key"] != job.target_key:
        raise ValueError("Status returned a different job ID or endpoint key")
    JobLifecycleState(raw["state"])
    return _parse_job_state(raw, default_target_key=job.target_key)


def _job_list_op(
    req: RemoteJobRequest,
    *,
    op_id: str,
    pool: RpcConnectionPool | None,
    deadline: Deadline,
    state_dir: Path | None,
    cancel_token: CancellationToken | None,
    subreaper_run_dir: str | None,
    subreaper_jobs_dir: str | None,
) -> ToolResult[dict[str, Any]]:
    scope = {"scope": "tracked", "targets_probed": 0, "remote_verified": False}
    try:
        stored = load_job_records(state_dir=state_dir)
        explicit_spec = _resolve_target_arg(req.target) if req.target is not None else None
    except StateCorruptError as exc:
        return replace(build_error_result(exc, op_id=op_id), payload=scope)
    except RemoteError as exc:
        failure = result_from_remote_error(op_id, exc)
        return replace(failure, payload={**(failure.payload if failure.payload is not None else {}), **scope})

    target_filter_key = endpoint_key_for_target(explicit_spec) if explicit_spec is not None else None
    filtered = sorted(
        (
            job for job, _ in stored.values()
            if (target_filter_key is None or job.target_key == target_filter_key)
            and (not req.active_only or job.state not in _TERMINAL_STATES | {JobLifecycleState.STALE})
        ),
        key=lambda job: job.started_at if job.started_at is not None else 0.0,
        reverse=True,
    )
    offset = max(0, req.cursor if req.cursor is not None else 0)
    page = filtered[offset : offset + _JOB_LIST_PAGE_SIZE]
    end = offset + len(page)
    truncated = end < len(filtered)
    rows = {job.job_id: job for job in page}
    verified: dict[str, RemoteJobState] = {}
    failures: list[_JobListFailure] = []
    by_target: dict[TargetSpec, list[RemoteJobState]] = {}

    if explicit_spec is not None:
        by_target[explicit_spec] = []
    for job in page:
        if explicit_spec is None and job.state in _TERMINAL_STATES:
            continue
        endpoint = stored[job.job_id][1]
        try:
            spec = resolve_job_endpoint(job, endpoint, requested=explicit_spec)
        except RemoteError as exc:
            rows[job.job_id] = replace(job, state=JobLifecycleState.UNKNOWN, stale_warning=str(exc))
            failures.append(_JobListFailure(job.target_key, result_from_remote_error(op_id, exc), job.job_id))
            continue
        probe_spec = explicit_spec if explicit_spec is not None else replace(
            spec, cwd=None, root=None, runtime_env_file=None, machine_type=None,
        )
        by_target.setdefault(probe_spec, []).append(job)

    if by_target:
        rpc_pool = ensure_rpc_pool(pool)

        def probe_host(item: tuple[TargetSpec, list[RemoteJobState]]) -> tuple[TargetSpec, RpcResponse]:
            spec, jobs = item
            try:
                resp = _call_subreaper(
                    rpc_pool, spec, "batch_status", {"job_ids": [job.job_id for job in jobs]},
                    lane_control=True, deadline=deadline, cancel_token=cancel_token,
                    subreaper_run_dir=subreaper_run_dir, subreaper_jobs_dir=subreaper_jobs_dir,
                )
            except RemoteError as exc:
                resp = RpcResponse(
                    req_id=0, ok=False, error_code=exc.code, error_message=exc.message,
                    error_details=exc.details, submission_state=exc.submission_state,
                )
            except TimeoutError as exc:
                resp = RpcResponse(
                    req_id=0, ok=False, error_code="job_list_timeout", error_message=str(exc),
                    submission_state=SubmissionState.NOT_SENT,
                )
            except OSError as exc:
                resp = RpcResponse(
                    req_id=0, ok=False, error_code="batch_status_failed", error_message=str(exc),
                    submission_state=SubmissionState.NOT_SENT,
                )
            return spec, resp

        if len(by_target) == 1:
            replies = [probe_host(next(iter(by_target.items())))]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(by_target))) as executor:
                replies = list(executor.map(probe_host, by_target.items()))

        for spec, resp in replies:
            key = endpoint_key_for_target(spec)
            jobs = by_target[spec]
            if not resp.ok:
                failure = result_from_rpc_failure(op_id, resp, "batch_status_failed")
            else:
                statuses, errors = resp.result.get("statuses"), resp.result.get("errors")
                if not isinstance(statuses, dict) or not isinstance(errors, dict):
                    failure = result_from_remote_error(op_id, RemoteError(
                        "invalid_batch_status", "Expected statuses and errors objects in the batch response",
                        submission_state=SubmissionState.COMMITTED,
                    ))
                else:
                    for job in jobs:
                        try:
                            parsed = _decode_batch_job(job, statuses, errors)
                        except (KeyError, TypeError, ValueError, OverflowError) as exc:
                            error = RemoteError(
                                "invalid_batch_status", f"Invalid status for {job.job_id!r}: {exc}",
                                submission_state=SubmissionState.COMMITTED,
                            )
                        except RemoteError as exc:
                            error = exc
                        else:
                            rows[job.job_id] = parsed
                            if parsed.state not in (JobLifecycleState.UNKNOWN, JobLifecycleState.STALE):
                                verified[job.job_id] = parsed
                            continue
                        rows[job.job_id] = replace(
                            job, state=JobLifecycleState.UNKNOWN, stale_warning=f"{error.code}: {error.message}",
                        )
                        failures.append(_JobListFailure(job.target_key, result_from_remote_error(op_id, error), job.job_id))
                    continue
            failures.append(_JobListFailure(key, failure))
            for job in jobs:
                rows[job.job_id] = replace(job, state=JobLifecycleState.STALE, stale_warning=failure.message)

    warn_msgs: list[str] = []
    for st in verified.values():
        if st.stale_warning is None and st != stored[st.job_id][0]:
            try:
                upsert_job_state(st, state_dir=state_dir)
            except TimeoutError:
                raise
            except StateCorruptError as exc:
                failures.append(_JobListFailure(st.target_key, build_error_result(exc, op_id=op_id), st.job_id))
            except OSError as exc:
                warn_msgs.append(str(exc))

    payload = {
        **scope,
        "jobs": [asdict(row) for row in rows.values()],
        "count": len(page),
        "total_count": len(filtered),
        "truncated": truncated,
        "next_cursor": end if truncated else None,
        "targets_probed": len(by_target),
        "remote_verified": bool(page) and len(verified) == len(page) and not failures,
    }
    if failures:
        payload["errors"] = [
            {
                "target_key": entry.target_key, "job_id": entry.job_id,
                "error_code": entry.result.error_code, "message": entry.result.message,
                "details": entry.result.payload,
            }
            for entry in failures
        ]
        tool_res = replace(failures[0].result, payload=payload)
    else:
        tool_res = ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
    if warn_msgs:
        return attach_receipt_warning(tool_res, "; ".join(warn_msgs[:3]))
    return tool_res


_DFX_STATUS_FIELDS = (
    "classification", "stage", "items_done", "items_total", "heartbeat_age_s", "stall_suspected", "stall_diagnosis",
)
_REMOTE_DFX_STATUS = """
import itertools
import json
import os
import sys
import time
from pathlib import Path


def read_json(path, limit):
    if path.is_file():
        with path.open("rb") as stream:
            return json.loads(stream.read(limit))
    return {}


def process_fields(pid):
    if not pid:
        return []
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []


def job_paths(args):
    job_id = args["job_id"]
    jobs = args["jobs_dir"] or os.environ.get("SUBREAPER_JOBS_DIR") or Path.home() / ".remote-dev" / "jobs"
    if Path(job_id).name == job_id and job_id not in {".", ".."}:
        yield Path(jobs).expanduser() / job_id
    root = Path(args["root"]).resolve() if args["root"] else None
    for raw in (args["job_dir"], args["dfx_dir"], find_job_env(args)):
        if raw:
            path = Path(raw).expanduser().resolve()
            if root is None or path.is_relative_to(root):
                yield path


def find_job_env(args):
    pid = args["pid"]
    fields = process_fields(pid)
    if not fields or fields[19] != str(args["start_ticks"]):
        return None
    proc = Path(f"/proc/{pid}")
    try:
        with (proc / "environ").open("rb") as stream:
            for pair in stream.read(256 * 1024).split(b"\\0"):
                key, _, value = pair.partition(b"=")
                if key == b"MINDIE_DFX_DIR" and value:
                    path = Path(os.fsdecode(value))
                    return path if path.is_absolute() else (proc / "cwd").readlink() / path
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def collect(args):
    for directory in job_paths(args):
        paths = (directory,) if directory.name == "status.json" else (
            directory / ".mindie_dfx" / "status.json", directory / "status.json",
        )
        for path in paths:
            status = read_json(path, 384 * 1024)
            if status.get("schema") == "mindie-dfx-progress/1":
                ranks = [read_json(row, 4096) for row in itertools.islice(path.parent.glob("rank_*.json"), 1024)]
                fields = process_fields(status["pid"]) if status["state"] == "running" else []
                alive = bool(fields and fields[0] not in {"Z", "X", "x"})
                if alive and status.get("pid_start_token"):
                    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                    alive = status["pid_start_token"] == f"{fields[19]}:{boot}"
                return dict(status=status, ranks=ranks, alive=alive, now=time.time())
    return {}


print(json.dumps(collect(json.load(sys.stdin))))
"""


def _job_dfx_status(job_dict: Mapping[str, Any], job: RemoteJobState, spec: TargetSpec, *,
                    jobs_dir: str | None, pool: RpcConnectionPool, deadline: Deadline,
                    cancel_token: CancellationToken | None) -> dict[str, Any]:
    from mindie_agent.core.dfx_progress import RankHeartbeat, classify_snapshot
    from mindie_agent.core.redact import redact_local

    try:
        remaining = deadline.remaining_s()
        if remaining <= 0:
            raise TimeoutError("No time remaining for the remote DFX probe")
        env = dict(job_dict.get("extra_env") or job_dict.get("env") or ())
        data = run_remote_python_json(
            spec, _REMOTE_DFX_STATUS,
            {"job_id": job.job_id, "jobs_dir": jobs_dir, "job_dir": job_dict.get("job_dir"),
             "dfx_dir": job_dict.get("dfx_dir") or env.get("MINDIE_DFX_DIR"),
             "pid": job.pid, "start_ticks": job.start_ticks, "root": spec.root},
            pool=pool, deadline=Deadline.from_timeout(min(remaining, 2.0)), cancel_token=cancel_token,
        )
        if not data:
            return {}
        status = data["status"]
        stages = status["stage_timings"]
        since = stages[0]["started_at"] if stages else status["last_advance_ts"]
        ranks = {row["rank"]: RankHeartbeat(**row) for row in status["rank_states"]}
        for row in filter(None, data["ranks"]):
            updated_at = row.pop("updated_at", row["last_ack_ts"])
            rank = RankHeartbeat(**row)
            if updated_at >= since and (rank.rank not in ranks or rank.last_ack_ts >= ranks[rank.rank].last_ack_ts):
                ranks[rank.rank] = rank
        result = classify_snapshot(status, tuple(ranks[r] for r in sorted(ranks)), alive=data["alive"], now=data["now"])
    except (TimeoutError, RemoteError, ValueError, KeyError, TypeError) as exc:
        code = exc.code if isinstance(exc, RemoteError) else type(exc).__name__
        message = redact_local(str(exc))[0].redacted_text
        return {"dfx_probe_error": {"error_code": code, "message": message[:240]}}
    return {"dfx_status": {name: result[name] for name in _DFX_STATUS_FIELDS}}


def remote_job(
    req: RemoteJobRequest,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> ToolResult[dict[str, Any]]:
    """[Cohesive-Pipeline] Send job control over the subreaper RPC and project its receipt."""
    grace_ms = int(req.grace_ms) if req.grace_ms is not None else int(SUBREAPER_STOP_GRACE_S * 1000)
    drain_ms = max(int(SUBREAPER_STOP_DRAIN_S * 1000), grace_ms + 3000)
    if req.action is JobAction.STOP:
        default_timeout_s = (drain_ms + SUBREAPER_EXIT_HOOK_TIMEOUT_MS) / 1000 + 10.0
    elif req.action is JobAction.WAIT:
        wait_total_s = (req.wait_ms / 1000.0) if req.wait_ms > 0 else 3600.0
        default_timeout_s = wait_total_s + 30.0
    else:
        default_timeout_s = max(45.0, req.wait_ms / 1000 + 20.0)
    budget = deadline if deadline is not None else Deadline.from_timeout(default_timeout_s)

    with start_span(f"remote.job.{req.action}") as span:
        op_id = span.op_id
        if req.action is JobAction.LIST:
            return _job_list_op(
                req,
                op_id=op_id,
                pool=pool,
                deadline=budget,
                state_dir=state_dir,
                cancel_token=cancel_token,
                subreaper_run_dir=subreaper_run_dir,
                subreaper_jobs_dir=subreaper_jobs_dir,
            )

        if not req.job_id:
            return ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                submission=SubmissionState.NOT_SENT,
                is_error=True,
                exit_code=ExitCode.USAGE_ERROR,
                error_code="missing_job_id",
                message=f"job_id is required for action={req.action!r}",
                reportable=False,
                effect_state=EffectState.NOT_APPLIED,
            )

        try:
            # 0-RTT command_policy guard on interactive stdin!
            if req.action is JobAction.STDIN and req.chars:
                check_command(req.chars, confirm=req.confirm)

            record = load_job_records(state_dir=state_dir).get(req.job_id)
            requested = _resolve_target_arg(req.target) if req.target is not None else None
            if record is not None:
                spec = resolve_job_endpoint(*record, requested=requested)
            else:
                spec = requested if requested is not None else resolve_target(None)
            ep_key = endpoint_key_for_target(spec)
            rpc_pool = ensure_rpc_pool(pool)

            if req.action is JobAction.STATUS:
                resp = _call_subreaper(
                    rpc_pool,
                    spec,
                    "status",
                    {"job_id": req.job_id},
                    lane_control=True,
                    deadline=budget,
                    cancel_token=cancel_token,
                    subreaper_run_dir=subreaper_run_dir,
                    subreaper_jobs_dir=subreaper_jobs_dir,
                )
                if not resp.ok:
                    return result_from_rpc_failure(op_id, resp, "job_status_failed")
                job_dict = resp.result.get("job") or resp.result
                job_state = _parse_job_state(job_dict, default_target_key=ep_key)
                payload = asdict(job_state) | _job_dfx_status(
                    job_dict, job_state, spec, jobs_dir=subreaper_jobs_dir,
                    pool=rpc_pool, deadline=budget, cancel_token=cancel_token,
                )
                tool_res = ToolResult(
                    outcome=OutcomeState.SUCCEEDED,
                    op_id=op_id,
                    payload=payload,
                    submission=SubmissionState.COMMITTED,
                    is_error=False,
                    exit_code=ExitCode.OK,
                    effect_state=EffectState.COMPLETED,
                )
                return _upsert_job_with_honesty(tool_res, job_state, target=spec, state_dir=state_dir)

            if req.action is JobAction.OUTPUT:
                sub_op = "wait_event" if req.wait_ms > 0 else "tail"
                params: dict[str, Any] = {
                    "job_id": req.job_id,
                    "cursor": req.cursor,
                    "tail_lines": req.tail_lines,
                    "filter": req.filter,
                    "full": req.full,
                }
                if req.stderr_cursor is not None:
                    params["stderr_cursor"] = req.stderr_cursor
                if req.wait_ms > 0:
                    params["wait_ms"] = req.wait_ms
                resp = _call_subreaper(
                    rpc_pool,
                    spec,
                    sub_op,
                    params,
                    lane_control=True,
                    deadline=budget,
                    cancel_token=cancel_token,
                    subreaper_run_dir=subreaper_run_dir,
                    subreaper_jobs_dir=subreaper_jobs_dir,
                )
                if not resp.ok:
                    return result_from_rpc_failure(op_id, resp, "job_output_failed")
                chunk = _parse_output_chunk(resp.result)
                return ToolResult(
                    outcome=OutcomeState.SUCCEEDED,
                    op_id=op_id,
                    payload=asdict(chunk),
                    submission=SubmissionState.COMMITTED,
                    is_error=False,
                    exit_code=ExitCode.OK,
                    effect_state=EffectState.COMPLETED,
                )

            if req.action is JobAction.WAIT:
                wait_budget_s = (
                    (req.wait_ms / 1000.0)
                    if req.wait_ms > 0
                    else min(3600.0, max(1.0, budget.remaining_s() - 5.0))
                )
                wait_deadline = min(
                    time.monotonic() + wait_budget_s,
                    time.monotonic() + max(0.5, budget.remaining_s() - 2.0),
                )
                cur_out = req.cursor
                cur_err = req.stderr_cursor
                eff_tail = req.tail_lines if req.tail_lines is not None else 80
                last_chunk: JobOutputChunk | None = None
                stdout_parts: list[str] = []
                stderr_parts: list[str] = []
                stdout_chars = 0
                stderr_chars = 0
                max_accum_chars = 1_048_576
                while True:
                    rem_s = wait_deadline - time.monotonic()
                    if (cancel_token is not None and cancel_token.is_cancelled) or (
                        last_chunk is not None and rem_s <= 0.0
                    ):
                        break
                    slice_ms = min(30_000, max(100, int(max(0.1, rem_s) * 1000)))
                    slice_budget = Deadline.from_timeout(
                        min(max(15.0, slice_ms / 1000.0 + 15.0), max(5.0, budget.remaining_s()))
                    )
                    params = {
                        "job_id": req.job_id,
                        "wait_ms": slice_ms,
                        "cursor": cur_out,
                        "stderr_cursor": cur_err,
                        "tail_lines": eff_tail,
                        "filter": req.filter,
                        "full": req.full,
                        "until_exit": True,
                    }
                    resp = _call_subreaper(
                        rpc_pool,
                        spec,
                        "wait_event",
                        params,
                        lane_control=True,
                        deadline=slice_budget,
                        cancel_token=cancel_token,
                        subreaper_run_dir=subreaper_run_dir,
                        subreaper_jobs_dir=subreaper_jobs_dir,
                    )
                    if not resp.ok:
                        return result_from_rpc_failure(op_id, resp, "job_wait_failed")
                    chunk = _parse_output_chunk(resp.result)
                    if chunk.stdout:
                        stdout_parts.append(chunk.stdout)
                        stdout_chars += len(chunk.stdout)
                        while stdout_chars > max_accum_chars and len(stdout_parts) > 1:
                            stdout_chars -= len(stdout_parts.pop(0))
                    if chunk.stderr:
                        stderr_parts.append(chunk.stderr)
                        stderr_chars += len(chunk.stderr)
                        while stderr_chars > max_accum_chars and len(stderr_parts) > 1:
                            stderr_chars -= len(stderr_parts.pop(0))
                    last_chunk = chunk
                    if chunk.state in _TERMINAL_STATES:
                        job_state = RemoteJobState(
                            job_id=chunk.job_id,
                            target_key=ep_key,
                            state=chunk.state,
                            exit_code=chunk.exit_code,
                            drained_clean=chunk.drained_clean,
                            exit_hooks_receipt=chunk.exit_hooks_receipt,
                        )
                        merged_out = "".join(stdout_parts)
                        merged_err = "".join(stderr_parts)
                        tool_res = ToolResult(
                            outcome=OutcomeState.SUCCEEDED,
                            op_id=op_id,
                            payload={
                                **asdict(chunk),
                                "stdout": merged_out[-max_accum_chars:] if len(merged_out) > max_accum_chars else merged_out,
                                "stderr": merged_err[-max_accum_chars:] if len(merged_err) > max_accum_chars else merged_err,
                                "timed_out": False,
                                "target_key": ep_key,
                            },
                            submission=SubmissionState.COMMITTED,
                            is_error=False,
                            exit_code=ExitCode.OK,
                            effect_state=EffectState.COMPLETED,
                        )
                        return _upsert_job_with_honesty(tool_res, job_state, target=spec, state_dir=state_dir)
                    cur_out = chunk.cursor
                    cur_err = chunk.stderr_cursor
                wakeup = _background_wakeup_fields(
                    req.job_id, req.target if isinstance(req.target, str) else None
                )
                merged_out = "".join(stdout_parts)
                merged_err = "".join(stderr_parts)
                timeout_payload: dict[str, Any] = {
                    **(asdict(last_chunk) if last_chunk is not None else {"job_id": req.job_id, "state": JobLifecycleState.RUNNING.value}),
                    "stdout": merged_out[-max_accum_chars:] if len(merged_out) > max_accum_chars else merged_out,
                    "stderr": merged_err[-max_accum_chars:] if len(merged_err) > max_accum_chars else merged_err,
                    "timed_out": True,
                    "target_key": ep_key,
                    **wakeup,
                }
                return ToolResult(
                    outcome=OutcomeState.FAILED,
                    op_id=op_id,
                    payload=timeout_payload,
                    submission=SubmissionState.COMMITTED,
                    is_error=True,
                    exit_code=ExitCode.UNCERTAIN,
                    error_code="job_wait_timeout",
                    message=(
                        f"Timed out waiting for remote job {req.job_id!r} "
                        f"(still {timeout_payload.get('state', 'running')})."
                    ),
                    reportable=False,
                    effect_state=EffectState.UNKNOWN,
                    reconcile_command=str(wakeup["wait_command"]),
                )

            if req.action is JobAction.STDIN:
                resp = _call_subreaper(
                    rpc_pool,
                    spec,
                    "stdin",
                    {
                        "job_id": req.job_id,
                        "chars": req.chars or "",
                        "eof": req.eof,
                        "confirm": req.confirm,
                    },
                    lane_control=True,
                    deadline=budget,
                    cancel_token=cancel_token,
                    subreaper_run_dir=subreaper_run_dir,
                    subreaper_jobs_dir=subreaper_jobs_dir,
                )
                if not resp.ok:
                    return result_from_rpc_failure(op_id, resp, "job_stdin_failed")
                return ToolResult(
                    outcome=OutcomeState.SUCCEEDED,
                    op_id=op_id,
                    payload=dict(resp.result),
                    submission=SubmissionState.COMMITTED,
                    is_error=False,
                    exit_code=ExitCode.OK,
                    effect_state=EffectState.COMPLETED,
                )

            # JobAction.STOP
            resp = _call_subreaper(
                rpc_pool,
                spec,
                "stop",
                {"job_id": req.job_id, "grace_ms": grace_ms, "drain_ms": drain_ms},
                lane_control=True,
                deadline=budget,
                cancel_token=cancel_token,
                subreaper_run_dir=subreaper_run_dir,
                subreaper_jobs_dir=subreaper_jobs_dir,
            )
            if not resp.ok:
                return result_from_rpc_failure(op_id, resp, "job_stop_failed")
            job_dict = resp.result.get("job") or resp.result
            job_state = _parse_job_state(job_dict, default_target_key=ep_key)
            tool_res = ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=asdict(job_state),
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
            return _upsert_job_with_honesty(tool_res, job_state, target=spec, state_dir=state_dir)
        except RemoteError as exc:
            return result_from_remote_error(op_id, exc)


def _host_target_for_docker_lease(spec: TargetSpec) -> TargetSpec:
    """Strip Docker container wrapper so HostQueue gate & lease anchor run on the host."""
    return replace(
        spec,
        container_mode=ContainerMode.NONE,
        container_name=None,
        container_id=None,
        default_python=None,
    )


def _journal_acknowledged_job(
    job: RemoteJobState, target: TargetSpec, *, state_dir: Path | None,
) -> RemoteJobState:
    try:
        upsert_job_state(job, target=target, state_dir=state_dir)
    except TimeoutError:
        raise
    except (OSError, RemoteError, StateCorruptError, LockContentionError, ValueError) as exc:
        warning = f"Remote job {job.job_id!r} acknowledged, but its local journal update failed: {exc}"
        record_degraded("remote_job_journal_unconfirmed", warning)
        return replace(job, stale_warning=warning)
    return job


def prepare_gated_job(
    target: str | TargetSpec | None,
    spec: SubreaperStartSpec,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> RemoteJobState:
    """Two-phase gated job Phase 1: register `prepared` job and pre-allocate non-unlinked lock_path."""
    check_command(spec.command, confirm=False)
    orig_target_spec = _resolve_target_arg(target)
    container_name = spec.container_name
    container_id = spec.container_id
    container_cwd = spec.container_cwd

    if orig_target_spec.container_mode is ContainerMode.DOCKER_EXEC and (
        spec.lease_attachment is not None or container_name is not None or container_id is not None
    ):
        target_spec = _host_target_for_docker_lease(orig_target_spec)
        container_name = container_name or orig_target_spec.container_name
        container_id = container_id or orig_target_spec.container_id
        if container_cwd is None:
            container_cwd = validate_remote_path(
                spec.cwd,
                root=orig_target_spec.root,
                cwd=orig_target_spec.cwd,
            )
        norm_cwd = "/tmp"
    else:
        target_spec = orig_target_spec
        norm_cwd = validate_remote_path(spec.cwd, root=target_spec.root, cwd=target_spec.cwd)
        if container_cwd is not None:
            container_cwd = validate_remote_path(
                container_cwd,
                root=orig_target_spec.root,
                cwd=orig_target_spec.cwd,
            )

    ep_key = endpoint_key_for_target(target_spec)
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    rpc_pool = ensure_rpc_pool(pool)

    prepare_payload: dict[str, Any] = {
        "job_id": spec.job_id,
        "command": spec.command,
        "cwd": norm_cwd,
        "yield_ms": spec.yield_ms,
        "timeout_ms": spec.timeout_ms,
        "tty": spec.tty,
        "interactive": spec.interactive,
        "runtime_env_file": spec.runtime_env_file or orig_target_spec.runtime_env_file,
        "extra_env": [list(pair) for pair in spec.extra_env],
        "max_log_bytes": spec.max_log_bytes,
        "gated": True,
        "gate_deadline_s": spec.gate_deadline_s,
        "lease_attachment": _serialize_lease_attachment(spec.lease_attachment),
        "exit_hooks": [_serialize_exit_hook(h) for h in spec.exit_hooks],
        "description": spec.description,
        "target_key": ep_key,
    }
    if container_name is not None:
        prepare_payload["container_name"] = container_name
    if container_id is not None:
        prepare_payload["container_id"] = container_id
    if container_cwd is not None:
        prepare_payload["container_cwd"] = container_cwd

    resp = _call_subreaper(
        rpc_pool,
        target_spec,
        "prepare",
        prepare_payload,
        lane_control=True,
        deadline=budget,
        subreaper_run_dir=subreaper_run_dir,
        subreaper_jobs_dir=subreaper_jobs_dir,
    )
    if not resp.ok:
        raise RemoteError(
            resp.error_code or "prepare_gated_job_failed",
            resp.error_message or f"Failed to prepare gated job {spec.job_id}",
            submission_state=resp.submission_state,
            details=resp.error_details,
        )
    job_state = _parse_job_state(
        {"job_id": spec.job_id, "state": "prepared", **resp.result},
        default_target_key=ep_key,
    )
    return _journal_acknowledged_job(job_state, target_spec, state_dir=state_dir)


def go_gated_job(
    target: str | TargetSpec | None,
    job_id: str,
    *,
    extra_env: tuple[tuple[str, str], ...] = (),
    lease_attachment: LeaseAttachment | None = None,
    exit_hooks: tuple[SubreaperExitHook, ...] = (),
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> RemoteJobState:
    """Two-phase gated job Phase 2: lock job, inject lease env/heartbeat/exit_hooks, and launch."""
    target_spec = _resolve_target_arg(target)
    if target_spec.container_mode is ContainerMode.DOCKER_EXEC and lease_attachment is not None:
        target_spec = _host_target_for_docker_lease(target_spec)
    ep_key = endpoint_key_for_target(target_spec)
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    rpc_pool = ensure_rpc_pool(pool)

    resp = _call_subreaper(
        rpc_pool,
        target_spec,
        "go",
        {
            "job_id": job_id,
            "extra_env": [list(pair) for pair in extra_env],
            "lease_attachment": _serialize_lease_attachment(lease_attachment),
            "exit_hooks": [_serialize_exit_hook(h) for h in exit_hooks],
        },
        lane_control=True,
        deadline=budget,
        subreaper_run_dir=subreaper_run_dir,
        subreaper_jobs_dir=subreaper_jobs_dir,
    )
    if not resp.ok:
        raise RemoteError(
            resp.error_code or "go_gated_job_failed",
            resp.error_message or f"Failed to start gated job {job_id}",
            submission_state=resp.submission_state,
            details=resp.error_details,
        )
    job_state = _parse_job_state(resp.result, default_target_key=ep_key)
    return _journal_acknowledged_job(job_state, target_spec, state_dir=state_dir)


def stop_remote_job(
    target: str | TargetSpec | None,
    job_id: str,
    *,
    grace_ms: int = 10_000,
    drain_ms: int = 15_000,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    state_dir: Path | None = None,
    subreaper_run_dir: str | None = None,
    subreaper_jobs_dir: str | None = None,
) -> RemoteJobState:
    """Stop remote job with full descendant /proc drain and offline-safe exit_hooks receipt."""
    target_spec = _resolve_target_arg(target)
    ep_key = endpoint_key_for_target(target_spec)
    eff_drain_ms = max(int(drain_ms), int(grace_ms) + 3000)
    # Principle 15: enforce outer margin >= inner drain + exit_hook budget + grace.
    min_outer_s = ((eff_drain_ms + SUBREAPER_EXIT_HOOK_TIMEOUT_MS) / 1000.0) + 10.0
    budget = deadline if deadline is not None else Deadline.from_timeout(min_outer_s)
    rpc_pool = ensure_rpc_pool(pool)

    resp = _call_subreaper(
        rpc_pool,
        target_spec,
        "stop",
        {"job_id": job_id, "grace_ms": int(grace_ms), "drain_ms": eff_drain_ms},
        lane_control=True,
        deadline=budget,
        subreaper_run_dir=subreaper_run_dir,
        subreaper_jobs_dir=subreaper_jobs_dir,
    )
    if not resp.ok:
        raise RemoteError(
            resp.error_code or "stop_remote_job_failed",
            resp.error_message or f"Failed to stop remote job {job_id}",
            submission_state=resp.submission_state,
            details=resp.error_details,
        )
    job_dict = resp.result.get("job") or resp.result
    job_state = _parse_job_state(job_dict, default_target_key=ep_key)
    return _journal_acknowledged_job(job_state, target_spec, state_dir=state_dir)


def diagnose_remote_connection(
    target: str | TargetSpec | None = None,
    *,
    timeout_s: float = 15.0,
) -> SshDiagnoseReport:
    """Run read-only two-stage SSH diagnostics (55% mux -> >=40% & >=2s triple-no-mux)."""
    spec = _resolve_target_arg(target)
    return diagnose_connection(spec, timeout_s=timeout_s)


def remote_probe(
    target: str | TargetSpec | None = None,
    *,
    python_candidates: tuple[str, ...] = (),
    required_distributions: tuple[str, ...] = (),
    diagnose_connection_on_error: bool = False,
    diagnose_connection: bool = False,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    cancel_token: CancellationToken | None = None,
) -> RemoteProbeResult:
    """4-way concurrent early-stop import-free Python & environment discovery on remote target."""
    spec = _resolve_target_arg(target)
    ep_key = endpoint_key_for_target(spec)
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    rpc_pool = ensure_rpc_pool(pool)

    try:
        resp = rpc_pool.call_builtin(
            spec,
            "probe",
            {
                "python_candidates": list(python_candidates),
                "required_distributions": list(required_distributions),
            },
            deadline=budget,
            cancel_token=cancel_token,
        )
    except RemoteError as exc:
        if diagnose_connection or diagnose_connection_on_error:
            diag = diagnose_remote_connection(spec, timeout_s=min(15.0, max(3.0, budget.remaining_s())))
            raise RemoteError(
                exc.code,
                f"{exc.message} (diagnose: {diag.diagnosis})",
                submission_state=exc.submission_state,
                details={**exc.details, "ssh_diagnose": asdict(diag)},
            ) from exc
        raise

    if not resp.ok:
        raise RemoteError(
            resp.error_code or "remote_probe_failed",
            resp.error_message or f"Probe failed on {ep_key}",
            submission_state=resp.submission_state,
            details=resp.error_details,
        )

    res = resp.result
    raw_status = str(res.get("status") or "unavailable")
    status = raw_status if raw_status in ("selected", "ambiguous", "unavailable", "incomplete") else "unavailable"
    editable = tuple(
        (str(pair[0]), str(pair[1]))
        for pair in (res.get("editable_roots") or ())
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    )
    cands = tuple(dict(c) for c in (res.get("candidates") or ()) if isinstance(c, dict))
    return RemoteProbeResult(
        target_key=ep_key,
        status=status,  # type: ignore[arg-type]
        selected_python=str(res["selected_python"]) if res.get("selected_python") else None,
        python_version=str(res["python_version"]) if res.get("python_version") else None,
        editable_roots=editable,
        candidates=cands,
        os_release=str(res["os_release"]) if res.get("os_release") else None,
        arch=str(res["arch"]) if res.get("arch") else None,
        hostname=str(res["hostname"]) if res.get("hostname") else None,
        elapsed_ms=float(res.get("elapsed_ms", 0.0)),
    )


def dispatch_remote_admin(
    action: str,
    target: str | None = None,
    args: dict[str, Any] | None = None,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
) -> ToolResult[dict[str, Any]]:
    """Optional restricted admin dispatcher (strictly forbids `auth setup` and plaintext passwords)."""
    op_id = generate_op_id()
    params = dict(args or {})
    if action not in REMOTE_ADMIN_ALLOWED_ACTIONS:
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="remote_admin_action_denied",
            message=(
                f"Action {action!r} is not permitted via remote_admin "
                f"(allowed: {sorted(REMOTE_ADMIN_ALLOWED_ACTIONS)})"
            ),
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )
    if any("password" in k.lower() or "secret" in k.lower() for k in params):
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="remote_admin_secret_forbidden",
            message="Plaintext password/secret arguments are strictly forbidden in remote_admin",
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )

    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    try:
        if action == "auth_status":
            return ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=auth_status(target),
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
        if action == "probe":
            probe_res = remote_probe(
                target,
                python_candidates=tuple(str(x) for x in (params.get("python_candidates") or ())),
                required_distributions=tuple(str(x) for x in (params.get("required_distributions") or ())),
                pool=pool,
                deadline=budget,
            )
            return ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=asdict(probe_res),
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )

        spec = resolve_target(target)
        rpc_pool = ensure_rpc_pool(pool)
        if action == "artifact_manifest":
            man = artifact_manifest(spec, str(params["remote_path"]), pool=rpc_pool, deadline=budget)
            return ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=asdict(man),
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
        if action == "artifact_pull":
            pulled = artifact_pull(
                spec,
                str(params["remote_path"]),
                str(params["local_path"]),
                overwrite=bool(params.get("overwrite", False)),
                pool=rpc_pool,
                deadline=budget,
            )
            return ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=asdict(pulled),
                submission=SubmissionState.COMMITTED,
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
        pushed = artifact_push(
            spec,
            str(params["local_path"]),
            str(params["remote_path"]),
            overwrite=bool(params.get("overwrite", True)),
            pool=rpc_pool,
            deadline=budget,
        )
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload={"results": [asdict(r) for r in pushed]},
            submission=SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            effect_state=EffectState.COMPLETED,
        )
    except RemoteError as exc:
        return result_from_remote_error(op_id, exc)
    except KeyError as exc:
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="missing_required_arg",
            message=f"Missing required argument for remote_admin {action!r}: {exc}",
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )


_REMOTE_PYTHON_JSON_MAX_STDOUT_BYTES = 512 * 1024
_REMOTE_PYTHON_JSON_ENVELOPE_SCHEMA = "mindie-remote-payload/1"

_REMOTE_PYTHON_JSON_HARNESS = (
    "import io, json, sys\n"
    "__orig_stdin = sys.stdin\n"
    "sys.stdin = io.StringIO(json.dumps(ARGS.get('payload') or {}, ensure_ascii=False))\n"
    "try:\n"
    "    exec(compile(ARGS['script'], '<remote_python_json>', 'exec'), {'__name__': '__main__'})\n"
    "finally:\n"
    "    sys.stdin = __orig_stdin\n"
)


def run_remote_python_json(
    target: str | TargetSpec,
    script: str,
    payload: Mapping[str, Any] | None = None,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
    cancel_token: CancellationToken | None = None,
    max_stdout_bytes: int = _REMOTE_PYTHON_JSON_MAX_STDOUT_BYTES,
) -> dict[str, Any]:
    """Execute a self-contained stdin-JSON->stdout-JSON `python3 -I` script on `target` via MDRP v2."""
    spec = target if isinstance(target, TargetSpec) else resolve_target(target)
    rpc_pool = ensure_rpc_pool(pool)
    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    resp = rpc_pool.call_python(
        spec,
        _REMOTE_PYTHON_JSON_HARNESS,
        args={"script": script, "payload": dict(payload or {})},
        deadline=budget,
        cancel_token=cancel_token,
    )
    if not resp.ok:
        raise RemoteError(
            resp.error_code or "remote_python_failed",
            resp.error_message or "Remote Python RPC execution failed",
            submission_state=SubmissionState.COMMITTED,
        )
    exit_code = int(resp.result.get("exit_code", 1))
    stdout = str(resp.result.get("stdout", ""))
    stderr = str(resp.result.get("stderr", ""))
    stdout_truncated = bool(resp.result.get("stdout_truncated", False))
    if stdout_truncated or len(stdout.encode("utf-8")) > max_stdout_bytes:
        raise RemoteError(
            "remote_python_stdout_too_large",
            f"Remote Python stdout exceeded cap ({max_stdout_bytes} bytes)",
            submission_state=SubmissionState.COMMITTED,
            details={"max_stdout_bytes": max_stdout_bytes},
        )
    if exit_code != 0:
        detail = stderr.strip() or stdout.strip() or f"exit_code={exit_code}"
        raise RemoteError(
            "remote_python_nonzero_exit",
            f"Remote Python script exited with code {exit_code}: {detail}",
            submission_state=SubmissionState.COMMITTED,
            details={"exit_code": exit_code, "stderr": stderr},
        )
    raw = stdout.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RemoteError(
            "remote_python_invalid_json",
            f"Remote Python script did not emit valid JSON: {exc}",
            submission_state=SubmissionState.COMMITTED,
            details={"stdout": raw[:512], "stderr": stderr[:512]},
        ) from exc
    if not isinstance(parsed, dict):
        raise RemoteError(
            "remote_python_non_object_json",
            f"Remote Python script emitted {type(parsed).__name__}, expected JSON object",
            submission_state=SubmissionState.COMMITTED,
        )
    schema_tag = parsed.get("schema") or parsed.get("schema_version")
    if schema_tag == _REMOTE_PYTHON_JSON_ENVELOPE_SCHEMA:
        if parsed.get("ok") is False:
            raise RemoteError(
                str(parsed.get("error_code") or "remote_payload_error"),
                str(parsed.get("message") or parsed.get("error") or "Remote payload failed"),
                submission_state=SubmissionState.COMMITTED,
                details=parsed,
            )
        inner = parsed.get("payload")
        if isinstance(inner, dict):
            return inner
    return parsed
