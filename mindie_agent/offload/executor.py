# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] T0-T3 offloaded execution engine: /dev/shm trap runner, Zero-Raw-Pull guard, T3 subreaper submitter, and Wheel/full-tree sync.

[Invariants]
- Zero direct subprocess.* or os.system/popen calls; local commands route solely through core.process.run_owned().
- T1/T2 remote CPU jobs always execute under /dev/shm/mindie-sim-<id> (auto-falling back to /tmp when /dev/shm
  free space < max(2 GiB, 0.5 GiB * jobs)) with `trap cleanup EXIT INT TERM HUP` and verified shm_cleaned receipt.
- T2 Zero-Raw-Pull forbids pulling raw profiling trace files/dirs and caps returned summary payload <= max_return_bytes.
- T3 jobs submit through remote subreaper_daemon two-phase prepare/go with hostqueue_release SubreaperExitHook.
- Wheel sync supports already_compatible, standard pure-Python .whl + SHA-256 verification, and offline no-pip
  recursive full-package-tree tar.gz staging (zero manual whitelist) with <1s isolated import smoke (blocking
  mindie_sim for mindie-profiler).
- Zero imports of torch, torch_npu, mcp, knowledge, diagnostics, debugger, install, or exp.
[Timeouts & Locks] Enforces Deadline.assert_budget_invariant; T3 subreaper STOP_DRAIN (15s) >= STOP_GRACE (10s) + 3s.
[Side-Effect Policy] Explicit cleanup for all temporary archives; atomic directory publication on remote staging.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import posixpath
import re
import shlex
import sys
import tarfile
import tempfile
import time
import tomllib
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from mindie_agent.coord.api import (
    DEFAULT_HOST_STATE_DIR,
    STOP_DRAIN_S,
    STOP_GRACE_S,
    LeaseReceipt,
)
from mindie_agent.coord.fleet_probe import probe_hosts, recommend_capacity
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    remote_db_path,
    remote_script_path,
)
from mindie_agent.coord.lease_index import lookup_lease_entry
from mindie_agent.coord.machines import MachinesRegistry, load_machines
from mindie_agent.core.api import (
    Deadline,
    DegradedReason,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    ProcessSpec,
    StateCorruptError,
    ToolResult,
    atomic_write_bytes,
    atomic_write_text,
    check_version_specifier,
    record_degraded,
    redact_local,
    run_owned,
)
from mindie_agent.core.dfx_trace import (
    CHILD_ERROR_SCHEMA,
    DFX_TRACE_SENTINEL,
    parse_dfx_trace_sentinel,
)
from mindie_agent.core.io import sha256_file
from mindie_agent.core.task_target import TASK_TARGET_ENV, resolve_task_target
from mindie_agent.offload.api import (
    OffloadDecision,
    OffloadPolicy,
    OffloadReceipt,
    SyncPackageName,
    WheelSyncReceipt,
    WorkloadTier,
)
from mindie_agent.offload.lease_execution import execute_with_auto_lease as execute_with_auto_lease
from mindie_agent.offload.router import require_remote_t3_target
from mindie_agent.offload.router import route_workload as route_workload
from mindie_agent.remote.api import (
    JobAction,
    JobLifecycleState,
    LeaseAttachment,
    RemoteBashRequest,
    RemoteError,
    RemoteJobRequest,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.artifact_stream import ArtifactPushResult, artifact_push
from mindie_agent.remote.ops_exec import (
    go_gated_job,
    prepare_gated_job,
    remote_bash,
    remote_job,
)
from mindie_agent.remote.target import resolve_target

__all__ = (
    "AGENT_SMOKE_MODULES",
    "MIN_REMOTE_PYTHON_VERSION",
    "PROFILER_SMOKE_MODULES",
    "RAW_TRACE_FORBIDDEN_PATTERNS",
    "SIM_SMOKE_MODULES",
    "RemoteExecResult",
    "RemotePythonProbe",
    "WheelSyncError",
    "ZeroRawPullError",
    "build_full_package_tarball",
    "build_isolated_smoke_command",
    "build_pure_python_wheel",
    "build_shm_wrapped_command",
    "build_t3_exit_hook",
    "build_t3_start_spec",
    "detect_missing_external_package",
    "discover_remote_python",
    "enforce_zero_raw_pull_guard",
    "ensure_remote_package",
    "require_success_json",
    "execute_offloaded",
    "execute_with_auto_lease",
    "is_local_external_module_installed",
    "missing_external_package_remediation",
    "parse_shm_cleaned_sentinel",
    "submit_t3_background_job",
    "sync_remote_package",
    "validate_zero_raw_pull_transfer",
)

MIN_REMOTE_PYTHON_VERSION: tuple[int, int] = (3, 11)

UNIFIED_PACKAGE_NAME: SyncPackageName = "mindie-agent"
UNIFIED_BUNDLE_PACKAGES: tuple[str, ...] = (
    "mindie_agent",
    "mindie_profiler",
    "mindie_sim",
)
_RUNTIME_DEP_IMPORT_MAP: dict[str, str] = {
    "pyyaml": "yaml",
    "packaging": "packaging",
}
_NATIVE_EXT_SUFFIXES: frozenset[str] = frozenset({".so", ".pyd", ".dll", ".dylib"})
_MINDIE_BUILD_DIGEST_FILENAME: str = "MINDIE_BUILD_DIGEST"
_VENV_DIGEST_STAMP_FILENAME: str = ".mindie-build-digest"
_SIM_BOOTSTRAP = "mindie_agent.sim.bootstrap"
_TERMINAL_JOB_STATES: frozenset[str] = frozenset(
    {
        JobLifecycleState.COMPLETED.value,
        JobLifecycleState.FAILED.value,
        JobLifecycleState.KILLED.value,
    }
)
_MAX_BG_CAPTURE_CHARS: int = 16 * 1024 * 1024

AGENT_SMOKE_MODULES: tuple[str, ...] = (
    "mindie_agent",
    "mindie_agent.core",
)

PROFILER_SMOKE_MODULES: tuple[str, ...] = (
    "mindie_agent.profiler",
    'mindie_agent.contracts',
    'mindie_agent.profiler.bench',
    'mindie_agent.profiler.bench.operators',
    'mindie_agent.profiler.bench.observations',
    'mindie_agent.profiler.abi.op_api_registry',
)

SIM_SMOKE_MODULES: tuple[str, ...] = (
    "mindie_agent.sim",
    'mindie_agent.sim.api',
    'mindie_agent.sim.runtime_advisor',
)

RAW_TRACE_FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|/)(?:PROF_[^/]+|ascend_profiler_output|msprof[^/]*)(?:/|$)", re.IGNORECASE),
    re.compile(r"\.(?:db|sqlite|sqlite3|db-wal|db-shm)$", re.IGNORECASE),
    re.compile(r"(?:^|/)trace_view\.json$", re.IGNORECASE),
    re.compile(r"(?:^|/)kernel_details\.csv$", re.IGNORECASE),
    re.compile(r"(?:^|/)op_summary[^/]*\.csv$", re.IGNORECASE),
    re.compile(r"(?:^|/)communication\.json$", re.IGNORECASE),
)

_SHM_SENTINEL_RE = re.compile(r"(?:^|\n)__MINDIE_SHM_CLEANED__=([01])\s*$")
_EXTERNAL_MODULE_TO_PACKAGE: dict[str, str] = {
    "mindie_agent.sim": "mindie-sim",
    "mindie_agent.profiler": "mindie-profiler",
    "mindie_sim": "mindie-sim",
    "mindie_profiler": "mindie-profiler",
    "mindie_agent": "mindie-agent",
}
_MISSING_EXTERNAL_MODULE_RE = re.compile(
    r"""No module named ['"]?(mindie_agent\.sim|mindie_agent\.profiler|mindie_sim|mindie_profiler|mindie_agent)(?:['"\s.:]|$)""",
    re.IGNORECASE,
)
_PY39_SYNTAX_RE = re.compile(
    r"unsupported operand type\(s\) for \||Future feature annotations|SyntaxError",
    re.IGNORECASE,
)
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "dist", "build"}
)
_SKIP_FILE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".ds_store"})
_HASH_CHUNK: int = 65_536


class ZeroRawPullError(MindieCoreError):
    """Raised when a T2 profiler operation attempts to pull raw trace data or exceeds return bounds."""

    def __init__(self, message: str, *, error_code: str = "ZERO_RAW_PULL_VIOLATION") -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                "Analyze raw profiling directories in-place on the remote host and return only "
                "compact summary JSON (<=35 KiB)."
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
        )


class WheelSyncError(MindieCoreError):
    """Raised when remote pure-Python wheel sync or offline full-tree staging fails verification."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "WHEEL_SYNC_FAILED",
        remediation: str | None = None,
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                remediation
                if remediation is not None
                else "Verify remote Python environment, wheel SHA-256, and isolated import smoke."
            ),
            reportable=False,
            exit_code=exit_code,
        )


@dataclass(frozen=True, slots=True)
class RemotePythonProbe:
    """Result of probing a remote Linux/Ascend host for a Python >= 3.11 interpreter."""

    python_bin: str | None
    version: str | None
    version_tuple: tuple[int, ...] | None
    fallback_bin: str | None = None
    fallback_version: str | None = None
    meets_min_version: bool = False
    checked: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteExecResult:
    """Normalized output from remote command execution (real remote_bash or injected test runner)."""

    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: int = 0
    peak_rss_mib: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    status: str | None = None
    job_id: str | None = None
    target_host: str | None = None
    target_key: str | None = None
    job_state: str | None = None
    job_pid: int | None = None
    reconcile_command: str | None = None

    def reconcile_handle(self) -> dict[str, Any] | None:
        """Return structured host/job handle metadata for reconciling a backgrounded/unknown job."""
        if not self.job_id and self.status != "unknown":
            return None
        return {
            "status": self.status or ("completed" if self.ok else "failed"),
            "job_id": self.job_id,
            "target_host": self.target_host,
            "target_key": self.target_key,
            "job_state": self.job_state,
            "job_pid": self.job_pid,
            "reconcile_command": self.reconcile_command,
        }


RemoteRunnerFn = Callable[[str, str, str | None, float], RemoteExecResult]
PushFileFn = Callable[[str, Path, str], ArtifactPushResult | tuple[ArtifactPushResult, ...]]
PrepareGatedFn = Callable[[str | TargetSpec, SubreaperStartSpec], RemoteJobState]
GoGatedFn = Callable[
    [str | TargetSpec, str, tuple[tuple[str, str], ...], LeaseAttachment | None, tuple[SubreaperExitHook, ...]],
    RemoteJobState,
]


def _extract_run_id(remote_workdir: str | None) -> str:
    if remote_workdir:
        base = posixpath.basename(remote_workdir.rstrip("/"))
        for prefix in ("mindie-sim-", "mindie-work-"):
            if base.startswith(prefix) and len(base) > len(prefix):
                return base[len(prefix) :]
    return uuid.uuid4().hex[:8]


def build_shm_wrapped_command(
    command: str,
    *,
    run_id: str | None = None,
    resolved_jobs: int = 1,
    env_overrides: Sequence[tuple[str, str]] = (),
) -> tuple[str, str]:
    """Wrap a remote T1/T2 CPU command in /dev/shm/mindie-sim-<id> with trap cleanup & /tmp fallback.

    Returns ``(wrapped_shell_script, expected_primary_workdir)``.
    Automatically falls back to ``/tmp/mindie-sim-<id>`` if ``/dev/shm`` free space is below
    ``max(2 GiB, 0.5 GiB * resolved_jobs)``.
    """
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "", (run_id or uuid.uuid4().hex[:8])) or uuid.uuid4().hex[:8]
    primary_dir = f"/dev/shm/mindie-sim-{safe_run_id}"
    need_gib = max(2.0, 0.5 * max(1, resolved_jobs))
    need_kb = int(need_gib * 1024 * 1024)

    env_lines = [f"export {k}={shlex.quote(v)}" for k, v in env_overrides]
    env_block = "\n".join(env_lines)
    if env_block:
        env_block += "\n"

    script = (
        "set -eu\n"
        f"MINDIE_RUN_ID={shlex.quote(safe_run_id)}\n"
        'WORK_DIR="/tmp/mindie-sim-${MINDIE_RUN_ID}"\n'
        f"_MINDIE_NEED_KB={need_kb}\n"
        'if [ -d /dev/shm ] && _MINDIE_SHM_DF=$(LC_ALL=C df -Pk /dev/shm) &&\n'
        '   awk -v need="${_MINDIE_NEED_KB}" \'NR == 2 && $4 ~ /^[0-9]+$/ && $4 >= need { enough = 1 }\n'
        '       END { exit !enough }\' <<EOF\n'
        "${_MINDIE_SHM_DF}\n"
        "EOF\n"
        "then\n"
        '  WORK_DIR="/dev/shm/mindie-sim-${MINDIE_RUN_ID}"\n'
        "fi\n"
        'cleanup() { rm -rf -- "${WORK_DIR}"; }\n'
        "trap cleanup 0\n"
        "trap 'exit 129' HUP\n"
        "trap 'exit 130' INT\n"
        "trap 'exit 143' TERM\n"
        'mkdir -p -- "${WORK_DIR}"\n'
        'export MINDIE_WORK_DIR="${WORK_DIR}"\n'
        'export TMPDIR="${WORK_DIR}"\n'
        f"{env_block}"
        "set +e\n"
        "(\n"
        "  set -e\n"
        '  cd "${WORK_DIR}"\n'
        f"  {command}\n"
        ")\n"
        "_MINDIE_RC=$?\n"
        "set -e\n"
        'if cleanup && test ! -e "${WORK_DIR}"; then\n'
        "  trap - 0\n"
        "  printf '\\n__MINDIE_SHM_CLEANED__=1\\n' >&2\n"
        "else\n"
        "  printf '\\n__MINDIE_SHM_CLEANED__=0\\n' >&2\n"
        '  if [ "${_MINDIE_RC}" -eq 0 ]; then _MINDIE_RC=1; fi\n'
        "fi\n"
        'exit "${_MINDIE_RC}"\n'
    )
    return script, primary_dir


def parse_shm_cleaned_sentinel(stderr: str) -> tuple[bool | None, str]:
    """Extract and strip the __MINDIE_SHM_CLEANED__={0|1} verification marker from stderr."""
    match = _SHM_SENTINEL_RE.search(stderr)
    if match is None:
        return None, stderr
    cleaned = match.group(1) == "1"
    stripped = stderr[: match.start()] + stderr[match.end() :]
    return cleaned, stripped


def validate_zero_raw_pull_transfer(remote_path: str, *, payload_bytes: int | None = None, max_return_bytes: int = 35_840) -> None:
    """Reject any attempt to pull raw profiler trace artifacts back to the local machine."""
    normalized = remote_path.replace("\\", "/").strip()
    for pat in RAW_TRACE_FORBIDDEN_PATTERNS:
        if pat.search(normalized):
            raise ZeroRawPullError(
                f"Zero-Raw-Pull forbids transferring raw trace artifact {remote_path!r} to local host.",
                error_code="ZERO_RAW_PULL_FORBIDDEN_ARTIFACT",
            )
    if payload_bytes is not None and payload_bytes > max_return_bytes:
        raise ZeroRawPullError(
            f"Zero-Raw-Pull payload {payload_bytes} bytes exceeds summary ceiling {max_return_bytes} bytes.",
            error_code="ZERO_RAW_PULL_EXCEEDED",
        )


def require_success_json(receipt: OffloadReceipt) -> Mapping[str, object]:
    """Reject failed or absent remote results before any local handoff."""
    from mindie_agent.core.cli_kit import normalize_exit_code

    payload = receipt.parsed_json
    if receipt.outcome is OutcomeState.SUCCEEDED and receipt.exit_code == 0 and isinstance(payload, Mapping):
        return payload
    # The diagnostic sentinel can precede a traceback. The redacted tail keeps both sides of it.
    message = receipt.error_message
    worker_reported = bool(receipt.child_trace_json)
    if not message or DFX_TRACE_SENTINEL in message:
        message = receipt.stderr_tail
    if isinstance(payload, Mapping) and isinstance(payload.get("message"), str):
        message = payload["message"]
    if message:
        message = message.strip()
        if message.startswith("{"):
            try:
                child = json.loads(message)
            except json.JSONDecodeError as exc:
                message = f"Malformed worker error ({exc}): {message}"
            else:
                if (isinstance(child, dict) and child.get("schema") == CHILD_ERROR_SCHEMA
                        and isinstance(child.get("message"), str)):
                    message = child["message"]
                    worker_reported = worker_reported or child.get("exit_code") == receipt.exit_code
    if receipt.outcome is OutcomeState.UNKNOWN and receipt.remote_job_id:
        message = f"Check remote job {receipt.remote_job_id} before retrying. {message or 'Worker state unknown'}"
    code = receipt.error_code
    if worker_reported and receipt.exit_code == ExitCode.USAGE_ERROR and code in (None, "NONZERO_EXIT"):
        code = "OFFLOAD_WORKER_USAGE_ERROR"
    raise MindieCoreError(
        message or "Worker did not return a successful JSON summary",
        error_code=code or "OFFLOAD_RESULT_INVALID",
        exit_code=ExitCode(normalize_exit_code(receipt.exit_code)) if receipt.exit_code else ExitCode.RUNTIME_ERROR,
    )


def enforce_zero_raw_pull_guard(
    stdout_bytes: bytes,
    *,
    max_return_bytes: int = 35_840,
    require_json_summary: bool = True,
) -> dict[str, Any] | None:
    """Enforce T2 Zero-Raw-Pull response ceiling (<=35 KiB) and verify compact JSON summary."""
    size = len(stdout_bytes)
    if size > max_return_bytes:
        raise ZeroRawPullError(
            f"T2 Zero-Raw-Pull returned {size} bytes, exceeding hard cap {max_return_bytes} bytes.",
            error_code="ZERO_RAW_PULL_EXCEEDED",
        )
    if not require_json_summary:
        return None
    text = stdout_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ZeroRawPullError(
            "T2 Zero-Raw-Pull requires structured summary JSON, got empty stdout.",
            error_code="ZERO_RAW_PULL_EMPTY",
        )
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ZeroRawPullError(
            f"T2 Zero-Raw-Pull requires structured summary JSON, got non-JSON output: {exc}",
            error_code="ZERO_RAW_PULL_NON_JSON",
        ) from exc
    if not isinstance(parsed, dict):
        raise ZeroRawPullError(
            f"T2 Zero-Raw-Pull summary must be a JSON object, got {type(parsed).__name__}",
            error_code="ZERO_RAW_PULL_NON_OBJECT",
        )
    if "traceEvents" in parsed:
        raise ZeroRawPullError(
            "T2 Zero-Raw-Pull forbids returning raw Chrome traceEvents payloads.",
            error_code="ZERO_RAW_PULL_RAW_TRACE",
        )
    return parsed


def build_t3_exit_hook(
    decision: OffloadDecision,
    *,
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
) -> SubreaperExitHook:
    """Construct the offline-safe hostqueue_release SubreaperExitHook from a T3 OffloadDecision."""
    if decision.tier is not WorkloadTier.T3 or decision.lease_injection is None:
        raise MindieCoreError(
            "build_t3_exit_hook requires a T3 OffloadDecision with LeaseEnvInjection",
            error_code="INVALID_T3_DECISION",
            exit_code=ExitCode.USAGE_ERROR,
        )
    inj = decision.lease_injection
    return SubreaperExitHook(
        hook_id=f"hq-{inj.lease_id}",
        kind="hostqueue_release",
        db_path=remote_db_path(host_state_dir),
        lease_id=inj.lease_id,
        coordination_epoch=inj.coordination_epoch,
        fence_token=inj.fence_token,
        host_queue_script=remote_script_path(host_state_dir),
        quiet=True,
        timeout_ms=inj.exit_hook_timeout_ms,
    )


def _insert_flags_before_double_dash(command: str, flags: Sequence[str]) -> str:
    """Insert gated CLI flags strictly before `' -- '` if present, else append cleanly."""
    if not flags:
        return command
    flag_str = " ".join(shlex.quote(tok) for tok in flags)
    if " -- " in command:
        head, tail = command.split(" -- ", 1)
        return f"{head} {flag_str} -- {tail}"
    return f"{command} {flag_str}"


def _resolve_effective_host_state_dir(
    host_state_dir: str | None = None,
    *,
    host_queue_client: HostQueueClient | None = None,
    lease_id: str | None = None,
    data_home: Path | None = None,
) -> str:
    """Resolve effective HostQueue state dir across explicit arg, client, local index, and env."""
    if host_state_dir is not None and host_state_dir.strip():
        return host_state_dir.strip()
    if host_queue_client is not None and host_queue_client.host_state_dir.strip():
        return host_queue_client.host_state_dir.strip()
    if lease_id:
        try:
            indexed = lookup_lease_entry(lease_id, data_home=data_home)
        except TimeoutError:
            raise
        except (LockContentionError, OSError, StateCorruptError) as exc:
            record_degraded(
                "offload_lease_index_lookup_failed",
                f"lease_id={lease_id}: {type(exc).__name__}: {exc}",
            )
            indexed = None
        if indexed is not None and indexed.host_state_dir.strip():
            return indexed.host_state_dir.strip()
    env_dir = os.environ.get("MINDIE_COORD_HOST_STATE_DIR", "").strip()
    return env_dir or DEFAULT_HOST_STATE_DIR


def build_t3_start_spec(
    decision: OffloadDecision,
    command: str,
    *,
    job_id: str | None = None,
    cwd: str = "/tmp",
    timeout_ms: int | None = None,
    extra_env: Sequence[tuple[str, str]] = (),
    host_state_dir: str | None = None,
    description: str | None = None,
    command_key: str | None = None,
) -> tuple[SubreaperStartSpec, LeaseAttachment, SubreaperExitHook]:
    """Construct two-phase gated SubreaperStartSpec + LeaseAttachment + SubreaperExitHook for T3."""
    if decision.tier is not WorkloadTier.T3 or decision.lease_injection is None:
        raise MindieCoreError(
            "build_t3_start_spec requires a T3 OffloadDecision with LeaseEnvInjection",
            error_code="INVALID_T3_DECISION",
            exit_code=ExitCode.USAGE_ERROR,
        )
    inj = decision.lease_injection
    eff_state_dir = _resolve_effective_host_state_dir(host_state_dir)
    exit_hook = build_t3_exit_hook(decision, host_state_dir=eff_state_dir)
    attachment = LeaseAttachment(
        host_queue_script=remote_script_path(eff_state_dir),
        host_state_dir=eff_state_dir,
        db_path=remote_db_path(eff_state_dir),
        lease_id=inj.lease_id,
        coordination_epoch=inj.coordination_epoch,
        fence_token=inj.fence_token,
        stop_grace_s=STOP_GRACE_S,
        stop_drain_s=STOP_DRAIN_S,
        expected_phy_ids=tuple(int(p) for p in inj.allowed_phy_ids),
    )

    # BRG-05 / RT-17: inject gated CLI flags strictly before `' -- '`, NEVER `--fence-token`.
    cli_flags = inj.cli_flags(command_key=command_key)
    missing_flags: list[str] = []
    idx = 0
    head_for_check = command.split(" -- ", 1)[0]
    while idx < len(cli_flags):
        tok = cli_flags[idx]
        if tok.startswith("--") and idx + 1 < len(cli_flags):
            if tok not in head_for_check:
                missing_flags.extend((tok, cli_flags[idx + 1]))
            idx += 2
        else:
            if tok not in head_for_check:
                missing_flags.append(tok)
            idx += 1
    cmd_with_flags = _insert_flags_before_double_dash(command, missing_flags)

    merged_env_map: dict[str, str] = {k: v for k, v in extra_env}
    for k, v in inj.env_overrides():
        merged_env_map[k] = v
    merged_env = tuple(sorted(merged_env_map.items()))

    resolved_job_id = job_id or f"t3_{uuid.uuid4().hex[:12]}"
    spec = SubreaperStartSpec(
        job_id=resolved_job_id,
        command=cmd_with_flags,
        cwd=cwd,
        yield_ms=0,
        timeout_ms=timeout_ms,
        extra_env=merged_env,
        gated=True,
        lease_attachment=attachment,
        exit_hooks=(exit_hook,),
        description=description or f"mindie-agent T3 job ({inj.lease_id})",
    )
    return spec, attachment, exit_hook


def submit_t3_background_job(
    decision: OffloadDecision,
    command: str,
    *,
    job_id: str | None = None,
    cwd: str = "/tmp",
    timeout_ms: int | None = None,
    extra_env: Sequence[tuple[str, str]] = (),
    host_state_dir: str | None = None,
    description: str | None = None,
    command_key: str | None = None,
    lease_receipt: LeaseReceipt | None = None,
    host_queue_client: HostQueueClient | None = None,
    data_home: Path | None = None,
    prepare_fn: PrepareGatedFn | None = None,
    go_fn: GoGatedFn | None = None,
) -> OffloadReceipt:
    """Submit a T3 NPU background job through remote subreaper_daemon two-phase prepare/go."""
    started = time.monotonic()
    lease_id = decision.lease_injection.lease_id if decision.lease_injection is not None else None
    eff_state_dir = _resolve_effective_host_state_dir(
        host_state_dir,
        host_queue_client=host_queue_client,
        lease_id=lease_id,
        data_home=data_home,
    )
    spec, attachment, exit_hook = build_t3_start_spec(
        decision,
        command,
        job_id=job_id,
        cwd=cwd,
        timeout_ms=timeout_ms,
        extra_env=extra_env,
        host_state_dir=eff_state_dir,
        description=description,
        command_key=command_key,
    )
    target = decision.target_host
    assert target is not None

    try:
        if host_queue_client is not None:
            host_queue_client.ensure_helper_deployed(target, lease_id=lease_id)
        elif prepare_fn is None or go_fn is None:
            HostQueueClient(host_state_dir=eff_state_dir, data_home=data_home).ensure_helper_deployed(
                target,
                lease_id=lease_id,
            )

        prepared = prepare_fn(target, spec) if prepare_fn is not None else prepare_gated_job(target, spec)
        if go_fn is not None:
            running = go_fn(target, prepared.job_id, spec.extra_env, attachment, (exit_hook,))
        else:
            running = go_gated_job(
                target,
                prepared.job_id,
                extra_env=spec.extra_env,
                lease_attachment=attachment,
                exit_hooks=(exit_hook,),
            )
    except UncertainSubmissionError as exc:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return OffloadReceipt(
            decision=decision,
            outcome=OutcomeState.UNKNOWN,
            exit_code=int(ExitCode.UNCERTAIN),
            returned_bytes=0,
            peak_rss_mib=None,
            elapsed_ms=elapsed_ms,
            remote_job_id=spec.job_id,
            shm_cleaned=None,
            error_code=exc.code,
            error_message=exc.message,
        )
    except (RemoteError, HostQueueError) as exc:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        err_code = exc.code if isinstance(exc, RemoteError) else exc.error_code
        err_msg = exc.message if isinstance(exc, RemoteError) else str(exc)
        err_outcome = exc.outcome if isinstance(exc, RemoteError) else OutcomeState.FAILED
        return OffloadReceipt(
            decision=decision,
            outcome=err_outcome,
            exit_code=int(ExitCode.RUNTIME_ERROR),
            returned_bytes=0,
            peak_rss_mib=None,
            elapsed_ms=elapsed_ms,
            remote_job_id=spec.job_id,
            shm_cleaned=None,
            error_code=err_code,
            error_message=err_msg,
        )

    elapsed_ms = int((time.monotonic() - started) * 1000)
    summary_bytes = len(
        json.dumps(
            {
                "job_id": running.job_id,
                "state": str(running.state),
                "host": target,
                "lease_id": decision.lease_injection.lease_id if decision.lease_injection else None,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return OffloadReceipt(
        decision=decision,
        outcome=OutcomeState.SUCCEEDED,
        exit_code=0,
        returned_bytes=summary_bytes,
        peak_rss_mib=None,
        elapsed_ms=elapsed_ms,
        remote_job_id=running.job_id,
        shm_cleaned=None,
        lease_receipt=lease_receipt,
    )


def _load_declared_runtime_dependencies(source_root: Path | None = None) -> tuple[str, ...]:
    """Read the source project's manifest or the installed unified distribution metadata."""
    error_code = "RUNTIME_DEPENDENCY_METADATA_INVALID"
    base = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[2]
    manifests = [base / "pyproject.toml"]
    if source_root is not None and base.name == "mindie_agent":
        project_root = base.parent.parent if base.parent.name == "src" else base.parent
        manifests.append(project_root / "pyproject.toml")
    for manifest in manifests:
        try:
            manifest_text = manifest.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            if manifest.is_symlink():
                raise WheelSyncError(f"Runtime dependency manifest is a broken link: {manifest}", error_code=error_code) from exc
            continue
        except TimeoutError:
            raise
        except (OSError, UnicodeError) as exc:
            raise WheelSyncError(f"Cannot read runtime dependency manifest {manifest}: {exc}", error_code=error_code) from exc
        try:
            project = tomllib.loads(manifest_text)["project"]
            if canonicalize_name(project["name"]) != UNIFIED_PACKAGE_NAME:
                raise ValueError("unexpected project name")
            raw_deps = project["dependencies"]
            if not isinstance(raw_deps, list) or not all(isinstance(dep, str) for dep in raw_deps):
                raise ValueError("project.dependencies must be a list of requirement strings")
            return tuple(dep for dep in raw_deps if _is_runtime_requirement(Requirement(dep)))
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            raise WheelSyncError(f"Invalid runtime dependency manifest {manifest}: {exc}", error_code=error_code) from exc

    try:
        dist = importlib.metadata.distribution(UNIFIED_PACKAGE_NAME)
        if canonicalize_name(dist.metadata["Name"]) != UNIFIED_PACKAGE_NAME:
            raise ValueError("unexpected distribution name")
        Version(dist.version)
        return tuple(dep for dep in dist.requires or () if _is_runtime_requirement(Requirement(dep)))
    except TimeoutError:
        raise
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError, TypeError, AttributeError) as exc:
        raise WheelSyncError(
            f"No usable runtime dependency metadata for {UNIFIED_PACKAGE_NAME}: {exc}",
            error_code=error_code,
        ) from exc


def _is_runtime_requirement(requirement: Requirement) -> bool:
    return requirement.marker is None or requirement.marker.evaluate({"extra": ""})


def _parse_runtime_dep(req_spec: str) -> tuple[str, str, str]:
    """Parse PEP 508 dep string like `PyYAML>=6.0,<7` into `(dist_name, import_name, specifier)`."""
    cleaned = req_spec.split(";", 1)[0].strip()
    match = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(.*)$", cleaned)
    if match is None:
        return cleaned, cleaned.replace("-", "_").lower(), ""
    dist_name = match.group(1)
    specifier = match.group(2).strip()
    norm_key = dist_name.lower().replace("_", "-")
    import_name = _RUNTIME_DEP_IMPORT_MAP.get(norm_key, dist_name.replace("-", "_"))
    return dist_name, import_name, specifier


def build_isolated_smoke_command(
    package_name: SyncPackageName,
    *,
    python_bin: str = "python3",
    pythonpath: str | None = None,
    entry_point: str | None = None,
    require_runtime_deps: bool = False,
    expected_digest: str | None = None,
    runtime_dependencies: Sequence[str] | None = None,
) -> str:
    """Build the <1s isolated import smoke command verifying modules, deps, entry point, and digest."""
    if package_name == "mindie-profiler":
        modules = list(PROFILER_SMOKE_MODULES)
    elif package_name == "mindie-agent":
        modules = list(AGENT_SMOKE_MODULES)
    else:
        modules = list(SIM_SMOKE_MODULES)
    ep = entry_point.strip() if isinstance(entry_point, str) and entry_point.strip() else None
    if ep is not None and ep not in modules:
        modules.append(ep)
    dep_mods: list[str] = []
    if require_runtime_deps:
        for req_spec in runtime_dependencies if runtime_dependencies is not None else _load_declared_runtime_dependencies():
            _, import_mod, _ = _parse_runtime_dep(req_spec)
            if import_mod and import_mod not in dep_mods:
                dep_mods.append(import_mod)

    block_sim = package_name == "mindie-profiler"

    py_lines: list[str] = [
        "import importlib, importlib.metadata, importlib.util, json, os, sys",
    ]
    if pythonpath:
        # Insert staged directory explicitly under `python3 -I` (isolated mode ignores env PYTHONPATH).
        py_lines.append(f"sys.path.insert(0, {pythonpath!r})")
    if block_sim:
        py_lines.extend(
            [
                "class _BlockSimImport:",
                "    def find_spec(self, fullname, path=None, target=None):",
                "        if fullname == 'mindie_agent.sim' or fullname.startswith('mindie_agent.sim.'):",
                "            raise ModuleNotFoundError(f'Profiler requires {fullname}', name=fullname)",
                "sys.meta_path.insert(0, _BlockSimImport())",
            ]
        )
    py_lines.extend(
        [
            f"mods = {modules!r}",
            f"dep_mods = {dep_mods!r}",
            f"ep = {ep!r}",
            f"staged_path = {pythonpath!r}",
            f"expected_digest = {expected_digest!r}",
            "[importlib.import_module(m) for m in dep_mods]",
            "loaded = {m: importlib.import_module(m) for m in mods}",
            "if staged_path is not None:",
            "    from pathlib import Path",
            "    root = Path(staged_path).resolve(strict=True)",
            "    for mod in loaded.values():",
            "        if not Path(mod.__file__).resolve(strict=True).is_relative_to(root):",
            "            raise ImportError(f'{mod.__name__} was not imported from {root}')",
            "if ep is not None:",
            "    ep_mod = loaded[ep]",
            "    if hasattr(ep_mod, '__path__') and importlib.util.find_spec(ep + '.__main__') is None:",
            "        raise ImportError(f'Missing __main__ entry point for package {ep}')",
            "found_digest = None",
            "if expected_digest:",
            "    stamp_paths = []",
        ]
    )
    if pythonpath:
        py_lines.append(
            f"    stamp_paths.append(os.path.join({pythonpath!r}, {_VENV_DIGEST_STAMP_FILENAME!r}))"
        )
    py_lines.extend(
        [
            f"    if staged_path is None: stamp_paths.append(os.path.join(sys.prefix, {_VENV_DIGEST_STAMP_FILENAME!r}))",
            "    for sp in stamp_paths:",
            "        if os.path.isfile(sp):",
            "            with open(sp, encoding='utf-8') as fh:",
            "                found_digest = fh.read().strip() or None",
            "            if found_digest:",
            "                if staged_path is None:",
            "                    from pathlib import Path",
            "                    prefix = Path(sys.prefix).resolve(strict=True)",
            "                    for mod in loaded.values():",
            "                        if not Path(mod.__file__).resolve(strict=True).is_relative_to(prefix):",
            "                            raise ImportError(f'{mod.__name__} was not imported from {prefix}')",
            "                break",
            "    if not found_digest and staged_path is None:",
            f"        for dist_name in ({package_name!r}, {UNIFIED_PACKAGE_NAME!r}):",
            "            try:",
            f"                raw = importlib.metadata.distribution(dist_name).read_text({_MINDIE_BUILD_DIGEST_FILENAME!r})",
            "            except importlib.metadata.PackageNotFoundError:",
            "                raw = None",
            "            if raw and raw.strip():",
            "                found_digest = raw.strip()",
            "                break",
            "    if found_digest != expected_digest:",
            "        raise RuntimeError(f'Build digest mismatch: got={found_digest!r} expected={expected_digest!r}')",
            "version = None",
            f"for name in ({package_name!r}, {UNIFIED_PACKAGE_NAME!r}):",
            "    try:",
            "        version = importlib.metadata.distribution(name).version",
            "    except importlib.metadata.PackageNotFoundError:",
            "        continue",
            "    break",
            "print(json.dumps({'ok': True, 'modules': mods, 'deps': dep_mods, 'entry_point': ep, 'digest': found_digest, 'version': version}))",
        ]
    )
    py_code = "\n".join(py_lines)
    return f"{shlex.quote(python_bin)} -I -c {shlex.quote(py_code)}"


def _discover_package_root(package_name: str, source_root: Path | None) -> tuple[Path, str]:
    import_name = "mindie_agent" if package_name in {"mindie-sim", "mindie-profiler"} else package_name.replace("-", "_")
    if source_root is not None:
        base = Path(source_root).resolve()
        for candidate in (base / "src" / import_name, base / import_name, base):
            if (candidate / "__init__.py").is_file():
                return candidate, import_name
        raise WheelSyncError(
            f"Cannot locate package directory {import_name!r} under {base}",
            error_code="PACKAGE_ROOT_NOT_FOUND",
        )
    spec = importlib.util.find_spec(import_name)
    if spec is None or not spec.submodule_search_locations:
        raise WheelSyncError(
            f"Package {package_name!r} ({import_name}) is not installed locally and source_root was omitted",
            error_code="PACKAGE_ROOT_NOT_FOUND",
        )
    pkg_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    return pkg_dir, import_name


def _discover_unified_package_roots(
    package_name: SyncPackageName,
    source_root: Path | None,
) -> tuple[SyncPackageName, dict[str, Path]]:
    """Discover the canonical unified package set (`mindie_agent`, `mindie_profiler`, `mindie_sim`)."""
    pkg_dir, import_name = _discover_package_root(package_name, source_root)
    parent = pkg_dir.parent
    roots: dict[str, Path] = {import_name: pkg_dir}
    for bundled_mod in UNIFIED_BUNDLE_PACKAGES:
        sibling = parent / bundled_mod
        if bundled_mod not in roots and (sibling / "__init__.py").is_file():
            roots[bundled_mod] = sibling.resolve()
    if "mindie_agent" in roots:
        return UNIFIED_PACKAGE_NAME, dict(sorted(roots.items()))
    return package_name, dict(sorted(roots.items()))


def _iter_package_tree_files(
    pkg_dir: Path,
    *,
    exclude_native_extensions: bool = False,
) -> list[Path]:
    """Recursively enumerate EVERY package asset (zero manual whitelist)."""
    files: list[Path] = []
    def fail_walk(exc: OSError) -> None:
        if isinstance(exc, TimeoutError):
            raise exc
        raise WheelSyncError(
            f"Cannot enumerate local package files: {exc}", error_code="LOCAL_DIGEST_UNAVAILABLE",
        ) from exc

    for root, dirs, filenames in os.walk(pkg_dir, onerror=fail_walk):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIR_NAMES and not d.endswith(".egg-info"))
        root_path = Path(root)
        for fname in sorted(filenames):
            lower = fname.lower()
            if any(lower.endswith(sfx) for sfx in _SKIP_FILE_SUFFIXES):
                continue
            if exclude_native_extensions and any(lower.endswith(sfx) for sfx in _NATIVE_EXT_SUFFIXES):
                continue
            full = root_path / fname
            if full.is_file() and not full.is_symlink():
                files.append(full)
    return files


def _sim_entry_points(package: Path) -> bytes:
    """Carry the owning checkout or distribution's bootstrap into isolated workers."""
    if not (package / "sim" / "ir" / "stack_protocol.py").is_file():
        return b""
    root = package.parent
    manifest = (root.parent if root.name == "src" else root) / "pyproject.toml"
    try:
        if manifest.is_file():
            project = tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]
            if canonicalize_name(project["name"]) != UNIFIED_PACKAGE_NAME:
                raise ValueError("unexpected project name")
            target = project["entry-points"][_SIM_BOOTSTRAP]["builtin"]
        else:
            # Never borrow the coordinator's registration for a different tree.
            entries = [
                entry for directory in root.glob("mindie_agent-*.dist-info")
                for entry in importlib.metadata.PathDistribution(directory).entry_points.select(
                    group=_SIM_BOOTSTRAP, name="builtin",
                )
            ]
            if len(entries) != 1:
                raise ValueError(f"expected one builtin registration, got {len(entries)}")
            target = entries[0].value
        if not isinstance(target, str) or not re.fullmatch(r"mindie_agent\.sim\.[\w.]+:\w+", target):
            raise ValueError("invalid builtin registration")
    except TimeoutError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise WheelSyncError(
            f"Invalid {_SIM_BOOTSTRAP} for {package}: {exc}", error_code="SIM_BOOTSTRAP_INVALID",
        ) from exc
    return f"[{_SIM_BOOTSTRAP}]\nbuiltin = {target}\n".encode()


def _engine_members(package: Path, engine: str) -> list[Path]:
    if engine not in {"sim", "profiler"}:
        raise WheelSyncError(f"Unsupported offload engine {engine!r}")
    files = [package / "__init__.py"]
    for name in ("contracts", "core", engine):
        root = package / name
        if not (root / "__init__.py").is_file():
            raise WheelSyncError(f"Missing offload package subtree {root}")
        files.extend(_iter_package_tree_files(root, exclude_native_extensions=True))
    return files


def _extract_wheel_engine(wheel: Path, destination: Path, engine: str, digest: str) -> Path:
    """Extract verified regular members from the selected engine closure."""
    with wheel.open("rb") as wheel_bytes:
        if hashlib.file_digest(wheel_bytes, "sha256").hexdigest() != digest:
            raise WheelSyncError("Local wheel does not match its expected SHA-256", error_code="WHEEL_DIGEST_MISMATCH")
        wheel_bytes.seek(0)
        with zipfile.ZipFile(wheel_bytes) as archive:
            _unpack_wheel_members(archive, destination, engine)
    return destination / "mindie_agent"


def _unpack_wheel_members(archive: zipfile.ZipFile, destination: Path, engine: str) -> None:
    seen: set[PurePosixPath] = set()
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if info.is_dir() or len(member.parts) < 2:
            continue
        bootstrap = engine == "sim" and re.fullmatch(
            r"mindie_agent-[\w.+!-]+\.dist-info/entry_points\.txt", info.filename,
        )
        if not bootstrap and (
            member.parts[0] != "mindie_agent" or member.parts[1] not in {"__init__.py", "contracts", "core", engine}
        ):
            continue
        if ".." in member.parts or "\\" in info.filename or member in seen or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise WheelSyncError(f"Invalid archive member {info.filename}", error_code="WHEEL_UNSAFE_MEMBER")
        if member.suffix.lower() in _NATIVE_EXT_SUFFIXES:
            continue
        seen.add(member)
        output = destination.joinpath(*member.parts)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(archive.read(info))


def build_full_package_tarball(
    package_root: Path,
    output_tar_gz: Path,
    *,
    top_package_name: str | None = None,
    extra_package_roots: Mapping[str, Path] | None = None,
    build_digest: str | None = None,
    engine: str | None = None,
    package_version: str = "0.2.0",
) -> tuple[str, tuple[str, ...]]:
    """Pack the selected engine, shared package resources and runtime dependencies.

    Returns ``(sha256_hex, packed_relative_paths)``.
    """
    pkg_dir = Path(package_root).resolve()
    top_name = top_package_name or pkg_dir.name
    root_map: dict[str, Path] = {top_name: pkg_dir}
    if extra_package_roots:
        for extra_name, extra_path in extra_package_roots.items():
            if extra_name not in root_map:
                root_map[extra_name] = Path(extra_path).resolve()

    collected: list[tuple[str, Path, Path]] = []
    for pkg_top in sorted(root_map):
        p_dir = root_map[pkg_top]
        if pkg_top == "mindie_agent" and engine is not None:
            files = _engine_members(p_dir, engine)
        else:
            files = _iter_package_tree_files(p_dir, exclude_native_extensions=True)
        for fpath in files:
            collected.append((pkg_top, p_dir, fpath))
    if not collected:
        raise WheelSyncError(f"Package directory {pkg_dir} contains no packable files")

    output_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    # Use the standard gzip tradeoff for on-demand transfer. The maximum
    # level spends extra CPU on large Sim assets for little size reduction.
    with tarfile.open(output_tar_gz, mode="w:gz", format=tarfile.PAX_FORMAT, compresslevel=6) as tf:
        for pkg_top, p_dir, fpath in collected:
            rel = fpath.relative_to(p_dir).as_posix()
            arcname = f"{pkg_top}/{rel}"
            data = fpath.read_bytes()
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(data))
            rel_paths.append(arcname)
        metadata: dict[str, bytes] = {}
        if (engine != "profiler" and "mindie_agent" in root_map
                and (entry_points := _sim_entry_points(root_map["mindie_agent"]))):
            version = str(Version(package_version))
            dist_info = f"mindie_agent-{version}.dist-info"
            metadata[f"{dist_info}/entry_points.txt"] = entry_points
            metadata[f"{dist_info}/METADATA"] = (
                f"Metadata-Version: 2.1\nName: {UNIFIED_PACKAGE_NAME}\nVersion: {version}\n"
            ).encode()
        if build_digest:
            metadata[_VENV_DIGEST_STAMP_FILENAME] = f"{build_digest}\n".encode()
        for name, contents in metadata.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(contents)
            tf.addfile(info, io.BytesIO(contents))
            rel_paths.append(name)

    return sha256_file(output_tar_gz), tuple(rel_paths)


def build_pure_python_wheel(
    package_name: SyncPackageName | str,
    version: str,
    package_root: Path,
    output_dir: Path,
    *,
    build_digest: str | None = None,
    requires_dist: Sequence[str] | None = None,
    extra_package_roots: Mapping[str, Path] | None = None,
    exclude_native_extensions: bool = False,
) -> tuple[Path, str]:
    """Build a PEP 427 pure-Python wheel (`py3-none-any.whl`) with Requires-Dist and build digest."""
    pkg_dir = Path(package_root).resolve()
    dist_norm = package_name.replace("-", "_")
    primary_top = pkg_dir.name if pkg_dir.name and (pkg_dir / "__init__.py").is_file() else dist_norm
    root_map: dict[str, Path] = {primary_top: pkg_dir}
    if extra_package_roots:
        for extra_name, extra_path in extra_package_roots.items():
            if extra_name not in root_map:
                root_map[extra_name] = Path(extra_path).resolve()

    collected: list[tuple[str, Path, Path]] = []
    for pkg_top in sorted(root_map):
        p_dir = root_map[pkg_top]
        for fpath in _iter_package_tree_files(
            p_dir,
            exclude_native_extensions=exclude_native_extensions,
        ):
            collected.append((pkg_top, p_dir, fpath))
    if not collected:
        raise WheelSyncError(f"Package directory {pkg_dir} contains no files for wheel build")

    eff_requires: tuple[str, ...]
    if requires_dist is not None:
        eff_requires = tuple(str(r).strip() for r in requires_dist if str(r).strip())
    elif package_name in ("mindie-agent", "mindie-sim", "mindie-profiler"):
        eff_requires = _load_declared_runtime_dependencies(pkg_dir)
    else:
        eff_requires = ()

    output_dir.mkdir(parents=True, exist_ok=True)
    whl_path = output_dir / f"{dist_norm}-{version}-py3-none-any.whl"
    dist_info = f"{dist_norm}-{version}.dist-info"
    meta_lines = [
        "Metadata-Version: 2.1",
        f"Name: {package_name}",
        f"Version: {version}",
    ]
    for req_line in eff_requires:
        meta_lines.append(f"Requires-Dist: {req_line}")
    metadata_bytes = ("\n".join(meta_lines) + "\n").encode("utf-8")
    wheel_meta_bytes = (
        b"Wheel-Version: 1.0\n"
        b"Generator: mindie-agent-offload\n"
        b"Root-Is-Purelib: true\n"
        b"Tag: py3-none-any\n"
    )
    meta_entries: list[tuple[str, bytes]] = [
        (f"{dist_info}/METADATA", metadata_bytes),
        (f"{dist_info}/WHEEL", wheel_meta_bytes),
    ]
    if "mindie_agent" in root_map and (entry_points := _sim_entry_points(root_map["mindie_agent"])):
        meta_entries.append((f"{dist_info}/entry_points.txt", entry_points))
    if build_digest:
        meta_entries.append(
            (f"{dist_info}/{_MINDIE_BUILD_DIGEST_FILENAME}", f"{build_digest}\n".encode())
        )

    with zipfile.ZipFile(whl_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        record = io.StringIO()
        rows = csv.writer(record, lineterminator="\n")
        entries = (
            (f"{pkg_top}/{fpath.relative_to(p_dir).as_posix()}", fpath.read_bytes())
            for pkg_top, p_dir, fpath in collected
        )
        for name, data in chain(entries, meta_entries):
            # Concurrent coordinators stage the same build. ZIP wall times
            # must not give their identical inputs different checksums.
            zf.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")
            rows.writerow((name, f"sha256={digest}", len(data)))
        record_name = f"{dist_info}/RECORD"
        rows.writerow((record_name, "", ""))
        zf.writestr(zipfile.ZipInfo(record_name), record.getvalue().encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED)

    return whl_path, sha256_file(whl_path)


def _runtime_dependency_source(req_spec: str) -> tuple[str, str, str, Path]:
    dist_name, import_name, _ = _parse_runtime_dep(req_spec)
    try:
        requirement = Requirement(req_spec)
        dist = importlib.metadata.distribution(dist_name)
        if canonicalize_name(dist.metadata["Name"]) != canonicalize_name(dist_name):
            raise ValueError("unexpected dependency distribution name")
        dep_version = str(Version(dist.version))
        if not requirement.specifier.contains(dep_version):
            raise ValueError(f"installed version {dep_version} does not satisfy {requirement.specifier}")
        dep_dir = Path(str(dist.locate_file(import_name))).resolve()
        if not (dep_dir / "__init__.py").is_file():
            raise ValueError(f"distribution does not contain the package {import_name!r}")
    except TimeoutError:
        raise
    except (ImportError, ValueError, TypeError, AttributeError, OSError) as exc:
        raise WheelSyncError(
            f"Cannot stage dependency {req_spec!r}: {exc}",
            error_code="RUNTIME_DEPENDENCY_SOURCE_INVALID",
        ) from exc
    return dist_name, import_name, dep_version, dep_dir


def _build_local_runtime_dep_wheel(
    req_spec: str,
    output_dir: Path,
) -> tuple[Path, str]:
    """Build an air-gap-safe pure-Python wheel from the installed dependency."""
    dist_name, _, dep_version, dep_dir = _runtime_dependency_source(req_spec)
    return build_pure_python_wheel(
        dist_name,
        dep_version,
        dep_dir,
        output_dir,
        requires_dist=(),
        exclude_native_extensions=True,
    )


def _build_reconcile_command(target_host: str, job_id: str | None) -> str:
    if job_id:
        return f"mindie remote job status --job-id {shlex.quote(job_id)} --target {shlex.quote(target_host)}"
    return f"mindie remote job list --target {shlex.quote(target_host)}"


def _append_bounded_text(parts: list[str], current_len: int, chunk: str) -> int:
    if not chunk or current_len >= _MAX_BG_CAPTURE_CHARS:
        return current_len
    room = _MAX_BG_CAPTURE_CHARS - current_len
    piece = chunk[:room]
    parts.append(piece)
    return current_len + len(piece)


def _fetch_terminal_exit_code(target_host: str, job_id: str) -> tuple[int | None, str | None, str | None]:
    """Fetch authoritative terminal exit_code once via JobAction.STATUS."""
    try:
        st_res = remote_job(
            RemoteJobRequest(action=JobAction.STATUS, target=target_host, job_id=job_id),
            deadline=Deadline.from_timeout(15.0),
        )
    except RemoteError as exc:
        return None, None, f"{exc.code}: {exc}"
    if st_res.is_error or st_res.outcome is not OutcomeState.SUCCEEDED:
        return None, None, st_res.message or st_res.error_code or "status_probe_failed"
    st_payload = st_res.payload or {}
    raw_ec = st_payload.get("exit_code")
    st_state = str(st_payload.get("state") or "") or None
    return (int(raw_ec) if raw_ec is not None else None), st_state, None


def _wait_background_remote_job(
    *,
    target_host: str,
    initial_payload: Mapping[str, Any],
    started: float,
    cmd_deadline: Deadline,
) -> RemoteExecResult:
    """Wait on a background-promoted remote_bash job under the original deadline; preserve job_id if unknown."""
    raw_job_id = str(initial_payload.get("job_id") or "").strip()
    job_id = raw_job_id or None
    target_key = str(initial_payload.get("target_key") or "").strip() or None
    job_state = str(initial_payload.get("state") or JobLifecycleState.RUNNING.value)
    raw_pid = initial_payload.get("pid")
    job_pid = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
    initial_stdout = str(initial_payload.get("stdout") or "")
    initial_stderr = str(initial_payload.get("stderr") or "")
    reconcile_cmd = _build_reconcile_command(target_host, job_id)

    if job_id is None:
        return RemoteExecResult(
            ok=False,
            exit_code=int(ExitCode.UNCERTAIN),
            stdout=initial_stdout,
            stderr=initial_stderr,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            error_code="REMOTE_EXEC_BACKGROUNDED",
            error_message=(
                f"Remote command transitioned to background without a job_id on {target_host} "
                f"(status=unknown). Reconcile with: {reconcile_cmd}"
            ),
            status="unknown",
            job_id=None,
            target_host=target_host,
            target_key=target_key,
            job_state=job_state,
            job_pid=job_pid,
            reconcile_command=reconcile_cmd,
        )

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    stdout_len = 0
    stderr_len = 0
    stdout_cursor = 0
    stderr_cursor = 0
    poll_warning: str | None = None
    zero_progress_instant = 0
    peak_rss_mib = initial_payload.get("peak_rss_mib")

    while cmd_deadline.remaining_s() > 0:
        rem_s = cmd_deadline.remaining_s()
        slice_s = min(rem_s, 15.0)
        wait_ms = max(100, int(slice_s * 1000))
        rpc_deadline = Deadline.from_timeout(max(20.0, slice_s + 20.0))
        poll_started = time.monotonic()
        try:
            job_res = remote_job(
                RemoteJobRequest(
                    action=JobAction.OUTPUT,
                    target=target_host,
                    job_id=job_id,
                    wait_ms=wait_ms,
                    cursor=stdout_cursor,
                    stderr_cursor=stderr_cursor,
                    full=True,
                ),
                deadline=rpc_deadline,
            )
        except RemoteError as exc:
            poll_warning = f"{exc.code}: {exc}"
            record_degraded("offload_bg_wait_error", f"host={target_host} job_id={job_id}: {poll_warning}")
            break

        if job_res.is_error or job_res.outcome is not OutcomeState.SUCCEEDED:
            poll_warning = job_res.message or job_res.error_code or "remote_job_poll_failed"
            record_degraded("offload_bg_wait_error", f"host={target_host} job_id={job_id}: {poll_warning}")
            break

        jpayload = job_res.payload or {}
        out_chunk = str(jpayload.get("stdout") or "")
        err_chunk = str(jpayload.get("stderr") or "")
        stdout_len = _append_bounded_text(stdout_parts, stdout_len, out_chunk)
        stderr_len = _append_bounded_text(stderr_parts, stderr_len, err_chunk)

        prev_out_cursor, prev_err_cursor = stdout_cursor, stderr_cursor
        next_cursor = jpayload.get("cursor")
        if isinstance(next_cursor, int) and next_cursor >= stdout_cursor:
            stdout_cursor = next_cursor
        next_err_cursor = jpayload.get("stderr_cursor")
        if isinstance(next_err_cursor, int) and next_err_cursor >= stderr_cursor:
            stderr_cursor = next_err_cursor

        prev_state = job_state
        if jpayload.get("state"):
            job_state = str(jpayload["state"])
        if jpayload.get("peak_rss_mib") is not None:
            peak_rss_mib = jpayload.get("peak_rss_mib")

        raw_ec = jpayload.get("exit_code")
        is_terminal = job_state in _TERMINAL_JOB_STATES
        output_drained = jpayload.get("eof") is True
        if is_terminal and output_drained and raw_ec is None:
            fetched_ec, fetched_state, status_err = _fetch_terminal_exit_code(target_host, job_id)
            if fetched_state:
                job_state = fetched_state
            if fetched_ec is not None:
                raw_ec = fetched_ec
            elif status_err:
                poll_warning = status_err

        if is_terminal and output_drained and raw_ec is not None:
            exit_code = int(raw_ec)
            final_stdout = "".join(stdout_parts) if stdout_parts else initial_stdout
            final_stderr = "".join(stderr_parts) if stderr_parts else initial_stderr
            return RemoteExecResult(
                ok=(exit_code == 0),
                exit_code=exit_code,
                stdout=final_stdout,
                stderr=final_stderr,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                peak_rss_mib=peak_rss_mib,
                status="completed" if exit_code == 0 else "failed",
                job_id=job_id,
                target_host=target_host,
                target_key=target_key,
                job_state=job_state,
                job_pid=job_pid,
            )

        made_progress = (
            bool(out_chunk)
            or bool(err_chunk)
            or stdout_cursor > prev_out_cursor
            or stderr_cursor > prev_err_cursor
            or job_state != prev_state
        )
        if not made_progress and (time.monotonic() - poll_started) < 0.05 and wait_ms >= 500:
            zero_progress_instant += 1
            if zero_progress_instant >= 8:
                break
        else:
            zero_progress_instant = 0

    final_stdout = "".join(stdout_parts) if stdout_parts else initial_stdout
    final_stderr = "".join(stderr_parts) if stderr_parts else initial_stderr
    detail_note = f"; last_poll={poll_warning}" if poll_warning else ""
    return RemoteExecResult(
        ok=False,
        exit_code=int(ExitCode.UNCERTAIN),
        stdout=final_stdout,
        stderr=final_stderr,
        elapsed_ms=int((time.monotonic() - started) * 1000),
        peak_rss_mib=peak_rss_mib,
        error_code="REMOTE_EXEC_BACKGROUNDED",
        error_message=(
            f"Remote command completion or output drain is unconfirmed "
            f"(status=unknown, job_id={job_id}, target_host={target_host}, "
            f"target_key={target_key or target_host}, state={job_state}{detail_note}). "
            f"Reconcile with: {reconcile_cmd}"
        ),
        status="unknown",
        job_id=job_id,
        target_host=target_host,
        target_key=target_key,
        job_state=job_state,
        job_pid=job_pid,
        reconcile_command=reconcile_cmd,
    )


def _default_remote_runner(
    target_host: str,
    command: str,
    cwd: str | None,
    timeout_s: float,
) -> RemoteExecResult:
    started = time.monotonic()
    command_timeout_s = max(1.0, float(timeout_s))
    cmd_deadline = Deadline(started + command_timeout_s)
    # PERF-020: outer Deadline >= yield_s + 20s so UDS timeout (yield_s + 5s) never exceeds Deadline.
    yield_s = max(1.0, command_timeout_s - 5.0)
    outer_s = max(command_timeout_s, yield_s + 20.0)
    deadline = Deadline.from_timeout(outer_s)
    res: ToolResult[dict[str, Any]] = remote_bash(
        RemoteBashRequest(
            command=command,
            target=target_host,
            cwd=cwd,
            yield_ms=int(yield_s * 1000),
            timeout_ms=int(command_timeout_s * 1000),
        ),
        deadline=deadline,
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    payload = res.payload or {}
    if res.is_error or res.outcome is not OutcomeState.SUCCEEDED:
        is_unknown = res.outcome is OutcomeState.UNKNOWN
        err_job_id = str(payload.get("job_id") or "").strip() or None
        err_target_key = str(payload.get("target_key") or "").strip() or None
        return RemoteExecResult(
            ok=False,
            exit_code=int(ExitCode.UNCERTAIN) if is_unknown else int(res.exit_code),
            stdout=str(payload.get("stdout", "")),
            stderr=str(payload.get("stderr", "")),
            elapsed_ms=elapsed_ms,
            error_code=res.error_code,
            error_message=res.message,
            status="unknown" if is_unknown else "failed",
            job_id=err_job_id,
            target_host=target_host,
            target_key=err_target_key,
            job_state=str(payload.get("state") or "") or None,
            reconcile_command=(
                _build_reconcile_command(target_host, err_job_id) if is_unknown else None
            ),
        )
    if payload.get("mode") == "background" or payload.get("exit_code") is None:
        return _wait_background_remote_job(
            target_host=target_host,
            initial_payload=payload,
            started=started,
            cmd_deadline=cmd_deadline,
        )
    exit_code = int(payload["exit_code"])
    return RemoteExecResult(
        ok=(exit_code == 0),
        exit_code=exit_code,
        stdout=str(payload.get("stdout", "")),
        stderr=str(payload.get("stderr", "")),
        elapsed_ms=elapsed_ms,
        peak_rss_mib=payload.get("peak_rss_mib"),
        status="completed" if exit_code == 0 else "failed",
        job_id=str(payload.get("job_id") or "").strip() or None,
        target_host=target_host,
        target_key=str(payload.get("target_key") or "").strip() or None,
    )


def _default_push_file(
    target_host: str,
    local_path: Path,
    remote_path: str,
) -> tuple[ArtifactPushResult, ...]:
    spec = resolve_target(target_host)
    return artifact_push(spec, local_path, remote_path, overwrite=True)


def _parse_version_tuple(raw: str) -> tuple[int, ...] | None:
    if re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", raw) is None:
        return None
    return tuple(int(part) for part in raw.split("."))


def _remote_python_too_old_remediation(
    target_host: str,
    *,
    fallback_bin: str | None = None,
    fallback_version: str | None = None,
    min_version: tuple[int, int] = MIN_REMOTE_PYTHON_VERSION,
) -> str:
    min_str = f"{min_version[0]}.{min_version[1]}"
    found_note = (
        f"only has Python {fallback_version} ({fallback_bin or '/usr/bin/python3'})"
        if fallback_version
        else "has no Python interpreter meeting the minimum version"
    )
    return (
        f"Remote host {target_host!r} {found_note}; mindie-agent requires Python >= {min_str}. "
        f"Bind a Python >= {min_str} container via `mindie container bind {target_host} <container>`, "
        f"or install Python {min_str}+ / `uv` (`uv python install 3.12`) on {target_host!r}."
    )


def _build_remote_python_discovery_cmd(
    *,
    requested_python: str | None = None,
    min_version: tuple[int, int] = MIN_REMOTE_PYTHON_VERSION,
) -> str:
    """Build a POSIX-safe 1-RTT discovery script preserving space-containing candidate paths."""
    min_major, min_minor = min_version
    req_part = ""
    if requested_python and requested_python not in ("python3", "python", "/usr/bin/python3"):
        quoted_req = shlex.quote(requested_python)
        req_part = (
            f"req={quoted_req}\n"
            'if [ -x "$req" ]; then set -- "$@" "$req"; '
            'else req_p=$(command -v "$req" 2>/dev/null || true); '
            '[ -n "$req_p" ] && set -- "$@" "$req_p"; fi\n'
        )
    return (
        "set --\n"
        f"{req_part}"
        "for n in python3.13 python3.12 python3.11; do "
        'p=$(command -v "$n" 2>/dev/null || true); [ -n "$p" ] && set -- "$@" "$p"; done\n'
        "for p in /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11; do "
        '[ -x "$p" ] && set -- "$@" "$p"; done\n'
        'uv_cmd=$(command -v uv 2>/dev/null || true)\n'
        'for uvbin in "$uv_cmd" "$HOME/.local/bin/uv" /usr/local/bin/uv; do '
        'if [ -n "$uvbin" ] && [ -x "$uvbin" ]; then '
        'uvp=$("$uvbin" python find \'>=3.11\' 2>/dev/null || true); '
        '[ -n "$uvp" ] && set -- "$@" "$uvp"; break; fi; done\n'
        "for p in "
        '"$HOME"/.local/share/uv/python/cpython-3.1*/bin/python3 '
        '"$HOME"/.mindie/*/bin/python3 '
        '"$HOME"/.venv/bin/python3 '
        '"$HOME"/miniconda3/envs/*/bin/python3 '
        '"$HOME"/miniforge3/envs/*/bin/python3 '
        '"$HOME"/mambaforge/envs/*/bin/python3 '
        "/opt/conda/envs/*/bin/python3 "
        "/usr/local/miniconda3/envs/*/bin/python3 "
        "/usr/local/Ascend/*/bin/python3; do "
        '[ -x "$p" ] && set -- "$@" "$p"; done\n'
        'p3=$(command -v python3 2>/dev/null || true); [ -n "$p3" ] && set -- "$@" "$p3"\n'
        '[ -x /usr/bin/python3 ] && set -- "$@" /usr/bin/python3\n'
        'FB_BIN=""; FB_VER=""; NL=\'\n\'; SEEN="$NL"\n'
        'for c in "$@"; do '
        '[ -x "$c" ] || continue; '
        'case "$SEEN" in *"$NL$c$NL"*) continue;; esac; SEEN="$SEEN$c$NL"; '
        'v=$("$c" -c \'import sys; print("%d.%d.%d" % sys.version_info[:3])\' 2>/dev/null || true); '
        '[ -n "$v" ] || continue; '
        'maj=${v%%.*}; rest=${v#*.}; min=${rest%%.*}; '
        'if [ -z "$FB_BIN" ]; then FB_BIN="$c"; FB_VER="$v"; fi; '
        f'if [ "$maj" -gt {min_major} ] 2>/dev/null || '
        f'{{ [ "$maj" -eq {min_major} ] 2>/dev/null && [ "$min" -ge {min_minor} ] 2>/dev/null; }}; then '
        "printf 'MINDIE_PY_PROBE|FOUND|%s|%s\\n' \"$c\" \"$v\"; exit 0; fi; done\n"
        'if [ -n "$FB_BIN" ]; then '
        "printf 'MINDIE_PY_PROBE|OLD|%s|%s\\n' \"$FB_BIN\" \"$FB_VER\"; "
        "else printf 'MINDIE_PY_PROBE|NONE||\\n'; fi"
    )


def discover_remote_python(
    target_host: str,
    *,
    requested_python: str | None = None,
    target_container: str | None = None,
    min_version: tuple[int, int] = MIN_REMOTE_PYTHON_VERSION,
    remote_runner: RemoteRunnerFn | None = None,
    raise_if_too_old: bool = True,
) -> RemotePythonProbe:
    """Discover a Python >= 3.11 interpreter on a remote Linux/Ascend host in 1 RTT."""
    del target_container  # Reserved for future container-exec specialization.
    runner = remote_runner if remote_runner is not None else _default_remote_runner
    cmd = _build_remote_python_discovery_cmd(
        requested_python=requested_python,
        min_version=min_version,
    )
    res = runner(target_host, cmd, None, 15.0)
    if not res.ok:
        raise WheelSyncError(
            f"Remote Python discovery failed on {target_host!r}: {res.stderr or res.error_message}",
            error_code="REMOTE_PYTHON_PROBE_FAILED",
            remediation=f"Check SSH connectivity to {target_host!r} via `mindie doctor --remote {target_host}`.",
            exit_code=ExitCode.UNCERTAIN if res.status == "unknown" else ExitCode.RUNTIME_ERROR,
        )

    prefix = "MINDIE_PY_PROBE|"
    line = next((line for line in reversed(res.stdout.splitlines()) if line.startswith(prefix)), "")
    status, _, evidence = line.removeprefix(prefix).partition("|")
    py_bin, separator, py_ver = evidence.rpartition("|")
    version = _parse_version_tuple(py_ver)
    if separator and status == "FOUND" and posixpath.isabs(py_bin) and version is not None and version[:2] >= min_version:
        return RemotePythonProbe(py_bin, py_ver, version, meets_min_version=True)
    if separator and status == "OLD" and posixpath.isabs(py_bin) and version is not None and version[:2] < min_version:
        probe = RemotePythonProbe(None, None, None, fallback_bin=py_bin, fallback_version=py_ver)
    elif status == "NONE" and evidence == "|":
        probe = RemotePythonProbe(None, None, None)
    else:
        raise WheelSyncError(
            f"Remote Python discovery returned invalid interpreter evidence for {target_host!r}.",
            error_code="REMOTE_PYTHON_PROBE_INVALID",
        )

    if not probe.meets_min_version and raise_if_too_old:
        rem = _remote_python_too_old_remediation(
            target_host,
            fallback_bin=probe.fallback_bin,
            fallback_version=probe.fallback_version,
            min_version=min_version,
        )
        raise WheelSyncError(
            rem,
            error_code="REMOTE_PYTHON_TOO_OLD" if probe.fallback_version else "REMOTE_PYTHON_NOT_FOUND",
            remediation=rem,
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    return probe


def _probe_remote_package(
    target_host: str,
    package_name: str,
    python_bin: str,
    runner: RemoteRunnerFn,
    *,
    expected_digest: str | None = None,
    entry_point: str | None = None,
    runtime_dependencies: Sequence[str] | None = None,
) -> dict[str, Any]:
    mod_name = {"mindie-sim": "mindie_agent.sim", "mindie-profiler": "mindie_agent.profiler"}.get(
        package_name, package_name.replace("-", "_")
    )
    if runtime_dependencies is None:
        runtime_dependencies = _load_declared_runtime_dependencies()
    dep_checks = [
        (_parse_runtime_dep(spec)[0], _parse_runtime_dep(spec)[1])
        for spec in runtime_dependencies
    ]
    probe_code = (
        "import importlib.metadata, importlib.util, json, os, sys\n"
        f"pkg = {package_name!r}\n"
        f"mod = {mod_name!r}\n"
        f"exp_digest = {expected_digest!r}\n"
        f"ep = {entry_point!r}\n"
        f"dep_checks = {dep_checks!r}\n"
        "def _has_spec(name):\n"
        "    parent, _, _ = name.rpartition('.')\n"
        "    if parent and not _has_spec(parent):\n"
        "        return False\n"
        "    return importlib.util.find_spec(name) is not None\n"
        "has_mod = _has_spec(mod)\n"
        "if has_mod:\n"
        "    importlib.import_module(mod)\n"
        "ver = None\n"
        "unified = False\n"
        "installed_digest = None\n"
        "try:\n"
        "    ver = importlib.metadata.version(pkg)\n"
        "except importlib.metadata.PackageNotFoundError:\n"
        "    if has_mod:\n"
        "        try:\n"
        "            ver = importlib.metadata.version('mindie-agent')\n"
        "            unified = True\n"
        "        except importlib.metadata.PackageNotFoundError:\n"
        "            ver = None\n"
        "for dn in (pkg, 'mindie-agent'):\n"
        "    try:\n"
        f"        raw_d = importlib.metadata.distribution(dn).read_text({_MINDIE_BUILD_DIGEST_FILENAME!r})\n"
        "    except importlib.metadata.PackageNotFoundError:\n"
        "        raw_d = None\n"
        "    if raw_d and raw_d.strip():\n"
        "        installed_digest = raw_d.strip()\n"
        "        break\n"
        "if not installed_digest:\n"
        f"    sp = os.path.join(sys.prefix, {_VENV_DIGEST_STAMP_FILENAME!r})\n"
        "    if os.path.isfile(sp):\n"
        "        with open(sp, encoding='utf-8') as fh:\n"
        "            installed_digest = fh.read().strip() or None\n"
        "cache_root = os.path.expanduser('~/.cache/mindie-agent')\n"
        "wheel_cache_dir = os.path.join(cache_root, 'wheels')\n"
        "venv_root = os.path.join(cache_root, 'venvs')\n"
        "digest_venv_ready = False\n"
        "digest_venv_python = None\n"
        "if exp_digest:\n"
        "    vdir = os.path.join(venv_root, exp_digest[:16])\n"
        "    vpy = os.path.join(vdir, 'bin', 'python')\n"
        f"    vstamp = os.path.join(vdir, {_VENV_DIGEST_STAMP_FILENAME!r})\n"
        "    if os.access(vpy, os.X_OK) and os.path.isfile(vstamp):\n"
        "        with open(vstamp, encoding='utf-8') as fh:\n"
        "            if fh.read().strip() == exp_digest:\n"
        "                digest_venv_ready = True\n"
        "                digest_venv_python = vpy\n"
        "missing_deps = [dn for dn, dm in dep_checks if not _has_spec(dm)]\n"
        "has_ep = _has_spec(ep) if ep else True\n"
        "print(json.dumps({"
        "'installed_ver': ver, "
        "'installed_digest': installed_digest, "
        "'has_module': has_mod, "
        "'unified_wheel': unified, "
        "'has_pip': importlib.util.find_spec('pip') is not None, "
        "'has_venv': importlib.util.find_spec('venv') is not None, "
        "'wheel_cache_dir': wheel_cache_dir, "
        "'venv_root': venv_root, "
        "'digest_venv_ready': digest_venv_ready, "
        "'digest_venv_python': digest_venv_python, "
        "'missing_runtime_deps': missing_deps, "
        "'has_entry_point': has_ep, "
        "'has_ijson': importlib.util.find_spec('ijson') is not None, "
        "'python_version': '%d.%d.%d' % sys.version_info[:3], "
        "'python_executable': sys.executable, "
        "'python_version_info': list(sys.version_info[:3])"
        "}))"
    )
    cmd = f"{shlex.quote(python_bin)} -I -c {shlex.quote(probe_code)}"
    res = runner(target_host, cmd, None, 20.0)
    if not res.ok:
        raise WheelSyncError(
            f"Remote 1-RTT probe failed on {target_host}: {res.stderr or res.error_message}",
            error_code="REMOTE_PROBE_FAILED",
            exit_code=ExitCode.UNCERTAIN if res.status == "unknown" else ExitCode.RUNTIME_ERROR,
        )
    try:
        parsed = json.loads(res.stdout.strip())
    except json.JSONDecodeError as exc:
        raise WheelSyncError(
            f"Malformed remote probe JSON from {target_host}: {exc}",
            error_code="REMOTE_PROBE_BAD_JSON",
        ) from exc
    if not isinstance(parsed, dict):
        raise WheelSyncError("Remote probe output must be a JSON object")
    return parsed


def _run_remote_smoke(
    target_host: str,
    package_name: SyncPackageName,
    python_bin: str,
    runner: RemoteRunnerFn,
    *,
    pythonpath: str | None = None,
    entry_point: str | None = None,
    require_runtime_deps: bool = False,
    expected_digest: str | None = None,
    runtime_dependencies: Sequence[str] | None = None,
    expected_version: str | None = None,
) -> bool:
    smoke_cmd = build_isolated_smoke_command(
        package_name,
        python_bin=python_bin,
        pythonpath=pythonpath,
        entry_point=entry_point,
        require_runtime_deps=require_runtime_deps,
        expected_digest=expected_digest,
        runtime_dependencies=runtime_dependencies,
    )
    res = runner(target_host, smoke_cmd, None, 15.0)
    if not res.ok:
        return False
    try:
        parsed = json.loads(res.stdout.strip())
    except json.JSONDecodeError as exc:
        record_degraded("remote_smoke_invalid_json", f"host={target_host} pkg={package_name}: {exc}")
        return False
    return (
        isinstance(parsed, dict)
        and parsed.get("ok") is True
        and (expected_digest is None or parsed.get("digest") == expected_digest)
        and (expected_version is None or parsed.get("version") == expected_version)
    )


def _resolve_expected_digest(
    package_name: SyncPackageName,
    *,
    expected_digest: str | None,
    wheel_path: Path | None,
    source_root: Path | None,
    package_version: str,
    require_exact_digest: bool,
) -> str | None:
    if expected_digest is None and wheel_path is None and source_root is None and not require_exact_digest:
        return None
    try:
        digest = (
            sha256_file(wheel_path)
            if wheel_path is not None
            else _compute_local_package_tree_digest(
                package_name, source_root=source_root, package_version=package_version
            )
        )
    except TimeoutError:
        raise
    except OSError as exc:
        raise WheelSyncError(f"Cannot compute local staging SHA-256: {exc}", error_code="LOCAL_DIGEST_UNAVAILABLE") from exc
    if expected_digest is not None and (
        not _is_sha256(expected_digest) or digest != expected_digest
    ):
        raise WheelSyncError("Local artifact does not match its expected SHA-256", error_code="WHEEL_DIGEST_MISMATCH")
    return digest


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


_REMOTE_SHA256_CODE = """\
import hashlib
import sys

digest = hashlib.sha256()
with open(sys.argv[1], "rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
print(digest.hexdigest())
"""


def _build_remote_venv_install_cmd(
    *,
    base_python: str,
    remote_venv_dir: str,
    staged_wheels: Sequence[tuple[str, str]],
    stage_digest: str,
    has_venv: bool,
    repair: bool = False,
) -> tuple[str, str, str | None]:
    """Build air-gap-safe `--no-deps --no-index` install command targeting a digest-addressed venv."""
    lines: list[str] = ["set -eu"]
    lines.append(f"BASE_PY={shlex.quote(base_python)}")
    wheel_vars: list[str] = []
    for idx, (rpath, rsha) in enumerate(staged_wheels):
        wvar = f"WHL_{idx}"
        lines.append(f"{wvar}={shlex.quote(rpath)}")
        lines.append(f'ACTUAL=$("$BASE_PY" -I -c {shlex.quote(_REMOTE_SHA256_CODE)} "${wvar}")')
        lines.append(f'test "$ACTUAL" = {shlex.quote(rsha)}')
        wheel_vars.append(f'"${wvar}"')
    wheels_arg = " ".join(wheel_vars)

    # Keep the shell's open description alive until the install exits. This
    # works on minimal workers without a separate flock executable. A second
    # cold start must never remove the first worker's live interpreter.
    lines.extend([
        f"VENV_DIR={shlex.quote(remote_venv_dir)}",
        'mkdir -p -- "$(dirname "$VENV_DIR")"',
        'exec 9>>"$VENV_DIR.lock"',
        '"$BASE_PY" -I -c \'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)\'',
    ])
    if not repair:
        stamp_dir = remote_venv_dir if has_venv else f"{remote_venv_dir}/site-packages"
        ready = f"{remote_venv_dir}/bin/python" if has_venv else stamp_dir
        lines.extend([
            f"STAMP={shlex.quote(stamp_dir + '/' + _VENV_DIGEST_STAMP_FILENAME)}",
            f'if test -x {shlex.quote(ready)} && test -f "$STAMP" && IFS= read -r BUILT < "$STAMP" '
            f'&& test "$BUILT" = {shlex.quote(stage_digest)}; then printf \'%s\\n\' {shlex.quote(ready)}; exit 0; fi',
        ])
    if has_venv:
        venv_py = f"{remote_venv_dir}/bin/python"
        lines.extend(
            [
                'rm -rf -- "$VENV_DIR"',
                '"$BASE_PY" -m venv --without-pip --system-site-packages "$VENV_DIR"',
                'VENV_PY="$VENV_DIR/bin/python"',
                'VENV_SITE=$("$VENV_PY" -c \'import sysconfig; print(sysconfig.get_path("purelib"))\')',
                '"$BASE_PY" -I -c \'import os, sys; '
                'out = os.path.join(sys.argv[1], "_mindie_base_venv.pth"); '
                'bases = tuple(os.path.realpath(b) for b in (sys.base_prefix, sys.base_exec_prefix) if b); '
                'dirs = list(dict.fromkeys(p for p in sys.path if p and os.path.isdir(p) '
                'and os.path.basename(p.rstrip(os.sep)) in ("site-packages", "dist-packages") '
                'and not any(os.path.realpath(p).startswith(b + os.sep) or os.path.realpath(p) == b for b in bases))); '
                'open(out, "w", encoding="utf-8").write("\\n".join(dirs) + "\\n") if sys.prefix != sys.base_prefix and dirs else None\' "$VENV_SITE"',
                f'"$BASE_PY" -m pip install --no-deps --no-index --ignore-installed --no-warn-script-location --target "$VENV_SITE" {wheels_arg}',
                f'printf \'%s\\n\' {shlex.quote(stage_digest)} > "$VENV_DIR/{_VENV_DIGEST_STAMP_FILENAME}"',
                'printf \'%s\\n\' "$VENV_PY"',
            ]
        )
        return "; ".join(lines), venv_py, None

    stage_site = f"{remote_venv_dir}/site-packages"
    lines.extend(
        [
            f"STAGE_SITE={shlex.quote(stage_site)}",
            'mkdir -p -- "$STAGE_SITE"',
            f'"$BASE_PY" -m pip install --no-deps --no-index --ignore-installed --no-warn-script-location --target "$STAGE_SITE" {wheels_arg}',
            f'printf \'%s\\n\' {shlex.quote(stage_digest)} > "$STAGE_SITE/{_VENV_DIGEST_STAMP_FILENAME}"',
            'printf \'%s\\n\' "$STAGE_SITE"',
        ]
    )
    return "; ".join(lines), base_python, stage_site


def _remote_python_version_pair(probe: Mapping[str, Any]) -> tuple[int, int] | None:
    version = probe.get("python_version_info")
    if (
        isinstance(version, (list, tuple))
        and len(version) >= 2
        and all(type(part) is int and part >= 0 for part in version)
        and version[0] > 0
    ):
        return version[0], version[1]
    return None


def _has_python_capability_evidence(probe: Mapping[str, Any]) -> bool:
    return type(probe.get("has_pip")) is bool and type(probe.get("has_venv")) is bool


def sync_remote_package(
    package_name: SyncPackageName,
    required_specifier: str = ">=0.2.0",
    *,
    target_host: str,
    target_container: str | None = None,
    wheel_path: Path | None = None,
    source_root: Path | None = None,
    package_version: str = "0.2.0",
    python_bin: str = "python3",
    discover_python: bool | None = None,
    remote_runner: RemoteRunnerFn | None = None,
    push_file_fn: PushFileFn | None = None,
    expected_digest: str | None = None,
    entry_point: str | None = None,
    require_exact_digest: bool | None = None,
) -> WheelSyncReceipt:
    """Sync canonical unified wheel + declared runtime deps into an isolated digest-addressed remote venv.

    [Cohesive-Pipeline] Implements air-gap-safe exact-digest staging:
    0. Auto-discover Python >= 3.11 on live remote hosts (failing fast with `REMOTE_PYTHON_TOO_OLD` if only <3.11).
    1. 1-RTT remote probe (`installed_ver`, `installed_digest`, `digest_venv_ready`, `has_pip`, `has_venv`,
       `missing_runtime_deps`, `has_entry_point`, `wheel_cache_dir`, `venv_root`, `python_version`).
    2. Exact build-digest certification (NEVER loose `>=0.2.0` when a build digest is known) + worker entry-point smoke.
    3. If `has_pip` -> push canonical unified `.whl` (+ local pure-Python runtime dep wheels if missing on remote)
       with SHA-256 verification and offline `--no-deps --no-index` install into an isolated digest-addressed venv.
    4. Else (closed no-pip container) -> recursive full-tree `tar.gz` (with digest stamp) + SHA-256 + atomic `mv` swap.
    5. Verify `<1s` isolated `python3 -I` smoke covering package modules, declared runtime deps, worker entry point,
       and exact build digest (blocking `mindie_sim` for `mindie-profiler`).
    """
    started = time.monotonic()
    try:
        package_version = str(Version(package_version))
    except (TypeError, ValueError) as exc:
        raise WheelSyncError("Staging requires a valid package version.", error_code="PACKAGE_VERSION_INVALID") from exc
    runner = remote_runner if remote_runner is not None else _default_remote_runner
    pusher = push_file_fn if push_file_fn is not None else _default_push_file
    runtime_deps = _load_declared_runtime_dependencies(source_root)
    resolved_digest = _resolve_expected_digest(
        package_name,
        expected_digest=expected_digest,
        wheel_path=wheel_path,
        source_root=source_root,
        package_version=package_version,
        require_exact_digest=require_exact_digest is not False or entry_point is not None,
    )

    effective_python = python_bin
    should_discover_early = (
        bool(discover_python)
        if discover_python is not None
        else (remote_runner is None and python_bin in ("python3", "python", "/usr/bin/python3"))
    )
    if should_discover_early:
        py_probe = discover_remote_python(
            target_host,
            requested_python=python_bin,
            target_container=target_container,
            remote_runner=runner,
        )
        if py_probe.python_bin:
            effective_python = py_probe.python_bin

    probe = _probe_remote_package(
        target_host,
        package_name,
        effective_python,
        runner,
        expected_digest=resolved_digest,
        entry_point=entry_point,
        runtime_dependencies=runtime_deps,
    )
    version_pair = _remote_python_version_pair(probe)
    if (
        (version_pair is None or version_pair < MIN_REMOTE_PYTHON_VERSION or not _has_python_capability_evidence(probe))
        and discover_python is not False
        and not should_discover_early
    ):
        py_probe = discover_remote_python(
            target_host,
            requested_python=effective_python,
            target_container=target_container,
            remote_runner=runner,
        )
        if py_probe.python_bin:
            effective_python = py_probe.python_bin
            probe = _probe_remote_package(
                target_host, package_name, effective_python, runner,
                expected_digest=resolved_digest, entry_point=entry_point, runtime_dependencies=runtime_deps,
            )
            version_pair = _remote_python_version_pair(probe)
    if version_pair is None or not _has_python_capability_evidence(probe):
        raise WheelSyncError(
            f"Remote Python probe on {target_host!r} lacks valid version, pip, or venv evidence.",
            error_code="REMOTE_PYTHON_PROBE_INVALID",
        )
    if version_pair < MIN_REMOTE_PYTHON_VERSION:
        raise WheelSyncError(
            f"Remote Python {version_pair[0]}.{version_pair[1]} on {target_host!r} is below the supported minimum.",
            error_code="REMOTE_PYTHON_TOO_OLD",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    if isinstance(probe.get("python_executable"), str) and posixpath.isabs(probe["python_executable"]):
        effective_python = probe["python_executable"]
    installed_ver = probe.get("installed_ver")
    has_pip = probe["has_pip"]
    has_venv = probe["has_venv"]
    raw_cache_dir = probe.get("wheel_cache_dir")
    resolved_wheel_cache = (
        raw_cache_dir.rstrip("/")
        if isinstance(raw_cache_dir, str) and raw_cache_dir.startswith("/")
        else "/tmp/mindie-agent-cache/wheels"
    )
    cache_base = resolved_wheel_cache.rsplit("/", 1)[0] or "/tmp"
    resolved_stage_root = f"{cache_base}/staged"
    raw_venv_root = probe.get("venv_root")
    resolved_venv_root = (
        raw_venv_root.rstrip("/")
        if isinstance(raw_venv_root, str) and raw_venv_root.startswith("/")
        else f"{cache_base}/venvs"
    )
    missing_deps = probe.get("missing_runtime_deps")
    if not isinstance(missing_deps, list) or not all(isinstance(dep, str) and dep for dep in missing_deps):
        raise WheelSyncError(
            f"Remote package probe on {target_host!r} lacks runtime dependency evidence.",
            error_code="REMOTE_PROBE_INVALID",
        )

    needed = {canonicalize_name(dep) for dep in missing_deps}
    missing_requirements = [
        req for req in runtime_deps if canonicalize_name(Requirement(req).name) in needed
    ]
    if needed != {canonicalize_name(Requirement(req).name) for req in missing_requirements}:
        raise WheelSyncError("Remote probe reported undeclared dependencies.", error_code="REMOTE_PROBE_INVALID")

    # Branch 1: exact-digest already_compatible (0 uploads, 0 installs).
    if resolved_digest is not None:
        raw_venv_py = probe.get("digest_venv_python")
        if (
            probe.get("digest_venv_ready") is True
            and isinstance(raw_venv_py, str)
            and posixpath.isabs(raw_venv_py)
            and raw_venv_py == f"{resolved_venv_root}/{resolved_digest[:16]}/bin/python"
        ):
            venv_py = raw_venv_py.strip()
            if _run_remote_smoke(
                target_host,
                package_name,
                venv_py,
                runner,
                entry_point=entry_point,
                require_runtime_deps=True,
                expected_digest=resolved_digest,
                runtime_dependencies=runtime_deps,
                expected_version=package_version,
            ):
                return WheelSyncReceipt(
                    package_name=package_name,
                    mode="already_compatible",
                    target_host=target_host,
                    target_container=target_container,
                    required_specifier=f"sha256:{resolved_digest[:16]}",
                    installed_version=package_version,
                    wheel_sha256=resolved_digest,
                    remote_pythonpath=None,
                    import_smoke_passed=True,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    remote_python_bin=venv_py,
                )

        raw_installed_digest = probe.get("installed_digest")
        if (
            isinstance(raw_installed_digest, str)
            and raw_installed_digest == resolved_digest
            and probe.get("has_module") is True
            and not missing_deps
            and (entry_point is None or probe.get("has_entry_point") is True)
            and _run_remote_smoke(
                target_host,
                package_name,
                effective_python,
                runner,
                entry_point=entry_point,
                require_runtime_deps=True,
                expected_digest=resolved_digest,
                runtime_dependencies=runtime_deps,
                expected_version=package_version,
            )
        ):
            return WheelSyncReceipt(
                package_name=package_name,
                mode="already_compatible",
                target_host=target_host,
                target_container=target_container,
                required_specifier=f"sha256:{resolved_digest[:16]}",
                installed_version=package_version,
                wheel_sha256=resolved_digest,
                remote_pythonpath=None,
                import_smoke_passed=True,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                remote_python_bin=effective_python,
            )
    elif (
        isinstance(installed_ver, str)
        and installed_ver.strip()
        and probe.get("has_module") is True
        and not missing_deps
    ):
        try:
            compatible = check_version_specifier(installed_ver, required_specifier)
        except ValueError:
            compatible = False
        if compatible:
            smoke_ok = _run_remote_smoke(
                target_host,
                package_name,
                effective_python,
                runner,
                entry_point=entry_point,
                runtime_dependencies=runtime_deps,
                expected_version=installed_ver,
            )
            if not smoke_ok:
                raise WheelSyncError(
                    f"Remote {package_name}=={installed_ver} matched {required_specifier!r} "
                    "but failed isolated import smoke.",
                    error_code="REMOTE_SMOKE_FAILED",
                )
            return WheelSyncReceipt(
                package_name=package_name,
                mode="already_compatible",
                target_host=target_host,
                target_container=target_container,
                required_specifier=required_specifier,
                installed_version=installed_ver,
                wheel_sha256=None,
                remote_pythonpath=None,
                import_smoke_passed=True,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                remote_python_bin=effective_python,
            )

    stage_digest = resolved_digest if resolved_digest is not None else _compute_local_package_tree_digest(
        package_name, source_root=source_root, package_version=package_version,
    )

    # Branch 2: canonical unified wheel + missing runtime deps into isolated digest-addressed remote venv (air-gap safe).
    if has_pip:
        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        staged_wheels: list[tuple[str, str]] = []
        try:
            temp_dir = tempfile.TemporaryDirectory(prefix="mindie-whl-")
            tmp_root = Path(temp_dir.name)
            if wheel_path is not None:
                local_whl = Path(wheel_path).resolve()
                whl_sha = sha256_file(local_whl)
                if whl_sha != stage_digest:
                    raise WheelSyncError("Local wheel changed before staging", error_code="WHEEL_DIGEST_MISMATCH")
            else:
                canonical_dist, pkg_roots = _discover_unified_package_roots(package_name, source_root)
                primary_import = canonical_dist.replace("-", "_")
                primary_dir = pkg_roots.get(primary_import) or next(iter(pkg_roots.values()))
                extra_roots = {k: v for k, v in pkg_roots.items() if v != primary_dir}
                local_whl, whl_sha = build_pure_python_wheel(
                    canonical_dist,
                    package_version,
                    primary_dir,
                    tmp_root,
                    build_digest=stage_digest,
                    requires_dist=runtime_deps,
                    extra_package_roots=extra_roots or None,
                )
            remote_whl_dir = f"{resolved_wheel_cache}/{stage_digest[:12]}"
            remote_whl_path = f"{remote_whl_dir}/{whl_sha}/{local_whl.name}"
            pusher(target_host, local_whl, remote_whl_path)
            staged_wheels.append((remote_whl_path, whl_sha))

            # Build installed dependencies locally for an offline install.
            for req_spec in missing_requirements:
                dep_whl_path, dep_whl_sha = _build_local_runtime_dep_wheel(req_spec, tmp_root)
                remote_dep_path = f"{remote_whl_dir}/{dep_whl_sha}/{dep_whl_path.name}"
                pusher(target_host, dep_whl_path, remote_dep_path)
                staged_wheels.append((remote_dep_path, dep_whl_sha))
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()

        remote_venv_dir = f"{resolved_venv_root}/{stage_digest[:16]}"
        install_cmd, default_cert_py, default_cert_pp = _build_remote_venv_install_cmd(
            base_python=effective_python,
            remote_venv_dir=remote_venv_dir,
            staged_wheels=staged_wheels,
            stage_digest=stage_digest,
            has_venv=has_venv,
            repair=probe.get("digest_venv_ready") is True,
        )
        res = runner(target_host, install_cmd, None, 120.0)
        if not res.ok:
            raise WheelSyncError(
                f"Remote wheel install failed on {target_host} (exit {res.exit_code}): "
                f"{res.stderr or res.error_message or 'check staged checksums and Python environment'}",
                error_code="REMOTE_WHEEL_INSTALL_FAILED",
                exit_code=ExitCode.UNCERTAIN if res.status == "unknown" else ExitCode.RUNTIME_ERROR,
            )
        cert_python = default_cert_py
        cert_pythonpath = default_cert_pp

        smoke_ok = _run_remote_smoke(
            target_host,
            package_name,
            cert_python,
            runner,
            pythonpath=cert_pythonpath,
            entry_point=entry_point,
            require_runtime_deps=True,
            expected_digest=stage_digest,
            runtime_dependencies=runtime_deps,
            expected_version=package_version,
        )
        if not smoke_ok:
            raise WheelSyncError(
                f"Remote wheel {package_name}=={package_version} (digest={stage_digest[:12]}) "
                "failed isolated import/entry-point smoke.",
                error_code="REMOTE_SMOKE_FAILED",
            )
        return WheelSyncReceipt(
            package_name=package_name,
            mode="wheel_installed",
            target_host=target_host,
            target_container=target_container,
            required_specifier=f"sha256:{stage_digest[:16]}",
            installed_version=package_version,
            wheel_sha256=whl_sha,
            remote_pythonpath=cert_pythonpath,
            import_smoke_passed=True,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            remote_python_bin=cert_python,
        )

    # Branch 3: closed no-pip container -> recursive full-package-tree tar.gz + atomic mv swap.
    engine = {"mindie-sim": "sim", "mindie-profiler": "profiler"}.get(package_name)
    wheel_source = wheel_path
    if wheel_source is not None and engine is None:
        raise WheelSyncError("A supplied unified wheel requires remote pip", error_code="REMOTE_WHEEL_PIP_REQUIRED")
    extra_tar_roots: dict[str, Path] = {}
    if wheel_source is None:
        pkg_dir, _ = _discover_package_root(package_name, source_root)

    for req_spec in missing_requirements:
        _, dep_mod, _, dep_path = _runtime_dependency_source(req_spec)
        extra_tar_roots[dep_mod] = dep_path

    with tempfile.TemporaryDirectory(prefix="mindie-stage-") as stage_tmp:
        stage_root = Path(stage_tmp)
        if wheel_source is not None and engine is not None:
            pkg_dir = _extract_wheel_engine(wheel_source, stage_root, engine, stage_digest)
        tar_path = stage_root / f"{package_name}-{package_version}.tar.gz"
        tar_sha, _ = build_full_package_tarball(
            pkg_dir,
            tar_path,
            top_package_name="mindie_agent",
            extra_package_roots=extra_tar_roots or None,
            build_digest=stage_digest,
            engine=engine,
            package_version=package_version,
        )
        stage_slug = f"{package_name}-{package_version}-{stage_digest[:12]}"
        remote_tar = f"{resolved_stage_root}/{stage_slug}.tar.gz"
        remote_stage_dir = f"{resolved_stage_root}/{stage_slug}"
        pusher(target_host, tar_path, remote_tar)

    stage_cmd = (
        "set -eu; "
        f"TAR_PATH={shlex.quote(remote_tar)}; "
        f"FINAL_DIR={shlex.quote(remote_stage_dir)}; "
        'BASE_DIR=$(dirname "$FINAL_DIR"); '
        'mkdir -p "$BASE_DIR"; '
        f'ACTUAL=$({shlex.quote(effective_python)} -I -c {shlex.quote(_REMOTE_SHA256_CODE)} "$TAR_PATH"); '
        f'test "$ACTUAL" = {shlex.quote(tar_sha)}; '
        'TMP_DIR=$(mktemp -d "${BASE_DIR}/.tmp.XXXXXX"); '
        'trap \'rm -rf -- "$TMP_DIR"\' EXIT; '
        'tar -xzf "$TAR_PATH" -C "$TMP_DIR"; '
        'rm -rf -- "${FINAL_DIR}.old"; '
        'if [ -e "$FINAL_DIR" ]; then mv "$FINAL_DIR" "${FINAL_DIR}.old"; fi; '
        'mv "$TMP_DIR" "$FINAL_DIR"; '
        'rm -rf -- "${FINAL_DIR}.old"; '
        'printf "%s\\n" "$FINAL_DIR"'
    )
    stage_res = runner(target_host, stage_cmd, None, 120.0)
    if not stage_res.ok:
        raise WheelSyncError(
            f"Offline full-tree staging failed on {target_host}: "
            f"{stage_res.stderr or stage_res.error_message}",
            error_code="REMOTE_SOURCE_STAGE_FAILED",
            exit_code=ExitCode.UNCERTAIN if stage_res.status == "unknown" else ExitCode.RUNTIME_ERROR,
        )
    resolved_remote_pythonpath = remote_stage_dir
    smoke_ok = _run_remote_smoke(
        target_host,
        package_name,
        effective_python,
        runner,
        pythonpath=resolved_remote_pythonpath,
        entry_point=entry_point,
        require_runtime_deps=True,
        expected_digest=stage_digest,
        runtime_dependencies=runtime_deps,
    )
    if not smoke_ok:
        raise WheelSyncError(
            f"Offline staged {package_name} at {resolved_remote_pythonpath} failed isolated import smoke.",
            error_code="REMOTE_SMOKE_FAILED",
        )
    return WheelSyncReceipt(
        package_name=package_name,
        mode="source_tree_fallback",
        target_host=target_host,
        target_container=target_container,
        required_specifier=f"sha256:{stage_digest[:16]}",
        installed_version=package_version,
        wheel_sha256=tar_sha,
        remote_pythonpath=resolved_remote_pythonpath,
        import_smoke_passed=True,
        elapsed_ms=int((time.monotonic() - started) * 1000),
        remote_python_bin=effective_python,
    )


ensure_remote_package = sync_remote_package

_REMOTE_STAGE_CACHE_SCHEMA = "mindie-remote-stage-cache/3"


def _resolve_remote_stage_cache_dir(stage_cache_dir: Path | None = None) -> Path:
    if stage_cache_dir is not None:
        return Path(stage_cache_dir).expanduser()
    return Path.home() / ".cache" / "mindie-agent" / "remote-stage"


def _compute_local_package_tree_digest(
    package_name: SyncPackageName,
    *,
    source_root: Path | None = None,
    package_version: str = "0.2.0",
) -> str:
    """Compute a deterministic content SHA-256 digest over canonical local package tree(s) + runtime deps."""
    canonical_dist, pkg_roots = _discover_unified_package_roots(package_name, source_root)
    runtime_deps = _load_declared_runtime_dependencies(source_root)
    hasher = hashlib.sha256()
    hasher.update(f"{canonical_dist}:{package_version}\n".encode())
    if "mindie_agent" in pkg_roots:
        hasher.update(_sim_entry_points(pkg_roots["mindie_agent"]))
    for dep in runtime_deps:
        hasher.update(f"dep:{dep}\n".encode())
    for top_pkg in sorted(pkg_roots):
        pkg_dir = pkg_roots[top_pkg]
        for fpath in _iter_package_tree_files(pkg_dir):
            rel = fpath.relative_to(pkg_dir).as_posix()
            try:
                data = fpath.read_bytes()
            except TimeoutError:
                raise
            except OSError as exc:
                raise WheelSyncError(f"Cannot hash local package file {fpath}: {exc}", error_code="LOCAL_DIGEST_UNAVAILABLE") from exc
            hasher.update(f"{top_pkg}/{rel}:{len(data)}\n".encode())
            hasher.update(hashlib.sha256(data).digest())
    return hasher.hexdigest()


def _stage_cache_entry_path(
    cache_dir: Path,
    *,
    target_host: str,
    target_container: str | None,
    package_name: str,
    local_digest: str,
    entry_point: str | None = None,
) -> Path:
    ep_norm = (entry_point or "").strip()
    key_raw = f"{target_host}|{target_container or ''}|{package_name}|{local_digest}|{ep_norm}"
    slug = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    safe_pkg = re.sub(r"[^A-Za-z0-9_.-]", "_", package_name)
    return cache_dir / f"{safe_pkg}-{slug}.json"


def _read_stage_cache_receipt(
    cache_dir: Path,
    *,
    target_host: str,
    target_container: str | None,
    package_name: SyncPackageName,
    package_version: str,
    local_digest: str,
    entry_point: str | None = None,
) -> WheelSyncReceipt | None:
    ep_norm = (entry_point or "").strip()
    entry_path = _stage_cache_entry_path(
        cache_dir,
        target_host=target_host,
        target_container=target_container,
        package_name=package_name,
        local_digest=local_digest,
        entry_point=ep_norm or None,
    )
    try:
        if not entry_path.is_file():
            return None
        doc = json.loads(entry_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        record_degraded("remote_stage_cache_read_failed", f"{entry_path}: {type(exc).__name__}: {exc}")
        return None
    if not _is_sha256(local_digest) or not isinstance(doc, Mapping) or not {
        "target_container", "remote_pythonpath", "remote_python_bin",
    } <= doc.keys():
        return None
    required_specifier = f"sha256:{local_digest[:16]}"
    identity = {
        "schema": _REMOTE_STAGE_CACHE_SCHEMA,
        "target_host": target_host,
        "target_container": target_container,
        "package_name": package_name,
        "local_digest": local_digest,
        "entry_point": ep_norm,
        "required_specifier": required_specifier,
        "installed_version": package_version,
    }
    if any(doc.get(key) != value for key, value in identity.items()) or doc.get("import_smoke_passed") is not True:
        return None
    try:
        Version(package_version)
    except ValueError as exc:
        record_degraded("stage_receipt_invalid", type(exc).__name__)
        return None
    mode = doc.get("mode")
    interpreter = doc["remote_python_bin"]
    staged_path = doc["remote_pythonpath"]
    artifact_digest = doc.get("wheel_sha256")
    if not _is_sha256(artifact_digest) or not isinstance(interpreter, str) or not posixpath.isabs(interpreter):
        return None
    if mode == "already_compatible":
        if staged_path is not None or artifact_digest != local_digest:
            return None
    elif mode == "wheel_installed":
        if staged_path is None:
            if not interpreter.endswith(f"/{local_digest[:16]}/bin/python"):
                return None
        elif not isinstance(staged_path, str) or not (
            posixpath.isabs(staged_path) and staged_path.endswith(f"/{local_digest[:16]}/site-packages")
        ):
            return None
    elif mode == "source_tree_fallback":
        if not isinstance(staged_path, str) or not (
            posixpath.isabs(staged_path)
            and posixpath.basename(staged_path) == f"{package_name}-{package_version}-{local_digest[:12]}"
        ):
            return None
    else:
        return None
    return WheelSyncReceipt(
        package_name=package_name,
        mode=mode,
        target_host=target_host,
        target_container=target_container,
        required_specifier=required_specifier,
        installed_version=package_version,
        wheel_sha256=artifact_digest,
        remote_pythonpath=staged_path,
        import_smoke_passed=True,
        elapsed_ms=0,
        remote_python_bin=interpreter,
    )


def _write_stage_cache_receipt(
    cache_dir: Path,
    receipt: WheelSyncReceipt,
    *,
    local_digest: str,
    entry_point: str | None = None,
) -> None:
    ep_norm = (entry_point or "").strip()
    entry_path = _stage_cache_entry_path(
        cache_dir,
        target_host=receipt.target_host,
        target_container=receipt.target_container,
        package_name=receipt.package_name,
        local_digest=local_digest,
        entry_point=ep_norm or None,
    )
    payload = {
        "schema": _REMOTE_STAGE_CACHE_SCHEMA,
        "target_host": receipt.target_host,
        "target_container": receipt.target_container,
        "package_name": receipt.package_name,
        "required_specifier": receipt.required_specifier,
        "local_digest": local_digest,
        "entry_point": ep_norm,
        "mode": receipt.mode,
        "installed_version": receipt.installed_version,
        "wheel_sha256": receipt.wheel_sha256,
        "remote_pythonpath": receipt.remote_pythonpath,
        "remote_python_bin": receipt.remote_python_bin,
        "import_smoke_passed": receipt.import_smoke_passed,
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(entry_path, json.dumps(payload, sort_keys=True) + "\n", mode=0o600)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("remote_stage_cache_write_failed", f"{entry_path}: {type(exc).__name__}: {exc}")


def _invalidate_stage_cache_receipt(
    cache_dir: Path,
    *,
    target_host: str,
    target_container: str | None,
    package_name: str,
    local_digest: str,
    entry_point: str | None = None,
) -> None:
    ep_norm = (entry_point or "").strip()
    entry_path = _stage_cache_entry_path(
        cache_dir,
        target_host=target_host,
        target_container=target_container,
        package_name=package_name,
        local_digest=local_digest,
        entry_point=ep_norm or None,
    )
    try:
        if entry_path.is_file():
            entry_path.unlink()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("remote_stage_cache_invalidation_failed", f"{entry_path}: {exc}")


def _sync_remote_package_cached(
    package_name: SyncPackageName,
    *,
    target_host: str,
    target_container: str | None = None,
    required_specifier: str = ">=0.2.0",
    package_version: str = "0.2.0",
    python_bin: str = "python3",
    discover_python: bool | None = None,
    source_root: Path | None = None,
    stage_cache_dir: Path | None = None,
    remote_runner: RemoteRunnerFn | None = None,
    push_file_fn: PushFileFn | None = None,
    bypass_cache: bool = False,
    entry_point: str | None = None,
) -> tuple[WheelSyncReceipt, bool, str]:
    """Run exact-digest-cached remote package sync under ~/.cache/mindie-agent/remote-stage/ (0 ms on repeat)."""
    cache_dir = _resolve_remote_stage_cache_dir(stage_cache_dir)
    local_digest = _compute_local_package_tree_digest(
        package_name,
        source_root=source_root,
        package_version=package_version,
    )
    if not bypass_cache:
        cached = _read_stage_cache_receipt(
            cache_dir,
            target_host=target_host,
            target_container=target_container,
            package_name=package_name,
            package_version=package_version,
            local_digest=local_digest,
            entry_point=entry_point,
        )
        if cached is not None and cached.remote_python_bin is not None and _run_remote_smoke(
            target_host, package_name, cached.remote_python_bin, remote_runner or _default_remote_runner,
            pythonpath=cached.remote_pythonpath,
            entry_point=entry_point,
            require_runtime_deps=True,
            expected_digest=local_digest,
            runtime_dependencies=_load_declared_runtime_dependencies(source_root),
            expected_version=package_version if cached.mode != "source_tree_fallback" else None,
        ):
            return cached, True, local_digest
    synced = sync_remote_package(
        package_name,
        required_specifier,
        target_host=target_host,
        target_container=target_container,
        source_root=source_root,
        package_version=package_version,
        python_bin=python_bin,
        discover_python=discover_python,
        remote_runner=remote_runner,
        push_file_fn=push_file_fn,
        expected_digest=local_digest,
        entry_point=entry_point,
        require_exact_digest=True,
    )
    _write_stage_cache_receipt(
        cache_dir,
        synced,
        local_digest=local_digest,
        entry_point=entry_point,
    )
    return synced, False, local_digest


def _is_generic_python_argv0(tok: str) -> bool:
    if not tok:
        return False
    if tok in ("python3", "python", "/usr/bin/python3", sys.executable):
        return True
    base = posixpath.basename(tok.replace("\\", "/")).lower().removesuffix(".exe")
    return base in ("python", "python3") or bool(re.fullmatch(r"python3\.\d+[a-z]?", base))


def _extract_worker_entry_point(command_argv: Sequence[str]) -> str | None:
    """Read Python's module operand without inspecting script or module arguments."""
    argv = iter(command_argv)
    executable = next(argv, "")
    if posixpath.basename(executable) == "env":
        executable = next(argv, "")
    if not _is_generic_python_argv0(executable):
        return None
    for token in argv:
        if token == "--check-hash-based-pycs":
            next(argv, None)
            continue
        if token.startswith("--") or not token.startswith("-") or token == "-":
            return None
        options = token[1:]
        while options[:1] and options[0] in "bBdEiIOPqRsSuvx":
            options = options[1:]
        if options.startswith("m"):
            return options[1:] or next(argv, None)
        if options[:1] in {"W", "X"}:
            if len(options) == 1:
                next(argv, None)
        elif options:
            return None
    return None


def _resolve_sync_packages_for_command(
    policy: OffloadPolicy,
    command_argv: Sequence[str],
) -> tuple[SyncPackageName, ...]:
    module = _detect_argv_external_module(command_argv)
    if module in {"mindie_agent.sim", "mindie_sim"}:
        return ("mindie-sim",)
    if module in {"mindie_agent.profiler", "mindie_profiler"}:
        return ("mindie-profiler",)
    if module == "mindie_agent":
        return ("mindie-agent",)
    if policy.command_domain in {"sim", "workflow"}:
        return ("mindie-sim",)
    if policy.command_domain == "profiler":
        return ("mindie-profiler",)
    return ()


def _inject_remote_pythonpath(
    env_pairs: list[tuple[str, str]],
    remote_pythonpath: str | None,
) -> list[tuple[str, str]]:
    if not remote_pythonpath:
        return env_pairs
    updated: list[tuple[str, str]] = []
    found = False
    for k, v in env_pairs:
        if k == "PYTHONPATH":
            parts = [p for p in v.split(":") if p]
            if remote_pythonpath not in parts:
                parts.insert(0, remote_pythonpath)
            updated.append((k, ":".join(parts)))
            found = True
        else:
            updated.append((k, v))
    if not found:
        updated.append(("PYTHONPATH", remote_pythonpath))
    return updated


def _detect_argv_external_module(command_argv: Sequence[str]) -> str | None:
    """Return the package owning the exact Python module operand."""
    entry = _extract_worker_entry_point(command_argv)
    if entry is None:
        return None
    for module in ("mindie_agent.sim", "mindie_agent.profiler", "mindie_agent", "mindie_sim", "mindie_profiler"):
        if entry == module or entry.startswith(module + "."):
            return module
    return None


def is_local_external_module_installed(module_name: str) -> bool:
    """Return True if a bundled runtime module (`mindie_sim`/`mindie_profiler`) is findable locally."""
    parts = module_name.split(".")
    if not module_name or any(not p for p in parts):
        return False
    return all(importlib.util.find_spec(".".join(parts[:i])) is not None for i in range(1, len(parts) + 1))


def detect_missing_external_package(stderr_text: str) -> str | None:
    """Detect missing `mindie_sim` / `mindie_profiler` runtime module from Python stderr."""
    match = _MISSING_EXTERNAL_MODULE_RE.search(stderr_text)
    if match is None:
        return None
    return _EXTERNAL_MODULE_TO_PACKAGE.get(match.group(1).lower())


def missing_external_package_remediation(
    package_name: str,
    *,
    location: str = "local",
    target_host: str | None = None,
) -> str:
    """Build actionable unified mindie-agent remediation text for a missing bundled runtime module."""
    if location == "remote" and target_host:
        return (
            f"Runtime module `{package_name}` (bundled in `mindie-agent`) is unavailable in the remote "
            f"Python environment on `{target_host}`. Run `mindie doctor --remote {target_host}` to verify "
            "the remote environment, repair your installation with `mindie update --repair` so remote staging "
            "can sync automatically, or target another configured host via `--target <host>`."
        )
    return (
        f"Runtime module `{package_name}` (bundled in `mindie-agent`) is unavailable in this Python "
        "environment. Verify your installation with `mindie doctor` and repair with `mindie update --repair`, "
        "or offload execution to a registered remote Linux/Ascend host via `--target auto`."
    )


_STDERR_TAIL_MAX_BYTES = 512
_CHILD_TRACE_MAX_BYTES = 2048


def _parse_degraded_reason_entry(raw: object) -> DegradedReason:
    if isinstance(raw, DegradedReason):
        return raw
    if isinstance(raw, Mapping):
        return DegradedReason(
            code=str(raw.get("code") or "child_degraded"),
            component=str(raw.get("component") or "child"),
            fallback_used=str(raw.get("fallback_used") or "unknown"),
            original_error=str(raw.get("original_error") or ""),
            impact=str(raw.get("impact") or ""),
        )
    parts = str(raw).split(":", 2)
    code = parts[0] or "child_degraded"
    fallback = parts[1] if len(parts) > 1 and parts[1] else "unknown"
    orig_err = parts[2] if len(parts) > 2 else ""
    return DegradedReason(
        code=code,
        component="child",
        fallback_used=fallback,
        original_error=orig_err,
        impact="propagated from child trace",
    )


def _extract_payload_and_dfx(
    stdout_bytes: bytes,
    stderr_text: str,
    *,
    max_return_bytes: int,
) -> tuple[str | None, Mapping[str, Any] | None, str | None, str | None, bool, tuple[DegradedReason, ...]]:
    """Extract bounded stdout_text, parsed_json, redacted stderr_tail, child_trace_json, and degraded state."""
    cap = max(1, int(max_return_bytes))
    bounded_stdout = (
        stdout_bytes[:cap].decode("utf-8", errors="replace") if stdout_bytes else None
    )
    parsed_json: Mapping[str, Any] | None = None
    if stdout_bytes:
        raw_str = stdout_bytes.decode("utf-8", errors="replace").strip()
        if raw_str.startswith("{"):
            try:
                loaded = json.loads(raw_str)
                if isinstance(loaded, dict):
                    parsed_json = loaded
            except json.JSONDecodeError as exc:
                record_degraded("offload_stdout_json_parse_failed", f"{type(exc).__name__}: {exc}")
                parsed_json = None

    child_trace_dict = parse_dfx_trace_sentinel(stderr_text) if stderr_text else None
    child_trace_json: str | None = None
    degraded = False
    reasons: list[DegradedReason] = []
    if child_trace_dict is not None:
        encoded_trace = json.dumps(child_trace_dict, ensure_ascii=False, separators=(",", ":"))
        tb = encoded_trace.encode("utf-8")
        if len(tb) > _CHILD_TRACE_MAX_BYTES:
            encoded_trace = tb[:_CHILD_TRACE_MAX_BYTES].decode("utf-8", errors="ignore")
        child_trace_json = encoded_trace
        if child_trace_dict.get("degraded"):
            degraded = True
        entries = child_trace_dict.get("degraded_reasons") or []
        for item in entries if isinstance(entries, list) else [entries]:
            reasons.append(_parse_degraded_reason_entry(item))
            degraded = True

    visible_stderr_lines = [
        ln for ln in (stderr_text or "").splitlines() if not ln.strip().startswith(DFX_TRACE_SENTINEL)
    ]
    visible_stderr = "\n".join(visible_stderr_lines).strip()
    stderr_tail: str | None = None
    if visible_stderr:
        redacted = redact_local(visible_stderr)[0].redacted_text
        rb = redacted.encode("utf-8")
        if len(rb) > _STDERR_TAIL_MAX_BYTES:
            redacted = rb[-_STDERR_TAIL_MAX_BYTES:].decode("utf-8", errors="ignore")
        stderr_tail = redacted

    return (
        bounded_stdout,
        parsed_json,
        stderr_tail,
        child_trace_json,
        degraded,
        tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class _PreparedRemoteSync:
    primary_receipt: WheelSyncReceipt | None
    receipts: tuple[WheelSyncReceipt, ...] = ()
    cached_entries: tuple[tuple[SyncPackageName, str, str | None], ...] = ()
    remote_python_bin: str | None = None


def _prepare_remote_sync(
    policy: OffloadPolicy,
    decision: OffloadDecision,
    command_argv: Sequence[str],
    *,
    wheel_sync: WheelSyncReceipt | None,
    auto_sync_package: bool | None,
    remote_runner: RemoteRunnerFn | None,
    push_file_fn: PushFileFn | None,
    stage_cache_dir: Path | None,
    source_root: Path | None,
    prepare_fn: PrepareGatedFn | None = None,
    go_fn: GoGatedFn | None = None,
    bypass_cache: bool = False,
) -> _PreparedRemoteSync:
    """Run live exact-digest-cached remote package sync + Python >= 3.11 discovery before remote dispatch."""
    if wheel_sync is not None or decision.location != "remote" or not decision.target_host:
        return _PreparedRemoteSync(
            primary_receipt=wheel_sync,
            receipts=(wheel_sync,) if wheel_sync is not None else (),
            remote_python_bin=wheel_sync.remote_python_bin if wheel_sync is not None else None,
        )
    is_mocked_dispatch = (remote_runner is not None) or (
        decision.tier is WorkloadTier.T3 and prepare_fn is not None and go_fn is not None
    )
    should_sync = (
        bool(auto_sync_package)
        if auto_sync_package is not None
        else (not is_mocked_dispatch)
    )
    if not should_sync:
        return _PreparedRemoteSync(primary_receipt=None)
    target_pkgs = _resolve_sync_packages_for_command(policy, command_argv)
    if not target_pkgs:
        return _PreparedRemoteSync(primary_receipt=None)

    entry_point = _extract_worker_entry_point(command_argv)
    if (
        len(command_argv) >= 2
        and posixpath.basename(command_argv[0].replace("\\", "/")) == "env"
        and _is_generic_python_argv0(command_argv[1])
    ):
        requested_py = command_argv[1]
    elif command_argv and _is_generic_python_argv0(command_argv[0]):
        requested_py = command_argv[0]
    else:
        requested_py = "python3"
    resolved_py: str | None = None
    receipts: list[WheelSyncReceipt] = []
    cached_entries: list[tuple[SyncPackageName, str, str | None]] = []
    unified_covered: set[str] = set()

    for pkg in target_pkgs:
        pkg_mod = pkg.replace("-", "_")
        if pkg_mod in unified_covered:
            continue
        pkg_ep = entry_point if (entry_point and entry_point.split(".", 1)[0] == pkg_mod) else None
        _, bundled_roots = _discover_unified_package_roots(pkg, source_root)
        synced, from_cache, local_digest = _sync_remote_package_cached(
            pkg,
            target_host=decision.target_host,
            target_container=decision.target_container,
            python_bin=resolved_py or requested_py,
            discover_python=None if resolved_py else True,
            source_root=source_root,
            stage_cache_dir=stage_cache_dir,
            remote_runner=remote_runner,
            push_file_fn=push_file_fn,
            bypass_cache=bypass_cache,
            entry_point=pkg_ep or entry_point,
        )
        receipts.append(synced)
        unified_covered.update(bundled_roots.keys())
        if from_cache:
            cached_entries.append((pkg, local_digest, pkg_ep or entry_point))
        if resolved_py is None and synced.remote_python_bin:
            resolved_py = synced.remote_python_bin

    primary = receipts[0] if receipts else None
    return _PreparedRemoteSync(
        primary_receipt=primary,
        receipts=tuple(receipts),
        cached_entries=tuple(cached_entries),
        remote_python_bin=resolved_py,
    )


def _apply_remote_python_to_argv(
    command_argv: Sequence[str],
    remote_python_bin: str | None,
) -> tuple[str, ...]:
    """Replace the Python interpreter argv slot while preserving spaces as a single verbatim token."""
    if not command_argv or not remote_python_bin:
        return tuple(command_argv)
    if (
        len(command_argv) >= 2
        and posixpath.basename(command_argv[0].replace("\\", "/")) == "env"
        and _is_generic_python_argv0(command_argv[1])
    ):
        return (remote_python_bin, *command_argv[2:])
    if _is_generic_python_argv0(command_argv[0]):
        return (remote_python_bin, *command_argv[1:])
    if (
        len(command_argv) >= 3
        and command_argv[1] == "-m"
        and _detect_argv_external_module(command_argv) is not None
    ):
        return (remote_python_bin, *command_argv[1:])
    return tuple(command_argv)


def execute_offloaded(
    policy: OffloadPolicy,
    decision: OffloadDecision,
    command_argv: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env_overrides: Sequence[tuple[str, str]] = (),
    stdout_json_path: Path | None = None,
    require_json_summary: bool = False,
    wheel_sync: WheelSyncReceipt | None = None,
    lease_receipt: LeaseReceipt | None = None,
    host_state_dir: str | None = None,
    host_queue_client: HostQueueClient | None = None,
    data_home: Path | None = None,
    remote_runner: RemoteRunnerFn | None = None,
    push_file_fn: PushFileFn | None = None,
    auto_sync_package: bool | None = None,
    stage_cache_dir: Path | None = None,
    package_source_root: Path | None = None,
    prepare_fn: PrepareGatedFn | None = None,
    go_fn: GoGatedFn | None = None,
) -> OffloadReceipt:
    """Execute a routed T0-T3 workload locally (core.process.run_owned) or remotely (remote/subreaper)."""
    _assert_cpu_only_worker(policy, command_argv)
    if policy.tier is WorkloadTier.T3:
        require_remote_t3_target(policy)
    if policy.command_domain == "sim" and "torch_npu" in sys.modules:
        raise MindieCoreError(
            "CPU-only simulation violation: torch_npu is imported in process during sim execution.",
            error_code="DEV_ZERO_CTX_VIOLATION",
            remediation="Run `mindie sim` in a clean CPU-only process without importing torch_npu.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )

    base_env = list(env_overrides)
    if decision.location == "remote":
        # An explicit target can reach a container with its own inherited binding.
        # Execute the worker here even when the coordinator had no binding.
        base_env = [(key, value) for key, value in base_env if key != TASK_TARGET_ENV]
        base_env.append((TASK_TARGET_ENV, ""))
    elif decision.location == "local" and policy.tier is not WorkloadTier.T0:
        # A cached local decision must not bypass a task binding set after planning.
        resolve_task_target("local")
    if policy.command_domain == "sim":
        base_env.append(("MINDIE_SIM_ZERO_DEVICE_CTX", "1"))
    if wheel_sync is not None and wheel_sync.remote_pythonpath:
        base_env = _inject_remote_pythonpath(base_env, wheel_sync.remote_pythonpath)

    # Branch A: Local execution (T0 / local T1 / force-local T2) via unified core.process.run_owned.
    if decision.location == "local":
        has_custom_pythonpath = any(k == "PYTHONPATH" for k, _ in base_env)
        target_mod = _detect_argv_external_module(command_argv)
        if (
            target_mod is not None
            and command_argv
            and command_argv[0] == sys.executable
            and not has_custom_pythonpath
            and not is_local_external_module_installed(target_mod)
        ):
            local_package = _EXTERNAL_MODULE_TO_PACKAGE[target_mod]
            return OffloadReceipt(
                decision=decision,
                outcome=OutcomeState.FAILED,
                exit_code=int(ExitCode.PRECONDITION_DENIED),
                returned_bytes=0,
                peak_rss_mib=None,
                elapsed_ms=0,
                remote_job_id=None,
                wheel_sync=wheel_sync,
                shm_cleaned=None,
                stdout_json_path=None,
                error_code="MISSING_EXTERNAL_PACKAGE",
                error_message=(
                    f"Runtime module '{local_package}' (module '{target_mod}') "
                    "is not available in the local Python environment. "
                    + missing_external_package_remediation(local_package, location="local")
                ),
            )

        deadline = Deadline.from_timeout(policy.outer_timeout_s)
        outcome = run_owned(
            ProcessSpec(
                argv=tuple(command_argv),
                deadline=deadline,
                cwd=Path(cwd) if cwd is not None else None,
                env_overrides=tuple(base_env),
                max_capture_bytes=16 * 1024 * 1024,
            )
        )
        child_exit_code = outcome.exit_code
        public_outcome = outcome.outcome
        error_code: str | None = None
        receipt_warning: str | None = None
        if outcome.cancelled:
            exit_code = int(ExitCode.CANCELLED)
            error_code = "CANCELLED"
            public_outcome = OutcomeState.FAILED
        elif outcome.timed_out:
            exit_code = int(ExitCode.RUNTIME_ERROR)
            error_code = "TIMEOUT"
            public_outcome = OutcomeState.FAILED
        elif outcome.outcome is OutcomeState.UNKNOWN:
            exit_code = int(ExitCode.UNCERTAIN)
            error_code = "LOCAL_EXEC_UNCONFIRMED"
        elif outcome.outcome is OutcomeState.SUCCEEDED and child_exit_code == 0:
            exit_code = int(ExitCode.OK)
        else:
            exit_code = child_exit_code or int(ExitCode.RUNTIME_ERROR)
            error_code = "NONZERO_EXIT" if child_exit_code else "LOCAL_EXEC_FAILED"
            public_outcome = OutcomeState.FAILED
        if child_exit_code is not None and child_exit_code != exit_code:
            receipt_warning = f"child_exit_code={child_exit_code}"
        stderr_text = outcome.stderr.decode("utf-8", errors="replace").strip()
        if error_code == "NONZERO_EXIT":
            missing_pkg = detect_missing_external_package(stderr_text)
            if missing_pkg is not None:
                return OffloadReceipt(
                    decision=decision,
                    outcome=OutcomeState.FAILED,
                    exit_code=int(ExitCode.PRECONDITION_DENIED),
                    returned_bytes=len(outcome.stdout),
                    peak_rss_mib=None,
                    elapsed_ms=int(outcome.elapsed_ms),
                    remote_job_id=None,
                    wheel_sync=wheel_sync,
                    shm_cleaned=None,
                    stdout_json_path=None,
                    receipt_warning=f"child_exit_code={child_exit_code}",
                    error_code="MISSING_EXTERNAL_PACKAGE",
                    error_message=(
                        f"Runtime module '{missing_pkg}' is not available in the local Python environment. "
                        + missing_external_package_remediation(missing_pkg, location="local")
                    ),
                )
        written_path: str | None = None
        if stdout_json_path is not None and public_outcome is OutcomeState.SUCCEEDED:
            try:
                atomic_write_bytes(stdout_json_path, outcome.stdout)
                written_path = str(stdout_json_path)
            except TimeoutError:
                raise
            except OSError as exc:
                # Receipt Honesty (P4.1): primary execution succeeded; do not flip outcome to failed.
                receipt_warning = f"local_stdout_json_write_failed:{exc}"
        stdout_text, parsed_json, stderr_tail, child_trace_json, degraded, degraded_reasons = (
            _extract_payload_and_dfx(
                outcome.stdout,
                stderr_text,
                max_return_bytes=policy.max_return_bytes,
            )
        )
        return OffloadReceipt(
            decision=decision,
            outcome=public_outcome,
            exit_code=exit_code,
            returned_bytes=len(outcome.stdout),
            peak_rss_mib=None,
            elapsed_ms=int(outcome.elapsed_ms),
            remote_job_id=None,
            wheel_sync=wheel_sync,
            shm_cleaned=None,
            stdout_json_path=written_path,
            error_code=error_code,
            error_message=stderr_text or None if error_code is not None else None,
            receipt_warning=receipt_warning,
            stdout_text=stdout_text,
            stderr_tail=stderr_tail,
            parsed_json=parsed_json,
            lease_receipt=lease_receipt,
            child_trace_json=child_trace_json,
            degraded=degraded,
            degraded_reasons=degraded_reasons,
        )

    # Verify the staged package and interpreter before launching the worker.
    try:
        prep = _prepare_remote_sync(
            policy,
            decision,
            command_argv,
            wheel_sync=wheel_sync,
            auto_sync_package=auto_sync_package,
            remote_runner=remote_runner,
            push_file_fn=push_file_fn,
            stage_cache_dir=stage_cache_dir,
            source_root=package_source_root,
            prepare_fn=prepare_fn,
            go_fn=go_fn,
        )
    except WheelSyncError as exc:
        return OffloadReceipt(
            decision=decision,
            outcome=OutcomeState.FAILED,
            exit_code=int(exc.exit_code),
            returned_bytes=0,
            peak_rss_mib=None,
            elapsed_ms=0,
            wheel_sync=wheel_sync,
            shm_cleaned=None,
            error_code=exc.error_code,
            error_message=str(exc),
        )
    active_wheel_sync = prep.primary_receipt
    for synced_item in prep.receipts:
        if synced_item.remote_pythonpath:
            base_env = _inject_remote_pythonpath(base_env, synced_item.remote_pythonpath)

    effective_argv = _apply_remote_python_to_argv(command_argv, prep.remote_python_bin)

    # Branch B: T3 remote exclusive/Gang NPU job -> subreaper_daemon two-phase gated submit.
    shell_cmd = " ".join(shlex.quote(tok) for tok in effective_argv)
    if decision.tier is WorkloadTier.T3:
        receipt = submit_t3_background_job(
            decision,
            shell_cmd,
            cwd=str(cwd) if cwd is not None else "/tmp",
            timeout_ms=int(policy.outer_timeout_s * 1000),
            extra_env=tuple(base_env),
            host_state_dir=host_state_dir,
            command_key=policy.command_name,
            lease_receipt=lease_receipt,
            host_queue_client=host_queue_client,
            data_home=data_home,
            prepare_fn=prepare_fn,
            go_fn=go_fn,
        )
        if active_wheel_sync is not None:
            return replace(
                receipt,
                wheel_sync=active_wheel_sync,
                lease_receipt=lease_receipt or receipt.lease_receipt,
            )
        return receipt

    # Branch C: Remote T1/T2 CPU (/dev/shm + trap) or T2 Zero-Raw-Pull in-place.
    runner = remote_runner if remote_runner is not None else _default_remote_runner
    target_host = decision.target_host
    assert target_host is not None

    use_shm = decision.remote_workdir is not None

    def _run_remote_once(
        cur_env: list[tuple[str, str]],
        cur_shell_cmd: str,
    ) -> tuple[RemoteExecResult, bool | None, str]:
        if use_shm:
            run_id = _extract_run_id(decision.remote_workdir)
            rcmd, _ = build_shm_wrapped_command(
                cur_shell_cmd,
                run_id=run_id,
                resolved_jobs=decision.resolved_jobs,
                env_overrides=cur_env,
            )
        else:
            env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in cur_env)
            rcmd = f"{env_prefix} {cur_shell_cmd}".strip() if env_prefix else cur_shell_cmd
        exec_res = runner(
            target_host,
            rcmd,
            str(cwd) if cwd is not None else None,
            policy.outer_timeout_s,
        )
        cleaned_flag: bool | None = None
        stderr_clean = exec_res.stderr
        if use_shm:
            cleaned_flag, stderr_clean = parse_shm_cleaned_sentinel(exec_res.stderr)
            if cleaned_flag is None:
                cleaned_flag = False
        return exec_res, cleaned_flag, stderr_clean

    res, shm_cleaned, clean_stderr = _run_remote_once(base_env, shell_cmd)
    is_unknown = (res.status == "unknown") or (
        not res.ok and res.error_code == "REMOTE_EXEC_BACKGROUNDED" and res.job_id is not None
    )

    # Self-heal once if a cached remote stage directory was purged externally (never retry unknown live jobs).
    if not res.ok and not is_unknown and prep.cached_entries:
        combined_err = "\n".join(part for part in (res.error_message or "", clean_stderr) if part)
        if detect_missing_external_package(combined_err) is not None:
            cache_dir = _resolve_remote_stage_cache_dir(stage_cache_dir)
            for cached_pkg, cached_digest, cached_ep in prep.cached_entries:
                _invalidate_stage_cache_receipt(
                    cache_dir,
                    target_host=target_host,
                    target_container=decision.target_container,
                    package_name=cached_pkg,
                    local_digest=cached_digest,
                    entry_point=cached_ep,
                )
            try:
                resync_prep = _prepare_remote_sync(
                    policy,
                    decision,
                    command_argv,
                    wheel_sync=None,
                    auto_sync_package=True,
                    remote_runner=remote_runner,
                    push_file_fn=push_file_fn,
                    stage_cache_dir=stage_cache_dir,
                    source_root=package_source_root,
                    bypass_cache=True,
                )
                active_wheel_sync = resync_prep.primary_receipt or active_wheel_sync
                for synced_item in resync_prep.receipts:
                    if synced_item.remote_pythonpath:
                        base_env = _inject_remote_pythonpath(base_env, synced_item.remote_pythonpath)
                resync_argv = _apply_remote_python_to_argv(command_argv, resync_prep.remote_python_bin)
                resync_shell_cmd = " ".join(shlex.quote(tok) for tok in resync_argv)
                res, shm_cleaned, clean_stderr = _run_remote_once(base_env, resync_shell_cmd)
                is_unknown = (res.status == "unknown") or (
                    not res.ok
                    and res.error_code == "REMOTE_EXEC_BACKGROUNDED"
                    and res.job_id is not None
                )
            except WheelSyncError as exc:
                record_degraded("remote_stage_cache_resync_failed", f"{target_host}: {exc}")

    stdout_bytes = res.stdout.encode("utf-8")
    if not res.ok and not is_unknown:
        combined_err = "\n".join(part for part in (res.error_message or "", clean_stderr) if part)
        if _PY39_SYNTAX_RE.search(combined_err):
            rem = _remote_python_too_old_remediation(target_host)
            return OffloadReceipt(
                decision=decision,
                outcome=OutcomeState.FAILED,
                exit_code=int(ExitCode.PRECONDITION_DENIED),
                returned_bytes=len(stdout_bytes),
                peak_rss_mib=res.peak_rss_mib,
                elapsed_ms=res.elapsed_ms,
                remote_job_id=res.job_id,
                wheel_sync=active_wheel_sync,
                shm_cleaned=shm_cleaned,
                stdout_json_path=None,
                error_code="REMOTE_PYTHON_TOO_OLD",
                error_message=rem,
            )
        missing_pkg = detect_missing_external_package(combined_err)
        if missing_pkg is not None:
            return OffloadReceipt(
                decision=decision,
                outcome=OutcomeState.FAILED,
                exit_code=int(ExitCode.PRECONDITION_DENIED),
                returned_bytes=len(stdout_bytes),
                peak_rss_mib=res.peak_rss_mib,
                elapsed_ms=res.elapsed_ms,
                remote_job_id=res.job_id,
                wheel_sync=active_wheel_sync,
                shm_cleaned=shm_cleaned,
                stdout_json_path=None,
                error_code="MISSING_EXTERNAL_PACKAGE",
                error_message=(
                    f"Runtime module '{missing_pkg}' is not available on remote host '{target_host}'. "
                    + missing_external_package_remediation(
                        missing_pkg, location="remote", target_host=target_host
                    )
                ),
            )

    if policy.requires_zero_raw_pull and res.exit_code == 0 and not is_unknown:
        try:
            enforce_zero_raw_pull_guard(
                stdout_bytes,
                max_return_bytes=policy.max_return_bytes,
                require_json_summary=require_json_summary or True,
            )
        except ZeroRawPullError as exc:
            return OffloadReceipt(
                decision=decision,
                outcome=OutcomeState.FAILED,
                exit_code=int(exc.exit_code),
                returned_bytes=len(stdout_bytes),
                peak_rss_mib=res.peak_rss_mib,
                elapsed_ms=res.elapsed_ms,
                remote_job_id=res.job_id,
                wheel_sync=active_wheel_sync,
                shm_cleaned=shm_cleaned,
                error_code=exc.error_code,
                error_message=str(exc),
            )

    receipt_warning = None
    written_path = None
    if stdout_json_path is not None and res.ok and res.exit_code == 0 and not is_unknown:
        try:
            atomic_write_bytes(stdout_json_path, stdout_bytes)
            written_path = str(stdout_json_path)
        except TimeoutError:
            raise
        except OSError as exc:
            receipt_warning = f"local_stdout_json_write_failed:{exc}"

    raw_err_msg = (res.error_message or clean_stderr.strip() or None) if not res.ok else None
    if raw_err_msg is not None and policy.requires_zero_raw_pull:
        err_bytes = raw_err_msg.encode("utf-8")
        if len(err_bytes) > policy.max_return_bytes:
            raw_err_msg = err_bytes[: policy.max_return_bytes].decode("utf-8", errors="ignore")

    stdout_text, parsed_json, stderr_tail, child_trace_json, degraded, degraded_reasons = (
        _extract_payload_and_dfx(
            stdout_bytes,
            clean_stderr,
            max_return_bytes=policy.max_return_bytes,
        )
    )
    final_outcome = (
        OutcomeState.SUCCEEDED
        if res.ok
        else (OutcomeState.UNKNOWN if is_unknown else OutcomeState.FAILED)
    )
    final_exit_code = int(ExitCode.UNCERTAIN) if is_unknown else res.exit_code
    final_error_code = (
        (res.error_code or "REMOTE_EXEC_BACKGROUNDED")
        if is_unknown
        else (res.error_code if not res.ok else None)
    )
    return OffloadReceipt(
        decision=decision,
        outcome=final_outcome,
        exit_code=final_exit_code,
        returned_bytes=len(stdout_bytes),
        peak_rss_mib=res.peak_rss_mib,
        elapsed_ms=res.elapsed_ms,
        remote_job_id=res.job_id,
        wheel_sync=active_wheel_sync,
        shm_cleaned=shm_cleaned,
        stdout_json_path=written_path,
        error_code=final_error_code,
        error_message=raw_err_msg,
        receipt_warning=receipt_warning,
        stdout_text=stdout_text,
        stderr_tail=stderr_tail,
        parsed_json=parsed_json,
        lease_receipt=lease_receipt,
        child_trace_json=child_trace_json,
        degraded=degraded,
        degraded_reasons=degraded_reasons,
    )


def _resolve_t3_host_alias(
    policy: OffloadPolicy, machines: Any, *, count: int, devices: Sequence[int],
    per_die_hbm_mb: int, shared: bool,
) -> str:
    target = (resolve_task_target(policy.target, force_local=policy.force_local) or "").strip()
    if target and target != "auto":
        # Auto-acquisition needs a HostQueue alias. Dropping a container override could launch
        # in a different container from the one selected by the task.
        if "/" in target and os.environ.get(TASK_TARGET_ENV):
            raise MindieCoreError(
                "Automatic NPU leasing requires a registered host alias with a configured container.",
                error_code="T3_TARGET_REQUIRED",
                remediation="Pass --target <alias> for the registered lease host and container.",
                exit_code=ExitCode.PRECONDITION_DENIED,
            )
        return target
    if devices or (machines is not None and not isinstance(machines, MachinesRegistry)):
        raise MindieCoreError(
            "T3 auto selection requires registered hosts and a device count.",
            error_code="T3_TARGET_REQUIRED",
            remediation="Pass an eligible host via `--target <alias>`.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    registry = machines if isinstance(machines, MachinesRegistry) else load_machines()
    snapshot = probe_hosts(registry=registry)
    for candidate in recommend_capacity(snapshot, count=count, per_die_hbm_mb=per_die_hbm_mb, shared=shared):
        machine = registry.get(candidate.alias)
        if (
            machine is not None
            and not any(tag.strip().lower() == "offline" for tag in machine.tags)
            and candidate.shortfall_reason is None
            and len(candidate.recommended_phy_ids) == count
        ):
            return candidate.alias
    raise MindieCoreError(
        "No registered host has confirmed NPU capacity for the requested T3 lease.",
        error_code="T3_TARGET_CAPACITY_UNAVAILABLE",
        remediation="Probe the fleet or pass an eligible host via `--target <alias>`.",
        exit_code=ExitCode.PRECONDITION_DENIED,
    )


def _assert_cpu_only_worker(policy: OffloadPolicy, argv: Sequence[str]) -> None:
    if policy.tier is WorkloadTier.T3 and _detect_argv_external_module(argv) in {"mindie_agent.sim", "mindie_sim"}:
        raise MindieCoreError(
            "Simulation requires CPU placement", error_code="SIM_NPU_LEASE_FORBIDDEN", exit_code=ExitCode.USAGE_ERROR,
        )
