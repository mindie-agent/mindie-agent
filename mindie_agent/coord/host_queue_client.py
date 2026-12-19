# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] HostQueue client with SHA-256 remote script caching, 1-RTT cold acquire, and subreaper hooks.

[Invariants]
- Precomputes SHA-256 of the standalone HostQueue zipapp and caches remotely under
  <host_state_dir>/scripts/hq-<hash>.py via atomic mkstemp + fsync + chmod 0o555 + os.replace.
- `expected_epoch="auto"` achieves 1-RTT cold submit-acquire without prior status roundtrip.
- Builds exact mindie_agent.remote.api LeaseAttachment, SubreaperExitHook, and SubreaperStartSpec.
- Manual release fixes the 0.0 interval bug (`interval_s = 2.0 if interval is None else float(interval)`).
- `reclaim --force` NEVER kills external processes and fails closed without explicit force+yes.
[Timeouts & Locks] Bounded per-RPC timeouts with Deadline; no local persistent SQLite or daemons.
[Side-Effect Policy] Only sends explicit HostQueue RPCs and subreaper hooks; uncertain timeouts
return honest submission_state='uncertain' with allow_blind_resubmit=False.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import re
import shlex
import struct
import sys
import time
import tokenize
import uuid
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from mindie_agent.coord.api import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HOST_STATE_DIR,
    HOST_QUEUE_PROTOCOL_VERSION,
    LEASE_RECEIPT_SCHEMA_VERSION,
    MAX_HEARTBEAT_TTL_S,
    SERVICE_PORT_MAX,
    SERVICE_PORT_MIN,
    STOP_DRAIN_S,
    STOP_GRACE_S,
    CompileBudget,
    LeaseBusyEvidence,
    LeaseMode,
    LeaseNodeReceipt,
    LeaseReceipt,
    LeaseRequest,
    LeaseState,
    MachineRecord,
    ProcessAnchor,
    SubmissionState,
    is_ip_literal,
    validate_user_env,
)
from mindie_agent.coord.continuation import project_continuation, record_coord_event
from mindie_agent.coord.identity import resolve_owner
from mindie_agent.coord.lease_index import (
    LeaseIndexEntry,
    lookup_lease_entry,
    mark_lease_released,
    reconcile_host_leases,
    update_lease_expiry,
    upsert_lease_entry,
)
from mindie_agent.coord.machines import MachinesRegistry, load_machines, machine_to_target_spec
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    ProcessSpec,
    StateCorruptError,
    record_degraded,
    run_owned,
    which_native,
)
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.remote.api import (
    SUBREAPER_EXIT_HOOK_TIMEOUT_MS,
    JobLifecycleState,
    LeaseAttachment,
    RemoteError,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.ssh_pool import classify_connect_failure, run_machine_ssh_command

__all__ = (
    "DispatchedLeaseResult",
    "HostQueueClient",
    "HostQueueError",
    "HostQueuePayload",
    "HostQueueTransport",
    "LocalHostQueueTransport",
    "ObservedStatusResponse",
    "SshHostQueueTransport",
    "StatusObservationProvenance",
    "SubreaperBridge",
    "build_lease_attachment",
    "build_subreaper_exit_hook",
    "build_subreaper_start_spec",
    "load_host_queue_payload",
    "remote_script_path",
    "validate_user_env",
)


@dataclass(frozen=True, slots=True)
class StatusObservationProvenance:
    """Immutable query scope and request-start timestamp bound to one status snapshot."""

    host_alias: str
    host_state_dir: str
    lease_id: str | None
    active_only: bool
    observed_at: datetime

    def __post_init__(self) -> None:
        if not self.host_alias.strip() or not self.host_state_dir.strip():
            raise ValueError("host_alias and host_state_dir must be non-empty")
        if self.lease_id is not None and not self.lease_id.strip():
            raise ValueError("lease_id must be non-empty when provided")
        if self.lease_id is not None and self.active_only:
            raise ValueError("active_only cannot be combined with a single-lease status scope")
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() != UTC.utcoffset(self.observed_at):
            raise ValueError("observed_at must be expressed in UTC")


class ObservedStatusResponse(dict[str, Any]):
    """Wire-identical HostQueue status dict carrying immutable observation provenance."""

    __slots__ = ("observation_provenance",)

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        provenance: StatusObservationProvenance,
    ) -> None:
        super().__init__(payload)
        self.observation_provenance: StatusObservationProvenance = provenance

_MAX_REMOTE_SCRIPT_BYTES = 96 * 1024
_CACHE_MISS_EXIT_CODE = 42
_CACHE_HASH_MISMATCH_EXIT_CODE = 43


class HostQueueError(MindieCoreError):
    """Structured error raised on HostQueue protocol, permission, or precondition failures."""

    def __init__(
        self,
        error_code: str,
        message: str,
        remediation: str = "",
        *,
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=error_code not in ("reclaim_confirmation_required", "reserved_env_override"),
            exit_code=exit_code,
        )
        self.details = details or {}


@dataclass(frozen=True, slots=True)
class HostQueuePayload:
    """In-memory snapshot of the standalone HostQueue zipapp."""

    source_bytes: bytes
    sha256: str
    size_bytes: int

    def __len__(self) -> int:
        return self.size_bytes

    @property
    def sha256_short(self) -> str:
        return self.sha256[:16]


@dataclass(frozen=True, slots=True)
class DispatchedLeaseResult:
    """Result of 4-step subreaper_prepare -> submit_acquire -> attach -> subreaper_go."""

    job_id: str
    lock_path: str | None
    receipt: LeaseReceipt
    lease_attachment: LeaseAttachment
    exit_hook: SubreaperExitHook
    start_spec: SubreaperStartSpec


class HostQueueTransport(Protocol):
    """Pluggable transport invoking remote HostQueue with SHA-256 cached script upload."""

    def invoke(
        self,
        machine: MachineRecord,
        *,
        payload: HostQueuePayload,
        host_state_dir: str,
        request: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]: ...


class SubreaperBridge(Protocol):
    """Minimal seam matching remote.subreaper_daemon two-phase prepare/go + exit_hooks."""

    def prepare(
        self,
        target: TargetSpec,
        spec: SubreaperStartSpec,
    ) -> RemoteJobState: ...

    def go(
        self,
        target: TargetSpec,
        job_id: str,
        env_inject: Mapping[str, str],
        lease_attachment: LeaseAttachment,
        exit_hooks: tuple[SubreaperExitHook, ...],
    ) -> None: ...


def require_prepared_job(receipt: object, requested_id: str) -> RemoteJobState:
    """Validate the remote preparation receipt before issuing a dispatch."""
    if (
        not isinstance(receipt, RemoteJobState)
        or receipt.state is not JobLifecycleState.PREPARED
        or receipt.job_id != requested_id
    ):
        raise HostQueueError(
            "invalid_prepared_job_receipt",
            f"Remote preparation did not confirm the requested job {requested_id!r}",
        )
    return receipt


_CACHED_PAYLOAD: HostQueuePayload | None = None


# The remote archive uses the same sources as installed execution and only stdlib imports.
_REMOTE_MODULES = (
    "contracts/ascend_identity",
    "contracts/ascend_smi",
    "contracts/ascend_topology",
    "contracts/errors",
    "coord/api",
    "coord/host_queue_remote",
    "coord/npu_smi_parser",
    "coord/python_selector",
    "core/ascend_env",
    "core/json_stream",
    "core/outcome",
    "core/platform",
    "core/process",
    "core/redact",
    "core/result",
    "core/sqlite",
)


_CODING_COOKIE_RE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*[-_.a-zA-Z0-9]+")


def _compact_python_source(raw_bytes: bytes) -> bytes:
    """Remove docstrings, comments and blank lines without rewriting string literals."""
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw_bytes).readline)
    source = io.StringIO(raw_bytes.decode(encoding), newline=None).getvalue()
    text_lines = io.StringIO(source).readlines()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        row, col = tok.start
        if tok.type == tokenize.COMMENT:
            if row <= 2 and _CODING_COOKIE_RE.match(tok.string):
                continue
            line = text_lines[row - 1]
            ending = "\n" if line.endswith("\n") else ""
            text_lines[row - 1] = line[:col].rstrip(" \t") + ending
        elif tok.type == tokenize.NL and not text_lines[row - 1].strip():
            text_lines[row - 1] = ""

    # AST columns count UTF-8 bytes, whereas tokenize columns count characters.
    source = "".join(text_lines)
    lines = [line.encode("utf-8") for line in text_lines if line]
    edits: list[tuple[int, int, bytes]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if ast.get_docstring(node, clean=False) is None:
            continue
        doc = node.body[0]
        first, last = doc.lineno - 1, doc.end_lineno - 1
        prefix = lines[first][:doc.col_offset]
        suffix = lines[last][doc.end_col_offset:]
        following = node.body[1] if len(node.body) > 1 else None
        # A pass keeps an empty suite valid, preserves an inline suite, and
        # prevents a second string expression from becoming the new docstring.
        if prefix.strip() or following is None or (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            replacement = prefix + b"pass" + suffix
        else:
            replacement = prefix + suffix.lstrip(b" \t").removeprefix(b";").lstrip(b" \t")
        edits.append((first, last, replacement))
    for first, last, replacement in sorted(edits, reverse=True):
        lines[first:last + 1] = [replacement] if replacement.strip() else []
    return b"".join(lines).decode("utf-8").encode(encoding)


def load_host_queue_payload() -> HostQueuePayload:
    """Build and cache the deterministic, self-contained HostQueue zipapp."""
    global _CACHED_PAYLOAD
    if _CACHED_PAYLOAD is not None:
        return _CACHED_PAYLOAD
    source = Path(__file__)
    package_root = source.parents[1]
    license_header = source.read_bytes().split(b"\n\n", 1)[0] + b"\n\n"
    archive = io.BytesIO()
    archive.write(b"#!/usr/bin/env python3\n")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        bundle.writestr(
            zipfile.ZipInfo("__main__.py"),
            license_header
            + b"import sys\n"
            b"from mindie_agent.coord.host_queue_remote import main\n"
            b"if sys.argv[1:] == ['--help']:\n"
            b"    print('HostQueue reads a JSON request from stdin and writes a JSON reply to stdout.')\n"
            b"    raise SystemExit(0)\n"
            b"raise SystemExit(main())\n",
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        )
        for package in ("mindie_agent", "mindie_agent/contracts", "mindie_agent/coord", "mindie_agent/core"):
            bundle.writestr(
                zipfile.ZipInfo(f"{package}/__init__.py"),
                license_header if package == "mindie_agent" else b"",
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
        for module in _REMOTE_MODULES:
            name = f"{module}.py"
            raw_bytes = (package_root / name).read_bytes()
            if module == "core/redact":
                # HostQueue only imports the IP validator from this module.
                source_text = raw_bytes.decode("utf-8")
                validator = next(
                    node for node in ast.parse(source_text).body
                    if isinstance(node, ast.FunctionDef) and node.name == "is_ip_literal"
                )
                raw_bytes = (
                    "from __future__ import annotations\n"
                    "import ipaddress\n"
                    f"{ast.get_source_segment(source_text, validator)}\n"
                ).encode()
            if module not in ("coord/host_queue_remote", "coord/npu_smi_parser", "coord/python_selector"):
                raw_bytes = _compact_python_source(raw_bytes)
                raw_bytes = raw_bytes.replace(b"@dataclass(frozen=True, slots=True)", b"@dataclass(frozen=True)")
            bundle.writestr(
                zipfile.ZipInfo(f"mindie_agent/{name}"),
                raw_bytes,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    data = archive.getvalue()
    if len(data) > _MAX_REMOTE_SCRIPT_BYTES:
        raise HostQueueError(
            "host_queue_payload_too_large",
            f"Standalone HostQueue is {len(data)} bytes (limit {_MAX_REMOTE_SCRIPT_BYTES})",
        )
    _CACHED_PAYLOAD = HostQueuePayload(
        source_bytes=data,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )
    return _CACHED_PAYLOAD


def remote_script_path(
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    *,
    payload: HostQueuePayload | None = None,
) -> str:
    """Return deterministic `<host_state_dir>/scripts/hq-<sha256[:16]>.py` remote path."""
    pl = payload if payload is not None else load_host_queue_payload()
    return f"{host_state_dir.rstrip('/')}/scripts/hq-{pl.sha256_short}.py"


def remote_db_path(host_state_dir: str = DEFAULT_HOST_STATE_DIR) -> str:
    """Return canonical `<host_state_dir>/queue.sqlite3` remote path."""
    return f"{host_state_dir.rstrip('/')}/queue.sqlite3"


def build_lease_attachment(
    receipt: LeaseReceipt,
    *,
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    allow_external_busy: bool = False,
    payload: HostQueuePayload | None = None,
) -> LeaseAttachment:
    """Build frozen mindie_agent.remote.api.LeaseAttachment for subreaper_daemon heartbeats."""
    if STOP_DRAIN_S < STOP_GRACE_S + 3:
        raise ValueError("STOP_DRAIN_S must satisfy STOP_DRAIN_S >= STOP_GRACE_S + 3")
    script_path = remote_script_path(host_state_dir, payload=payload)
    return LeaseAttachment(
        host_queue_script=script_path,
        host_state_dir=host_state_dir,
        db_path=remote_db_path(host_state_dir),
        lease_id=receipt.lease_id,
        coordination_epoch=receipt.coordination_epoch,
        fence_token=receipt.fence_token,
        protocol_version=HOST_QUEUE_PROTOCOL_VERSION,
        heartbeat_interval_s=heartbeat_interval_s,
        service_ports=receipt.service_ports,
        allow_external_busy=allow_external_busy or (receipt.mode == "shared"),
        stop_grace_s=STOP_GRACE_S,
        stop_drain_s=STOP_DRAIN_S,
        expected_phy_ids=tuple(int(p) for p in receipt.allowed_phy_ids),
    )


def build_subreaper_exit_hook(
    receipt: LeaseReceipt,
    *,
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    quiet: bool = True,
    payload: HostQueuePayload | None = None,
) -> SubreaperExitHook:
    """Build frozen mindie_agent.remote.api.SubreaperExitHook for offline on-host release."""
    script_path = remote_script_path(host_state_dir, payload=payload)
    return SubreaperExitHook(
        hook_id=f"lease-release-{receipt.lease_id}",
        kind="hostqueue_release",
        db_path=remote_db_path(host_state_dir),
        lease_id=receipt.lease_id,
        coordination_epoch=receipt.coordination_epoch,
        fence_token=receipt.fence_token,
        host_queue_script=script_path,
        quiet=quiet,
        timeout_ms=SUBREAPER_EXIT_HOOK_TIMEOUT_MS,
    )


def build_subreaper_start_spec(
    receipt: LeaseReceipt,
    *,
    job_id: str,
    command: str,
    cwd: str,
    extra_env: Mapping[str, str] | None = None,
    yield_ms: int = 30_000,
    timeout_ms: int | None = None,
    gated: bool = False,
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    allow_external_busy: bool = False,
    description: str | None = None,
    payload: HostQueuePayload | None = None,
    container_name: str | None = None,
    container_id: str | None = None,
    container_cwd: str | None = None,
) -> SubreaperStartSpec:
    """Assemble a complete SubreaperStartSpec with validated env, LeaseAttachment, and exit hook."""
    user_pairs = validate_user_env(extra_env or {})
    injected: list[tuple[str, str]] = list(user_pairs)
    if receipt.ascend_rt_visible_devices:
        injected.append(("ASCEND_RT_VISIBLE_DEVICES", receipt.ascend_rt_visible_devices))
    if receipt.service_ports:
        injected.append(("MINDIE_SERVICE_PORT", str(receipt.service_ports[0])))
        injected.append(("MINDIE_SERVICE_PORTS", ",".join(str(p) for p in receipt.service_ports)))
    if receipt.lease_id:
        injected.append(("MINDIE_LEASE_ID", receipt.lease_id))
    if receipt.fence_token:
        injected.append(("MINDIE_FENCE_TOKEN", str(receipt.fence_token)))
    if receipt.coordination_epoch:
        injected.append(("MINDIE_COORDINATION_EPOCH", receipt.coordination_epoch))

    attachment = build_lease_attachment(
        receipt,
        host_state_dir=host_state_dir,
        allow_external_busy=allow_external_busy,
        heartbeat_interval_s=heartbeat_interval_s,
        payload=payload,
    )
    hook = build_subreaper_exit_hook(
        receipt,
        host_state_dir=host_state_dir,
        quiet=True,
        payload=payload,
    )
    return SubreaperStartSpec(
        job_id=job_id,
        command=command,
        cwd=cwd,
        yield_ms=yield_ms,
        timeout_ms=timeout_ms,
        extra_env=tuple(injected),
        gated=gated,
        lease_attachment=attachment,
        exit_hooks=(hook,),
        description=description,
        container_name=container_name,
        container_id=container_id,
        container_cwd=container_cwd,
    )


def _atomic_install_script_local(script_path: Path, payload: HostQueuePayload) -> bool:
    """Atomically install cached host_queue_remote.py with mode 0o555; returns True if uploaded."""
    if script_path.is_file() and os.access(script_path, os.R_OK | os.X_OK):
        if hashlib.sha256(script_path.read_bytes()).hexdigest() != payload.sha256:
            raise HostQueueError("host_queue_payload_hash_mismatch", f"Corrupt cached helper at {script_path}")
        return False
    atomic_write_bytes(script_path, payload.source_bytes, mode=0o555)
    return True


def _recompute_wire_budget(request: Mapping[str, Any], remaining_s: float) -> dict[str, Any]:
    """Return a copy of request with budget_s/deadline_s clamped to exact remaining_s."""
    rem_clamped = round(max(0.001, float(remaining_s)), 3)
    out = dict(request)
    for key in ("budget_s", "deadline_s"):
        if key in out and out[key] is not None:
            try:
                cur = float(out[key])
            except (TypeError, ValueError):
                cur = rem_clamped
            out[key] = round(max(0.001, min(cur, rem_clamped)), 3)
    if "budget_s" not in out and "deadline_s" not in out:
        out["budget_s"] = rem_clamped
    return out


class LocalHostQueueTransport:
    """Local filesystem HostQueue transport exercising real SHA-256 caching and script execution."""

    def __init__(
        self,
        *,
        test_hooks: Mapping[str, Any] | None = None,
        python_executable: str | None = None,
    ) -> None:
        self._test_hooks = dict(test_hooks or {})
        self._python = python_executable
        self.upload_count = 0
        self.call_count = 0

    def invoke(
        self,
        machine: MachineRecord,
        *,
        payload: HostQueuePayload,
        host_state_dir: str,
        request: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        del machine
        self.call_count += 1
        eff_timeout = float(timeout_s)
        if eff_timeout <= 0.0:
            raise TimeoutError(f"Local HostQueue invocation deadline already exhausted ({timeout_s}s)")
        deadline = Deadline.from_timeout(eff_timeout, cleanup_grace_s=0.0)
        target_script = Path(remote_script_path(host_state_dir, payload=payload))
        if _atomic_install_script_local(target_script, payload):
            self.upload_count += 1

        rem_s = deadline.remaining_s()
        if rem_s <= 0.0:
            raise TimeoutError(f"Local HostQueue invocation deadline exhausted before exec ({timeout_s}s)")
        wire_req = _recompute_wire_budget(request, rem_s)
        env_overrides: list[tuple[str, str]] = []
        if self._test_hooks:
            wire_req.update(self._test_hooks)
            env_overrides.append(("MINDIE_HQ_TEST_HOOKS", "1"))

        py_bin = self._python or sys.executable or str(which_native("python3") or "python3")
        outcome = run_owned(
            ProcessSpec(
                argv=(py_bin, "-I", str(target_script)),
                deadline=deadline,
                env_overrides=tuple(env_overrides),
                stdin_bytes=json.dumps(wire_req, separators=(",", ":")).encode("utf-8"),
                max_capture_bytes=2 * 1024 * 1024,
            )
        )
        if outcome.timed_out:
            raise TimeoutError(f"Local HostQueue invocation timed out after {timeout_s}s")
        raw_out = outcome.stdout.decode("utf-8", errors="replace").strip()
        if not raw_out:
            err = outcome.stderr.decode("utf-8", errors="replace").strip()
            raise HostQueueError(
                "host_queue_empty_response",
                f"HostQueue script produced no output (rc={outcome.exit_code}): {err}",
            )
        try:
            parsed = json.loads(raw_out.splitlines()[-1])
        except ValueError as exc:
            raise HostQueueError(
                "host_queue_invalid_json",
                f"HostQueue returned non-JSON output: {raw_out[:200]}",
            ) from exc
        if not isinstance(parsed, dict):
            raise HostQueueError("host_queue_invalid_json", "HostQueue response was not a JSON object")
        return parsed


class SshHostQueueTransport:
    """SSH transport with 1-RTT SHA-256 remote cache hot path and atomic 0o555 cold upload."""

    def __init__(self) -> None:
        self._warm_keys: set[tuple[str, str, str]] = set()
        self.upload_count = 0
        self.call_count = 0

    def _run_ssh(
        self,
        machine: MachineRecord,
        remote_cmd: str,
        stdin_bytes: bytes,
        timeout_s: float,
    ) -> tuple[int, str, str, bool]:
        eff_timeout = float(timeout_s)
        if eff_timeout <= 0.0:
            return (124, "", "deadline exhausted", True)
        connect_timeout = max(1, min(math.ceil(eff_timeout), 8))
        try:
            outcome = run_machine_ssh_command(
                machine,
                remote_cmd,
                connect_timeout_s=float(connect_timeout),
                deadline=Deadline.from_timeout(eff_timeout, cleanup_grace_s=0.0),
                stdin_bytes=stdin_bytes,
                max_capture_bytes=2 * 1024 * 1024,
            )
        except RemoteError as exc:
            raise HostQueueError(
                exc.code,
                str(exc),
                "Install OpenSSH client or verify machine SSH auth/identity settings.",
            ) from exc
        stdout = outcome.stdout.decode("utf-8", errors="replace")
        stderr = outcome.stderr.decode("utf-8", errors="replace")
        rc = 0 if outcome.outcome is OutcomeState.SUCCEEDED else (outcome.exit_code or 1)
        return (rc, stdout, stderr, outcome.timed_out)

    def invoke(
        self,
        machine: MachineRecord,
        *,
        payload: HostQueuePayload,
        host_state_dir: str,
        request: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        self.call_count += 1
        eff_timeout = float(timeout_s)
        if eff_timeout <= 0.0:
            raise TimeoutError(f"HostQueue RPC deadline exhausted before attempt on {machine.alias}")
        script_path = remote_script_path(host_state_dir, payload=payload)
        cache_key = (machine.canonical_host_id, host_state_dir, payload.sha256_short)
        # PERF-020: share one absolute monotonic Deadline across hot + cold attempts without inflating sub-second budgets.
        deadline = Deadline.from_timeout(eff_timeout, cleanup_grace_s=0.0)

        rem_hot = deadline.remaining_s()
        if rem_hot <= 0.0:
            raise TimeoutError(f"HostQueue RPC deadline exhausted before hot attempt on {machine.alias}")
        hot_req_bytes = json.dumps(
            _recompute_wire_budget(request, rem_hot),
            separators=(",", ":"),
        ).encode("utf-8")

        # Verify cached bytes against the caller's digest before execution.
        verify = (
            "import hashlib, runpy, sys\n"
            f"path = {script_path!r}\n"
            "with open(path, 'rb') as helper:\n"
            f"    if hashlib.sha256(helper.read()).hexdigest() != {payload.sha256!r}:\n"
            f"        sys.exit({_CACHE_HASH_MISMATCH_EXIT_CODE})\n"
            "runpy.run_path(path, run_name='__main__')\n"
        )
        hot_cmd = (
            f"if [ -r {shlex.quote(script_path)} ] && [ -x {shlex.quote(script_path)} ]; then "
            f"exec python3 -I -c {shlex.quote(verify)}; else exit {_CACHE_MISS_EXIT_CODE}; fi"
        )
        rc, stdout, stderr, timed_out = self._run_ssh(
            machine, hot_cmd, hot_req_bytes, rem_hot
        )
        if timed_out:
            raise TimeoutError(f"HostQueue RPC timed out on {machine.alias}")

        if rc == _CACHE_MISS_EXIT_CODE:
            rem_cold = deadline.remaining_s()
            if rem_cold <= 0.0:
                raise TimeoutError(f"HostQueue RPC deadline exhausted before cold upload on {machine.alias}")
            # PERF-004 & PERF-027: stream payload over stdin (<4KB argv), unlink .hq-tmp on error,
            # and retain at most 2 newest `hq-*.py` scripts (Active + Rollback).
            self.upload_count += 1
            cold_req_bytes = json.dumps(
                _recompute_wire_budget(request, rem_cold),
                separators=(",", ":"),
            ).encode("utf-8")
            cold_stdin = struct.pack(">I", len(payload.source_bytes)) + payload.source_bytes + cold_req_bytes
            sg_val = str(
                request.get("shared_group") or os.environ.get("MINDIE_COORD_SHARED_GROUP") or ""
            ).strip()
            bootstrap = (
                "import glob,hashlib,io,os,runpy,stat,struct,sys,tempfile\n"
                "try:\n"
                " import grp\n"
                "except ImportError:\n"
                " grp=None\n"
                f"p={script_path!r};d=os.path.dirname(p);ad=os.path.dirname(d);sg={sg_val!r}\n"
                "tm=0o2770 if sg else 0o777;uid=os.geteuid() if hasattr(os,'geteuid') else 0;old_u=os.umask(0)\n"
                "try:\n"
                " for x in (os.path.dirname(ad),ad,d):\n"
                "  if not x or x=='/': continue\n"
                "  os.makedirs(x,mode=tm,exist_ok=True)\n"
                "  st=os.stat(x)\n"
                "  if st.st_uid==uid and not (st.st_mode&stat.S_ISVTX) and os.path.realpath(x) not in ('/','/tmp','/var/tmp','/private/tmp'):\n"
                "   if sg and grp:\n"
                "    try: os.chown(x,-1,grp.getgrnam(sg).gr_gid)\n"
                "    except (KeyError,OSError): pass\n"
                "   try: os.chmod(x,tm)\n"
                "   except OSError: pass\n"
                "finally:\n"
                " os.umask(old_u)\n"
                "r=sys.stdin.buffer.read\n"
                "def rx(k):\n"
                " b=bytearray()\n"
                " while len(b)<k:\n"
                "  c=r(k-len(b))\n"
                "  if not c: raise EOFError('hq bootstrap eof')\n"
                "  b.extend(c)\n"
                " return bytes(b)\n"
                "n=struct.unpack('>I',rx(4))[0];data=rx(n);rest=r()\n"
                f"if hashlib.sha256(data).hexdigest() != {payload.sha256!r}: "
                f"sys.exit({_CACHE_HASH_MISMATCH_EXIT_CODE})\n"
                "fd,t=tempfile.mkstemp(prefix='.hq-tmp-',dir=d)\n"
                "try:\n"
                " with os.fdopen(fd,'wb') as f:\n"
                "  f.write(data);f.flush();os.fsync(f.fileno())\n"
                " os.chmod(t,0o555);os.replace(t,p)\n"
                "except BaseException:\n"
                " try: os.unlink(t)\n"
                " except OSError: pass\n"
                " raise\n"
                "old=sorted((x for x in glob.glob(os.path.join(d,'hq-*.py')) if x!=p),key=lambda x:os.path.getmtime(x),reverse=True)\n"
                "for x in old[1:]:\n"
                " try: os.unlink(x)\n"
                " except OSError: pass\n"
                "sys.stdin=io.TextIOWrapper(io.BytesIO(rest),encoding='utf-8')\n"
                "runpy.run_path(p,run_name='__main__')\n"
            )
            cold_cmd = f"python3 -I -c {shlex.quote(bootstrap)}"
            rc, stdout, stderr, timed_out = self._run_ssh(machine, cold_cmd, cold_stdin, rem_cold)
            if timed_out:
                raise TimeoutError(f"HostQueue cold upload timed out on {machine.alias}")

        if rc == _CACHE_HASH_MISMATCH_EXIT_CODE:
            raise HostQueueError(
                "host_queue_payload_hash_mismatch",
                f"HostQueue on {machine.alias} rejected a helper whose SHA-256 did not match the payload",
            )
        raw_out = stdout.strip()
        if not raw_out:
            err_clean = stderr.strip()
            err_low = err_clean.lower()
            if rc == 255 and (
                "permission denied" in err_low
                or "publickey" in err_low
                or "authentication failed" in err_low
                or "host key verification failed" in err_low
                or "too many authentication failures" in err_low
            ):
                raise HostQueueError(
                    "ssh_auth_failed",
                    f"SSH authentication failed connecting to {machine.alias}: {err_clean}",
                    remediation=(
                        f"Verify SSH key access (`ssh {machine.alias}`) or run "
                        f"`mindie host auth {machine.alias}` to configure credentials."
                    ),
                    exit_code=ExitCode.PRECONDITION_DENIED,
                )
            connect_failure = classify_connect_failure(
                exit_code=rc, stdout_bytes=len(stdout), ready_received=False, stderr_text=err_clean,
                repair_allowed_flag=False, has_fallback_cred=False,
            )
            if connect_failure.error_code is not None:
                remediation = f"Verify SSH connectivity to {machine.alias}, then retry the lease command."
                continuation = project_continuation(
                    error_code=connect_failure.error_code,
                    submission_state="not_sent",
                    resources_released=True if request["action"] == "submit-acquire" else None,
                    host=machine.ssh_host,
                    port=machine.ssh_port,
                    user=machine.ssh_user,
                    host_state_dir=host_state_dir,
                    remediation=remediation,
                )
                raise HostQueueError(
                    connect_failure.error_code,
                    f"SSH could not connect to {machine.alias}: {err_clean}",
                    remediation,
                    exit_code=ExitCode.PRECONDITION_DENIED,
                    details={"submission_state": "not_sent", "next": asdict(continuation)},
                )
            if rc != 255 and (
                "permissionerror" in err_low
                or "permission denied" in err_low
                or "operation not permitted" in err_low
            ):
                state_dir_hint = str(request.get("host_state_dir") or DEFAULT_HOST_STATE_DIR)
                raise HostQueueError(
                    "permission_denied",
                    f"HostQueue state directory permission denied on {machine.alias}: {err_clean}",
                    remediation=(
                        f"Fix permissions on {state_dir_hint} (`chmod 0777` or shared group `02770`) "
                        "or pass `--host-state-dir <writable-shared-dir>`."
                    ),
                    exit_code=ExitCode.PRECONDITION_DENIED,
                )
            raise HostQueueError(
                "host_queue_empty_response",
                f"HostQueue on {machine.alias} returned empty stdout (rc={rc}): {err_clean}",
            )
        try:
            parsed = json.loads(raw_out.splitlines()[-1])
        except ValueError as exc:
            raise HostQueueError(
                "host_queue_invalid_json",
                f"HostQueue on {machine.alias} returned invalid JSON: {raw_out[:200]}",
            ) from exc
        if not isinstance(parsed, dict):
            raise HostQueueError("host_queue_invalid_json", "HostQueue response was not a JSON object")
        self._warm_keys.add(cache_key)
        return parsed


def _iso_from_epoch(ts: float | None) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(float(ts), tz=UTC).isoformat().replace("+00:00", "Z")


def _receipt_from_wire(
    machine: MachineRecord,
    epoch: object,
    lease: object,
    *,
    submission_state: SubmissionState = "confirmed",
    host_state_dir: str = DEFAULT_HOST_STATE_DIR,
) -> LeaseReceipt:
    def invalid(field: str) -> HostQueueError:
        return HostQueueError(
            "host_queue_invalid_receipt",
            f"HostQueue returned an invalid lease receipt for {machine.alias} ({field})",
        )

    if not isinstance(epoch, str) or not epoch.strip() or epoch == "auto":
        raise invalid("coordination_epoch")
    if not isinstance(lease, Mapping):
        raise invalid("lease")
    if not isinstance(lease.get("lease_id"), str) or not lease["lease_id"].strip():
        raise invalid("lease_id")
    raw_state = lease.get("state")
    raw_mode = lease.get("mode")
    if raw_state not in ("queued", "active", "released", "expired", "orphaned_busy"):
        raise invalid("state")
    if raw_mode not in ("exclusive", "shared", "compile"):
        raise invalid("mode")
    state = cast(LeaseState, raw_state)
    mode = cast(LeaseMode, raw_mode)
    released = state in ("released", "expired")
    holding = state in ("active", "orphaned_busy")
    owner = lease.get("owner")
    if not isinstance(owner, str) or (not owner.strip() and not released):
        raise invalid("owner")

    def ids(field: str, *, low: int, high: int | None = None) -> tuple[int, ...]:
        values = lease.get(field)
        if not isinstance(values, list) or any(
            type(value) is not int or value < low or (high is not None and value > high)
            for value in values
        ) or len(values) != len(set(values)):
            raise invalid(field)
        return tuple(values)

    phys = ids("allowed_phy_ids", low=0)
    ports = ids("service_ports", low=SERVICE_PORT_MIN, high=SERVICE_PORT_MAX)
    fence = lease.get("fence_token")
    if type(fence) is not int or fence < 0 or (holding and fence == 0):
        raise invalid("fence_token")
    if state == "queued" and (fence or phys or ports):
        raise invalid("queued allocation")
    if released and (ports or (phys and not fence)):
        raise invalid("terminal allocation")
    if (mode == "compile" and phys) or (holding and mode != "compile" and not phys):
        raise invalid("device allocation")
    visible = ",".join(str(p) for p in phys)

    cb_raw = lease.get("compile_budget")
    compile_budget = None
    if holding and mode == "compile":
        if not isinstance(cb_raw, Mapping):
            raise invalid("compile_budget")
        for field in ("slots", "jobs_per_slot", "memory_limit_mb"):
            val = cb_raw.get(field)
            if type(val) is not int or val <= 0:
                raise invalid(f"compile_budget.{field}")
        cores = cb_raw.get("cpu_quota_cores")
        if type(cores) not in (int, float) or cores <= 0:
            raise invalid("compile_budget.cpu_quota_cores")
        try:
            cores = float(cores)
        except OverflowError as exc:
            raise invalid("compile_budget.cpu_quota_cores") from exc
        if not math.isfinite(cores):
            raise invalid("compile_budget.cpu_quota_cores")
        compile_budget = CompileBudget(
            slots=cb_raw["slots"], jobs_per_slot=cb_raw["jobs_per_slot"],
            memory_limit_mb=cb_raw["memory_limit_mb"], cpu_quota_cores=cores,
        )
    elif cb_raw is not None:
        raise invalid("unexpected compile_budget")

    expires = lease.get("expires_at")
    if expires is None and released:
        expires_at = ""
    else:
        if type(expires) not in (int, float):
            raise invalid("expires_at")
        try:
            expires_at = _iso_from_epoch(expires)
        except TimeoutError:
            raise
        except (ValueError, OverflowError, OSError) as exc:
            raise invalid("expires_at") from exc
    public_host = machine.alias if is_ip_literal(machine.ssh_host) else machine.ssh_host
    node = LeaseNodeReceipt(
        host=public_host,
        host_alias=machine.alias,
        container=lease.get("container_name"),
        canonical_host_id=machine.canonical_host_id,
        node_rank=0,
        nproc_per_node=len(phys),
        role="worker",
        lease_id=str(lease["lease_id"]),
        coordination_epoch=epoch,
        fence_token=fence,
        allowed_phy_ids=phys,
        ascend_rt_visible_devices=visible,
        service_ports=ports,
    )
    continuation = None
    if state == "orphaned_busy":
        continuation = project_continuation(
            error_code="orphaned_busy",
            submission_state=submission_state,
            resources_released=False,
            host=machine.ssh_host,
            port=machine.ssh_port,
            user=machine.ssh_user,
            lease_id=str(lease["lease_id"]),
            container_name=lease.get("container_name"),
            host_state_dir=host_state_dir,
        )
    raw_heartbeat = lease.get("last_heartbeat_at")
    if raw_heartbeat is None:
        heartbeat: str | None = None
    else:
        if type(raw_heartbeat) not in (float, int) or not math.isfinite(raw_heartbeat):
            raise invalid("last_heartbeat_at")
        try:
            heartbeat = _iso_from_epoch(raw_heartbeat)
        except TimeoutError:
            raise
        except (ValueError, OverflowError, OSError) as exc:
            raise invalid("last_heartbeat_at") from exc
    evidence = lease.get("busy_evidence")
    busy_evidence = None
    if evidence is not None:
        if not isinstance(evidence, dict) or any(type(evidence.get(k)) is not bool for k in ("ports", "anchor", "hw")):
            raise invalid("busy_evidence")
        busy_evidence = LeaseBusyEvidence(evidence["ports"], evidence["anchor"], evidence["hw"])
    return LeaseReceipt(
        schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
        lease_id=str(lease["lease_id"]),
        mode=mode,
        state=state,
        owner=owner,
        host=public_host,
        host_alias=machine.alias,
        container=lease.get("container_name"),
        canonical_host_id=machine.canonical_host_id,
        coordination_epoch=epoch,
        fence_token=fence,
        allowed_phy_ids=phys,
        ascend_rt_visible_devices=visible,
        service_ports=ports,
        compile_budget=compile_budget,
        master_addr=None,
        master_port=None,
        nnodes=1,
        node_rank=0,
        gang=None,
        nodes=(node,),
        expires_at=expires_at,
        submission_state=submission_state,
        resources_released=released,
        next=continuation,
        busy_evidence=busy_evidence,
        last_heartbeat_at=heartbeat,
        health_warnings=(
            tuple(str(w) for w in lease["health_warnings"] if isinstance(w, str) and w.strip())
            if isinstance(lease.get("health_warnings"), list)
            else ()
        ),
    )


class HostQueueClient:
    """High-level stateless HostQueue RPC client with 1-RTT cold acquire & subreaper integration."""

    def __init__(
        self,
        *,
        registry: MachinesRegistry | None = None,
        transport: HostQueueTransport | None = None,
        host_state_dir: str | None = None,
        shared_group: str | None = None,
        data_home: Path | None = None,
    ) -> None:
        self._registry = registry
        self._transport: HostQueueTransport = (
            transport if transport is not None else SshHostQueueTransport()
        )
        if host_state_dir is not None and host_state_dir.strip():
            resolved_dir = host_state_dir.strip()
        else:
            env_dir = os.environ.get("MINDIE_COORD_HOST_STATE_DIR", "").strip()
            resolved_dir = env_dir or DEFAULT_HOST_STATE_DIR
        self._host_state_dir = resolved_dir
        self._shared_group = shared_group
        self._data_home = data_home
        self._payload = load_host_queue_payload()
        self.last_index_warning: str | None = None

    def _attach_index_warning(self, receipt: LeaseReceipt, warning: str) -> LeaseReceipt:
        self.last_index_warning = warning
        if receipt.receipt_unconfirmed and receipt.receipt_warning:
            return receipt
        return replace(receipt, receipt_unconfirmed=True, receipt_warning=warning)

    def _record_index_acquired(self, receipt: LeaseReceipt) -> LeaseReceipt:
        if not receipt.lease_id or receipt.state in ("released", "expired"):
            return receipt
        owner_val = receipt.owner.strip() or None
        container_val = (receipt.container.strip() or None) if isinstance(receipt.container, str) else None
        try:
            upsert_lease_entry(
                LeaseIndexEntry(
                    lease_id=receipt.lease_id,
                    host_alias=receipt.host_alias,
                    coordination_epoch=receipt.coordination_epoch,
                    fence_token=receipt.fence_token,
                    host_state_dir=self._host_state_dir,
                    npu_ids=receipt.allowed_phy_ids,
                    gang_members=tuple(n.host_alias for n in receipt.nodes) if len(receipt.nodes) > 1 else (),
                    acquired_at=_iso_from_epoch(time.time()),
                    expires_at=receipt.expires_at,
                    state=receipt.state,
                    last_heartbeat_at=receipt.last_heartbeat_at,
                    owner=owner_val,
                    container_name=container_val,
                ),
                data_home=self._data_home,
            )
            self.last_index_warning = None
            return receipt
        except TimeoutError:
            raise
        except LockContentionError as exc:
            warn = "local leases_index.json lock contended; remote lease mutation committed"
            record_degraded("leases_index_lock_contended", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)
        except (OSError, StateCorruptError) as exc:
            warn = f"leases_index_update_failed:{exc}"
            record_degraded("leases_index_update_failed", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)

    def _record_index_expiry(self, receipt: LeaseReceipt) -> LeaseReceipt:
        if not receipt.lease_id:
            return receipt
        owner_val = receipt.owner.strip() or None
        container_val = (receipt.container.strip() or None) if isinstance(receipt.container, str) else None
        try:
            update_lease_expiry(
                receipt.lease_id,
                expires_at=receipt.expires_at,
                fence_token=receipt.fence_token,
                coordination_epoch=receipt.coordination_epoch,
                host_alias=receipt.host_alias,
                host_state_dir=self._host_state_dir,
                state=receipt.state,
                last_heartbeat_at=receipt.last_heartbeat_at,
                npu_ids=receipt.allowed_phy_ids,
                owner=owner_val,
                container_name=container_val,
                data_home=self._data_home,
            )
            self.last_index_warning = None
            return receipt
        except TimeoutError:
            raise
        except LockContentionError as exc:
            warn = "local leases_index.json lock contended; remote lease mutation committed"
            record_degraded("leases_index_lock_contended", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)
        except (OSError, StateCorruptError) as exc:
            warn = f"leases_index_update_failed:{exc}"
            record_degraded("leases_index_update_failed", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)

    def _record_index_released(self, receipt: LeaseReceipt) -> LeaseReceipt:
        if not receipt.lease_id:
            return receipt
        owner_val = receipt.owner.strip() or None
        container_val = (receipt.container.strip() or None) if isinstance(receipt.container, str) else None
        try:
            mark_lease_released(
                receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
                host_alias=receipt.host_alias,
                host_state_dir=self._host_state_dir,
                state=receipt.state,
                owner=owner_val,
                container_name=container_val,
                data_home=self._data_home,
            )
            self.last_index_warning = None
            return receipt
        except TimeoutError:
            raise
        except LockContentionError as exc:
            warn = "local leases_index.json lock contended; remote lease mutation committed"
            record_degraded("leases_index_lock_contended", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)
        except (OSError, StateCorruptError) as exc:
            warn = f"leases_index_update_failed:{exc}"
            record_degraded("leases_index_update_failed", f"lease_id={receipt.lease_id}: {exc}")
            return self._attach_index_warning(receipt, warn)

    @property
    def host_state_dir(self) -> str:
        return self._host_state_dir

    @property
    def payload(self) -> HostQueuePayload:
        return self._payload

    def resolve_machine(self, host_or_record: str | MachineRecord) -> MachineRecord:
        """Resolve an alias or MachineRecord through the bound MachinesRegistry."""
        return self._resolve_machine(host_or_record)

    def _resolve_machine(self, host_or_record: str | MachineRecord) -> MachineRecord:
        if isinstance(host_or_record, MachineRecord):
            return host_or_record
        reg = self._registry if self._registry is not None else load_machines()
        found = reg.get(host_or_record)
        if found is None:
            empty_reg = not reg.path.exists() or not reg.machines
            remote_hint = (
                " If you ran this inside `remote_Bash` on a target server, run `mindie-agent lease` "
                "on the local coordinator workstation where `~/.mindie/machines.json` lives instead."
                if empty_reg
                else ""
            )
            raise HostQueueError(
                "MACHINE_NOT_FOUND",
                f"Unknown host alias {host_or_record!r}",
                f"Register {host_or_record!r} in ~/.mindie/machines.json first.{remote_hint}",
                exit_code=ExitCode.USAGE_ERROR,
            )
        return found

    def _rpc(
        self,
        machine: MachineRecord,
        action: str,
        body: Mapping[str, Any],
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "protocol_version": HOST_QUEUE_PROTOCOL_VERSION,
            "action": action,
            "host_state_dir": self._host_state_dir,
            **body,
        }
        if "budget_s" not in req and "deadline_s" not in req:
            req["budget_s"] = round(max(0.001, float(timeout_s)), 3)
        if self._shared_group:
            req["shared_group"] = self._shared_group
        resp = self._transport.invoke(
            machine,
            payload=self._payload,
            host_state_dir=self._host_state_dir,
            request=req,
            timeout_s=timeout_s,
        )
        if not isinstance(resp, dict) or type(resp.get("ok")) is not bool:
            raise HostQueueError(
                "host_queue_invalid_response", f"{action} on {machine.alias} returned no boolean ok field"
            )
        if not resp.get("ok"):
            err_code = str(resp.get("error_code") or "host_queue_error")
            if err_code == "host_state_dir_sticky_protected_regular":
                record_coord_event(
                    "state_dir_permission_error",
                    host_alias=machine.alias,
                    error_code=err_code,
                    detail=str(resp.get("message", "")),
                )
            elif err_code in ("protocol_version_unsupported", "schema_version_mismatch"):
                record_coord_event(
                    "host_queue_protocol_error",
                    host_alias=machine.alias,
                    error_code=err_code,
                    detail=str(resp.get("remediation", "")),
                )
        return resp

    def status(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str | None = None,
        active_only: bool = False,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        """Read-only status query (PRAGMA query_only=ON; zero write lock)."""
        machine = self._resolve_machine(host)
        body: dict[str, Any] = {}
        if lease_id is not None:
            body["lease_id"] = lease_id
        elif active_only:
            body["active_only"] = True
        started_at = datetime.now(tz=UTC)
        status = self._rpc(machine, "status", body, timeout_s=timeout_s)
        self._verify_queue_directory(status)
        if status["ok"]:
            rows = status.get("leases")
            if not isinstance(rows, list) or any(not isinstance(item, dict) for item in rows):
                raise HostQueueError("host_queue_invalid_response", "Lease status requires a list of queue rows")
            return ObservedStatusResponse(
                status,
                provenance=StatusObservationProvenance(
                    host_alias=machine.alias,
                    host_state_dir=self._host_state_dir,
                    lease_id=lease_id,
                    active_only=active_only and lease_id is None,
                    observed_at=started_at,
                ),
            )
        return status

    def _verify_queue_directory(self, response: Mapping[str, Any]) -> None:
        if response.get("host_state_dir", self._host_state_dir) != self._host_state_dir:
            raise HostQueueError("host_queue_identity_mismatch", "HostQueue returned a different state directory")

    def observe_lease(
        self, host: str | MachineRecord, *, lease_id: str, coordination_epoch: str,
        fence_token: int, timeout_s: float = 10.0, require_unelapsed: bool = False,
    ) -> LeaseReceipt:
        """Read one exact queue generation without mutating the remote queue."""
        rec = self._resolve_machine(host)
        result = self.status(rec, lease_id=lease_id, timeout_s=timeout_s)
        rows = result.get("leases")
        if (
            result.get("ok") is not True or result.get("host_state_dir") != self._host_state_dir
            or not isinstance(rows, list) or len(rows) != 1
        ):
            raise HostQueueError("lease_observation_unconfirmed", f"Queue did not return one row for {lease_id}")
        receipt = _receipt_from_wire(
            rec, result.get("coordination_epoch"), rows[0], host_state_dir=self._host_state_dir,
        )
        self._match_disposition(receipt, lease_id, coordination_epoch, fence_token)
        if require_unelapsed and rows[0].get("ttl_elapsed") is not False:
            raise HostQueueError("lease_expired", f"Lease {lease_id} has no unelapsed TTL on the queue")
        return receipt

    def _match_disposition(
        self, receipt: LeaseReceipt, lease_id: str, epoch: str, fence: int | None,
    ) -> LeaseReceipt:
        if receipt.lease_id != lease_id or receipt.coordination_epoch != epoch or (
            receipt.fence_token != (fence or 0)
        ):
            raise HostQueueError("host_queue_identity_mismatch", f"Queue disposition does not match lease {lease_id}")
        return receipt

    def record_observed_disposition(self, receipt: LeaseReceipt) -> LeaseReceipt:
        if receipt.resources_released:
            return self._record_index_released(receipt)
        if receipt.state in ("queued", "active", "orphaned_busy"):
            return self._record_index_expiry(receipt)
        return receipt

    def project_status(
        self,
        host: str,
        response: Mapping[str, Any],
        *,
        lease_id: str | None = None,
        observed_before: datetime | None = None,
    ) -> None:
        """Project observed queue state and reconcile absent locally indexed leases."""
        rec = self._resolve_machine(host)
        if "ok" not in response or response["ok"] is not True:
            return
        if "host_state_dir" in response and response["host_state_dir"] != self._host_state_dir:
            record_degraded(
                "leases_index_reconcile_scope_mismatch",
                f"host={rec.alias}: status host_state_dir mismatch",
            )
            return
        provenance = (
            response.observation_provenance
            if isinstance(response, ObservedStatusResponse)
            else None
        )
        if provenance is not None and (
            provenance.host_alias != rec.alias or provenance.host_state_dir != self._host_state_dir
        ):
            record_degraded(
                "leases_index_reconcile_scope_mismatch",
                f"host={rec.alias}: status provenance host={provenance.host_alias} dir={provenance.host_state_dir}",
            )
            return

        live_ids: set[str] = set()
        for item in response["leases"]:
            item_state = item.get("state")
            if item_state in ("queued", "active", "orphaned_busy", "released", "expired"):
                receipt = _receipt_from_wire(
                    rec, response.get("coordination_epoch"), item, host_state_dir=self._host_state_dir,
                )
                if receipt.state in ("queued", "active", "orphaned_busy"):
                    live_ids.add(receipt.lease_id)
                self.record_observed_disposition(receipt)

        if provenance is None:
            record_degraded(
                "leases_index_reconcile_missing_provenance",
                f"host={rec.alias}: absence reconciliation requires ObservedStatusResponse provenance",
            )
            return
        if provenance.lease_id != lease_id:
            record_degraded(
                "leases_index_reconcile_scope_mismatch",
                f"host={rec.alias}: query_lease_id={provenance.lease_id!r} projection_lease_id={lease_id!r}",
            )
            return
        if observed_before is not None:
            if observed_before.tzinfo is None or observed_before.utcoffset() != UTC.utcoffset(observed_before):
                record_degraded(
                    "leases_index_reconcile_invalid_timestamp",
                    f"host={rec.alias}: observed_before must be expressed in UTC",
                )
                return
            boundary = min(observed_before, provenance.observed_at)
        else:
            boundary = provenance.observed_at

        raw_epoch = response.get("coordination_epoch")
        valid_epoch = isinstance(raw_epoch, str) and bool(raw_epoch.strip()) and raw_epoch != "auto"
        uninitialized = response.get("initialized") is False and raw_epoch is None
        if not (valid_epoch or uninitialized):
            return
        try:
            reconcile_host_leases(
                host_alias=rec.alias,
                host_state_dir=self._host_state_dir,
                coordination_epoch=raw_epoch if valid_epoch else None,
                live_lease_ids=live_ids,
                only_lease_id=lease_id,
                observed_before=boundary,
                data_home=self._data_home,
            )
        except TimeoutError:
            raise
        except LockContentionError as exc:
            record_degraded("leases_index_lock_contended", f"host={rec.alias}: {exc}")
        except (OSError, StateCorruptError, ValueError) as exc:
            record_degraded("leases_index_reconcile_failed", f"host={rec.alias}: {exc}")

    def ensure_helper_deployed(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str | None = None,
        timeout_s: float = 15.0,
    ) -> str:
        """Ensure the current hashed HostQueue helper exists on-host before leased `go`."""
        machine = self._resolve_machine(host)
        script_path = remote_script_path(self._host_state_dir, payload=self._payload)
        if isinstance(self._transport, SshHostQueueTransport):
            cache_key = (machine.canonical_host_id, self._host_state_dir, self._payload.sha256_short)
            if cache_key in self._transport._warm_keys:
                return script_path
        elif isinstance(self._transport, LocalHostQueueTransport):
            if _atomic_install_script_local(Path(script_path), self._payload):
                self._transport.upload_count += 1
            return script_path
        self.status(machine, lease_id=lease_id, active_only=(lease_id is None), timeout_s=timeout_s)
        return script_path

    def submit_acquire(
        self,
        request: LeaseRequest,
        *,
        machine: MachineRecord | None = None,
        timeout_s: float = 30.0,
    ) -> LeaseReceipt:
        """Submit and acquire a lease in 1 RTT when expected_epoch='auto'."""
        rec = machine if machine is not None else self._resolve_machine(request.host_alias)
        owner = request.owner.strip() or resolve_owner()
        lease_id = f"lease-{uuid.uuid4().hex[:12]}"
        body: dict[str, Any] = {
            "lease_id": lease_id,
            "owner": owner,
            "mode": request.mode,
            "requested_count": request.requested_count,
            "requested_devices": list(request.requested_devices),
            "per_die_hbm_mb": request.per_die_hbm_mb,
            "service_port_count": request.service_port_count,
            "requested_ports": list(request.requested_ports),
            "allow_external_busy": request.allow_external_busy,
            "compile_slots": request.compile_slots,
            "priority": request.priority,
            "queue_ttl_s": request.queue_ttl_s,
            "heartbeat_ttl_s": request.heartbeat_ttl_s,
            "estimated_duration_s": request.estimated_duration_s,
            "expected_epoch": request.expected_epoch,
            "allow_queue": request.allow_queue,
            "container_name": request.container_name,
            "gang_id": request.gang_id,
        }
        try:
            resp = self._rpc(rec, "submit-acquire", body, timeout_s=timeout_s)
        except TimeoutError as exc:
            cont = project_continuation(
                error_code="submit_acquire_timeout",
                submission_state="uncertain",
                resources_released=None,
                host=rec.ssh_host,
                port=rec.ssh_port,
                user=rec.ssh_user,
                lease_id=lease_id,
                container_name=request.container_name,
                host_state_dir=self._host_state_dir,
                remediation=(
                    f"submit-acquire timed out on {rec.alias} ({exc}); check "
                    f"`mindie-agent lease status {rec.alias} --lease-id {lease_id}` before retrying."
                ),
            )
            public_host = rec.alias if is_ip_literal(rec.ssh_host) else rec.ssh_host
            return LeaseReceipt(
                schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
                lease_id=lease_id,
                mode=request.mode,
                state="queued",
                owner=owner,
                host=public_host,
                host_alias=rec.alias,
                container=request.container_name,
                canonical_host_id=rec.canonical_host_id,
                coordination_epoch="",
                fence_token=0,
                allowed_phy_ids=(),
                ascend_rt_visible_devices="",
                service_ports=(),
                compile_budget=None,
                master_addr=None,
                master_port=None,
                nnodes=1,
                node_rank=0,
                gang=None,
                nodes=(),
                expires_at="",
                submission_state="uncertain",
                resources_released=False,
                next=cont,
            )

        if not resp.get("ok"):
            raise HostQueueError(
                str(resp.get("error_code", "submit_acquire_failed")),
                str(resp.get("message") or f"submit-acquire failed: {resp}"),
                str(resp.get("remediation", "")),
                details=resp,
            )

        epoch = resp.get("coordination_epoch")
        lease_data = resp.get("lease")
        receipt = _receipt_from_wire(
            rec, epoch, lease_data, submission_state="confirmed", host_state_dir=self._host_state_dir
        )

        # Optional bounded wait loop when queued and wait_s > 0.
        if receipt.state == "queued" and request.wait_s > 0.0:
            wait_deadline = Deadline.from_timeout(float(request.wait_s), cleanup_grace_s=0.0)
            delay = 0.25
            while receipt.state == "queued":
                rem_before = wait_deadline.remaining_s()
                if rem_before <= 0.0:
                    break
                sleep_s = min(delay, rem_before)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                delay = min(delay * 1.5, 2.0)
                rem_after = wait_deadline.remaining_s()
                if rem_after <= 0.0:
                    break
                poll_timeout = min(timeout_s, 15.0, rem_after)
                if poll_timeout <= 0.0:
                    break
                try:
                    hk = self._rpc(
                        rec,
                        "housekeep",
                        {"budget_s": round(max(0.001, poll_timeout), 3)},
                        timeout_s=poll_timeout,
                    )
                except TimeoutError as exc:
                    record_degraded(
                        "host_queue_wait_housekeep_timeout",
                        f"host={rec.alias} lease_id={receipt.lease_id}: {exc}",
                    )
                    break
                if not hk.get("ok"):
                    break
                rem_status = wait_deadline.remaining_s()
                if rem_status <= 0.0:
                    break
                status_timeout = min(timeout_s, 15.0, rem_status)
                try:
                    st = self.status(rec, lease_id=receipt.lease_id, timeout_s=status_timeout)
                except TimeoutError as exc:
                    record_degraded(
                        "host_queue_wait_status_timeout",
                        f"host={rec.alias} lease_id={receipt.lease_id}: {exc}",
                    )
                    break
                if st.get("ok") and st.get("leases"):
                    receipt = _receipt_from_wire(
                        rec,
                        st.get("coordination_epoch"),
                        st["leases"][0],
                        submission_state="confirmed",
                        host_state_dir=self._host_state_dir,
                    )
            if receipt.state == "queued" and receipt.lease_id:
                return self._cancel_unwanted_queued_receipt(rec, receipt, timeout_s=timeout_s)
        elif receipt.state == "queued" and not request.allow_queue and receipt.lease_id:
            return self._cancel_unwanted_queued_receipt(rec, receipt, timeout_s=timeout_s)
        return self._record_index_acquired(receipt)

    def _cancel_unwanted_queued_receipt(
        self,
        rec: MachineRecord,
        receipt: LeaseReceipt,
        *,
        timeout_s: float,
    ) -> LeaseReceipt:
        cancel_timeout = min(timeout_s, 15.0)
        try:
            return self.release(
                rec,
                lease_id=receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch,
                quiet=False,
                timeout_s=cancel_timeout,
            )
        except TimeoutError as exc:
            record_degraded(
                "host_queue_wait_cancel_timeout",
                f"host={rec.alias} lease_id={receipt.lease_id}: {exc}",
            )
            raise
        except HostQueueError as exc:
            if exc.error_code == "fence_mismatch":
                st = self.status(rec, lease_id=receipt.lease_id, timeout_s=cancel_timeout)
                if st.get("ok") and st.get("leases"):
                    fresh = _receipt_from_wire(
                        rec,
                        st.get("coordination_epoch"),
                        st["leases"][0],
                        submission_state="confirmed",
                        host_state_dir=self._host_state_dir,
                    )
                    if fresh.state == "active" and fresh.fence_token > 0:
                        return self.release(
                            rec,
                            lease_id=fresh.lease_id,
                            coordination_epoch=fresh.coordination_epoch,
                            fence_token=fresh.fence_token,
                            quiet=False,
                            timeout_s=cancel_timeout,
                        )
                    return fresh
                raise
            record_degraded(
                "host_queue_wait_cancel_failed",
                f"host={rec.alias} lease_id={receipt.lease_id}: {exc}",
            )
            raise

    def heartbeat(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str,
        coordination_epoch: str,
        fence_token: int,
        ttl_s: float | None = None,
        timeout_s: float = 15.0,
    ) -> LeaseReceipt:
        """Renew an active lease TTL using its epoch and monotonic fence_token."""
        rec = self._resolve_machine(host)
        if ttl_s is not None and (not math.isfinite(ttl_s) or ttl_s <= 0 or ttl_s > MAX_HEARTBEAT_TTL_S):
            raise ValueError(f"Heartbeat TTL must be finite in (0, {MAX_HEARTBEAT_TTL_S:g}] seconds")
        resp = self._rpc(
            rec,
            "heartbeat",
            {
                "lease_id": lease_id,
                "expected_epoch": coordination_epoch,
                "fence_token": fence_token,
                "heartbeat_ttl_s": ttl_s,
            },
            timeout_s=timeout_s,
        )
        if not resp.get("ok"):
            raise HostQueueError(
                str(resp.get("error_code", "heartbeat_failed")),
                f"heartbeat failed for {lease_id}: {resp}",
                details=resp,
            )
        receipt = _receipt_from_wire(
            rec,
            resp.get("coordination_epoch"),
            resp.get("lease"),
            host_state_dir=self._host_state_dir,
        )
        self._verify_queue_directory(resp)
        self._match_disposition(receipt, lease_id, coordination_epoch, fence_token)
        return self._record_index_expiry(receipt)

    def anchor(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str,
        coordination_epoch: str,
        fence_token: int,
        process_anchor: ProcessAnchor,
        timeout_s: float = 15.0,
    ) -> LeaseReceipt:
        """Attach an O(1) non-root ProcessAnchor (flock / pid+start_ticks+boot_id) to a lease."""
        rec = self._resolve_machine(host)
        resp = self._rpc(
            rec,
            "anchor",
            {
                "lease_id": lease_id,
                "expected_epoch": coordination_epoch,
                "fence_token": fence_token,
                "anchor": {
                    "host_pid": process_anchor.host_pid,
                    "start_ticks": process_anchor.start_ticks,
                    "boot_id": process_anchor.boot_id,
                    "lock_path": process_anchor.lock_path,
                },
            },
            timeout_s=timeout_s,
        )
        if not resp.get("ok"):
            raise HostQueueError(
                str(resp.get("error_code", "anchor_failed")),
                f"anchor failed for {lease_id}: {resp}",
                details=resp,
            )
        return _receipt_from_wire(
            rec,
            resp.get("coordination_epoch"),
            resp.get("lease"),
            host_state_dir=self._host_state_dir,
        )

    def release(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str,
        coordination_epoch: str,
        fence_token: int | None = None,
        quiet: bool = False,
        settle: bool = False,
        interval: float | None = None,
        timeout_s: float = 20.0,
    ) -> LeaseReceipt:
        """Release a lease; fixes the 0.0 interval bug and uses 0s wait when quiet=True."""
        rec = self._resolve_machine(host)
        if fence_token is None:
            indexed = lookup_lease_entry(lease_id, data_home=self._data_home)
            if indexed is not None and (
                indexed.host_alias, indexed.host_state_dir, indexed.coordination_epoch
            ) == (rec.alias, self._host_state_dir, coordination_epoch):
                fence_token = indexed.fence_token or None
        interval_s = 2.0 if interval is None else float(interval)
        body: dict[str, Any] = {
            "lease_id": lease_id,
            "expected_epoch": coordination_epoch,
            "quiet": quiet,
        }
        if fence_token is not None:
            body["fence_token"] = fence_token

        resp = self._rpc(rec, "release", body, timeout_s=timeout_s)
        if not resp.get("ok"):
            raise HostQueueError(
                str(resp.get("error_code", "release_failed")),
                f"release failed for {lease_id}: {resp}",
                details=resp,
            )
        receipt = _receipt_from_wire(
            rec,
            resp.get("coordination_epoch"),
            resp.get("lease"),
            host_state_dir=self._host_state_dir,
        )
        self._verify_queue_directory(resp)
        self._match_disposition(receipt, lease_id, coordination_epoch, fence_token)
        if receipt.state not in ("released", "expired", "orphaned_busy") or (
            receipt.resources_released and not receipt.owner
        ):
            raise HostQueueError("lease_release_unconfirmed", f"Queue did not confirm release of {lease_id}")
        if settle and receipt.state == "orphaned_busy":
            if interval_s > 0.0:
                time.sleep(interval_s)
            hk = self._rpc(rec, "housekeep", {}, timeout_s=timeout_s)
            if not hk.get("ok"):
                self.record_observed_disposition(receipt)
                raise HostQueueError(str(hk.get("error_code", "housekeep_failed")), "Release settle failed", details=hk)
            receipt = self.observe_lease(
                rec, lease_id=lease_id, coordination_epoch=coordination_epoch,
                fence_token=receipt.fence_token, timeout_s=timeout_s,
            )
        return self.record_observed_disposition(receipt)

    def reclaim(
        self,
        host: str | MachineRecord,
        *,
        lease_id: str,
        coordination_epoch: str,
        force: bool = False,
        yes: bool = False,
        timeout_s: float = 20.0,
    ) -> LeaseReceipt:
        """Operator force-reclaim of SQLite lease state; NEVER kills external processes."""
        if not (force and yes):
            raise HostQueueError(
                "reclaim_confirmation_required",
                "reclaim requires explicit force=True and yes=True confirmation.",
                "Inspect `mindie-agent lease status` first, then pass `--force --yes`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        rec = self._resolve_machine(host)
        # Read-only status pre-check before explicit force reclaim.
        _ = self.status(rec, lease_id=lease_id, timeout_s=min(timeout_s, 10.0))
        resp = self._rpc(
            rec,
            "reclaim",
            {
                "lease_id": lease_id,
                "expected_epoch": coordination_epoch,
                "force": True,
            },
            timeout_s=timeout_s,
        )
        if not resp.get("ok"):
            raise HostQueueError(
                str(resp.get("error_code", "reclaim_failed")),
                f"reclaim failed for {lease_id}: {resp}",
                details=resp,
            )
        receipt = _receipt_from_wire(
            rec,
            resp.get("coordination_epoch"),
            resp.get("lease"),
            host_state_dir=self._host_state_dir,
        )
        return self._record_index_released(receipt)

    def submit_dispatched(
        self,
        request: LeaseRequest,
        *,
        command: str,
        cwd: str,
        subreaper: SubreaperBridge,
        extra_env: Mapping[str, str] | None = None,
        yield_ms: int = 30_000,
        timeout_ms: int | None = None,
        description: str | None = None,
        use_container: bool = False,
        machine: MachineRecord | None = None,
    ) -> DispatchedLeaseResult:
        """Run 4-step subreaper prepare -> HostQueue acquire -> build hooks -> subreaper go."""
        rec = machine if machine is not None else self._resolve_machine(request.host_alias)
        user_env_pairs = validate_user_env(extra_env or {})
        target = machine_to_target_spec(rec, use_container=use_container, cwd=cwd)

        # Step 1: Prepare the requested gated job on the remote subreaper.
        requested_id = f"lease_dispatch_{uuid.uuid4().hex[:12]}"
        prep_spec = SubreaperStartSpec(
            job_id=requested_id,
            command=command,
            cwd=cwd,
            yield_ms=yield_ms,
            timeout_ms=timeout_ms,
            extra_env=user_env_pairs,
            gated=True,
            description=description,
        )
        job_id = require_prepared_job(subreaper.prepare(target, prep_spec), requested_id).job_id

        # Step 2: Acquire HostQueue lease in 1 RTT (expected_epoch="auto").
        receipt = self.submit_acquire(request, machine=rec)
        if receipt.state != "active" or receipt.submission_state != "confirmed":
            raise HostQueueError(
                "lease_not_active",
                f"Lease {receipt.lease_id or '<unassigned>'} entered state={receipt.state!r} instead of 'active'.",
                "Wait for resources or adjust lease requirements before dispatching.",
            )

        # Step 3: Build frozen LeaseAttachment + SubreaperExitHook + SubreaperStartSpec.
        start_spec = build_subreaper_start_spec(
            receipt,
            job_id=job_id,
            command=command,
            cwd=cwd,
            extra_env=extra_env,
            yield_ms=yield_ms,
            timeout_ms=timeout_ms,
            gated=True,
            host_state_dir=self._host_state_dir,
            allow_external_busy=request.allow_external_busy,
            description=description,
            payload=self._payload,
        )
        assert start_spec.lease_attachment is not None
        attachment = start_spec.lease_attachment
        exit_hook = start_spec.exit_hooks[0]

        env_inject: dict[str, str] = dict(user_env_pairs)
        if receipt.ascend_rt_visible_devices:
            env_inject["ASCEND_RT_VISIBLE_DEVICES"] = receipt.ascend_rt_visible_devices
        if receipt.service_ports:
            env_inject["MINDIE_SERVICE_PORT"] = str(receipt.service_ports[0])
            env_inject["MINDIE_SERVICE_PORTS"] = ",".join(str(p) for p in receipt.service_ports)

        # Step 4: Release gate on remote subreaper_daemon; rollback lease on pre-start error.
        try:
            subreaper.go(target, job_id, env_inject, attachment, start_spec.exit_hooks)
        except TimeoutError as exc:
            cont = project_continuation(
                error_code="subreaper_go_timeout",
                submission_state="uncertain",
                resources_released=None,
                host=rec.ssh_host,
                port=rec.ssh_port,
                user=rec.ssh_user,
                lease_id=receipt.lease_id,
                job_id=job_id,
                container_name=request.container_name,
                unreleased_leases=(receipt.lease_id,),
                host_state_dir=self._host_state_dir,
                remediation=(
                    f"subreaper_go timed out for job {job_id} ({exc}); inspect remote job & lease "
                    f"{receipt.lease_id} before retrying."
                ),
            )
            raise HostQueueError(
                "subreaper_go_uncertain",
                cont.remediation,
                cont.native_escape_cmd,
                exit_code=ExitCode.UNCERTAIN,
                details={"continuation": cont},
            ) from exc
        except Exception:
            try:
                self.release(
                    rec,
                    lease_id=receipt.lease_id,
                    coordination_epoch=receipt.coordination_epoch,
                    fence_token=receipt.fence_token,
                    quiet=True,
                )
            except Exception as rollback_exc:
                record_coord_event(
                    "rollback_incomplete",
                    host_alias=rec.alias,
                    error_code="dispatch_rollback_failed",
                    detail=f"Failed to release lease {receipt.lease_id} after subreaper_go error: {rollback_exc}",
                )
                record_degraded(
                    "dispatch_rollback_failed",
                    f"host={rec.alias} lease_id={receipt.lease_id}: {rollback_exc}",
                )
            raise

        return DispatchedLeaseResult(
            job_id=job_id,
            lock_path=None,
            receipt=receipt,
            lease_attachment=attachment,
            exit_hook=exit_hook,
            start_spec=start_spec,
        )
