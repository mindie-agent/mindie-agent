# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified daemonless resumable campaign & checkpoint kernel for MindIE-Agent workflows.

[Role] Owns transactional SQLite WAL campaign persistence, fsync'd SHA-256-sealed receipts.jsonl,
torn-tail & SIGKILL recovery, deterministic idempotency caching, monotone OOM dominance pruning,
UNKNOWN_EXTERNAL reconciliation, bounded generation retention, and read-only observability.
[Invariants]
- Zero torch/torch_npu imports; zero subprocess calls; zero raw os.kill(pid, 0) probes.
- All SQLite opens go exclusively through mindie_agent.core.sqlite.open_database (WAL + DrvFS guard).
- Read-only observability (status/list/inspect) and --dry-run perform zero disk writes.
- Every OSError handler is preceded by `except TimeoutError: raise`.
- Receipt Honesty: mirror checkpoint.json write failure after SQLite commit keeps OK + receipt_warning.
[Timeouts & Locks] Uses core.locks.FileLock on campaign.lock (never unlinked); honors SIGINT/SIGTERM
and cancel_event cleanly with ExitCode.CANCELLED (130).
[Side-Effect Policy] Zero side effects on import; all state lives under <state_dir>/<campaign_id>/.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import importlib
import json
import logging
import math
import os
import platform as stdlib_platform
import re
import shlex
import shutil
import signal
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent.contracts.digest import canonical_bytes, canonical_sha256
from mindie_agent.core import sqlite as _core_sqlite
from mindie_agent.core.io import (
    atomic_write_text,
    retire_to_trash,
    sha256_file_with_size,
    staged_atomic_publish,
    sweep_trash,
)
from mindie_agent.core.json_stream import iter_binary_jsonl_records
from mindie_agent.core.locks import (
    FileLock,
    GenerationLease,
    acquire_generation_lease,
    is_generation_in_use,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    ExitCode,
    LockContentionError,
    MindieCoreError,
)
from mindie_agent.core.platform import PlatformKind, resolve_data_home
from mindie_agent.core.process import ProcessStartSignature, pid_is_alive, process_start_signature
from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    CampaignCancelledError,
    CampaignError,
    CampaignLockedError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    DomainVerdict,
    FailureClass,
    ReconcileResult,
    ReconcileRunningHook,
    UnitContext,
    UnitExecutionResult,
    UnitExecutor,
    UnitRecord,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)

__all__ = (
    "CAMPAIGN_SCHEMA_VERSION",
    "CANCEL_REQUEST_FILENAME",
    "CampaignKernel",
    "ValidatedModelTarget",
    "abort_campaign",
    "cancel_request_path",
    "compute_idempotency_key",
    "enforce_generation_retention",
    "inspect_campaign",
    "list_campaigns",
    "reconcile_unit",
    "recover_receipts_journal",
    "request_campaign_abort",
    "resolve_campaigns_root",
    "status_campaign",
    "validate_workflow_model_target",
)

CAMPAIGN_SCHEMA_VERSION: int = 2
CANCEL_REQUEST_FILENAME: str = "cancel.request.json"
_CANCEL_REQUEST_FILENAME: str = CANCEL_REQUEST_FILENAME
_TERMINAL_CAMPAIGN_STATES: frozenset[str] = frozenset(
    {
        CampaignState.SUCCEEDED.value,
        CampaignState.FAILED.value,
        CampaignState.ABORTED.value,
    }
)
_LOGGER = logging.getLogger(__name__)
_VOLATILE_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "pid",
        "controller_pid",
        "timestamp",
        "ts_utc",
        "created_at_utc",
        "updated_at_utc",
        "lease_id",
        "fence_token",
        "campaign_id",
        "attempt_id",
        "attempt_no",
        "host_alias",
        "ASCEND_RT_VISIBLE_DEVICES",
        "MINDIE_LEASE_ID",
        "MINDIE_FENCE_TOKEN",
        "MASTER_PORT",
    }
)

_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        campaign_id            TEXT PRIMARY KEY CHECK (length(trim(campaign_id)) > 0),
        workflow_type          TEXT NOT NULL CHECK (workflow_type IN (
                                   'profile-capture', 'calibrate-stack', 'model-ceiling', 'model-advisor'
                               )),
        schema_version         TEXT NOT NULL,
        state                  TEXT NOT NULL CHECK (state IN (
                                   'PENDING', 'RUNNING', 'SUCCEEDED', 'PARTIAL',
                                   'FAILED', 'ABORTED', 'NEEDS_RECONCILE'
                               )),
        spec_sha256            TEXT NOT NULL CHECK (length(spec_sha256) = 64),
        spec_canonical_json    TEXT NOT NULL,
        state_dir              TEXT NOT NULL,
        exp_id                 TEXT,
        max_failures           INTEGER NOT NULL DEFAULT 3 CHECK (max_failures >= 1),
        concurrency            INTEGER NOT NULL DEFAULT 1 CHECK (concurrency >= 1),
        oom_prune_enabled      INTEGER NOT NULL DEFAULT 1 CHECK (oom_prune_enabled IN (0, 1)),
        active_generation      INTEGER NOT NULL DEFAULT 1 CHECK (active_generation >= 1),
        active_controller_pid  INTEGER,
        active_controller_host TEXT,
        active_controller_sig  TEXT,
        failure_count          INTEGER NOT NULL DEFAULT 0 CHECK (failure_count >= 0),
        total_card_seconds     REAL NOT NULL DEFAULT 0.0 CHECK (total_card_seconds >= 0.0),
        created_at_utc         TEXT NOT NULL,
        updated_at_utc         TEXT NOT NULL,
        finished_at_utc        TEXT,
        last_error_code        TEXT,
        last_error_message     TEXT,
        domain_verdict         TEXT,
        domain_exit_code       INTEGER,
        domain_artifact_sha256 TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stages (
        campaign_id            TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        stage_id               TEXT NOT NULL CHECK (length(trim(stage_id)) > 0),
        stage_order            INTEGER NOT NULL CHECK (stage_order >= 0),
        depends_on_json        TEXT NOT NULL DEFAULT '[]',
        state                  TEXT NOT NULL CHECK (state IN (
                                   'PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED_RETRYABLE',
                                   'FAILED_TERMINAL', 'SKIPPED', 'UNKNOWN_EXTERNAL'
                               )),
        started_at_utc         TEXT,
        finished_at_utc        TEXT,
        summary_json           TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (campaign_id, stage_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS work_units (
        campaign_id            TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        unit_id                TEXT NOT NULL CHECK (length(trim(unit_id)) > 0),
        stage_id               TEXT NOT NULL,
        unit_order             INTEGER NOT NULL CHECK (unit_order >= 0),
        idempotency_key        TEXT NOT NULL CHECK (length(idempotency_key) = 64),
        env_fingerprint_id     TEXT NOT NULL,
        target_host            TEXT,
        params_canonical_json  TEXT NOT NULL,
        depends_on_units_json  TEXT NOT NULL DEFAULT '[]',
        dominance_key_json     TEXT,
        state                  TEXT NOT NULL CHECK (state IN (
                                   'PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED_RETRYABLE',
                                   'FAILED_TERMINAL', 'SKIPPED', 'UNKNOWN_EXTERNAL'
                               )),
        max_attempts           INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
        attempt_count          INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
        reused_from_attempt_id TEXT,
        skip_reason            TEXT,
        last_error_code        TEXT,
        last_error_class       TEXT CHECK (last_error_class IS NULL OR last_error_class IN (
                                   'RETRYABLE_TRANSIENT', 'TERMINAL_OOM', 'TERMINAL_CONFIG',
                                   'TERMINAL_ABI', 'TERMINAL_THERMAL', 'UNKNOWN_EXTERNAL', 'CANCELLED'
                               )),
        last_error_message     TEXT,
        reconcile_hint_json    TEXT,
        result_summary_json    TEXT,
        domain_verdict         TEXT,
        domain_exit_code       INTEGER,
        created_at_utc         TEXT NOT NULL,
        updated_at_utc         TEXT NOT NULL,
        PRIMARY KEY (campaign_id, unit_id),
        FOREIGN KEY (campaign_id, stage_id) REFERENCES stages(campaign_id, stage_id) ON DELETE CASCADE,
        CHECK (state != 'UNKNOWN_EXTERNAL' OR reconcile_hint_json IS NOT NULL),
        CHECK (state != 'SKIPPED' OR skip_reason IS NOT NULL)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_units_campaign_state
        ON work_units(campaign_id, stage_id, state, unit_order)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_units_idempotency
        ON work_units(idempotency_key, state)
    """,
    """
    CREATE TABLE IF NOT EXISTS attempts (
        attempt_id             TEXT PRIMARY KEY CHECK (length(trim(attempt_id)) > 0),
        campaign_id            TEXT NOT NULL,
        unit_id                TEXT NOT NULL,
        attempt_no             INTEGER NOT NULL CHECK (attempt_no >= 1),
        state                  TEXT NOT NULL CHECK (state IN (
                                   'RUNNING', 'SUCCEEDED', 'FAILED_RETRYABLE',
                                   'FAILED_TERMINAL', 'UNKNOWN_EXTERNAL', 'ADOPTED_SUCCEEDED'
                               )),
        submission_state       TEXT NOT NULL CHECK (submission_state IN (
                                   'not_sent', 'in_flight', 'committed', 'uncertain'
                               )),
        effect_state           TEXT NOT NULL CHECK (effect_state IN (
                                   'not_applied', 'completed', 'failed', 'unknown'
                               )),
        controller_pid         INTEGER NOT NULL,
        controller_host        TEXT NOT NULL,
        controller_start_sig   TEXT NOT NULL,
        remote_host            TEXT,
        remote_job_id          TEXT,
        lease_id               TEXT,
        coordination_epoch     TEXT,
        fence_token            INTEGER CHECK (fence_token IS NULL OR fence_token > 0),
        dfx_op_id              TEXT NOT NULL,
        started_at_utc         TEXT NOT NULL,
        heartbeat_at_utc       TEXT NOT NULL,
        finished_at_utc        TEXT,
        duration_ms            REAL CHECK (duration_ms IS NULL OR duration_ms >= 0.0),
        card_seconds           REAL NOT NULL DEFAULT 0.0 CHECK (card_seconds >= 0.0),
        exit_code              INTEGER,
        error_code             TEXT,
        error_message          TEXT,
        stderr_tail            TEXT,
        pre_telemetry_json     TEXT,
        post_telemetry_json    TEXT,
        thermal_valid          INTEGER CHECK (thermal_valid IS NULL OR thermal_valid IN (0, 1)),
        dfx_trace_json         TEXT,
        UNIQUE (campaign_id, unit_id, attempt_no),
        FOREIGN KEY (campaign_id, unit_id) REFERENCES work_units(campaign_id, unit_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_attempts_running
        ON attempts(campaign_id, state, heartbeat_at_utc)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_attempts_remote_job
        ON attempts(remote_host, remote_job_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        artifact_id            TEXT PRIMARY KEY CHECK (length(trim(artifact_id)) > 0),
        campaign_id            TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        unit_id                TEXT,
        attempt_id             TEXT REFERENCES attempts(attempt_id) ON DELETE SET NULL,
        name                   TEXT NOT NULL,
        kind                   TEXT NOT NULL,
        schema_version         TEXT NOT NULL,
        location_type          TEXT NOT NULL CHECK (location_type IN ('local', 'remote_ref')),
        host_alias             TEXT,
        path                   TEXT NOT NULL,
        sha256                 TEXT CHECK (sha256 IS NULL OR length(sha256) = 64),
        size_bytes             INTEGER NOT NULL CHECK (size_bytes >= 0),
        generation             INTEGER NOT NULL DEFAULT 1 CHECK (generation >= 1),
        quarantined            INTEGER NOT NULL DEFAULT 0 CHECK (quarantined IN (0, 1)),
        qualified              INTEGER NOT NULL DEFAULT 1 CHECK (qualified IN (0, 1)),
        created_at_utc         TEXT NOT NULL,
        CHECK (location_type = 'remote_ref' OR sha256 IS NOT NULL)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_artifacts_unit
        ON artifacts(campaign_id, unit_id, kind, quarantined)
    """,
    """
    CREATE TABLE IF NOT EXISTS lease_heartbeats (
        lease_id               TEXT NOT NULL,
        campaign_id            TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        host_alias             TEXT NOT NULL,
        coordination_epoch     TEXT NOT NULL,
        fence_token            INTEGER NOT NULL CHECK (fence_token > 0),
        allowed_phy_ids_json   TEXT NOT NULL,
        state                  TEXT NOT NULL CHECK (state IN (
                                   'ACTIVE', 'RENEWAL_DEGRADED', 'PREEMPTED_EXPIRED', 'RELEASED', 'RELEASE_UNKNOWN'
                               )),
        heartbeat_ttl_s        REAL NOT NULL CHECK (heartbeat_ttl_s > 0.0),
        heartbeat_interval_s   REAL NOT NULL CHECK (heartbeat_interval_s > 0.0),
        acquired_at_utc        TEXT NOT NULL,
        last_heartbeat_at_utc  TEXT NOT NULL,
        expires_at_utc         TEXT NOT NULL,
        released_at_utc        TEXT,
        consecutive_failures   INTEGER NOT NULL DEFAULT 0 CHECK (consecutive_failures >= 0),
        last_error             TEXT,
        PRIMARY KEY (campaign_id, lease_id)
    )
    """,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _fsync_disabled() -> bool:
    return os.environ.get("MINDIE_DISABLE_FSYNC", "").strip() == "1"


def _normalize_value(value: Any, *, strip_volatile: bool) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float forbidden in canonical workflow params: {value!r}")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in sorted(value, key=str):
            k_str = str(key)
            if strip_volatile and k_str in _VOLATILE_PARAM_KEYS:
                continue
            out[k_str] = _normalize_value(value[key], strip_volatile=strip_volatile)
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item, strip_volatile=strip_volatile) for item in value]
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def compute_idempotency_key(
    workflow_type: WorkflowType | str,
    schema_version: str,
    stage_id: str,
    env_fingerprint_id: str,
    unit_params: Mapping[str, Any],
    upstream_digests: Sequence[Mapping[str, Any] | ArtifactRecord | tuple[str, str]] = (),
) -> str:
    """Compute a deterministic 64-hex SHA-256 idempotency key excluding volatile runtime jitter."""
    wf_val = WorkflowType(workflow_type).value
    normalized_upstream: list[dict[str, str]] = []
    for item in upstream_digests:
        if isinstance(item, ArtifactRecord):
            if item.sha256:
                normalized_upstream.append({"kind": item.kind, "sha256": item.sha256})
        elif isinstance(item, tuple) and len(item) == 2:
            normalized_upstream.append({"kind": str(item[0]), "sha256": str(item[1])})
        elif isinstance(item, Mapping):
            kind = str(item.get("kind", "artifact"))
            digest = item.get("sha256")
            if digest is not None:
                normalized_upstream.append({"kind": kind, "sha256": str(digest)})
        else:
            raise ValueError(f"Unsupported upstream digest entry: {item!r}")

    normalized_upstream.sort(key=lambda entry: (entry["kind"], entry["sha256"]))
    payload = {
        "idempotency_schema": "mindie-unit-fp/1",
        "workflow_type": wf_val,
        "workflow_schema_version": str(schema_version),
        "stage_id": str(stage_id),
        "env_fingerprint_id": str(env_fingerprint_id),
        "unit_params": _normalize_value(unit_params, strip_volatile=True),
        "upstream_digests": normalized_upstream,
    }
    return canonical_sha256(payload)


def resolve_campaigns_root(state_dir: Path | str | None = None) -> Path:
    """Return campaigns root directory without creating files on disk."""
    from mindie_agent.integrations.context import guard_resource_write

    root = Path(state_dir) if state_dir is not None else resolve_data_home() / "campaigns"
    guard_resource_write(root)
    return root


def _controller_signature_json() -> str:
    pid = os.getpid()
    sig = process_start_signature(pid)
    if sig is None:
        return canonical_bytes({"pid": pid, "start_token": "", "platform": ""}).decode("ascii")
    return canonical_bytes(
        {"pid": sig.pid, "start_token": sig.start_token, "platform": sig.platform.value}
    ).decode("ascii")


def _parse_start_signature(raw: str | None) -> ProcessStartSignature | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        _LOGGER.warning("Malformed process start signature JSON: %s", exc)
        return None
    if not isinstance(parsed, dict):
        return None
    pid = parsed.get("pid")
    token = parsed.get("start_token")
    plat = parsed.get("platform")
    if not isinstance(pid, int) or not isinstance(token, str) or not token or not isinstance(plat, str):
        return None
    try:
        kind = PlatformKind(plat)
    except ValueError as exc:
        record_degraded("start_signature_platform_invalid", type(exc).__name__)
        return None
    return ProcessStartSignature(pid=pid, start_token=token, platform=kind)


def _seal_receipt_record(body: dict[str, Any]) -> bytes:
    clean = {k: v for k, v in body.items() if k != "sha256"}
    digest = canonical_sha256(clean)
    sealed = {**clean, "sha256": digest}
    return canonical_bytes(sealed) + b"\n"


def _verify_receipt_line(raw_line: bytes) -> dict[str, Any] | None:
    if not raw_line.endswith(b"\n"):
        return None
    try:
        obj = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _LOGGER.warning("Detected torn or corrupt receipts.jsonl entry: %s", exc)
        return None
    if not isinstance(obj, dict):
        return None
    recorded = obj.get("sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        return None
    body = {k: v for k, v in obj.items() if k != "sha256"}
    try:
        expected = canonical_sha256(body)
    except ValueError as exc:
        _LOGGER.warning("Detected invalid canonical receipt: %s", exc)
        return None
    if recorded != expected:
        return None
    return obj


def recover_receipts_journal(campaign_dir: Path | str) -> tuple[int, Path | None]:
    """Verify receipts.jsonl line-by-line; quarantine any torn/corrupt tail into quarantine/.

    Returns ``(next_seq, quarantined_path_or_none)``.
    """
    cdir = Path(campaign_dir)
    receipts_path = cdir / "receipts.jsonl"
    if not receipts_path.exists():
        return 1, None

    last_seq = 0
    valid_end = 0
    with receipts_path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        # Older journals have no per-record size cap. The locked file size bounds the scan.
        for record in iter_binary_jsonl_records(
            source, max_bytes=size, max_row_bytes=max(1, size), require_newline=False,
        ):
            if record.offset != valid_end:
                break  # A skipped blank or torn record starts the quarantine.
            parsed = _verify_receipt_line(record.raw)
            if parsed is None:
                break
            valid_end += len(record.raw)
            seq = parsed.get("seq")
            if isinstance(seq, int):
                last_seq = max(last_seq, seq)

        if valid_end == size:
            return last_seq + 1, None

        ts = f"{int(time.time())}_{time.time_ns() % 1_000_000_000:09d}"
        quarantine_path = cdir / "quarantine" / f"receipts_torn_{ts}.txt"
        source.seek(valid_end)
        staged_atomic_publish(quarantine_path, source, expected_size=size - valid_end)

    def write_valid_prefix(output: BinaryIO) -> None:
        with receipts_path.open("rb") as source:
            remaining = valid_end
            while remaining and (chunk := source.read(min(remaining, 1024 * 1024))):
                output.write(chunk)
                remaining -= len(chunk)

    staged_atomic_publish(receipts_path, write_valid_prefix, expected_size=valid_end)
    return last_seq + 1, quarantine_path


def _append_receipt(
    campaign_dir: Path,
    seq: int,
    *,
    campaign_id: str,
    event: str,
    stage_id: str | None = None,
    unit_id: str | None = None,
    attempt_id: str | None = None,
    from_state: str | None = None,
    to_state: str | None = None,
    idempotency_key: str | None = None,
    submission_state: str | None = None,
    effect_state: str | None = None,
    remote_job_id: str | None = None,
    lease_id: str | None = None,
    fence_token: int | None = None,
    artifact_ids: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
) -> int:
    receipts_path = campaign_dir / "receipts.jsonl"
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {
        "schema": "mindie-campaign-receipt/1",
        "seq": seq,
        "ts_utc": _utc_now_iso(),
        "campaign_id": campaign_id,
        "event": event,
        "stage_id": stage_id,
        "unit_id": unit_id,
        "attempt_id": attempt_id,
        "from_state": from_state,
        "to_state": to_state,
        "idempotency_key": idempotency_key,
        "submission_state": submission_state,
        "effect_state": effect_state,
        "remote_job_id": remote_job_id,
        "lease_id": lease_id,
        "fence_token": fence_token,
        "artifact_ids": list(artifact_ids),
        "details": _normalize_value(details, strip_volatile=False) if details else {},
    }
    encoded = _seal_receipt_record(body)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(str(receipts_path), flags, 0o600)
    try:
        start_size = os.fstat(fd).st_size
        complete = False
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(encoded):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write appending receipts.jsonl")
                written += n
            if not _fsync_disabled():
                os.fsync(fd)
            complete = True
        finally:
            if not complete:
                os.ftruncate(fd, start_size)
    finally:
        os.close(fd)
    return seq + 1


def _append_receipt_honest(
    campaign_dir: Path,
    seq: int,
    **kwargs: Any,
) -> tuple[int, str | None]:
    """Append receipt after SQLite commit; surface OSError as a Principle 14 warning."""
    try:
        return _append_receipt(campaign_dir, seq, **kwargs), None
    except TimeoutError:
        raise
    except OSError as exc:
        event = str(kwargs.get("event") or "receipt")
        warn = f"receipts.jsonl append failed ({event}): {type(exc).__name__}: {exc}"
        _LOGGER.warning("%s", warn)
        return seq, warn


def cancel_request_path(campaign_dir: Path | str) -> Path:
    """Return the canonical cooperative cancellation signal file path for a campaign."""
    return Path(campaign_dir) / CANCEL_REQUEST_FILENAME


def _cancel_request_path(campaign_dir: Path | str) -> Path:
    return cancel_request_path(campaign_dir)


def _read_cancel_request(campaign_dir: Path) -> dict[str, Any] | None:
    path = _cancel_request_path(campaign_dir)
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {"reason": "aborted_by_user"}
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        record_degraded("cancel_request_read_failed", type(exc).__name__)
        return {"reason": "aborted_by_user"}


def _clear_cancel_request(campaign_dir: Path) -> None:
    path = _cancel_request_path(campaign_dir)
    try:
        path.unlink(missing_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("cancel_request_unlink_failed", f"errno={exc.errno}")


class _KernelCancellationToken:
    """Thread-safe CancellationToken adapter bridging CampaignKernel signal, cancel_event, and cancel flag."""

    __slots__ = ("_cancel_file", "_external", "_internal", "_reason")

    def __init__(
        self,
        internal: threading.Event,
        external: threading.Event | None,
        *,
        cancel_file: Path | None = None,
    ) -> None:
        self._internal = internal
        self._external = external
        self._cancel_file = cancel_file
        self._reason: str | None = None

    def _has_cancel_file(self) -> bool:
        if self._cancel_file is None:
            return False
        return self._cancel_file.is_file()

    @property
    def is_cancelled(self) -> bool:
        return (
            self._internal.is_set()
            or (self._external is not None and self._external.is_set())
            or self._has_cancel_file()
        )

    @property
    def reason(self) -> str | None:
        if self._reason is not None:
            return self._reason
        if self._cancel_file is not None and self._has_cancel_file():
            req = _read_cancel_request(self._cancel_file.parent)
            if req and req.get("reason"):
                return str(req["reason"])
            return "aborted_by_user"
        if self.is_cancelled:
            return "cancelled"
        return None

    def cancel(self, reason: str = "cancelled") -> None:
        if self._reason is None:
            self._reason = reason
        self._internal.set()


def _spec_identity_digest(spec_obj: Mapping[str, Any]) -> str:
    """Compute canonical identity digest of a campaign's workflow type, schema, env, and unit graph."""
    identity_payload = {
        "schema_version": str(spec_obj.get("schema_version") or ""),
        "workflow_type": str(spec_obj.get("workflow_type") or ""),
        "env_fingerprint_id": str(spec_obj.get("env_fingerprint_id") or ""),
        "units": _normalize_value(spec_obj.get("units") or (), strip_volatile=True),
    }
    return canonical_sha256(identity_payload)


def bind_sim_reproduction(
    receipt: Mapping[str, Any], field: str, config_path: Path, *, weight_format: str | None = None,
    kv_cache_dtype: str | None = None,
) -> dict[str, Any]:
    command = receipt.get(field)
    if not command:
        return dict(receipt)
    argv = shlex.split(command)
    argv[argv.index("--model") + 1] = str(config_path)
    for flag, value in (("--quant", weight_format), ("--kv-cache-dtype", kv_cache_dtype)):
        if value is not None and flag not in argv:
            argv.extend((flag, value))
    return {**receipt, field: shlex.join(argv)}


def _extract_generation_from_path(art_path: Path, campaign_dir: Path) -> int | None:
    """Extract gen_<N> slot number if art_path resides under <campaign_dir>/artifacts/generations/gen_<N>."""
    gen_root = (campaign_dir / "artifacts" / "generations").resolve()
    try:
        rel = art_path.resolve().relative_to(gen_root)
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        record_degraded("artifact_generation_path_invalid", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None
    if not rel.parts:
        return None
    first = rel.parts[0]
    if first.startswith("gen_") and first[4:].isdigit():
        return int(first[4:])
    return None


def _parse_gen_number(path: Path) -> int | None:
    if not path.is_dir() or not path.name.startswith("gen_"):
        return None
    suffix = path.name[4:]
    if not suffix.isdigit():
        return None
    return int(suffix)


def enforce_generation_retention(
    campaign_dir: Path | str,
    *,
    keep: int = 2,
    pinned_generations: Collection[int] = (),
) -> tuple[Path, ...]:
    """Retain at most `keep` (default 2: Active + Rollback) generations plus pinned live slots."""
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    cdir = Path(campaign_dir)
    gen_root = cdir / "artifacts" / "generations"
    if not gen_root.exists():
        return ()

    gens: list[tuple[int, Path]] = []
    for entry in gen_root.iterdir():
        num = _parse_gen_number(entry)
        if num is not None:
            gens.append((num, entry))
    gens.sort(key=lambda item: item[0])

    if len(gens) <= keep:
        sweep_trash(cdir / ".trash")
        return tuple(path for _, path in gens)

    pinned_set = {int(g) for g in pinned_generations}
    to_retire = gens[:-keep]
    kept = [path for _, path in gens[-keep:]]
    trash_dir = cdir / ".trash"
    for num, slot in to_retire:
        if num in pinned_set or is_generation_in_use(slot):
            kept.insert(0, slot)
            continue
        retire_to_trash(slot, trash_dir)
    sweep_trash(trash_dir)
    kept.sort(key=lambda p: _parse_gen_number(p) or 0)
    return tuple(kept)


def _quarantine_file(src: Path, quarantine_dir: Path, *, prefix: str) -> Path | None:
    if not src.exists():
        return None
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    ts = f"{int(time.time())}_{time.time_ns() % 1_000_000:06d}"
    dest = quarantine_dir / f"{prefix}_{ts}_{src.name}"
    try:
        os.replace(str(src), str(dest))
    except TimeoutError:
        raise
    except OSError:
        shutil.move(str(src), str(dest))
    return dest


def _quarantine_unit_tmp_files(campaign_dir: Path, unit_id: str, stage_id: str) -> list[Path]:
    quarantined: list[Path] = []
    qdir = campaign_dir / "quarantine"
    candidate_dirs: list[Path] = [campaign_dir / "artifacts" / "units" / unit_id]
    gen_root = campaign_dir / "artifacts" / "generations"
    if gen_root.exists():
        for gen_dir in sorted(gen_root.iterdir()):
            if gen_dir.is_dir():
                candidate_dirs.append(gen_dir / stage_id / unit_id)

    for folder in candidate_dirs:
        if not folder.is_dir():
            continue
        for item in sorted(folder.rglob("*.tmp")):
            if item.is_file():
                moved = _quarantine_file(item, qdir, prefix=unit_id)
                if moved is not None:
                    quarantined.append(moved)
    return quarantined


class CampaignLedgerSchemaError(CampaignError, ValueError):
    """A campaign ledger created by an incompatible schema version."""


def _require_ledger_schema(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != CAMPAIGN_SCHEMA_VERSION:
        raise CampaignLedgerSchemaError(
            f"Ledger version {version} is unsupported. Expected {CAMPAIGN_SCHEMA_VERSION}.",
            error_code="CAMPAIGN_LEDGER_SCHEMA_UNSUPPORTED",
            remediation="Start a new campaign.",
            exit_code=ExitCode.USAGE_ERROR,
        )


def _init_schema(conn: sqlite3.Connection) -> None:
    with transaction(conn, mode="IMMEDIATE"):
        for stmt in _DDL_STATEMENTS:
            conn.execute(stmt)
        conn.execute(f"PRAGMA user_version = {CAMPAIGN_SCHEMA_VERSION};")


@contextlib.contextmanager
def _campaign_lock(campaign_dir: Path, *, lock_wait_s: float = 0.0) -> Iterator[FileLock]:
    lock_path = campaign_dir / "campaign.lock"
    lock = FileLock(lock_path, shared=False, deadline=Deadline.from_timeout(max(0.0, lock_wait_s)))
    try:
        with lock:
            yield lock
    except LockContentionError as exc:
        raise CampaignLockedError(exc.lock_path, str(exc), holder_pid=exc.holder_pid) from exc


def _row_to_artifact(row: sqlite3.Row) -> ArtifactRecord:
    return ArtifactRecord(
        artifact_id=str(row["artifact_id"]),
        name=str(row["name"]),
        path=str(row["path"]),
        kind=str(row["kind"]),
        schema_version=str(row["schema_version"]),
        location_type="remote_ref" if row["location_type"] == "remote_ref" else "local",
        host_alias=str(row["host_alias"]) if row["host_alias"] is not None else None,
        sha256=str(row["sha256"]) if row["sha256"] is not None else None,
        size_bytes=int(row["size_bytes"]),
        generation=int(row["generation"]),
        quarantined=bool(row["quarantined"]),
        qualified=bool(row["qualified"]),
        unit_id=str(row["unit_id"]) if row["unit_id"] is not None else None,
        attempt_id=str(row["attempt_id"]) if row["attempt_id"] is not None else None,
        created_at_utc=str(row["created_at_utc"]),
    )


def _compute_counts(conn: sqlite3.Connection, campaign_id: str) -> dict[str, int]:
    rows = conn.execute(
        "SELECT state, COUNT(*) AS cnt FROM work_units WHERE campaign_id = ? GROUP BY state",
        (campaign_id,),
    ).fetchall()
    counts = {
        "total": 0,
        "pending": 0,
        "running": 0,
        "succeeded": 0,
        "skipped": 0,
        "failed_retryable": 0,
        "failed_terminal": 0,
        "unknown_external": 0,
    }
    key_map = {
        UnitState.PENDING.value: "pending",
        UnitState.RUNNING.value: "running",
        UnitState.SUCCEEDED.value: "succeeded",
        UnitState.SKIPPED.value: "skipped",
        UnitState.FAILED_RETRYABLE.value: "failed_retryable",
        UnitState.FAILED_TERMINAL.value: "failed_terminal",
        UnitState.UNKNOWN_EXTERNAL.value: "unknown_external",
    }
    for row in rows:
        cnt = int(row["cnt"])
        counts["total"] += cnt
        mapped = key_map.get(str(row["state"]))
        if mapped is not None:
            counts[mapped] = cnt
    return counts


def _derive_campaign_state(
    counts: Mapping[str, int],
    *,
    interrupted: bool = False,
) -> CampaignState:
    if interrupted:
        return CampaignState.PARTIAL
    if counts.get("unknown_external", 0) > 0:
        return CampaignState.NEEDS_RECONCILE
    if (
        counts.get("pending", 0) > 0
        or counts.get("running", 0) > 0
        or counts.get("failed_retryable", 0) > 0
    ):
        return CampaignState.PARTIAL
    if counts.get("failed_terminal", 0) > 0:
        return CampaignState.FAILED
    return CampaignState.SUCCEEDED


def _exit_code_for_state(state: CampaignState, last_error_code: str | None) -> ExitCode:
    if state is CampaignState.SUCCEEDED:
        return ExitCode.OK
    if state is CampaignState.NEEDS_RECONCILE:
        return ExitCode.UNCERTAIN
    if state is CampaignState.ABORTED:
        return ExitCode.CANCELLED
    if state is CampaignState.FAILED:
        return ExitCode.DOMAIN_GATE_4
    if state is CampaignState.PARTIAL:
        if last_error_code in ("INTERRUPTED", "CANCELLED"):
            return ExitCode.CANCELLED
        return ExitCode.DOMAIN_GATE_3
    return ExitCode.OK


def _state_dir_flag(campaign_dir: Path) -> str:
    root = campaign_dir.parent.resolve()
    if root == (resolve_data_home() / "campaigns").resolve():
        return ""
    return f" --state-dir {shlex.quote(str(root))}"


def _load_campaign_summary_from_conn(
    conn: sqlite3.Connection,
    campaign_dir: Path,
    *,
    receipt_warning: str | None = None,
    receipt_unconfirmed: bool = False,
    override_exit_code: ExitCode | None = None,
) -> CampaignSummary | None:
    camp_row = conn.execute("SELECT * FROM campaigns LIMIT 1").fetchone()
    if camp_row is None:
        return None
    campaign_id = str(camp_row["campaign_id"])
    wf_type = WorkflowType(str(camp_row["workflow_type"]))
    state = CampaignState(str(camp_row["state"]))
    counts = _compute_counts(conn, campaign_id)
    art_rows = conn.execute(
        "SELECT * FROM artifacts WHERE campaign_id = ? AND quarantined = 0 ORDER BY created_at_utc, artifact_id",
        (campaign_id,),
    ).fetchall()
    artifacts = tuple(_row_to_artifact(r) for r in art_rows)
    unk_rows = conn.execute(
        "SELECT unit_id FROM work_units WHERE campaign_id = ? AND state = 'UNKNOWN_EXTERNAL' ORDER BY unit_order, unit_id",
        (campaign_id,),
    ).fetchall()
    unknown_ids = tuple(str(r["unit_id"]) for r in unk_rows)
    state_dir_flag = _state_dir_flag(campaign_dir)
    reconcile_cmds = tuple(
        f"mindie-agent workflow reconcile {campaign_id}{state_dir_flag} --unit {uid} --resolved <succeeded|retryable|terminal> --evidence <text>"
        for uid in unknown_ids
    )
    summary_file = campaign_dir / "artifacts" / "summaries" / "final_summary.json"
    last_err_code = camp_row["last_error_code"]
    verdict = DomainVerdict(camp_row["domain_verdict"]) if camp_row["domain_verdict"] else None
    domain_exit = ExitCode(camp_row["domain_exit_code"]) if verdict else None
    failure = conn.execute(
        """
        SELECT stage_id, unit_id, last_error_code, last_error_message FROM work_units
        WHERE campaign_id = ? AND state IN ('FAILED_TERMINAL', 'FAILED_RETRYABLE')
        ORDER BY state = 'FAILED_TERMINAL' DESC, unit_order LIMIT 1
        """,
        (campaign_id,),
    ).fetchone()
    lease = conn.execute(
        "SELECT state, expires_at_utc FROM lease_heartbeats WHERE campaign_id = ? ORDER BY acquired_at_utc DESC LIMIT 1",
        (campaign_id,),
    ).fetchone()
    lease_status = None
    if lease:
        if lease["state"] == "RELEASED":
            lease_status = "released"
        elif lease["expires_at_utc"] <= _utc_now_iso() or lease["state"] == "PREEMPTED_EXPIRED":
            lease_status = "expired"
        elif lease["state"] in {"ACTIVE", "RENEWAL_DEGRADED"}:
            lease_status = "active"
    if state is CampaignState.RUNNING and camp_row["active_controller_host"] == stdlib_platform.node():
        pid = camp_row["active_controller_pid"]
        if pid and not pid_is_alive(pid, expected_signature=_parse_start_signature(camp_row["active_controller_sig"])):
            state, lease_status = CampaignState.PARTIAL, "expired"
    evidence_count = None
    if wf_type is WorkflowType.PROFILE_CAPTURE:
        row = conn.execute(
            "SELECT result_summary_json FROM work_units WHERE campaign_id = ? AND stage_id = 'S4_ANALYZE_AND_SUMMARIZE'",
            (campaign_id,),
        ).fetchone()
        evidence_count = json.loads(row[0]).get("analyzed_ok_cells", 0) if row and row[0] else 0
    last_err_msg = str(camp_row["last_error_message"]) if camp_row["last_error_message"] is not None else ""
    exit_code = (
        override_exit_code
        if override_exit_code is not None
        else domain_exit
        if domain_exit is not None and state not in {CampaignState.ABORTED, CampaignState.NEEDS_RECONCILE}
        and last_err_code != "INTERRUPTED"
        else _exit_code_for_state(state, last_err_code)
    )
    return CampaignSummary(
        campaign_id=campaign_id,
        workflow_type=wf_type,
        state=state,
        exit_code=exit_code,
        counts=counts,
        artifacts=artifacts,
        summary_path=str(summary_file) if summary_file.exists() else None,
        state_dir=str(campaign_dir),
        receipt_warning=receipt_warning,
        receipt_unconfirmed=receipt_unconfirmed,
        error_code=last_err_code or (failure["last_error_code"] if failure else None),
        domain_verdict=verdict,
        domain_exit_code=domain_exit,
        domain_artifact_sha256=camp_row["domain_artifact_sha256"],
        error_stage=failure["stage_id"] if failure else None,
        error_unit=failure["unit_id"] if failure else None,
        evidence_count=evidence_count,
        lease_status=lease_status,
        message=last_err_msg or (failure["last_error_message"] or "" if failure else ""),
        unknown_unit_ids=unknown_ids,
        resume_command=f"mindie-agent workflow resume {campaign_id}{state_dir_flag}",
        reconcile_commands=reconcile_cmds,
    )


def _sealed_resume_metadata(campaign: Mapping[str, Any], *required: str) -> Mapping[str, Any]:
    campaign_id = campaign["campaign_id"]
    raw_spec = campaign["spec_canonical_json"]
    if hashlib.sha256(raw_spec.encode("utf-8")).hexdigest() != campaign["spec_sha256"]:
        raise CampaignSpecMismatchError(
            campaign_id, "persisted specification seal does not match", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )
    try:
        spec = json.loads(raw_spec)
    except ValueError as exc:
        raise CampaignSpecMismatchError(
            campaign_id, "persisted specification is malformed", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        ) from exc
    metadata = spec.get("metadata") if isinstance(spec, Mapping) else None
    missing = set(required) - (metadata.keys() if isinstance(metadata, Mapping) else set())
    if missing:
        raise CampaignSpecMismatchError(
            campaign_id, f"missing resolved parameters: {', '.join(sorted(missing))}",
            error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )
    return metadata


def _write_checkpoint_mirror(
    conn: sqlite3.Connection,
    campaign_dir: Path,
    campaign_id: str,
) -> str | None:
    """Atomically write checkpoint.json mirror; return Receipt Honesty warning string on OSError."""
    camp_row = conn.execute("SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,)).fetchone()
    if camp_row is None:
        return None
    counts = _compute_counts(conn, campaign_id)
    lease_rows = conn.execute(
        """
        SELECT DISTINCT lease_id, remote_host, fence_token FROM attempts
        WHERE campaign_id = ? AND lease_id IS NOT NULL AND fence_token IS NOT NULL
        ORDER BY lease_id, remote_host, fence_token
        """,
        (campaign_id,),
    ).fetchall()
    checkpoint_obj = {
        "schema": "mindie-campaign-checkpoint/1",
        "campaign_id": campaign_id,
        "workflow_type": str(camp_row["workflow_type"]),
        "state": str(camp_row["state"]),
        "spec_sha256": str(camp_row["spec_sha256"]),
        "updated_at_utc": str(camp_row["updated_at_utc"]),
        "counts": counts,
        "dispatch_evidence": [
            {
                "lease_id": str(r["lease_id"]),
                "host_alias": r["remote_host"],
                "fence_token": int(r["fence_token"]),
            }
            for r in lease_rows
        ],
        "db_path": "campaign.sqlite3",
        "receipts_path": "receipts.jsonl",
    }
    try:
        atomic_write_text(
            campaign_dir / "checkpoint.json",
            json.dumps(checkpoint_obj, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        return f"checkpoint.json mirror write failed: {type(exc).__name__}: {exc}"
    return None


def _write_final_summary(
    summary: CampaignSummary,
    campaign_dir: Path,
    *,
    extra_out_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Atomically persist final_summary.json (< 64 KiB); return (summary_path, warning_or_none)."""
    summary_path = campaign_dir / "artifacts" / "summaries" / "final_summary.json"
    payload = summary.to_dict()
    payload["summary_path"] = str(summary_path)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if len(encoded.encode("utf-8")) >= SUMMARY_MAX_BYTES:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
    try:
        atomic_write_text(summary_path, encoded, mode=0o600)
        if extra_out_path is not None:
            extra_target = Path(extra_out_path)
            if extra_target.is_dir() or extra_target.suffix.lower() != ".json":
                extra_target = extra_target / "summary.json"
            atomic_write_text(extra_target, encoded, mode=0o600)
    except TimeoutError:
        raise
    except OSError as exc:
        return None, f"final_summary.json write failed: {type(exc).__name__}: {exc}"
    return str(summary_path), None


def _merge_warnings(*warnings: str | None) -> str | None:
    seen: set[str] = set()
    parts: list[str] = []
    for raw in warnings:
        if not raw:
            continue
        if raw in seen:
            continue
        seen.add(raw)
        parts.append(raw)
    if not parts:
        return None
    joined = "; ".join(parts)
    return joined[:1024] if len(joined) > 1024 else joined


def _infer_workflow_type_from_sidecars(campaign_dir: Path) -> WorkflowType | None:
    """Read-only best-effort workflow_type lookup from checkpoint.json or spec.canonical.json."""
    for fname in ("checkpoint.json", "spec.canonical.json"):
        cand = campaign_dir / fname
        if not cand.is_file():
            continue
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Cannot read %s for corrupt campaign %s: %s", fname, campaign_dir.name, exc)
            continue
        if isinstance(doc, Mapping):
            raw_wf = doc.get("workflow_type")
            if isinstance(raw_wf, str):
                try:
                    return WorkflowType(raw_wf)
                except ValueError as exc:
                    record_degraded("workflow_type_invalid", type(exc).__name__)
                    continue
    return None


def _build_corrupt_campaign_summary(
    campaign_dir: Path,
    exc: BaseException,
) -> tuple[CampaignSummary, WorkflowType | None]:
    inferred_wf = _infer_workflow_type_from_sidecars(campaign_dir)
    wf = inferred_wf if inferred_wf is not None else WorkflowType.PROFILE_CAPTURE
    return (
        CampaignSummary(
            campaign_id=campaign_dir.name,
            workflow_type=wf,
            state=CampaignState.FAILED,
            exit_code=ExitCode.RUNTIME_ERROR,
            counts={"total": 0, "corrupt": 1},
            state_dir=str(campaign_dir),
            error_code="LEDGER_CORRUPT",
            message=f"Corrupt campaign SQLite ledger: {type(exc).__name__}: {exc}",
            resume_command="",
            corrupt=True,
        ),
        inferred_wf,
    )


def status_campaign(campaign_dir: Path | str) -> CampaignSummary | None:
    """Strictly read-only campaign status snapshot (0 disk writes)."""
    cdir = Path(campaign_dir)
    db_path = cdir / "campaign.sqlite3"
    conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True, sealed_snapshot=not Path(f'{db_path}-wal').exists() and not Path(f'{db_path}-shm').exists()))
    if conn is None:
        return None
    try:
        conn.row_factory = sqlite3.Row
        _require_ledger_schema(conn)
        return _load_campaign_summary_from_conn(conn, cdir)
    finally:
        conn.close()


def list_campaigns(
    state_dir: Path | str | None = None,
    *,
    workflow_type: WorkflowType | str | None = None,
    state: CampaignState | str | None = None,
) -> tuple[CampaignSummary, ...]:
    """Strictly read-only listing of campaigns under state_dir (0 disk writes; isolates corrupt ledgers)."""
    root = resolve_campaigns_root(state_dir)
    if not root.is_dir():
        return ()
    wf_filter = WorkflowType(workflow_type) if workflow_type is not None else None
    state_filter = CampaignState(state) if state is not None else None
    results: list[CampaignSummary] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        if not (entry / "campaign.sqlite3").is_file():
            continue
        inferred_wf: WorkflowType | None = None
        is_corrupt = False
        try:
            summary = status_campaign(entry)
        except TimeoutError:
            raise
        except (sqlite3.Error, OSError, ValueError) as exc:
            _LOGGER.warning("Corrupt campaign ledger detected at %s: %s", entry, exc)
            summary, inferred_wf = _build_corrupt_campaign_summary(entry, exc)
            is_corrupt = True
        if summary is None:
            continue
        if wf_filter is not None:
            if is_corrupt and inferred_wf is None:
                continue
            if summary.workflow_type is not wf_filter:
                continue
        if state_filter is not None and summary.state is not state_filter:
            continue
        results.append(summary)
    return tuple(results)


def inspect_campaign(
    campaign_dir: Path | str,
    *,
    unit_id: str | None = None,
    include_attempts: bool = True,
) -> dict[str, Any] | None:
    """Strictly read-only deep inspection of campaign, stages, units, attempts, and artifacts."""
    cdir = Path(campaign_dir)
    db_path = cdir / "campaign.sqlite3"
    conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True, sealed_snapshot=not Path(f'{db_path}-wal').exists() and not Path(f'{db_path}-shm').exists()))
    if conn is None:
        return None
    try:
        conn.row_factory = sqlite3.Row
        _require_ledger_schema(conn)
        camp_row = conn.execute("SELECT * FROM campaigns LIMIT 1").fetchone()
        if camp_row is None:
            return None
        campaign_id = str(camp_row["campaign_id"])
        stages = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM stages WHERE campaign_id = ? ORDER BY stage_order, stage_id",
                (campaign_id,),
            ).fetchall()
        ]
        if unit_id is not None:
            unit_rows = conn.execute(
                "SELECT * FROM work_units WHERE campaign_id = ? AND unit_id = ?",
                (campaign_id, unit_id),
            ).fetchall()
        else:
            unit_rows = conn.execute(
                "SELECT * FROM work_units WHERE campaign_id = ? ORDER BY unit_order, unit_id",
                (campaign_id,),
            ).fetchall()

        units: list[dict[str, Any]] = []
        for urow in unit_rows:
            uid = str(urow["unit_id"])
            item = dict(urow)
            if include_attempts:
                item["attempts"] = [
                    dict(ar)
                    for ar in conn.execute(
                        "SELECT * FROM attempts WHERE campaign_id = ? AND unit_id = ? ORDER BY attempt_no",
                        (campaign_id, uid),
                    ).fetchall()
                ]
            item["artifacts"] = [
                _row_to_artifact(ar).to_dict()
                for ar in conn.execute(
                    "SELECT * FROM artifacts WHERE campaign_id = ? AND unit_id = ? ORDER BY created_at_utc, artifact_id",
                    (campaign_id, uid),
                ).fetchall()
            ]
            units.append(item)

        summary = _load_campaign_summary_from_conn(conn, cdir)
        assert summary is not None
        return {
            "campaign": {
                **dict(camp_row),
                "state": summary.state.value,
                "domain_verdict": summary.domain_verdict,
                "domain_exit_code": summary.domain_exit_code,
                "error_code": summary.error_code,
                "exit_code": summary.exit_code,
                "lease_status": summary.lease_status,
            },
            "counts": _compute_counts(conn, campaign_id),
            "stages": stages,
            "units": units,
            "leases": [],
        }
    finally:
        conn.close()


def _seal_artifact_record(
    artifact: ArtifactRecord,
    *,
    unit_id: str,
    attempt_id: str | None,
    generation: int,
) -> ArtifactRecord:
    sha = artifact.sha256
    size = artifact.size_bytes
    if artifact.location_type == "local":
        art_path = Path(artifact.path)
        if not art_path.is_file():
            raise FileNotFoundError(f"Local artifact does not exist: {art_path}")
        computed_sha, computed_size = sha256_file_with_size(art_path)
        if sha is not None and sha != computed_sha:
            raise ValueError(
                f"Artifact SHA-256 mismatch for {art_path}: declared={sha} actual={computed_sha}"
            )
        sha = computed_sha
        size = computed_size
    art_id = artifact.artifact_id or f"art_{unit_id}_{uuid.uuid4().hex[:12]}"
    created = artifact.created_at_utc or _utc_now_iso()
    return ArtifactRecord(
        artifact_id=art_id,
        name=artifact.name,
        path=artifact.path,
        kind=artifact.kind,
        schema_version=artifact.schema_version,
        location_type=artifact.location_type,
        host_alias=artifact.host_alias,
        sha256=sha,
        size_bytes=size,
        generation=generation,
        quarantined=artifact.quarantined,
        qualified=artifact.qualified,
        unit_id=unit_id,
        attempt_id=attempt_id,
        created_at_utc=created,
    )


def _insert_artifacts(
    conn: sqlite3.Connection,
    campaign_id: str,
    artifacts: Sequence[ArtifactRecord],
) -> tuple[str, ...]:
    ids: list[str] = []
    for art in artifacts:
        conn.execute(
            """
            INSERT OR REPLACE INTO artifacts (
                artifact_id, campaign_id, unit_id, attempt_id, name, kind, schema_version,
                location_type, host_alias, path, sha256, size_bytes, generation,
                quarantined, qualified, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                art.artifact_id,
                campaign_id,
                art.unit_id,
                art.attempt_id,
                art.name,
                art.kind,
                art.schema_version,
                art.location_type,
                art.host_alias,
                art.path,
                art.sha256,
                art.size_bytes,
                art.generation,
                1 if art.quarantined else 0,
                1 if art.qualified else 0,
                art.created_at_utc,
            ),
        )
        ids.append(art.artifact_id)
    return tuple(ids)


def reconcile_unit(
    campaign_dir: Path | str,
    unit_id: str,
    resolved_state: UnitState | str,
    evidence: str,
    *,
    artifacts: Sequence[ArtifactRecord] = (),
    error_code: str | None = None,
    lock_wait_s: float = 0.0,
) -> ReconcileResult:
    """Resolve an UNKNOWN_EXTERNAL unit with explicit evidence so --resume can proceed safely."""
    cdir = Path(campaign_dir)
    target_state = UnitState(resolved_state)
    if target_state not in (
        UnitState.SUCCEEDED,
        UnitState.FAILED_RETRYABLE,
        UnitState.FAILED_TERMINAL,
    ):
        raise ValueError(
            "resolved_state must be SUCCEEDED, FAILED_RETRYABLE, or FAILED_TERMINAL"
        )
    if not evidence or not evidence.strip():
        raise ValueError("evidence must be a non-empty explanation of verified external state")

    db_path = cdir / "campaign.sqlite3"
    if not db_path.is_file():
        raise CampaignNotFoundError(cdir.name, cdir)

    with _campaign_lock(cdir, lock_wait_s=lock_wait_s):
        next_seq, _ = recover_receipts_journal(cdir)
        conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=False))
        if conn is None:
            raise CampaignNotFoundError(cdir.name, cdir)
        try:
            conn.row_factory = sqlite3.Row
            _require_ledger_schema(conn)
            camp_row = conn.execute("SELECT * FROM campaigns LIMIT 1").fetchone()
            if camp_row is None:
                raise CampaignNotFoundError(cdir.name, cdir)
            campaign_id = str(camp_row["campaign_id"])
            active_gen = int(camp_row["active_generation"])

            urow = conn.execute(
                "SELECT * FROM work_units WHERE campaign_id = ? AND unit_id = ?",
                (campaign_id, unit_id),
            ).fetchone()
            if urow is None:
                raise ValueError(f"Unknown unit_id {unit_id!r} in campaign {campaign_id!r}")
            prev_state = UnitState(str(urow["state"]))
            if prev_state is not UnitState.UNKNOWN_EXTERNAL:
                raise ValueError(
                    f"Unit {unit_id!r} is in state {prev_state.value}, expected UNKNOWN_EXTERNAL"
                )

            latest_att = conn.execute(
                "SELECT attempt_id FROM attempts WHERE campaign_id = ? AND unit_id = ? ORDER BY attempt_no DESC LIMIT 1",
                (campaign_id, unit_id),
            ).fetchone()
            latest_att_id = str(latest_att["attempt_id"]) if latest_att is not None else None
            sealed_arts = tuple(
                _seal_artifact_record(a, unit_id=unit_id, attempt_id=latest_att_id, generation=active_gen)
                for a in artifacts
            )
            now = _utc_now_iso()
            hint_payload = {
                "reconciled": True,
                "evidence": evidence.strip(),
                "resolved_state": target_state.value,
                "reconciled_at_utc": now,
            }
            if target_state is UnitState.SUCCEEDED:
                att_state = "ADOPTED_SUCCEEDED"
                sub_state = "committed"
                eff_state = "completed"
                err_class = None
            elif target_state is UnitState.FAILED_RETRYABLE:
                att_state = "FAILED_RETRYABLE"
                sub_state = "committed"
                eff_state = "failed"
                err_class = FailureClass.RETRYABLE_TRANSIENT.value
            else:
                att_state = "FAILED_TERMINAL"
                sub_state = "committed"
                eff_state = "failed"
                err_class = FailureClass.TERMINAL_CONFIG.value

            with transaction(conn, mode="IMMEDIATE"):
                art_ids = _insert_artifacts(conn, campaign_id, sealed_arts)
                conn.execute(
                    """
                    UPDATE work_units
                    SET state = ?, last_error_class = ?, last_error_code = ?,
                        last_error_message = ?, reconcile_hint_json = ?, updated_at_utc = ?
                    WHERE campaign_id = ? AND unit_id = ?
                    """,
                    (
                        target_state.value,
                        err_class,
                        error_code,
                        evidence.strip(),
                        canonical_bytes(hint_payload).decode("ascii"),
                        now,
                        campaign_id,
                        unit_id,
                    ),
                )
                if latest_att_id is not None:
                    conn.execute(
                        """
                        UPDATE attempts
                        SET state = ?, submission_state = ?, effect_state = ?,
                            finished_at_utc = COALESCE(finished_at_utc, ?),
                            error_code = ?, error_message = ?
                        WHERE attempt_id = ?
                        """,
                        (att_state, sub_state, eff_state, now, error_code, evidence.strip(), latest_att_id),
                    )
                counts = _compute_counts(conn, campaign_id)
                new_camp_state = _derive_campaign_state(counts)
                conn.execute(
                    "UPDATE campaigns SET state = ?, updated_at_utc = ? WHERE campaign_id = ?",
                    (new_camp_state.value, now, campaign_id),
                )

            next_seq, rec_warn = _append_receipt_honest(
                cdir,
                next_seq,
                campaign_id=campaign_id,
                event="unit_reconciled",
                stage_id=str(urow["stage_id"]),
                unit_id=unit_id,
                attempt_id=latest_att_id,
                from_state=prev_state.value,
                to_state=target_state.value,
                idempotency_key=str(urow["idempotency_key"]),
                submission_state=sub_state,
                effect_state=eff_state,
                artifact_ids=art_ids,
                details={"evidence": evidence.strip()},
            )
            ckpt_warn = _write_checkpoint_mirror(conn, cdir, campaign_id)
            warn = _merge_warnings(rec_warn, ckpt_warn)
            return ReconcileResult(
                campaign_id=campaign_id,
                unit_id=unit_id,
                previous_state=prev_state,
                resolved_state=target_state,
                campaign_state=new_camp_state,
                evidence=evidence.strip(),
                exit_code=ExitCode.OK,
                receipt_warning=warn,
                receipt_unconfirmed=warn is not None,
            )
        finally:
            conn.close()


def _normalize_abort_reason(reason: str | None) -> str:
    text = str(reason).strip() if reason is not None else ""
    return text or "aborted_by_user"


def request_campaign_abort(
    campaign_dir: Path | str,
    *,
    reason: str = "aborted_by_user",
) -> dict[str, Any]:
    """Write a durable cooperative cancellation flag observed by an active controller without locking.

    Never acquires `campaign.lock`, eliminating deadlocks when requesting abort on a running campaign.
    """
    cdir = Path(campaign_dir)
    db_path = cdir / "campaign.sqlite3"
    if not db_path.is_file():
        raise CampaignNotFoundError(cdir.name, cdir)
    norm_reason = _normalize_abort_reason(reason)
    cancel_path = cancel_request_path(cdir)
    payload: dict[str, Any] = {
        "schema": "mindie-campaign-cancel-request/1",
        "campaign_id": cdir.name,
        "reason": norm_reason,
        "requested_at_utc": _utc_now_iso(),
        "requested_by_pid": os.getpid(),
    }
    atomic_write_text(
        cancel_path,
        canonical_bytes(payload).decode("ascii") + "\n",
        mode=0o600,
    )
    return {**payload, "cancel_signal_path": str(cancel_path)}


def _finalize_abort_under_lock(cdir: Path, db_path: Path, *, reason: str) -> CampaignSummary:
    norm_reason = _normalize_abort_reason(reason)
    next_seq, _ = recover_receipts_journal(cdir)
    conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=False))
    if conn is None:
        raise CampaignNotFoundError(cdir.name, cdir)
    try:
        conn.row_factory = sqlite3.Row
        _require_ledger_schema(conn)
        camp_row = conn.execute("SELECT * FROM campaigns LIMIT 1").fetchone()
        if camp_row is None:
            raise CampaignNotFoundError(cdir.name, cdir)
        campaign_id = str(camp_row["campaign_id"])
        prev_state = str(camp_row["state"])
        if prev_state in _TERMINAL_CAMPAIGN_STATES:
            _clear_cancel_request(cdir)
            summary = _load_campaign_summary_from_conn(
                conn,
                cdir,
                override_exit_code=(
                    ExitCode.CANCELLED if prev_state == CampaignState.ABORTED.value else None
                ),
            )
            if summary is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            return summary

        now = _utc_now_iso()
        with transaction(conn, mode="IMMEDIATE"):
            conn.execute(
                """
                UPDATE work_units
                SET state = 'UNKNOWN_EXTERNAL', last_error_class = 'UNKNOWN_EXTERNAL',
                    last_error_code = 'ABORTED', last_error_message = ?, updated_at_utc = ?,
                    reconcile_hint_json = COALESCE(reconcile_hint_json, ?)
                WHERE campaign_id = ? AND state = 'RUNNING' AND unit_id IN (
                    SELECT unit_id FROM attempts
                    WHERE campaign_id = ? AND state = 'RUNNING'
                      AND submission_state IN ('in_flight', 'uncertain')
                )
                """,
                (
                    norm_reason, now, canonical_bytes({"reason": "ambiguous_post_dispatch_abort"}).decode("ascii"),
                    campaign_id, campaign_id,
                ),
            )
            conn.execute(
                """
                UPDATE work_units
                SET state = 'FAILED_RETRYABLE', last_error_class = 'CANCELLED',
                    last_error_code = 'ABORTED', last_error_message = ?, updated_at_utc = ?
                WHERE campaign_id = ? AND state = 'RUNNING'
                """,
                (norm_reason, now, campaign_id),
            )
            conn.execute(
                """
                UPDATE attempts
                SET state = 'UNKNOWN_EXTERNAL', submission_state = 'uncertain', effect_state = 'unknown',
                    finished_at_utc = ?, error_code = 'ABORTED', error_message = ?
                WHERE campaign_id = ? AND state = 'RUNNING'
                  AND submission_state IN ('in_flight', 'uncertain')
                """,
                (now, norm_reason, campaign_id),
            )
            conn.execute(
                """
                UPDATE attempts
                SET state = 'FAILED_RETRYABLE', effect_state = 'failed',
                    finished_at_utc = ?, error_code = 'ABORTED', error_message = ?
                WHERE campaign_id = ? AND state = 'RUNNING'
                """,
                (now, norm_reason, campaign_id),
            )
            conn.execute(
                """
                UPDATE campaigns
                SET state = 'ABORTED', finished_at_utc = ?, updated_at_utc = ?,
                    last_error_code = 'ABORTED', last_error_message = ?
                WHERE campaign_id = ?
                """,
                (now, now, norm_reason, campaign_id),
            )
        _clear_cancel_request(cdir)
        next_seq, rec_warn = _append_receipt_honest(
            cdir,
            next_seq,
            campaign_id=campaign_id,
            event="campaign_aborted",
            from_state=prev_state,
            to_state=CampaignState.ABORTED.value,
            details={"reason": norm_reason},
        )
        ckpt_warn = _write_checkpoint_mirror(conn, cdir, campaign_id)
        warn = _merge_warnings(rec_warn, ckpt_warn)
        summary = _load_campaign_summary_from_conn(
            conn,
            cdir,
            receipt_warning=warn,
            receipt_unconfirmed=warn is not None,
            override_exit_code=ExitCode.CANCELLED,
        )
        if summary is None:
            raise CampaignNotFoundError(campaign_id, cdir)
        return summary
    finally:
        conn.close()


def abort_campaign(
    campaign_dir: Path | str,
    *,
    reason: str = "aborted_by_user",
    lock_wait_s: float = 0.0,
    wait_for_controller_s: float = 0.25,
) -> CampaignSummary:
    """Abort an idle campaign immediately OR signal durable cooperative abort to an active controller."""
    cdir = Path(campaign_dir)
    db_path = cdir / "campaign.sqlite3"
    if not db_path.is_file():
        raise CampaignNotFoundError(cdir.name, cdir)
    norm_reason = _normalize_abort_reason(reason)

    locked_exc: CampaignLockedError | None = None
    try:
        with _campaign_lock(cdir, lock_wait_s=lock_wait_s):
            return _finalize_abort_under_lock(cdir, db_path, reason=norm_reason)
    except CampaignLockedError as exc:
        locked_exc = exc
        request_campaign_abort(cdir, reason=norm_reason)

    # Give an active controller a bounded grace window to observe cancel.request.json and release the lock.
    wait_budget = max(0.0, float(wait_for_controller_s))
    if wait_budget > 0.0:
        deadline = time.monotonic() + wait_budget
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(0.05, remaining))
            try:
                with _campaign_lock(cdir, lock_wait_s=0.0):
                    return _finalize_abort_under_lock(cdir, db_path, reason=norm_reason)
            except CampaignLockedError as exc:
                locked_exc = exc

    # Lock is still held (controller draining or external holder): cancel.request.json is durably recorded;
    # surface LOCK_DEFERRED (exit 11, retryable=True) so callers know to re-check status cleanly.
    raise CampaignLockedError(
        locked_exc.lock_path if locked_exc is not None else (cdir / "campaign.lock"),
        (
            f"Cooperative abort requested ({norm_reason}); active campaign controller still holds lock "
            "and will stop cleanly at its next checkpoint."
        ),
        holder_pid=locked_exc.holder_pid if locked_exc is not None else None,
    )


class CampaignKernel:
    """Unified daemonless resumable campaign scheduler & persistence engine."""

    __slots__ = ("_lock_wait_s", "_state_dir")

    def __init__(
        self,
        state_dir: Path | str | None = None,
        *,
        lock_wait_s: float = 0.0,
    ) -> None:
        self._state_dir = resolve_campaigns_root(state_dir)
        self._lock_wait_s = max(0.0, float(lock_wait_s))

    @property
    def state_dir(self) -> Path:
        return self._state_dir

    def campaign_dir(self, campaign_id: str) -> Path:
        return self._state_dir / campaign_id

    def status(self, campaign_id: str) -> CampaignSummary | None:
        return status_campaign(self.campaign_dir(campaign_id))

    def list(
        self,
        *,
        workflow_type: WorkflowType | str | None = None,
        state: CampaignState | str | None = None,
    ) -> tuple[CampaignSummary, ...]:
        return list_campaigns(self._state_dir, workflow_type=workflow_type, state=state)

    def inspect(
        self,
        campaign_id: str,
        *,
        unit_id: str | None = None,
        include_attempts: bool = True,
    ) -> dict[str, Any] | None:
        return inspect_campaign(
            self.campaign_dir(campaign_id),
            unit_id=unit_id,
            include_attempts=include_attempts,
        )

    def reconcile(
        self,
        campaign_id: str,
        unit_id: str,
        resolved_state: UnitState | str,
        evidence: str,
        *,
        artifacts: Sequence[ArtifactRecord] = (),
        error_code: str | None = None,
    ) -> ReconcileResult:
        return reconcile_unit(
            self.campaign_dir(campaign_id),
            unit_id,
            resolved_state,
            evidence,
            artifacts=artifacts,
            error_code=error_code,
            lock_wait_s=self._lock_wait_s,
        )

    def abort(
        self,
        campaign_id: str,
        *,
        reason: str = "aborted_by_user",
        wait_for_controller_s: float = 2.0,
    ) -> CampaignSummary:
        return abort_campaign(
            self.campaign_dir(campaign_id),
            reason=reason,
            lock_wait_s=self._lock_wait_s,
            wait_for_controller_s=wait_for_controller_s,
        )

    def request_abort(self, campaign_id: str, *, reason: str = "aborted_by_user") -> dict[str, Any]:
        return request_campaign_abort(self.campaign_dir(campaign_id), reason=reason)

    def _resolve_campaign_id(self, spec: CampaignSpec, options: WorkflowRunOptions) -> str:
        if options.campaign_id:
            return options.campaign_id
        if spec.campaign_id:
            return spec.campaign_id
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        short = spec.workflow_type.value.replace("-", "_")
        return f"{short}_{stamp}_{uuid.uuid4().hex[:8]}"

    def _build_spec_obj(self, spec: CampaignSpec) -> dict[str, Any]:
        return {
            "schema_version": spec.schema_version,
            "workflow_type": spec.workflow_type.value,
            "env_fingerprint_id": spec.env_fingerprint_id,
            "metadata": _normalize_value(spec.metadata, strip_volatile=False),
            "units": [
                {
                    "unit_id": u.unit_id,
                    "stage_id": u.stage_id,
                    "unit_order": u.unit_order,
                    "params": _normalize_value(u.params, strip_volatile=True),
                    "upstream_unit_ids": list(u.upstream_unit_ids),
                    "oom_dominance_key": list(u.oom_dominance_key) if u.oom_dominance_key else None,
                }
                for u in spec.units
            ],
        }

    def _validate_existing_campaign_compat(
        self,
        existing_camp: sqlite3.Row,
        spec: CampaignSpec,
        spec_obj: Mapping[str, Any],
    ) -> None:
        cid = str(existing_camp["campaign_id"])
        existing_wf = str(existing_camp["workflow_type"])
        if existing_wf != spec.workflow_type.value:
            raise CampaignSpecMismatchError(
                cid,
                f"existing campaign has workflow_type={existing_wf!r}, incoming is {spec.workflow_type.value!r}",
                error_code="CAMPAIGN_WORKFLOW_MISMATCH",
            )
        existing_schema = str(existing_camp["schema_version"])
        if existing_schema != spec.schema_version:
            raise CampaignSpecMismatchError(
                cid,
                f"existing campaign has schema_version={existing_schema!r}, incoming is {spec.schema_version!r}",
            )
        try:
            existing_spec_obj = json.loads(str(existing_camp["spec_canonical_json"]))
        except ValueError as exc:
            raise CampaignSpecMismatchError(
                cid,
                f"persisted spec_canonical_json is corrupt: {exc}",
            ) from exc
        if not isinstance(existing_spec_obj, Mapping):
            raise CampaignSpecMismatchError(cid, "persisted spec_canonical_json is not a mapping")
        if _spec_identity_digest(existing_spec_obj) != _spec_identity_digest(spec_obj):
            raise CampaignSpecMismatchError(
                cid,
                "incoming workflow spec (env_fingerprint_id or work units) does not match the persisted campaign spec",
            )

    def _collect_live_artifact_generations(
        self,
        conn: sqlite3.Connection,
        campaign_id: str,
        campaign_dir: Path,
    ) -> set[int]:
        """Collect all generation numbers still referenced by non-quarantined artifacts of SUCCEEDED units."""
        pinned: set[int] = set()
        rows = conn.execute(
            """
            SELECT a.generation, a.path
            FROM artifacts a
            JOIN work_units u
              ON u.campaign_id = a.campaign_id AND u.unit_id = a.unit_id
            WHERE a.campaign_id = ?
              AND a.quarantined = 0
              AND a.location_type = 'local'
              AND u.state = 'SUCCEEDED'
            """,
            (campaign_id,),
        ).fetchall()
        for row in rows:
            gen_val = int(row["generation"])
            if gen_val >= 1:
                pinned.add(gen_val)
            path_gen = _extract_generation_from_path(Path(str(row["path"])), campaign_dir)
            if path_gen is not None:
                pinned.add(path_gen)
        return pinned

    def preview(self, spec: CampaignSpec, options: WorkflowRunOptions) -> CampaignSummary:
        campaign_id = self._resolve_campaign_id(spec, options)
        root = resolve_campaigns_root(options.state_dir) if options.state_dir is not None else self._state_dir
        return self._run_dry_preview(spec, campaign_id, root / campaign_id, options)

    def _run_dry_preview(
        self,
        spec: CampaignSpec,
        campaign_id: str,
        cdir: Path,
        options: WorkflowRunOptions,
    ) -> CampaignSummary:
        """Strictly read-only dry-run validating spec, computing idempotency keys, and previewing cache hits."""
        existing_summary = None
        would_skip = 0
        would_execute = len(spec.units)
        db_file = cdir / "campaign.sqlite3"
        conn = open_database(db_file, policy=SqlitePolicy(
            create=False, readonly=True,
            sealed_snapshot=not Path(f"{db_file}-wal").exists() and not Path(f"{db_file}-shm").exists(),
        ))
        if conn is not None:
            try:
                conn.row_factory = sqlite3.Row
                _require_ledger_schema(conn)
                existing_camp = conn.execute(
                    "SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,),
                ).fetchone()
                if existing_camp is None:
                    raise CampaignNotFoundError(campaign_id, cdir)
                existing_summary = _load_campaign_summary_from_conn(conn, cdir)
                self._validate_existing_campaign_compat(existing_camp, spec, self._build_spec_obj(spec))
                would_execute = 0
                invalidated = self._invalidation_stages(spec, options.from_stage) if options.from_stage else set()
                states = {
                    row["unit_id"]: row for row in conn.execute(
                        "SELECT * FROM work_units WHERE campaign_id = ?", (campaign_id,),
                    )
                }
                proposed: dict[str, UnitState] = {}
                changed: set[str] = set()
                cap = options.max_failures if options.max_failures is not None else spec.max_failures
                can_dispatch = (
                    not any(row["state"] == UnitState.UNKNOWN_EXTERNAL for row in states.values())
                    and (options.retry_failed or invalidated or existing_camp["failure_count"] < cap)
                )
                for unit in self._topological_units(spec):
                    row = states[unit.unit_id]
                    state = UnitState(row["state"])
                    proposed[unit.unit_id] = state
                    if not can_dispatch:
                        break
                    reset = unit.stage_id in invalidated
                    if not reset and not self._resume_eligible(row, options):
                        continue
                    if any(proposed[parent] is not UnitState.SUCCEEDED for parent in unit.upstream_unit_ids):
                        proposed[unit.unit_id] = UnitState.SKIPPED
                        continue
                    key = self._unit_cache_key(conn, spec, campaign_id, unit)
                    if (
                        not reset and changed.isdisjoint(self._digest_dependencies(spec, unit))
                        and self._unit_cache_hit(conn, campaign_id, row, key, cdir)
                    ):
                        would_skip += 1
                        continue
                    changed.add(unit.unit_id)
                    proposed[unit.unit_id] = UnitState.SUCCEEDED
                    would_execute += 1
            finally:
                conn.close()
        elif options.resume:
            raise CampaignNotFoundError(campaign_id, cdir)

        counts = {
            "total": len(spec.units),
            "pending": would_execute,
            "running": 0,
            "succeeded": would_skip,
            "skipped": 0,
            "failed_retryable": 0,
            "failed_terminal": 0,
            "unknown_external": 0,
            "would_execute": would_execute,
            "would_skip_cache": would_skip,
        }
        if existing_summary is not None:
            return CampaignSummary(
                campaign_id=campaign_id,
                workflow_type=spec.workflow_type,
                state=CampaignState.PENDING,
                exit_code=ExitCode.OK,
                counts=counts,
                state_dir=str(cdir),
                domain_verdict=existing_summary.domain_verdict,
                domain_exit_code=existing_summary.domain_exit_code,
                domain_artifact_sha256=existing_summary.domain_artifact_sha256,
                error_code=existing_summary.error_code,
                message=f"Dry-run validated {len(spec.units)} unit(s): {would_execute} execute, {would_skip} cached.",
                resume_command=f"mindie-agent workflow resume {campaign_id}{_state_dir_flag(cdir)}",
                dry_run=True,
                persisted=True,
                ephemeral_dry_run=False,
            )
        return CampaignSummary(
            campaign_id=None,
            workflow_type=spec.workflow_type,
            state=CampaignState.PENDING,
            exit_code=ExitCode.OK,
            counts=counts,
            state_dir="",
            message=(
                f"Ephemeral dry-run validated {len(spec.units)} unit(s): "
                f"{would_execute} execute, {would_skip} cached "
                "(not persisted; re-run without --dry-run to execute)."
            ),
            resume_command="",
            dry_run=True,
            persisted=False,
            ephemeral_dry_run=True,
        )

    def _topological_units(self, spec: CampaignSpec) -> list[WorkUnitSpec]:
        stage_order = {s.stage_id: s.stage_order for s in spec.resolved_stages()}
        by_id = {u.unit_id: u for u in spec.units}
        in_deg: dict[str, int] = {u.unit_id: len(u.upstream_unit_ids) for u in spec.units}
        children: dict[str, list[str]] = {u.unit_id: [] for u in spec.units}
        for u in spec.units:
            for up in u.upstream_unit_ids:
                children[up].append(u.unit_id)

        def _sort_key(uid: str) -> tuple[int, int, str]:
            unit = by_id[uid]
            return (stage_order.get(unit.stage_id, 0), unit.unit_order, uid)

        ready = sorted((uid for uid, deg in in_deg.items() if deg == 0), key=_sort_key)
        ordered: list[WorkUnitSpec] = []
        while ready:
            uid = ready.pop(0)
            ordered.append(by_id[uid])
            for child in children[uid]:
                in_deg[child] -= 1
                if in_deg[child] == 0:
                    ready.append(child)
                    ready.sort(key=_sort_key)
        return ordered

    @staticmethod
    def _resume_eligible(row: sqlite3.Row, options: WorkflowRunOptions) -> bool:
        state = UnitState(row["state"])
        if state is UnitState.SKIPPED:
            return row["skip_reason"] == "upstream_not_succeeded"
        if state is UnitState.FAILED_TERMINAL:
            return options.retry_failed and options.include_terminal
        if state is UnitState.FAILED_RETRYABLE:
            return options.retry_failed or row["last_error_class"] == FailureClass.CANCELLED
        return state is not UnitState.UNKNOWN_EXTERNAL

    def _unit_cache_key(
        self, conn: sqlite3.Connection, spec: CampaignSpec, campaign_id: str, unit: WorkUnitSpec,
    ) -> str:
        return compute_idempotency_key(
            spec.workflow_type, spec.schema_version, unit.stage_id, spec.env_fingerprint_id,
            unit.params, self._upstream_digests_for_unit(conn, campaign_id, self._digest_dependencies(spec, unit)),
        )

    def _unit_cache_hit(
        self, conn: sqlite3.Connection, campaign_id: str, row: sqlite3.Row, key: str,
        campaign_dir: Path, *, quarantine: bool = False,
    ) -> bool:
        return (
            row["state"] == UnitState.SUCCEEDED and row["idempotency_key"] == key
            and self._verify_cached_unit_artifacts(
                conn, campaign_id, row["unit_id"], campaign_dir, quarantine=quarantine,
            )
        )

    @staticmethod
    def _digest_dependencies(spec: CampaignSpec, unit: WorkUnitSpec) -> tuple[str, ...]:
        evidence_stages = ()
        if spec.workflow_type is WorkflowType.PROFILE_CAPTURE and unit.unit_id == "collect_evidence":
            evidence_stages = ("S2_CAPTURE_MATRIX",)
        elif unit.stage_id == "sim_reconcile":
            evidence_stages = ("l0_curves", "hccl_fabric", "one_layer_subgraph")
        return (
            *unit.upstream_unit_ids,
            *(candidate.unit_id for candidate in spec.units if candidate.stage_id in evidence_stages),
        )


    def _upstream_digests_for_unit(
        self,
        conn: sqlite3.Connection,
        campaign_id: str,
        upstream: tuple[str, ...],
    ) -> list[dict[str, str]]:
        if not upstream:
            return []
        placeholders = ",".join("?" for _ in upstream)
        rows = conn.execute(
            f"""
            SELECT a.unit_id, a.kind, a.sha256 FROM artifacts a
            JOIN work_units u ON a.campaign_id = u.campaign_id AND a.unit_id = u.unit_id
            WHERE a.campaign_id = ? AND a.quarantined = 0 AND a.qualified = 1
              AND u.state = 'SUCCEEDED' AND a.sha256 IS NOT NULL AND a.unit_id IN ({placeholders})
            ORDER BY kind, sha256
            """,
            (campaign_id, *upstream),
        ).fetchall()
        return [{"kind": f"{row['unit_id']}:{row['kind']}", "sha256": row["sha256"]} for row in rows]

    def _verify_cached_unit_artifacts(
        self,
        conn: sqlite3.Connection,
        campaign_id: str,
        unit_id: str,
        campaign_dir: Path,
        *,
        quarantine: bool = False,
    ) -> bool:
        """Verify winning attempt thermal validity and every local artifact's streaming SHA-256."""
        att_row = conn.execute(
            """
            SELECT thermal_valid FROM attempts
            WHERE campaign_id = ? AND unit_id = ? AND state IN ('SUCCEEDED', 'ADOPTED_SUCCEEDED')
            ORDER BY attempt_no DESC LIMIT 1
            """,
            (campaign_id, unit_id),
        ).fetchone()
        if att_row is not None and att_row["thermal_valid"] == 0:
            return False

        art_rows = conn.execute(
            """
            SELECT artifact_id, location_type, path, sha256 FROM artifacts
            WHERE campaign_id = ? AND unit_id = ? AND quarantined = 0
            """,
            (campaign_id, unit_id),
        ).fetchall()
        for row in art_rows:
            if row["location_type"] != "local":
                continue
            art_path = Path(str(row["path"]))
            recorded_sha = row["sha256"]
            exists = art_path.is_file()
            if exists and recorded_sha and sha256_file_with_size(art_path)[0] == recorded_sha:
                continue
            if quarantine:
                if exists:
                    _quarantine_file(art_path, campaign_dir / "quarantine", prefix=f"corrupt_{unit_id}")
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        "UPDATE artifacts SET quarantined = 1 WHERE artifact_id = ?", (row["artifact_id"],),
                    )
            return False
        return True

    def _build_unit_record(
        self,
        conn: sqlite3.Connection,
        campaign_id: str,
        urow: sqlite3.Row,
    ) -> UnitRecord:
        uid = str(urow["unit_id"])
        latest_att = conn.execute(
            """
            SELECT remote_job_id, controller_pid, controller_start_sig, submission_state
            FROM attempts WHERE campaign_id = ? AND unit_id = ?
            ORDER BY attempt_no DESC LIMIT 1
            """,
            (campaign_id, uid),
        ).fetchone()
        art_rows = conn.execute(
            "SELECT * FROM artifacts WHERE campaign_id = ? AND unit_id = ? AND quarantined = 0",
            (campaign_id, uid),
        ).fetchall()
        raw_dom = json.loads(urow["dominance_key_json"]) if urow["dominance_key_json"] else None
        dom_key: tuple[str, int, int] | None = (
            (str(raw_dom[0]), int(raw_dom[1]), int(raw_dom[2]))
            if isinstance(raw_dom, list) and len(raw_dom) == 3
            else None
        )
        raw_hint = json.loads(urow["reconcile_hint_json"]) if urow["reconcile_hint_json"] else None
        raw_summary = json.loads(urow["result_summary_json"]) if urow["result_summary_json"] else {}
        err_cls = FailureClass(str(urow["last_error_class"])) if urow["last_error_class"] else None
        return UnitRecord(
            campaign_id=campaign_id,
            unit_id=uid,
            stage_id=str(urow["stage_id"]),
            unit_order=int(urow["unit_order"]),
            idempotency_key=str(urow["idempotency_key"]),
            env_fingerprint_id=str(urow["env_fingerprint_id"]),
            state=UnitState(str(urow["state"])),
            params=json.loads(str(urow["params_canonical_json"])),
            upstream_unit_ids=tuple(json.loads(str(urow["depends_on_units_json"]))),
            oom_dominance_key=dom_key,
            target_host=str(urow["target_host"]) if urow["target_host"] is not None else None,
            max_retries=max(0, int(urow["max_attempts"]) - 1),
            attempt_count=int(urow["attempt_count"]),
            remote_job_id=(
                str(latest_att["remote_job_id"])
                if latest_att is not None and latest_att["remote_job_id"] is not None
                else None
            ),
            controller_pid=(
                int(latest_att["controller_pid"]) if latest_att is not None else None
            ),
            controller_start_sig=(
                str(latest_att["controller_start_sig"]) if latest_att is not None else None
            ),
            submission_state=(
                str(latest_att["submission_state"]) if latest_att is not None else None
            ),
            skip_reason=str(urow["skip_reason"]) if urow["skip_reason"] is not None else None,
            reused_from_attempt_id=(
                str(urow["reused_from_attempt_id"])
                if urow["reused_from_attempt_id"] is not None
                else None
            ),
            failure_class=err_cls,
            error_code=str(urow["last_error_code"]) if urow["last_error_code"] is not None else None,
            error_message=(
                str(urow["last_error_message"]) if urow["last_error_message"] is not None else None
            ),
            reconcile_hint=raw_hint if isinstance(raw_hint, dict) else None,
            summary=raw_summary if isinstance(raw_summary, dict) else {},
            artifacts=tuple(_row_to_artifact(r) for r in art_rows),
            created_at_utc=str(urow["created_at_utc"]),
            updated_at_utc=str(urow["updated_at_utc"]),
        )

    def _recover_stale_running_units(
        self,
        conn: sqlite3.Connection,
        campaign_dir: Path,
        campaign_id: str,
        next_seq: int,
        active_gen: int,
        reconcile_running_hook: ReconcileRunningHook | None,
    ) -> tuple[int, set[str], list[str]]:
        """Recover all stale RUNNING units left behind by a prior crash/SIGKILL."""
        recovered_to_rerun: set[str] = set()
        warnings: list[str] = []
        stale_rows = conn.execute(
            "SELECT * FROM work_units WHERE campaign_id = ? AND state = 'RUNNING' ORDER BY unit_order, unit_id",
            (campaign_id,),
        ).fetchall()

        for urow in stale_rows:
            uid = str(urow["unit_id"])
            stage_id = str(urow["stage_id"])
            unit_rec = self._build_unit_record(conn, campaign_id, urow)
            latest_att = conn.execute(
                "SELECT * FROM attempts WHERE campaign_id = ? AND unit_id = ? ORDER BY attempt_no DESC LIMIT 1",
                (campaign_id, uid),
            ).fetchone()
            latest_att_id = str(latest_att["attempt_id"]) if latest_att is not None else None
            prev_pid = int(latest_att["controller_pid"]) if latest_att is not None else -1
            prev_sig = _parse_start_signature(
                str(latest_att["controller_start_sig"]) if latest_att is not None else None
            )
            prev_alive = (
                prev_pid > 0
                and prev_pid != os.getpid()
                and pid_is_alive(prev_pid, expected_signature=prev_sig)
            )
            quarantined_tmps = _quarantine_unit_tmp_files(campaign_dir, uid, stage_id)

            decision: UnitExecutionResult | None = None
            if reconcile_running_hook is not None:
                decision = reconcile_running_hook(unit_rec)

            now = _utc_now_iso()
            if decision is not None and decision.state is UnitState.SUCCEEDED:
                try:
                    sealed_arts = tuple(
                        _seal_artifact_record(
                            a, unit_id=uid, attempt_id=latest_att_id, generation=active_gen
                        )
                        for a in decision.artifacts
                    )
                except (FileNotFoundError, ValueError):
                    decision = UnitExecutionResult(
                        state=UnitState.FAILED_RETRYABLE,
                        failure_class=FailureClass.RETRYABLE_TRANSIENT,
                        error_code="ADOPT_ARTIFACT_INVALID",
                        message="Adopted artifact missing or SHA-256 invalid; scheduling clean rerun.",
                    )
                else:
                    with transaction(conn, mode="IMMEDIATE"):
                        art_ids = _insert_artifacts(conn, campaign_id, sealed_arts)
                        conn.execute(
                            """
                            UPDATE work_units
                            SET state = 'SUCCEEDED', last_error_code = NULL, last_error_class = NULL,
                                last_error_message = NULL, result_summary_json = ?, updated_at_utc = ?
                            WHERE campaign_id = ? AND unit_id = ?
                            """,
                            (
                                canonical_bytes(_normalize_value(decision.summary, strip_volatile=False)).decode("ascii"),
                                now,
                                campaign_id,
                                uid,
                            ),
                        )
                        if latest_att_id is not None:
                            conn.execute(
                                """
                                UPDATE attempts
                                SET state = 'ADOPTED_SUCCEEDED', submission_state = 'committed',
                                    effect_state = 'completed', finished_at_utc = ?,
                                    remote_job_id = COALESCE(?, remote_job_id)
                                WHERE attempt_id = ?
                                """,
                                (now, decision.remote_job_id, latest_att_id),
                            )
                    next_seq, rec_warn = _append_receipt_honest(
                        campaign_dir,
                        next_seq,
                        campaign_id=campaign_id,
                        event="unit_adopted",
                        stage_id=stage_id,
                        unit_id=uid,
                        attempt_id=latest_att_id,
                        from_state=UnitState.RUNNING.value,
                        to_state=UnitState.SUCCEEDED.value,
                        idempotency_key=unit_rec.idempotency_key,
                        submission_state="committed",
                        effect_state="completed",
                        remote_job_id=decision.remote_job_id or unit_rec.remote_job_id,
                        artifact_ids=art_ids,
                        details={"adopted": True, "quarantined_tmps": len(quarantined_tmps)},
                    )
                    if rec_warn:
                        warnings.append(rec_warn)
                    continue

            if (
                (decision is not None and decision.state is UnitState.UNKNOWN_EXTERNAL)
                or (decision is None and unit_rec.submission_state in ("in_flight", "uncertain"))
            ):
                base_hint: dict[str, Any] = dict(unit_rec.reconcile_hint) if unit_rec.reconcile_hint else {}
                hint = (
                    {**base_hint, **dict(decision.reconcile_hint)}
                    if decision is not None and decision.reconcile_hint
                    else {
                        **base_hint,
                        "reason": "ambiguous_post_dispatch_crash",
                        "submission_state": unit_rec.submission_state,
                        "remote_job_id": unit_rec.remote_job_id,
                        "prev_controller_pid": prev_pid,
                    }
                )
                err_code = (
                    decision.error_code
                    if decision is not None and decision.error_code
                    else "CRASH_POST_DISPATCH_UNCERTAIN"
                )
                err_msg = (
                    decision.message
                    if decision is not None and decision.message
                    else "Post-dispatch unit state is ambiguous after controller crash; reconciliation required"
                )
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        """
                        UPDATE work_units
                        SET state = 'UNKNOWN_EXTERNAL', last_error_class = 'UNKNOWN_EXTERNAL',
                            last_error_code = ?, last_error_message = ?,
                            reconcile_hint_json = ?, updated_at_utc = ?
                        WHERE campaign_id = ? AND unit_id = ?
                        """,
                        (err_code, err_msg, canonical_bytes(hint).decode("ascii"), now, campaign_id, uid),
                    )
                    if latest_att_id is not None:
                        conn.execute(
                            """
                            UPDATE attempts
                            SET state = 'UNKNOWN_EXTERNAL', submission_state = 'uncertain',
                                effect_state = 'unknown', finished_at_utc = ?,
                                error_code = ?, error_message = ?
                            WHERE attempt_id = ?
                            """,
                            (now, err_code, err_msg, latest_att_id),
                        )
                next_seq, rec_warn = _append_receipt_honest(
                    campaign_dir,
                    next_seq,
                    campaign_id=campaign_id,
                    event="unit_unknown_external",
                    stage_id=stage_id,
                    unit_id=uid,
                    attempt_id=latest_att_id,
                    from_state=UnitState.RUNNING.value,
                    to_state=UnitState.UNKNOWN_EXTERNAL.value,
                    idempotency_key=unit_rec.idempotency_key,
                    submission_state="uncertain",
                    effect_state="unknown",
                    remote_job_id=unit_rec.remote_job_id,
                    details={"prev_controller_alive": prev_alive},
                )
                if rec_warn:
                    warnings.append(rec_warn)
                continue

            if decision is not None and decision.state is UnitState.FAILED_TERMINAL:
                f_cls = (
                    decision.failure_class.value
                    if decision.failure_class is not None
                    else FailureClass.TERMINAL_CONFIG.value
                )
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        """
                        UPDATE work_units
                        SET state = 'FAILED_TERMINAL', last_error_class = ?,
                            last_error_code = ?, last_error_message = ?, updated_at_utc = ?
                        WHERE campaign_id = ? AND unit_id = ?
                        """,
                        (f_cls, decision.error_code, decision.message, now, campaign_id, uid),
                    )
                    if latest_att_id is not None:
                        conn.execute(
                            """
                            UPDATE attempts
                            SET state = 'FAILED_TERMINAL', effect_state = 'failed',
                                finished_at_utc = ?, error_code = ?, error_message = ?
                            WHERE attempt_id = ?
                            """,
                            (now, decision.error_code, decision.message, latest_att_id),
                        )
                next_seq, rec_warn = _append_receipt_honest(
                    campaign_dir,
                    next_seq,
                    campaign_id=campaign_id,
                    event="unit_crash_terminal",
                    stage_id=stage_id,
                    unit_id=uid,
                    attempt_id=latest_att_id,
                    from_state=UnitState.RUNNING.value,
                    to_state=UnitState.FAILED_TERMINAL.value,
                    idempotency_key=unit_rec.idempotency_key,
                    effect_state="failed",
                )
                if rec_warn:
                    warnings.append(rec_warn)
                continue

            # Default / FAILED_RETRYABLE crash recovery: quarantine partials and queue clean rerun.
            err_code = (
                decision.error_code
                if decision is not None and decision.error_code
                else "INTERRUPTED_CRASH_RECOVERY"
            )
            err_msg = (
                decision.message
                if decision is not None and decision.message
                else "Recovered stale RUNNING unit after controller crash"
            )
            with transaction(conn, mode="IMMEDIATE"):
                conn.execute(
                    """
                    UPDATE work_units
                    SET state = 'FAILED_RETRYABLE', last_error_class = 'RETRYABLE_TRANSIENT',
                        last_error_code = ?, last_error_message = ?,
                        max_attempts = MAX(max_attempts, attempt_count + 1),
                        updated_at_utc = ?
                    WHERE campaign_id = ? AND unit_id = ?
                    """,
                    (err_code, err_msg, now, campaign_id, uid),
                )
                if latest_att_id is not None:
                    conn.execute(
                        """
                        UPDATE attempts
                        SET state = 'FAILED_RETRYABLE', effect_state = 'failed',
                            finished_at_utc = ?, error_code = ?, error_message = ?
                        WHERE attempt_id = ?
                        """,
                        (now, err_code, err_msg, latest_att_id),
                    )
            recovered_to_rerun.add(uid)
            next_seq, rec_warn = _append_receipt_honest(
                campaign_dir,
                next_seq,
                campaign_id=campaign_id,
                event="unit_crash_recovered",
                stage_id=stage_id,
                unit_id=uid,
                attempt_id=latest_att_id,
                from_state=UnitState.RUNNING.value,
                to_state=UnitState.FAILED_RETRYABLE.value,
                idempotency_key=unit_rec.idempotency_key,
                effect_state="failed",
                remote_job_id=unit_rec.remote_job_id,
                details={
                    "prev_controller_pid": prev_pid,
                    "prev_controller_alive": prev_alive,
                    "quarantined_tmps": [str(p) for p in quarantined_tmps],
                },
            )
            if rec_warn:
                warnings.append(rec_warn)

        return next_seq, recovered_to_rerun, warnings

    @staticmethod
    def _invalidation_stages(spec: CampaignSpec, from_stage: str) -> set[str]:
        stages = spec.resolved_stages()
        stage_ids = {s.stage_id for s in stages}
        if from_stage not in stage_ids:
            raise ValueError(f"--from-stage {from_stage!r} not found in campaign stages {sorted(stage_ids)}")
        target_order = next(s.stage_order for s in stages if s.stage_id == from_stage)
        invalidated: set[str] = {from_stage}
        changed = True
        while changed:
            changed = False
            for st in stages:
                if st.stage_id not in invalidated and (
                    st.stage_order > target_order or any(dep in invalidated for dep in st.depends_on)
                ):
                    invalidated.add(st.stage_id)
                    changed = True

        return invalidated

    def _apply_from_stage_invalidation(
        self,
        conn: sqlite3.Connection,
        spec: CampaignSpec,
        campaign_id: str,
        from_stage: str,
        active_gen: int,
    ) -> int:
        invalidated = self._invalidation_stages(spec, from_stage)
        new_gen = active_gen + 1
        now = _utc_now_iso()
        sorted_inv = sorted(invalidated)
        placeholders = ",".join("?" for _ in sorted_inv)
        with transaction(conn, mode="IMMEDIATE"):
            inv_unit_rows = conn.execute(
                f"""
                SELECT unit_id FROM work_units
                WHERE campaign_id = ? AND stage_id IN ({placeholders})
                  AND state != 'UNKNOWN_EXTERNAL'
                """,
                (campaign_id, *sorted_inv),
            ).fetchall()
            inv_unit_ids = [str(r["unit_id"]) for r in inv_unit_rows]
            conn.execute(
                "UPDATE campaigns SET active_generation = ?, updated_at_utc = ? WHERE campaign_id = ?",
                (new_gen, now, campaign_id),
            )
            conn.execute(
                f"""
                UPDATE stages SET state = 'PENDING', started_at_utc = NULL, finished_at_utc = NULL
                WHERE campaign_id = ? AND stage_id IN ({placeholders})
                """,
                (campaign_id, *sorted_inv),
            )
            conn.execute(
                f"""
                UPDATE work_units
                SET state = 'PENDING', skip_reason = NULL, reused_from_attempt_id = NULL,
                    last_error_code = NULL, last_error_class = NULL, last_error_message = NULL,
                    updated_at_utc = ?
                WHERE campaign_id = ? AND stage_id IN ({placeholders})
                  AND state != 'UNKNOWN_EXTERNAL'
                """,
                (now, campaign_id, *sorted_inv),
            )
            fresh_retries = {unit.unit_id: unit.max_retries for unit in spec.units}
            conn.executemany(
                "UPDATE work_units SET max_attempts = attempt_count + ? WHERE campaign_id = ? AND unit_id = ?",
                [(fresh_retries[uid] + 1, campaign_id, uid) for uid in inv_unit_ids],
            )
            if inv_unit_ids:
                conn.execute(
                    """
                    UPDATE campaigns
                    SET failure_count = 0, state = 'RUNNING', finished_at_utc = NULL,
                        last_error_code = NULL, last_error_message = NULL
                    WHERE campaign_id = ?
                    """,
                    (campaign_id,),
                )
                u_placeholders = ",".join("?" for _ in inv_unit_ids)
                conn.execute(
                    f"""
                    UPDATE artifacts SET quarantined = 1
                    WHERE campaign_id = ? AND unit_id IN ({u_placeholders}) AND quarantined = 0
                    """,
                    (campaign_id, *inv_unit_ids),
                )
        return new_gen

    def _prune_oom_dominated_units(
        self,
        conn: sqlite3.Connection,
        campaign_dir: Path,
        campaign_id: str,
        failed_unit: WorkUnitSpec,
        next_seq: int,
    ) -> tuple[int, list[str]]:
        if failed_unit.oom_dominance_key is None:
            return next_seq, []
        f_topo, f_batch, f_seq = failed_unit.oom_dominance_key
        pending_rows = conn.execute(
            """
            SELECT unit_id, stage_id, idempotency_key, dominance_key_json
            FROM work_units
            WHERE campaign_id = ? AND state = 'PENDING' AND dominance_key_json IS NOT NULL
            ORDER BY unit_order, unit_id
            """,
            (campaign_id,),
        ).fetchall()

        now = _utc_now_iso()
        pruned: list[tuple[str, str, str]] = []
        for row in pending_rows:
            raw = json.loads(str(row["dominance_key_json"]))
            if not isinstance(raw, list) or len(raw) != 3:
                continue
            p_topo, p_batch, p_seq = str(raw[0]), int(raw[1]), int(raw[2])
            if p_topo == f_topo and p_batch >= f_batch and p_seq >= f_seq:
                pruned.append((str(row["unit_id"]), str(row["stage_id"]), str(row["idempotency_key"])))

        if not pruned:
            return next_seq, []

        summary_blob = canonical_bytes(
            {"dominated_by": failed_unit.unit_id, "oom_dominance_key": [f_topo, f_batch, f_seq]}
        ).decode("ascii")
        with transaction(conn, mode="IMMEDIATE"):
            for uid, _sid, _ikey in pruned:
                conn.execute(
                    """
                    UPDATE work_units
                    SET state = 'SKIPPED', skip_reason = 'oom_dominated',
                        result_summary_json = ?, updated_at_utc = ?
                    WHERE campaign_id = ? AND unit_id = ? AND state = 'PENDING'
                    """,
                    (summary_blob, now, campaign_id, uid),
                )

        warnings: list[str] = []
        for uid, sid, ikey in pruned:
            next_seq, rec_warn = _append_receipt_honest(
                campaign_dir,
                next_seq,
                campaign_id=campaign_id,
                event="unit_oom_pruned",
                stage_id=sid,
                unit_id=uid,
                from_state=UnitState.PENDING.value,
                to_state=UnitState.SKIPPED.value,
                idempotency_key=ikey,
                details={"reason": "oom_dominated", "dominated_by": failed_unit.unit_id},
            )
            if rec_warn:
                warnings.append(rec_warn)
        return next_seq, warnings

    def _sync_stage_state(self, conn: sqlite3.Connection, campaign_id: str, stage_id: str) -> None:
        states = {
            UnitState(row["state"]) for row in conn.execute(
                "SELECT state FROM work_units WHERE campaign_id = ? AND stage_id = ?",
                (campaign_id, stage_id),
            )
        }
        if states <= {UnitState.SUCCEEDED, UnitState.SKIPPED}:
            state = UnitState.SUCCEEDED
        else:
            state = next(candidate for candidate in (
                UnitState.UNKNOWN_EXTERNAL, UnitState.RUNNING, UnitState.FAILED_TERMINAL,
                UnitState.FAILED_RETRYABLE, UnitState.PENDING,
            ) if candidate in states)
        conn.execute(
            """
            UPDATE stages SET state = ?,
                finished_at_utc = CASE WHEN ? IN ('SUCCEEDED', 'FAILED_TERMINAL') THEN ? ELSE finished_at_utc END
            WHERE campaign_id = ? AND stage_id = ?
            """,
            (state, state, _utc_now_iso(), campaign_id, stage_id),
        )

    def _sync_stage_states(self, conn: sqlite3.Connection, campaign_id: str) -> None:
        stages = conn.execute("SELECT stage_id FROM stages WHERE campaign_id = ?", (campaign_id,)).fetchall()
        with transaction(conn, mode="IMMEDIATE"):
            for row in stages:
                self._sync_stage_state(conn, campaign_id, row["stage_id"])

    def run(
        self,
        spec: CampaignSpec,
        executor: UnitExecutor,
        *,
        options: WorkflowRunOptions | None = None,
        reconcile_running_hook: ReconcileRunningHook | None = None,
        cancel_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
        install_signal_handlers: bool = True,
        before_finalize_hook: Callable[
            [sqlite3.Connection, Path, CampaignState, Mapping[str, int]],
            Sequence[ArtifactRecord],
        ]
        | None = None,
    ) -> CampaignSummary:
        """[Cohesive-Pipeline] Create or resume a resumable campaign with full transactional safety."""
        opts = options if options is not None else WorkflowRunOptions()
        state_root = resolve_campaigns_root(opts.state_dir) if opts.state_dir is not None else self._state_dir
        campaign_id = self._resolve_campaign_id(spec, opts)
        cdir = state_root / campaign_id

        if opts.dry_run:
            return self._run_dry_preview(spec, campaign_id, cdir, opts)

        effective_max_failures = opts.max_failures if opts.max_failures is not None else spec.max_failures
        internal_cancel = threading.Event()
        received_signal: list[int] = []
        kernel_cancel_token = _KernelCancellationToken(
            internal_cancel,
            cancel_event,
            cancel_file=_cancel_request_path(cdir),
        )

        def _is_cancelled() -> bool:
            return kernel_cancel_token.is_cancelled

        prev_handlers: dict[int, Any] = {}
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _sig_handler(signum: int, _frame: Any) -> None:
                received_signal.append(signum)
                kernel_cancel_token.cancel(f"signal {signum}")

            sig_candidates: list[int] = [signal.SIGINT]
            sigterm = getattr(signal, "SIGTERM", None)
            if isinstance(sigterm, int):
                sig_candidates.append(sigterm)
            for sig_num in sig_candidates:
                prev_handlers[sig_num] = signal.getsignal(sig_num)
                signal.signal(sig_num, _sig_handler)

        gen_lease: GenerationLease | None = None
        lock_cm: contextlib.AbstractContextManager[FileLock] | None = None
        conn: sqlite3.Connection | None = None
        receipt_warnings: list[str] = []
        try:
            db_path = cdir / "campaign.sqlite3"
            if _core_sqlite.is_wsl_drvfs(db_path):
                raise DrvFSUnsupportedError(db_path, "drvfs")

            pending_lock_cm = _campaign_lock(cdir, lock_wait_s=self._lock_wait_s)
            pending_lock_cm.__enter__()
            lock_cm = pending_lock_cm
            existing_ledger = db_path.is_file()
            conn = open_database(db_path, policy=SqlitePolicy(create=not opts.resume, readonly=False, busy_timeout_ms=5000))
            if conn is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            conn.row_factory = sqlite3.Row
            if existing_ledger:
                _require_ledger_schema(conn)
            else:
                _init_schema(conn)
            if existing_ledger and opts.resume and not opts.retry_failed and opts.from_stage is None:
                cached = self._run_dry_preview(spec, campaign_id, cdir, opts)
                current = _load_campaign_summary_from_conn(conn, cdir)
                if (
                    current is not None and current.state is CampaignState.SUCCEEDED
                    and cached.counts["would_skip_cache"] == len(spec.units)
                    and spec.workflow_type in {WorkflowType.MODEL_CEILING, WorkflowType.MODEL_ADVISOR}
                    and all(
                        Path(artifact.path).is_file()
                        and sha256_file_with_size(Path(artifact.path))[0] == artifact.sha256
                        for artifact in current.artifacts if artifact.location_type == "local"
                    )
                ):
                    if opts.out_path is not None:
                        path, warning = _write_final_summary(current, cdir, extra_out_path=opts.out_path)
                        return replace(current, summary_path=path, receipt_warning=warning, receipt_unconfirmed=bool(warning))
                    return current
            next_seq, quarantined_tail = recover_receipts_journal(cdir)
            _ = quarantined_tail

            now = _utc_now_iso()
            ctrl_pid = os.getpid()
            ctrl_host = stdlib_platform.node() or "localhost"
            ctrl_sig = _controller_signature_json()
            spec_obj = self._build_spec_obj(spec)
            spec_json = canonical_bytes(spec_obj).decode("ascii")
            spec_sha = hashlib.sha256(spec_json.encode("utf-8")).hexdigest()

            existing_camp = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()

            if existing_camp is None:
                active_gen = 1
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        """
                        INSERT INTO campaigns (
                            campaign_id, workflow_type, schema_version, state, spec_sha256,
                            spec_canonical_json, state_dir, exp_id, max_failures, concurrency,
                            oom_prune_enabled, active_generation, active_controller_pid,
                            active_controller_host, active_controller_sig, created_at_utc, updated_at_utc
                        ) VALUES (?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                        """,
                        (
                            campaign_id,
                            spec.workflow_type.value,
                            spec.schema_version,
                            spec_sha,
                            spec_json,
                            str(cdir),
                            spec.exp_id,
                            effective_max_failures,
                            opts.concurrency,
                            1 if spec.oom_prune_enabled else 0,
                            ctrl_pid,
                            ctrl_host,
                            ctrl_sig,
                            now,
                            now,
                        ),
                    )
                    for stage in spec.resolved_stages():
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO stages (
                                campaign_id, stage_id, stage_order, depends_on_json, state
                            ) VALUES (?, ?, ?, ?, 'PENDING')
                            """,
                            (
                                campaign_id,
                                stage.stage_id,
                                stage.stage_order,
                                canonical_bytes(list(stage.depends_on)).decode("ascii"),
                            ),
                        )
                    for unit in spec.units:
                        base_key = compute_idempotency_key(
                            spec.workflow_type,
                            spec.schema_version,
                            unit.stage_id,
                            spec.env_fingerprint_id,
                            unit.params,
                        )
                        dom_json = canonical_bytes(list(unit.oom_dominance_key)).decode("ascii") if unit.oom_dominance_key else None
                        conn.execute(
                            """
                            INSERT INTO work_units (
                                campaign_id, unit_id, stage_id, unit_order, idempotency_key,
                                env_fingerprint_id, target_host, params_canonical_json,
                                depends_on_units_json, dominance_key_json, state, max_attempts,
                                created_at_utc, updated_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                            """,
                            (
                                campaign_id,
                                unit.unit_id,
                                unit.stage_id,
                                unit.unit_order,
                                base_key,
                                spec.env_fingerprint_id,
                                unit.target_host,
                                canonical_bytes(_normalize_value(unit.params, strip_volatile=False)).decode("ascii"),
                                canonical_bytes(list(unit.upstream_unit_ids)).decode("ascii"),
                                dom_json,
                                unit.max_retries + 1,
                                now,
                                now,
                            ),
                        )
                try:
                    atomic_write_text(cdir / "spec.canonical.json", spec_json + "\n", mode=0o600)
                except TimeoutError:
                    raise
                except OSError as exc:
                    receipt_warnings.append(f"spec.canonical.json write failed: {type(exc).__name__}: {exc}")
                next_seq, rec_warn = _append_receipt_honest(
                    cdir,
                    next_seq,
                    campaign_id=campaign_id,
                    event="campaign_created",
                    to_state=CampaignState.RUNNING.value,
                    details={"workflow_type": spec.workflow_type.value, "units": len(spec.units)},
                )
                if rec_warn:
                    receipt_warnings.append(rec_warn)
            else:
                self._validate_existing_campaign_compat(existing_camp, spec, spec_obj)
                if str(existing_camp["state"]) == CampaignState.ABORTED.value and opts.resume:
                    _clear_cancel_request(cdir)
                active_gen = int(existing_camp["active_generation"])
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        """
                        UPDATE campaigns
                        SET state = 'RUNNING', active_controller_pid = ?, active_controller_host = ?,
                            active_controller_sig = ?, max_failures = ?, updated_at_utc = ?
                        WHERE campaign_id = ?
                        """,
                        (ctrl_pid, ctrl_host, ctrl_sig, effective_max_failures, now, campaign_id),
                    )

            # Recover stale RUNNING units from any previous crashed/SIGKILLed run.
            next_seq, recovered_rerun_ids, recover_warns = self._recover_stale_running_units(
                conn, cdir, campaign_id, next_seq, active_gen, reconcile_running_hook
            )
            receipt_warnings.extend(recover_warns)

            # Handle optional --from-stage invalidation (bumps generation + keeps rollback).
            if opts.from_stage is not None:
                active_gen = self._apply_from_stage_invalidation(
                    conn, spec, campaign_id, opts.from_stage, active_gen
                )

            # Pin active generation slot + all generations still referenced by SUCCEEDED units' artifacts.
            gen_dir = cdir / "artifacts" / "generations" / f"gen_{active_gen}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            gen_lease = acquire_generation_lease(gen_dir)
            pinned_gens = self._collect_live_artifact_generations(conn, campaign_id, cdir) | {active_gen}
            enforce_generation_retention(cdir, keep=2, pinned_generations=pinned_gens)

            # Block blind execution if ANY unit is unresolved UNKNOWN_EXTERNAL (Iron Rule #2).
            unk_rows = conn.execute(
                "SELECT unit_id FROM work_units WHERE campaign_id = ? AND state = 'UNKNOWN_EXTERNAL' ORDER BY unit_order, unit_id",
                (campaign_id,),
            ).fetchall()
            if unk_rows:
                unk_ids = tuple(str(r["unit_id"]) for r in unk_rows)
                msg = f"Halted pending reconciliation for UNKNOWN_EXTERNAL unit(s): {', '.join(unk_ids)}"
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        """
                        UPDATE campaigns
                        SET state = 'NEEDS_RECONCILE', last_error_code = 'UNKNOWN_EXTERNAL_RECONCILE_REQUIRED',
                            last_error_message = ?, updated_at_utc = ?
                        WHERE campaign_id = ?
                        """,
                        (msg, _utc_now_iso(), campaign_id),
                    )
                ckpt_warn = _write_checkpoint_mirror(conn, cdir, campaign_id)
                pre_warn = _merge_warnings(*receipt_warnings, ckpt_warn)
                summary = _load_campaign_summary_from_conn(
                    conn,
                    cdir,
                    receipt_warning=pre_warn,
                    receipt_unconfirmed=pre_warn is not None,
                    override_exit_code=ExitCode.UNCERTAIN,
                )
                assert summary is not None
                sum_path, sum_warn = _write_final_summary(summary, cdir, extra_out_path=opts.out_path)
                merged_warn = _merge_warnings(pre_warn, sum_warn)
                return CampaignSummary(
                    campaign_id=summary.campaign_id,
                    workflow_type=summary.workflow_type,
                    state=summary.state,
                    exit_code=ExitCode.UNCERTAIN,
                    counts=summary.counts,
                    artifacts=summary.artifacts,
                    summary_path=sum_path or summary.summary_path,
                    state_dir=summary.state_dir,
                    receipt_warning=merged_warn,
                    receipt_unconfirmed=merged_warn is not None,
                    error_code=summary.error_code,
                    message=summary.message,
                    unknown_unit_ids=summary.unknown_unit_ids,
                    resume_command=summary.resume_command,
                    reconcile_commands=summary.reconcile_commands,
                )

            # Reset retryable (and optionally terminal) failed units when --retry-failed is set.
            if opts.retry_failed:
                retry_states = (
                    ("FAILED_RETRYABLE", "FAILED_TERMINAL")
                    if opts.include_terminal
                    else ("FAILED_RETRYABLE",)
                )
                placeholders = ",".join("?" for _ in retry_states)
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        f"""
                        UPDATE work_units
                        SET state = 'PENDING', max_attempts = MAX(max_attempts, attempt_count + 1),
                            updated_at_utc = ?
                        WHERE campaign_id = ? AND state IN ({placeholders})
                        """,
                        (_utc_now_iso(), campaign_id, *retry_states),
                    )
                    conn.execute(
                        "UPDATE campaigns SET failure_count = 0, updated_at_utc = ? WHERE campaign_id = ?",
                        (_utc_now_iso(), campaign_id),
                    )

            # Reset units recovered from stale RUNNING in this resume call to PENDING so they execute now.
            if recovered_rerun_ids:
                placeholders = ",".join("?" for _ in recovered_rerun_ids)
                with transaction(conn, mode="IMMEDIATE"):
                    conn.execute(
                        f"""
                        UPDATE work_units
                        SET state = 'PENDING', max_attempts = MAX(max_attempts, attempt_count + 1),
                            updated_at_utc = ?
                        WHERE campaign_id = ? AND unit_id IN ({placeholders}) AND state = 'FAILED_RETRYABLE'
                        """,
                        (_utc_now_iso(), campaign_id, *sorted(recovered_rerun_ids)),
                    )

            # Execute units in topological order.
            ordered_units = self._topological_units(spec)
            failure_count = int(
                conn.execute(
                    "SELECT failure_count FROM campaigns WHERE campaign_id = ?",
                    (campaign_id,),
                ).fetchone()["failure_count"]
            )
            interrupted = False

            for unit in ordered_units:
                if _is_cancelled():
                    interrupted = True
                    break
                if (stop_event is not None and stop_event.is_set()) or failure_count >= effective_max_failures:
                    break

                urow = conn.execute(
                    "SELECT * FROM work_units WHERE campaign_id = ? AND unit_id = ?",
                    (campaign_id, unit.unit_id),
                ).fetchone()
                if urow is None:
                    continue
                cur_state = UnitState(str(urow["state"]))
                skipped_upstream = (
                    cur_state is UnitState.SKIPPED and urow["skip_reason"] == "upstream_not_succeeded"
                )
                if not self._resume_eligible(urow, opts):
                    continue

                # Check upstream units: if any upstream failed/skipped/unknown, skip downstream cleanly.
                if unit.upstream_unit_ids:
                    up_placeholders = ",".join("?" for _ in unit.upstream_unit_ids)
                    up_rows = conn.execute(
                        f"SELECT unit_id, state FROM work_units WHERE campaign_id = ? AND unit_id IN ({up_placeholders})",
                        (campaign_id, *unit.upstream_unit_ids),
                    ).fetchall()
                    missing = set(unit.upstream_unit_ids) - {row["unit_id"] for row in up_rows}
                    if missing:
                        raise CampaignSpecMismatchError(
                            campaign_id,
                            f"ledger is missing prerequisites for {unit.unit_id!r}: {', '.join(sorted(missing))}",
                            error_code="CAMPAIGN_LEDGER_CORRUPT",
                        )
                    bad_up = [
                        (str(r["unit_id"]), str(r["state"]))
                        for r in up_rows
                        if str(r["state"]) != UnitState.SUCCEEDED.value
                    ]
                    if bad_up:
                        if any(st == UnitState.UNKNOWN_EXTERNAL.value for _, st in bad_up):
                            break
                        with transaction(conn, mode="IMMEDIATE"):
                            conn.execute(
                                """
                                UPDATE work_units
                                SET state = 'SKIPPED', skip_reason = 'upstream_not_succeeded',
                                    updated_at_utc = ?
                                WHERE campaign_id = ? AND unit_id = ?
                                """,
                                (_utc_now_iso(), campaign_id, unit.unit_id),
                            )
                        continue

                if skipped_upstream:
                    with transaction(conn, mode="IMMEDIATE"):
                        conn.execute(
                            """
                            UPDATE work_units
                            SET state = 'PENDING', skip_reason = NULL, updated_at_utc = ?
                            WHERE campaign_id = ? AND unit_id = ?
                            """,
                            (_utc_now_iso(), campaign_id, unit.unit_id),
                        )

                # Compute current deterministic idempotency key incorporating upstream artifact digests.
                idem_key = self._unit_cache_key(conn, spec, campaign_id, unit)

                if cur_state is UnitState.SUCCEEDED:
                    if self._unit_cache_hit(conn, campaign_id, urow, idem_key, cdir, quarantine=True):
                        next_seq, rec_warn = _append_receipt_honest(
                            cdir,
                            next_seq,
                            campaign_id=campaign_id,
                            event="unit_cache_hit",
                            stage_id=unit.stage_id,
                            unit_id=unit.unit_id,
                            from_state=UnitState.SUCCEEDED.value,
                            to_state=UnitState.SUCCEEDED.value,
                            idempotency_key=idem_key,
                        )
                        if rec_warn:
                            receipt_warnings.append(rec_warn)
                        continue
                    # Cache invalidated (param/upstream/artifact changed): reset to PENDING & execute.
                    with transaction(conn, mode="IMMEDIATE"):
                        conn.execute(
                            """
                            UPDATE work_units
                            SET state = 'PENDING', idempotency_key = ?,
                                max_attempts = MAX(max_attempts, attempt_count + 1),
                                updated_at_utc = ?
                            WHERE campaign_id = ? AND unit_id = ?
                            """,
                            (idem_key, _utc_now_iso(), campaign_id, unit.unit_id),
                        )
                elif str(urow["idempotency_key"]) != idem_key:
                    with transaction(conn, mode="IMMEDIATE"):
                        conn.execute(
                            "UPDATE work_units SET idempotency_key = ?, updated_at_utc = ? WHERE campaign_id = ? AND unit_id = ?",
                            (idem_key, _utc_now_iso(), campaign_id, unit.unit_id),
                        )

                # Execute unit with bounded retry loop for RETRYABLE_TRANSIENT faults.
                while True:
                    if _is_cancelled():
                        interrupted = True
                        break

                    fresh_urow = conn.execute(
                        "SELECT attempt_count, max_attempts FROM work_units WHERE campaign_id = ? AND unit_id = ?",
                        (campaign_id, unit.unit_id),
                    ).fetchone()
                    attempt_no = int(fresh_urow["attempt_count"]) + 1
                    max_attempts = int(fresh_urow["max_attempts"])
                    attempt_id = f"att_{attempt_no:04d}_{unit.unit_id}"
                    t0 = time.monotonic()
                    start_utc = _utc_now_iso()
                    stage_dir = gen_dir / unit.stage_id
                    work_dir = stage_dir / unit.unit_id
                    if (
                        spec.workflow_type in {WorkflowType.MODEL_CEILING, WorkflowType.MODEL_ADVISOR}
                        or unit.stage_id in {"primitive_fit", "sim_reconcile"}
                    ):
                        work_dir /= attempt_id
                    work_dir.mkdir(parents=True, exist_ok=True)

                    with transaction(conn, mode="IMMEDIATE"):
                        conn.execute(
                            """
                            UPDATE work_units
                            SET state = 'RUNNING', attempt_count = ?, updated_at_utc = ?
                            WHERE campaign_id = ? AND unit_id = ?
                            """,
                            (attempt_no, start_utc, campaign_id, unit.unit_id),
                        )
                        conn.execute(
                            """
                            UPDATE stages SET state = 'RUNNING', started_at_utc = COALESCE(started_at_utc, ?)
                            WHERE campaign_id = ? AND stage_id = ?
                            """,
                            (start_utc, campaign_id, unit.stage_id),
                        )
                        conn.execute(
                            """
                            INSERT INTO attempts (
                                attempt_id, campaign_id, unit_id, attempt_no, state,
                                submission_state, effect_state, controller_pid, controller_host,
                                controller_start_sig, remote_host, dfx_op_id, started_at_utc,
                                heartbeat_at_utc
                            ) VALUES (?, ?, ?, ?, 'RUNNING', 'not_sent', 'not_applied', ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                attempt_id,
                                campaign_id,
                                unit.unit_id,
                                attempt_no,
                                ctrl_pid,
                                ctrl_host,
                                ctrl_sig,
                                unit.target_host,
                                f"op_{uuid.uuid4().hex[:12]}",
                                start_utc,
                                start_utc,
                            ),
                        )
                    next_seq, rec_warn = _append_receipt_honest(
                        cdir,
                        next_seq,
                        campaign_id=campaign_id,
                        event="unit_started",
                        stage_id=unit.stage_id,
                        unit_id=unit.unit_id,
                        attempt_id=attempt_id,
                        from_state=UnitState.PENDING.value,
                        to_state=UnitState.RUNNING.value,
                        idempotency_key=idem_key,
                        submission_state="not_sent",
                        effect_state="not_applied",
                    )
                    if rec_warn:
                        receipt_warnings.append(rec_warn)

                    registered_arts: list[ArtifactRecord] = []
                    pre_dispatch_job_id: list[str | None] = [None]

                    def _on_pre_dispatch(
                        *,
                        remote_job_id: str | None = None,
                        metadata: Mapping[str, Any] | None = None,
                        remote_host: str | None = None,
                        lease_id: str | None = None,
                        fence_token: int | None = None,
                        _att_id: str = attempt_id,
                        _uid: str = unit.unit_id,
                        _sid: str = unit.stage_id,
                        _ikey: str = idem_key,
                        _job_slot: list[str | None] = pre_dispatch_job_id,
                    ) -> None:
                        nonlocal next_seq
                        _job_slot[0] = remote_job_id
                        ts_now = _utc_now_iso()
                        hint_json = (
                            canonical_bytes(_normalize_value(metadata, strip_volatile=False)).decode("ascii")
                            if metadata is not None
                            else None
                        )
                        with transaction(conn, mode="IMMEDIATE"):
                            conn.execute(
                                """
                                UPDATE attempts
                                SET submission_state = 'in_flight', remote_job_id = COALESCE(?, remote_job_id),
                                    remote_host = COALESCE(?, remote_host), lease_id = COALESCE(?, lease_id),
                                    fence_token = COALESCE(?, fence_token), heartbeat_at_utc = ?
                                WHERE attempt_id = ?
                                """,
                                (remote_job_id, remote_host, lease_id, fence_token, ts_now, _att_id),
                            )
                            if hint_json is not None:
                                conn.execute(
                                    "UPDATE work_units SET reconcile_hint_json = ?, updated_at_utc = ? WHERE campaign_id = ? AND unit_id = ?",
                                    (hint_json, ts_now, campaign_id, _uid),
                                )
                        next_seq, dispatch_warn = _append_receipt_honest(
                            cdir,
                            next_seq,
                            campaign_id=campaign_id,
                            event="unit_dispatched",
                            stage_id=_sid,
                            unit_id=_uid,
                            attempt_id=_att_id,
                            from_state=UnitState.RUNNING.value,
                            to_state=UnitState.RUNNING.value,
                            idempotency_key=_ikey,
                            submission_state="in_flight",
                            effect_state="not_applied",
                            remote_job_id=remote_job_id,
                            lease_id=lease_id,
                            fence_token=fence_token,
                            details=metadata,
                        )
                        if dispatch_warn:
                            receipt_warnings.append(dispatch_warn)

                    def _on_register_artifact(
                        *,
                        name: str,
                        path: str | Path,
                        kind: str = "artifact",
                        schema_version: str = "mindie-artifact/1",
                        location_type: Literal["local", "remote_ref"] = "local",
                        host_alias: str | None = None,
                        sha256: str | None = None,
                        size_bytes: int | None = None,
                        qualified: bool = True,
                        _att_id: str = attempt_id,
                        _uid: str = unit.unit_id,
                        _arts_sink: list[ArtifactRecord] = registered_arts,
                    ) -> ArtifactRecord:
                        raw_art = ArtifactRecord(
                            name=name,
                            path=str(path),
                            kind=kind,
                            schema_version=schema_version,
                            location_type=location_type,
                            host_alias=host_alias,
                            sha256=sha256,
                            size_bytes=0 if size_bytes is None else size_bytes,
                            generation=active_gen,
                            qualified=qualified,
                            unit_id=_uid,
                            attempt_id=_att_id,
                        )
                        sealed = _seal_artifact_record(
                            raw_art, unit_id=_uid, attempt_id=_att_id, generation=active_gen
                        )
                        _arts_sink.append(sealed)
                        return sealed

                    ctx = UnitContext(
                        campaign_id=campaign_id,
                        campaign_dir=cdir,
                        stage_dir=stage_dir,
                        work_dir=work_dir,
                        unit_spec=unit,
                        idempotency_key=idem_key,
                        attempt_no=attempt_no,
                        attempt_id=attempt_id,
                        generation=active_gen,
                        cancel_token=kernel_cancel_token,
                        _pre_dispatch_cb=_on_pre_dispatch,
                        _register_artifact_cb=_on_register_artifact,
                        _cancel_check_cb=_is_cancelled,
                    )

                    try:
                        result = executor(ctx)
                    except CampaignCancelledError as exc:
                        interrupted = True
                        result = UnitExecutionResult(
                            state=UnitState.FAILED_RETRYABLE,
                            failure_class=FailureClass.CANCELLED,
                            error_code="ABORTED",
                            message=str(exc),
                        )
                    except TimeoutError as exc:
                        result = UnitExecutionResult(
                            state=UnitState.FAILED_RETRYABLE,
                            failure_class=FailureClass.RETRYABLE_TRANSIENT,
                            error_code="UNIT_TIMEOUT",
                            message=f"{type(exc).__name__}: {exc}",
                        )
                    except Exception as exc:
                        result = UnitExecutionResult(
                            state=UnitState.FAILED_TERMINAL,
                            failure_class=FailureClass.TERMINAL_CONFIG,
                            error_code=exc.error_code if isinstance(exc, MindieCoreError) else type(exc).__name__,
                            message=str(exc),
                        )

                    duration_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
                    finish_utc = _utc_now_iso()

                    # Merge context-registered and result-returned artifacts (deduplicating by (name, path)).
                    merged_arts: list[ArtifactRecord] = []
                    seen_art_keys: set[tuple[str, str]] = set()
                    for candidate in (*registered_arts, *result.artifacts):
                        key_pair = (candidate.name, candidate.path)
                        if key_pair in seen_art_keys:
                            continue
                        seen_art_keys.add(key_pair)
                        merged_arts.append(
                            _seal_artifact_record(
                                candidate,
                                unit_id=unit.unit_id,
                                attempt_id=attempt_id,
                                generation=active_gen,
                            )
                        )

                    res_state = result.state
                    res_class = result.failure_class
                    if res_state is UnitState.UNKNOWN_EXTERNAL:
                        res_class = FailureClass.UNKNOWN_EXTERNAL
                        att_state = "UNKNOWN_EXTERNAL"
                        sub_state = "uncertain"
                        eff_state = "unknown"
                    elif res_state is UnitState.SUCCEEDED:
                        att_state = "ADOPTED_SUCCEEDED" if result.adopted else "SUCCEEDED"
                        sub_state = "committed"
                        eff_state = "completed"
                    elif res_state is UnitState.FAILED_RETRYABLE:
                        res_class = res_class or FailureClass.RETRYABLE_TRANSIENT
                        att_state = "FAILED_RETRYABLE"
                        sub_state = "committed" if pre_dispatch_job_id[0] else "not_sent"
                        eff_state = "failed"
                    elif res_state is UnitState.FAILED_TERMINAL:
                        res_class = res_class or FailureClass.TERMINAL_CONFIG
                        att_state = "FAILED_TERMINAL"
                        sub_state = "committed" if pre_dispatch_job_id[0] else "not_sent"
                        eff_state = "failed"
                    else:
                        att_state = "SUCCEEDED"
                        sub_state = "committed"
                        eff_state = "completed"

                    hint_json: str | None = None
                    if res_state is UnitState.UNKNOWN_EXTERNAL:
                        hint_obj = (
                            dict(result.reconcile_hint)
                            if result.reconcile_hint
                            else {
                                "unit_id": unit.unit_id,
                                "remote_job_id": result.remote_job_id or pre_dispatch_job_id[0],
                                "error_code": result.error_code or "UNKNOWN_EXTERNAL",
                            }
                        )
                        hint_json = canonical_bytes(_normalize_value(hint_obj, strip_volatile=False)).decode("ascii")

                    skip_reason = "executor_skipped" if res_state is UnitState.SKIPPED else None
                    thermal_int = None if result.thermal_valid is None else (1 if result.thermal_valid else 0)
                    eff_remote_job = result.remote_job_id or pre_dispatch_job_id[0]
                    domain = result.domain_result
                    summary_json = canonical_bytes(_normalize_value(result.summary, strip_volatile=False)).decode("ascii")

                    with transaction(conn, mode="IMMEDIATE"):
                        if res_state is UnitState.SUCCEEDED and merged_arts:
                            conn.execute(
                                """
                                UPDATE artifacts SET quarantined = 1
                                WHERE campaign_id = ? AND unit_id = ? AND quarantined = 0
                                  AND (attempt_id IS NULL OR attempt_id != ?)
                                """,
                                (campaign_id, unit.unit_id, attempt_id),
                            )
                        art_ids = _insert_artifacts(conn, campaign_id, merged_arts)
                        conn.execute(
                            """
                            UPDATE attempts
                            SET state = ?, submission_state = ?, effect_state = ?,
                                remote_job_id = COALESCE(?, remote_job_id),
                                finished_at_utc = ?, heartbeat_at_utc = ?, duration_ms = ?,
                                card_seconds = ?, exit_code = ?, error_code = ?,
                                error_message = ?, stderr_tail = ?, thermal_valid = ?
                            WHERE attempt_id = ?
                            """,
                            (
                                att_state,
                                sub_state,
                                eff_state,
                                eff_remote_job,
                                finish_utc,
                                finish_utc,
                                duration_ms,
                                result.card_seconds,
                                result.exit_code,
                                result.error_code,
                                result.message[:2048] if result.message else None,
                                result.stderr_tail[:4096] if result.stderr_tail else None,
                                thermal_int,
                                attempt_id,
                            ),
                        )
                        conn.execute(
                            """
                            UPDATE work_units
                            SET state = ?, skip_reason = COALESCE(?, skip_reason),
                                last_error_code = ?, last_error_class = ?, last_error_message = ?,
                                reconcile_hint_json = COALESCE(?, reconcile_hint_json),
                                result_summary_json = ?, domain_verdict = ?, domain_exit_code = ?, updated_at_utc = ?
                            WHERE campaign_id = ? AND unit_id = ?
                            """,
                            (
                                res_state.value,
                                skip_reason,
                                domain.error_code if domain else result.error_code,
                                res_class.value if res_class is not None else None,
                                (domain.message if domain else result.message)[:2048],
                                hint_json,
                                summary_json,
                                domain.verdict if domain else None,
                                domain.exit_code if domain else None,
                                finish_utc,
                                campaign_id,
                                unit.unit_id,
                            ),
                        )
                        conn.execute(
                            "UPDATE campaigns SET total_card_seconds = total_card_seconds + ?, updated_at_utc = ? WHERE campaign_id = ?",
                            (result.card_seconds, finish_utc, campaign_id),
                        )
                        self._sync_stage_state(conn, campaign_id, unit.stage_id)

                    next_seq, unit_rec_warn = _append_receipt_honest(
                        cdir,
                        next_seq,
                        campaign_id=campaign_id,
                        event="unit_finished",
                        stage_id=unit.stage_id,
                        unit_id=unit.unit_id,
                        attempt_id=attempt_id,
                        from_state=UnitState.RUNNING.value,
                        to_state=res_state.value,
                        idempotency_key=idem_key,
                        submission_state=sub_state,
                        effect_state=eff_state,
                        remote_job_id=eff_remote_job,
                        artifact_ids=art_ids,
                        details={"error_code": result.error_code, "adopted": result.adopted},
                    )
                    if unit_rec_warn:
                        receipt_warnings.append(unit_rec_warn)
                    unit_ckpt_warn = _write_checkpoint_mirror(conn, cdir, campaign_id)
                    if unit_ckpt_warn:
                        receipt_warnings.append(unit_ckpt_warn)

                    if _is_cancelled():
                        interrupted = True
                        break
                    if stop_event is not None and stop_event.is_set():
                        break

                    if res_state is UnitState.SUCCEEDED or res_state is UnitState.SKIPPED:
                        break

                    if res_state is UnitState.UNKNOWN_EXTERNAL:
                        # Halt immediately on UNKNOWN_EXTERNAL (Iron Rule #2).
                        break

                    if res_state is UnitState.FAILED_RETRYABLE:
                        if attempt_no < max_attempts and res_class is not FailureClass.CANCELLED:
                            continue
                        failure_count += 1
                        with transaction(conn, mode="IMMEDIATE"):
                            conn.execute(
                                "UPDATE campaigns SET failure_count = ?, updated_at_utc = ? WHERE campaign_id = ?",
                                (failure_count, _utc_now_iso(), campaign_id),
                            )
                        break

                    if res_state is UnitState.FAILED_TERMINAL:
                        failure_count += 1
                        with transaction(conn, mode="IMMEDIATE"):
                            conn.execute(
                                "UPDATE campaigns SET failure_count = ?, updated_at_utc = ? WHERE campaign_id = ?",
                                (failure_count, _utc_now_iso(), campaign_id),
                            )
                        if res_class is FailureClass.TERMINAL_OOM and spec.oom_prune_enabled:
                            next_seq, prune_warns = self._prune_oom_dominated_units(
                                conn, cdir, campaign_id, unit, next_seq
                            )
                            receipt_warnings.extend(prune_warns)
                        break

                if interrupted:
                    break

                # If an UNKNOWN_EXTERNAL unit was produced, stop dispatching further units immediately.
                unk_check = conn.execute(
                    "SELECT 1 FROM work_units WHERE campaign_id = ? AND state = 'UNKNOWN_EXTERNAL' LIMIT 1",
                    (campaign_id,),
                ).fetchone()
                if unk_check is not None:
                    break

            # Finalize stage and campaign states atomically (running optional publication inside lock first).
            self._sync_stage_states(conn, campaign_id)
            counts = _compute_counts(conn, campaign_id)
            cancel_req = _read_cancel_request(cdir)
            cooperative_abort_reason = (
                str(cancel_req.get("reason") or "aborted_by_user")
                if cancel_req is not None
                else None
            )
            if cooperative_abort_reason is not None:
                interrupted = True
                final_state = CampaignState.ABORTED
                final_exit = ExitCode.CANCELLED
            else:
                final_state = _derive_campaign_state(counts, interrupted=interrupted)
                final_exit = _exit_code_for_state(final_state, "INTERRUPTED" if interrupted else None)
            done_utc = _utc_now_iso()
            err_code: str | None = None
            err_msg: str | None = None
            if cooperative_abort_reason is not None:
                err_code = "ABORTED"
                err_msg = cooperative_abort_reason
            elif interrupted:
                err_code = "INTERRUPTED"
                err_msg = (
                    f"Campaign interrupted by signal {received_signal[-1]}"
                    if received_signal
                    else "Campaign interrupted by cancellation event"
                )
            elif final_state is CampaignState.NEEDS_RECONCILE:
                err_code = "UNKNOWN_EXTERNAL_RECONCILE_REQUIRED"
                err_msg = "One or more units require explicit external reconciliation."
            elif final_state is CampaignState.PARTIAL and failure_count >= effective_max_failures:
                err_code = "MAX_FAILURES_REACHED"
                err_msg = f"Stopped after reaching max_failures={effective_max_failures}."

            domain_row = conn.execute(
                """
                SELECT unit_id, domain_verdict, domain_exit_code, last_error_code, last_error_message
                FROM work_units
                WHERE campaign_id = ? AND domain_verdict IS NOT NULL
                  AND state IN ('SUCCEEDED', 'FAILED_RETRYABLE')
                ORDER BY (domain_verdict = 'partial') DESC, (domain_verdict = 'ok') DESC, unit_order DESC LIMIT 1
                """,
                (campaign_id,),
            ).fetchone()
            if interrupted or final_state in {CampaignState.FAILED, CampaignState.NEEDS_RECONCILE}:
                domain_row = None
            domain_verdict = domain_row["domain_verdict"] if domain_row else None
            domain_exit = domain_row["domain_exit_code"] if domain_row else None
            if final_state is CampaignState.PARTIAL and domain_verdict != DomainVerdict.PARTIAL:
                domain_row = domain_verdict = domain_exit = None
            if domain_exit is not None:
                final_exit = ExitCode(domain_exit)
                err_code = domain_row["last_error_code"]
                err_msg = domain_row["last_error_message"]
            elif not interrupted and final_state is not CampaignState.SUCCEEDED:
                failure = conn.execute(
                    """
                    SELECT last_error_code, last_error_message FROM work_units
                    WHERE campaign_id = ? AND state IN ('FAILED_TERMINAL', 'FAILED_RETRYABLE')
                    ORDER BY state = 'FAILED_TERMINAL' DESC, unit_order LIMIT 1
                    """,
                    (campaign_id,),
                ).fetchone()
                if failure and final_state is not CampaignState.NEEDS_RECONCILE:
                    err_code, err_msg = failure

            hook_artifacts: tuple[ArtifactRecord, ...] = ()
            if before_finalize_hook is not None and not interrupted:
                try:
                    hook_artifacts = tuple(before_finalize_hook(conn, cdir, final_state, counts) or ())
                except TimeoutError:
                    raise
                except (MindieCoreError, OSError, ValueError, sqlite3.Error) as hook_exc:
                    hook_code = str(getattr(hook_exc, "error_code", None) or type(hook_exc).__name__)
                    hook_msg = str(hook_exc)[:2048]
                    with transaction(conn, mode="IMMEDIATE"):
                        conn.execute(
                            """
                            UPDATE campaigns
                            SET state = 'FAILED', updated_at_utc = ?, finished_at_utc = ?,
                                last_error_code = ?, last_error_message = ?
                            WHERE campaign_id = ?
                            """,
                            (done_utc, done_utc, hook_code, hook_msg, campaign_id),
                        )
                    _write_checkpoint_mirror(conn, cdir, campaign_id)
                    raise

            with transaction(conn, mode="IMMEDIATE"):
                if hook_artifacts:
                    for h_art in hook_artifacts:
                        conn.execute(
                            """
                            UPDATE artifacts SET quarantined = 1
                            WHERE campaign_id = ? AND unit_id IS NULL AND kind = ? AND quarantined = 0
                            """,
                            (campaign_id, h_art.kind),
                        )
                    _insert_artifacts(conn, campaign_id, hook_artifacts)
                domain_artifact = None
                if domain_row:
                    art = conn.execute(
                        """
                        SELECT sha256 FROM artifacts WHERE campaign_id = ? AND quarantined = 0
                          AND (kind = 'ceiling_report' OR (unit_id = ? AND kind IN ('advisor_report', 'ceiling_cell')))
                        ORDER BY unit_id IS NOT NULL LIMIT 1
                        """,
                        (campaign_id, domain_row["unit_id"]),
                    ).fetchone()
                    domain_artifact = art[0] if art else None
                conn.execute(
                    """
                    UPDATE campaigns
                    SET state = ?, updated_at_utc = ?,
                        finished_at_utc = CASE WHEN ? IN ('SUCCEEDED', 'FAILED', 'ABORTED') THEN ? ELSE finished_at_utc END,
                        last_error_code = ?, last_error_message = ?, domain_verdict = ?,
                        domain_exit_code = ?, domain_artifact_sha256 = ?, active_controller_pid = NULL
                    WHERE campaign_id = ?
                    """,
                    (final_state.value, done_utc, final_state.value, done_utc, err_code, err_msg,
                     domain_verdict, domain_exit, domain_artifact, campaign_id),
                )
            if cooperative_abort_reason is not None:
                _clear_cancel_request(cdir)

            pinned_after = self._collect_live_artifact_generations(conn, campaign_id, cdir) | {active_gen}
            enforce_generation_retention(cdir, keep=2, pinned_generations=pinned_after)

            fin_event = (
                "campaign_aborted"
                if cooperative_abort_reason is not None
                else ("campaign_interrupted" if interrupted else "campaign_finished")
            )
            fin_details: dict[str, Any] = {"exit_code": int(final_exit), "counts": counts}
            if cooperative_abort_reason is not None:
                fin_details["reason"] = cooperative_abort_reason
            next_seq, fin_rec_warn = _append_receipt_honest(
                cdir,
                next_seq,
                campaign_id=campaign_id,
                event=fin_event,
                from_state=CampaignState.RUNNING.value,
                to_state=final_state.value,
                details=fin_details,
            )
            if fin_rec_warn:
                receipt_warnings.append(fin_rec_warn)
            ckpt_warn = _write_checkpoint_mirror(conn, cdir, campaign_id)
            pre_sum_warn = _merge_warnings(*receipt_warnings, ckpt_warn)
            summary = _load_campaign_summary_from_conn(
                conn,
                cdir,
                receipt_warning=pre_sum_warn,
                receipt_unconfirmed=pre_sum_warn is not None,
                override_exit_code=final_exit,
            )
            assert summary is not None
            sum_path, sum_warn = _write_final_summary(summary, cdir, extra_out_path=opts.out_path)
            merged_warn = _merge_warnings(pre_sum_warn, sum_warn)
            return replace(
                summary, summary_path=sum_path or summary.summary_path,
                receipt_warning=merged_warn, receipt_unconfirmed=merged_warn is not None,
            )
        finally:
            if gen_lease is not None:
                gen_lease.close()
            if conn is not None:
                conn.close()
            if lock_cm is not None:
                lock_cm.__exit__(None, None, None)
            for sig_num, old_handler in prev_handlers.items():
                signal.signal(sig_num, old_handler)


_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:[\\/]")
_REMOTE_HOST_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*$")


@dataclass(frozen=True, slots=True)
class ValidatedModelTarget:
    """Result of shared model identifier/path validation across workflows."""

    raw_model: str
    source_kind: Literal[
        "local_dir",
        "local_file",
        "remote_path",
        "catalog",
        "unverified_identifier",
    ]
    resolved_path: Path | None = None
    remote_host: str | None = None
    remote_path: str | None = None
    catalog_entry: Mapping[str, Any] | None = None


def _default_model_validation_error(
    message: str,
    *,
    error_code: str,
    remediation: str | None = None,
) -> CampaignError:
    return CampaignError(
        message,
        error_code=error_code,
        remediation=remediation,
        reportable=False,
        exit_code=ExitCode.USAGE_ERROR,
    )


def _load_model_catalog_rows() -> list[dict[str, Any]]:
    """Lazily read catalog entries via `sim_bridge` without hard-requiring sim at import time."""
    try:
        bridge = importlib.import_module("mindie_agent.integrations.sim_adapter")
        fn = getattr(bridge, "list_sim_catalog_model_identities", None) or getattr(bridge, "list_sim_catalog_models", None)
        if callable(fn):
            rows = fn()
            return [dict(row) for row in rows if isinstance(row, Mapping)]
    except TimeoutError:
        raise
    except (ImportError, MindieCoreError, AttributeError, ValueError, RuntimeError, OSError) as exc:
        _LOGGER.debug("Model catalog lookup unavailable: %s", exc)
    return []


def _parse_inline_remote_model_spec(raw_str: str) -> tuple[str, str] | None:
    """Detect `host:/remote/path` (or `user@host:~/...`, `host:./...`) while excluding Windows drives."""
    if (
        ":" not in raw_str
        or _WIN_DRIVE_PREFIX_RE.match(raw_str)
        or raw_str.startswith(("/", "./", "../", "~", "\\"))
    ):
        return None
    r_host, r_path = raw_str.split(":", 1)
    if not r_host or not r_path:
        return None
    if _REMOTE_HOST_TOKEN_RE.fullmatch(r_host) and r_path.startswith(("/", "~/", "./", "../")):
        return r_host, r_path
    return None


def validate_workflow_model_target(
    model: str | Path,
    *,
    host: str | None = None,
    allow_unverified_model: bool = False,
    catalog_rows: Sequence[Mapping[str, Any]] | None = None,
    error_factory: Callable[..., Exception] | None = None,
) -> ValidatedModelTarget:
    """Validate `--model` across `model-ceiling` and `model-advisor` (including analytical modes).

    Accepts:
    - Existing local file or directory (`config.json`, `model_blueprint.v1.json`, checkpoint dir)
    - Remote specs via explicit `host` or inline `host:/path` (and `host:~/path`, `host:./path`)
    - Registered catalog model IDs (case-insensitive key/name/alias match)
    - Arbitrary bare identifiers ONLY when `allow_unverified_model=True`

    Rejects nonexistent explicit paths (`MODEL_PATH_NOT_FOUND`, rc=2) and unknown bare model
    identifiers (`INVALID_ARGUMENTS`, rc=2) fail-closed with zero disk writes.
    """
    make_err = error_factory or _default_model_validation_error
    raw_str = str(model).strip()
    if not raw_str:
        raise make_err(
            "Target --model must be non-empty.",
            error_code="INVALID_ARGUMENTS",
            remediation="Pass a catalog model ID from `mindie sim catalog`, an existing local path, or `host:/path`.",
        )

    clean_host = host.strip() if isinstance(host, str) and host.strip() else None
    if clean_host is not None:
        return ValidatedModelTarget(
            raw_model=raw_str,
            source_kind="remote_path",
            remote_host=clean_host,
            remote_path=raw_str,
        )

    inline_remote = _parse_inline_remote_model_spec(raw_str)
    if inline_remote is not None:
        return ValidatedModelTarget(
            raw_model=raw_str,
            source_kind="remote_path",
            remote_host=inline_remote[0],
            remote_path=inline_remote[1],
        )

    candidate = Path(raw_str).expanduser()
    try:
        exists = candidate.exists()
    except TimeoutError:
        raise
    except OSError as exc:
        raise make_err(
            f"Unable to access model path {raw_str!r}: {exc}",
            error_code="INVALID_ARGUMENTS",
            remediation="Provide a readable local checkpoint path, remote `host:/path`, or catalog model ID.",
        ) from exc

    if exists:
        kind: Literal["local_dir", "local_file"] = "local_dir" if candidate.is_dir() else "local_file"
        return ValidatedModelTarget(
            raw_model=raw_str,
            source_kind=kind,
            resolved_path=candidate,
        )

    looks_like_path = isinstance(model, Path) or (
        raw_str.startswith(("/", "./", "../", "~", "\\"))
        or bool(_WIN_DRIVE_PREFIX_RE.match(raw_str))
        or raw_str.endswith(".json")
    )
    if looks_like_path:
        raise make_err(
            f"Model path does not exist: {raw_str}",
            error_code="MODEL_PATH_NOT_FOUND",
            remediation="Provide an existing checkpoint dir, model_blueprint.v1.json, config.json, remote `host:/path`, or catalog model ID.",
        )

    rows = list(catalog_rows) if catalog_rows is not None else _load_model_catalog_rows()
    low_id = raw_str.lower()
    canonical_keys: list[str] = []
    all_lookup_names: list[str] = []
    for row in rows:
        key_raw = str(row.get("key") or row.get("name") or "").strip()
        if not key_raw:
            continue
        canonical_keys.append(key_raw)
        all_lookup_names.append(key_raw)
        aliases = [str(a).strip() for a in (row.get("aliases") or ()) if str(a).strip()]
        all_lookup_names.extend(aliases)
        if key_raw.lower() == low_id or low_id in {a.lower() for a in aliases}:
            return ValidatedModelTarget(
                raw_model=raw_str,
                source_kind="catalog",
                catalog_entry=row,
            )

    if allow_unverified_model:
        return ValidatedModelTarget(
            raw_model=raw_str,
            source_kind="unverified_identifier",
        )

    suggestions = difflib.get_close_matches(raw_str, all_lookup_names, n=5, cutoff=0.45)
    if not suggestions and all_lookup_names:
        lower_map = {n.lower(): n for n in all_lookup_names}
        close_low = difflib.get_close_matches(low_id, list(lower_map.keys()), n=5, cutoff=0.45)
        suggestions = [lower_map[c] for c in close_low]
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    sample_hint = f" Examples: {', '.join(canonical_keys[:6])}." if canonical_keys and not suggestions else ""
    raise make_err(
        f"Unknown catalog model ID {raw_str!r}.{hint}{sample_hint}",
        error_code="INVALID_ARGUMENTS",
        remediation=(
            "Pass a valid catalog model ID from `mindie sim catalog`, an existing local "
            "checkpoint/config/blueprint path, a remote `host:/path`, or opt in explicitly with "
            "`--allow-unverified-model`."
        ),
    )
