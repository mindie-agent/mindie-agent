# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen data contracts, enums, protocols, and error hierarchy for mindie_agent.remote.

[Invariants] Zero runtime I/O; depends only on stdlib and mindie_agent.core.api; all boundary DTOs
are @dataclass(frozen=True, slots=True) making illegal state combinations unrepresentable.
[Timeouts & Locks] Pure type module; defines canonical timeout/limit constants only.
[Side-Effect Policy] None (pure declarative types and constants).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from mindie_agent.core.api import OutcomeState, SubmissionState

# ---------------------------------------------------------------------------
# Canonical protocol & resource constants (SSOT for client + remote payloads)
# ---------------------------------------------------------------------------
RPC_WIRE_MAGIC: bytes = b"MDRP"
RPC_WIRE_VERSION: int = 2
RPC_MAX_FRAME_PAYLOAD: int = 36 * 1024 * 1024  # 36 MiB (32 MiB patch/write + JSON meta)
RPC_POOL_LIMIT: int = 32
RPC_POOL_IDLE_TTL_S: float = 300.0
RPC_SOURCE_CACHE_LIMIT: int = 32

TIER_BYTES_THRESHOLD: int = 4 * 1024 * 1024  # 4 MiB golden tier boundary
MAX_READ_BYTES_CAP: int = 32 * 1024 * 1024  # 32 MiB binary read ceiling
MAX_EDIT_FILE_BYTES: int = 16 * 1024 * 1024  # 16 MiB edit ceiling
MAX_PATCH_SNAPSHOT_BYTES: int = 32 * 1024 * 1024  # 32 MiB apply_patch snapshot ceiling
MAX_RUN_CAPTURE_BYTES: int = 16 * 1024 * 1024  # 16 MiB one-shot capture ceiling
MAX_UNIFIED_DIFF_BYTES: int = 12 * 1024  # 12 KiB diff response ceiling

ARTIFACT_CHUNK_BYTES: int = 256 * 1024  # 256 KiB unified stream chunk
ARTIFACT_FAST_MAX_BYTES: int = 4 * 1024 * 1024
ARTIFACT_FAST_MAX_FILES: int = 16
STREAM_HASH_CHUNK_BYTES: int = 64 * 1024  # 64 KiB streaming hash / scan

CONTAINER_ID_CACHE_TTL_S: float = 12.0  # Strictly within [10.0, 15.0]s
LOCK_BUCKET_COUNT: int = 64  # bucket-00.lock .. bucket-63.lock (never unlinked)

SUBREAPER_FAST_RING_BYTES: int = 256 * 1024  # Per-stream in-memory preview before promotion
SUBREAPER_CAPPED_LOG_BYTES: int = 256 * 1024 * 1024  # 256 MiB total = 2 * 128 MiB segments
SUBREAPER_SEGMENT_BYTES: int = 128 * 1024 * 1024
SUBREAPER_IDLE_EXIT_S: float = 300.0
SUBREAPER_STOP_GRACE_S: float = 10.0
SUBREAPER_STOP_DRAIN_S: float = 15.0  # Must satisfy STOP_DRAIN >= STOP_GRACE + 3.0
SUBREAPER_EXIT_HOOK_TIMEOUT_MS: int = 15000  # >= 8.0s (npu-smi) + 3.0s (ss) + 4.0s grace
SUBREAPER_HEARTBEAT_INTERVAL_S: float = 30.0

PREVIEW_HEAD_BYTES: int = 16 * 1024
PREVIEW_TAIL_BYTES: int = 32 * 1024

IMAGE_DEFAULT_MAX_EDGE: int = 1568
IMAGE_MAX_PIXELS: int = 50_000_000

MAX_SHELL_NESTING: int = 4
REMOTE_DEV_JOB_TOKEN_ENV: str = "REMOTE_DEV_JOB_TOKEN"


# ---------------------------------------------------------------------------
# Enums & Literal aliases
# ---------------------------------------------------------------------------
class RpcStreamType(IntEnum):
    """Exact 1-byte wire StreamType for the MDRP v2 full-duplex framing protocol."""

    RPC_REQ = 0x01
    RPC_RESP = 0x02
    RPC_BIN = 0x03
    CTRL_CANCEL = 0x04
    EVENT_WAKE = 0x05


class RpcFrameFlags(IntEnum):
    """2-byte bitmask flags carried in the 20-byte MDRP v2 header."""

    NONE = 0x0000
    LANE_CONTROL = 0x0001
    BINARY_SPLIT = 0x0002  # Payload = [4B meta_len][meta_json][raw_bytes]
    END_OF_STREAM = 0x0004
    COMPRESSED_ZLIB = 0x0008


class WriteMode(StrEnum):
    """Mutually exclusive write mode eliminating overwrite+append illegal states."""

    OVERWRITE = "overwrite"
    CREATE_ONLY = "create_only"
    APPEND = "append"


class GrepOutputMode(StrEnum):
    CONTENT = "content"
    FILES = "files"
    COUNT = "count"


class JobAction(StrEnum):
    STATUS = "status"
    OUTPUT = "output"
    WAIT = "wait"
    STDIN = "stdin"
    STOP = "stop"
    LIST = "list"


class JobLifecycleState(StrEnum):
    PREPARED = "prepared"
    RUNNING = "running"
    STOPPING = "stopping"
    COMPLETED = "completed"
    FAILED = "failed"
    KILLED = "killed"
    STALE = "stale"
    UNKNOWN = "unknown"


class DangerCategory(StrEnum):
    NPU_RESET = "npu_reset"
    SHUTDOWN = "shutdown"
    REBOOT = "reboot"
    DISK_FORMAT = "disk_format"


class ContainerMode(StrEnum):
    NONE = "none"
    DOCKER_EXEC = "docker_exec"
    SSH = "ssh"


# ---------------------------------------------------------------------------
# 15 Frozen Core Dataclass Contracts
# ---------------------------------------------------------------------------
SshRouteKey = tuple[str, str | None, str | None]
RpcPoolKey = tuple[str, int, str, str, str | None, SshRouteKey, str, str | None]


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Resolved immutable execution endpoint from single `target` + machines.json / ssh_config."""

    host: str
    port: int
    user: str
    alias: str | None = None
    auth_ref: str | None = None
    identity_file: str | None = None
    container_mode: ContainerMode = ContainerMode.NONE
    container_name: str | None = None
    container_id: str | None = None  # Strictly 64 lowercase hex chars when pinned
    root: str | None = None  # Absolute path boundary; None means unrestricted
    cwd: str | None = None  # Absolute working directory override from target:<cwd>
    runtime_env_file: str | None = None  # Sourced via `. <file>` in same shell
    machine_type: str | None = None  # A2 / A3 / A5 / 310P (metadata from machines.json)
    default_python: str | None = None
    source: Literal["explicit", "machines_json", "ssh_config", "resolver"] = "explicit"
    proxy_jump: str | None = None
    effective_host: str | None = None
    config_proxy_jump: str | None = None
    proxy_command: str | None = None
    ssh_config_file: str | None = None

    @property
    def ssh_token(self) -> str:
        return self.alias if self.source == "ssh_config" and self.alias else self.host

    @property
    def route_key(self) -> SshRouteKey:
        return (self.effective_host or self.host, self.proxy_jump or self.config_proxy_jump, self.proxy_command)

    def pool_key(self, auth_identity_hash: str) -> RpcPoolKey:
        """Canonical 32-slot RpcConnection pool key (explicitly excludes repair_allowed())."""
        return (
            self.host, self.port, self.user, auth_identity_hash, self.container_id,
            self.route_key, self.ssh_token, self.ssh_config_file,
        )


@dataclass(frozen=True, slots=True)
class AuthProfile:
    """Non-sensitive shared SSH authentication profile persisted under ~/.mindie/ssh/."""

    auth_id: str  # ssh-<sha256(host,port,user)[:24]>
    host: str
    port: int
    user: str
    identity_file: str  # Default ~/.mindie/ssh/keys/id_ed25519
    identity_sha256: str  # Fingerprint hash used in pool_key & mux ControlPath
    fallback_mode: Literal["none", "env", "auto_repair"] = "none"
    password_env_var: str | None = None  # Populated only when fallback_mode == "env"
    has_stored_secret: bool = False  # True ONLY when explicit --auto-repair retained secret
    verified_at: str | None = None  # ISO-8601 UTC timestamp of last verified BatchMode=yes
    known_hosts_policy: Literal["accept-new"] = "accept-new"


@dataclass(frozen=True, slots=True)
class RpcFrame:
    """In-memory representation of a single MDRP v2 binary wire frame."""

    stream_type: RpcStreamType
    req_id: int
    payload: bytes
    flags: int = RpcFrameFlags.NONE
    version: int = RPC_WIRE_VERSION
    magic: bytes = RPC_WIRE_MAGIC


@dataclass(frozen=True, slots=True)
class RpcResponse:
    """Decoded response from remote rpc_worker (supports 1 RTT raw binary payload <= 4 MiB)."""

    req_id: int
    ok: bool
    result: dict[str, Any] = field(default_factory=dict)
    binary_data: bytes = b""  # Non-empty for RPC_BIN responses (<= 4 MiB raw, zero Base64)
    error_code: str | None = None
    error_message: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)
    submission_state: SubmissionState = SubmissionState.COMMITTED
    duration_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ReadLedgerEntry:
    """Compact local read ledger entry supporting 4 MiB dual-tier optimistic concurrency."""

    endpoint_key: str  # "<host>:<port>:<user>:<container_id_or_host>"
    path: str  # Normalized absolute remote path
    size: int
    ino: int
    mtime_ns: int
    sha256: str | None  # Populated iff size <= 4 MiB (single-pass streamed)
    recorded_at: float  # Wall-clock epoch seconds for 7-day lazy retention


@dataclass(frozen=True, slots=True)
class LeaseAttachment:
    """Coordinator HostQueue lease attachment forwarded to remote subreaper_daemon (Gap #3)."""

    host_queue_script: str
    host_state_dir: str
    db_path: str
    lease_id: str
    coordination_epoch: str
    fence_token: int
    protocol_version: int = 2
    heartbeat_interval_s: float = 30.0
    service_ports: tuple[int, ...] = ()
    allow_external_busy: bool = False
    stop_grace_s: int = 10
    stop_drain_s: int = 15  # Invariant: stop_drain_s >= stop_grace_s + 3
    expected_phy_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SubreaperExitHook:
    """Declarative offline-safe exit hook executed on-host after 100% descendant drain."""

    hook_id: str
    kind: Literal["hostqueue_release"]
    db_path: str
    lease_id: str
    coordination_epoch: str
    fence_token: int
    host_queue_script: str | None = None
    quiet: bool = True
    timeout_ms: int = SUBREAPER_EXIT_HOOK_TIMEOUT_MS


@dataclass(frozen=True, slots=True)
class SubreaperStartSpec:
    """Complete launch specification sent over local UDS to remote subreaper_daemon."""

    job_id: str
    command: str
    cwd: str
    yield_ms: int = 30_000  # 0 => immediate background promotion
    timeout_ms: int | None = None  # Optional hard kill deadline on remote
    tty: bool = False
    interactive: bool = False
    runtime_env_file: str | None = None
    extra_env: tuple[tuple[str, str], ...] = ()
    max_log_bytes: int = SUBREAPER_CAPPED_LOG_BYTES
    gated: bool = False  # True => two-phase prepare/go
    gate_deadline_s: float = 120.0
    lease_attachment: LeaseAttachment | None = None
    exit_hooks: tuple[SubreaperExitHook, ...] = ()
    description: str | None = None
    container_name: str | None = None
    container_id: str | None = None
    container_cwd: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteJobState:
    """Authoritative snapshot of a remote job managed by subreaper_daemon."""

    job_id: str
    target_key: str
    state: JobLifecycleState
    exit_code: int | None = None
    pid: int | None = None
    start_ticks: int | None = None
    boot_id: str | None = None
    job_token: str | None = None
    promoted_to_disk: bool = False
    tty: bool = False
    has_stdin_fifo: bool = False
    stdout_logical_bytes: int = 0
    stderr_logical_bytes: int = 0
    stdout_truncated_head_bytes: int = 0
    stderr_truncated_head_bytes: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    stale_warning: str | None = None
    exit_hooks_receipt: dict[str, Any] | None = None
    drained_clean: bool | None = None
    lease_error: str | None = None
    lease_heartbeat_error: str | None = None


@dataclass(frozen=True, slots=True)
class JobOutputChunk:
    """Honest incremental or bounded head/tail preview chunk from CappedLog / FastLane."""

    job_id: str
    state: JobLifecycleState
    stdout: str
    stderr: str
    cursor: int  # Next logical byte offset for incremental consumption
    eof: bool
    truncated: bool  # True if ring head dropped OR middle preview elided
    truncated_head_bytes: int = 0
    preview_omitted_bytes: int = 0
    exit_code: int | None = None
    filter_applied: str | None = None
    stderr_cursor: int | None = None
    drained_clean: bool | None = None
    exit_hooks_receipt: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CommandPolicyVerdict:
    """Result of pure-memory <0.2ms lexical destructive command check."""

    allowed: bool
    requires_confirm: bool
    category: DangerCategory | None = None
    matched_rule: str | None = None
    matched_command: str | None = None
    reason: str | None = None
    elapsed_us: float = 0.0


@dataclass(frozen=True, slots=True)
class ArtifactEntry:
    """Single file or in-root symlink entry produced by streaming artifact_manifest."""

    rel_path: str  # POSIX relative path under artifact root
    size: int
    sha256: str
    mode: int
    mtime_ns: int
    is_symlink: bool = False
    symlink_target: str | None = None  # Resolved relative target inside root


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Streaming manifest of a remote or local directory/file artifact (INV-REM-08)."""

    root_path: str
    entries: tuple[ArtifactEntry, ...]
    total_bytes: int
    skipped_count: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteProbeResult:
    """Result of 4-way concurrent early-stop import-free Python & environment discovery."""

    target_key: str
    status: Literal["selected", "ambiguous", "unavailable", "incomplete"]
    selected_python: str | None
    python_version: str | None
    editable_roots: tuple[tuple[str, str], ...] = ()  # ((dist_name, source_root), ...)
    candidates: tuple[dict[str, Any], ...] = ()
    os_release: str | None = None
    arch: str | None = None
    hostname: str | None = None
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class SshDiagnoseReport:
    """Two-stage read-only SSH connection latency & fault breakdown (zero business replay)."""

    target_key: str
    stage1_mux_ok: bool
    stage2_direct_ok: bool | None  # None when stage 1 succeeded
    tcp_connected: bool
    authenticated: bool
    tcp_ms: float | None = None
    auth_ms: float | None = None
    remote_execution_ms: float | None = None
    unattributed_ssh_ms: float | None = None
    total_ms: float = 0.0
    redacted_verbose_tail: tuple[str, ...] = ()
    diagnosis: str = ""
    recommended_action: str | None = None


# ---------------------------------------------------------------------------
# Canonical 9-Op Typed Inputs (aligned 1:1 with stage3-system-srs.md §2.2 & §4.1)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EditHunk:
    old_string: str
    new_string: str
    replace_all: bool = False
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True, slots=True)
class ImageRegion:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class RemoteReadRequest:
    path: str
    target: str | None = None
    offset: int = 1  # 1-based positive OR negative tail lines
    limit: int = 200
    max_chars: int | None = None
    byte_offset: int | None = None
    max_bytes: int | None = None
    max_edge: int = IMAGE_DEFAULT_MAX_EDGE
    region: ImageRegion | None = None


@dataclass(frozen=True, slots=True)
class RemoteWriteRequest:
    path: str
    content: str
    target: str | None = None
    mode: WriteMode = WriteMode.OVERWRITE
    create_dirs: bool = True
    require_prior_read: bool = False
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteEditRequest:
    path: str
    target: str | None = None
    old_string: str | None = None
    new_string: str | None = None
    replace_all: bool = False
    edits: tuple[EditHunk, ...] = ()
    start_line: int | None = None
    end_line: int | None = None
    normalize_crlf: bool = True
    require_prior_read: bool = False
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteApplyPatchRequest:
    patch: str
    target: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteGlobRequest:
    pattern: str
    target: str | None = None
    path: str | None = None
    limit: int = 100
    offset: int = 0
    respect_gitignore: bool = True
    excludes: tuple[str, ...] = ()
    max_depth: int | None = None
    entry_type: Literal["file", "dir", "any"] = "any"
    hidden: bool = False
    include_sensitive: bool = False
    extensions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteGrepRequest:
    pattern: str
    target: str | None = None
    path: str | None = None
    glob: str | None = None
    output_mode: GrepOutputMode = GrepOutputMode.CONTENT
    case_insensitive: bool = False
    fixed_strings: bool = False
    context_lines: int = 0
    context_before: int | None = None
    context_after: int | None = None
    hidden: bool = False
    include_sensitive: bool = False
    sort_by_mtime: bool = False
    limit: int = 200
    offset: int = 0
    includes: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    respect_gitignore: bool = True


@dataclass(frozen=True, slots=True)
class RemoteLsRequest:
    target: str | None = None
    path: str | None = None
    all: bool = False
    max_depth: int = 1
    limit: int = 200
    ignore_globs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteBashRequest:
    command: str
    target: str | None = None
    cwd: str | None = None
    yield_ms: int = 30_000  # 0 => immediate background
    timeout_ms: int | None = None  # Optional hard kill ceiling
    tty: bool = False
    interactive: bool = False
    confirm: bool = False
    description: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteJobRequest:
    action: JobAction
    target: str | TargetSpec | None = None
    job_id: str | None = None
    wait_ms: int = 0  # >0 => event-driven SupervisorWakeup long wait
    cursor: int | None = None
    stderr_cursor: int | None = None
    tail_lines: int | None = None
    chars: str | None = None
    eof: bool = False
    filter: str | None = None
    full: bool = False
    confirm: bool = False
    grace_ms: int | None = None
    active_only: bool = True


# ---------------------------------------------------------------------------
# Typed Extension Protocol & Structured Error Hierarchy
# ---------------------------------------------------------------------------
@runtime_checkable
class TargetResolver(Protocol):
    """Static typed in-process endpoint resolver (replaces dynamic REMOTE_DEV_RESOLVERS)."""

    def resolve(self, raw_target: str) -> TargetSpec | None: ...


class RemoteError(Exception):
    """Base structured error with honest submission_state and optional input_repair."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        outcome: OutcomeState = OutcomeState.FAILED,
        submission_state: SubmissionState = SubmissionState.NOT_SENT,
        details: dict[str, Any] | None = None,
        input_repair: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.outcome = outcome
        self.submission_state = submission_state
        self.details = details or {}
        self.input_repair = input_repair


class AuthError(RemoteError):
    """Authentication failure carrying strictly redacted safe_auth_error_details."""


class PathPolicyError(RemoteError):
    """Path escape, relative path rejection, dangling symlink, or symlink write rejection."""


class CommandPolicyError(RemoteError):
    """Destructive command rejected by pure-memory lexical command_policy."""


class ContainerPinnedError(RemoteError):
    """Pinned 64-hex container ID vanished/stopped; silent re-inspect/replay forbidden."""


class RpcProtocolError(RemoteError):
    """MDRP v2 wire framing violation, bad magic, or payload ceiling exceeded."""


class UncertainSubmissionError(RemoteError):
    """External side effect may have committed; automatic retry strictly forbidden."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            outcome=OutcomeState.UNKNOWN,
            submission_state=SubmissionState.UNCERTAIN,
            details=details,
        )
