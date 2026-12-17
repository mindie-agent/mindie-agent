# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen contracts for the MindIE Agent MCP gateway and 5-family pure adapters.

[Role] Define all immutable data contracts and Protocols crossing the MCP boundary:
host session identity, tool metadata, canonical KernelOp/KernelResult unions,
pure HarnessAdapter Protocol, and KernelExecutor dependency-injection boundary.
[Invariants] Zero runtime I/O, zero mutable globals, zero upward imports into
remote/knowledge/install; illegal parameter states (e.g. overwrite+append) are
unrepresentable in KernelOp types.
[Timeouts & Locks] Type declarations only; no locks or blocking waits.
[Side-Effect Policy] Pure type definitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

from mindie_agent.core.api import (
    DegradedReason,
    EffectState,
    InputRepairHint,
    OutcomeState,
    RequestContext,
    SubmissionState,
)

# ---------------------------------------------------------------------------
# 1. Host Identity, Adapter Family & Surface Enums
# ---------------------------------------------------------------------------

ExplicitHostId: TypeAlias = Literal[
    "codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode"
]
HostId: TypeAlias = Literal[
    "codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode", "unknown"
]
AdapterFamily: TypeAlias = Literal[
    "canonical", "claude_wb", "agy", "codex", "kimi"
]
DialectVariant: TypeAlias = Literal[
    "canonical", "opencode", "dsh", "omp", "cc", "wb", "zcode", "agy", "codex", "kimi"
]
SurfaceMode: TypeAlias = Literal[
    "all",
    "remote",
    "kb",
    "workflow",
    "all,workflow",
    "remote,workflow",
    "kb,workflow",
]
ResolutionSource: TypeAlias = Literal["cli_flag", "client_info", "fallback"]
LaneKind: TypeAlias = Literal["read", "mut"]

WriteMode: TypeAlias = Literal["overwrite", "create_only", "append"]
GrepOutputMode: TypeAlias = Literal["content", "files", "count"]
JobAction: TypeAlias = Literal["status", "output", "wait", "stdin", "stop", "list"]
AdminAction: TypeAlias = Literal["probe", "auth_status", "artifact_pull", "artifact_push"]
KbIntent: TypeAlias = Literal["apply", "reference"]
KbMode: TypeAlias = Literal["reuse", "explore"]
EntryType: TypeAlias = Literal["file", "directory", "any"]


@dataclass(frozen=True, slots=True)
class ResolvedHostSession:
    """Immutable session identity frozen during MCP `initialize` (never mutated)."""

    host_id: HostId
    family: AdapterFamily
    dialect: DialectVariant
    resolution_source: ResolutionSource
    client_name: str | None
    client_version: str | None
    protocol_version: str
    surface: SurfaceMode
    expose_admin: bool
    conn_id: str
    default_session_id: str  # Deterministic: f"{host_id}-conn-{conn_id[:12]}"


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    """Self-describing routing & timeout metadata per exposed tool (replaces 45-entry hardcode)."""

    name: str
    canonical_op: str
    read_only: bool
    readonly_actions: frozenset[str] = field(default_factory=frozenset)
    action_param: str = "action"
    default_timeout_s: float = 120.0
    cleanup_grace_s: float = 30.0
    max_timeout_s: float = 600.0
    # True ONLY for Codex `remote_write_stdin`: omitted action with empty chars -> read_pool.
    implicit_read_when_chars_empty: bool = False


# ---------------------------------------------------------------------------
# 2. Canonical KernelOp Union (2 KB + 9 Remote + 1 Optional Admin)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EditSpec:
    """One exact replacement step inside `RemoteEditOp.edits`."""

    old_string: str
    new_string: str
    replace_all: bool = False


@dataclass(frozen=True, slots=True)
class KbQueryOp:
    query: str
    conditions: Mapping[str, Any] | None = None
    node_prefix: str | None = None
    intent: KbIntent = "apply"
    mode: KbMode = "reuse"
    navigation_only: bool = True
    known_refs: tuple[str, ...] = ()
    token_budget: int | None = None


@dataclass(frozen=True, slots=True)
class KbExplainOp:
    refs: tuple[str, ...]
    conditions: Mapping[str, Any] | None = None
    intent: KbIntent = "apply"
    known_refs: tuple[str, ...] = ()
    token_budget: int | None = None


@dataclass(frozen=True, slots=True)
class RemoteReadOp:
    path: str
    target: str | None = None
    offset: int = 1  # 1-based; negative reads from EOF
    limit: int = 200  # Clamped 1..2000
    max_chars: int | None = None
    byte_offset: int | None = None  # Absolute file byte offset


@dataclass(frozen=True, slots=True)
class RemoteWriteOp:
    path: str
    content: str
    target: str | None = None
    mode: WriteMode = "overwrite"  # Mutually exclusive enum eliminates overwrite+append bug
    create_dirs: bool = True
    require_prior_read: bool | None = None
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteEditOp:
    path: str
    target: str | None = None
    old_string: str | None = None
    new_string: str | None = None
    replace_all: bool = False
    edits: tuple[EditSpec, ...] = ()
    start_line: int | None = None
    end_line: int | None = None
    normalize_crlf: bool = True
    require_prior_read: bool | None = None
    expected_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteApplyPatchOp:
    patch: str  # Supports both Codex Freeform & Unified Diff
    target: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteGlobOp:
    pattern: str
    target: str | None = None
    path: str | None = None
    limit: int = 100  # Hard cap 1000
    offset: int = 0
    respect_gitignore: bool = True
    excludes: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    max_depth: int | None = None
    entry_type: EntryType = "file"


@dataclass(frozen=True, slots=True)
class RemoteGrepOp:
    pattern: str
    target: str | None = None
    path: str | None = None
    glob: str | None = None
    includes: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    output_mode: GrepOutputMode = "content"
    case_insensitive: bool = False
    fixed_strings: bool = False
    context_lines: int = 0
    respect_gitignore: bool = True
    limit: int = 200  # Hard cap 1000
    offset: int = 0


@dataclass(frozen=True, slots=True)
class RemoteLsOp:
    target: str | None = None
    path: str | None = None
    all: bool = False
    max_depth: int = 1
    limit: int = 200  # Hard cap 1000
    ignore_globs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteBashOp:
    command: str
    target: str | None = None
    cwd: str | None = None
    yield_ms: int = 30_000  # 0 = immediate background; 0..600_000
    timeout_ms: int | None = None  # Optional remote hard-kill ceiling; None by default (REMC-33)
    tty: bool = False
    shell: str | None = None
    login: bool = True
    confirm: bool = False
    description: str | None = None
    interactive: bool = False


@dataclass(frozen=True, slots=True)
class RemoteJobOp:
    action: JobAction
    target: str | None = None
    job_id: str | None = None
    wait_ms: int = 0  # >0 enables remote SupervisorWakeup long-wait (0..600_000)
    cursor: int | None = None
    chars: str | None = None
    filter: str | None = None
    full: bool = False
    active_only: bool = True
    limit: int | None = None
    eof: bool = False
    tail_lines: int | None = None
    grace_ms: int | None = None
    confirm: bool = False
    stderr_cursor: int | None = None


@dataclass(frozen=True, slots=True)
class RemoteAdminOp:
    """Optional restricted-host escape hatch (exposed ONLY when MINDIE_MCP_EXPOSE_ADMIN=1)."""

    action: AdminAction
    target: str | None = None
    remote_path: str | None = None
    local_path: str | None = None
    overwrite: bool = False


KernelOp: TypeAlias = (
    KbQueryOp
    | KbExplainOp
    | RemoteReadOp
    | RemoteWriteOp
    | RemoteEditOp
    | RemoteApplyPatchOp
    | RemoteGlobOp
    | RemoteGrepOp
    | RemoteLsOp
    | RemoteBashOp
    | RemoteJobOp
    | RemoteAdminOp
)


# ---------------------------------------------------------------------------
# 3. Canonical KernelResult Union & Structured Errors
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KbResult:
    op_id: str
    payload: Mapping[str, Any]
    truncated: bool = False
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False


@dataclass(frozen=True, slots=True)
class RemoteTextResult:
    op_id: str
    payload: Mapping[str, Any]
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED


@dataclass(frozen=True, slots=True)
class RemoteImageResult:
    op_id: str
    mime_type: str  # e.g. "image/png", "image/jpeg", "image/webp", "image/gif"
    data_base64: str
    metadata: Mapping[str, Any]
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED


@dataclass(frozen=True, slots=True)
class RemoteExecResult:
    op_id: str
    status: Literal["completed", "running", "killed", "timed_out"]
    exit_code: int | None
    job_id: str | None
    stdout: str
    stderr: str
    truncated: bool
    payload: Mapping[str, Any]
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED


@dataclass(frozen=True, slots=True)
class RemoteJobResult:
    op_id: str
    action: JobAction
    payload: Mapping[str, Any]
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED


@dataclass(frozen=True, slots=True)
class RemoteAdminResult:
    op_id: str
    action: AdminAction
    payload: Mapping[str, Any]
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState = EffectState.COMPLETED
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False


KernelResult: TypeAlias = (
    KbResult
    | RemoteTextResult
    | RemoteImageResult
    | RemoteExecResult
    | RemoteJobResult
    | RemoteAdminResult
)


class AdapterInputError(ValueError):
    """Pure validation / semantic translation error guaranteed to have zero remote side effects."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "invalid_argument",
        input_repair: InputRepairHint | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.submission_state: SubmissionState = SubmissionState.NOT_SENT
        self.input_repair = input_repair


class KernelExecutionError(RuntimeError):
    """Structured error raised by remote/knowledge engines with honest submission_state."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        submission_state: SubmissionState = SubmissionState.NOT_SENT,
        outcome: OutcomeState = OutcomeState.FAILED,
        effect_state: EffectState | None = None,
        reportable: bool = True,
        input_repair: InputRepairHint | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.submission_state = submission_state
        self.outcome = outcome
        self.effect_state = effect_state
        self.reportable = reportable
        self.input_repair = input_repair
        self.details = details


# ---------------------------------------------------------------------------
# 4. Pure HarnessAdapter & KernelExecutor Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class HarnessAdapter(Protocol):
    """Absolute pure-function bidirectional semantic adapter (0 I/O, 0 polling, 0 state)."""

    @property
    def family(self) -> AdapterFamily: ...

    @property
    def dialect(self) -> DialectVariant: ...

    def list_tools(
        self, *, surface: SurfaceMode, expose_admin: bool = False
    ) -> tuple[dict[str, Any], ...]: ...

    def tool_metadata(
        self, *, surface: SurfaceMode, expose_admin: bool = False
    ) -> Mapping[str, ToolMetadata]: ...

    def adapt_in(self, tool_name: str, args: Mapping[str, Any]) -> KernelOp: ...

    def adapt_out(self, op: KernelOp, result: KernelResult) -> dict[str, Any]: ...

    def adapt_error(
        self,
        tool_name: str,
        err: BaseException,
        *,
        op: KernelOp | None = None,
        op_id: str | None = None,
        args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class KernelExecutor(Protocol):
    """In-process engine bridge injected into MCPRouter (mockable in <1s Tier-0 tests)."""

    def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult: ...
