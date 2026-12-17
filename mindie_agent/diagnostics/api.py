# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public data contracts and transport protocols for mindie_agent.diagnostics.

[Invariants] Zero runtime I/O, zero upward imports; all boundary DTOs are
@dataclass(frozen=True, slots=True) + Literal.
[Timeouts & Locks] Pure type and Protocol declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

IncidentStatus = Literal["ok", "error", "cancelled"]
FaultCategory = Literal[
    # 8 _NEVER_REPORTABLE categories (P1.8)
    "caller",
    "cancelled",
    "business",
    "connectivity",
    "credentials",
    "permission",
    "disabled",
    "prerequisite",
    # Reportable internal categories
    "internal",
    "contract",
]
ReportingEligibility = Literal[
    "eligible",
    "never_reportable_category",
    "consent_local_only",
    "consent_unavailable",
    "missing_evidence",
    "redaction_blocked",
]
OutboxState = Literal[
    "pending",
    "retry",
    "uncertain",
    "published",
    "withdrawn",
    "expired",
    "exhausted",
    "blocked",
    "permanent-failed",
]
BundleFormat = Literal["tar.gz", "json"]
IssueProvider = Literal["github", "gitcode"]
DoctorSeverity = Literal["healthy", "attention_needed", "degraded"]
DrainOutcome = Literal[
    "published",
    "commented",
    "reconciled_existing",
    "retry_scheduled",
    "reconciliation_window_exhausted",
    "recording_failed",
    "blocked_redaction",
    "withdrawn",
    "permanent_failed",
    "dry_run_ready",
]
CommHangCause = Literal[
    "device_cycle_timeout",
    "host_count_poll_timeout",
    "sq_credit_starvation",
    "cq_credit_starvation",
    "peer_mapping_mismatch",
    "address_span_mismatch",
    "boot_id_mismatch",
    "dead_peer",
    "unknown",
]
PeerHealth = Literal["unknown", "all_healthy", "dead_peer"]
CommRecovery = Literal["inspect", "abort_host_wait", "reinitialize", "abort_local"]


@dataclass(frozen=True, slots=True)
class CommHangFinding:
    """Only a locator is retained. Logs may contain peer addresses or identifiers."""

    cause: CommHangCause
    source: Literal["stderr", "device"]
    line: int


@dataclass(frozen=True, slots=True)
class CommHangDiagnosis:
    """Advisory action for a single job. The classifier never executes recovery."""

    cause: CommHangCause
    findings: tuple[CommHangFinding, ...]
    peer_health: PeerHealth
    recovery: CommRecovery
    full_job_restart: bool
    collective_allowed: bool
    guidance: str
    schema: Literal["mindie-comm-hang/1"] = "mindie-comm-hang/1"


@dataclass(frozen=True, slots=True)
class CorrelationContext:
    """In-process / cross-subprocess causal IDs (32-hex each)."""

    trace_id: str
    operation_id: str
    parent_operation_id: str | None = None
    phase_id: str | None = None
    active_phases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StackFrameEvidence:
    """Owned stack frame projected without disk I/O or source text."""

    module: str
    function: str
    line: int
    init: bool = False


@dataclass(frozen=True, slots=True)
class ExceptionEvidence:
    """Pure in-memory, validated exception evidence safe for IPC & triage cards."""

    component: str
    stack_frames: tuple[StackFrameEvidence, ...] = ()
    stack_fingerprint: str | None = None
    stack_truncated: bool = False
    stack_incomplete: bool = False
    exception_chain: tuple[str, ...] = ()
    errno: int | None = None
    exit_code: int | None = None
    reason_code: str | None = None
    substage: str | None = None
    contract_name: str | None = None
    soc_generation: Literal["a2", "a3", "a5"] | None = None


@dataclass(frozen=True, slots=True)
class FaultClassification:
    """Deterministic P1.8 fault classification derived without reading str(exc)."""

    category: FaultCategory
    reason_code: str
    reportable: bool
    errno: int | None = None
    diagnostic_path: str | None = None
    nodes_inspected: int = 0
    chain_truncated: bool = False


@dataclass(frozen=True, slots=True)
class DiagnosticIncident:
    """Single bounded (<=16 KiB serialized) local fault ring record."""

    schema: Literal["mindie.diag.event/2"]
    incident_id: str  # 32-hex idempotent identity
    component: str
    operation: str
    status: IncidentStatus
    timestamp_utc: str  # Stripped in export_issue_event
    classification: FaultClassification
    evidence: ExceptionEvidence | None = None
    correlation: CorrelationContext | None = None  # Stripped in export_issue_event
    pid: int | None = None  # Stripped in export_issue_event
    component_version: str = ""
    git_commit: str = ""
    consent_scope_key: str | None = None  # Binds consent tuple to prevent backfill
    attributes: tuple[tuple[str, str | int | float | bool | None], ...] = ()
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class OutboxEntry:
    """One row in reporter.sqlite3 `outbox` table."""

    fingerprint: str  # PK: scope_key(build_fingerprint, consent)
    build_fingerprint: str  # Includes build version + root cause tag
    fault_signature: str  # Cross-version stable signature
    incident_id: str  # First observed 32-hex incident_id
    incident_ids: tuple[str, ...]  # Bounded dedup set (<=256 IDs)
    component: str
    operation: str
    repository: str
    provider: IssueProvider
    consent_revision: int
    state: OutboxState
    attempts: int
    occurrences: int
    first_seen: float
    last_seen: float
    next_attempt: float
    attempt_timestamp: float | None = None  # Persisted BEFORE any mutating POST
    issue_number: int | None = None
    issue_url: str | None = None
    last_error: str | None = None
    payload_json: str = ""
    lease_until: float = 0.0


@dataclass(frozen=True, slots=True)
class ReportItemReceipt:
    """Per-item outcome emitted by `mindie-agent diag report`."""

    fingerprint: str
    fault_signature: str
    outcome: DrainOutcome
    issue_number: int | None = None
    issue_url: str | None = None
    error_code: str | None = None
    next_attempt_epoch: float | None = None
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    dry_run_title: str | None = None
    dry_run_body_preview: str | None = None


@dataclass(frozen=True, slots=True)
class ReportDrainReceipt:
    """Top-level result of one explicit `mindie-agent diag report` invocation."""

    schema: Literal["mindie-diag-report/2"]
    status: Literal[
        "completed", "coalesced", "dry_run", "skipped_consent", "budget_exhausted", "error"
    ]
    provider: IssueProvider
    repository: str
    dry_run: bool
    ingested_count: int
    expired_pending_count: int
    attempted_count: int
    items: tuple[ReportItemReceipt, ...] = ()
    response_bytes_used: int = 0
    response_bytes_budget: int = 8 * 1024 * 1024
    coalesced_reason: str | None = None
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    pruned_files: int = 0
    would_expire_count: int = 0


@dataclass(frozen=True, slots=True)
class DoctorCheckItem:
    """Single read-only diagnostic check item inside `DoctorReport`."""

    section: Literal[
        "runtime", "experience_and_privacy", "remote_npu", "issue_channel", "diagnostics"
    ]
    check_id: str
    status: DoctorSeverity
    summary: str
    details: tuple[tuple[str, str | int | float | bool | None], ...] = ()
    remediation: str | None = None


@dataclass(frozen=True, slots=True)
class RecentFailureItem:
    """Tail-scanned recent local failure (visible even in local-only mode)."""

    incident_id: str
    timestamp_utc: str
    component: str
    operation: str
    error_code: str
    category: FaultCategory
    reporting_eligibility: ReportingEligibility


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Unified read-only installation & diagnostics health report (`mindie-doctor/1`)."""

    schema: Literal["mindie-doctor/1"]
    overall_status: DoctorSeverity
    generated_at_utc: str
    elapsed_ms: int
    checks: tuple[DoctorCheckItem, ...]
    recent_failures: tuple[RecentFailureItem, ...] = ()
    outbox_initialized: bool = False
    outbox_counts: tuple[tuple[OutboxState, int], ...] = ()
    log_root_bytes: int = 0
    log_root_files: int = 0
    remediations: tuple[str, ...] = ()
    recent_failures_coverage_complete: bool = True


@dataclass(frozen=True, slots=True)
class BundleReceipt:
    """Result of offline `mindie-agent diag bundle`."""

    schema: Literal["mindie-diag-bundle/2"]
    mode: Literal["public", "issue"]
    files_scanned: int
    events_included: int
    events_dropped_redaction: int
    output_bytes: int
    output_path: str | None = None
    content_sha256: str = ""
    attachments_included: int = 0
    triage_included: bool = False
    format: BundleFormat = "json"


@dataclass(frozen=True, slots=True)
class PruneReceipt:
    """Result of `mindie-agent diag prune`."""

    files_scanned: int
    files_removed: int
    files_skipped_live_writer: int
    bytes_reclaimed: int
    dirs_removed: int
    budget_exhausted: bool = False
    expired_count: int = 0


class IssueTransport(Protocol):
    """Provider-agnostic bounded Issue API transport (GitHub `gh` / GitCode)."""

    provider: IssueProvider
    repository: str
    response_bytes_used: int
    max_response_bytes: int

    def begin_cycle(self, *, timeout_s: float = 30.0) -> None: ...
    def search_issues(
        self, marker: str, *, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]: ...
    def list_recent_issues(
        self, *, since_iso: str, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]: ...
    def list_issue_comments(
        self, issue_number: int, *, page: int, per_page: int = 25
    ) -> tuple[Sequence[Mapping[str, object]], bool]: ...
    def create_issue(
        self, *, title: str, body: str, labels: Sequence[str] = ()
    ) -> tuple[int, str]: ...
    def create_comment(self, issue_number: int, *, body: str) -> str: ...
