# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local fault ring diagnostics, DFX trace ring queries, doctor health checks, and opt-in issue reporting.

[Role] Pure PEP 562 lazy public export facade for mindie_agent.diagnostics with zero
heavy submodule imports, zero disk/SQLite/network side effects on bare package import (PERF-009).
[Invariants]
- Zero heavy submodule imports (`ring`, `trace_query`, `bundle_doctor`, `reporter`,
  `outbox`, `classifier`, `evidence`, `cli`) on bare `import mindie_agent.diagnostics`.
- Zero SQLite, zero disk writes, zero network calls, zero torch/ssl/ctypes imports on import.
[Timeouts & Locks] None on import; callers explicitly invoke `configure()` when wiring sinks.
[Side-Effect Policy] Zero side effects on package import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from mindie_agent.diagnostics.api import (
    BundleReceipt,
    CommHangCause,
    CommHangDiagnosis,
    CommHangFinding,
    CommRecovery,
    CorrelationContext,
    DiagnosticIncident,
    DoctorCheckItem,
    DoctorReport,
    DoctorSeverity,
    DrainOutcome,
    ExceptionEvidence,
    FaultCategory,
    FaultClassification,
    IncidentStatus,
    IssueProvider,
    IssueTransport,
    OutboxEntry,
    OutboxState,
    PeerHealth,
    PruneReceipt,
    RecentFailureItem,
    ReportDrainReceipt,
    ReportingEligibility,
    ReportItemReceipt,
    StackFrameEvidence,
)

if TYPE_CHECKING:
    from mindie_agent.diagnostics.bundle_doctor import (
        BundleRedactionError,
        build_bundle,
        create_bundle,
        export_issue_event,
        export_public_event,
        has_redaction_findings,
        local_snapshot,
        prune_diagnostics,
        run_diag_status,
        run_doctor,
    )
    from mindie_agent.diagnostics.classifier import (
        NEVER_REPORTABLE_CATEGORIES,
        is_reportable_category,
        public_os_attributes,
        update_failure_policy,
    )
    from mindie_agent.diagnostics.cli import (
        register_diag_subparser,
        run_diag_cli,
    )
    from mindie_agent.diagnostics.comm_hang import classify_comm_hang
    from mindie_agent.diagnostics.context import (
        ENV_CONTEXT_KEY,
        MAX_CONTEXT_ENV_BYTES,
        OperationScope,
        bind_correlation,
        bind_self_log_root,
        child_env_with_context,
        current_correlation,
        get_self_log_root,
        operation_context,
        parse_context_env,
        serialize_context_env,
        strip_context_for_public_issue,
    )
    from mindie_agent.diagnostics.evidence import (
        compute_stack_fingerprint,
        exception_evidence,
        merge_subprocess_evidence,
        validate_evidence,
    )
    from mindie_agent.diagnostics.outbox import (
        Outbox,
        OutboxCorruptedError,
        OutboxSummary,
        QueueFullError,
        expire_stale_pending,
    )
    from mindie_agent.diagnostics.reporter import (
        MAX_DRAIN_BATCH,
        PROXY_TRANSPORT_ENV_ALLOWLIST,
        BudgetExhaustedError,
        GhIssueTransport,
        GitCodeIssueTransport,
        TransportError,
        build_transport_env,
        compute_build_fingerprint,
        compute_fault_signature,
        drain_receipt_to_tool_result,
        render_triage_card,
        run_report_drain,
    )
    from mindie_agent.diagnostics.ring import (
        ComponentRingRecorder,
        Recorder,
        active_consent_scope_key,
        close_all_recorders,
        configure,
        get_recorder,
        record_failure,
        record_trace_event,
        record_triage_event,
        uninstall_observability_sink,
    )
    from mindie_agent.diagnostics.trace_query import (
        SLOW_VIEW_SCHEMA,
        TRACE_VIEW_SCHEMA,
        classify_bottleneck,
        query_slow_traces,
        query_trace,
        render_slow_text,
        render_trace_text,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # ring (lazy -> PERF-009)
    "ComponentRingRecorder": ("mindie_agent.diagnostics.ring", "ComponentRingRecorder"),
    "Recorder": ("mindie_agent.diagnostics.ring", "Recorder"),
    "active_consent_scope_key": ("mindie_agent.diagnostics.ring", "active_consent_scope_key"),
    "close_all_recorders": ("mindie_agent.diagnostics.ring", "close_all_recorders"),
    "configure": ("mindie_agent.diagnostics.ring", "configure"),
    "get_recorder": ("mindie_agent.diagnostics.ring", "get_recorder"),
    "record_failure": ("mindie_agent.diagnostics.ring", "record_failure"),
    "record_trace_event": ("mindie_agent.diagnostics.ring", "record_trace_event"),
    "record_triage_event": ("mindie_agent.diagnostics.ring", "record_triage_event"),
    "uninstall_observability_sink": (
        "mindie_agent.diagnostics.ring",
        "uninstall_observability_sink",
    ),
    # trace_query
    "SLOW_VIEW_SCHEMA": ("mindie_agent.diagnostics.trace_query", "SLOW_VIEW_SCHEMA"),
    "TRACE_VIEW_SCHEMA": ("mindie_agent.diagnostics.trace_query", "TRACE_VIEW_SCHEMA"),
    "classify_bottleneck": ("mindie_agent.diagnostics.trace_query", "classify_bottleneck"),
    "query_slow_traces": ("mindie_agent.diagnostics.trace_query", "query_slow_traces"),
    "query_trace": ("mindie_agent.diagnostics.trace_query", "query_trace"),
    "render_slow_text": ("mindie_agent.diagnostics.trace_query", "render_slow_text"),
    "render_trace_text": ("mindie_agent.diagnostics.trace_query", "render_trace_text"),
    # context
    "ENV_CONTEXT_KEY": ("mindie_agent.diagnostics.context", "ENV_CONTEXT_KEY"),
    "MAX_CONTEXT_ENV_BYTES": ("mindie_agent.diagnostics.context", "MAX_CONTEXT_ENV_BYTES"),
    "OperationScope": ("mindie_agent.diagnostics.context", "OperationScope"),
    "bind_correlation": ("mindie_agent.diagnostics.context", "bind_correlation"),
    "bind_self_log_root": ("mindie_agent.diagnostics.context", "bind_self_log_root"),
    "child_env_with_context": ("mindie_agent.diagnostics.context", "child_env_with_context"),
    "current_correlation": ("mindie_agent.diagnostics.context", "current_correlation"),
    "get_self_log_root": ("mindie_agent.diagnostics.context", "get_self_log_root"),
    "operation_context": ("mindie_agent.diagnostics.context", "operation_context"),
    "parse_context_env": ("mindie_agent.diagnostics.context", "parse_context_env"),
    "serialize_context_env": ("mindie_agent.diagnostics.context", "serialize_context_env"),
    "strip_context_for_public_issue": (
        "mindie_agent.diagnostics.context",
        "strip_context_for_public_issue",
    ),
    # classifier
    "classify_comm_hang": ("mindie_agent.diagnostics.comm_hang", "classify_comm_hang"),
    "NEVER_REPORTABLE_CATEGORIES": (
        "mindie_agent.diagnostics.classifier",
        "NEVER_REPORTABLE_CATEGORIES",
    ),
    "is_reportable_category": ("mindie_agent.diagnostics.classifier", "is_reportable_category"),
    "public_os_attributes": ("mindie_agent.diagnostics.classifier", "public_os_attributes"),
    "update_failure_policy": ("mindie_agent.diagnostics.classifier", "update_failure_policy"),
    # evidence
    "compute_stack_fingerprint": (
        "mindie_agent.diagnostics.evidence",
        "compute_stack_fingerprint",
    ),
    "exception_evidence": ("mindie_agent.diagnostics.evidence", "exception_evidence"),
    "merge_subprocess_evidence": (
        "mindie_agent.diagnostics.evidence",
        "merge_subprocess_evidence",
    ),
    "validate_evidence": ("mindie_agent.diagnostics.evidence", "validate_evidence"),
    # outbox (lazy -> 0 SQLite on package import)
    "Outbox": ("mindie_agent.diagnostics.outbox", "Outbox"),
    "OutboxCorruptedError": ("mindie_agent.diagnostics.outbox", "OutboxCorruptedError"),
    "OutboxSummary": ("mindie_agent.diagnostics.outbox", "OutboxSummary"),
    "QueueFullError": ("mindie_agent.diagnostics.outbox", "QueueFullError"),
    "expire_stale_pending": ("mindie_agent.diagnostics.outbox", "expire_stale_pending"),
    # reporter
    "MAX_DRAIN_BATCH": ("mindie_agent.diagnostics.reporter", "MAX_DRAIN_BATCH"),
    "PROXY_TRANSPORT_ENV_ALLOWLIST": (
        "mindie_agent.diagnostics.reporter",
        "PROXY_TRANSPORT_ENV_ALLOWLIST",
    ),
    "BudgetExhaustedError": ("mindie_agent.diagnostics.reporter", "BudgetExhaustedError"),
    "GhIssueTransport": ("mindie_agent.diagnostics.reporter", "GhIssueTransport"),
    "GitCodeIssueTransport": ("mindie_agent.diagnostics.reporter", "GitCodeIssueTransport"),
    "TransportError": ("mindie_agent.diagnostics.reporter", "TransportError"),
    "build_transport_env": ("mindie_agent.diagnostics.reporter", "build_transport_env"),
    "compute_build_fingerprint": (
        "mindie_agent.diagnostics.reporter",
        "compute_build_fingerprint",
    ),
    "compute_fault_signature": ("mindie_agent.diagnostics.reporter", "compute_fault_signature"),
    "drain_receipt_to_tool_result": (
        "mindie_agent.diagnostics.reporter",
        "drain_receipt_to_tool_result",
    ),
    "render_triage_card": ("mindie_agent.diagnostics.reporter", "render_triage_card"),
    "run_report_drain": ("mindie_agent.diagnostics.reporter", "run_report_drain"),
    # bundle_doctor
    "BundleRedactionError": ("mindie_agent.diagnostics.bundle_doctor", "BundleRedactionError"),
    "build_bundle": ("mindie_agent.diagnostics.bundle_doctor", "build_bundle"),
    "create_bundle": ("mindie_agent.diagnostics.bundle_doctor", "create_bundle"),
    "export_issue_event": ("mindie_agent.diagnostics.bundle_doctor", "export_issue_event"),
    "export_public_event": ("mindie_agent.diagnostics.bundle_doctor", "export_public_event"),
    "has_redaction_findings": ("mindie_agent.diagnostics.bundle_doctor", "has_redaction_findings"),
    "local_snapshot": ("mindie_agent.diagnostics.bundle_doctor", "local_snapshot"),
    "prune_diagnostics": ("mindie_agent.diagnostics.bundle_doctor", "prune_diagnostics"),
    "run_diag_status": ("mindie_agent.diagnostics.bundle_doctor", "run_diag_status"),
    "run_doctor": ("mindie_agent.diagnostics.bundle_doctor", "run_doctor"),
    # cli
    "register_diag_subparser": ("mindie_agent.diagnostics.cli", "register_diag_subparser"),
    "run_diag_cli": ("mindie_agent.diagnostics.cli", "run_diag_cli"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


__all__ = (
    # Frozen API contracts
    "BundleReceipt",
    "CommHangCause",
    "CommHangDiagnosis",
    "CommHangFinding",
    "CommRecovery",
    "CorrelationContext",
    "DiagnosticIncident",
    "DoctorCheckItem",
    "DoctorReport",
    "DoctorSeverity",
    "DrainOutcome",
    "ExceptionEvidence",
    "FaultCategory",
    "FaultClassification",
    "IncidentStatus",
    "IssueProvider",
    "IssueTransport",
    "OutboxEntry",
    "OutboxState",
    "PeerHealth",
    "PruneReceipt",
    "RecentFailureItem",
    "ReportDrainReceipt",
    "ReportingEligibility",
    "ReportItemReceipt",
    "StackFrameEvidence",
    # Local fault & trace ring
    "ComponentRingRecorder",
    "Recorder",
    "active_consent_scope_key",
    "close_all_recorders",
    "configure",
    "get_recorder",
    "record_failure",
    "record_trace_event",
    "record_triage_event",
    "uninstall_observability_sink",
    # DFX trace query
    "SLOW_VIEW_SCHEMA",
    "TRACE_VIEW_SCHEMA",
    "classify_bottleneck",
    "query_slow_traces",
    "query_trace",
    "render_slow_text",
    "render_trace_text",
    # Context & correlation
    "ENV_CONTEXT_KEY",
    "MAX_CONTEXT_ENV_BYTES",
    "OperationScope",
    "bind_correlation",
    "bind_self_log_root",
    "child_env_with_context",
    "current_correlation",
    "get_self_log_root",
    "operation_context",
    "parse_context_env",
    "serialize_context_env",
    "strip_context_for_public_issue",
    # Classifier & evidence
    "classify_comm_hang",
    "NEVER_REPORTABLE_CATEGORIES",
    "is_reportable_category",
    "public_os_attributes",
    "update_failure_policy",
    "compute_stack_fingerprint",
    "exception_evidence",
    "merge_subprocess_evidence",
    "validate_evidence",
    # Outbox
    "Outbox",
    "OutboxCorruptedError",
    "OutboxSummary",
    "QueueFullError",
    "expire_stale_pending",
    # Reporter
    "MAX_DRAIN_BATCH",
    "PROXY_TRANSPORT_ENV_ALLOWLIST",
    "BudgetExhaustedError",
    "GhIssueTransport",
    "GitCodeIssueTransport",
    "TransportError",
    "build_transport_env",
    "compute_build_fingerprint",
    "compute_fault_signature",
    "drain_receipt_to_tool_result",
    "render_triage_card",
    "run_report_drain",
    # Bundle, prune & doctor
    "BundleRedactionError",
    "build_bundle",
    "create_bundle",
    "export_issue_event",
    "export_public_event",
    "has_redaction_findings",
    "local_snapshot",
    "prune_diagnostics",
    "run_diag_status",
    "run_doctor",
    # CLI
    "register_diag_subparser",
    "run_diag_cli",
)
