# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen Layer-1 public contract facade for mindie-agent.

[Role] Single acyclic export surface for all eagerly-exported core modules (excluding strictly lazy
Tier-2 modules cli_kit, net, and dfx_trace).
[Invariants]
- Zero upward imports (never imports install/cli/mcp/remote/coord/knowledge/diagnostics/check/debugger/offload/bridges/exp).
- NEVER imports cli_kit, net, or dfx_trace (UG-01 cold-start guardrail).
- All cross-boundary data records are @dataclass(frozen=True, slots=True) + StrEnum/Literal.
- No raw dict[str, Any] state smuggling across subsystem boundaries.
- Zero disk/network/subprocess side effects on import.
"""

from __future__ import annotations

from mindie_agent.core.artifacts import (
    RunArtifactRef,
    RunManifest,
    read_active_campaign,
    read_run_manifest,
    register_run_artifact,
    resolve_run_manifest_path,
    write_active_campaign,
    write_run_manifest,
)
from mindie_agent.core.consent import (
    ConsentDecision,
    ConsentRecord,
    ConsentState,
    ConsentTier,
    evaluate_consent,
    read_consent,
    write_consent,
)
from mindie_agent.core.host_spec import (
    CapacityLimits,
    HostSpec,
    capacity_limits,
    detect_host_spec,
    normalize_a3_dual_die_phy_ids,
)
from mindie_agent.core.io import (
    BoundedReadResult,
    SourceFingerprint,
    atomic_write_bytes,
    atomic_write_text,
    pin_uv_cache_dir,
    read_text_utf8,
    retire_to_trash,
    safe_extract_archive,
    safe_read_bounded,
    source_fingerprint,
    sweep_trash,
)
from mindie_agent.core.locks import (
    DEFAULT_LOCK_TIMEOUT_S,
    FileLock,
    GenerationLease,
    acquire_generation_lease,
    is_generation_in_use,
    register_lock_wait_hook,
    try_singleflight_lock,
)
from mindie_agent.core.observability import (
    DiagnosticSink,
    OpTraceCollector,
    OpTraceSnapshot,
    ProtocolStreams,
    SpanContext,
    TraceSink,
    attach_domain_telemetry,
    emit_event,
    generate_op_id,
    get_active_trace,
    phase_timer,
    protocol_streams,
    record_degraded,
    record_lock_wait,
    record_phase_ms,
    record_subprocess_exec,
    register_diagnostic_sink,
    register_trace_sink,
    set_trace_outcome,
    start_span,
    trace_operation,
)
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    EffectState,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    StateCorruptError,
    SubmissionState,
    TimeoutBudgetError,
)
from mindie_agent.core.platform import (
    LocalRamCheckResult,
    PlatformKind,
    check_local_ram_circuit_breaker,
    check_win_path_budget,
    current_platform,
    is_pe_binary,
    is_subpath,
    is_win_long_paths_enabled,
    is_windowsapps_stub,
    is_wsl_drvfs,
    is_wsl_windows_shim,
    path_identity,
    register_platform_degraded_hook,
    resolve_cache_home,
    resolve_config_home,
    resolve_data_home,
    resolve_diagnostics_root,
    resolve_git,
    sqlite_file_uri,
    strip_extended_path_prefix,
    to_win_extended_path,
    verify_pe32_gui_subsystem,
    which_native,
)
from mindie_agent.core.process import (
    OwnedProcess,
    ProcessOutcome,
    ProcessSpec,
    ProcessStartSignature,
    SpawnSpec,
    new_cancellation_token,
    pid_is_alive,
    process_start_signature,
    run_owned,
    spawn_owned,
)
from mindie_agent.core.redact import (
    PemStreamState,
    RedactionFinding,
    RedactionResult,
    redact_local,
    redact_outbound,
    resolve_gitleaks,
    scan_source_files,
)
from mindie_agent.core.result import (
    CancellationToken,
    DegradedReason,
    InputRepairHint,
    RequestContext,
    SpillPointer,
    StartupErrorEnvelope,
    ToolResult,
    attach_degraded_reason,
    attach_receipt_warning,
)
from mindie_agent.core.runtime import (
    RuntimeVersionInfo,
    check_version_specifier,
    is_monotonic_upgrade,
    platform_abi_key,
    runtime_version_info,
)
from mindie_agent.core.safetensors_header import (
    SafetensorsHeaderInfo,
    TensorMeta,
    read_safetensors_header,
)
from pathlib import Path
from mindie_agent.core.sqlite import (
    SqlitePolicy,
    open_database,
)

def readonly_snapshot_policy(
    path: Path | str,
    *,
    create: bool = False,
    busy_timeout_ms: int = 5000,
    progress_steps: int = 1000,
) -> SqlitePolicy:
    """Return a read-only SqlitePolicy sealing clean-WAL snapshots only when sidecars are absent."""
    db_path = Path(path)
    return SqlitePolicy(
        create=create,
        readonly=True,
        busy_timeout_ms=busy_timeout_ms,
        progress_steps=progress_steps,
        sealed_snapshot=not (Path(f"{db_path}-wal").exists() or Path(f"{db_path}-shm").exists()),
    )


__all__ = (
    # 1. core/outcome.py
    "Deadline",
    "DrvFSUnsupportedError",
    "EffectState",
    "ExitCode",
    "LockContentionError",
    "MindieCoreError",
    "OutcomeState",
    "PreconditionError",
    "StateCorruptError",
    "SubmissionState",
    "TimeoutBudgetError",
    # 2. core/platform.py
    "LocalRamCheckResult",
    "PlatformKind",
    "check_local_ram_circuit_breaker",
    "check_win_path_budget",
    "current_platform",
    "is_pe_binary",
    "is_subpath",
    "is_win_long_paths_enabled",
    "is_windowsapps_stub",
    "is_wsl_drvfs",
    "is_wsl_windows_shim",
    "path_identity",
    "register_platform_degraded_hook",
    "resolve_cache_home",
    "resolve_config_home",
    "resolve_data_home",
    "resolve_diagnostics_root",
    "resolve_git",
    "sqlite_file_uri",
    "strip_extended_path_prefix",
    "to_win_extended_path",
    "verify_pe32_gui_subsystem",
    "which_native",
    # 3. core/safetensors_header.py
    "SafetensorsHeaderInfo",
    "TensorMeta",
    "read_safetensors_header",
    # 4. core/result.py
    "CancellationToken",
    "DegradedReason",
    "InputRepairHint",
    "RequestContext",
    "SpillPointer",
    "StartupErrorEnvelope",
    "ToolResult",
    "attach_degraded_reason",
    "attach_receipt_warning",
    # 5. core/locks.py
    "DEFAULT_LOCK_TIMEOUT_S",
    "FileLock",
    "GenerationLease",
    "acquire_generation_lease",
    "is_generation_in_use",
    "register_lock_wait_hook",
    "try_singleflight_lock",
    # 6. core/host_spec.py
    "CapacityLimits",
    "HostSpec",
    "capacity_limits",
    "detect_host_spec",
    "normalize_a3_dual_die_phy_ids",
    # 7. core/runtime.py
    "RuntimeVersionInfo",
    "check_version_specifier",
    "is_monotonic_upgrade",
    "platform_abi_key",
    "runtime_version_info",
    # 8. core/observability.py
    "DiagnosticSink",
    "OpTraceCollector",
    "OpTraceSnapshot",
    "ProtocolStreams",
    "SpanContext",
    "TraceSink",
    "attach_domain_telemetry",
    "emit_event",
    "generate_op_id",
    "get_active_trace",
    "phase_timer",
    "protocol_streams",
    "record_degraded",
    "record_lock_wait",
    "record_phase_ms",
    "record_subprocess_exec",
    "register_diagnostic_sink",
    "register_trace_sink",
    "set_trace_outcome",
    "start_span",
    "trace_operation",
    # 9. core/process.py
    "OwnedProcess",
    "ProcessOutcome",
    "ProcessSpec",
    "ProcessStartSignature",
    "SpawnSpec",
    "new_cancellation_token",
    "pid_is_alive",
    "process_start_signature",
    "run_owned",
    "spawn_owned",
    # 10. core/sqlite.py
    "SqlitePolicy",
    "open_database",
    "readonly_snapshot_policy",
    # 11. core/io.py
    "BoundedReadResult",
    "SourceFingerprint",
    "atomic_write_bytes",
    "atomic_write_text",
    "pin_uv_cache_dir",
    "read_text_utf8",
    "retire_to_trash",
    "safe_extract_archive",
    "safe_read_bounded",
    "source_fingerprint",
    "sweep_trash",
    # 12. core/artifacts.py
    "RunArtifactRef",
    "RunManifest",
    "read_active_campaign",
    "read_run_manifest",
    "register_run_artifact",
    "resolve_run_manifest_path",
    "write_active_campaign",
    "write_run_manifest",
    # 13. core/redact.py
    "PemStreamState",
    "RedactionFinding",
    "RedactionResult",
    "redact_local",
    "redact_outbound",
    "resolve_gitleaks",
    "scan_source_files",
    # 14. core/consent.py
    "ConsentDecision",
    "ConsentRecord",
    "ConsentState",
    "ConsentTier",
    "evaluate_consent",
    "read_consent",
    "write_consent",
)
