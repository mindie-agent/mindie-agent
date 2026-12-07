# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen Layer-3 workflow & campaign contracts shared across all MindIE-Agent workflows.

[Role] Defines immutable enums, frozen slotted dataclasses, errors, protocols, and workflow
registry shared by profile-capture, calibrate-stack, model-ceiling, model-advisor, and CLI.
[Invariants]
- Zero torch/torch_npu/device imports; imports strictly stdlib + mindie_agent.core.outcome.
- Every exported dataclass is @dataclass(frozen=True, slots=True).
- Exit codes stay strictly within S-EXIT-1 {0, 1, 2, 3, 4, 10, 11, 130}.
- CampaignSummary.to_dict() enforces a strict < 64 KiB serialized JSON envelope ceiling.
[Timeouts & Locks] Pure in-memory contract types; zero locks or blocking calls.
[Side-Effect Policy] Zero disk, network, or subprocess side effects on import or construction.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol

from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError

__all__ = (
    "DEFAULT_WORKFLOW_REGISTRY",
    "SUMMARY_MAX_BYTES",
    "ArtifactRecord",
    "AttemptRecord",
    "CalibrationBundleManifest",
    "CalibrationSimAlignment",
    "CalibrationSkuMismatchError",
    "CampaignCancelledError",
    "CampaignError",
    "CampaignLockedError",
    "CampaignNotFoundError",
    "CampaignReconcileRequiredError",
    "CampaignSpec",
    "CampaignSpecMismatchError",
    "CampaignState",
    "CampaignSummary",
    "DomainResult",
    "DomainVerdict",
    "FailureClass",
    "ModelBlueprint",
    "ReconcileRequest",
    "ReconcileResult",
    "ReconcileRunningHook",
    "StageSpec",
    "UnitContext",
    "UnitExecutionResult",
    "UnitExecutor",
    "UnitRecord",
    "UnitState",
    "WorkUnitSpec",
    "WorkflowRegistry",
    "WorkflowRunOptions",
    "WorkflowRunner",
    "WorkflowType",
)

SUMMARY_MAX_BYTES: int = 64 * 1024
_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _empty_mapping() -> Mapping[str, Any]:
    return _EMPTY_MAPPING


def _to_plain_json(value: Any) -> Any:
    """Recursively normalize Mapping/Sequence/Path/Enum objects into plain JSON-compatible types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is forbidden in workflow contracts: {value!r}")
        return value
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_plain_json(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return str(value)


def _validate_safe_identifier(value: str, *, field_name: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return cleaned


class WorkflowType(StrEnum):
    """Canonical productized Ascend workflow identifiers."""

    PROFILE_CAPTURE = "profile-capture"
    CALIBRATE_STACK = "calibrate-stack"
    MODEL_CEILING = "model-ceiling"
    MODEL_ADVISOR = "model-advisor"


class UnitState(StrEnum):
    """Formal 7-state work-unit lifecycle state machine."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    FAILED_TERMINAL = "FAILED_TERMINAL"
    SKIPPED = "SKIPPED"
    UNKNOWN_EXTERNAL = "UNKNOWN_EXTERNAL"


class CampaignState(StrEnum):
    """Aggregate campaign lifecycle state."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    NEEDS_RECONCILE = "NEEDS_RECONCILE"


class FailureClass(StrEnum):
    """Typed fault classification governing retryability, OOM pruning, and external honesty."""

    RETRYABLE_TRANSIENT = "RETRYABLE_TRANSIENT"
    TERMINAL_OOM = "TERMINAL_OOM"
    TERMINAL_CONFIG = "TERMINAL_CONFIG"
    TERMINAL_ABI = "TERMINAL_ABI"
    TERMINAL_THERMAL = "TERMINAL_THERMAL"
    UNKNOWN_EXTERNAL = "UNKNOWN_EXTERNAL"
    CANCELLED = "CANCELLED"


class CampaignError(MindieCoreError):
    """Base structured error for workflow/campaign lifecycle failures."""


class CampaignLockedError(CampaignError):
    """Raised when campaign.lock is held by another active controller (exit 11 LOCK_DEFERRED)."""

    def __init__(
        self,
        lock_path: Path | str,
        message: str = "Campaign lock is currently held by another process",
        *,
        holder_pid: int | None = None,
    ) -> None:
        resolved = Path(lock_path)
        suffix = f" (holder_pid={holder_pid})" if holder_pid is not None else ""
        super().__init__(
            f"{message}: {resolved}{suffix}",
            error_code="LOCK_DEFERRED",
            remediation="Wait for the active controller to finish or abort it before resuming.",
            reportable=False,
            exit_code=ExitCode.LOCK_DEFERRED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=True,
        )
        self.lock_path = resolved
        self.holder_pid = holder_pid


class CampaignNotFoundError(CampaignError):
    """Raised when a requested campaign directory or database does not exist."""

    def __init__(self, campaign_id: str, path: Path | str | None = None) -> None:
        detail = f" ({path})" if path is not None else ""
        super().__init__(
            f"Campaign not found: {campaign_id}{detail}",
            error_code="CAMPAIGN_NOT_FOUND",
            remediation="Run `mindie-agent workflow list` to inspect available campaign IDs.",
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.campaign_id = campaign_id
        self.path = Path(path) if path is not None else None


class CampaignReconcileRequiredError(CampaignError):
    """Raised when UNKNOWN_EXTERNAL units block blind re-execution until reconciled (exit 11)."""

    def __init__(
        self,
        campaign_id: str,
        unit_ids: Sequence[str],
        *,
        reconcile_command: str | None = None,
    ) -> None:
        units_tuple = tuple(unit_ids)
        cmd = reconcile_command or (
            f"mindie-agent workflow reconcile {campaign_id} --unit {units_tuple[0]} "
            "--resolved <succeeded|retryable|terminal> --evidence <text>"
            if units_tuple
            else f"mindie-agent workflow inspect {campaign_id}"
        )
        super().__init__(
            f"Campaign {campaign_id} has unresolved UNKNOWN_EXTERNAL unit(s): {', '.join(units_tuple)}",
            error_code="UNKNOWN_EXTERNAL_RECONCILE_REQUIRED",
            remediation=f"Verify external state and reconcile before resuming: {cmd}",
            reportable=False,
            exit_code=ExitCode.UNCERTAIN,
            effect_state=EffectState.UNKNOWN,
            retryable=False,
            reconcile_command=cmd,
        )
        self.campaign_id = campaign_id
        self.unit_ids = units_tuple


class CampaignSpecMismatchError(CampaignError, ValueError):
    """Raised when reusing an existing campaign_id with a different workflow type or incompatible spec."""

    def __init__(
        self,
        campaign_id: str,
        message: str,
        *,
        error_code: str = "CAMPAIGN_SPEC_MISMATCH",
    ) -> None:
        CampaignError.__init__(
            self,
            f"Campaign {campaign_id!r} spec mismatch: {message}",
            error_code=error_code,
            remediation=(
                f"Use a fresh --campaign-id for a new workflow/spec, or run "
                f"`mindie-agent workflow resume {campaign_id}` to resume the persisted campaign."
            ),
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.campaign_id = campaign_id


class CampaignCancelledError(CampaignError):
    """Raised when a campaign is cleanly interrupted via SIGINT/SIGTERM or cancel event (exit 130)."""

    def __init__(self, campaign_id: str, reason: str = "interrupted") -> None:
        super().__init__(
            f"Campaign {campaign_id} interrupted cleanly: {reason}",
            error_code="CANCELLED",
            remediation=f"Resume safely with `mindie-agent workflow resume {campaign_id}`.",
            reportable=False,
            exit_code=ExitCode.CANCELLED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=True,
        )
        self.campaign_id = campaign_id
        self.reason = reason


class CalibrationSkuMismatchError(CampaignError):
    """Raised when a calibration bundle SKU mismatches the target hardware without cross-SKU override."""

    def __init__(self, bundle_sku: str, target_sku: str) -> None:
        super().__init__(
            f"Calibration bundle SKU {bundle_sku!r} does not match target SKU {target_sku!r}",
            error_code="CALIBRATION_SKU_MISMATCH",
            remediation="Provide a matching SKU bundle or explicitly pass --allow-cross-sku-overlay.",
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.bundle_sku = bundle_sku
        self.target_sku = target_sku


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Immutable metadata record for a local or remote workflow artifact."""

    name: str
    path: str
    kind: str = "artifact"
    schema_version: str = "mindie-artifact/1"
    location_type: Literal["local", "remote_ref"] = "local"
    host_alias: str | None = None
    sha256: str | None = None
    size_bytes: int = 0
    generation: int = 1
    quarantined: bool = False
    qualified: bool = True
    artifact_id: str = ""
    unit_id: str | None = None
    attempt_id: str | None = None
    created_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ArtifactRecord.name must be non-empty")
        if not self.path or not self.path.strip():
            raise ValueError("ArtifactRecord.path must be non-empty")
        if not self.kind or not self.kind.strip():
            raise ValueError("ArtifactRecord.kind must be non-empty")
        if self.location_type not in ("local", "remote_ref"):
            raise ValueError(f"Invalid location_type: {self.location_type!r}")
        if self.size_bytes < 0:
            raise ValueError(f"ArtifactRecord.size_bytes must be >= 0, got {self.size_bytes}")
        if self.generation < 1:
            raise ValueError(f"ArtifactRecord.generation must be >= 1, got {self.generation}")
        if self.sha256 is not None and len(self.sha256) != 64:
            raise ValueError(f"ArtifactRecord.sha256 must be 64-hex or None, got {self.sha256!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "name": self.name,
            "path": self.path,
            "kind": self.kind,
            "schema_version": self.schema_version,
            "location_type": self.location_type,
            "host_alias": self.host_alias,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "generation": self.generation,
            "quarantined": self.quarantined,
            "qualified": self.qualified,
            "unit_id": self.unit_id,
            "attempt_id": self.attempt_id,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True, slots=True)
class StageSpec:
    """Declarative workflow stage definition inside a campaign DAG."""

    stage_id: str
    stage_order: int = 0
    depends_on: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        _validate_safe_identifier(self.stage_id, field_name="stage_id")
        if self.stage_order < 0:
            raise ValueError(f"StageSpec.stage_order must be >= 0, got {self.stage_order}")


@dataclass(frozen=True, slots=True)
class WorkUnitSpec:
    """Immutable specification for one schedulable, resumable campaign work unit."""

    unit_id: str
    stage_id: str
    params: Mapping[str, Any] = field(default_factory=_empty_mapping)
    unit_order: int = 0
    oom_dominance_key: tuple[str, int, int] | None = None
    upstream_unit_ids: tuple[str, ...] = ()
    max_retries: int = 2
    target_host: str | None = None
    outer_timeout_s: float = 360.0
    cleanup_grace_s: float = 15.0

    def __post_init__(self) -> None:
        _validate_safe_identifier(self.unit_id, field_name="unit_id")
        _validate_safe_identifier(self.stage_id, field_name="stage_id")
        if self.unit_order < 0:
            raise ValueError(f"WorkUnitSpec.unit_order must be >= 0, got {self.unit_order}")
        if self.max_retries < 0:
            raise ValueError(f"WorkUnitSpec.max_retries must be >= 0, got {self.max_retries}")
        if not math.isfinite(self.outer_timeout_s) or self.outer_timeout_s <= 0.0:
            raise ValueError(f"WorkUnitSpec.outer_timeout_s must be finite > 0, got {self.outer_timeout_s!r}")
        if not math.isfinite(self.cleanup_grace_s) or self.cleanup_grace_s < 0.0:
            raise ValueError(f"WorkUnitSpec.cleanup_grace_s must be finite >= 0, got {self.cleanup_grace_s!r}")
        if self.oom_dominance_key is not None:
            if len(self.oom_dominance_key) != 3:
                raise ValueError(
                    "WorkUnitSpec.oom_dominance_key must be (topo_key: str, batch: int, seq: int)"
                )
            topo, batch, seq = self.oom_dominance_key
            if not isinstance(topo, str) or not topo:
                raise ValueError("oom_dominance_key[0] (topo_key) must be a non-empty string")
            if isinstance(batch, bool) or not isinstance(batch, int) or batch < 0:
                raise ValueError("oom_dominance_key[1] (batch) must be an int >= 0")
            if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
                raise ValueError("oom_dominance_key[2] (seq) must be an int >= 0")


class DomainVerdict(StrEnum):
    OK = "ok"
    INFEASIBLE = "infeasible"
    PARTIAL = "partial"


@dataclass(frozen=True, slots=True)
class DomainResult:
    verdict: DomainVerdict
    exit_code: ExitCode
    error_code: str | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class UnitExecutionResult:
    """Immutable outcome returned by a UnitExecutor or ReconcileRunningHook."""

    state: UnitState
    failure_class: FailureClass | None = None
    error_code: str | None = None
    message: str = ""
    artifacts: tuple[ArtifactRecord, ...] = ()
    summary: Mapping[str, Any] = field(default_factory=_empty_mapping)
    remote_job_id: str | None = None
    adopted: bool = False
    reconcile_hint: Mapping[str, Any] | None = None
    thermal_valid: bool | None = True
    card_seconds: float = 0.0
    exit_code: int | None = None
    stderr_tail: str | None = None
    domain_result: DomainResult | None = None

    def __post_init__(self) -> None:
        if self.state not in (
            UnitState.SUCCEEDED,
            UnitState.FAILED_RETRYABLE,
            UnitState.FAILED_TERMINAL,
            UnitState.SKIPPED,
            UnitState.UNKNOWN_EXTERNAL,
        ):
            raise ValueError(f"Invalid terminal/attempt UnitExecutionResult.state: {self.state!r}")
        if not math.isfinite(self.card_seconds) or self.card_seconds < 0.0:
            raise ValueError(f"UnitExecutionResult.card_seconds must be >= 0, got {self.card_seconds!r}")


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Immutable snapshot of one persisted attempt row in campaign.sqlite3."""

    attempt_id: str
    campaign_id: str
    unit_id: str
    attempt_no: int
    state: str
    submission_state: str
    effect_state: str
    controller_pid: int
    controller_host: str
    controller_start_sig: str
    remote_host: str | None = None
    remote_job_id: str | None = None
    lease_id: str | None = None
    fence_token: int | None = None
    started_at_utc: str = ""
    heartbeat_at_utc: str = ""
    finished_at_utc: str | None = None
    duration_ms: float | None = None
    exit_code: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    thermal_valid: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "campaign_id": self.campaign_id,
            "unit_id": self.unit_id,
            "attempt_no": self.attempt_no,
            "state": self.state,
            "submission_state": self.submission_state,
            "effect_state": self.effect_state,
            "controller_pid": self.controller_pid,
            "controller_host": self.controller_host,
            "controller_start_sig": self.controller_start_sig,
            "remote_host": self.remote_host,
            "remote_job_id": self.remote_job_id,
            "lease_id": self.lease_id,
            "fence_token": self.fence_token,
            "started_at_utc": self.started_at_utc,
            "heartbeat_at_utc": self.heartbeat_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "duration_ms": self.duration_ms,
            "exit_code": self.exit_code,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "thermal_valid": self.thermal_valid,
        }


@dataclass(frozen=True, slots=True)
class UnitRecord:
    """Immutable persisted view of a work unit (used for inspection and stale-RUNNING recovery)."""

    campaign_id: str
    unit_id: str
    stage_id: str
    unit_order: int
    idempotency_key: str
    env_fingerprint_id: str
    state: UnitState
    params: Mapping[str, Any] = field(default_factory=_empty_mapping)
    upstream_unit_ids: tuple[str, ...] = ()
    oom_dominance_key: tuple[str, int, int] | None = None
    target_host: str | None = None
    max_retries: int = 2
    attempt_count: int = 0
    remote_job_id: str | None = None
    controller_pid: int | None = None
    controller_start_sig: str | None = None
    submission_state: str | None = None
    skip_reason: str | None = None
    reused_from_attempt_id: str | None = None
    failure_class: FailureClass | None = None
    error_code: str | None = None
    error_message: str | None = None
    reconcile_hint: Mapping[str, Any] | None = None
    summary: Mapping[str, Any] = field(default_factory=_empty_mapping)
    artifacts: tuple[ArtifactRecord, ...] = ()
    created_at_utc: str = ""
    updated_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "unit_id": self.unit_id,
            "stage_id": self.stage_id,
            "unit_order": self.unit_order,
            "idempotency_key": self.idempotency_key,
            "env_fingerprint_id": self.env_fingerprint_id,
            "state": self.state.value,
            "params": _to_plain_json(self.params),
            "upstream_unit_ids": list(self.upstream_unit_ids),
            "oom_dominance_key": list(self.oom_dominance_key) if self.oom_dominance_key is not None else None,
            "target_host": self.target_host,
            "max_retries": self.max_retries,
            "attempt_count": self.attempt_count,
            "remote_job_id": self.remote_job_id,
            "controller_pid": self.controller_pid,
            "controller_start_sig": self.controller_start_sig,
            "submission_state": self.submission_state,
            "skip_reason": self.skip_reason,
            "reused_from_attempt_id": self.reused_from_attempt_id,
            "failure_class": self.failure_class.value if self.failure_class is not None else None,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "reconcile_hint": _to_plain_json(self.reconcile_hint) if self.reconcile_hint is not None else None,
            "summary": _to_plain_json(self.summary),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True, slots=True)
class CampaignSpec:
    """Immutable declarative specification of a resumable multi-stage workflow campaign."""

    workflow_type: WorkflowType
    units: tuple[WorkUnitSpec, ...]
    schema_version: str = "mindie-workflow-spec/1"
    campaign_id: str | None = None
    env_fingerprint_id: str = "env-default"
    stages: tuple[StageSpec, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)
    exp_id: str | None = None
    max_failures: int = 3
    concurrency: int = 1
    oom_prune_enabled: bool = True

    def __post_init__(self) -> None:
        if self.campaign_id is not None:
            _validate_safe_identifier(self.campaign_id, field_name="campaign_id")
        if not self.schema_version or not self.schema_version.strip():
            raise ValueError("CampaignSpec.schema_version must be non-empty")
        if not self.env_fingerprint_id or not self.env_fingerprint_id.strip():
            raise ValueError("CampaignSpec.env_fingerprint_id must be non-empty")
        if self.max_failures < 1:
            raise ValueError(f"CampaignSpec.max_failures must be >= 1, got {self.max_failures}")
        if self.concurrency < 1:
            raise ValueError(f"CampaignSpec.concurrency must be >= 1, got {self.concurrency}")

        unit_ids: set[str] = set()
        for unit in self.units:
            if unit.unit_id in unit_ids:
                raise ValueError(f"Duplicate WorkUnitSpec.unit_id in CampaignSpec: {unit.unit_id!r}")
            unit_ids.add(unit.unit_id)

        deps: dict[str, tuple[str, ...]] = {}
        for unit in self.units:
            for up in unit.upstream_unit_ids:
                if up not in unit_ids:
                    raise ValueError(
                        f"WorkUnitSpec {unit.unit_id!r} references unknown upstream unit {up!r}"
                    )
                if up == unit.unit_id:
                    raise ValueError(f"WorkUnitSpec {unit.unit_id!r} cannot depend on itself")
            deps[unit.unit_id] = unit.upstream_unit_ids

        # Verify unit dependency DAG is strictly acyclic.
        color: dict[str, int] = {}

        def _visit(uid: str) -> None:
            state = color.get(uid, 0)
            if state == 1:
                raise ValueError(f"Cycle detected in CampaignSpec unit dependencies involving {uid!r}")
            if state == 2:
                return
            color[uid] = 1
            for parent in deps[uid]:
                _visit(parent)
            color[uid] = 2

        for uid in deps:
            if color.get(uid, 0) == 0:
                _visit(uid)

    def resolved_stages(self) -> tuple[StageSpec, ...]:
        """Return explicit stages or deterministically derive stages from units."""
        if self.stages:
            known = {s.stage_id for s in self.stages}
            extras: list[StageSpec] = []
            next_order = max((s.stage_order for s in self.stages), default=-1) + 1
            for unit in self.units:
                if unit.stage_id not in known:
                    known.add(unit.stage_id)
                    extras.append(StageSpec(stage_id=unit.stage_id, stage_order=next_order))
                    next_order += 1
            return tuple(sorted((*self.stages, *extras), key=lambda s: (s.stage_order, s.stage_id)))

        seen: dict[str, int] = {}
        ordered: list[StageSpec] = []
        for unit in self.units:
            if unit.stage_id not in seen:
                idx = len(ordered)
                seen[unit.stage_id] = idx
                ordered.append(StageSpec(stage_id=unit.stage_id, stage_order=idx))
        return tuple(ordered)


@dataclass(frozen=True, slots=True)
class CampaignSummary:
    """Context-safe (< 64 KiB) immutable summary of a campaign run or status snapshot."""

    campaign_id: str | None
    workflow_type: WorkflowType
    state: CampaignState
    exit_code: ExitCode
    counts: Mapping[str, int]
    artifacts: tuple[ArtifactRecord, ...] = ()
    summary_path: str | None = None
    state_dir: str = ""
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False
    error_code: str | None = None
    domain_verdict: DomainVerdict | None = None
    domain_exit_code: ExitCode | None = None
    domain_artifact_sha256: str | None = None
    error_stage: str | None = None
    error_unit: str | None = None
    evidence_count: int | None = None
    preflight: Mapping[str, Any] | None = None
    lease_status: Literal["active", "expired", "released"] | None = None
    message: str = ""
    unknown_unit_ids: tuple[str, ...] = ()
    resume_command: str = ""
    reconcile_commands: tuple[str, ...] = ()
    dry_run: bool = False
    persisted: bool = True
    ephemeral_dry_run: bool = False
    corrupt: bool = False
    schema: Literal["mindie-workflow-summary/1"] = "mindie-workflow-summary/1"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-safe dict strictly bounded under SUMMARY_MAX_BYTES (64 KiB)."""
        base: dict[str, Any] = {
            "schema": self.schema,
            "campaign_id": self.campaign_id,
            "workflow_type": self.workflow_type.value,
            "state": self.state.value,
            "exit_code": int(self.exit_code),
            "counts": {str(k): int(v) for k, v in self.counts.items()},
            "summary_path": self.summary_path,
            "state_dir": self.state_dir,
            "receipt_warning": self.receipt_warning,
            "receipt_unconfirmed": self.receipt_unconfirmed,
            "error_code": self.error_code,
            "domain_verdict": self.domain_verdict,
            "domain_exit_code": self.domain_exit_code,
            "domain_artifact_sha256": self.domain_artifact_sha256,
            "error_stage": self.error_stage,
            "error_unit": self.error_unit,
            "evidence_count": self.evidence_count,
            "preflight": _to_plain_json(self.preflight),
            "lease_status": self.lease_status,
            "message": self.message[:2048],
            "unknown_unit_ids": list(self.unknown_unit_ids),
            "resume_command": self.resume_command,
            "reconcile_commands": list(self.reconcile_commands),
            "dry_run": self.dry_run,
            "persisted": self.persisted,
            "ephemeral_dry_run": self.ephemeral_dry_run,
            "corrupt": self.corrupt,
            "artifacts": [a.to_dict() for a in self.artifacts],
        }
        encoded = json.dumps(base, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) < SUMMARY_MAX_BYTES:
            return base

        # Bound artifact preview while preserving total count and summary_path spill pointer.
        kept: list[dict[str, Any]] = []
        base["artifacts"] = kept
        base["artifacts_truncated"] = True
        base["artifacts_total"] = len(self.artifacts)
        for art in self.artifacts:
            candidate = art.to_dict()
            kept.append(candidate)
            size = len(json.dumps(base, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            if size >= SUMMARY_MAX_BYTES - 1024:
                kept.pop()
                break
        return base


@dataclass(frozen=True, slots=True)
class ReconcileRequest:
    """Explicit operator/automated reconciliation request for an UNKNOWN_EXTERNAL unit."""

    campaign_id: str
    unit_id: str
    resolved_state: UnitState
    evidence: str
    artifacts: tuple[ArtifactRecord, ...] = ()
    error_code: str | None = None

    def __post_init__(self) -> None:
        _validate_safe_identifier(self.campaign_id, field_name="campaign_id")
        _validate_safe_identifier(self.unit_id, field_name="unit_id")
        if self.resolved_state not in (
            UnitState.SUCCEEDED,
            UnitState.FAILED_RETRYABLE,
            UnitState.FAILED_TERMINAL,
        ):
            raise ValueError(
                "ReconcileRequest.resolved_state must be SUCCEEDED, FAILED_RETRYABLE, or FAILED_TERMINAL"
            )
        if not self.evidence or not self.evidence.strip():
            raise ValueError("ReconcileRequest.evidence must be non-empty")


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    """Immutable audit receipt returned by reconcile_unit()."""

    campaign_id: str
    unit_id: str
    previous_state: UnitState
    resolved_state: UnitState
    campaign_state: CampaignState
    evidence: str
    exit_code: ExitCode = ExitCode.OK
    receipt_warning: str | None = None
    receipt_unconfirmed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "unit_id": self.unit_id,
            "previous_state": self.previous_state.value,
            "resolved_state": self.resolved_state.value,
            "campaign_state": self.campaign_state.value,
            "evidence": self.evidence,
            "exit_code": int(self.exit_code),
            "receipt_warning": self.receipt_warning,
            "receipt_unconfirmed": self.receipt_unconfirmed,
        }


@dataclass(frozen=True, slots=True)
class WorkflowRunOptions:
    """Shared execution options controlling resumability, failure bounds, dry-run, and overlays."""

    state_dir: Path | None = None
    campaign_id: str | None = None
    resume: bool = False
    max_failures: int | None = None
    dry_run: bool = False
    allow_cross_sku_overlay: bool = False
    retry_failed: bool = False
    reconcile_confirmed: bool = False
    from_stage: str | None = None
    concurrency: int = 1
    include_terminal: bool = False
    out_path: Path | None = None
    workers: int = 1

    def __post_init__(self) -> None:
        if self.campaign_id is not None:
            _validate_safe_identifier(self.campaign_id, field_name="campaign_id")
        if self.max_failures is not None and self.max_failures < 1:
            raise ValueError(f"WorkflowRunOptions.max_failures must be >= 1, got {self.max_failures}")
        if self.concurrency < 1:
            raise ValueError(f"WorkflowRunOptions.concurrency must be >= 1, got {self.concurrency}")
        if type(self.workers) is not int or not 1 <= self.workers <= 32:
            raise ValueError("workers must be an integer in 1..32")
        if self.from_stage is not None:
            _validate_safe_identifier(self.from_stage, field_name="from_stage")


@dataclass(frozen=True, slots=True)
class ModelCeilingOptions(WorkflowRunOptions):
    """Campaign execution options for the model-ceiling workflow."""

    budget_s: float | None = None
    allow_slow_local: bool = False


@dataclass(frozen=True, slots=True)
class CalibrationSimAlignment:
    """Typed Phase B simulator parity and family coverage block inside CalibrationBundleManifest."""

    present: bool = False
    baseline_id: str | None = None
    overall_mape_pct: float | None = None
    overall_p90_ape_pct: float | None = None
    covered_families: tuple[str, ...] = ()
    baseline_fallback_families: tuple[str, ...] = ()
    family_parity: Mapping[str, Any] = field(default_factory=_empty_mapping)
    regression_flags: tuple[str, ...] = ()
    overlay_refs: Mapping[str, str | None] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "baseline_id": self.baseline_id,
            "overall_mape_pct": self.overall_mape_pct,
            "overall_p90_ape_pct": self.overall_p90_ape_pct,
            "covered_families": list(self.covered_families),
            "baseline_fallback_families": list(self.baseline_fallback_families),
            "family_parity": _to_plain_json(self.family_parity),
            "regression_flags": list(self.regression_flags),
            "overlay_refs": _to_plain_json(self.overlay_refs),
        }


@dataclass(frozen=True, slots=True)
class CalibrationBundleManifest:
    """Portable user-space calibration bundle contract (mindie-calibration-bundle/1, Seam W2)."""

    schema_version: Literal["mindie-calibration-bundle/1", "mindie-calibration-bundle/2"] = "mindie-calibration-bundle/1"
    phase: Literal["phase_a_empirical", "phase_b_sim_aligned"] = "phase_a_empirical"
    target_stack: Mapping[str, Any] = field(default_factory=_empty_mapping)
    env_fingerprint_id: str = ""
    artifacts: tuple[ArtifactRecord, ...] = ()
    sim_alignment: CalibrationSimAlignment = field(default_factory=CalibrationSimAlignment)
    stack_fingerprint: str = ""
    campaign_id: str = ""
    created_utc: str = ""
    provenance_tag: str = "user-calibrated-empirical"
    privacy_verified: bool = True
    stages: Mapping[str, Any] = field(default_factory=_empty_mapping)
    empirical_summary: Mapping[str, Any] = field(default_factory=_empty_mapping)
    bundle_sha256: str = ""

    def __post_init__(self) -> None:
        if self.schema_version not in {"mindie-calibration-bundle/1", "mindie-calibration-bundle/2"}:
            raise ValueError(f"Unsupported CalibrationBundleManifest schema_version: {self.schema_version!r}")
        if self.phase not in ("phase_a_empirical", "phase_b_sim_aligned"):
            raise ValueError(f"Unsupported CalibrationBundleManifest phase: {self.phase!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema_version,
            "schema_version": self.schema_version,
            "bundle_version": 1,
            "phase": self.phase,
            "bundle_tier": self.phase,
            "provenance_tag": self.provenance_tag,
            "stack_fingerprint": self.stack_fingerprint,
            "env_fingerprint_id": self.env_fingerprint_id,
            "campaign_id": self.campaign_id,
            "created_utc": self.created_utc,
            "privacy_verified": self.privacy_verified,
            "target_stack": _to_plain_json(self.target_stack),
            "stages": _to_plain_json(self.stages),
            "empirical_summary": _to_plain_json(self.empirical_summary),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "sim_alignment": self.sim_alignment.to_dict(),
            "bundle_sha256": self.bundle_sha256,
        }


@dataclass(frozen=True, slots=True)
class ModelBlueprint:
    """Canonical zero-tensor-I/O model architecture & weight blueprint (mindie-model-blueprint/1)."""

    schema_version: Literal["mindie-model-blueprint/1"] = "mindie-model-blueprint/1"
    model_id: str = ""
    blueprint_sha256: str = ""
    source: Mapping[str, Any] = field(default_factory=_empty_mapping)
    architecture: Mapping[str, Any] = field(default_factory=_empty_mapping)
    quantization: Mapping[str, Any] = field(default_factory=_empty_mapping)
    weight_accounting: Mapping[str, Any] = field(default_factory=_empty_mapping)
    sim_config_projection: Mapping[str, Any] = field(default_factory=_empty_mapping)
    warnings: tuple[str, ...] = ()
    provenance: str = "safetensors-headers"

    def __post_init__(self) -> None:
        if self.schema_version != "mindie-model-blueprint/1":
            raise ValueError(f"Unsupported ModelBlueprint schema_version: {self.schema_version!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema_version,
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "blueprint_sha256": self.blueprint_sha256,
            "provenance": self.provenance,
            "source": _to_plain_json(self.source),
            "architecture": _to_plain_json(self.architecture),
            "quantization": _to_plain_json(self.quantization),
            "weight_accounting": _to_plain_json(self.weight_accounting),
            "sim_config_projection": _to_plain_json(self.sim_config_projection),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class UnitContext:
    """Execution context injected into every UnitExecutor call with barrier/artifact/cancel hooks."""

    campaign_id: str
    campaign_dir: Path
    stage_dir: Path
    work_dir: Path
    unit_spec: WorkUnitSpec
    idempotency_key: str
    attempt_no: int
    attempt_id: str = ""
    generation: int = 1
    cancel_token: Any | None = None
    _pre_dispatch_cb: Callable[..., None] | None = None
    _register_artifact_cb: Callable[..., ArtifactRecord] | None = None
    _cancel_check_cb: Callable[[], bool] | None = None

    def register_pre_dispatch(
        self,
        *,
        remote_job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        remote_host: str | None = None,
        lease_id: str | None = None,
        fence_token: int | None = None,
    ) -> None:
        """Persist RUNNING + in_flight + remote_job_id before triggering external side effects."""
        if self._pre_dispatch_cb is not None:
            self._pre_dispatch_cb(
                remote_job_id=remote_job_id,
                metadata=metadata,
                remote_host=remote_host,
                lease_id=lease_id,
                fence_token=fence_token,
            )

    def register_artifact(
        self,
        name: str,
        path: str | Path,
        kind: str = "artifact",
        *,
        schema_version: str = "mindie-artifact/1",
        location_type: Literal["local", "remote_ref"] = "local",
        host_alias: str | None = None,
        sha256: str | None = None,
        size_bytes: int | None = None,
        qualified: bool = True,
    ) -> ArtifactRecord:
        """Seal and register a local or remote artifact for the current unit attempt."""
        if self._register_artifact_cb is not None:
            return self._register_artifact_cb(
                name=name,
                path=path,
                kind=kind,
                schema_version=schema_version,
                location_type=location_type,
                host_alias=host_alias,
                sha256=sha256,
                size_bytes=size_bytes,
                qualified=qualified,
            )
        return ArtifactRecord(
            name=name,
            path=str(path),
            kind=kind,
            schema_version=schema_version,
            location_type=location_type,
            host_alias=host_alias,
            sha256=sha256,
            size_bytes=0 if size_bytes is None else size_bytes,
            generation=self.generation,
            qualified=qualified,
            unit_id=self.unit_spec.unit_id,
            attempt_id=self.attempt_id or None,
        )

    def check_cancelled(self) -> bool:
        """Return True when the campaign received SIGINT/SIGTERM or an explicit cancellation."""
        if self._cancel_check_cb is None:
            return False
        return bool(self._cancel_check_cb())

    def raise_if_cancelled(self) -> None:
        """Raise CampaignCancelledError immediately if cancellation has been requested."""
        if self.check_cancelled():
            raise CampaignCancelledError(self.campaign_id, "cancelled during unit execution")


class UnitExecutor(Protocol):
    """Callable protocol executing a single campaign work unit."""

    def __call__(self, ctx: UnitContext) -> UnitExecutionResult: ...


class ReconcileRunningHook(Protocol):
    """Optional crash-recovery hook classifying stale RUNNING units on --resume."""

    def __call__(self, unit: UnitRecord) -> UnitExecutionResult | None: ...


class WorkflowRunner(Protocol):
    """Callable protocol invoked by CLI dispatch for a registered workflow type."""

    def __call__(
        self,
        options: WorkflowRunOptions,
        params: Mapping[str, Any],
    ) -> CampaignSummary: ...


class WorkflowRegistry:
    """In-memory registry mapping WorkflowType -> WorkflowRunner for clean CLI dispatch."""

    __slots__ = ("_runners",)

    def __init__(self) -> None:
        self._runners: dict[WorkflowType, WorkflowRunner] = {}

    def register(self, workflow_type: WorkflowType | str, runner: WorkflowRunner) -> None:
        wf = WorkflowType(workflow_type)
        self._runners[wf] = runner

    def resolve(self, workflow_type: WorkflowType | str) -> WorkflowRunner:
        wf = WorkflowType(workflow_type)
        if wf not in self._runners:
            raise KeyError(f"Workflow runner not registered: {wf.value}")
        return self._runners[wf]

    def has(self, workflow_type: WorkflowType | str) -> bool:
        return workflow_type in self._runners

    def list_registered(self) -> tuple[WorkflowType, ...]:
        return tuple(sorted(self._runners, key=lambda item: item.value))


DEFAULT_WORKFLOW_REGISTRY = WorkflowRegistry()
