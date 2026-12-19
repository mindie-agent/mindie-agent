# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib-only canonical sanitizer report, identity binding, and gate contracts.

[Role] Shared wire and evaluation contracts between the sole sanitizer producer
(`mindie_agent.debugger.sanitize`), cross-image identity binder
(`mindie_agent.integrations.kernel_bridge`), and pure typed evaluator
(`mindie_agent.kernel.evaluate`).
[Invariants]
- Pure Python stdlib + sibling `contracts` imports only; zero I/O or third-party deps.
- All records are `@dataclass(frozen=True, slots=True)` with `Literal` / `StrEnum` fields.
- Explicitly distinguishes `requested_scope` vs `achieved_scope` and freezes required check keys.
[Timeouts & Locks] Pure type declarations and deterministic validation only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

from .kernel import Verdict, require_sha256

__all__ = (
    "ALLOWED_INSTRUMENTATION_DELTA",
    "NON_RECONSTRUCTIBLE_PRODUCER_VETO_PREFIXES",
    "SANITIZER_REPORT_SCHEMA",
    "VALID_EXECUTION_MODES",
    "VALID_QUALIFICATION_SCOPES",
    "VALID_SANITIZER_BACKENDS",
    "VALID_SANITIZER_TOOLS",
    "FindingSeverity",
    "MemoryBoundaryClassification",
    "MemoryBoundaryTier",
    "SanitizerBackend",
    "SanitizerCapabilityProbe",
    "SanitizerCheckEvaluation",
    "SanitizerExecutionMode",
    "SanitizerFinding",
    "SanitizerGateSummary",
    "SanitizerImageIdentity",
    "SanitizerQualificationScope",
    "SanitizerRequiredCheck",
    "SanitizerRunReport",
    "SanitizerTool",
    "VerificationScope",
    "classify_memory_access_boundary",
)

SANITIZER_REPORT_SCHEMA = "mindie.sanitizer-run-report/2"

SanitizerBackend = Literal["mssanitizer", "npu-check"]
SanitizerTool = Literal["memcheck", "synccheck", "racecheck"]
SanitizerExecutionMode = Literal[
    "direct_elf",
    "standalone_binary",
    "python_script",
    "pytorch_process",
    "unknown",
]
FindingSeverity = Literal["error", "warning"]
SanitizerQualificationScope = Literal[
    "target_entry_qualified",
    "process_level_clean_completion",
    "unqualified",
]
MemoryBoundaryTier = Literal[
    "in_bounds",
    "alignment_padding_region",
    "logical_oob_within_aligned_alloc",
    "beyond_driver_allocation",
]

VALID_SANITIZER_BACKENDS: frozenset[str] = frozenset({"mssanitizer", "npu-check"})
VALID_SANITIZER_TOOLS: frozenset[str] = frozenset({"memcheck", "synccheck", "racecheck"})
VALID_EXECUTION_MODES: frozenset[str] = frozenset(
    {"direct_elf", "standalone_binary", "python_script", "pytorch_process", "unknown"}
)
VALID_QUALIFICATION_SCOPES: frozenset[str] = frozenset(
    {"target_entry_qualified", "process_level_clean_completion", "unqualified"}
)
NON_RECONSTRUCTIBLE_PRODUCER_VETO_PREFIXES: tuple[str, ...] = (
    "binary_modified_during_sanitizer_run",
    "missing_wrapper_load_receipt",
    "wrapper_load_receipt_mismatch",
    "invalid_wrapper_load_receipt",
    "stale_or_preexisting_load_receipt",
)

# Explicit allowlist of instrumentation-only compile/debug flag deltas permitted between
# a release image and its sanitizer-instrumented twin. Any functional, tile, arch, or
# numeric/layout flag delta MUST be rejected during cross-image identity binding.
ALLOWED_INSTRUMENTATION_DELTA: frozenset[str] = frozenset(
    {
        "-g",
        "-g1",
        "-g2",
        "-g3",
        "-lineinfo",
        "-gline-tables-only",
        "--cce-enable-sanitizer",
        "-O0",
        "-O1",
        "-fno-omit-frame-pointer",
        "-DMINDIE_SANITIZER",
        "-DMINDIE_SANITIZER=1",
        "-DMINDIE_ENABLE_SANITIZER=1",
    }
)

_JsonValue: TypeAlias = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]


def _require_nonempty(value: str | None, field: str) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{field} must be a non-empty string without NUL bytes")


def _optional_str(raw: Mapping[str, object], key: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{key} must be a string or null")
    return val


@dataclass(frozen=True, slots=True)
class SanitizerFinding:
    """One parsed sanitizer error or warning finding."""

    severity: FindingSeverity
    category: str
    pc_hex: str | None
    offset_hex: str | None
    source_location: str | None
    raw_line: str
    core_type: str | None = None
    kernel_name: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in ("error", "warning"):
            raise ValueError(f"unsupported finding severity: {self.severity!r}")
        _require_nonempty(self.category, "category")
        if not isinstance(self.raw_line, str):
            raise ValueError("raw_line must be a string")

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "severity": self.severity,
            "category": self.category,
            "pc_hex": self.pc_hex,
            "offset_hex": self.offset_hex,
            "source_location": self.source_location,
            "raw_line": self.raw_line,
            "core_type": self.core_type,
            "kernel_name": self.kernel_name,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SanitizerFinding:
        sev = raw.get("severity")
        if sev == "error":
            severity: FindingSeverity = "error"
        elif sev == "warning":
            severity = "warning"
        else:
            raise ValueError(f"invalid finding severity: {sev!r}")
        cat = raw.get("category")
        line = raw.get("raw_line")
        if not isinstance(cat, str) or not isinstance(line, str):
            raise ValueError("finding requires string category and raw_line")
        return cls(
            severity=severity,
            category=cat,
            pc_hex=_optional_str(raw, "pc_hex"),
            offset_hex=_optional_str(raw, "offset_hex"),
            source_location=_optional_str(raw, "source_location"),
            raw_line=line,
            core_type=_optional_str(raw, "core_type"),
            kernel_name=_optional_str(raw, "kernel_name"),
        )


@dataclass(frozen=True, slots=True)
class SanitizerImageIdentity:
    """Cross-image provenance binding a sanitizer-instrumented binary to its release twin."""

    variant: str | None = None
    entry: str | None = None
    artifact_sha256: str | None = None
    release_artifact_sha256: str | None = None
    source_sha256: str | None = None
    headers_sha256: str | None = None
    gen_params_sha256: str | None = None
    abi_sha256: str | None = None
    sku: str | None = None
    toolchain: str | None = None
    numeric_layout_policy: str | None = None
    instrumentation_delta: tuple[str, ...] = ()
    case_id: str | None = None
    worker_id: str | None = None
    run_id: str | None = None
    backend_kind: str | None = None

    def __post_init__(self) -> None:
        for sha_val in (
            self.artifact_sha256,
            self.release_artifact_sha256,
            self.source_sha256,
            self.headers_sha256,
            self.gen_params_sha256,
            self.abi_sha256,
        ):
            if sha_val is not None:
                require_sha256(sha_val)
        for text_field, text_val in (
            ("variant", self.variant),
            ("entry", self.entry),
            ("sku", self.sku),
            ("toolchain", self.toolchain),
            ("numeric_layout_policy", self.numeric_layout_policy),
            ("case_id", self.case_id),
            ("worker_id", self.worker_id),
            ("run_id", self.run_id),
            ("backend_kind", self.backend_kind),
        ):
            _require_nonempty(text_val, text_field)
        if not isinstance(self.instrumentation_delta, tuple) or any(
            not isinstance(flag, str) or not flag.strip() or "\x00" in flag
            for flag in self.instrumentation_delta
        ):
            raise ValueError("instrumentation_delta must be a tuple of non-empty flag strings")

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "variant": self.variant,
            "entry": self.entry,
            "artifact_sha256": self.artifact_sha256,
            "release_artifact_sha256": self.release_artifact_sha256,
            "source_sha256": self.source_sha256,
            "headers_sha256": self.headers_sha256,
            "gen_params_sha256": self.gen_params_sha256,
            "abi_sha256": self.abi_sha256,
            "sku": self.sku,
            "toolchain": self.toolchain,
            "numeric_layout_policy": self.numeric_layout_policy,
            "instrumentation_delta": list(self.instrumentation_delta),
            "case_id": self.case_id,
            "worker_id": self.worker_id,
            "run_id": self.run_id,
            "backend_kind": self.backend_kind,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SanitizerImageIdentity:
        if not isinstance(raw, Mapping):
            raise ValueError("identity must be a JSON object")
        delta_raw: object = (
            raw["instrumentation_delta"]
            if "instrumentation_delta" in raw and raw["instrumentation_delta"] is not None
            else ()
        )
        if isinstance(delta_raw, (str, bytes)) or not isinstance(delta_raw, (list, tuple)):
            raise ValueError("instrumentation_delta must be a list of strings")
        delta: list[str] = []
        for item in delta_raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("instrumentation_delta entries must be non-empty strings")
            delta.append(item)
        return cls(
            variant=_optional_str(raw, "variant"),
            entry=_optional_str(raw, "entry"),
            artifact_sha256=_optional_str(raw, "artifact_sha256"),
            release_artifact_sha256=_optional_str(raw, "release_artifact_sha256"),
            source_sha256=_optional_str(raw, "source_sha256"),
            headers_sha256=_optional_str(raw, "headers_sha256"),
            gen_params_sha256=_optional_str(raw, "gen_params_sha256"),
            abi_sha256=_optional_str(raw, "abi_sha256"),
            sku=_optional_str(raw, "sku"),
            toolchain=_optional_str(raw, "toolchain"),
            numeric_layout_policy=_optional_str(raw, "numeric_layout_policy"),
            instrumentation_delta=tuple(delta),
            case_id=_optional_str(raw, "case_id"),
            worker_id=_optional_str(raw, "worker_id"),
            run_id=_optional_str(raw, "run_id"),
            backend_kind=_optional_str(raw, "backend_kind"),
        )


@dataclass(frozen=True, slots=True)
class SanitizerRequiredCheck:
    """Frozen required check tuple `(variant, entry, backend, tool, case)` for safety verification."""

    variant: str
    entry: str
    backend: SanitizerBackend
    tool: SanitizerTool
    case_id: str

    def __post_init__(self) -> None:
        _require_nonempty(self.variant, "variant")
        _require_nonempty(self.entry, "entry")
        _require_nonempty(self.case_id, "case_id")
        if self.backend not in VALID_SANITIZER_BACKENDS:
            raise ValueError(f"unsupported sanitizer backend: {self.backend!r}")
        if self.tool not in VALID_SANITIZER_TOOLS:
            raise ValueError(f"unsupported sanitizer tool: {self.tool!r}")

    @property
    def key(self) -> tuple[str, str, SanitizerBackend, SanitizerTool, str]:
        return (self.variant, self.entry, self.backend, self.tool, self.case_id)

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "variant": self.variant,
            "entry": self.entry,
            "backend": self.backend,
            "tool": self.tool,
            "case": self.case_id,
        }

    @classmethod
    def parse_spec(cls, spec: str) -> SanitizerRequiredCheck:
        """Parse `VARIANT:ENTRY:BACKEND:TOOL:CASE` into a validated frozen check key."""
        if not isinstance(spec, str):
            raise ValueError("required sanitizer check spec must be a string")
        parts = spec.split(":")
        if len(parts) != 5 or any(not p.strip() for p in parts):
            raise ValueError(
                f"invalid --require-sanitizer-check spec {spec!r}; "
                "expected VARIANT:ENTRY:BACKEND:TOOL:CASE"
            )
        variant, entry, raw_backend, raw_tool, case_id = (p.strip() for p in parts)
        if raw_backend == "mssanitizer":
            backend: SanitizerBackend = "mssanitizer"
        elif raw_backend == "npu-check":
            backend = "npu-check"
        else:
            raise ValueError(f"unsupported sanitizer backend in spec: {raw_backend!r}")
        if raw_tool == "memcheck":
            tool: SanitizerTool = "memcheck"
        elif raw_tool == "synccheck":
            tool = "synccheck"
        elif raw_tool == "racecheck":
            tool = "racecheck"
        else:
            raise ValueError(f"unsupported sanitizer tool in spec: {raw_tool!r}")
        return cls(variant=variant, entry=entry, backend=backend, tool=tool, case_id=case_id)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SanitizerRequiredCheck:
        if not isinstance(raw, Mapping):
            raise ValueError("required check entry must be a JSON object")
        variant = raw.get("variant")
        entry = raw.get("entry")
        raw_backend = raw.get("backend")
        raw_tool = raw.get("tool")
        case_id = raw.get("case") if "case" in raw else raw.get("case_id")
        if not all(isinstance(v, str) and v.strip() for v in (variant, entry, raw_backend, raw_tool, case_id)):
            raise ValueError("required check requires non-empty string fields: variant, entry, backend, tool, case")
        assert isinstance(variant, str) and isinstance(entry, str) and isinstance(case_id, str)
        if raw_backend == "mssanitizer":
            backend: SanitizerBackend = "mssanitizer"
        elif raw_backend == "npu-check":
            backend = "npu-check"
        else:
            raise ValueError(f"unsupported sanitizer backend: {raw_backend!r}")
        if raw_tool == "memcheck":
            tool: SanitizerTool = "memcheck"
        elif raw_tool == "synccheck":
            tool = "synccheck"
        elif raw_tool == "racecheck":
            tool = "racecheck"
        else:
            raise ValueError(f"unsupported sanitizer tool: {raw_tool!r}")
        return cls(variant=variant, entry=entry, backend=backend, tool=tool, case_id=case_id)


@dataclass(frozen=True, slots=True)
class SanitizerCapabilityProbe:
    """Explicit capability probe result for `(backend, tool_version, sku, execution_mode, tool)`."""

    backend: SanitizerBackend
    tool_version: str | None
    sku: str | None
    execution_mode: SanitizerExecutionMode
    tool: SanitizerTool
    available: bool
    supported: bool
    reason: str

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "backend": self.backend,
            "tool_version": self.tool_version,
            "sku": self.sku,
            "execution_mode": self.execution_mode,
            "tool": self.tool,
            "available": self.available,
            "supported": self.supported,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class SanitizerRunReport:
    """Canonical report emitted solely by `mindie_agent.debugger.sanitize`."""

    schema: str
    backend: SanitizerBackend
    tool: SanitizerTool
    exit_code: int | None
    timed_out: bool
    elapsed_s: float
    passed: bool
    verdict: Verdict
    failure_reasons: tuple[str, ...]
    verified_kernel_hits: int
    target_kernel: str | None
    error_count: int
    warning_count: int
    findings: tuple[SanitizerFinding, ...]
    raw_log_path: str | None
    unfinished_kernel_launches: int = 0
    tool_version: str | None = None
    execution_mode: SanitizerExecutionMode = "unknown"
    sync_completed: bool = False
    expected_calls: int | None = None
    harness_calls: int | None = None
    start_count: int = 0
    end_count: int = 0
    dangerous_warning_count: int = 0
    raw_log_sha256: str | None = None
    identity: SanitizerImageIdentity | None = None
    output_truncated: bool = False
    qualification_scope: SanitizerQualificationScope = "unqualified"
    target_entry_qualified: bool = False
    process_level_clean_completion: bool = False
    producer_veto_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != SANITIZER_REPORT_SCHEMA:
            raise ValueError(f"unsupported sanitizer report schema: {self.schema!r}")
        if self.backend not in VALID_SANITIZER_BACKENDS:
            raise ValueError(f"unsupported sanitizer backend: {self.backend!r}")
        if self.tool not in VALID_SANITIZER_TOOLS:
            raise ValueError(f"unsupported sanitizer tool: {self.tool!r}")
        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"unsupported execution_mode: {self.execution_mode!r}")
        if not isinstance(self.verdict, Verdict):
            raise ValueError(f"verdict must be a Verdict enum, got {self.verdict!r}")
        if type(self.output_truncated) is not bool:
            raise ValueError("output_truncated must be a boolean")
        if self.qualification_scope not in VALID_QUALIFICATION_SCOPES:
            raise ValueError(f"unsupported qualification_scope: {self.qualification_scope!r}")
        if type(self.target_entry_qualified) is not bool:
            raise ValueError("target_entry_qualified must be a boolean")
        if type(self.process_level_clean_completion) is not bool:
            raise ValueError("process_level_clean_completion must be a boolean")
        if not isinstance(self.producer_veto_reasons, tuple) or any(
            not isinstance(reason, str) or not reason.strip() or "\x00" in reason
            for reason in self.producer_veto_reasons
        ):
            raise ValueError("producer_veto_reasons must be a tuple of non-empty strings without NUL bytes")
        if self.target_entry_qualified and self.qualification_scope != "target_entry_qualified":
            raise ValueError("target_entry_qualified=True requires qualification_scope='target_entry_qualified'")
        if self.producer_veto_reasons and (
            self.passed
            or self.verdict is Verdict.PASS
            or self.target_entry_qualified
            or self.process_level_clean_completion
            or self.qualification_scope != "unqualified"
        ):
            raise ValueError("producer_veto_reasons cannot coexist with PASS or qualified completion")
        if self.raw_log_sha256 is not None:
            require_sha256(self.raw_log_sha256)
        if not math.isfinite(self.elapsed_s) or self.elapsed_s < 0.0:
            raise ValueError("elapsed_s must be finite and non-negative")

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "schema": self.schema,
            "backend": self.backend,
            "tool": self.tool,
            "tool_version": self.tool_version,
            "execution_mode": self.execution_mode,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "output_truncated": self.output_truncated,
            "elapsed_s": self.elapsed_s,
            "verdict": self.verdict.value,
            "passed": self.passed,
            "qualification_scope": self.qualification_scope,
            "target_entry_qualified": self.target_entry_qualified,
            "process_level_clean_completion": self.process_level_clean_completion,
            "producer_veto_reasons": list(self.producer_veto_reasons),
            "failure_reasons": list(self.failure_reasons),
            "sync_completed": self.sync_completed,
            "target_kernel": self.target_kernel,
            "expected_calls": self.expected_calls,
            "harness_calls": self.harness_calls,
            "start_count": self.start_count,
            "end_count": self.end_count,
            "verified_kernel_hits": self.verified_kernel_hits,
            "unfinished_kernel_launches": self.unfinished_kernel_launches,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "dangerous_warning_count": self.dangerous_warning_count,
            "findings": [item.to_dict() for item in self.findings],
            "raw_log_path": self.raw_log_path,
            "raw_log_sha256": self.raw_log_sha256,
            "identity": self.identity.to_dict() if self.identity is not None else None,
        }


@dataclass(frozen=True, slots=True)
class SanitizerCheckEvaluation:
    """Evaluated outcome for one frozen required check `(variant, entry, backend, tool, case)`."""

    check: SanitizerRequiredCheck
    verdict: Verdict
    report_path: str | None
    raw_log_path: str | None
    raw_log_sha256: str | None
    reparsed_in_place: bool
    starts: int
    ends: int
    harness_calls: int | None
    expected_calls: int | None
    verified_hits: int
    unfinished_launches: int
    errors: int | None
    dangerous_warnings: int
    rc: int | None
    identity_verified: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "check": self.check.to_dict(),
            "verdict": self.verdict.value,
            "report_path": self.report_path,
            "raw_log_path": self.raw_log_path,
            "raw_log_sha256": self.raw_log_sha256,
            "reparsed_in_place": self.reparsed_in_place,
            "starts": self.starts,
            "ends": self.ends,
            "harness_calls": self.harness_calls,
            "expected_calls": self.expected_calls,
            "verified_hits": self.verified_hits,
            "unfinished_launches": self.unfinished_launches,
            "errors": self.errors,
            "dangerous_warnings": self.dangerous_warnings,
            "rc": self.rc,
            "identity_verified": self.identity_verified,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class SanitizerGateSummary:
    """Aggregated sanitizer gate verdict across a frozen required check set."""

    verdict: Verdict
    required_checks: tuple[SanitizerRequiredCheck, ...]
    evaluated_checks: tuple[SanitizerCheckEvaluation, ...]
    missing_checks: tuple[SanitizerRequiredCheck, ...]
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "verdict": self.verdict.value,
            "required_checks": [c.to_dict() for c in self.required_checks],
            "evaluated_checks": [e.to_dict() for e in self.evaluated_checks],
            "missing_checks": [m.to_dict() for m in self.missing_checks],
            "failures": list(self.failures),
        }


@dataclass(frozen=True, slots=True)
class VerificationScope:
    """Explicit separation between requested and actually achieved verification scopes."""

    requested_scope: tuple[str, ...]
    achieved_scope: tuple[str, ...]

    def __post_init__(self) -> None:
        if any(scope not in self.requested_scope for scope in self.achieved_scope):
            raise ValueError("achieved_scope must be a subset of requested_scope")


@dataclass(frozen=True, slots=True)
class MemoryBoundaryClassification:
    """3-tier OOB boundary classification distinguishing logical, alignment-padding, and driver OOB."""

    tier: MemoryBoundaryTier
    logical_bytes: int
    alignment_bytes: int
    aligned_bytes: int
    driver_alloc_bytes: int
    access_offset: int
    access_bytes: int
    access_end: int
    expected_npu_check_detects: bool
    expected_mssanitizer_detects: bool
    requires_logical_bounds_check: bool
    reason: str

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "tier": self.tier,
            "logical_bytes": self.logical_bytes,
            "alignment_bytes": self.alignment_bytes,
            "aligned_bytes": self.aligned_bytes,
            "driver_alloc_bytes": self.driver_alloc_bytes,
            "access_offset": self.access_offset,
            "access_bytes": self.access_bytes,
            "access_end": self.access_end,
            "expected_npu_check_detects": self.expected_npu_check_detects,
            "expected_mssanitizer_detects": self.expected_mssanitizer_detects,
            "requires_logical_bounds_check": self.requires_logical_bounds_check,
            "reason": self.reason,
        }


def classify_memory_access_boundary(
    *,
    logical_bytes: int,
    driver_alloc_bytes: int,
    access_offset: int,
    access_bytes: int,
    alignment_bytes: int = 32,
) -> MemoryBoundaryClassification:
    """Classify a device memory access into in-bounds or one of the 3 Ascend OOB boundary tiers.

    Tiers:
    1. ``alignment_padding_region``: crosses ``logical_bytes`` but stays inside
       ``align_up(logical_bytes, alignment_bytes)`` (32B Ascend DMA/UB alignment tail).
    2. ``logical_oob_within_aligned_alloc``: crosses ``aligned_bytes`` yet remains inside a larger
       aligned driver/pool allocation ``driver_alloc_bytes``.
    3. ``beyond_driver_allocation``: underflows ``0`` or exceeds ``driver_alloc_bytes`` (the
       boundary that hardware/driver-level ``npu-check`` and ``mssanitizer`` memcheck can catch).
    """
    for name, val in (
        ("logical_bytes", logical_bytes),
        ("driver_alloc_bytes", driver_alloc_bytes),
        ("access_bytes", access_bytes),
        ("alignment_bytes", alignment_bytes),
    ):
        if type(val) is not int or val <= 0:
            raise ValueError(f"{name} must be a positive integer, got {val!r}")
    if type(access_offset) is not int:
        raise ValueError(f"access_offset must be an integer, got {access_offset!r}")

    aligned_bytes = ((logical_bytes + alignment_bytes - 1) // alignment_bytes) * alignment_bytes
    if driver_alloc_bytes < aligned_bytes:
        raise ValueError(
            f"driver_alloc_bytes ({driver_alloc_bytes}) must be >= aligned_bytes ({aligned_bytes})"
        )
    access_end = access_offset + access_bytes

    if access_offset < 0 or access_end > driver_alloc_bytes:
        return MemoryBoundaryClassification(
            tier="beyond_driver_allocation",
            logical_bytes=logical_bytes,
            alignment_bytes=alignment_bytes,
            aligned_bytes=aligned_bytes,
            driver_alloc_bytes=driver_alloc_bytes,
            access_offset=access_offset,
            access_bytes=access_bytes,
            access_end=access_end,
            expected_npu_check_detects=True,
            expected_mssanitizer_detects=True,
            requires_logical_bounds_check=False,
            reason=(
                f"access [{access_offset}, {access_end}) crosses driver allocation [0, {driver_alloc_bytes}); "
                "detectable by driver/sanitizer memcheck"
            ),
        )
    if access_end <= logical_bytes:
        return MemoryBoundaryClassification(
            tier="in_bounds",
            logical_bytes=logical_bytes,
            alignment_bytes=alignment_bytes,
            aligned_bytes=aligned_bytes,
            driver_alloc_bytes=driver_alloc_bytes,
            access_offset=access_offset,
            access_bytes=access_bytes,
            access_end=access_end,
            expected_npu_check_detects=False,
            expected_mssanitizer_detects=False,
            requires_logical_bounds_check=False,
            reason=f"access [{access_offset}, {access_end}) is strictly inside logical bounds [0, {logical_bytes})",
        )
    if access_end <= aligned_bytes:
        return MemoryBoundaryClassification(
            tier="alignment_padding_region",
            logical_bytes=logical_bytes,
            alignment_bytes=alignment_bytes,
            aligned_bytes=aligned_bytes,
            driver_alloc_bytes=driver_alloc_bytes,
            access_offset=access_offset,
            access_bytes=access_bytes,
            access_end=access_end,
            expected_npu_check_detects=False,
            expected_mssanitizer_detects=False,
            requires_logical_bounds_check=True,
            reason=(
                f"access [{access_offset}, {access_end}) enters {alignment_bytes}B alignment padding "
                f"[{logical_bytes}, {aligned_bytes}); invisible to driver-level memcheck"
            ),
        )
    return MemoryBoundaryClassification(
        tier="logical_oob_within_aligned_alloc",
        logical_bytes=logical_bytes,
        alignment_bytes=alignment_bytes,
        aligned_bytes=aligned_bytes,
        driver_alloc_bytes=driver_alloc_bytes,
        access_offset=access_offset,
        access_bytes=access_bytes,
        access_end=access_end,
        expected_npu_check_detects=False,
        expected_mssanitizer_detects=False,
        requires_logical_bounds_check=True,
        reason=(
            f"access [{access_offset}, {access_end}) exceeds aligned logical tensor ({aligned_bytes}B) "
            f"but stays within driver allocation ({driver_alloc_bytes}B); requires explicit logical bounds check"
        ),
    )
