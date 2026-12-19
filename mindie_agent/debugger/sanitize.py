# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sole canonical producer and raw-log re-parser for `mindie dbg sanitize` (`mssanitizer` | `npu-check`).

[Role] Execute timeout-isolated Ascend sanitizer checks (`mssanitizer` or `npu-check`) inside an
owned process group, persist raw logs with SHA-256 integrity, emit canonical
`mindie.sanitizer-run-report/2` reports, symbolize unresolved device PCs via sibling
`mindie_agent.debugger.exception_dump.PcSourceMapper`, and re-parse original raw logs in-place
for `mindie kernel verify` while ignoring self-reported booleans.
[Invariants]
- Pure Python control-plane at top level: zero `torch`/`torch_npu` imports, zero `mindie_agent.kernel` imports.
- Subprocesses route exclusively through `mindie_agent.core.process.run_owned` with `kill_tree=True`.
- Every `except OSError` is preceded by `except TimeoutError: raise`.
- Zero silent fallback between `npu-check` and `mssanitizer`: missing binaries or unsupported
  `(backend, sku, execution_mode, tool)` combinations return explicit `Verdict.TOOL_UNAVAILABLE`.
- Direct-ELF `mssanitizer` strictly enforces `starts == ends == harness_calls == expected_calls == verified_hits > 0`,
  zero unfinished launches, zero errors/dangerous warnings, `rc == 0`, and non-truncated raw logs.
[Timeouts & Locks] Bounded by `SanitizerRunConfig.timeout_s` via `Deadline.from_timeout`.
[Side-Effect Policy] Zero side effects on import; writes raw logs/reports only to explicit paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from mindie_agent.contracts.kernel import SanitizerReport, Verdict, resolve_scaffold_sku
from mindie_agent.contracts.sanitizer import (
    NON_RECONSTRUCTIBLE_PRODUCER_VETO_PREFIXES,
    SANITIZER_REPORT_SCHEMA,
    VALID_EXECUTION_MODES,
    VALID_SANITIZER_BACKENDS,
    VALID_SANITIZER_TOOLS,
    FindingSeverity,
    MemoryBoundaryClassification,
    MemoryBoundaryTier,
    SanitizerBackend,
    SanitizerCapabilityProbe,
    SanitizerExecutionMode,
    SanitizerFinding,
    SanitizerImageIdentity,
    SanitizerQualificationScope,
    SanitizerRunReport,
    SanitizerTool,
    classify_memory_access_boundary,
)
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.debugger.exception_dump import PcSourceMapper

__all__ = (
    "LOAD_RECEIPT_OUT_ENV",
    "SANITIZER_REPORT_SCHEMA",
    "FindingSeverity",
    "MemoryBoundaryClassification",
    "MemoryBoundaryTier",
    "SanitizerBackend",
    "SanitizerCapabilityProbe",
    "SanitizerExecutionMode",
    "SanitizerFinding",
    "SanitizerImageIdentity",
    "SanitizerQualificationScope",
    "SanitizerRunConfig",
    "SanitizerRunReport",
    "SanitizerTool",
    "classify_memory_access_boundary",
    "load_and_reparse_sanitizer_report",
    "parse_direct_elf_sanitizer_log",
    "parse_mssanitizer_output",
    "parse_npu_check_output",
    "probe_sanitizer_capability",
    "run_isolated_sanitizer",
    "symbolize_findings",
)

LOAD_RECEIPT_OUT_ENV = "MINDIE_LOAD_RECEIPT_OUT"

_MAX_SANITIZER_CAPTURE_BYTES = 32 * 1024 * 1024
_DEFAULT_SYMBOLIZER_TIMEOUT_S = 15.0
_NPU_CHECK_SUPPORTED_SKUS: frozenset[str] = frozenset({"Ascend950DT_9582"})
_NPU_CHECK_SUPPORTED_TOOLS: frozenset[str] = frozenset({"memcheck", "synccheck"})
_NPU_CHECK_SUPPORTED_MODES: frozenset[str] = frozenset({"standalone_binary"})
_NPU_CHECK_CLEAN_SUMMARY_RE = re.compile(
    r"^(?:no\s+errors?\s+detected|0\s+errors?(?:\s+detected)?|passed|ok)\.?$",
    re.IGNORECASE,
)
_NPU_CHECK_ERROR_COUNT_RE = re.compile(r"\b(?P<n>\d+)\s+errors?\b", re.IGNORECASE)
_NPU_CHECK_HAZARD_WORD_RE = re.compile(
    r"\b(?:fail(?:ed|ure)?|errors?|hazards?|faults?|leaks?|see\s+all\s+detected)\b",
    re.IGNORECASE,
)

# Hazard warning categories that fail the run even when the sanitizer process exits rc=0.
_HAZARD_WARNING_CATEGORIES: frozenset[str] = frozenset(
    {
        "out_of_bounds",
        "illegal_read",
        "illegal_write",
        "misaligned_access",
        "race_hazard",
        "sync_hazard",
        "uninitialized_memory",
        "illegal_free",
        "memcheck_hazard",
    }
)

# Real CANN 9.3.0 mssanitizer kernel launch, finish, and Direct-ELF harness markers.
_DIRECT_ELF_CALLS_RE = re.compile(r"^direct-elf kernel=(?P<kernel>\S+) calls=(?P<calls>\d+)$")
_START_KERNEL_RE = re.compile(
    r"^\[mssanitizer\]\s+Start\s+(?P<tool>\w+)\s+sanitizer\s+on\s+kernel\s+(?P<kernel>.+?)\s*$"
)
_FINISH_KERNEL_RE = re.compile(
    r"^\[mssanitizer\]\s+Sanitizer\s+finished\s+on\s+kernel\s+(?P<kernel>.+?)\.\s+(?P<summary>.+?)\s*$"
)
_FINISH_COUNT_RE = re.compile(r"^(?P<count>\d+)\s+errors?\s+detected\.?$", re.IGNORECASE)

# npu-check markers (legacy `[npu-check]` + real CANN 9.3.0 `========= NPU-CHECK` / `===== npu_check summary =====`).
_NPU_CHECK_START_RE = re.compile(
    r"^\[npu-check\]\s+(?:Start|Checking)\s+(?:(?P<tool>memcheck|synccheck|racecheck)\s+)?(?:on\s+)?kernel\s+(?P<kernel>\S+)",
    re.IGNORECASE,
)
_NPU_CHECK_FINISH_RE = re.compile(
    r"^\[npu-check\]\s+(?:Finish(?:ed)?|Completed)\s+(?:(?P<tool>memcheck|synccheck|racecheck)\s+)?(?:on\s+)?kernel\s+(?P<kernel>\S+)(?:\s+(?P<summary>.*))?$",
    re.IGNORECASE,
)
_NPU_CHECK_DIAG_RE = re.compile(
    r"^\[npu-check\]\s+(?P<sev>ERROR|WARN|WARNING)\s*[:\]]\s*(?P<msg>.+)$",
    re.IGNORECASE,
)
_NPU_CHECK_SYNC_RE = re.compile(
    r"^\[npu-check\]\s+(?:Summary|Stream\s+sync|Device\s+sync(?:\s+completed)?|Check\s+complete)\s*[:\-]?\s*(?P<summary>.*)$",
    re.IGNORECASE,
)
_NPU_CHECK_CANN93_BANNER_RE = re.compile(r"^={5,}\s*NPU-CHECK\b", re.IGNORECASE)
_NPU_CHECK_CANN93_ERR_SUMMARY_RE = re.compile(
    r"^={5,}\s*ERROR\s+SUMMARY\s*:\s*(?P<n>\d+)\s+errors?\b",
    re.IGNORECASE,
)
_NPU_CHECK_CANN93_SUMMARY_HDR_RE = re.compile(r"^={5}\s*npu_check\s+summary\s*={5}$", re.IGNORECASE)
_NPU_CHECK_CANN93_KV_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
_NPU_CHECK_CANN93_FW_ERR_RE = re.compile(r"^framework\s+error\s*:\s*(?P<reason>.+)$", re.IGNORECASE)
_NPU_CHECK_CANN93_INCOMPLETE_RE = re.compile(r"^npu_check\s*:\s*analysis\s+incomplete\b", re.IGNORECASE)
_NPU_CHECK_SYNC_ERROR_KEYS: tuple[str, ...] = (
    "duplicate_opens",
    "unmatched_closes",
    "unconsumed_opens",
    "pending_opens",
    "unconsumed_sync_tokens",
    "wait_without_sync_tokens",
    "counter_overflows",
    "participant_mismatches",
    "sequence_mismatches",
    "invalid_arguments",
)
_NPU_CHECK_INCOMPLETE_COUNTER_KEYS: tuple[str, ...] = (
    "framework_errors",
    "malformed_callbacks",
    "dropped_messages",
    "dropped_device_operations",
    "pending_device_operations",
    "incomplete_host_operations",
    "unverified_lifetime_accesses",
    "inexact_device_operations",
)
_CANN_DIR_VERSION_RE = re.compile(r"(?:^|/)cann-([0-9][A-Za-z0-9._-]+)(?:/|$)")
_INSTALL_INFO_VERSION_RE = re.compile(r"^\s*version\s*=\s*([0-9][A-Za-z0-9._-]+)\s*$", re.MULTILINE)
_MSSANITIZER_VERSION_RE = re.compile(r"\b([0-9]+\.[0-9]+(?:\.[0-9A-Za-z._-]+)?)\b")

# Real CANN 9.3.0 `====== ERROR:` / `========= ERROR:` / `====== WARNING:` / `====== SUMMARY:` headers.
_BLOCK_HEADER_RE = re.compile(r"^={6,9}\s+(?P<sev>ERROR|WARNING)\s*:\s*(?P<msg>.*)$")
_BLOCK_SUMMARY_RE = re.compile(
    r"^={6,9}\s+(?:(?:MEMCHECK|SYNCCHECK|INITCHECK|RACECHECK)\s+)?SUMMARY\s*:\s*(?P<msg>.*)$",
    re.IGNORECASE,
)
_NPU_CHECK_CANN93_SUBSUMMARY_RE = re.compile(
    r"^={6,9}\s+(?:MEMCHECK|SYNCCHECK|INITCHECK|RACECHECK)\s*:\s*(?P<n>\d+)\s+errors?\b",
    re.IGNORECASE,
)
_NPU_CHECK_DEVICE_FRAME_RE = re.compile(
    r"^#\d+\s+(?P<symbol>[A-Za-z_][A-Za-z0-9_<>:(), *&-]*?)\s+in\s+(?P<file>[^\s:]+):(?P<line>[1-9]\d*)(?::\d+)?$"
)
_BLOCK_CONT_RE = re.compile(r"^={6,9}\s+(?P<body>\S.*)$")
_BANNER_LINE_RE = re.compile(r"^={10,}\s*$")

# Secondary standalone mssanitizer diagnostic lines (excluding PyTorch [W...] FunctionLoader lines).
_TAGGED_DIAG_RE = re.compile(
    r"^\[mssanitizer\]\s+(?P<sev>ERROR|WARN|WARNING)\s*[:\]]\s*(?P<msg>.+)$",
    re.IGNORECASE,
)
_STANDALONE_HAZARD_RE = re.compile(
    r"^(?P<sev>ERROR|WARNING)\s*:\s*(?P<msg>.*\b(?:"
    r"out[- ]of[- ]bounds|\boob\b|illegal\s+(?:read|write|free|access)|invalid\s+(?:read|write|access)|"
    r"misaligned|unaligned|data\s+race|race\s+hazard|(?:RAW|WAW|WAR)\s+hazard|"
    r"sync(?:check)?\s+hazard|(?:missing|redundant|unmatched)\s+sync|pipe_barrier|"
    r"uninitialized\s+(?:read|memory)|memcheck|racecheck|synccheck"
    r").*)$",
    re.IGNORECASE,
)

# PC / offset / backtrace extraction regexes grounded in CANN 9.3.0 output.
_PC_CURRENT_RE = re.compile(r"\bpc\s+current\s+0x(?P<hex>[0-9a-fA-F]+)\b", re.IGNORECASE)
_PC_KV_RE = re.compile(
    r"\b(?:current_pc|err_pc|fault_pc|exception_pc|pc)\s*[:=]\s*0x(?P<hex>[0-9a-fA-F]+)\b",
    re.IGNORECASE,
)
_PC_AT_RE = re.compile(r"\bat\s+pc\s+0x(?P<hex>[0-9a-fA-F]+)\b", re.IGNORECASE)
_PC_OFFSET_RE = re.compile(r"\bpc_offset\s*[:=]\s*0x(?P<hex>[0-9a-fA-F]+)\b", re.IGNORECASE)

_OFFSET_KV_RE = re.compile(r"\b(?:pc_offset|offset)\s*[:=]\s*0x(?P<hex>[0-9a-fA-F]+)\b", re.IGNORECASE)
_OFFSET_AT_RE = re.compile(r"\bat\s+offset\s+0x(?P<hex>[0-9a-fA-F]+)\b", re.IGNORECASE)
_RACE_ADDR_RE = re.compile(r"\b(?:RAW|WAW|WAR)\(\)\+0x(?P<hex>[0-9a-fA-F]+)\b")
_MEM_ADDR_RE = re.compile(
    r"\bat\s+0x(?P<hex>[0-9a-fA-F]+)\s+on\s+(?:GM|UB|L1|L0A|L0B|L0C|STACK|BT|FP)\b",
    re.IGNORECASE,
)

_BACKTRACE_FRAME_RE = re.compile(r"#\d+\s+(?P<file>[^\s:]+):(?P<line>[1-9]\d*)(?::\d+)?")
_INLINE_SOURCE_RE = re.compile(
    r"(?P<file>(?:[A-Za-z0-9_./+-]+/)?[A-Za-z0-9_.-]+\.(?:asc|cu|cpp|cc|cxx|c|h|hpp|mlir|py)):(?P<line>[1-9]\d*)(?::\d+)?"
)
_BLOCK_CORE_TYPE_RE = re.compile(
    r"\b(?:core_type\s*[:=\[]\s*(?P<kv>AIC|AIV\d*|MIX|AI_CORE|AI_VECTOR_CORE)|"
    r"type\s*\(\s*(?P<ty>AIC|AIV\d*|MIX)\s*\)|"
    r"block\s+(?:(?P<blk1>aiv|aic)\s*\(\d+\)|\d+\s*\(\s*(?P<blk2>aiv|aic)\s*\)))",
    re.IGNORECASE,
)
_BLOCK_KERNEL_RE = re.compile(
    r"\b(?:on|at)\s+(?:GM|UB|L1|L0A|L0B|L0C|STACK|BT|FP)\s+in\s+(?P<kernel>[A-Za-z_][A-Za-z0-9_.$:-]*)",
    re.IGNORECASE,
)

_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("out_of_bounds", re.compile(r"\b(?:out[- ]of[- ]bounds|oob|out\s+of\s+range)\b", re.IGNORECASE)),
    ("illegal_write", re.compile(r"\b(?:illegal|invalid)\s+(?:(?:GM|UB|L1|L0A|L0B|L0C|L2)\s+)?write\b", re.IGNORECASE)),
    ("illegal_read", re.compile(r"\b(?:illegal|invalid)\s+(?:(?:GM|UB|L1|L0A|L0B|L0C|L2)\s+)?read\b", re.IGNORECASE)),
    ("misaligned_access", re.compile(r"\b(?:misaligned|unaligned|not\s+aligned)\b", re.IGNORECASE)),
    (
        "race_hazard",
        re.compile(r"\b(?:raw|waw|war)\s+hazard\b|\bdata\s+race\b|\brace\s+hazard\b|\bracecheck\b", re.IGNORECASE),
    ),
    (
        "sync_hazard",
        re.compile(
            r"\bsync(?:check)?\s+hazard\b|\bsynchronization\s+pairing\s+mismatch\b|"
            r"\b(?:missing|redundant|unmatched|unpaired|duplicate)\s+(?:sync|set_flag|wait_flag|barrier)\b|"
            r"\b(?:pipe_barrier|set_flag|wait_flag|get_buf|rls_buf|barrier|deadlock|cross[- ]core\s+sync|"
            r"duplicate_opens|unmatched_closes|unconsumed_opens|unconsumed_sync_tokens|wait_without_sync_tokens)\b",
            re.IGNORECASE,
        ),
    ),
    ("uninitialized_memory", re.compile(r"\buninitialized\b|\binitcheck\b", re.IGNORECASE)),
    ("illegal_free", re.compile(r"\b(?:illegal|invalid|double)\s+free\b", re.IGNORECASE)),
    ("memcheck_hazard", re.compile(r"\bmemcheck\b", re.IGNORECASE)),
    ("memory_leak", re.compile(r"\bleakcheck\b|\bdirect\s+leak\b|\bmemory\s+leaks?\b", re.IGNORECASE)),
    ("unused_memory", re.compile(r"\bunused\s+memory\b", re.IGNORECASE)),
)


@dataclass(frozen=True, slots=True)
class SanitizerRunConfig:
    """Configuration for a timeout-isolated `mssanitizer` or `npu-check` invocation."""

    tool: SanitizerTool
    command: tuple[str, ...]
    backend: SanitizerBackend = "mssanitizer"
    target_kernel: str | None = None
    min_expected_hits: int = 1
    expected_calls: int | None = None
    timeout_s: float = 120.0
    binary_path: Path | None = None
    cwd: Path | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()
    execution_mode: SanitizerExecutionMode = "unknown"
    sku: str | None = None
    identity: SanitizerImageIdentity | None = None
    load_receipt_path: Path | None = None

    def __post_init__(self) -> None:
        if self.backend not in VALID_SANITIZER_BACKENDS:
            raise ValueError(
                f"unsupported sanitizer backend {self.backend!r}; expected one of {sorted(VALID_SANITIZER_BACKENDS)}"
            )
        if self.tool not in VALID_SANITIZER_TOOLS:
            raise ValueError(
                f"unsupported sanitizer tool {self.tool!r}; expected one of {sorted(VALID_SANITIZER_TOOLS)}"
            )
        if self.execution_mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"unsupported execution_mode {self.execution_mode!r}; expected one of {sorted(VALID_EXECUTION_MODES)}"
            )
        if (
            not isinstance(self.command, tuple)
            or not self.command
            or any(not isinstance(part, str) for part in self.command)
            or not self.command[0].strip()
        ):
            raise ValueError("command must be a non-empty tuple of strings with a non-empty executable")
        if self.target_kernel is not None and (not isinstance(self.target_kernel, str) or not self.target_kernel.strip()):
            raise ValueError("target_kernel must be None or a non-empty string")
        if type(self.min_expected_hits) is not int or self.min_expected_hits < 1:
            raise ValueError("min_expected_hits must be a positive integer (>= 1)")
        if self.expected_calls is not None and (type(self.expected_calls) is not int or self.expected_calls < 1):
            raise ValueError("expected_calls must be None or a positive integer (>= 1)")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number")
        if self.binary_path is not None and not isinstance(self.binary_path, Path):
            raise TypeError("binary_path must be a Path or None")
        if self.cwd is not None and not isinstance(self.cwd, Path):
            raise TypeError("cwd must be a Path or None")
        if not isinstance(self.env_overrides, tuple):
            raise TypeError("env_overrides must be a tuple of (key, value) pairs")
        for pair in self.env_overrides:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not pair[0].strip()
                or not isinstance(pair[1], str)
            ):
                raise ValueError(f"invalid env_overrides entry: {pair!r}")
        if self.sku is not None:
            resolve_scaffold_sku(self.sku)
        if self.identity is not None and not isinstance(self.identity, SanitizerImageIdentity):
            raise TypeError("identity must be a SanitizerImageIdentity or None")
        if self.load_receipt_path is not None and not isinstance(self.load_receipt_path, Path):
            raise TypeError("load_receipt_path must be a Path or None")


def _normalize_hex(raw_digits: str) -> str:
    return f"0x{int(raw_digits, 16):x}"


def _classify_finding_category(header_msg: str, detail_lines: Sequence[str], severity: FindingSeverity) -> str:
    for category, pattern in _CATEGORY_RULES:
        if pattern.search(header_msg):
            return category
    if detail_lines:
        joined = "\n".join(detail_lines)
        for category, pattern in _CATEGORY_RULES:
            if pattern.search(joined):
                return category
    return "sanitizer_error" if severity == "error" else "sanitizer_warning"


def _extract_pc_and_offset(block_lines: Sequence[str]) -> tuple[str | None, str | None]:
    pc_hex: str | None = None
    offset_hex: str | None = None

    for line in block_lines:
        if pc_hex is None:
            for pattern in (_PC_CURRENT_RE, _PC_KV_RE, _PC_AT_RE):
                match = pattern.search(line)
                if match is not None:
                    pc_hex = _normalize_hex(match.group("hex"))
                    break
        if offset_hex is None:
            for pattern in (_OFFSET_KV_RE, _OFFSET_AT_RE, _RACE_ADDR_RE, _MEM_ADDR_RE):
                match = pattern.search(line)
                if match is not None:
                    offset_hex = _normalize_hex(match.group("hex"))
                    break

    if pc_hex is None:
        for line in block_lines:
            match = _PC_OFFSET_RE.search(line)
            if match is not None:
                pc_hex = _normalize_hex(match.group("hex"))
                break

    return pc_hex, offset_hex


def _extract_source_location(block_lines: Sequence[str]) -> str | None:
    for line in block_lines:
        match = _BACKTRACE_FRAME_RE.search(line)
        if match is not None:
            file_name = match.group("file")
            if file_name not in {"??", "<unknown>"}:
                return f"{file_name}:{match.group('line')}"
    for line in block_lines:
        match = _INLINE_SOURCE_RE.search(line)
        if match is not None:
            return f"{match.group('file')}:{match.group('line')}"
    return None


def _extract_block_core_type(block_lines: Sequence[str]) -> str | None:
    for line in block_lines:
        match = _BLOCK_CORE_TYPE_RE.search(line)
        if match is None:
            continue
        token = (match.group("kv") or match.group("ty") or match.group("blk1") or match.group("blk2") or "").upper()
        if token.startswith("AIV") or token == "AI_VECTOR_CORE":
            return "AIV"
        if token in {"AIC", "AI_CORE"}:
            return "AIC"
        if token == "MIX":
            return "MIX"
    return None


def _extract_block_kernel_name(block_lines: Sequence[str], fallback_kernel: str | None) -> str | None:
    for line in block_lines:
        match = _BLOCK_KERNEL_RE.search(line)
        if match is not None:
            candidate = match.group("kernel").rstrip(":.")
            if candidate:
                return candidate
    return fallback_kernel


def _finalize_block(
    severity: FindingSeverity,
    header_msg: str,
    raw_header_line: str,
    detail_lines: Sequence[str],
    *,
    active_kernel: str | None = None,
) -> SanitizerFinding:
    all_lines = (raw_header_line, *detail_lines)
    category = _classify_finding_category(header_msg, detail_lines, severity)
    pc_hex, offset_hex = _extract_pc_and_offset(all_lines)
    source_location = _extract_source_location(all_lines)
    core_type = _extract_block_core_type(all_lines)
    kernel_name = _extract_block_kernel_name(all_lines, active_kernel)
    return SanitizerFinding(
        severity=severity,
        category=category,
        pc_hex=pc_hex,
        offset_hex=offset_hex,
        source_location=source_location,
        raw_line=raw_header_line,
        core_type=core_type,
        kernel_name=kernel_name,
    )


def _summary_indicates_errors(summary: str) -> tuple[bool, int | None, bool]:
    """Return `(has_errors, explicit_error_count, is_valid_summary)` for an mssanitizer finish line."""
    stripped = summary.strip()
    if stripped == "No error detected.":
        return False, 0, True
    if "see all detected errors above" in stripped.lower():
        return True, None, True
    count_match = _FINISH_COUNT_RE.fullmatch(stripped)
    if count_match is not None:
        count = int(count_match.group("count"))
        return count > 0, count, True
    return True, None, False


def _canonical_physical_symbol(name: str) -> str:
    """Normalize surrounding whitespace/quotes and trailing sentence period on a physical symbol."""
    return name.strip().strip('"').strip("'").rstrip(".")


def _kernel_matches_target(logged_kernel: str, target_kernel: str | None, *, exact: bool) -> bool:
    if target_kernel is None:
        return True
    if exact:
        return _canonical_physical_symbol(logged_kernel) == _canonical_physical_symbol(target_kernel)
    return target_kernel in logged_kernel


def parse_mssanitizer_output(
    log_text: str,
    *,
    tool: SanitizerTool,
    target_kernel: str | None = None,
    min_expected_hits: int = 1,
    expected_calls: int | None = None,
    exit_code: int | None = 0,
    timed_out: bool = False,
    output_truncated: bool = False,
    elapsed_s: float = 0.0,
    raw_log_path: str | None = None,
    raw_log_sha256: str | None = None,
    strict_direct_elf: bool = False,
    execution_mode: SanitizerExecutionMode = "unknown",
    tool_version: str | None = None,
    identity: SanitizerImageIdentity | None = None,
) -> SanitizerRunReport:
    """Parse real CANN 9.3.0 `mssanitizer` logs and enforce strict anti-false-pass rules."""
    if tool not in VALID_SANITIZER_TOOLS:
        raise ValueError(f"unsupported sanitizer tool {tool!r}; expected one of {sorted(VALID_SANITIZER_TOOLS)}")
    if target_kernel is not None and (not isinstance(target_kernel, str) or not target_kernel.strip()):
        raise ValueError("target_kernel must be None or a non-empty string")
    if type(min_expected_hits) is not int or min_expected_hits < 1:
        raise ValueError("min_expected_hits must be a positive integer (>= 1)")
    if expected_calls is not None and (type(expected_calls) is not int or expected_calls < 1):
        raise ValueError("expected_calls must be None or a positive integer (>= 1)")
    if exit_code is not None and type(exit_code) is not int:
        raise TypeError("exit_code must be an int or None")

    strict_mode = strict_direct_elf or execution_mode == "direct_elf"
    effective_expected = expected_calls if expected_calls is not None else min_expected_hits
    if strict_mode and target_kernel is None:
        raise ValueError("strict Direct-ELF sanitizer parsing requires an explicit target_kernel")

    lines = log_text.splitlines()
    pending_starts: list[tuple[str, str]] = []
    start_count = 0
    end_count = 0
    verified_kernel_hits = 0
    finish_reported_errors = False
    direct_elf_invalid = False
    malformed_marker = False
    unmatched_finish = False
    harness_totals: list[int] = []
    findings: list[SanitizerFinding] = []

    active_block: tuple[FindingSeverity, str, str, list[str], str | None] | None = None

    def _current_started_kernel() -> str | None:
        return pending_starts[-1][1] if pending_starts else None

    def _flush_active() -> None:
        nonlocal active_block
        if active_block is not None:
            sev, header_msg, raw_hdr, details, block_kernel = active_block
            findings.append(_finalize_block(sev, header_msg, raw_hdr, details, active_kernel=block_kernel))
            active_block = None

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            if active_block is not None:
                next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
                if (
                    _BLOCK_CONT_RE.match(next_line)
                    and not _BLOCK_HEADER_RE.match(next_line)
                    and not _BLOCK_SUMMARY_RE.match(next_line)
                    and not _BANNER_LINE_RE.match(next_line)
                ):
                    continue
                _flush_active()
            continue

        direct_match = _DIRECT_ELF_CALLS_RE.match(stripped)
        if direct_match is not None:
            _flush_active()
            logged_k = direct_match.group("kernel")
            harness_totals.append(int(direct_match.group("calls")))
            if target_kernel is not None and logged_k != target_kernel:
                direct_elf_invalid = True
            continue

        start_match = _START_KERNEL_RE.match(stripped)
        if start_match is not None:
            _flush_active()
            s_tool = start_match.group("tool").lower()
            s_kernel = start_match.group("kernel")
            if strict_mode and (len(pending_starts) != 0 or (s_tool, s_kernel) != (tool, target_kernel)):
                direct_elf_invalid = True
            pending_starts.append((s_tool, s_kernel))
            if s_tool == tool and _kernel_matches_target(s_kernel, target_kernel, exact=strict_mode):
                start_count += 1
            continue

        finish_match = _FINISH_KERNEL_RE.match(stripped)
        if finish_match is not None:
            _flush_active()
            finished_kernel = finish_match.group("kernel")
            summary = finish_match.group("summary")
            has_err, _, valid_summary = _summary_indicates_errors(summary)
            if has_err:
                finish_reported_errors = True
            if not valid_summary:
                malformed_marker = True
                if strict_mode:
                    direct_elf_invalid = True
            if strict_mode and (len(pending_starts) != 1 or finished_kernel != target_kernel):
                direct_elf_invalid = True
            matched_pos: int | None = None
            for pos in range(len(pending_starts) - 1, -1, -1):
                started_tool, started_kernel = pending_starts[pos]
                if started_kernel == finished_kernel and started_tool == tool:
                    matched_pos = pos
                    break
            if matched_pos is None:
                for pos in range(len(pending_starts) - 1, -1, -1):
                    _, started_kernel = pending_starts[pos]
                    if started_kernel == finished_kernel:
                        matched_pos = pos
                        break
            if matched_pos is not None:
                started_tool, _ = pending_starts.pop(matched_pos)
                if started_tool == tool and _kernel_matches_target(finished_kernel, target_kernel, exact=strict_mode):
                    end_count += 1
                    verified_kernel_hits += 1
            else:
                unmatched_finish = True
                if strict_mode:
                    direct_elf_invalid = True
            continue

        if _BANNER_LINE_RE.match(stripped):
            _flush_active()
            continue

        if _BLOCK_SUMMARY_RE.match(stripped):
            _flush_active()
            continue

        header_match = _BLOCK_HEADER_RE.match(stripped)
        if header_match is not None:
            _flush_active()
            sev: FindingSeverity = "error" if header_match.group("sev") == "ERROR" else "warning"
            active_block = (sev, header_match.group("msg").strip(), stripped, [], _current_started_kernel())
            continue

        if active_block is not None:
            cont_match = _BLOCK_CONT_RE.match(stripped)
            if cont_match is not None:
                active_block[3].append(cont_match.group("body"))
                continue
            _flush_active()

        tagged_match = _TAGGED_DIAG_RE.match(stripped)
        if tagged_match is not None:
            sev_token = tagged_match.group("sev").upper()
            sev = "error" if sev_token == "ERROR" else "warning"
            findings.append(
                _finalize_block(
                    sev,
                    tagged_match.group("msg").strip(),
                    stripped,
                    (),
                    active_kernel=_current_started_kernel(),
                )
            )
            continue

        if stripped.startswith(("[mssanitizer]", "direct-elf kernel=", "======")):
            # Truncated or malformed sanitizer/harness marker line cannot certify a run in any mode.
            malformed_marker = True
            direct_elf_invalid = True
            continue

        standalone_match = _STANDALONE_HAZARD_RE.match(stripped)
        if standalone_match is not None:
            sev = "error" if standalone_match.group("sev").upper() == "ERROR" else "warning"
            findings.append(
                _finalize_block(
                    sev,
                    standalone_match.group("msg").strip(),
                    stripped,
                    (),
                    active_kernel=_current_started_kernel(),
                )
            )

    _flush_active()

    unfinished_target_launches = sum(
        1
        for started_tool, started_kernel in pending_starts
        if started_tool == tool and _kernel_matches_target(started_kernel, target_kernel, exact=strict_mode)
    )
    harness_calls = harness_totals[0] if len(harness_totals) == 1 else None
    if strict_mode and len(harness_totals) != 1:
        direct_elf_invalid = True

    error_count = sum(1 for item in findings if item.severity == "error")
    warning_count = sum(1 for item in findings if item.severity == "warning")
    dangerous_warning_count = sum(
        1 for item in findings if item.severity == "warning" and item.category in _HAZARD_WARNING_CATEGORIES
    )
    has_hazard = error_count > 0 or dangerous_warning_count > 0 or finish_reported_errors

    failure_reasons: list[str] = []
    if exit_code is None:
        if not log_text.strip():
            failure_reasons.append("tool_unavailable:mssanitizer")
        else:
            failure_reasons.append("missing_exit_code")
    if timed_out:
        failure_reasons.append("sanitizer_timeout")
    if output_truncated:
        failure_reasons.append("sanitizer_output_truncated")
    if exit_code is not None and exit_code != 0:
        failure_reasons.append("nonzero_exit_code")
    if verified_kernel_hits < min_expected_hits:
        failure_reasons.append("zero_or_insufficient_kernel_hits")
    if unfinished_target_launches > 0:
        failure_reasons.append("unfinished_target_kernel_launches")
    if malformed_marker:
        failure_reasons.append("malformed_or_truncated_sanitizer_marker")
    if unmatched_finish:
        failure_reasons.append("unmatched_sanitizer_finish_marker")
    if strict_mode:
        if direct_elf_invalid:
            failure_reasons.append("malformed_or_unexpected_direct_elf_markers")
        if not (
            start_count
            == end_count
            == harness_calls
            == effective_expected
            == verified_kernel_hits
            and verified_kernel_hits > 0
        ):
            failure_reasons.append("direct_elf_call_count_mismatch")
    elif expected_calls is not None and verified_kernel_hits != expected_calls:
        failure_reasons.append("expected_calls_mismatch")

    if has_hazard:
        if exit_code == 0:
            failure_reasons.append("silent_rc0_hazard_detected")
        else:
            failure_reasons.append("sanitizer_hazard_detected")

    # Classify verdict strictly according to Verdict taxonomy with zero silent fallback.
    if exit_code is None and not log_text.strip():
        verdict = Verdict.TOOL_UNAVAILABLE
    elif has_hazard or (exit_code is not None and exit_code != 0):
        verdict = Verdict.FAIL
    elif timed_out or output_truncated or exit_code is None:
        verdict = Verdict.UNCOLLECTED
    elif unmatched_finish or (
        strict_mode and (direct_elf_invalid or malformed_marker or unfinished_target_launches > 0 or failure_reasons)
    ):
        verdict = Verdict.FAIL
    elif malformed_marker or unfinished_target_launches > 0:
        verdict = Verdict.UNCOLLECTED
    elif failure_reasons:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS

    sync_completed = (
        verified_kernel_hits > 0
        and unfinished_target_launches == 0
        and not malformed_marker
        and not unmatched_finish
        and not timed_out
        and not output_truncated
        and exit_code is not None
    )
    target_entry_qualified = (
        verdict is Verdict.PASS
        and target_kernel is not None
        and verified_kernel_hits >= effective_expected
    )
    process_level_clean_completion = verdict is Verdict.PASS
    qualification_scope: SanitizerQualificationScope = (
        "target_entry_qualified"
        if target_entry_qualified
        else ("process_level_clean_completion" if process_level_clean_completion else "unqualified")
    )

    return SanitizerRunReport(
        schema=SANITIZER_REPORT_SCHEMA,
        backend="mssanitizer",
        tool=tool,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=float(elapsed_s),
        passed=verdict is Verdict.PASS,
        verdict=verdict,
        failure_reasons=tuple(failure_reasons),
        verified_kernel_hits=verified_kernel_hits,
        target_kernel=target_kernel,
        error_count=error_count,
        warning_count=warning_count,
        findings=tuple(findings),
        raw_log_path=raw_log_path,
        unfinished_kernel_launches=unfinished_target_launches,
        tool_version=tool_version,
        execution_mode="direct_elf" if strict_mode else execution_mode,
        sync_completed=sync_completed,
        expected_calls=effective_expected if (strict_mode or expected_calls is not None) else None,
        harness_calls=harness_calls,
        start_count=start_count,
        end_count=end_count,
        dangerous_warning_count=dangerous_warning_count,
        raw_log_sha256=raw_log_sha256,
        identity=identity,
        output_truncated=output_truncated,
        qualification_scope=qualification_scope,
        target_entry_qualified=target_entry_qualified,
        process_level_clean_completion=process_level_clean_completion,
    )


def _npu_check_summary_status(summary: str) -> tuple[bool, bool]:
    """Fail-closed classification of `npu-check` finish/sync summary text.

    Returns `(has_error, valid_clean_summary)`:
    - `(False, True)` ONLY for explicit clean summaries (`""`, `0 errors detected.`, `No error detected.`, `passed`, `ok`).
    - `(True, False)` for any nonzero error count or failure/error/hazard phrase (including `"0 errors, 1 failed"` or `"passed with 1 error"`).
    - `(False, False)` for any other unrecognized or truncated summary text.
    """
    cleaned = summary.strip()
    if not cleaned or _NPU_CHECK_CLEAN_SUMMARY_RE.fullmatch(cleaned):
        return False, True
    for match in _NPU_CHECK_ERROR_COUNT_RE.finditer(cleaned):
        if int(match.group("n")) > 0:
            return True, False
    if _NPU_CHECK_HAZARD_WORD_RE.search(cleaned):
        return True, False
    return False, False


def _check_backend_capability(
    backend: SanitizerBackend,
    tool: SanitizerTool,
    execution_mode: SanitizerExecutionMode,
    sku: str | None,
) -> str | None:
    """Return an explicit rejection reason if `(backend, tool, execution_mode, sku)` is unsupported."""
    if backend != "npu-check":
        return None
    if tool not in _NPU_CHECK_SUPPORTED_TOOLS:
        return (
            f"npu-check supports {sorted(_NPU_CHECK_SUPPORTED_TOOLS)} only, not {tool!r}; "
            "refusing silent fallback to mssanitizer"
        )
    if sku is None or not sku.strip():
        return (
            f"npu-check requires an explicit validated SKU in {sorted(_NPU_CHECK_SUPPORTED_SKUS)}, "
            "got unspecified SKU; refusing silent fallback to mssanitizer"
        )
    canonical = resolve_scaffold_sku(sku)
    if canonical not in _NPU_CHECK_SUPPORTED_SKUS:
        return (
            f"npu-check is only validated for {sorted(_NPU_CHECK_SUPPORTED_SKUS)}, "
            f"not {canonical}; refusing silent fallback to mssanitizer"
        )
    if execution_mode not in _NPU_CHECK_SUPPORTED_MODES:
        return (
            f"npu-check does not certify execution_mode={execution_mode!r} "
            f"(requires one of {sorted(_NPU_CHECK_SUPPORTED_MODES)} with stream sync); "
            "refusing silent fallback to mssanitizer"
        )
    return None


def _extract_npu_check_frame_symbols(detail_lines: Sequence[str]) -> tuple[str, ...]:
    """Extract canonical physical symbol names from CANN 9.3 `npu-check` `Device Frames:` lines."""
    symbols: list[str] = []
    for line in detail_lines:
        m = _NPU_CHECK_DEVICE_FRAME_RE.match(line.strip())
        if m is None:
            continue
        sym = _canonical_physical_symbol(m.group("symbol").strip())
        if sym and sym not in symbols:
            symbols.append(sym)
    return tuple(symbols)


def parse_npu_check_output(
    log_text: str,
    *,
    tool: SanitizerTool,
    target_kernel: str | None = None,
    min_expected_hits: int = 1,
    expected_calls: int | None = None,
    exit_code: int | None = 0,
    timed_out: bool = False,
    output_truncated: bool = False,
    elapsed_s: float = 0.0,
    raw_log_path: str | None = None,
    raw_log_sha256: str | None = None,
    execution_mode: SanitizerExecutionMode = "standalone_binary",
    tool_version: str | None = None,
    identity: SanitizerImageIdentity | None = None,
) -> SanitizerRunReport:
    """Parse `npu-check` logs with strict sync-completion, MindStudio block, and anti-false-pass rules."""
    if tool not in VALID_SANITIZER_TOOLS:
        raise ValueError(f"unsupported sanitizer tool {tool!r}; expected one of {sorted(VALID_SANITIZER_TOOLS)}")
    if target_kernel is not None and (not isinstance(target_kernel, str) or not target_kernel.strip()):
        raise ValueError("target_kernel must be None or a non-empty string")
    if type(min_expected_hits) is not int or min_expected_hits < 1:
        raise ValueError("min_expected_hits must be a positive integer (>= 1)")
    if expected_calls is not None and (type(expected_calls) is not int or expected_calls < 1):
        raise ValueError("expected_calls must be None or a positive integer (>= 1)")
    if exit_code is not None and type(exit_code) is not int:
        raise TypeError("exit_code must be an int or None")

    pending_starts: list[str] = []
    observed_kernels: list[str] = []
    start_count = 0
    end_count = 0
    verified_kernel_hits = 0
    explicit_target_hits = 0
    inferred_process_hits = 0
    saw_sync_completion = False
    summary_reported_errors = False
    malformed_marker = False
    unmatched_finish = False
    saw_cann93_summary = False
    in_cann93_summary = False
    cann93_summary_kv: dict[str, str] = {}
    cann93_error_summary_count: int | None = None
    framework_error_reasons: list[str] = []
    analysis_incomplete = False
    summary_tool_mismatch = False
    findings: list[SanitizerFinding] = []
    frame_target_hits = 0
    active_kernel: str | None = None
    active_block: tuple[FindingSeverity, str, str, list[str], str | None] | None = None

    def _flush_active() -> None:
        nonlocal active_block, frame_target_hits
        if active_block is not None:
            sev_b, header_msg, raw_hdr, details, block_kernel = active_block
            frame_syms = _extract_npu_check_frame_symbols(details)
            resolved_kernel = block_kernel
            if frame_syms:
                matched_sym = next(
                    (sym for sym in frame_syms if _kernel_matches_target(sym, target_kernel, exact=True)),
                    None,
                )
                if matched_sym is not None:
                    resolved_kernel = matched_sym
                    observed_kernels.append(matched_sym)
                    frame_target_hits += 1
                else:
                    outer_sym = frame_syms[-1]
                    observed_kernels.append(outer_sym)
                    if resolved_kernel is None:
                        resolved_kernel = outer_sym
            findings.append(_finalize_block(sev_b, header_msg, raw_hdr, details, active_kernel=resolved_kernel))
            active_block = None

    lines = log_text.splitlines()
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            if active_block is not None:
                next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
                if (
                    _BLOCK_CONT_RE.match(next_line)
                    and not _BLOCK_HEADER_RE.match(next_line)
                    and not _BLOCK_SUMMARY_RE.match(next_line)
                    and not _BANNER_LINE_RE.match(next_line)
                    and not _NPU_CHECK_CANN93_BANNER_RE.match(next_line)
                    and not _NPU_CHECK_CANN93_ERR_SUMMARY_RE.match(next_line)
                    and not _NPU_CHECK_CANN93_SUBSUMMARY_RE.match(next_line)
                ):
                    continue
                _flush_active()
            in_cann93_summary = False
            continue

        if _NPU_CHECK_CANN93_SUMMARY_HDR_RE.match(stripped):
            _flush_active()
            saw_cann93_summary = True
            in_cann93_summary = True
            continue

        if _NPU_CHECK_CANN93_BANNER_RE.match(stripped):
            _flush_active()
            in_cann93_summary = False
            continue

        err_sum_m = _NPU_CHECK_CANN93_ERR_SUMMARY_RE.match(stripped)
        if err_sum_m is not None:
            _flush_active()
            in_cann93_summary = False
            cann93_error_summary_count = int(err_sum_m.group("n"))
            if cann93_error_summary_count > 0:
                summary_reported_errors = True
            continue

        sub_sum_m = _NPU_CHECK_CANN93_SUBSUMMARY_RE.match(stripped)
        if sub_sum_m is not None:
            _flush_active()
            in_cann93_summary = False
            if int(sub_sum_m.group("n")) > 0:
                summary_reported_errors = True
            continue

        fw_err_m = _NPU_CHECK_CANN93_FW_ERR_RE.match(stripped)
        if fw_err_m is not None:
            _flush_active()
            in_cann93_summary = False
            analysis_incomplete = True
            reason_tok = fw_err_m.group("reason").strip()
            if reason_tok:
                framework_error_reasons.append(reason_tok)
            continue

        if _NPU_CHECK_CANN93_INCOMPLETE_RE.match(stripped):
            _flush_active()
            in_cann93_summary = False
            analysis_incomplete = True
            continue

        if in_cann93_summary:
            kv_pairs = _NPU_CHECK_CANN93_KV_RE.findall(stripped)
            if kv_pairs:
                for k, v in kv_pairs:
                    cann93_summary_kv[k.lower()] = v.lower()
                continue
            in_cann93_summary = False

        start_m = _NPU_CHECK_START_RE.match(stripped)
        if start_m is not None:
            _flush_active()
            started_tool = start_m.group("tool")
            if started_tool is not None and started_tool.lower() != tool:
                continue
            kname = _canonical_physical_symbol(start_m.group("kernel"))
            pending_starts.append(kname)
            observed_kernels.append(kname)
            active_kernel = kname
            if _kernel_matches_target(kname, target_kernel, exact=True):
                start_count += 1
            continue

        fin_m = _NPU_CHECK_FINISH_RE.match(stripped)
        if fin_m is not None:
            _flush_active()
            fin_tool = fin_m.group("tool")
            if fin_tool is not None and fin_tool.lower() != tool:
                continue
            kname = _canonical_physical_symbol(fin_m.group("kernel"))
            observed_kernels.append(kname)
            summary = (fin_m.group("summary") or "").strip()
            has_err, valid_clean = _npu_check_summary_status(summary)
            if has_err:
                summary_reported_errors = True
            elif not valid_clean:
                malformed_marker = True
            matched_pos: int | None = None
            for pos in range(len(pending_starts) - 1, -1, -1):
                if pending_starts[pos] == kname:
                    matched_pos = pos
                    break
            if matched_pos is not None:
                pending_starts.pop(matched_pos)
                if _kernel_matches_target(kname, target_kernel, exact=True):
                    end_count += 1
                    verified_kernel_hits += 1
                    if target_kernel is not None:
                        explicit_target_hits += 1
            else:
                unmatched_finish = True
            active_kernel = pending_starts[-1] if pending_starts else None
            continue

        sync_m = _NPU_CHECK_SYNC_RE.match(stripped)
        if sync_m is not None:
            _flush_active()
            summary = sync_m.group("summary").strip()
            has_err, valid_clean = _npu_check_summary_status(summary)
            if has_err:
                summary_reported_errors = True
            elif not valid_clean:
                malformed_marker = True
            else:
                saw_sync_completion = True
            continue

        if _BANNER_LINE_RE.match(stripped) or _BLOCK_SUMMARY_RE.match(stripped):
            _flush_active()
            continue

        header_match = _BLOCK_HEADER_RE.match(stripped)
        if header_match is not None:
            _flush_active()
            sev_h: FindingSeverity = "error" if header_match.group("sev") == "ERROR" else "warning"
            active_block = (sev_h, header_match.group("msg").strip(), stripped, [], active_kernel)
            continue

        if active_block is not None:
            cont_match = _BLOCK_CONT_RE.match(stripped)
            if cont_match is not None:
                active_block[3].append(cont_match.group("body"))
                continue
            _flush_active()

        diag_m = _NPU_CHECK_DIAG_RE.match(stripped)
        if diag_m is not None:
            sev: FindingSeverity = "error" if diag_m.group("sev").upper() == "ERROR" else "warning"
            findings.append(
                _finalize_block(sev, diag_m.group("msg").strip(), stripped, (), active_kernel=active_kernel)
            )
            continue

        if stripped.startswith(("[npu-check]", "======")):
            malformed_marker = True
            continue

        standalone_m = _STANDALONE_HAZARD_RE.match(stripped)
        if standalone_m is not None:
            sev = "error" if standalone_m.group("sev").upper() == "ERROR" else "warning"
            findings.append(
                _finalize_block(sev, standalone_m.group("msg").strip(), stripped, (), active_kernel=active_kernel)
            )

    _flush_active()

    def _summary_int(key: str) -> int:
        nonlocal malformed_marker
        raw_val = cann93_summary_kv.get(key)
        if raw_val is None:
            return 0
        if raw_val.isdigit():
            return int(raw_val)
        malformed_marker = True
        return -1

    if saw_cann93_summary:
        summary_tool = cann93_summary_kv.get("tool")
        if summary_tool is not None and summary_tool != tool:
            summary_tool_mismatch = True

        summary_errors = _summary_int("errors")
        if summary_errors > 0 or summary_errors < 0:
            summary_reported_errors = True

        sync_err_items: list[str] = []
        for skey in _NPU_CHECK_SYNC_ERROR_KEYS:
            cnt = _summary_int(skey)
            if cnt > 0:
                sync_err_items.append(f"{skey}={cnt}")
        if sync_err_items:
            summary_reported_errors = True
            if not any(f.category == "sync_hazard" for f in findings):
                findings.append(
                    SanitizerFinding(
                        severity="error",
                        category="sync_hazard",
                        pc_hex=None,
                        offset_hex=None,
                        source_location=None,
                        raw_line=f"npu_check synccheck summary violations: {', '.join(sync_err_items)}",
                        core_type=None,
                        kernel_name=observed_kernels[-1] if observed_kernels else target_kernel,
                    )
                )

        if _summary_int("failed_launches") > 0 or _summary_int("failed_synchronizations") > 0:
            summary_reported_errors = True

        if cann93_summary_kv.get("analysis_complete") == "false":
            analysis_incomplete = True
        if cann93_summary_kv.get("unconfirmed_launches") == "true":
            analysis_incomplete = True
        if cann93_summary_kv.get("report_truncated") == "true":
            output_truncated = True
            analysis_incomplete = True
        summary_status = cann93_summary_kv.get("status", "")
        if summary_status in {"incomplete", "aborted", "uncollected"}:
            analysis_incomplete = True
        elif summary_status in {"error", "failed", "fail"}:
            summary_reported_errors = True

        for ikey in _NPU_CHECK_INCOMPLETE_COUNTER_KEYS:
            if _summary_int(ikey) > 0:
                analysis_incomplete = True

        dev_ops = _summary_int("device_operations")
        sync_evts = _summary_int("sync_events")
        matched_pairs = _summary_int("matched_pairs")
        if (
            not analysis_incomplete
            and not summary_tool_mismatch
            and cann93_summary_kv.get("analysis_complete") == "true"
            and summary_status in {"ok", "complete", "completed", "passed", "pass", ""}
        ):
            saw_sync_completion = True
            inferred_process_hits = (
                dev_ops
                if dev_ops > 0
                else (1 if (tool == "synccheck" and (sync_evts > 0 or matched_pairs > 0)) else 0)
            )
            if verified_kernel_hits == 0 and target_kernel is None:
                if inferred_process_hits > 0:
                    verified_kernel_hits = inferred_process_hits
                    start_count = max(start_count, inferred_process_hits)
                    end_count = max(end_count, inferred_process_hits)
            elif verified_kernel_hits == 0 and frame_target_hits > 0:
                verified_kernel_hits = frame_target_hits
                if target_kernel is not None:
                    explicit_target_hits += frame_target_hits
                start_count = max(start_count, frame_target_hits)
                end_count = max(end_count, frame_target_hits)

    unfinished = sum(1 for k in pending_starts if _kernel_matches_target(k, target_kernel, exact=True))
    error_count = sum(1 for item in findings if item.severity == "error")
    warning_count = sum(1 for item in findings if item.severity == "warning")
    dangerous_warning_count = sum(
        1 for item in findings if item.severity == "warning" and item.category in _HAZARD_WARNING_CATEGORIES
    )
    has_hazard = error_count > 0 or dangerous_warning_count > 0 or summary_reported_errors

    failure_reasons: list[str] = []
    if exit_code is None:
        if not log_text.strip():
            failure_reasons.append("tool_unavailable:npu-check")
        else:
            failure_reasons.append("missing_exit_code")
    if timed_out:
        failure_reasons.append("sanitizer_timeout")
    if output_truncated:
        failure_reasons.append("sanitizer_output_truncated")
    if summary_tool_mismatch:
        failure_reasons.append("npu_check_tool_mismatch")
    if analysis_incomplete:
        failure_reasons.append("npu_check_analysis_incomplete")
        for fw_reason in dict.fromkeys(framework_error_reasons):
            failure_reasons.append(f"npu_check_framework_error:{fw_reason}")
    if exit_code is not None and exit_code != 0:
        failure_reasons.append("nonzero_exit_code")
    if unfinished > 0:
        failure_reasons.append("unfinished_target_kernel_launches")
    if malformed_marker:
        failure_reasons.append("malformed_or_truncated_sanitizer_marker")
    if unmatched_finish:
        failure_reasons.append("unmatched_sanitizer_finish_marker")
    if not saw_sync_completion:
        failure_reasons.append("missing_stream_sync_completion")
    if verified_kernel_hits < min_expected_hits:
        failure_reasons.append("zero_or_insufficient_kernel_hits")
        if saw_cann93_summary and target_kernel is not None and verified_kernel_hits == 0 and inferred_process_hits > 0:
            failure_reasons.append("target_entry_not_qualified_by_process_summary")
        if target_kernel is not None and observed_kernels:
            unique_observed = ",".join(dict.fromkeys(observed_kernels))
            failure_reasons.append(
                f"observed_entry_mismatch:target={_canonical_physical_symbol(target_kernel)},observed={unique_observed}"
            )
    if expected_calls is not None and verified_kernel_hits != expected_calls:
        failure_reasons.append("expected_calls_mismatch")
    if has_hazard:
        failure_reasons.append("silent_rc0_hazard_detected" if exit_code == 0 else "sanitizer_hazard_detected")

    if exit_code is None and not log_text.strip():
        verdict = Verdict.TOOL_UNAVAILABLE
    elif has_hazard or (exit_code is not None and exit_code != 0) or unmatched_finish or summary_tool_mismatch:
        verdict = Verdict.FAIL
    elif (
        timed_out
        or output_truncated
        or malformed_marker
        or unfinished > 0
        or analysis_incomplete
        or exit_code is None
        or (not saw_sync_completion and verified_kernel_hits > 0)
        or (saw_cann93_summary and target_kernel is not None and verified_kernel_hits == 0)
    ):
        verdict = Verdict.UNCOLLECTED
    elif (not saw_sync_completion and verified_kernel_hits == 0) or failure_reasons:
        verdict = Verdict.FAIL
    else:
        verdict = Verdict.PASS

    sync_completed = (
        saw_sync_completion
        and unfinished == 0
        and not malformed_marker
        and not unmatched_finish
        and not analysis_incomplete
        and not timed_out
        and not output_truncated
    )
    clean_process_summary = (
        saw_cann93_summary
        and inferred_process_hits > 0
        and sync_completed
        and exit_code == 0
        and not has_hazard
        and not summary_tool_mismatch
    )
    target_entry_qualified = (
        verdict is Verdict.PASS
        and target_kernel is not None
        and explicit_target_hits >= min_expected_hits
    )
    process_level_clean_completion = verdict is Verdict.PASS or clean_process_summary
    qualification_scope: SanitizerQualificationScope = (
        "target_entry_qualified"
        if target_entry_qualified
        else ("process_level_clean_completion" if process_level_clean_completion else "unqualified")
    )

    return SanitizerRunReport(
        schema=SANITIZER_REPORT_SCHEMA,
        backend="npu-check",
        tool=tool,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=float(elapsed_s),
        passed=verdict is Verdict.PASS,
        verdict=verdict,
        failure_reasons=tuple(failure_reasons),
        verified_kernel_hits=verified_kernel_hits,
        target_kernel=target_kernel,
        error_count=error_count,
        warning_count=warning_count,
        findings=tuple(findings),
        raw_log_path=raw_log_path,
        unfinished_kernel_launches=unfinished,
        tool_version=tool_version,
        execution_mode=execution_mode,
        sync_completed=sync_completed,
        expected_calls=expected_calls,
        harness_calls=None,
        start_count=start_count,
        end_count=end_count,
        dangerous_warning_count=dangerous_warning_count,
        raw_log_sha256=raw_log_sha256,
        identity=identity,
        output_truncated=output_truncated,
        qualification_scope=qualification_scope,
        target_entry_qualified=target_entry_qualified,
        process_level_clean_completion=process_level_clean_completion,
    )


def parse_direct_elf_sanitizer_log(
    log: str,
    target: str,
    calls: int,
    rc: int | None,
    *,
    tool: SanitizerTool = "memcheck",
) -> SanitizerReport:
    """Strict Direct-ELF mssanitizer raw-log check enforcing starts == ends == calls == hits > 0."""
    if not target or tool not in VALID_SANITIZER_TOOLS or type(calls) is not int or calls < 1:
        raise ValueError("expected a named target, sanitizer and positive call count")
    rep = parse_mssanitizer_output(
        log,
        tool=tool,
        target_kernel=target,
        min_expected_hits=calls,
        expected_calls=calls,
        exit_code=rc,
        strict_direct_elf=True,
        execution_mode="direct_elf",
    )
    hazard_total: int | None
    if rep.error_count > 0 or rep.dangerous_warning_count > 0:
        hazard_total = rep.error_count + rep.dangerous_warning_count
    elif "silent_rc0_hazard_detected" in rep.failure_reasons or "sanitizer_hazard_detected" in rep.failure_reasons:
        hazard_total = 1
    elif rep.end_count > 0 and (
        rep.verdict is Verdict.PASS or (rep.error_count == 0 and rep.dangerous_warning_count == 0)
    ):
        hazard_total = 0
    else:
        hazard_total = None
    return SanitizerReport(
        verdict=rep.verdict,
        target=target,
        tool=tool,
        calls=rep.harness_calls,
        starts=rep.start_count,
        ends=rep.end_count,
        errors=hazard_total,
        rc=rc,
    )


def _resolve_tool_path(tool_name: str, cann_rel_paths: Sequence[str]) -> Path | None:
    candidate = Path(tool_name)
    if candidate.is_file():
        return candidate
    if candidate.is_absolute() or len(candidate.parts) > 1:
        return None
    located = shutil.which(tool_name)
    if located is not None:
        return Path(located)
    roots: list[Path] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_TOOLKIT_LATEST_HOME"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    roots.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    roots.append(Path("/usr/local/Ascend/cann"))
    for root in roots:
        for rel in cann_rel_paths:
            probe = root / rel
            if probe.is_file():
                return probe
    return None


def _detect_cann_version_from_path(binary_path: Path) -> str | None:
    """Resolve CANN toolkit version from install metadata near a binary without invoking `--version`."""
    candidates: list[Path] = []
    abs_path = binary_path.absolute()
    candidates.extend(tuple(abs_path.parents)[:4])
    if abs_path.exists():
        candidates.extend(tuple(abs_path.resolve().parents)[:4])
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if env_key in os.environ and os.environ[env_key].strip():
            candidates.append(Path(os.environ[env_key].strip()))
    seen: set[Path] = set()
    for root in candidates:
        if root in seen or root == root.parent:
            continue
        seen.add(root)
        for rel in (
            "aarch64-linux/ascend_toolkit_install.info",
            "x86_64-linux/ascend_toolkit_install.info",
            "ascend_toolkit_install.info",
            "version.cfg",
            "runtime/version.info",
        ):
            cand = root / rel
            if not cand.is_file():
                continue
            try:
                bounded = safe_read_bounded(cand, root=cand.parent, max_bytes=64 * 1024)
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                record_degraded("sanitizer_version_probe_failed", f"{cand.name}: {type(exc).__name__}")
                continue
            text = bounded.data.decode("utf-8", errors="replace")
            m = _INSTALL_INFO_VERSION_RE.search(text)
            if m is not None:
                return m.group(1).strip()
        dir_m = _CANN_DIR_VERSION_RE.search(root.as_posix())
        if dir_m is not None:
            return dir_m.group(1).strip()
    return None


def _detect_sanitizer_version(backend: SanitizerBackend, resolved: Path) -> str | None:
    """Detect backend tool version safely (`npu-check` rejects `--version`; `mssanitizer` supports it)."""
    if backend == "npu-check":
        cann_ver = _detect_cann_version_from_path(resolved)
        return f"npu-check/cann-{cann_ver}" if cann_ver else None

    proc = run_owned(
        ProcessSpec(
            argv=(str(resolved), "--version"),
            deadline=Deadline.from_timeout(5.0),
            max_capture_bytes=64 * 1024,
            kill_tree=True,
        )
    )
    if not proc.timed_out and proc.exit_code == 0:
        out = _combine_streams(proc.stdout, proc.stderr)
        m = _MSSANITIZER_VERSION_RE.search(out)
        if m is not None:
            return f"mssanitizer/{m.group(1)}"
    cann_ver = _detect_cann_version_from_path(resolved)
    return f"mssanitizer/cann-{cann_ver}" if cann_ver else None


def probe_sanitizer_capability(
    backend: SanitizerBackend,
    tool: SanitizerTool,
    *,
    sanitizer_bin: str | None = None,
    sku: str | None = None,
    execution_mode: SanitizerExecutionMode = "unknown",
) -> SanitizerCapabilityProbe:
    """Probe backend availability and `(backend, sku, execution_mode, tool)` support with zero fallback."""
    if backend not in VALID_SANITIZER_BACKENDS:
        raise ValueError(f"unsupported sanitizer backend: {backend!r}")
    if tool not in VALID_SANITIZER_TOOLS:
        raise ValueError(f"unsupported sanitizer tool: {tool!r}")
    if execution_mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"unsupported execution_mode: {execution_mode!r}")

    canonical_sku = resolve_scaffold_sku(sku) if (sku is not None and sku.strip()) else None
    default_name = "mssanitizer" if backend == "mssanitizer" else "npu-check"
    rel_paths = (
        ("bin/mssanitizer", "tools/mssanitizer/bin/mssanitizer")
        if backend == "mssanitizer"
        else ("bin/npu-check", "tools/npu-check/npu-check")
    )
    requested_bin = sanitizer_bin if sanitizer_bin is not None else default_name
    resolved = _resolve_tool_path(requested_bin, rel_paths)
    if resolved is None:
        return SanitizerCapabilityProbe(
            backend=backend,
            tool_version=None,
            sku=canonical_sku,
            execution_mode=execution_mode,
            tool=tool,
            available=False,
            supported=False,
            reason=f"{backend} executable not found ({requested_bin}); no fallback to other backend",
        )

    detected_version = _detect_sanitizer_version(backend, resolved)
    cap_err = _check_backend_capability(backend, tool, execution_mode, canonical_sku)
    if cap_err is not None:
        return SanitizerCapabilityProbe(
            backend=backend,
            tool_version=detected_version,
            sku=canonical_sku,
            execution_mode=execution_mode,
            tool=tool,
            available=True,
            supported=False,
            reason=cap_err,
        )

    return SanitizerCapabilityProbe(
        backend=backend,
        tool_version=detected_version,
        sku=canonical_sku,
        execution_mode=execution_mode,
        tool=tool,
        available=True,
        supported=True,
        reason=f"{backend} ready at {resolved}",
    )


def _batch_symbolize_with_llvm(
    binary_path: Path,
    pc_hexes: Sequence[str],
    *,
    symbolizer_bin: str = "llvm-symbolizer",
    objdump_bin: str = "msobjdump",
    core_type: str | None = None,
    entry_name: str | None = None,
    timeout_s: float = _DEFAULT_SYMBOLIZER_TIMEOUT_S,
) -> dict[str, str]:
    """Symbolize device PCs through sibling `PcSourceMapper` (Direct-ELF & fat `.so`)."""
    if not pc_hexes or not binary_path.is_file():
        return {}

    unique_pcs = list(dict.fromkeys(pc_hexes))
    mapper = PcSourceMapper(
        symbolizer=symbolizer_bin,
        objdump=objdump_bin,
        timeout_s=timeout_s,
    )
    faults = mapper.symbolize_pcs(
        binary_path,
        unique_pcs,
        core_type=core_type,
        entry_name=entry_name,
    )

    mapping: dict[str, str] = {}
    for pc_hex, fault in zip(unique_pcs, faults, strict=True):
        if fault.status == "resolved" and fault.frames:
            top = fault.frames[0]
            mapping[pc_hex] = f"{top.file}:{top.line}"
        elif fault.ambiguous and fault.candidates:
            locs = [
                f"{cand.image_name}:{cand.frames[0].file}:{cand.frames[0].line}"
                for cand in fault.candidates
                if cand.frames
            ]
            if locs:
                mapping[pc_hex] = f"ambiguous({'; '.join(locs)})"
    return mapping


def symbolize_findings(
    findings: Sequence[SanitizerFinding],
    binary_path: Path,
    *,
    symbolizer_bin: str = "llvm-symbolizer",
    objdump_bin: str = "msobjdump",
    symbolize_fn: Callable[[Path, str], str | None] | None = None,
    target_kernel: str | None = None,
    timeout_s: float = _DEFAULT_SYMBOLIZER_TIMEOUT_S,
) -> tuple[SanitizerFinding, ...]:
    """Populate missing `source_location` fields on findings that carry device PCs."""
    pending_items = [item for item in findings if item.source_location is None and item.pc_hex is not None]
    if not pending_items:
        return tuple(findings)

    if symbolize_fn is not None:
        resolved_by_pc: dict[str, str] = {}
        for pc_hex in dict.fromkeys(item.pc_hex for item in pending_items if item.pc_hex is not None):
            loc = symbolize_fn(binary_path, pc_hex)
            if isinstance(loc, str) and loc.strip():
                resolved_by_pc[pc_hex] = loc.strip()
        if not resolved_by_pc:
            return tuple(findings)
        return tuple(
            replace(item, source_location=resolved_by_pc[item.pc_hex])
            if item.source_location is None and item.pc_hex is not None and item.pc_hex in resolved_by_pc
            else item
            for item in findings
        )

    grouped_pcs: dict[tuple[str | None, str | None], list[str]] = {}
    for item in pending_items:
        if item.pc_hex is None:
            continue
        key = (item.core_type, item.kernel_name or target_kernel)
        grouped_pcs.setdefault(key, []).append(item.pc_hex)

    resolved_by_key_pc: dict[tuple[str | None, str | None, str], str] = {}
    for (core_type, entry_name), pcs in grouped_pcs.items():
        group_map = _batch_symbolize_with_llvm(
            binary_path,
            pcs,
            symbolizer_bin=symbolizer_bin,
            objdump_bin=objdump_bin,
            core_type=core_type,
            entry_name=entry_name,
            timeout_s=timeout_s,
        )
        for pc_hex, loc in group_map.items():
            resolved_by_key_pc[(core_type, entry_name, pc_hex)] = loc

    if not resolved_by_key_pc:
        return tuple(findings)

    updated: list[SanitizerFinding] = []
    for item in findings:
        if item.source_location is None and item.pc_hex is not None:
            lookup_key = (item.core_type, item.kernel_name or target_kernel, item.pc_hex)
            if lookup_key in resolved_by_key_pc:
                updated.append(replace(item, source_location=resolved_by_key_pc[lookup_key]))
                continue
        updated.append(item)
    return tuple(updated)


def _combine_streams(stdout_bytes: bytes, stderr_bytes: bytes) -> str:
    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    if stdout_text and stderr_text:
        sep = "" if stdout_text.endswith("\n") else "\n"
        return f"{stdout_text}{sep}{stderr_text}"
    return stdout_text or stderr_text


def _write_raw_log(
    log_dir: Path,
    backend: SanitizerBackend,
    tool: str,
    target_kernel: str | None,
    content: str,
) -> tuple[str, str]:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_kernel = (
            re.sub(r"[^A-Za-z0-9_.-]+", "_", target_kernel).strip("_")[:48]
            if target_kernel is not None
            else "all"
        )
        stamp = f"{time.time_ns()}_{os.getpid()}"
        safe_backend = backend.replace("-", "_")
        log_path = log_dir / f"{safe_backend}_{tool}_{safe_kernel}_{stamp}.log"
        encoded = content.replace("\r\n", "\n").encode("utf-8")
        log_path.write_bytes(encoded)
        return str(log_path), hashlib.sha256(encoded).hexdigest()
    except TimeoutError:
        raise
    except OSError as exc:
        raise OSError(f"failed to write sanitizer raw log in {log_dir}: {exc}") from exc


def _measure_binary_sha256(path: Path) -> str:
    """Measure the exact SHA-256 digest of a regular sanitizer binary file (fail-closed)."""
    if not path.is_file():
        raise ValueError(f"sanitizer binary not found on disk: {path}")
    bounded = safe_read_bounded(
        path,
        root=path.absolute().parent,
        max_bytes=256 * 1024 * 1024,
        compute_sha256=True,
    )
    if bounded.truncated or bounded.sha256 is None:
        raise ValueError(f"failed to measure complete SHA-256 digest of sanitizer binary: {path}")
    return bounded.sha256


_INTERPRETER_NAMES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "dash",
        "zsh",
        "env",
        "python",
        "python3",
        "python.exe",
        "python3.exe",
        "pwsh",
        "powershell",
        "cmd.exe",
    }
)
_PYTHON_VERSIONED_RE = re.compile(r"^python3(?:\.\d+)+(?:\.exe)?$", re.IGNORECASE)


def _is_known_interpreter(path: Path) -> bool:
    """Return True when `path` is a known script/shell interpreter rather than a compiled target binary."""
    for candidate in (path.name, path.resolve().name):
        low = candidate.lower()
        if low in _INTERPRETER_NAMES or _PYTHON_VERSIONED_RE.match(low) is not None:
            return True
    return False


_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")


def _norm_receipt_sha256(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().removeprefix("sha256:").lower()
    return cleaned if _SHA64_RE.fullmatch(cleaned) is not None else None


def _collect_load_receipt_shas(
    obj: object,
    *,
    target_kernel: str | None,
) -> tuple[frozenset[str], str | None]:
    """Extract verified `loaded_artifact_sha256` values, requiring every leaf item to be attributed."""
    entries: set[str] = set()
    norm_target = _canonical_physical_symbol(target_kernel) if target_kernel is not None else None

    def _visit_item(item: Mapping[str, object], depth: int = 0) -> tuple[frozenset[str], str | None]:
        if depth > 16:
            return frozenset(), "invalid_wrapper_load_receipt:max_depth_exceeded"
        for unattr_key in ("unattributed_hits", "unattributed_runtime_exec_hits"):
            raw_unattr = item.get(unattr_key)
            if raw_unattr is not None:
                if type(raw_unattr) is not int or raw_unattr < 0:
                    return frozenset(), f"invalid_wrapper_load_receipt:invalid_{unattr_key}"
                if raw_unattr > 0:
                    return frozenset(), f"invalid_wrapper_load_receipt:{unattr_key}={raw_unattr}"
        raw_entry = item.get("entry")
        if raw_entry is not None:
            if not isinstance(raw_entry, str) or not raw_entry.strip():
                return frozenset(), "invalid_wrapper_load_receipt:invalid_entry"
            entries.add(_canonical_physical_symbol(raw_entry))
        raw_entries = item.get("entries")
        if raw_entries is not None:
            if not isinstance(raw_entries, list):
                return frozenset(), "invalid_wrapper_load_receipt:invalid_entries"
            for entry_elem in raw_entries:
                if not isinstance(entry_elem, str) or not entry_elem.strip():
                    return frozenset(), "invalid_wrapper_load_receipt:invalid_entries_item"
                entries.add(_canonical_physical_symbol(entry_elem))

        local_shas: set[str] = set()
        for key in ("loaded_artifact_sha256", "loaded_elf_sha256"):
            if key in item and item[key] is not None:
                norm = _norm_receipt_sha256(item[key])
                if norm is None:
                    return frozenset(), f"invalid_wrapper_load_receipt:invalid_{key}"
                local_shas.add(norm)
        for list_key in ("loaded_artifact_sha256s", "loaded_elf_sha256s"):
            raw_list = item.get(list_key)
            if raw_list is not None:
                if not isinstance(raw_list, list):
                    return frozenset(), f"invalid_wrapper_load_receipt:invalid_{list_key}"
                if not raw_list:
                    return frozenset(), f"invalid_wrapper_load_receipt:empty_{list_key}"
                for elem in raw_list:
                    norm = _norm_receipt_sha256(elem)
                    if norm is None:
                        return frozenset(), f"invalid_wrapper_load_receipt:invalid_{list_key}_item"
                    local_shas.add(norm)
        for nested_key in ("submissions", "submission_events", "dispatch_slices"):
            nested = item.get(nested_key)
            if nested is not None:
                if not isinstance(nested, list):
                    return frozenset(), f"invalid_wrapper_load_receipt:invalid_{nested_key}"
                if not nested:
                    return frozenset(), f"invalid_wrapper_load_receipt:empty_{nested_key}"
                for sub in nested:
                    if not isinstance(sub, Mapping):
                        return frozenset(), f"invalid_wrapper_load_receipt:invalid_{nested_key}_item"
                    sub_shas, err = _visit_item(sub, depth + 1)
                    if err is not None:
                        return frozenset(), err
                    if not sub_shas:
                        return frozenset(), f"invalid_wrapper_load_receipt:unattributed_{nested_key}_item"
                    local_shas.update(sub_shas)
        kernels = item.get("kernels")
        if kernels is not None:
            if not isinstance(kernels, Mapping):
                return frozenset(), "invalid_wrapper_load_receipt:invalid_kernels"
            if not kernels:
                return frozenset(), "invalid_wrapper_load_receipt:empty_kernels"
            for k_val in kernels.values():
                if not isinstance(k_val, Mapping):
                    return frozenset(), "invalid_wrapper_load_receipt:invalid_kernels_entry"
                k_shas, err = _visit_item(k_val, depth + 1)
                if err is not None:
                    return frozenset(), err
                if not k_shas:
                    return frozenset(), "invalid_wrapper_load_receipt:unattributed_kernels_entry"
                local_shas.update(k_shas)
        return frozenset(local_shas), None

    all_shas: set[str] = set()
    if isinstance(obj, Mapping):
        root_shas, err = _visit_item(obj)
        if err is not None:
            return frozenset(), err
        all_shas.update(root_shas)
    elif isinstance(obj, list):
        if not obj:
            return frozenset(), "invalid_wrapper_load_receipt:empty_submissions"
        for elem in obj:
            if not isinstance(elem, Mapping):
                return frozenset(), "invalid_wrapper_load_receipt:invalid_list_item"
            elem_shas, err = _visit_item(elem)
            if err is not None:
                return frozenset(), err
            if not elem_shas:
                return frozenset(), "invalid_wrapper_load_receipt:unattributed_list_item"
            all_shas.update(elem_shas)
    else:
        return frozenset(), "invalid_wrapper_load_receipt:expected_json_object_or_list"

    if norm_target is not None and entries and norm_target not in entries:
        return frozenset(), f"wrapper_load_receipt_mismatch:entry_expected={norm_target},got={','.join(sorted(entries))}"
    if not all_shas:
        return frozenset(), "invalid_wrapper_load_receipt:missing_loaded_artifact_sha256"
    return frozenset(all_shas), None


def _verify_wrapper_load_receipt(
    receipt_path: Path,
    expected_sha256: str,
    *,
    target_kernel: str | None = None,
) -> str | None:
    """Validate an independently measured wrapper/Direct-ELF load receipt against `expected_sha256`."""
    if not receipt_path.exists():
        return "missing_wrapper_load_receipt"
    if receipt_path.is_symlink():
        return "invalid_wrapper_load_receipt:symlink_rejected"
    try:
        st = receipt_path.stat()
    except TimeoutError:
        raise
    except OSError:
        return "invalid_wrapper_load_receipt:unreadable"
    if not receipt_path.is_file() or st.st_nlink > 1:
        return "invalid_wrapper_load_receipt:non_regular_or_hardlinked"
    bounded = safe_read_bounded(
        receipt_path,
        root=receipt_path.absolute().parent,
        max_bytes=4 * 1024 * 1024,
    )
    if bounded.truncated:
        return "invalid_wrapper_load_receipt:oversized"
    try:
        doc = json.loads(bounded.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "invalid_wrapper_load_receipt:malformed_json"
    shas, err = _collect_load_receipt_shas(doc, target_kernel=target_kernel)
    if err is not None:
        return err
    if shas != frozenset({expected_sha256}):
        return f"wrapper_load_receipt_mismatch:expected={expected_sha256},loaded={','.join(sorted(shas))}"
    return None


def _resolve_and_verify_binary_identity(
    config: SanitizerRunConfig,
) -> tuple[SanitizerImageIdentity | None, Path | None, str | None, bool, Path | None]:
    """Measure binary SHA-256 and enforce exact standalone identity or wrapper load-receipt requirement."""
    ident = config.identity
    target_bin: Path | None = config.binary_path
    cmd0_raw = Path(config.command[0]).expanduser()
    if cmd0_raw.is_file():
        cmd0_resolved: Path | None = cmd0_raw.resolve()
    else:
        which_cmd0 = shutil.which(config.command[0])
        cmd0_resolved = Path(which_cmd0).resolve() if which_cmd0 is not None and Path(which_cmd0).is_file() else None
    cmd0_is_file = cmd0_resolved is not None
    cmd0_is_interpreter = cmd0_resolved is not None and _is_known_interpreter(cmd0_resolved)

    env_receipt_raw = next((v.strip() for k, v in config.env_overrides if k == LOAD_RECEIPT_OUT_ENV and v.strip()), None)
    explicit_receipt_path: Path | None = config.load_receipt_path
    if env_receipt_raw is not None:
        env_receipt_path = Path(env_receipt_raw).expanduser()
        if explicit_receipt_path is not None and explicit_receipt_path.expanduser().resolve() != env_receipt_path.resolve():
            raise ValueError(
                f"conflicting load_receipt_path ({explicit_receipt_path}) and {LOAD_RECEIPT_OUT_ENV} ({env_receipt_path})"
            )
        explicit_receipt_path = env_receipt_path

    requires_load_receipt = False
    if target_bin is not None:
        if not target_bin.is_file():
            raise ValueError(f"sanitizer binary not found on disk: {target_bin}")
        bin_resolved = target_bin.resolve()
        exact_exe_match = cmd0_resolved is not None and bin_resolved == cmd0_resolved and not cmd0_is_interpreter
        if config.execution_mode == "standalone_binary":
            if not exact_exe_match:
                raise ValueError(
                    f"binary_identity_mismatch: standalone_binary requires exact executable match "
                    f"binary_path={target_bin} == command[0]={config.command[0]}"
                )
        elif not exact_exe_match:
            if cmd0_is_file and not cmd0_is_interpreter and explicit_receipt_path is None:
                raise ValueError(
                    f"binary_identity_mismatch: binary_path={target_bin} does not match "
                    f"executed command[0]={config.command[0]} (execution_mode={config.execution_mode!r}); "
                    "wrapper invocations require an independently measured load/submission receipt"
                )
            requires_load_receipt = True
    elif cmd0_is_file and not cmd0_is_interpreter and config.execution_mode in (
        "standalone_binary",
        "unknown",
        "direct_elf",
    ):
        target_bin = cmd0_resolved
    elif ident is not None and ident.artifact_sha256 is not None:
        raise ValueError(
            "binary_identity_unverifiable: supplied artifact_sha256 requires --binary <path> "
            "so the actual executed binary SHA-256 can be measured and verified"
        )

    canonical_cfg_sku: str | None = resolve_scaffold_sku(config.sku) if config.sku else None
    if target_bin is None:
        if canonical_cfg_sku is not None:
            if ident is None:
                ident = SanitizerImageIdentity(entry=config.target_kernel, sku=canonical_cfg_sku)
            elif ident.sku is None:
                ident = replace(ident, sku=canonical_cfg_sku)
        return ident, None, None, False, explicit_receipt_path

    if requires_load_receipt and explicit_receipt_path is not None and explicit_receipt_path.exists():
        raise ValueError(
            f"stale_or_preexisting_load_receipt: load receipt path already exists before execution: "
            f"{explicit_receipt_path}"
        )

    measured_sha = _measure_binary_sha256(target_bin)
    if ident is None:
        ident = SanitizerImageIdentity(
            entry=config.target_kernel,
            artifact_sha256=measured_sha,
            sku=canonical_cfg_sku,
        )
    else:
        if ident.artifact_sha256 is not None and ident.artifact_sha256 != measured_sha:
            raise ValueError(
                f"binary_identity_mismatch: supplied artifact_sha256={ident.artifact_sha256} "
                f"does not match measured {target_bin} sha256={measured_sha}"
            )
        if (
            not ident.instrumentation_delta
            and ident.release_artifact_sha256 is not None
            and ident.release_artifact_sha256 != measured_sha
        ):
            raise ValueError(
                f"binary_identity_mismatch: uninstrumented binary {target_bin} measured sha256={measured_sha} "
                f"does not match release_artifact_sha256={ident.release_artifact_sha256}"
            )
        ident = replace(
            ident,
            artifact_sha256=measured_sha,
            sku=ident.sku if ident.sku is not None else canonical_cfg_sku,
        )
    return ident, target_bin, measured_sha, requires_load_receipt, explicit_receipt_path


def _resolve_binary_identity(config: SanitizerRunConfig) -> SanitizerImageIdentity | None:
    ident, _, _, _, _ = _resolve_and_verify_binary_identity(config)
    return ident


def _is_non_reconstructible_producer_veto(reason: str) -> bool:
    return any(
        reason == prefix or reason.startswith(f"{prefix}:")
        for prefix in NON_RECONSTRUCTIBLE_PRODUCER_VETO_PREFIXES
    )


def _apply_producer_vetoes(
    report: SanitizerRunReport,
    veto_reasons: Sequence[str],
) -> SanitizerRunReport:
    deduped_vetoes = tuple(dict.fromkeys((*report.producer_veto_reasons, *veto_reasons)))
    if not deduped_vetoes:
        return report
    next_verdict = (
        report.verdict
        if report.verdict in (Verdict.FAIL, Verdict.TOOL_UNAVAILABLE, Verdict.UNCOLLECTED)
        else Verdict.ATTRIBUTION_UNKNOWN
    )
    merged_failures = tuple(dict.fromkeys((*report.failure_reasons, *deduped_vetoes)))
    return replace(
        report,
        passed=False,
        verdict=next_verdict,
        qualification_scope="unqualified",
        target_entry_qualified=False,
        process_level_clean_completion=False,
        producer_veto_reasons=deduped_vetoes,
        failure_reasons=merged_failures,
    )


def run_isolated_sanitizer(
    config: SanitizerRunConfig,
    *,
    log_dir: Path | None = None,
    report_out: Path | None = None,
    sanitizer_bin: str | None = None,
    symbolizer_bin: str = "llvm-symbolizer",
    objdump_bin: str = "msobjdump",
    symbolize_fn: Callable[[Path, str], str | None] | None = None,
    extra_sanitizer_args: tuple[str, ...] = (),
) -> SanitizerRunReport:
    """Run `mssanitizer` or `npu-check` in an owned isolated process group with zero silent fallback."""
    (
        resolved_identity,
        measured_bin_path,
        measured_bin_sha,
        requires_load_receipt,
        explicit_receipt_path,
    ) = _resolve_and_verify_binary_identity(config)
    probe = probe_sanitizer_capability(
        config.backend,
        config.tool,
        sanitizer_bin=sanitizer_bin,
        sku=config.sku,
        execution_mode=config.execution_mode,
    )
    if not probe.available or not probe.supported:
        reason_tag = (
            f"tool_unavailable:{config.backend}"
            if not probe.available
            else f"unsupported_capability:{config.backend}:{probe.reason}"
        )
        unavail = SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=config.backend,
            tool=config.tool,
            exit_code=None,
            timed_out=False,
            elapsed_s=0.0,
            passed=False,
            verdict=Verdict.TOOL_UNAVAILABLE,
            failure_reasons=(reason_tag,),
            verified_kernel_hits=0,
            target_kernel=config.target_kernel,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=None,
            unfinished_kernel_launches=0,
            tool_version=probe.tool_version,
            execution_mode=config.execution_mode,
            sync_completed=False,
            expected_calls=config.expected_calls,
            identity=resolved_identity,
        )
        if report_out is not None:
            atomic_write_text(report_out, json.dumps(unavail.to_dict(), indent=2) + "\n")
        return unavail

    default_name = "mssanitizer" if config.backend == "mssanitizer" else "npu-check"
    rel_paths = (
        ("bin/mssanitizer", "tools/mssanitizer/bin/mssanitizer")
        if config.backend == "mssanitizer"
        else ("bin/npu-check", "tools/npu-check/npu-check")
    )
    resolved_bin = _resolve_tool_path(sanitizer_bin or default_name, rel_paths)
    exe = str(resolved_bin) if resolved_bin is not None else (sanitizer_bin or default_name)

    if config.backend == "mssanitizer":
        argv_parts: list[str] = [exe, f"--tool={config.tool}"]
        if config.target_kernel is not None:
            argv_parts.extend(["--kernel-name", config.target_kernel])
        if extra_sanitizer_args:
            argv_parts.extend(extra_sanitizer_args)
        argv_parts.append("--")
        argv_parts.extend(config.command)
    else:
        # Real CANN 9.3.0 `npu-check` strictly requires two separate tokens `--tool <name>`
        # and rejects `--tool=<name>` as well as `--kernel-name` (kernel filtering is applied in parsing).
        argv_parts = [exe, "--tool", config.tool]
        if extra_sanitizer_args:
            argv_parts.extend(extra_sanitizer_args)
        argv_parts.append("--")
        argv_parts.extend(config.command)

    # Isolate sanitizer scratch temp files (`npu-check` leaves `$TMPDIR/npu-check-<uid>` behind)
    # unless the caller explicitly pinned TMPDIR/TEMP/TMP.
    override_keys = {k for k, _ in config.env_overrides}
    wrapper_receipt_veto: str | None = None
    with tempfile.TemporaryDirectory(prefix="mindie_san_tmp_") as san_tmp:
        scoped_env = list(config.env_overrides)
        for tmp_key in ("TMPDIR", "TEMP", "TMP"):
            if tmp_key not in override_keys:
                scoped_env.append((tmp_key, san_tmp))
        active_receipt_path: Path | None = None
        if requires_load_receipt:
            active_receipt_path = (
                explicit_receipt_path.expanduser()
                if explicit_receipt_path is not None
                else (Path(san_tmp) / "mindie_load_receipt.json")
            )
            if LOAD_RECEIPT_OUT_ENV not in override_keys:
                scoped_env.append((LOAD_RECEIPT_OUT_ENV, str(active_receipt_path)))
        spec = ProcessSpec(
            argv=tuple(argv_parts),
            deadline=Deadline.from_timeout(config.timeout_s),
            cwd=config.cwd,
            env_overrides=tuple(scoped_env),
            max_capture_bytes=_MAX_SANITIZER_CAPTURE_BYTES,
            kill_tree=True,
        )
        completed = run_owned(spec)
        if requires_load_receipt and active_receipt_path is not None and measured_bin_sha is not None:
            wrapper_receipt_veto = _verify_wrapper_load_receipt(
                active_receipt_path,
                measured_bin_sha,
                target_kernel=config.target_kernel,
            )
    combined_log = _combine_streams(completed.stdout, completed.stderr)
    elapsed_s = round(max(0.0, completed.elapsed_ms / 1000.0), 6)

    if completed.exit_code is not None:
        exit_code = int(completed.exit_code)
    elif completed.timed_out:
        exit_code = 124
    else:
        exit_code = 127

    effective_log_dir = log_dir if log_dir is not None else (report_out.parent if report_out is not None else None)
    raw_log_path: str | None = None
    raw_log_sha256: str | None = None
    if effective_log_dir is not None:
        raw_log_path, raw_log_sha256 = _write_raw_log(
            effective_log_dir,
            config.backend,
            config.tool,
            config.target_kernel,
            combined_log,
        )

    truncated = bool(completed.stdout_truncated or completed.stderr_truncated or completed.output_errors)
    if config.backend == "mssanitizer":
        report = parse_mssanitizer_output(
            combined_log,
            tool=config.tool,
            target_kernel=config.target_kernel,
            min_expected_hits=config.min_expected_hits,
            expected_calls=config.expected_calls,
            exit_code=exit_code,
            timed_out=completed.timed_out,
            output_truncated=truncated,
            elapsed_s=elapsed_s,
            raw_log_path=raw_log_path,
            raw_log_sha256=raw_log_sha256,
            strict_direct_elf=config.execution_mode == "direct_elf",
            execution_mode=config.execution_mode,
            tool_version=probe.tool_version,
            identity=resolved_identity,
        )
    else:
        report = parse_npu_check_output(
            combined_log,
            tool=config.tool,
            target_kernel=config.target_kernel,
            min_expected_hits=config.min_expected_hits,
            expected_calls=config.expected_calls,
            exit_code=exit_code,
            timed_out=completed.timed_out,
            output_truncated=truncated,
            elapsed_s=elapsed_s,
            raw_log_path=raw_log_path,
            raw_log_sha256=raw_log_sha256,
            execution_mode=config.execution_mode,
            tool_version=probe.tool_version,
            identity=resolved_identity,
        )

    if config.binary_path is not None and any(
        item.pc_hex is not None and item.source_location is None for item in report.findings
    ):
        symbolized = symbolize_findings(
            report.findings,
            config.binary_path,
            symbolizer_bin=symbolizer_bin,
            objdump_bin=objdump_bin,
            symbolize_fn=symbolize_fn,
            target_kernel=config.target_kernel,
        )
        report = replace(report, findings=symbolized)

    producer_vetoes: list[str] = []
    if wrapper_receipt_veto is not None:
        producer_vetoes.append(wrapper_receipt_veto)

    if measured_bin_path is not None and measured_bin_sha is not None:
        binary_intact = False
        if measured_bin_path.is_file():
            bounded_post = safe_read_bounded(
                measured_bin_path,
                root=measured_bin_path.absolute().parent,
                max_bytes=256 * 1024 * 1024,
                compute_sha256=True,
            )
            binary_intact = (not bounded_post.truncated) and (bounded_post.sha256 == measured_bin_sha)
        if not binary_intact:
            producer_vetoes.append("binary_modified_during_sanitizer_run")

    if producer_vetoes:
        report = _apply_producer_vetoes(report, producer_vetoes)

    if report_out is not None:
        atomic_write_text(report_out, json.dumps(report.to_dict(), indent=2) + "\n")

    return report


def load_and_reparse_sanitizer_report(
    report_path: Path,
    *,
    strict_direct_elf: bool = False,
    expected_calls: int | None = None,
    target_kernel: str | None = None,
    expected_tool: SanitizerTool | None = None,
) -> SanitizerRunReport:
    """Load a canonical `mindie.sanitizer-run-report/2` JSON and re-parse its raw log in-place.

    Explicitly ignores self-reported `passed`, `verdict`, `error_count`, `verified_kernel_hits`,
    and `findings` inside the JSON file.
    """
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(f"sanitizer report not found: {path}")
    bounded_report = safe_read_bounded(path, root=path.absolute().parent, max_bytes=16 << 20)
    if bounded_report.truncated:
        raise ValueError(f"sanitizer report exceeds maximum size: {path}")
    try:
        doc = json.loads(bounded_report.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid sanitizer report JSON {path}: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ValueError(f"sanitizer report must be a JSON object: {path}")
    if doc.get("schema") != SANITIZER_REPORT_SCHEMA:
        raise ValueError(
            f"unsupported sanitizer report schema {doc.get('schema')!r} in {path}; "
            f"expected {SANITIZER_REPORT_SCHEMA!r}"
        )

    raw_backend = doc.get("backend")
    if raw_backend == "mssanitizer":
        backend: SanitizerBackend = "mssanitizer"
    elif raw_backend == "npu-check":
        backend = "npu-check"
    else:
        raise ValueError(f"unsupported sanitizer backend {raw_backend!r} in {path}")

    raw_tool = doc.get("tool")
    if raw_tool == "memcheck":
        tool: SanitizerTool = "memcheck"
    elif raw_tool == "synccheck":
        tool = "synccheck"
    elif raw_tool == "racecheck":
        tool = "racecheck"
    else:
        raise ValueError(f"unsupported sanitizer tool {raw_tool!r} in {path}")

    raw_mode = doc.get("execution_mode", "unknown")
    if raw_mode == "direct_elf":
        exec_mode: SanitizerExecutionMode = "direct_elf"
    elif raw_mode == "standalone_binary":
        exec_mode = "standalone_binary"
    elif raw_mode == "python_script":
        exec_mode = "python_script"
    elif raw_mode == "pytorch_process":
        exec_mode = "pytorch_process"
    elif raw_mode == "unknown":
        exec_mode = "unknown"
    else:
        raise ValueError(f"unsupported execution_mode {raw_mode!r} in {path}")

    raw_exit = doc.get("exit_code")
    if raw_exit is not None and type(raw_exit) is not int:
        raise ValueError(f"exit_code must be an int or null in {path}")
    raw_timed_out = doc.get("timed_out")
    if raw_timed_out is None:
        if "timed_out" in doc:
            raise ValueError(f"timed_out must be a boolean in {path}")
        raw_timed_out = False
    if type(raw_timed_out) is not bool:
        raise ValueError(f"timed_out must be a boolean in {path}")
    raw_output_truncated = doc.get("output_truncated")
    if raw_output_truncated is None:
        if "output_truncated" in doc:
            raise ValueError(f"output_truncated must be a boolean in {path}")
        raw_output_truncated = False
    if type(raw_output_truncated) is not bool:
        raise ValueError(f"output_truncated must be a boolean in {path}")
    raw_elapsed = doc.get("elapsed_s")
    if raw_elapsed is None:
        if "elapsed_s" in doc:
            raise ValueError(f"elapsed_s must be a non-negative finite number in {path}")
        raw_elapsed = 0.0
    if isinstance(raw_elapsed, bool) or not isinstance(raw_elapsed, (int, float)) or not math.isfinite(raw_elapsed) or raw_elapsed < 0:
        raise ValueError(f"elapsed_s must be a non-negative finite number in {path}")

    raw_target = doc.get("target_kernel")
    if raw_target is not None and (not isinstance(raw_target, str) or not raw_target.strip()):
        raise ValueError(f"target_kernel must be null or non-empty string in {path}")
    raw_expected_calls = doc.get("expected_calls")
    if raw_expected_calls is not None and (type(raw_expected_calls) is not int or raw_expected_calls < 1):
        raise ValueError(f"expected_calls must be null or positive integer in {path}")
    raw_tool_version = doc.get("tool_version")
    if raw_tool_version is not None and not isinstance(raw_tool_version, str):
        raise ValueError(f"tool_version must be null or string in {path}")

    identity_raw = doc.get("identity")
    identity: SanitizerImageIdentity | None = None
    if identity_raw is not None:
        if not isinstance(identity_raw, Mapping):
            raise ValueError(f"identity must be null or JSON object in {path}")
        identity = SanitizerImageIdentity.from_dict(identity_raw)

    raw_log_field = doc.get("raw_log_path")
    if raw_log_field is not None and (not isinstance(raw_log_field, str) or not raw_log_field.strip()):
        raise ValueError(f"raw_log_path must be null or non-empty string in {path}")
    recorded_log_sha = doc.get("raw_log_sha256")
    if recorded_log_sha is not None and not isinstance(recorded_log_sha, str):
        raise ValueError(f"raw_log_sha256 must be null or string in {path}")

    target_entry_mismatch = (
        raw_target is not None
        and identity is not None
        and identity.entry is not None
        and raw_target != identity.entry
    )
    effective_target = target_kernel or raw_target or (identity.entry if identity and identity.entry else None)
    # NEVER infer authoritative expected_calls from submitted report JSON; only trust caller/plan frozen calls.
    effective_calls = expected_calls
    effective_strict = strict_direct_elf or exec_mode == "direct_elf"

    raw_reasons = doc.get("failure_reasons")
    reason_list = [r for r in raw_reasons if isinstance(r, str)] if isinstance(raw_reasons, list) else []
    raw_producer_vetoes = doc.get("producer_veto_reasons")
    explicit_vetoes: list[str] = []
    if raw_producer_vetoes is not None:
        if not isinstance(raw_producer_vetoes, list) or any(
            not isinstance(v, str) or not v.strip() or "\x00" in v for v in raw_producer_vetoes
        ):
            raise ValueError(f"producer_veto_reasons must be a list of non-empty strings in {path}")
        explicit_vetoes = [v.strip() for v in raw_producer_vetoes]
    legacy_vetoes = [r for r in reason_list if _is_non_reconstructible_producer_veto(r)]
    persisted_producer_vetoes = tuple(dict.fromkeys((*explicit_vetoes, *legacy_vetoes)))
    effective_output_truncated = raw_output_truncated or ("sanitizer_output_truncated" in reason_list)

    # Enforce backend `(tool, execution_mode, sku)` capability contract identically on re-parse!
    ident_sku = identity.sku if identity is not None else None
    try:
        cap_err = _check_backend_capability(backend, tool, exec_mode, ident_sku)
    except ValueError as exc:
        cap_err = str(exc)
    if cap_err is not None:
        return SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=backend,
            tool=tool,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            elapsed_s=float(raw_elapsed),
            passed=False,
            verdict=Verdict.TOOL_UNAVAILABLE,
            failure_reasons=(f"unsupported_capability:{backend}:{cap_err}",),
            verified_kernel_hits=0,
            target_kernel=effective_target,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=raw_log_field,
            unfinished_kernel_launches=0,
            tool_version=raw_tool_version,
            execution_mode=exec_mode,
            sync_completed=False,
            expected_calls=effective_calls,
            identity=identity,
            output_truncated=effective_output_truncated,
        )

    # Tool-unavailable reports have no raw log; NEVER upgrade them to PASS.
    if raw_log_field is None:
        if raw_exit is None and any(
            r.startswith(("tool_unavailable:", "unsupported_capability:")) for r in reason_list
        ):
            return SanitizerRunReport(
                schema=SANITIZER_REPORT_SCHEMA,
                backend=backend,
                tool=tool,
                exit_code=None,
                timed_out=raw_timed_out,
                elapsed_s=float(raw_elapsed),
                passed=False,
                verdict=Verdict.TOOL_UNAVAILABLE,
                failure_reasons=tuple(reason_list) or (f"tool_unavailable:{backend}",),
                verified_kernel_hits=0,
                target_kernel=effective_target,
                error_count=0,
                warning_count=0,
                findings=(),
                raw_log_path=None,
                unfinished_kernel_launches=0,
                tool_version=raw_tool_version,
                execution_mode=exec_mode,
                sync_completed=False,
                expected_calls=effective_calls,
                identity=identity,
            )
        return SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=backend,
            tool=tool,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            elapsed_s=float(raw_elapsed),
            passed=False,
            verdict=Verdict.UNCOLLECTED,
            failure_reasons=("missing_raw_sanitizer_log",),
            verified_kernel_hits=0,
            target_kernel=effective_target,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=None,
            unfinished_kernel_launches=0,
            tool_version=raw_tool_version,
            execution_mode=exec_mode,
            sync_completed=False,
            expected_calls=effective_calls,
            identity=identity,
        )

    log_path = Path(raw_log_field)
    if not log_path.is_absolute():
        log_path = (path.parent / log_path).resolve()
    if not log_path.is_file():
        return SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=backend,
            tool=tool,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            elapsed_s=float(raw_elapsed),
            passed=False,
            verdict=Verdict.UNCOLLECTED,
            failure_reasons=(f"missing_raw_sanitizer_log:{log_path}",),
            verified_kernel_hits=0,
            target_kernel=effective_target,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=str(log_path),
            unfinished_kernel_launches=0,
            tool_version=raw_tool_version,
            execution_mode=exec_mode,
            sync_completed=False,
            expected_calls=effective_calls,
            identity=identity,
        )

    bounded_log = safe_read_bounded(
        log_path,
        root=log_path.absolute().parent,
        max_bytes=_MAX_SANITIZER_CAPTURE_BYTES,
        compute_sha256=True,
    )
    if bounded_log.truncated or bounded_log.sha256 is None:
        return SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=backend,
            tool=tool,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            elapsed_s=float(raw_elapsed),
            passed=False,
            verdict=Verdict.UNCOLLECTED,
            failure_reasons=("raw_log_truncated_or_oversized",),
            verified_kernel_hits=0,
            target_kernel=effective_target,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=str(log_path),
            unfinished_kernel_launches=0,
            tool_version=raw_tool_version,
            execution_mode=exec_mode,
            sync_completed=False,
            expected_calls=effective_calls,
            identity=identity,
            output_truncated=True,
        )

    raw_text = bounded_log.data.decode("utf-8", errors="replace")
    if backend == "mssanitizer" and effective_strict and effective_target is None:
        return SanitizerRunReport(
            schema=SANITIZER_REPORT_SCHEMA,
            backend=backend,
            tool=tool,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            elapsed_s=float(raw_elapsed),
            passed=False,
            verdict=Verdict.ATTRIBUTION_UNKNOWN,
            failure_reasons=("missing_target_kernel_for_direct_elf",),
            verified_kernel_hits=0,
            target_kernel=None,
            error_count=0,
            warning_count=0,
            findings=(),
            raw_log_path=str(log_path),
            raw_log_sha256=bounded_log.sha256,
            unfinished_kernel_launches=0,
            tool_version=raw_tool_version,
            execution_mode="direct_elf",
            sync_completed=False,
            expected_calls=effective_calls,
            identity=identity,
            output_truncated=effective_output_truncated,
        )
    if backend == "mssanitizer":
        reparsed = parse_mssanitizer_output(
            raw_text,
            tool=tool,
            target_kernel=effective_target,
            min_expected_hits=effective_calls if effective_calls is not None else 1,
            expected_calls=effective_calls,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            output_truncated=effective_output_truncated,
            elapsed_s=float(raw_elapsed),
            raw_log_path=str(log_path),
            raw_log_sha256=bounded_log.sha256,
            strict_direct_elf=effective_strict,
            execution_mode=exec_mode,
            tool_version=raw_tool_version,
            identity=identity,
        )
        if effective_strict and effective_calls is None:
            next_v = Verdict.UNCOLLECTED if reparsed.verdict is Verdict.PASS else reparsed.verdict
            reparsed = replace(
                reparsed,
                passed=False,
                verdict=next_v,
                qualification_scope="unqualified",
                target_entry_qualified=False,
                process_level_clean_completion=False,
                expected_calls=None,
                failure_reasons=(*reparsed.failure_reasons, "missing_expected_calls_for_direct_elf"),
            )
    else:
        reparsed = parse_npu_check_output(
            raw_text,
            tool=tool,
            target_kernel=effective_target,
            min_expected_hits=effective_calls if effective_calls is not None else 1,
            expected_calls=effective_calls,
            exit_code=raw_exit,
            timed_out=raw_timed_out,
            output_truncated=effective_output_truncated,
            elapsed_s=float(raw_elapsed),
            raw_log_path=str(log_path),
            raw_log_sha256=bounded_log.sha256,
            execution_mode=exec_mode,
            tool_version=raw_tool_version,
            identity=identity,
        )

    extra_failures: list[str] = []
    attribution_only_failures = True
    if target_entry_mismatch and identity is not None:
        extra_failures.append(f"target_kernel_entry_mismatch:target={raw_target},entry={identity.entry}")
    if recorded_log_sha is None:
        extra_failures.append("missing_raw_log_sha256")
    elif recorded_log_sha != bounded_log.sha256:
        attribution_only_failures = False
        extra_failures.append(
            f"raw_log_sha256_mismatch: recorded={recorded_log_sha} actual={bounded_log.sha256}"
        )
    if expected_tool is not None and tool != expected_tool:
        attribution_only_failures = False
        extra_failures.append(f"sanitizer_tool_mismatch: expected={expected_tool} got={tool}")
    if extra_failures:
        if reparsed.verdict is Verdict.FAIL or not attribution_only_failures:
            next_verdict = Verdict.FAIL
        elif reparsed.verdict in (Verdict.TOOL_UNAVAILABLE, Verdict.UNCOLLECTED):
            next_verdict = reparsed.verdict
        else:
            next_verdict = Verdict.ATTRIBUTION_UNKNOWN
        reparsed = replace(
            reparsed,
            passed=False,
            verdict=next_verdict,
            qualification_scope="unqualified",
            target_entry_qualified=False,
            process_level_clean_completion=False,
            failure_reasons=(*reparsed.failure_reasons, *extra_failures),
        )
    if persisted_producer_vetoes:
        reparsed = _apply_producer_vetoes(reparsed, persisted_producer_vetoes)
    return reparsed


def _parse_env_overrides(items: Sequence[str]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for raw in items:
        key, sep, value = raw.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"invalid --env value {raw!r}; expected KEY=VALUE")
        pairs.append((key, value))
    return tuple(pairs)


def _build_standalone_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.debugger.sanitize",
        description="Timeout-isolated Ascend sanitizer runner (`mssanitizer` | `npu-check`) emitting canonical reports.",
    )
    parser.add_argument(
        "--backend",
        choices=("mssanitizer", "npu-check"),
        default="mssanitizer",
        help="Sanitizer backend (zero silent fallback between backends).",
    )
    parser.add_argument(
        "--tool",
        choices=("memcheck", "synccheck", "racecheck"),
        default="memcheck",
        help="Sanitizer checking mode.",
    )
    parser.add_argument("--target-kernel", default=None, help="Expected kernel name to verify hits against.")
    parser.add_argument("--min-hits", type=int, default=1, help="Minimum verified kernel hits required for PASS.")
    parser.add_argument("--expected-calls", type=int, default=None, help="Exact expected kernel invocation count.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Hard wall-clock deadline in seconds.")
    parser.add_argument("--binary", type=Path, default=None, help="Optional ELF/.so for PC symbolization and SHA binding.")
    parser.add_argument("--cwd", type=Path, default=None, help="Optional working directory.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory to persist raw sanitizer logs.")
    parser.add_argument("--report-out", type=Path, default=None, help="Output path for canonical sanitizer report JSON.")
    parser.add_argument(
        "--execution-mode",
        choices=("direct_elf", "standalone_binary", "python_script", "pytorch_process", "unknown"),
        default="unknown",
        help="Workload execution mode for capability & strictness enforcement.",
    )
    parser.add_argument("--sku", default=None, help="Target Ascend SKU or alias.")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="Environment override (repeatable).")
    parser.add_argument("--sanitizer-bin", default=None, help="Explicit sanitizer executable path or name.")
    parser.add_argument("--symbolizer-bin", default="llvm-symbolizer", help="Path or name of llvm-symbolizer.")
    parser.add_argument("--objdump-bin", default="msobjdump", help="Path or name of msobjdump.")
    parser.add_argument("--json", action="store_true", dest="emit_json", help="Emit canonical JSON report to stdout.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Target command after '--'.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_standalone_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a target command is required after `--`")

    try:
        config = SanitizerRunConfig(
            backend=args.backend,
            tool=args.tool,
            command=tuple(command),
            target_kernel=args.target_kernel,
            min_expected_hits=args.min_hits,
            expected_calls=args.expected_calls,
            timeout_s=args.timeout,
            binary_path=args.binary,
            cwd=args.cwd,
            env_overrides=_parse_env_overrides(args.env),
            execution_mode=args.execution_mode,
            sku=args.sku,
        )
    except ValueError as exc:
        parser.error(str(exc))

    report = run_isolated_sanitizer(
        config,
        log_dir=args.log_dir,
        report_out=args.report_out,
        sanitizer_bin=args.sanitizer_bin,
        symbolizer_bin=args.symbolizer_bin,
        objdump_bin=args.objdump_bin,
    )
    if args.emit_json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        reasons = ",".join(report.failure_reasons) if report.failure_reasons else "none"
        sys.stdout.write(
            f"[dbg sanitize] {report.verdict.value.upper()} backend={report.backend} tool={report.tool} "
            f"rc={report.exit_code} timed_out={report.timed_out} hits={report.verified_kernel_hits} "
            f"errors={report.error_count} warnings={report.warning_count} "
            f"elapsed_s={report.elapsed_s:.3f} reasons={reasons}\n"
        )
        for finding in report.findings:
            loc = f" at {finding.source_location}" if finding.source_location else ""
            pc = f" pc={finding.pc_hex}" if finding.pc_hex else ""
            sys.stdout.write(f"  - [{finding.severity}] {finding.category}{pc}{loc}: {finding.raw_line}\n")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
