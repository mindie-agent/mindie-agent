# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Timeout-isolated CANN mssanitizer runner with anti-false-pass hit checks and PC symbolization.

[Role] Execute `mssanitizer` (`memcheck`, `synccheck`, `racecheck`) inside an owned process group
with a hard deadline, parse real CANN 9.3.0 diagnostics, reject silent rc=0 hazards and zero-hit
bypasses, and symbolize unresolved device PCs via `llvm-symbolizer`.
[Invariants]
- Pure Python control-plane at top level: imports only stdlib and `mindie_agent.core`.
- Subprocesses route exclusively through `mindie_agent.core.process.run_owned` with `kill_tree=True`.
- Every `except OSError` handler is preceded by `except TimeoutError: raise`.
- Anti-false-pass fail-closed rules reject timeouts, non-zero exit codes, insufficient verified
  kernel hits, truncated capture streams, errors, and OOB/race/sync hazard warnings even when rc=0.
[Timeouts & Locks] Bounded by `SanitizerRunConfig.timeout_s` via `Deadline.from_timeout`.
[Side-Effect Policy] Zero side effects on import; only writes raw logs when `log_dir` is provided.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

__all__ = (
    "SANITIZER_REPORT_SCHEMA",
    "FindingSeverity",
    "SanitizerFinding",
    "SanitizerRunConfig",
    "SanitizerRunReport",
    "SanitizerTool",
    "parse_mssanitizer_output",
    "run_isolated_sanitizer",
    "symbolize_findings",
)

SANITIZER_REPORT_SCHEMA = "mindie.sanitizer-run-report/1"

SanitizerTool = Literal["memcheck", "synccheck", "racecheck"]
FindingSeverity = Literal["error", "warning"]

_VALID_TOOLS: frozenset[str] = frozenset({"memcheck", "synccheck", "racecheck"})
_MAX_SANITIZER_CAPTURE_BYTES = 32 * 1024 * 1024
_DEFAULT_SYMBOLIZER_TIMEOUT_S = 15.0

# Hazard warning categories that fail the run even when mssanitizer exits with rc=0.
_HAZARD_WARNING_CATEGORIES: frozenset[str] = frozenset({
    "out_of_bounds",
    "illegal_read",
    "illegal_write",
    "misaligned_access",
    "race_hazard",
    "sync_hazard",
    "uninitialized_memory",
    "illegal_free",
    "memcheck_hazard",
})

# Real CANN 9.3.0 mssanitizer kernel launch & finish markers.
_START_KERNEL_RE = re.compile(
    r"^\[mssanitizer\]\s+Start\s+(?P<tool>\w+)\s+sanitizer\s+on\s+kernel\s+(?P<kernel>.+?)\s*$"
)
_FINISH_KERNEL_RE = re.compile(
    r"^\[mssanitizer\]\s+Sanitizer\s+finished\s+on\s+kernel\s+(?P<kernel>.+?)\.\s+(?P<summary>.+?)\s*$"
)
_FINISH_COUNT_RE = re.compile(r"^(?P<count>\d+)\s+errors?\s+detected\.?$", re.IGNORECASE)

# Real CANN 9.3.0 `====== ERROR:` / `====== WARNING:` / `====== SUMMARY:` headers.
_BLOCK_HEADER_RE = re.compile(r"^={6}\s+(?P<sev>ERROR|WARNING)\s*:\s*(?P<msg>.*)$")
_BLOCK_SUMMARY_RE = re.compile(r"^={6}\s+SUMMARY\s*:\s*(?P<msg>.*)$")
_BLOCK_CONT_RE = re.compile(r"^={6}\s+(?P<body>\S.*)$")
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

_BACKTRACE_FRAME_RE = re.compile(
    r"#\d+\s+(?P<file>[^\s:]+):(?P<line>[1-9]\d*)(?::\d+)?"
)
_INLINE_SOURCE_RE = re.compile(
    r"(?P<file>(?:[A-Za-z0-9_./+-]+/)?[A-Za-z0-9_.-]+\.(?:asc|cu|cpp|cc|cxx|c|h|hpp|mlir|py)):(?P<line>[1-9]\d*)(?::\d+)?"
)
_BLOCK_CORE_TYPE_RE = re.compile(
    r"\b(?:core_type\s*[:=\[]\s*(?P<kv>AIC|AIV\d*|MIX|AI_CORE|AI_VECTOR_CORE)|"
    r"block\s+(?:(?P<blk1>aiv|aic)\s*\(\d+\)|\d+\s*\(\s*(?P<blk2>aiv|aic)\s*\)))",
    re.IGNORECASE,
)
_BLOCK_KERNEL_RE = re.compile(
    r"\b(?:on|at)\s+(?:GM|UB|L1|L0A|L0B|L0C|STACK|BT|FP)\s+in\s+(?P<kernel>[A-Za-z_][A-Za-z0-9_.$:-]*)",
    re.IGNORECASE,
)

_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("out_of_bounds", re.compile(r"\b(?:out[- ]of[- ]bounds|oob|out\s+of\s+range)\b", re.IGNORECASE)),
    ("illegal_write", re.compile(r"\b(?:illegal|invalid)\s+write\b", re.IGNORECASE)),
    ("illegal_read", re.compile(r"\b(?:illegal|invalid)\s+read\b", re.IGNORECASE)),
    ("misaligned_access", re.compile(r"\b(?:misaligned|unaligned|not\s+aligned)\b", re.IGNORECASE)),
    ("race_hazard", re.compile(r"\b(?:raw|waw|war)\s+hazard\b|\bdata\s+race\b|\brace\s+hazard\b|\bracecheck\b", re.IGNORECASE)),
    (
        "sync_hazard",
        re.compile(
            r"\bsync(?:check)?\s+hazard\b|\b(?:missing|redundant|unmatched)\s+sync\b|"
            r"\b(?:pipe_barrier|set_flag|wait_flag|barrier|deadlock|cross[- ]core\s+sync)\b",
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
    """Configuration for a timeout-isolated `mssanitizer` invocation."""

    tool: SanitizerTool
    command: tuple[str, ...]
    target_kernel: str | None = None
    min_expected_hits: int = 1
    timeout_s: float = 120.0
    binary_path: Path | None = None
    cwd: Path | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.tool not in _VALID_TOOLS:
            raise ValueError(f"unsupported sanitizer tool {self.tool!r}; expected one of {sorted(_VALID_TOOLS)}")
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


_JsonValue = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]


@dataclass(frozen=True, slots=True)
class SanitizerFinding:
    """One parsed CANN `mssanitizer` error or warning finding."""

    severity: FindingSeverity
    category: str
    pc_hex: str | None
    offset_hex: str | None
    source_location: str | None
    raw_line: str
    core_type: str | None = None
    kernel_name: str | None = None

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


@dataclass(frozen=True, slots=True)
class SanitizerRunReport:
    """Verified outcome of an `mssanitizer` execution with anti-false-pass verdict."""

    schema: str
    tool: str
    exit_code: int
    timed_out: bool
    elapsed_s: float
    passed: bool
    failure_reasons: tuple[str, ...]
    verified_kernel_hits: int
    target_kernel: str | None
    error_count: int
    warning_count: int
    findings: tuple[SanitizerFinding, ...]
    raw_log_path: str | None
    unfinished_kernel_launches: int = 0

    def to_dict(self) -> dict[str, _JsonValue]:
        return {
            "schema": self.schema,
            "tool": self.tool,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "elapsed_s": self.elapsed_s,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "verified_kernel_hits": self.verified_kernel_hits,
            "target_kernel": self.target_kernel,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [item.to_dict() for item in self.findings],
            "raw_log_path": self.raw_log_path,
            "unfinished_kernel_launches": self.unfinished_kernel_launches,
        }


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
        token = (match.group("kv") or match.group("blk1") or match.group("blk2") or "").upper()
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


def _summary_indicates_errors(summary: str) -> bool:
    stripped = summary.strip()
    if stripped == "No error detected.":
        return False
    if "see all detected errors above" in stripped.lower():
        return True
    count_match = _FINISH_COUNT_RE.fullmatch(stripped)
    if count_match is not None:
        return int(count_match.group("count")) > 0
    return True


def _kernel_matches_target(logged_kernel: str, target_kernel: str | None) -> bool:
    if target_kernel is None:
        return True
    # CANN 9.3.0 `mssanitizer --kernel-name <NAME>` uses substring matching on kernel names.
    return target_kernel in logged_kernel


def parse_mssanitizer_output(
    log_text: str,
    *,
    tool: str,
    target_kernel: str | None = None,
    min_expected_hits: int = 1,
    exit_code: int = 0,
    timed_out: bool = False,
    elapsed_s: float = 0.0,
    raw_log_path: str | None = None,
) -> SanitizerRunReport:
    """Parse real CANN 9.3.0 `mssanitizer` logs and enforce strict anti-false-pass rules."""
    if tool not in _VALID_TOOLS:
        raise ValueError(f"unsupported sanitizer tool {tool!r}; expected one of {sorted(_VALID_TOOLS)}")
    if target_kernel is not None and (not isinstance(target_kernel, str) or not target_kernel.strip()):
        raise ValueError("target_kernel must be None or a non-empty string")
    if type(min_expected_hits) is not int or min_expected_hits < 1:
        raise ValueError("min_expected_hits must be a positive integer (>= 1)")
    if type(exit_code) is not int:
        raise TypeError("exit_code must be an int")

    lines = log_text.splitlines()
    pending_starts: list[tuple[str, str]] = []
    verified_kernel_hits = 0
    finish_reported_errors = False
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
            # CANN LeakCheck places a single blank line before `======    Direct leak ...`.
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

        start_match = _START_KERNEL_RE.match(stripped)
        if start_match is not None:
            _flush_active()
            pending_starts.append((start_match.group("tool").lower(), start_match.group("kernel")))
            continue

        finish_match = _FINISH_KERNEL_RE.match(stripped)
        if finish_match is not None:
            _flush_active()
            finished_kernel = finish_match.group("kernel")
            summary = finish_match.group("summary")
            if _summary_indicates_errors(summary):
                finish_reported_errors = True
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
                if started_tool == tool and _kernel_matches_target(finished_kernel, target_kernel):
                    verified_kernel_hits += 1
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
        if started_tool == tool and _kernel_matches_target(started_kernel, target_kernel)
    )

    error_count = sum(1 for item in findings if item.severity == "error")
    warning_count = sum(1 for item in findings if item.severity == "warning")
    has_hazard_warning = any(
        item.severity == "warning" and item.category in _HAZARD_WARNING_CATEGORIES
        for item in findings
    )

    failure_reasons: list[str] = []
    if timed_out:
        failure_reasons.append("sanitizer_timeout")
    if exit_code != 0:
        failure_reasons.append("nonzero_exit_code")
    if verified_kernel_hits < min_expected_hits:
        failure_reasons.append("zero_or_insufficient_kernel_hits")
    if unfinished_target_launches > 0:
        failure_reasons.append("unfinished_target_kernel_launches")
    if error_count > 0 or has_hazard_warning or finish_reported_errors:
        if exit_code == 0:
            failure_reasons.append("silent_rc0_hazard_detected")
        else:
            failure_reasons.append("sanitizer_hazard_detected")

    return SanitizerRunReport(
        schema=SANITIZER_REPORT_SCHEMA,
        tool=tool,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=float(elapsed_s),
        passed=len(failure_reasons) == 0,
        failure_reasons=tuple(failure_reasons),
        verified_kernel_hits=verified_kernel_hits,
        target_kernel=target_kernel,
        error_count=error_count,
        warning_count=warning_count,
        findings=tuple(findings),
        raw_log_path=raw_log_path,
        unfinished_kernel_launches=unfinished_target_launches,
    )


def _resolve_tool_path(tool_name: str, cann_rel_paths: Sequence[str]) -> Path | None:
    candidate = Path(tool_name)
    if candidate.is_file():
        return candidate
    located = shutil.which(tool_name)
    if located is not None:
        return Path(located)
    roots: list[Path] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_TOOLKIT_LATEST_HOME"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    roots.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    for root in roots:
        for rel in cann_rel_paths:
            probe = root / rel
            if probe.is_file():
                return probe
    return None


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
    """Symbolize device PCs through the shared `PcSourceMapper` (supports Direct-ELF & fat `.so`)."""
    if not pc_hexes or not binary_path.is_file():
        return {}
    from mindie_agent.kernel.diagnostics import PcSourceMapper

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
    pending_items = [
        item for item in findings if item.source_location is None and item.pc_hex is not None
    ]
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


def _write_raw_log(log_dir: Path, tool: str, target_kernel: str | None, content: str) -> str:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_kernel = (
            re.sub(r"[^A-Za-z0-9_.-]+", "_", target_kernel).strip("_")[:48]
            if target_kernel is not None
            else "all"
        )
        stamp = f"{time.time_ns()}_{os.getpid()}"
        log_path = log_dir / f"mssanitizer_{tool}_{safe_kernel}_{stamp}.log"
        log_path.write_text(content, encoding="utf-8", newline="\n")
        return str(log_path)
    except TimeoutError:
        raise
    except OSError as exc:
        raise OSError(f"failed to write sanitizer raw log in {log_dir}: {exc}") from exc


def run_isolated_sanitizer(
    config: SanitizerRunConfig,
    *,
    log_dir: Path | None = None,
    sanitizer_bin: str = "mssanitizer",
    symbolizer_bin: str = "llvm-symbolizer",
    objdump_bin: str = "msobjdump",
    symbolize_fn: Callable[[Path, str], str | None] | None = None,
    extra_sanitizer_args: tuple[str, ...] = (),
) -> SanitizerRunReport:
    """Run `mssanitizer` in an owned isolated process group with hard timeout and hit verification."""
    resolved_sanitizer = _resolve_tool_path(sanitizer_bin, ("bin/mssanitizer",))
    exe = str(resolved_sanitizer) if resolved_sanitizer is not None else sanitizer_bin

    argv_parts: list[str] = [exe, f"--tool={config.tool}"]
    if config.target_kernel is not None:
        argv_parts.extend(["--kernel-name", config.target_kernel])
    if extra_sanitizer_args:
        argv_parts.extend(extra_sanitizer_args)
    argv_parts.append("--")
    argv_parts.extend(config.command)

    spec = ProcessSpec(
        argv=tuple(argv_parts),
        deadline=Deadline.from_timeout(config.timeout_s),
        cwd=config.cwd,
        env_overrides=config.env_overrides,
        max_capture_bytes=_MAX_SANITIZER_CAPTURE_BYTES,
        kill_tree=True,
    )
    completed = run_owned(spec)
    combined_log = _combine_streams(completed.stdout, completed.stderr)
    elapsed_s = round(max(0.0, completed.elapsed_ms / 1000.0), 6)

    if completed.exit_code is not None:
        exit_code = int(completed.exit_code)
    elif completed.timed_out:
        exit_code = 124
    else:
        exit_code = 127

    raw_log_path: str | None = None
    if log_dir is not None:
        raw_log_path = _write_raw_log(log_dir, config.tool, config.target_kernel, combined_log)

    report = parse_mssanitizer_output(
        combined_log,
        tool=config.tool,
        target_kernel=config.target_kernel,
        min_expected_hits=config.min_expected_hits,
        exit_code=exit_code,
        timed_out=completed.timed_out,
        elapsed_s=elapsed_s,
        raw_log_path=raw_log_path,
    )

    if completed.stdout_truncated or completed.stderr_truncated or completed.output_errors:
        reasons = (*report.failure_reasons, "sanitizer_output_truncated")
        report = replace(report, passed=False, failure_reasons=reasons)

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

    return report


def _parse_env_overrides(items: Sequence[str]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for raw in items:
        key, sep, value = raw.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"invalid --env value {raw!r}; expected KEY=VALUE")
        pairs.append((key, value))
    return tuple(pairs)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m mindie_agent.kernel.target_kit.sanitizer_runner",
        description="Timeout-isolated CANN mssanitizer runner with anti-false-pass hit verification.",
    )
    parser.add_argument(
        "--tool",
        choices=("memcheck", "synccheck", "racecheck"),
        default="memcheck",
        help="CANN mssanitizer tool to execute.",
    )
    parser.add_argument(
        "--target-kernel",
        default=None,
        help="Kernel name (or substring) to filter and verify execution hits against.",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=1,
        help="Minimum verified kernel execution hits required for PASS (default: 1).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Hard wall-clock deadline in seconds before killing the process group (default: 120).",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Optional device ELF binary for automatic llvm-symbolizer PC symbolization.",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=None,
        help="Optional working directory for the sanitizer process.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Optional directory to persist the full raw mssanitizer log.",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Environment override for the sanitizer process (repeatable).",
    )
    parser.add_argument(
        "--sanitizer-bin",
        default="mssanitizer",
        help="Path or executable name of mssanitizer (default: mssanitizer).",
    )
    parser.add_argument(
        "--symbolizer-bin",
        default="llvm-symbolizer",
        help="Path or executable name of llvm-symbolizer (default: llvm-symbolizer).",
    )
    parser.add_argument(
        "--objdump-bin",
        default="msobjdump",
        help="Path or executable name of msobjdump for fat .so extraction (default: msobjdump).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON SanitizerRunReport to stdout.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute under mssanitizer (precede with `--`).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a target command is required after `--`")

    try:
        config = SanitizerRunConfig(
            tool=args.tool,
            command=tuple(command),
            target_kernel=args.target_kernel,
            min_expected_hits=args.min_hits,
            timeout_s=args.timeout,
            binary_path=args.binary,
            cwd=args.cwd,
            env_overrides=_parse_env_overrides(args.env),
        )
    except ValueError as exc:
        parser.error(str(exc))
    report = run_isolated_sanitizer(
        config,
        log_dir=args.log_dir,
        sanitizer_bin=args.sanitizer_bin,
        symbolizer_bin=args.symbolizer_bin,
        objdump_bin=args.objdump_bin,
    )
    if args.emit_json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        status = "PASS" if report.passed else "FAIL"
        reasons = ",".join(report.failure_reasons) if report.failure_reasons else "none"
        sys.stdout.write(
            f"[sanitizer_runner] {status} tool={report.tool} rc={report.exit_code} "
            f"timed_out={report.timed_out} hits={report.verified_kernel_hits} "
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
