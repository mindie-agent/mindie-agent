# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only Ascend device exception PC extraction, ELF64 offset mapping, and fat-binary symbolization.

[Role] Canonical owner of `mindie dbg exception --fault-log L --binary B` and `PcSourceMapper`.
Parses 507015/507035 plogs and sanitizer logs, inspects Direct-ELF (`0x1029`) or fat `.so`
containers via `mindie_agent.core.elf64` + `msobjdump` + `llvm-symbolizer`, disambiguates
AIC/AIV/entry candidates, and flags incomplete or mismatched symbolization without fabricating
pseudo-exact source lines.
[Invariants]
- Strictly zero `mindie_agent.kernel` imports (acyclic: `debugger` imports only `contracts`, `core`, `debugger`, `remote`).
- Strictly zero `torch` / `torch_npu` imports.
- Read-only by default: never replays operators or triggers hardware fault probes.
- All subprocess calls route through `mindie_agent.core.process.run_owned` with `Deadline`.
- Preserves raw PC, address kind, load base, `.text` range, core type, entry, actual image SHA-256,
  symbol source, and explicit `symbolization_incomplete` status.
[Timeouts & Locks] Bounded by caller `timeout_s` via `Deadline.from_timeout`.
[Side-Effect Policy] Read-only inspection; extracts fat `.so` members only into a private temporary directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.elf64 import DEVICE_ELF_MACHINE, ElfKind
from mindie_agent.contracts.kernel import require_sha256
from mindie_agent.core.elf64 import (
    MAX_ELF_BYTES,
    classify_elf64_target,
    parse_elf64,
    parse_elf64_symbols,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned

__all__ = (
    "FaultAddressKind",
    "FaultDiagnosisReport",
    "FaultDiagnosisStatus",
    "FaultPcRecord",
    "PcSourceMapper",
    "RegisterArchitecture",
    "RegisterDecodeResult",
    "SymbolSourceKind",
    "SymbolizeStatus",
    "SymbolizedCandidate",
    "SymbolizedFault",
    "SymbolizedFrame",
    "decode_exception_registers",
    "diagnose_fault_log",
    "diagnose_fault_log_file",
    "extract_fault_pcs",
    "find_text_base_offset",
    "parse_llvm_symbolizer_json",
    "symbolize_device_fault",
    "symbolize_pcs",
)

_SHT_PROGBITS = 1
_SHF_EXECINSTR = 4
_STT_FUNC = 2
_STB_GLOBAL = 1
_STB_WEAK = 2

_SYNTHETIC_SYMBOL_PREFIXES = (
    ".ParamSummary_",
    ".ParamInfo_",
    ".CrossCoreSync_",
    ".Kernel_Type_",
    ".AIV_Kernel_Type_",
    ".AIC_Kernel_Type_",
    ".ascend.meta.",
    "$d.",
)

FaultAddressKind = Literal["pc_with_base", "relative_offset", "absolute_pc"]
SymbolSourceKind = Literal["llvm-symbolizer", "elf_symtab", "none"]
SymbolizeStatus = Literal[
    "resolved",
    "ambiguous",
    "no_debug_lineinfo",
    "out_of_text_range",
    "symbolizer_error",
    "no_device_elf",
    "binary_mismatch",
]
FaultDiagnosisStatus = Literal["resolved", "partial", "unresolved", "no_fault_pcs"]
RegisterArchitecture = Literal[
    "david_v120",
    "stars_910b",
    "a3_9362_unverified",
    "a3_9382_unverified",
    "a3_unverified",
    "unrecognized",
]
RegisterDispatchBasis = Literal[
    "product_and_registers",
    "product_only",
    "register_signature",
    "a3_explicit_unverified",
    "conflict_preserved",
    "unrecognized",
]

_MSAICERR_CONCLUSIONS: Mapping[int, str] = {
    101: "invalid_argument",
    102: "data_not_found_or_parse_failed",
    103: "environment_or_dependency_error",
    104: "single_op_repro_passed_not_reproduced",
    105: "single_op_repro_failed_reproduced",
    106: "aicore_error_analyzed_without_repro",
    107: "internal_or_unknown_analysis_error",
}
_MSAICERR_RECOGNIZED_VER_RE = re.compile(
    r"(?:msaicerr(?:/cann-|[/\s_-]+v?)?(?:9\.[23](?:\.\d+)?[A-Za-z0-9._-]*|8\.[0-5](?:\.\d+)?[A-Za-z0-9._-]*))",
    re.IGNORECASE,
)
_MSAICERR_CONCLUSION_RE = re.compile(
    r"\b(?:msaicerr\s+(?:exit|return|conclusion)\s*(?:code)?|conclusion_code|msaicerr_rc)\s*[:=]\s*(10[1-7])\b",
    re.IGNORECASE,
)
_TOOL_EXIT_CODE_RE = re.compile(
    r"\b(?:tool_exit_code|msaicerr_exit_code|exit_code)\s*[:=]\s*(-?\d+)\b",
    re.IGNORECASE,
)
_PRODUCT_TOKEN_RE = re.compile(
    r"\b(Ascend950DT_9582(?:\s+V120)?|Ascend950[A-Za-z0-9_]*|Ascend910_93\d{2}|Ascend910C|"
    r"Ascend910B[1-4]?|dav-3510|910_93\d{2})\b",
    re.IGNORECASE,
)
_DAVID_REGISTER_KEYS: frozenset[str] = frozenset({"sc error info", "su error info", "l1 error info"})
_STARS_REGISTER_KEYS: frozenset[str] = frozenset({"ifu error info", "ccu error info", "biu error info"})
_REGISTER_LINE_RE = re.compile(
    r"\b(?P<key>(?:sc|su|l1|ifu|ccu|biu|mte|cube|vec)\s+error\s+info|"
    r"aicore_error_code|aic_err_info|aiv_err_info|err_info|err_type)\s*[:=]\s*(?P<val>0x[0-9a-fA-F]+|\d+)\b",
    re.IGNORECASE,
)
_EXTEND_ERRCODE_RE = re.compile(
    r"The\s+extend\s+info:\s*errcode\s*:\s*\(?\s*(?P<vals>(?:0x[0-9a-fA-F]+|\d+)(?:[\s,;]+(?:0x[0-9a-fA-F]+|\d+))*)\s*\)?",
    re.IGNORECASE,
)
_RAW_ERRCODE_RE = re.compile(
    r"\b(?:aicore_error_code|errcode|error_bits|err_bits)\s*[:=]\s*(?P<val>0x[0-9a-fA-F]+|\d+)\b",
    re.IGNORECASE,
)
_OST_SECOND_PC_RE = re.compile(
    r"\b(?:ost_pc|extra_pc|second_pc|outstanding_pc)(?:\s*[:=]\s*|\[\s*)0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)

_ERROR_CODE_RE = re.compile(
    r"\b(?:(?:ErrCode|retCode|retcode|ret|error_code)\s*[:=\[]\s*(507015|507035|\d{6})|"
    r"(507015|507035))\b",
    re.IGNORECASE,
)
_SANITIZER_ERR_RE = re.compile(
    r"\b(illegal\s+(?:read|write)|out[- ]of[- ]bounds|misaligned\s+access|"
    r"(?:RAW|WAW|WAR)\s+hazard|data\s+race|memcheck\s+error|racecheck\s+error|synccheck\s+error)\b",
    re.IGNORECASE,
)
_PC_START_RE = re.compile(
    r"\b(?:pc_start|start_pc|kernel_pc_start|pc_base|base_pc)"
    r"(?:\s*[:=]\s*|\[\s*)0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)
_PC_CURRENT_RE = re.compile(r"\bpc\s+current\s+0x([0-9a-fA-F]+)\b", re.IGNORECASE)
_CURRENT_PC_RE = re.compile(
    r"\b(?:current_pc|err_pc|fault_pc|exception_pc|pc)"
    r"(?:\s*[:=]\s*|\[\s*)0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)
_OFFSET_RE = re.compile(
    r"\b(?:pc_offset|offset)(?:\s*[:=]\s*|\[\s*)0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)
_AT_PC_RE = re.compile(r"\bat\s+pc\s+(?:current\s+)?0x([0-9a-fA-F]+)\b", re.IGNORECASE)
_CORE_TYPE_RE = re.compile(
    r"\bcore_type\s*[:=\[]\s*(AIC|AIV\d*|MIX|AI_CORE|AI_VECTOR_CORE)\b",
    re.IGNORECASE,
)
_BLOCK_CORE_RE = re.compile(
    r"\bblock\s+(?:(aiv|aic)\s*\(\d+\)|\d+\s*\(\s*(aiv|aic)\s*\))",
    re.IGNORECASE,
)
_SANITIZER_BLOCK_START_RE = re.compile(r"^={6}\s+(?:ERROR|WARNING)\s*:", re.IGNORECASE)
_SANITIZER_BLOCK_END_RE = re.compile(r"^(?:={6}\s+SUMMARY\s*:|={10,}\s*$)", re.IGNORECASE)
_SANITIZER_CONT_RE = re.compile(r"^={6}\s+")
_SANITIZER_KERNEL_START_RE = re.compile(
    r"^\[mssanitizer\]\s+Start\s+\w+\s+sanitizer\s+on\s+kernel\s+(?P<kernel>\S+)",
    re.IGNORECASE,
)
_SANITIZER_KERNEL_END_RE = re.compile(
    r"^\[mssanitizer\]\s+Sanitizer\s+finished\s+on\s+kernel\s+",
    re.IGNORECASE,
)
_ENTRY_IN_KERNEL_RE = re.compile(
    r"\b(?:on|at)\s+(?:GM|UB|L1|L0A|L0B|L0C|STACK|BT|FP)\s+in\s+(?P<kernel>[A-Za-z_][A-Za-z0-9_.$:-]*)",
    re.IGNORECASE,
)
_ENTRY_KV_RE = re.compile(
    r"\b(?:kernel_name|func_name|funcName|entry_name)\s*[:=]\s*(?P<kernel>[A-Za-z_][A-Za-z0-9_.$:-]*)",
    re.IGNORECASE,
)
_ELF_AIC_NAME_RE = re.compile(r"(?:^|[._-])(?:mix_)?aic(?:[._-]|$)", re.IGNORECASE)
_ELF_AIV_NAME_RE = re.compile(r"(?:^|[._-])(?:mix_)?aiv(?:[._-]|$)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class FaultPcRecord:
    """Single fault PC extracted from an Ascend plog, stderr, or sanitizer report."""

    pc_hex: str
    offset_bytes: int | None
    error_code: str | None
    core_type: str | None
    raw_line: str
    entry_name: str | None = None
    address_kind: FaultAddressKind = "absolute_pc"
    pc_start_hex: str | None = None


@dataclass(frozen=True, slots=True)
class SymbolizedFrame:
    """One resolved source frame (innermost inlined callee first)."""

    function: str
    file: str
    line: int
    column: int


@dataclass(frozen=True, slots=True)
class SymbolizedCandidate:
    """One candidate resolution from a specific device ELF image inside a fat binary."""

    image_name: str
    core_type: str | None
    adjusted_offset_hex: str
    frames: tuple[SymbolizedFrame, ...]
    detail: str
    image_sha256: str | None = None
    text_range_hex: tuple[str, str] | None = None
    symbol_source: SymbolSourceKind = "llvm-symbolizer"


@dataclass(frozen=True, slots=True)
class SymbolizedFault:
    """Symbolization result for one device PC, preserving full address & image provenance."""

    pc_hex: str
    adjusted_offset_hex: str
    error_code: str | None
    core_type: str | None
    frames: tuple[SymbolizedFrame, ...]
    status: SymbolizeStatus
    detail: str
    ambiguous: bool = False
    candidates: tuple[SymbolizedCandidate, ...] = ()
    address_kind: FaultAddressKind | None = None
    load_base_hex: str | None = None
    text_range_hex: tuple[str, str] | None = None
    entry_name: str | None = None
    image_sha256: str | None = None
    symbol_source: SymbolSourceKind = "none"
    symbolization_incomplete: bool = False


@dataclass(frozen=True, slots=True)
class RegisterDecodeResult:
    """Versioned, product-dispatched Ascend exception register decoder output.

    Never force-binds A3 SKUs (``Ascend910_9362`` / ``Ascend910_9382``) to 910B Stars registers,
    always preserves raw register fields/bits when degraded or conflicting, and separates
    runtime error codes, tool exit codes, and version-scoped ``msaicerr`` 101-107 conclusions.
    """

    requested_product: str | None
    detected_product: str | None
    tool_version: str | None
    decoder_family: RegisterArchitecture
    dispatch_basis: RegisterDispatchBasis
    raw_error_codes: tuple[str, ...]
    raw_register_fields: tuple[tuple[str, str], ...]
    decoded_subunits: tuple[str, ...]
    unknown_bits: tuple[str, ...]
    conflict_detected: bool
    degraded: bool
    special_scenarios: tuple[str, ...]
    runtime_error_codes: tuple[str, ...]
    tool_exit_code: int | None
    conclusion_code: int | None
    conclusion_meaning: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class FaultDiagnosisReport:
    """End-to-end read-only symbolized crash diagnosis for a binary and fault log."""

    binary_path: str
    error_codes: tuple[str, ...]
    records: tuple[FaultPcRecord, ...]
    faults: tuple[SymbolizedFault, ...]
    remediation_hints: tuple[str, ...]
    status: FaultDiagnosisStatus
    binary_sha256: str | None = None
    expected_binary_sha256: str | None = None
    binary_identity_mismatch: bool = False
    symbolization_incomplete: bool = False
    log_truncated: bool = False
    read_only: bool = True
    register_decode: RegisterDecodeResult | None = None


@dataclass(frozen=True, slots=True)
class _DeviceElfLayout:
    text_vma: int
    text_file_offset: int
    text_size: int
    has_debug_line: bool
    func_symbols: tuple[tuple[int, int, int, str], ...]
    image_sha256: str
    core_type: str | None = None

    @property
    def text_range_hex(self) -> tuple[str, str]:
        return (hex(self.text_vma), hex(self.text_vma + self.text_size))


@dataclass(frozen=True, slots=True)
class _PcQuery:
    pc_val: int
    offset_override: int | None
    error_code: str | None
    core_type: str | None
    entry_name: str | None
    address_kind: FaultAddressKind
    load_base_hex: str | None


def _parse_int_address(value: int | str) -> int:
    match value:
        case bool():
            raise ValueError("address cannot be a boolean")
        case int():
            if value < 0:
                raise ValueError(f"address must be non-negative: {value}")
            return value
        case str():
            text = value.strip()
            if not text:
                raise ValueError("address string cannot be empty")
            parsed = int(text, 0)
            if parsed < 0:
                raise ValueError(f"address must be non-negative: {value}")
            return parsed
        case _:
            raise TypeError(f"unsupported address type: {type(value).__name__}")


def _normalize_core_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    core_tag = raw.strip().upper()
    if not core_tag:
        return None
    if core_tag.startswith("AIV") or core_tag == "AI_VECTOR_CORE":
        return "AIV"
    if core_tag in {"AIC", "AI_CORE"}:
        return "AIC"
    if core_tag == "MIX":
        return "MIX"
    raise ValueError(f"unsupported core_type {raw!r}; expected AIC, AIV, or MIX")


def _infer_core_type(line: str, error_code: str | None) -> str | None:
    match = _CORE_TYPE_RE.search(line)
    if match:
        core_tag = match.group(1).upper()
        if core_tag.startswith("AIV") or core_tag == "AI_VECTOR_CORE":
            return "AIV"
        if core_tag in {"AIC", "AI_CORE"}:
            return "AIC"
        if core_tag == "MIX":
            return "MIX"
    block_match = _BLOCK_CORE_RE.search(line)
    if block_match:
        core_tag = (block_match.group(1) or block_match.group(2) or "").upper()
        if core_tag in {"AIC", "AIV"}:
            return core_tag
    lowered = line.lower()
    if "mix_aic" in lowered or "mix_aiv" in lowered or "mix core" in lowered:
        return "MIX"
    if "vector core" in lowered or "aiv exception" in lowered or "aivector" in lowered or error_code == "507035":
        return "AIV"
    if "aicore" in lowered or "ai core" in lowered or error_code == "507015":
        return "AIC"
    return None


def _infer_entry_name(line: str) -> str | None:
    for pattern in (_ENTRY_IN_KERNEL_RE, _ENTRY_KV_RE):
        match = pattern.search(line)
        if match is not None:
            candidate = match.group("kernel").rstrip(":.")
            if candidate:
                return candidate
    return None


def extract_fault_pcs(log_text: str) -> tuple[FaultPcRecord, ...]:
    """Extract raw fault PCs, relative offsets, address kind, error codes and core types."""
    records: list[FaultPcRecord] = []
    active_error_code: str | None = None
    active_core_type: str | None = None
    active_pc_start: int | None = None
    active_kernel_name: str | None = None
    active_entry_name: str | None = None
    in_sanitizer_block = False
    block_emitted_pc = False

    def _reset_fault_context(*, keep_kernel: bool) -> None:
        nonlocal active_error_code, active_core_type, active_pc_start, active_entry_name, block_emitted_pc
        active_error_code = None
        active_core_type = None
        active_pc_start = None
        active_entry_name = active_kernel_name if keep_kernel else None
        block_emitted_pc = False

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            in_sanitizer_block = False
            _reset_fault_context(keep_kernel=True)
            continue

        kern_start = _SANITIZER_KERNEL_START_RE.match(line)
        if kern_start is not None:
            in_sanitizer_block = False
            active_kernel_name = kern_start.group("kernel").rstrip(":.")
            _reset_fault_context(keep_kernel=True)
            continue

        if _SANITIZER_KERNEL_END_RE.match(line) is not None:
            in_sanitizer_block = False
            active_kernel_name = None
            _reset_fault_context(keep_kernel=False)
            continue

        if _SANITIZER_BLOCK_END_RE.match(line) is not None:
            in_sanitizer_block = False
            _reset_fault_context(keep_kernel=True)
            continue

        if _SANITIZER_BLOCK_START_RE.match(line) is not None:
            in_sanitizer_block = True
            _reset_fault_context(keep_kernel=True)
        elif in_sanitizer_block and _SANITIZER_CONT_RE.match(line) is None:
            in_sanitizer_block = False
            _reset_fault_context(keep_kernel=False)

        line_error: str | None = None
        err_match = _ERROR_CODE_RE.search(line)
        if err_match:
            line_error = err_match.group(1) or err_match.group(2)
            if block_emitted_pc or (active_error_code is not None and active_error_code != line_error):
                _reset_fault_context(keep_kernel=False)
            active_error_code = line_error
        else:
            san_match = _SANITIZER_ERR_RE.search(line)
            if san_match:
                line_error = "mssanitizer:" + re.sub(r"\s+", "_", san_match.group(1).lower())
                if not in_sanitizer_block and (
                    block_emitted_pc or (active_error_code is not None and active_error_code != line_error)
                ):
                    _reset_fault_context(keep_kernel=False)
                active_error_code = line_error

        line_entry = _infer_entry_name(line)
        if line_entry is not None:
            active_entry_name = line_entry

        inferred_core = _infer_core_type(line, line_error)
        if inferred_core is not None:
            active_core_type = inferred_core

        start_match = _PC_START_RE.search(line)
        if start_match:
            active_pc_start = int(start_match.group(1), 16)

        pc_match = _PC_CURRENT_RE.search(line) or _CURRENT_PC_RE.search(line) or _AT_PC_RE.search(line)
        offset_match = _OFFSET_RE.search(line)

        if not (pc_match or offset_match):
            continue

        raw_pc: int | None = int(pc_match.group(1), 16) if pc_match else None

        offset_bytes: int | None = None
        address_kind: FaultAddressKind = "absolute_pc"
        if offset_match:
            offset_bytes = int(offset_match.group(1), 16)
            address_kind = "relative_offset"
        elif raw_pc is not None and active_pc_start is not None and raw_pc >= active_pc_start:
            offset_bytes = raw_pc - active_pc_start
            address_kind = "pc_with_base"

        if raw_pc is None and offset_bytes is not None:
            raw_pc = offset_bytes

        if raw_pc is None:
            continue

        records.append(
            FaultPcRecord(
                pc_hex=hex(raw_pc),
                offset_bytes=offset_bytes,
                error_code=line_error or active_error_code,
                core_type=inferred_core or active_core_type,
                raw_line=raw_line,
                entry_name=line_entry or active_entry_name,
                address_kind=address_kind,
                pc_start_hex=hex(active_pc_start) if active_pc_start is not None else None,
            )
        )
        ost_match = _OST_SECOND_PC_RE.search(line)
        if ost_match is not None:
            ost_pc = int(ost_match.group(1), 16)
            ost_offset: int | None = None
            ost_kind: FaultAddressKind = "absolute_pc"
            if active_pc_start is not None and ost_pc >= active_pc_start:
                ost_offset = ost_pc - active_pc_start
                ost_kind = "pc_with_base"
            if hex(ost_pc) != hex(raw_pc):
                records.append(
                    FaultPcRecord(
                        pc_hex=hex(ost_pc),
                        offset_bytes=ost_offset,
                        error_code=line_error or active_error_code,
                        core_type=inferred_core or active_core_type,
                        raw_line=raw_line,
                        entry_name=line_entry or active_entry_name,
                        address_kind=ost_kind,
                        pc_start_hex=hex(active_pc_start) if active_pc_start is not None else None,
                    )
                )
        block_emitted_pc = True

    return tuple(records)


def _classify_product_family(product_text: str | None) -> tuple[RegisterArchitecture, str | None]:
    """Map an explicit or detected Ascend product label without force-binding A3 to 910B Stars."""
    if not product_text or not product_text.strip():
        return "unrecognized", None
    cleaned = product_text.strip()
    low = cleaned.lower()
    if "910_9362" in low or low == "9362":
        return "a3_9362_unverified", "Ascend910_9362"
    if "910_9382" in low or low == "9382":
        return "a3_9382_unverified", "Ascend910_9382"
    if (
        low == "a3"
        or low.startswith(("a3-", "a3_", "ascend910c", "ascend-a3", "ascend_a3"))
        or "910c" in low
        or re.search(r"910_93\d{2}", low) is not None
    ):
        return "a3_unverified", cleaned
    if "950" in low or "3510" in low or "david" in low or "v120" in low or low == "a5":
        return "david_v120", "Ascend950DT_9582" if ("9582" in low or low == "a5") else cleaned
    if "910b" in low or ("910_93" not in low and "stars" in low):
        return "stars_910b", cleaned
    return "unrecognized", cleaned


_INT_TOKEN_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")


def _parse_int_or_none(tok: str) -> int | None:
    cleaned = tok.strip()
    if not _INT_TOKEN_RE.fullmatch(cleaned):
        return None
    return int(cleaned, 0)


def _decode_david_v120_bits(raw_tokens: Sequence[str], reg_fields: Sequence[tuple[str, str]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Clean-room David V120 subunit range decoder (decimal bit indices + explicit sc/su/l1 keys)."""
    subunits: list[str] = []
    unknown: list[str] = []
    seen_sub: set[str] = set()

    def _add_sub(name: str) -> None:
        if name not in seen_sub:
            seen_sub.add(name)
            subunits.append(name)

    key_subunit = {
        "sc error info": "SC",
        "su error info": "SU",
        "l1 error info": "L1",
        "mte error info": "MTE",
        "cube error info": "CUBE",
        "vec error info": "VEC",
    }
    for key, val in reg_fields:
        num = _parse_int_or_none(val)
        if num is None:
            unknown.append(f"{key}={val}")
            continue
        if num != 0 and key in key_subunit:
            _add_sub(key_subunit[key])

    for tok in raw_tokens:
        num_val = _parse_int_or_none(tok)
        if num_val is None:
            unknown.append(tok)
            continue
        if num_val == 0:
            continue
        if tok.lower().startswith("0x"):
            # Expand set bit positions from bitmask values.
            bit_idx = 0
            rem = num_val
            while rem > 0 and bit_idx < 512:
                if rem & 1:
                    if 0 <= bit_idx <= 63:
                        _add_sub("CUBE")
                    elif 64 <= bit_idx <= 127:
                        _add_sub("MTE")
                    elif 128 <= bit_idx <= 191:
                        _add_sub("L1")
                    elif 192 <= bit_idx <= 255:
                        _add_sub("SC")
                    elif 256 <= bit_idx <= 319:
                        _add_sub("SU")
                    elif 320 <= bit_idx <= 383:
                        _add_sub("VEC")
                    else:
                        unknown.append(f"bit:{bit_idx}")
                rem >>= 1
                bit_idx += 1
        else:
            # Decimal error index per David V120 subunit bucket.
            if 0 <= num_val <= 63:
                _add_sub("CUBE")
            elif 64 <= num_val <= 127:
                _add_sub("MTE")
            elif 128 <= num_val <= 191:
                _add_sub("L1")
            elif 192 <= num_val <= 255:
                _add_sub("SC")
            elif 256 <= num_val <= 319:
                _add_sub("SU")
            elif 320 <= num_val <= 383:
                _add_sub("VEC")
            else:
                unknown.append(f"decimal:{num_val}")
    return tuple(subunits), tuple(unknown)


def _decode_stars_910b_bits(raw_tokens: Sequence[str], reg_fields: Sequence[tuple[str, str]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Clean-room 910B Stars register subunit decoder preserving unknown upper bits."""
    subunits: list[str] = []
    unknown: list[str] = []
    seen_sub: set[str] = set()

    def _add_sub(name: str) -> None:
        if name not in seen_sub:
            seen_sub.add(name)
            subunits.append(name)

    key_subunit = {
        "ifu error info": "IFU",
        "ccu error info": "CCU",
        "biu error info": "BIU",
        "mte error info": "MTE",
        "cube error info": "CUBE",
        "vec error info": "VEC",
    }
    for key, val in reg_fields:
        num = _parse_int_or_none(val)
        if num is None:
            unknown.append(f"{key}={val}")
            continue
        if num != 0 and key in key_subunit:
            _add_sub(key_subunit[key])

    for tok in raw_tokens:
        num_val = _parse_int_or_none(tok)
        if num_val is None:
            unknown.append(tok)
            continue
        if num_val == 0:
            continue
        bit_idx = 0
        rem = num_val
        while rem > 0 and bit_idx < 128:
            if rem & 1:
                if 0 <= bit_idx <= 7:
                    _add_sub("BIU")
                elif 8 <= bit_idx <= 15:
                    _add_sub("CCU")
                elif 16 <= bit_idx <= 23:
                    _add_sub("CUBE")
                elif 24 <= bit_idx <= 31:
                    _add_sub("IFU")
                elif 32 <= bit_idx <= 47:
                    _add_sub("MTE")
                elif 48 <= bit_idx <= 63:
                    _add_sub("VEC")
                else:
                    unknown.append(f"bit:{bit_idx}")
            rem >>= 1
            bit_idx += 1
    return tuple(subunits), tuple(unknown)


def decode_exception_registers(
    log_text: str,
    *,
    product: str | None = None,
    tool_version: str | None = None,
    tool_exit_code: int | None = None,
) -> RegisterDecodeResult:
    """Versioned product + tool-version + register-field decoder with A3 != 910B Stars veto."""
    # 1. Extract runtime error codes (kept separate from tool exit codes and msaicerr 101-107 conclusions).
    runtime_codes: list[str] = []
    for m in _ERROR_CODE_RE.finditer(log_text):
        code = m.group(1) or m.group(2)
        if code and code not in runtime_codes:
            runtime_codes.append(code)

    # 2. Extract raw register fields & error code tokens.
    reg_fields: list[tuple[str, str]] = []
    seen_reg: set[tuple[str, str]] = set()
    for m in _REGISTER_LINE_RE.finditer(log_text):
        norm_key = re.sub(r"\s+", " ", m.group("key").strip().lower())
        val_tok = m.group("val").strip()
        pair = (norm_key, val_tok)
        if pair not in seen_reg:
            seen_reg.add(pair)
            reg_fields.append(pair)

    raw_err_codes: list[str] = []
    saw_zero_bare = False
    saw_nonzero_extend = False
    for m in _RAW_ERRCODE_RE.finditer(log_text):
        tok = m.group("val").strip()
        if tok not in raw_err_codes:
            raw_err_codes.append(tok)
        parsed_tok = _parse_int_or_none(tok)
        if parsed_tok == 0:
            saw_zero_bare = True
    for m in _EXTEND_ERRCODE_RE.finditer(log_text):
        for piece in re.split(r"[\s,;]+", m.group("vals").strip()):
            if not piece:
                continue
            if piece not in raw_err_codes:
                raw_err_codes.append(piece)
            parsed_piece = _parse_int_or_none(piece)
            if parsed_piece is not None and parsed_piece != 0:
                saw_nonzero_extend = True

    # 3. Extract special fault scenarios (clean-room pattern recognition).
    low_log = log_text.lower()
    scenarios: list[str] = []
    if saw_zero_bare and saw_nonzero_extend:
        scenarios.append("bare_zero_reconstructed_from_extend_info")
    if "aicore_err_occur_ost" in low_log or _OST_SECOND_PC_RE.search(log_text) is not None:
        scenarios.append("outstanding_dual_pc")
    if ("atomic" in low_log and ("overflow" in low_log or "memset" in low_log)):
        scenarios.append("atomic_overflow_missing_memset")
    if ("args before" in low_log and "args after" in low_log) or "args corrupted" in low_log:
        scenarios.append("args_corrupted_before_after")
    if "concurrent" in low_log and "atomic" in low_log:
        scenarios.append("concurrent_exec_atomic_invalid")

    # 4. Separate tool_exit_code vs version-scoped msaicerr 101-107 conclusion codes.
    effective_tool_ver = tool_version.strip() if isinstance(tool_version, str) and tool_version.strip() else None
    if effective_tool_ver is None:
        ver_m = _MSAICERR_RECOGNIZED_VER_RE.search(log_text)
        if ver_m is not None:
            effective_tool_ver = ver_m.group(0).strip()

    effective_exit = tool_exit_code
    if effective_exit is None:
        exit_m = _TOOL_EXIT_CODE_RE.search(log_text)
        if exit_m is not None:
            effective_exit = int(exit_m.group(1))

    conclusion_code: int | None = None
    conclusion_meaning: str | None = None
    conc_m = _MSAICERR_CONCLUSION_RE.search(log_text)
    if conc_m is not None:
        conclusion_code = int(conc_m.group(1))
    elif effective_exit is not None and 101 <= effective_exit <= 107 and effective_tool_ver is not None and "msaicerr" in effective_tool_ver.lower():
        conclusion_code = effective_exit

    recognized_msaicerr = bool(
        effective_tool_ver is not None and _MSAICERR_RECOGNIZED_VER_RE.search(effective_tool_ver) is not None
    )
    conclusion_unrecognized_version = False
    if conclusion_code is not None:
        if recognized_msaicerr:
            conclusion_meaning = _MSAICERR_CONCLUSIONS.get(conclusion_code)
        else:
            conclusion_unrecognized_version = True

    # 5. Product + register-signature dispatch (NEVER force-bind A3 9362/9382 to 910B Stars!).
    prod_m = _PRODUCT_TOKEN_RE.search(log_text)
    detected_prod_raw = prod_m.group(1).strip() if prod_m is not None else None
    req_family, req_norm = _classify_product_family(product)
    det_family, det_norm = _classify_product_family(detected_prod_raw)

    reg_keys = {k for k, _ in reg_fields}
    has_david_regs = bool(reg_keys & _DAVID_REGISTER_KEYS)
    has_stars_regs = bool(reg_keys & _STARS_REGISTER_KEYS)

    conflict = False
    degraded = False
    decoder_family: RegisterArchitecture = "unrecognized"
    dispatch_basis: RegisterDispatchBasis = "unrecognized"
    decoded_subunits: tuple[str, ...] = ()
    unknown_bits: tuple[str, ...] = ()
    detail = ""

    explicit_product_requested = bool(isinstance(product, str) and product.strip())

    if req_family != "unrecognized" and det_family != "unrecognized" and req_family != det_family:
        conflict = True
        degraded = True
        decoder_family = "unrecognized"
        dispatch_basis = "conflict_preserved"
        unknown_bits = tuple(raw_err_codes)
        detail = (
            f"product conflict between requested {req_norm} ({req_family}) and log {det_norm} ({det_family}); "
            "preserving raw register fields without guessing"
        )
    elif explicit_product_requested and req_family == "unrecognized":
        # Never override an explicit unrecognized --product by guessing from register signatures.
        decoder_family = "unrecognized"
        dispatch_basis = "unrecognized"
        degraded = True
        unknown_bits = tuple(raw_err_codes)
        detail = (
            f"requested product {req_norm!r} is unrecognized; "
            "preserving raw register fields without guessing"
        )
    else:
        chosen_family = req_family if req_family != "unrecognized" else det_family
        if chosen_family in ("a3_9362_unverified", "a3_9382_unverified", "a3_unverified"):
            # Hard veto: NEVER force-bind A3 SKUs (9362/9382/A3/910C) to 910B Stars register maps!
            decoder_family = chosen_family
            dispatch_basis = "a3_explicit_unverified"
            degraded = True
            unknown_bits = tuple(raw_err_codes)
            detail = (
                f"{req_norm or det_norm} ({chosen_family}) is explicitly NOT force-bound to 910B Stars registers; "
                "preserving raw register fields and error bits in degraded mode"
            )
        elif has_david_regs and has_stars_regs:
            conflict = True
            degraded = True
            decoder_family = "unrecognized"
            dispatch_basis = "conflict_preserved"
            unknown_bits = tuple(raw_err_codes)
            detail = "conflicting David V120 (sc/su/l1) and 910B Stars (ifu/ccu/biu) register keys in same log; preserving raw fields"
        elif chosen_family == "david_v120":
            if has_stars_regs:
                conflict = True
                degraded = True
                decoder_family = "david_v120"
                dispatch_basis = "conflict_preserved"
                unknown_bits = tuple(raw_err_codes)
                detail = "David V120 product conflicts with 910B Stars-only register keys (ifu/ccu/biu); preserving raw fields"
            else:
                decoder_family = "david_v120"
                dispatch_basis = "product_and_registers" if has_david_regs else "product_only"
                decoded_subunits, unknown_bits = _decode_david_v120_bits(raw_err_codes, reg_fields)
                degraded = bool(unknown_bits) or conclusion_unrecognized_version
                detail = f"decoded under Ascend 950 David V120 register layout ({dispatch_basis})"
        elif chosen_family == "stars_910b":
            if has_david_regs:
                conflict = True
                degraded = True
                decoder_family = "stars_910b"
                dispatch_basis = "conflict_preserved"
                unknown_bits = tuple(raw_err_codes)
                detail = "Ascend 910B Stars product conflicts with David V120-only register keys (sc/su/l1); preserving raw fields"
            else:
                decoder_family = "stars_910b"
                dispatch_basis = "product_and_registers" if has_stars_regs else "product_only"
                decoded_subunits, unknown_bits = _decode_stars_910b_bits(raw_err_codes, reg_fields)
                degraded = bool(unknown_bits) or conclusion_unrecognized_version
                detail = f"decoded under Ascend 910B Stars register layout ({dispatch_basis})"
        elif has_david_regs:
            decoder_family = "david_v120"
            dispatch_basis = "register_signature"
            decoded_subunits, unknown_bits = _decode_david_v120_bits(raw_err_codes, reg_fields)
            degraded = bool(unknown_bits) or conclusion_unrecognized_version
            detail = "dispatched to David V120 from sc/su/l1 register signature"
        elif has_stars_regs:
            decoder_family = "stars_910b"
            dispatch_basis = "register_signature"
            decoded_subunits, unknown_bits = _decode_stars_910b_bits(raw_err_codes, reg_fields)
            degraded = bool(unknown_bits) or conclusion_unrecognized_version
            detail = "dispatched to 910B Stars from ifu/ccu/biu register signature"
        else:
            decoder_family = "unrecognized"
            dispatch_basis = "unrecognized"
            degraded = bool(raw_err_codes or reg_fields or product or conclusion_unrecognized_version)
            unknown_bits = tuple(raw_err_codes)
            detail = "product and register layout unrecognized; preserving raw register fields without guessing"

    if conclusion_unrecognized_version:
        degraded = True
        detail = f"{detail}; conclusion code {conclusion_code} left uninterpreted outside recognized msaicerr tool_version"

    return RegisterDecodeResult(
        requested_product=product.strip() if isinstance(product, str) and product.strip() else None,
        detected_product=det_norm,
        tool_version=effective_tool_ver,
        decoder_family=decoder_family,
        dispatch_basis=dispatch_basis,
        raw_error_codes=tuple(raw_err_codes),
        raw_register_fields=tuple(reg_fields),
        decoded_subunits=decoded_subunits,
        unknown_bits=unknown_bits,
        conflict_detected=conflict,
        degraded=degraded,
        special_scenarios=tuple(scenarios),
        runtime_error_codes=tuple(runtime_codes),
        tool_exit_code=effective_exit,
        conclusion_code=conclusion_code,
        conclusion_meaning=conclusion_meaning,
        detail=detail,
    )


def _read_binary(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"binary not found: {path}")
    bounded = safe_read_bounded(path, root=path.absolute().parent, max_bytes=MAX_ELF_BYTES)
    if bounded.truncated:
        raise ValueError(f"binary exceeds maximum supported ELF size ({MAX_ELF_BYTES} bytes): {path}")
    return bounded.data


def _inspect_device_elf_bytes(data: bytes, *, image_name: str = "") -> _DeviceElfLayout:
    info = parse_elf64(data, allow_zero_device_entry=True)
    if info.machine != DEVICE_ELF_MACHINE or info.kind not in (ElfKind.DEVICE, ElfKind.RELOCATABLE):
        raise ValueError(
            f"expected Ascend device ELF (machine 0x{DEVICE_ELF_MACHINE:x}), got 0x{info.machine:x}"
        )

    text_shndx: int | None = None
    text_vma = 0
    text_file_offset = 0
    text_size = 0
    has_debug_line = False
    for sec in info.sections:
        if sec.name == ".text" and sec.kind == _SHT_PROGBITS and (sec.flags & _SHF_EXECINSTR):
            text_shndx = sec.index
            text_vma = sec.addr
            text_file_offset = sec.offset
            text_size = sec.size
        elif sec.name in {".debug_line", ".zdebug_line"} and sec.size > 0:
            has_debug_line = True

    if text_shndx is None:
        raise ValueError("device ELF contains no executable .text section")

    saw_aic = bool(image_name and _ELF_AIC_NAME_RE.search(image_name))
    saw_aiv = bool(image_name and _ELF_AIV_NAME_RE.search(image_name))
    funcs: list[tuple[int, int, int, str]] = []
    for sym in parse_elf64_symbols(data, info):
        if sym.sym_type != _STT_FUNC or sym.shndx != text_shndx or sym.size == 0:
            continue
        if sym.name.startswith(_SYNTHETIC_SYMBOL_PREFIXES):
            continue
        clean_name = sym.name[: -len("$local")] if sym.name.endswith("$local") else sym.name
        if clean_name.endswith("_mix_aic"):
            saw_aic = True
        elif clean_name.endswith("_mix_aiv"):
            saw_aiv = True
        funcs.append((sym.addr, sym.addr + sym.size, sym.bind, sym.name))

    if saw_aic and not saw_aiv:
        elf_core_type: str | None = "AIC"
    elif saw_aiv and not saw_aic:
        elf_core_type = "AIV"
    else:
        elf_core_type = None

    return _DeviceElfLayout(
        text_vma=text_vma,
        text_file_offset=text_file_offset,
        text_size=text_size,
        has_debug_line=has_debug_line,
        func_symbols=tuple(funcs),
        image_sha256=hashlib.sha256(data).hexdigest(),
        core_type=elf_core_type,
    )


def _elf_matches_entry(layout: _DeviceElfLayout, entry_name: str) -> bool:
    target = entry_name.strip()
    if not target:
        return False
    for _, _, _, sym_name in layout.func_symbols:
        clean = sym_name[: -len("$local")] if sym_name.endswith("$local") else sym_name
        base = clean
        for suffix in ("_mix_aic", "_mix_aiv"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        if target in (clean, base) or target in clean:
            return True
    return False


def _lookup_symtab_function(layout: _DeviceElfLayout, addr: int) -> str:
    matches = [entry for entry in layout.func_symbols if entry[0] <= addr < entry[1]]
    if not matches:
        return ""
    matches.sort(key=lambda item: (0 if item[2] in (_STB_GLOBAL, _STB_WEAK) else 1, item[1] - item[0], item[3]))
    name = matches[0][3]
    if name.endswith("$local"):
        name = name[: -len("$local")]
    return name


def _is_synthetic_symbol(name: str) -> bool:
    stripped = name.strip()
    return not stripped or stripped == "??" or stripped.startswith(_SYNTHETIC_SYMBOL_PREFIXES)


def _find_tool_optional(tool: str, candidate_relpaths: tuple[str, ...]) -> Path | None:
    raw = Path(tool)
    if raw.is_absolute() or len(raw.parts) > 1:
        return raw if raw.is_file() else None
    located = shutil.which(tool)
    if located is not None:
        return Path(located)

    roots: list[Path] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        value = os.environ.get(env_key, "").strip()
        if value:
            roots.append(Path(value))
    roots.append(Path("/usr/local/Ascend/cann"))
    for root in roots:
        for rel in candidate_relpaths:
            candidate = root / rel
            if candidate.is_file():
                return candidate
    return None


def _resolve_tool(tool: str, candidate_relpaths: tuple[str, ...]) -> Path:
    found = _find_tool_optional(tool, candidate_relpaths)
    if found is None:
        raise FileNotFoundError(f"required Ascend/LLVM tool not found on PATH or CANN root: {tool}")
    return found


def _objdump_env_overrides(objdump_bin: Path) -> tuple[tuple[str, str], ...]:
    """Preserve CANN site-packages on PYTHONPATH when `msobjdump` is a Python module wrapper."""
    candidates: list[Path] = []
    resolved = objdump_bin.resolve()
    for ancestor in (objdump_bin.parent.parent, objdump_bin.parent.parent.parent, resolved.parent.parent.parent):
        site_pkg = ancestor / "python" / "site-packages"
        if site_pkg.is_dir() and site_pkg not in candidates:
            candidates.append(site_pkg)
    if not candidates:
        return ()
    current = os.environ.get("PYTHONPATH", "")
    existing = [item for item in current.split(os.pathsep) if item]
    additions = [str(path) for path in candidates if str(path) not in existing]
    if not additions:
        return ()
    merged = os.pathsep.join((*existing, *additions))
    return (("PYTHONPATH", merged),)


def _extract_embedded_device_elfs(
    fat_binary: Path,
    out_dir: Path,
    *,
    objdump: str,
    deadline: Deadline,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    objdump_bin = _resolve_tool(objdump, ("tools/msobjdump/msobjdump", "bin/msobjdump"))
    argv = (str(objdump_bin), "--extract-elf", str(fat_binary.absolute()), "-o", str(out_dir))
    completed = run_owned(
        ProcessSpec(
            argv,
            deadline,
            cwd=out_dir,
            env_overrides=_objdump_env_overrides(objdump_bin),
            max_capture_bytes=16 * 1024 * 1024,
        )
    )
    if completed.timed_out:
        raise TimeoutError(f"{objdump_bin.name} timed out while extracting device ELFs from {fat_binary}")
    if completed.outcome is not OutcomeState.SUCCEEDED or completed.exit_code != 0:
        err_msg = completed.stderr[-2048:].decode("utf-8", errors="replace").strip()
        out_msg = completed.stdout[-2048:].decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"{objdump_bin.name} failed (rc={completed.exit_code}) extracting {fat_binary}: {err_msg or out_msg}"
        )

    extracted: list[Path] = []
    skipped_errors: list[str] = []
    for candidate in sorted(out_dir.iterdir(), key=lambda p: p.name):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        try:
            data = _read_binary(candidate)
            if classify_elf64_target(data) == "device":
                extracted.append(candidate)
            else:
                skipped_errors.append(f"{candidate.name}: non-device ELF")
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            skipped_errors.append(f"{candidate.name}: error={exc}")
    return tuple(extracted), tuple(skipped_errors)


def _select_candidate_elf_indices(
    elf_infos: Sequence[tuple[Path, _DeviceElfLayout]],
    *,
    core_type: str | None,
    entry_name: str | None,
) -> list[int]:
    eligible = list(range(len(elf_infos)))
    if entry_name:
        entry_matches = [idx for idx in eligible if _elf_matches_entry(elf_infos[idx][1], entry_name)]
        if entry_matches:
            eligible = entry_matches
    if core_type in {"AIC", "AIV"}:
        core_matches = [idx for idx in eligible if elf_infos[idx][1].core_type == core_type]
        if core_matches:
            eligible = core_matches
        else:
            non_opposite = [idx for idx in eligible if elf_infos[idx][1].core_type in (None, core_type)]
            if non_opposite:
                eligible = non_opposite
    return eligible


def find_text_base_offset(
    elf_path: Path,
    *,
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
    core_type: str | None = None,
    entry_name: str | None = None,
) -> int:
    """Return the device ELF `.text` virtual base address (`sh_addr`), extracting from fat binaries if needed."""
    norm_core = _normalize_core_type(core_type)
    path = Path(elf_path)
    data = _read_binary(path)
    kind = classify_elf64_target(data)
    if kind == "device":
        return _inspect_device_elf_bytes(data, image_name=path.name).text_vma

    deadline = Deadline.from_timeout(timeout_s)
    with tempfile.TemporaryDirectory(prefix="mindie-elf-base-") as tmp:
        extracted, skipped_errors = _extract_embedded_device_elfs(path, Path(tmp), objdump=objdump, deadline=deadline)
        if not extracted:
            suffix = f" (skipped: {'; '.join(skipped_errors)})" if skipped_errors else ""
            raise ValueError(
                f"no Ascend device ELF (machine 0x{DEVICE_ELF_MACHINE:x}) found inside {path}{suffix}"
            )
        elf_infos = [
            (device_elf, _inspect_device_elf_bytes(_read_binary(device_elf), image_name=device_elf.name))
            for device_elf in extracted
        ]
        chosen = _select_candidate_elf_indices(elf_infos, core_type=norm_core, entry_name=entry_name)
        return elf_infos[chosen[0]][1].text_vma


def parse_llvm_symbolizer_json(output: str) -> tuple[tuple[str, tuple[SymbolizedFrame, ...]], ...]:
    """Parse `llvm-symbolizer --inlining --demangle --output-style=JSON` output (array or NDJSON)."""
    text = output.strip()
    if not text:
        return ()

    entries: list[object]
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("expected JSON list from llvm-symbolizer")
        entries = parsed
    else:
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]

    results: list[tuple[str, tuple[SymbolizedFrame, ...]]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            raise ValueError("expected JSON object entry from llvm-symbolizer")
        if "Error" in item:
            err_obj = item["Error"]
            err_msg = err_obj.get("Message", str(err_obj)) if isinstance(err_obj, Mapping) else str(err_obj)
            raise RuntimeError(f"llvm-symbolizer reported error: {err_msg}")
        addr = str(item.get("Address", ""))
        raw_symbols = item.get("Symbol", ())
        if not isinstance(raw_symbols, list):
            raise ValueError("expected Symbol list in llvm-symbolizer JSON output")
        frames: list[SymbolizedFrame] = []
        for sym in raw_symbols:
            if not isinstance(sym, Mapping):
                raise ValueError("expected Symbol object in llvm-symbolizer JSON output")
            frames.append(
                SymbolizedFrame(
                    function=str(sym.get("FunctionName", "")),
                    file=str(sym.get("FileName", "")),
                    line=int(sym.get("Line", 0)),
                    column=int(sym.get("Column", 0)),
                )
            )
        results.append((addr, tuple(frames)))
    return tuple(results)


def _compute_lookup_address(
    pc_val: int,
    *,
    pc_start: int | None,
    offset_override: int | None,
    layout: _DeviceElfLayout,
) -> tuple[int | None, str]:
    if offset_override is not None:
        if offset_override < 0:
            return None, f"negative offset {offset_override}"
        lookup = layout.text_vma + offset_override
    elif pc_start is not None:
        if pc_val < pc_start:
            return None, f"pc {hex(pc_val)} is below pc_start {hex(pc_start)}"
        lookup = layout.text_vma + (pc_val - pc_start)
    elif layout.text_vma == 0 or layout.text_vma <= pc_val < layout.text_vma + layout.text_size:
        lookup = pc_val
    elif 0 <= pc_val < layout.text_size:
        lookup = layout.text_vma + pc_val
    else:
        return None, (
            f"address {hex(pc_val)} outside .text [{hex(layout.text_vma)}, "
            f"{hex(layout.text_vma + layout.text_size)})"
        )

    if not (layout.text_vma <= lookup < layout.text_vma + layout.text_size):
        return None, (
            f"adjusted address {hex(lookup)} outside .text [{hex(layout.text_vma)}, "
            f"{hex(layout.text_vma + layout.text_size)})"
        )
    return lookup, ""


def _symbolize_against_device_elf(
    elf_path: Path,
    layout: _DeviceElfLayout,
    queries: Sequence[_PcQuery],
    *,
    pc_start: int | None,
    symbolizer_bin: Path | None,
    deadline: Deadline,
) -> tuple[SymbolizedFault, ...]:
    outcomes: list[SymbolizedFault | None] = [None] * len(queries)
    pending_indices: list[int] = []
    pending_addrs: list[int] = []
    text_range = layout.text_range_hex

    for idx, q in enumerate(queries):
        eff_base = q.load_base_hex or (hex(pc_start) if pc_start is not None else None)
        lookup, range_err = _compute_lookup_address(
            q.pc_val,
            pc_start=pc_start,
            offset_override=q.offset_override,
            layout=layout,
        )
        if lookup is None:
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(q.pc_val),
                adjusted_offset_hex=hex(q.offset_override) if q.offset_override is not None else hex(q.pc_val),
                error_code=q.error_code,
                core_type=q.core_type,
                frames=(),
                status="out_of_text_range",
                detail=range_err,
                address_kind=q.address_kind,
                load_base_hex=eff_base,
                text_range_hex=text_range,
                entry_name=q.entry_name,
                image_sha256=layout.image_sha256,
                symbol_source="none",
                symbolization_incomplete=True,
            )
            continue

        if not layout.has_debug_line:
            sym_name = _lookup_symtab_function(layout, lookup)
            hint_fn = f" (nearest ELF function symbol: {sym_name})" if sym_name else ""
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(q.pc_val),
                adjusted_offset_hex=hex(lookup),
                error_code=q.error_code,
                core_type=q.core_type,
                frames=(),
                status="no_debug_lineinfo",
                detail=f"device ELF lacks .debug_line section; recompile with -lineinfo or -g{hint_fn}",
                address_kind=q.address_kind,
                load_base_hex=eff_base,
                text_range_hex=text_range,
                entry_name=q.entry_name,
                image_sha256=layout.image_sha256,
                symbol_source="elf_symtab" if sym_name else "none",
                symbolization_incomplete=True,
            )
            continue

        if symbolizer_bin is None:
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(q.pc_val),
                adjusted_offset_hex=hex(lookup),
                error_code=q.error_code,
                core_type=q.core_type,
                frames=(),
                status="symbolizer_error",
                detail="llvm-symbolizer binary not found",
                address_kind=q.address_kind,
                load_base_hex=eff_base,
                text_range_hex=text_range,
                entry_name=q.entry_name,
                image_sha256=layout.image_sha256,
                symbol_source="none",
                symbolization_incomplete=True,
            )
            continue

        pending_indices.append(idx)
        pending_addrs.append(lookup)

    if pending_indices and symbolizer_bin is not None:
        argv = (
            str(symbolizer_bin),
            "--inlining",
            "--demangle",
            "--output-style=JSON",
            "-e",
            str(elf_path.absolute()),
            *(hex(addr) for addr in pending_addrs),
        )
        completed = run_owned(ProcessSpec(argv, deadline, cwd=elf_path.parent, max_capture_bytes=32 * 1024 * 1024))
        if completed.timed_out:
            raise TimeoutError(f"{symbolizer_bin.name} timed out symbolizing {elf_path}")
        if (
            completed.outcome is not OutcomeState.SUCCEEDED
            or completed.exit_code != 0
            or completed.stdout_truncated
            or completed.output_errors
        ):
            err_detail = completed.stderr[-2048:].decode("utf-8", errors="replace").strip()
            for idx, addr in zip(pending_indices, pending_addrs, strict=True):
                q = queries[idx]
                eff_base = q.load_base_hex or (hex(pc_start) if pc_start is not None else None)
                outcomes[idx] = SymbolizedFault(
                    pc_hex=hex(q.pc_val),
                    adjusted_offset_hex=hex(addr),
                    error_code=q.error_code,
                    core_type=q.core_type,
                    frames=(),
                    status="symbolizer_error",
                    detail=f"llvm-symbolizer failed (rc={completed.exit_code}): {err_detail}",
                    address_kind=q.address_kind,
                    load_base_hex=eff_base,
                    text_range_hex=text_range,
                    entry_name=q.entry_name,
                    image_sha256=layout.image_sha256,
                    symbol_source="none",
                    symbolization_incomplete=True,
                )
        else:
            try:
                parsed_rows = parse_llvm_symbolizer_json(completed.stdout.decode("utf-8", errors="replace"))
                if len(parsed_rows) != len(pending_indices):
                    raise ValueError(
                        f"llvm-symbolizer returned {len(parsed_rows)} entries for {len(pending_indices)} addresses"
                    )
            except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
                for idx, addr in zip(pending_indices, pending_addrs, strict=True):
                    q = queries[idx]
                    eff_base = q.load_base_hex or (hex(pc_start) if pc_start is not None else None)
                    outcomes[idx] = SymbolizedFault(
                        pc_hex=hex(q.pc_val),
                        adjusted_offset_hex=hex(addr),
                        error_code=q.error_code,
                        core_type=q.core_type,
                        frames=(),
                        status="symbolizer_error",
                        detail=f"failed to parse llvm-symbolizer output: {exc}",
                        address_kind=q.address_kind,
                        load_base_hex=eff_base,
                        text_range_hex=text_range,
                        entry_name=q.entry_name,
                        image_sha256=layout.image_sha256,
                        symbol_source="none",
                        symbolization_incomplete=True,
                    )
            else:
                for idx, addr, (_, raw_frames) in zip(pending_indices, pending_addrs, parsed_rows, strict=True):
                    q = queries[idx]
                    eff_base = q.load_base_hex or (hex(pc_start) if pc_start is not None else None)
                    fallback_fn = _lookup_symtab_function(layout, addr)
                    valid_frames: list[SymbolizedFrame] = []
                    for frame_idx, frame in enumerate(raw_frames):
                        if not frame.file or frame.line <= 0:
                            continue
                        func_name = frame.function
                        if _is_synthetic_symbol(func_name) and (frame_idx == len(raw_frames) - 1 or len(raw_frames) == 1):
                            func_name = fallback_fn or func_name
                        elif _is_synthetic_symbol(func_name) and fallback_fn:
                            func_name = fallback_fn
                        valid_frames.append(
                            SymbolizedFrame(
                                function=func_name,
                                file=frame.file,
                                line=frame.line,
                                column=frame.column,
                            )
                        )

                    if valid_frames:
                        top = valid_frames[0]
                        detail = f"{top.file}:{top.line}:{top.column}"
                        candidate = SymbolizedCandidate(
                            image_name=elf_path.name,
                            core_type=layout.core_type,
                            adjusted_offset_hex=hex(addr),
                            frames=tuple(valid_frames),
                            detail=detail,
                            image_sha256=layout.image_sha256,
                            text_range_hex=text_range,
                            symbol_source="llvm-symbolizer",
                        )
                        outcomes[idx] = SymbolizedFault(
                            pc_hex=hex(q.pc_val),
                            adjusted_offset_hex=hex(addr),
                            error_code=q.error_code,
                            core_type=q.core_type,
                            frames=tuple(valid_frames),
                            status="resolved",
                            detail=detail,
                            ambiguous=False,
                            candidates=(candidate,),
                            address_kind=q.address_kind,
                            load_base_hex=eff_base,
                            text_range_hex=text_range,
                            entry_name=q.entry_name,
                            image_sha256=layout.image_sha256,
                            symbol_source="llvm-symbolizer",
                            symbolization_incomplete=False,
                        )
                    else:
                        outcomes[idx] = SymbolizedFault(
                            pc_hex=hex(q.pc_val),
                            adjusted_offset_hex=hex(addr),
                            error_code=q.error_code,
                            core_type=q.core_type,
                            frames=(),
                            status="no_debug_lineinfo",
                            detail="llvm-symbolizer returned no file:line debug mapping for address",
                            address_kind=q.address_kind,
                            load_base_hex=eff_base,
                            text_range_hex=text_range,
                            entry_name=q.entry_name,
                            image_sha256=layout.image_sha256,
                            symbol_source="elf_symtab" if fallback_fn else "none",
                            symbolization_incomplete=True,
                        )

    return tuple(item for item in outcomes if item is not None)


def _symbolize_queries(
    binary_path: Path,
    queries: Sequence[_PcQuery],
    *,
    pc_start: int | None,
    symbolizer: str,
    objdump: str,
    timeout_s: float,
    binary_data: bytes | None = None,
) -> tuple[SymbolizedFault, ...]:
    if not queries:
        return ()
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")

    path = Path(binary_path)
    deadline = Deadline.from_timeout(timeout_s)
    data = binary_data if binary_data is not None else _read_binary(path)
    binary_sha = hashlib.sha256(data).hexdigest()
    kind = classify_elf64_target(data)

    symbolizer_bin = _find_tool_optional(
        symbolizer,
        ("bin/llvm-symbolizer", "tools/bisheng_compiler/bin/llvm-symbolizer"),
    )

    if kind == "device":
        layout = _inspect_device_elf_bytes(data, image_name=path.name)
        return _symbolize_against_device_elf(
            path,
            layout,
            queries,
            pc_start=pc_start,
            symbolizer_bin=symbolizer_bin,
            deadline=deadline,
        )

    with tempfile.TemporaryDirectory(prefix="mindie-sym-elf-") as tmp:
        try:
            extracted, skipped_errors = _extract_embedded_device_elfs(
                path, Path(tmp), objdump=objdump, deadline=deadline
            )
        except TimeoutError:
            raise
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            return tuple(
                SymbolizedFault(
                    pc_hex=hex(q.pc_val),
                    adjusted_offset_hex=hex(q.offset_override) if q.offset_override is not None else hex(q.pc_val),
                    error_code=q.error_code,
                    core_type=q.core_type,
                    frames=(),
                    status="symbolizer_error",
                    detail=f"failed to extract device ELF via {objdump}: {exc}",
                    address_kind=q.address_kind,
                    load_base_hex=q.load_base_hex or (hex(pc_start) if pc_start is not None else None),
                    entry_name=q.entry_name,
                    image_sha256=binary_sha,
                    symbol_source="none",
                    symbolization_incomplete=True,
                )
                for q in queries
            )

        if not extracted:
            suffix = f" (skipped: {'; '.join(skipped_errors)})" if skipped_errors else ""
            return tuple(
                SymbolizedFault(
                    pc_hex=hex(q.pc_val),
                    adjusted_offset_hex=hex(q.offset_override) if q.offset_override is not None else hex(q.pc_val),
                    error_code=q.error_code,
                    core_type=q.core_type,
                    frames=(),
                    status="no_device_elf",
                    detail=f"no embedded Ascend device ELF (machine 0x{DEVICE_ELF_MACHINE:x}) found in {path}{suffix}",
                    address_kind=q.address_kind,
                    load_base_hex=q.load_base_hex or (hex(pc_start) if pc_start is not None else None),
                    entry_name=q.entry_name,
                    image_sha256=binary_sha,
                    symbol_source="none",
                    symbolization_incomplete=True,
                )
                for q in queries
            )

        elf_infos = [
            (device_elf, _inspect_device_elf_bytes(_read_binary(device_elf), image_name=device_elf.name))
            for device_elf in extracted
        ]
        query_indices_by_elf: list[list[int]] = [[] for _ in elf_infos]
        for q_idx, q in enumerate(queries):
            for elf_idx in _select_candidate_elf_indices(elf_infos, core_type=q.core_type, entry_name=q.entry_name):
                query_indices_by_elf[elf_idx].append(q_idx)

        resolved_candidates_by_query: list[list[SymbolizedCandidate]] = [[] for _ in queries]
        best_non_resolved: list[SymbolizedFault | None] = [None] * len(queries)
        priority = {
            "resolved": 0,
            "ambiguous": 1,
            "no_debug_lineinfo": 2,
            "symbolizer_error": 3,
            "out_of_text_range": 4,
            "no_device_elf": 5,
            "binary_mismatch": 6,
        }

        for elf_idx, (device_elf, layout) in enumerate(elf_infos):
            q_indices = query_indices_by_elf[elf_idx]
            if not q_indices:
                continue
            sub_queries = [queries[q_idx] for q_idx in q_indices]
            candidate_results = _symbolize_against_device_elf(
                device_elf,
                layout,
                sub_queries,
                pc_start=pc_start,
                symbolizer_bin=symbolizer_bin,
                deadline=deadline,
            )
            for q_idx, result in zip(q_indices, candidate_results, strict=True):
                if result.status == "resolved":
                    resolved_candidates_by_query[q_idx].extend(result.candidates)
                else:
                    current = best_non_resolved[q_idx]
                    if current is None or priority[result.status] < priority[current.status]:
                        best_non_resolved[q_idx] = result

        final_results: list[SymbolizedFault] = []
        for q_idx, q in enumerate(queries):
            eff_base = q.load_base_hex or (hex(pc_start) if pc_start is not None else None)
            cands = resolved_candidates_by_query[q_idx]
            if cands:
                unique_frame_sets = list(dict.fromkeys(cand.frames for cand in cands))
                if len(unique_frame_sets) == 1:
                    winner = cands[0]
                    final_results.append(
                        SymbolizedFault(
                            pc_hex=hex(q.pc_val),
                            adjusted_offset_hex=winner.adjusted_offset_hex,
                            error_code=q.error_code,
                            core_type=q.core_type,
                            frames=winner.frames,
                            status="resolved",
                            detail=winner.detail,
                            ambiguous=False,
                            candidates=tuple(cands),
                            address_kind=q.address_kind,
                            load_base_hex=eff_base,
                            text_range_hex=winner.text_range_hex,
                            entry_name=q.entry_name,
                            image_sha256=winner.image_sha256,
                            symbol_source=winner.symbol_source,
                            symbolization_incomplete=False,
                        )
                    )
                else:
                    cand_summary = "; ".join(
                        f"{cand.image_name} -> {cand.detail}"
                        + (f" ({cand.frames[0].function})" if cand.frames and cand.frames[0].function else "")
                        for cand in cands
                    )
                    final_results.append(
                        SymbolizedFault(
                            pc_hex=hex(q.pc_val),
                            adjusted_offset_hex=cands[0].adjusted_offset_hex,
                            error_code=q.error_code,
                            core_type=q.core_type,
                            frames=(),
                            status="ambiguous",
                            detail=f"ambiguous PC across {len(cands)} device ELFs: {cand_summary}",
                            ambiguous=True,
                            candidates=tuple(cands),
                            address_kind=q.address_kind,
                            load_base_hex=eff_base,
                            text_range_hex=cands[0].text_range_hex,
                            entry_name=q.entry_name,
                            image_sha256=binary_sha,
                            symbol_source="llvm-symbolizer",
                            symbolization_incomplete=True,
                        )
                    )
            else:
                fallback = best_non_resolved[q_idx]
                if fallback is not None:
                    final_results.append(fallback)
                else:
                    final_results.append(
                        SymbolizedFault(
                            pc_hex=hex(q.pc_val),
                            adjusted_offset_hex=hex(q.offset_override) if q.offset_override is not None else hex(q.pc_val),
                            error_code=q.error_code,
                            core_type=q.core_type,
                            frames=(),
                            status="no_device_elf",
                            detail=f"no matching device ELF found in {path}",
                            address_kind=q.address_kind,
                            load_base_hex=eff_base,
                            entry_name=q.entry_name,
                            image_sha256=binary_sha,
                            symbol_source="none",
                            symbolization_incomplete=True,
                        )
                    )
        return tuple(final_results)


def symbolize_pcs(
    binary_path: Path,
    pcs: Sequence[int | str],
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
    symbolizer: str = "llvm-symbolizer",
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
) -> tuple[SymbolizedFault, ...]:
    """Symbolize device PCs against a Direct-ELF device image or fat `.so`/`.o` binary."""
    if pc_start is not None and (isinstance(pc_start, bool) or not isinstance(pc_start, int) or pc_start < 0):
        raise ValueError("pc_start must be a non-negative integer")
    norm_core = _normalize_core_type(core_type)
    norm_entry = entry_name.strip() if isinstance(entry_name, str) and entry_name.strip() else None
    kind: FaultAddressKind = "pc_with_base" if pc_start is not None else "absolute_pc"
    base_hex = hex(pc_start) if pc_start is not None else None
    queries = tuple(
        _PcQuery(_parse_int_address(pc), None, None, norm_core, norm_entry, kind, base_hex)
        for pc in pcs
    )
    return _symbolize_queries(
        binary_path,
        queries,
        pc_start=pc_start,
        symbolizer=symbolizer,
        objdump=objdump,
        timeout_s=timeout_s,
    )


def _build_fault_remediation_hints(
    error_codes: tuple[str, ...],
    faults: tuple[SymbolizedFault, ...],
    log_text: str,
    *,
    binary_identity_mismatch: bool = False,
) -> tuple[str, ...]:
    hints: list[str] = []
    seen: set[str] = set()

    def add(message: str) -> None:
        if message not in seen:
            seen.add(message)
            hints.append(message)

    if binary_identity_mismatch:
        add(
            "Binary SHA-256 differs from expected_binary_sha256; do not trust source lines from a rebuilt binary. "
            "Supply the exact loaded device ELF or fat .so matching the failing run."
        )

    if not faults:
        add(
            "No device PC addresses (current_pc / pc=0x... / offset=0x...) were found in the log; "
            "enable Ascend runtime exception dump or inspect plog around 507015/507035 for pc_start and current_pc."
        )

    statuses = {fault.status for fault in faults}
    if "no_debug_lineinfo" in statuses:
        add(
            "Recompile the device kernel with `bisheng ... -O2 -lineinfo` (or `-g`) to emit `.debug_line` "
            "so fault PCs resolve to exact `.asc:line:col` source locations."
        )
    if "out_of_text_range" in statuses:
        add(
            "Verify `pc_start` subtraction and confirm `binary_path` matches the exact loaded device ELF SHA-256 "
            "(the fault offset falls outside `.text`)."
        )
    if "no_device_elf" in statuses:
        add("Inspect the binary with `msobjdump --list-elf` to verify it embeds a `dav-3510` / `0x1029` device ELF.")
    if "ambiguous" in statuses or any(fault.ambiguous for fault in faults):
        add(
            "Multiple embedded device ELFs in the fat binary resolved the same PC offset; "
            "provide core_type (AIC/AIV) or entry_name to disambiguate candidate source lines."
        )

    codes_set = set(error_codes)
    core_types = {fault.core_type for fault in faults if fault.core_type}
    if "507015" in codes_set or "AIC" in core_types:
        add(
            "507015 (AICore exception): inspect the resolved `.asc:line:col` for out-of-bounds GM/L1/L0 DMA, "
            "misaligned 32B/512B addresses, invalid Cube/Fixpipe descriptors, or missing PipeBarrier/SetFlag sync."
        )
    if "507035" in codes_set or "AIV" in core_types:
        add(
            "507035 (AIV vector core exception): inspect the resolved `.asc:line:col` for UB out-of-bounds access, "
            "non-32B-aligned vector pointers, invalid mask/repeat counts, or missing MTE2->V / V->MTE3 sync."
        )
    if any(code.startswith("mssanitizer:") for code in codes_set) or "mssanitizer" in log_text.lower():
        add(
            "mssanitizer fault: audit 64-bit pointer offset arithmetic (`int64_t` slot strides), tile tail bounds, "
            "and double-buffer ping-pong synchronization at the resolved inline call stack."
        )
    elif "507015" in codes_set or "507035" in codes_set:
        add(
            "Re-run the failing shape under `mindie dbg sanitize --backend mssanitizer --tool memcheck` and "
            "`--tool synccheck` using a `-g --cce-enable-sanitizer` build to catch the exact illegal byte address."
        )

    return tuple(hints)


def diagnose_fault_log(
    binary_path: Path,
    log_text: str,
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
    expected_binary_sha256: str | None = None,
    product: str | None = None,
    tool_version: str | None = None,
    tool_exit_code: int | None = None,
    symbolizer: str = "llvm-symbolizer",
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
    log_truncated: bool = False,
) -> FaultDiagnosisReport:
    """Extract PCs from a crash log, symbolize against `binary_path`, and attach versioned register decode."""
    if expected_binary_sha256 is not None:
        require_sha256(expected_binary_sha256)
    norm_core = _normalize_core_type(core_type)
    norm_entry = entry_name.strip() if isinstance(entry_name, str) and entry_name.strip() else None
    register_decode = decode_exception_registers(
        log_text,
        product=product,
        tool_version=tool_version,
        tool_exit_code=tool_exit_code,
    )
    records = extract_fault_pcs(log_text)
    codes_seen: list[str] = []
    for match in _ERROR_CODE_RE.finditer(log_text):
        code = match.group(1) or match.group(2)
        if code and code not in codes_seen:
            codes_seen.append(code)
    for rec in records:
        if rec.error_code and rec.error_code not in codes_seen:
            codes_seen.append(rec.error_code)
    error_codes = tuple(codes_seen)

    path = Path(binary_path)
    binary_data: bytes | None = None
    binary_sha256: str | None = None
    if path.is_file():
        binary_data = _read_binary(path)
        binary_sha256 = hashlib.sha256(binary_data).hexdigest()
    elif records or expected_binary_sha256 is not None:
        raise FileNotFoundError(f"binary not found: {path}")

    if expected_binary_sha256 is not None and binary_sha256 != expected_binary_sha256:
        mismatch_faults = tuple(
            SymbolizedFault(
                pc_hex=rec.pc_hex,
                adjusted_offset_hex=hex(rec.offset_bytes) if rec.offset_bytes is not None else rec.pc_hex,
                error_code=rec.error_code,
                core_type=rec.core_type or norm_core,
                frames=(),
                status="binary_mismatch",
                detail=(
                    f"binary SHA-256 ({binary_sha256}) differs from expected_binary_sha256 "
                    f"({expected_binary_sha256}); refusing pseudo-exact symbolization"
                ),
                address_kind=rec.address_kind,
                load_base_hex=rec.pc_start_hex or (hex(pc_start) if pc_start is not None else None),
                entry_name=rec.entry_name or norm_entry,
                image_sha256=binary_sha256,
                symbol_source="none",
                symbolization_incomplete=True,
            )
            for rec in records
        )
        return FaultDiagnosisReport(
            binary_path=str(binary_path),
            error_codes=error_codes,
            records=records,
            faults=mismatch_faults,
            remediation_hints=_build_fault_remediation_hints(
                error_codes,
                mismatch_faults,
                log_text,
                binary_identity_mismatch=True,
            ),
            status="unresolved",
            binary_sha256=binary_sha256,
            expected_binary_sha256=expected_binary_sha256,
            binary_identity_mismatch=True,
            symbolization_incomplete=True,
            log_truncated=log_truncated,
            read_only=True,
            register_decode=register_decode,
        )

    if not records:
        return FaultDiagnosisReport(
            binary_path=str(binary_path),
            error_codes=error_codes,
            records=(),
            faults=(),
            remediation_hints=_build_fault_remediation_hints(error_codes, (), log_text),
            status="no_fault_pcs",
            binary_sha256=binary_sha256,
            expected_binary_sha256=expected_binary_sha256,
            binary_identity_mismatch=False,
            symbolization_incomplete=bool(error_codes or log_truncated),
            log_truncated=log_truncated,
            read_only=True,
            register_decode=register_decode,
        )

    queries = tuple(
        _PcQuery(
            pc_val=_parse_int_address(rec.pc_hex),
            offset_override=rec.offset_bytes,
            error_code=rec.error_code,
            core_type=rec.core_type or norm_core,
            entry_name=rec.entry_name or norm_entry,
            address_kind=rec.address_kind,
            load_base_hex=rec.pc_start_hex or (hex(pc_start) if pc_start is not None else None),
        )
        for rec in records
    )
    faults = _symbolize_queries(
        binary_path,
        queries,
        pc_start=pc_start,
        symbolizer=symbolizer,
        objdump=objdump,
        timeout_s=timeout_s,
        binary_data=binary_data,
    )
    resolved_count = sum(1 for fault in faults if fault.status == "resolved")
    if resolved_count == len(faults):
        status: FaultDiagnosisStatus = "resolved"
    elif resolved_count > 0:
        status = "partial"
    else:
        status = "unresolved"

    incomplete = log_truncated or any(f.symbolization_incomplete for f in faults)
    return FaultDiagnosisReport(
        binary_path=str(binary_path),
        error_codes=error_codes,
        records=records,
        faults=faults,
        remediation_hints=_build_fault_remediation_hints(error_codes, faults, log_text),
        status=status,
        binary_sha256=binary_sha256,
        expected_binary_sha256=expected_binary_sha256,
        binary_identity_mismatch=False,
        symbolization_incomplete=incomplete,
        log_truncated=log_truncated,
        read_only=True,
        register_decode=register_decode,
    )


def diagnose_fault_log_file(
    binary_path: Path,
    fault_log_path: Path,
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
    expected_binary_sha256: str | None = None,
    product: str | None = None,
    tool_version: str | None = None,
    tool_exit_code: int | None = None,
    symbolizer: str = "llvm-symbolizer",
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
    max_log_bytes: int = 16 << 20,
) -> FaultDiagnosisReport:
    """Read a bounded fault log file strictly read-only and symbolize fault PCs against `binary_path`."""
    log_file = Path(fault_log_path)
    if not log_file.is_file():
        raise FileNotFoundError(f"fault log not found: {log_file}")
    bounded = safe_read_bounded(log_file, root=log_file.absolute().parent, max_bytes=max_log_bytes)
    text = bounded.data.decode("utf-8", errors="replace")
    return diagnose_fault_log(
        binary_path,
        text,
        pc_start=pc_start,
        core_type=core_type,
        entry_name=entry_name,
        expected_binary_sha256=expected_binary_sha256,
        product=product,
        tool_version=tool_version,
        tool_exit_code=tool_exit_code,
        symbolizer=symbolizer,
        objdump=objdump,
        timeout_s=timeout_s,
        log_truncated=bounded.truncated,
    )


def symbolize_device_fault(
    binary_path: Path,
    log_text: str,
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
    expected_binary_sha256: str | None = None,
    product: str | None = None,
    tool_version: str | None = None,
    tool_exit_code: int | None = None,
    symbolizer: str = "llvm-symbolizer",
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
) -> FaultDiagnosisReport:
    """Alias for `diagnose_fault_log` mapping device fault logs directly to `.asc:line:col`."""
    return diagnose_fault_log(
        binary_path,
        log_text,
        pc_start=pc_start,
        core_type=core_type,
        entry_name=entry_name,
        expected_binary_sha256=expected_binary_sha256,
        product=product,
        tool_version=tool_version,
        tool_exit_code=tool_exit_code,
        symbolizer=symbolizer,
        objdump=objdump,
        timeout_s=timeout_s,
    )


@dataclass(frozen=True, slots=True)
class PcSourceMapper:
    """Reusable white-box symbolizer mapping Ascend device fault PCs to `.asc:line:col`."""

    symbolizer: str = "llvm-symbolizer"
    objdump: str = "msobjdump"
    timeout_s: float = 15.0

    def extract_fault_pcs(self, log_text: str) -> tuple[FaultPcRecord, ...]:
        return extract_fault_pcs(log_text)

    def find_text_base_offset(
        self,
        elf_path: Path,
        *,
        core_type: str | None = None,
        entry_name: str | None = None,
    ) -> int:
        return find_text_base_offset(
            elf_path,
            objdump=self.objdump,
            timeout_s=self.timeout_s,
            core_type=core_type,
            entry_name=entry_name,
        )

    def symbolize_pcs(
        self,
        binary_path: Path,
        pcs: Sequence[int | str],
        *,
        pc_start: int | None = None,
        core_type: str | None = None,
        entry_name: str | None = None,
    ) -> tuple[SymbolizedFault, ...]:
        return symbolize_pcs(
            binary_path,
            pcs,
            pc_start=pc_start,
            core_type=core_type,
            entry_name=entry_name,
            symbolizer=self.symbolizer,
            objdump=self.objdump,
            timeout_s=self.timeout_s,
        )

    def diagnose_fault_log(
        self,
        binary_path: Path,
        log_text: str,
        *,
        pc_start: int | None = None,
        core_type: str | None = None,
        entry_name: str | None = None,
        expected_binary_sha256: str | None = None,
        product: str | None = None,
        tool_version: str | None = None,
        tool_exit_code: int | None = None,
    ) -> FaultDiagnosisReport:
        return diagnose_fault_log(
            binary_path,
            log_text,
            pc_start=pc_start,
            core_type=core_type,
            entry_name=entry_name,
            expected_binary_sha256=expected_binary_sha256,
            product=product,
            tool_version=tool_version,
            tool_exit_code=tool_exit_code,
            symbolizer=self.symbolizer,
            objdump=self.objdump,
            timeout_s=self.timeout_s,
        )

    def symbolize_device_fault(
        self,
        binary_path: Path,
        log_text: str,
        *,
        pc_start: int | None = None,
        core_type: str | None = None,
        entry_name: str | None = None,
        expected_binary_sha256: str | None = None,
        product: str | None = None,
        tool_version: str | None = None,
        tool_exit_code: int | None = None,
    ) -> FaultDiagnosisReport:
        return self.diagnose_fault_log(
            binary_path,
            log_text,
            pc_start=pc_start,
            core_type=core_type,
            entry_name=entry_name,
            expected_binary_sha256=expected_binary_sha256,
            product=product,
            tool_version=tool_version,
            tool_exit_code=tool_exit_code,
        )
