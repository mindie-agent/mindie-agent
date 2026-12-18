# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model-agnostic hardware fault symbolization, 5-PIPE ablation, BIU DB and cycle-ring diagnostics."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import struct
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.kernel import ElfKind
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import open_database, readonly_snapshot_policy
from mindie_agent.kernel.build import parse_elf64

__all__ = (
    "AblationPipe",
    "BiuParseStatus",
    "BiuPipeMetrics",
    "BiuPipeSummary",
    "CycleSpanSummary",
    "FaultDiagnosisReport",
    "FaultDiagnosisStatus",
    "FaultPcRecord",
    "HintSeverity",
    "OptimizationHint",
    "PcSourceMapper",
    "PhaseCycleStats",
    "PipeAblationReport",
    "PipeAblationSample",
    "PipeMarginalCost",
    "SymbolizeStatus",
    "SymbolizedCandidate",
    "SymbolizedFault",
    "SymbolizedFrame",
    "analyze_cycle_ring_records",
    "analyze_cycle_spans",
    "analyze_pipe_ablation",
    "diagnose_fault_log",
    "extract_fault_pcs",
    "find_text_base_offset",
    "parse_biu_perf_db",
    "parse_llvm_symbolizer_json",
    "symbolize_device_fault",
    "symbolize_pcs",
)

_DEVICE_MACHINE = 0x1029
_HOST_MACHINES = frozenset({62, 183})
_MAX_ELF_BYTES = 256 * 1024 * 1024
_ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
_ELF_SECTION = struct.Struct("<IIQQQQIIQQ")
_ELF_SYMBOL = struct.Struct("<IBBHQQ")
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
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

AblationPipe = Literal["baseline", "mte2", "cube", "fixpipe", "vec", "mte3"]
HintSeverity = Literal["high", "medium", "info"]
SymbolizeStatus = Literal[
    "resolved",
    "ambiguous",
    "no_debug_lineinfo",
    "out_of_text_range",
    "symbolizer_error",
    "no_device_elf",
]
FaultDiagnosisStatus = Literal["resolved", "partial", "unresolved", "no_fault_pcs"]
BiuParseStatus = Literal[
    "parsed",
    "unknown_window",
    "incomplete_timestamps",
    "missing_db",
    "missing_table",
    "unsupported_schema",
    "empty_table",
    "db_error",
]

_ABLATION_PIPE_ORDER: tuple[str, ...] = ("mte2", "cube", "fixpipe", "vec", "mte3")
_VALID_ABLATION_PIPES = frozenset({"baseline", *_ABLATION_PIPE_ORDER})
_DEFAULT_CYCLE_PHASES: tuple[str, ...] = ("head", "launch", "gmm_window", "tail")
_SYSTEM_CYCLE_HZ = 1_000_000_000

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
    """Single fault PC extracted from an Ascend plog, stderr, or mssanitizer report."""

    pc_hex: str
    offset_bytes: int | None
    error_code: str | None
    core_type: str | None
    raw_line: str
    entry_name: str | None = None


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


@dataclass(frozen=True, slots=True)
class SymbolizedFault:
    """Symbolization result for one device PC."""

    pc_hex: str
    adjusted_offset_hex: str
    error_code: str | None
    core_type: str | None
    frames: tuple[SymbolizedFrame, ...]
    status: SymbolizeStatus
    detail: str
    ambiguous: bool = False
    candidates: tuple[SymbolizedCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class FaultDiagnosisReport:
    """End-to-end symbolized crash diagnosis for a binary and fault log."""

    binary_path: str
    error_codes: tuple[str, ...]
    records: tuple[FaultPcRecord, ...]
    faults: tuple[SymbolizedFault, ...]
    remediation_hints: tuple[str, ...]
    status: FaultDiagnosisStatus


@dataclass(frozen=True, slots=True)
class _DeviceElfLayout:
    text_vma: int
    text_file_offset: int
    text_size: int
    has_debug_line: bool
    func_symbols: tuple[tuple[int, int, int, str], ...]
    core_type: str | None = None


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
    """Extract raw fault PCs, relative offsets, error codes and core types from Ascend logs."""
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
        if offset_match:
            offset_bytes = int(offset_match.group(1), 16)
        elif raw_pc is not None and active_pc_start is not None and raw_pc >= active_pc_start:
            offset_bytes = raw_pc - active_pc_start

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
            )
        )
        block_emitted_pc = True

    return tuple(records)


def _read_binary(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"binary not found: {path}")
    bounded = safe_read_bounded(path, root=path.parent, max_bytes=_MAX_ELF_BYTES)
    if bounded.truncated:
        raise ValueError(f"binary exceeds maximum supported ELF size ({_MAX_ELF_BYTES} bytes): {path}")
    return bounded.data


def _is_elf64_le(data: bytes) -> tuple[int, int] | None:
    if len(data) < _ELF_HEADER.size:
        return None
    ident, typ, machine, version, *_ = _ELF_HEADER.unpack_from(data)
    if ident[:7] != b"\x7fELF\x02\x01\x01" or version != 1:
        return None
    return typ, machine


def _classify_elf_bytes(data: bytes) -> Literal["device", "host_fat"]:
    try:
        info = parse_elf64(data)
    except ValueError as exc:
        header = _is_elf64_le(data)
        if header is not None:
            typ, machine = header
            if typ == 2 and machine in _HOST_MACHINES:
                return "host_fat"
            # ld.lld -m aicorelinux -Ttext <non-zero> leaves e_entry=0 outside PT_LOAD.
            if typ == 2 and machine == _DEVICE_MACHINE and "device entry outside executable PT_LOAD" in str(exc):
                return "device"
        raise ValueError(f"invalid or unsupported ELF64 binary: {exc}") from exc

    if info.kind is ElfKind.DEVICE:
        return "device"
    if info.kind is ElfKind.RELOCATABLE and info.machine == _DEVICE_MACHINE:
        return "device"
    return "host_fat"


def _inspect_device_elf_bytes(data: bytes, *, image_name: str = "") -> _DeviceElfLayout:
    try:
        info = parse_elf64(data)
        if info.machine != _DEVICE_MACHINE or info.kind not in (ElfKind.DEVICE, ElfKind.RELOCATABLE):
            raise ValueError(f"expected Ascend device ELF (machine 0x{_DEVICE_MACHINE:x}), got 0x{info.machine:x}")
    except ValueError as exc:
        header = _is_elf64_le(data)
        if not (header == (2, _DEVICE_MACHINE) and "device entry outside executable PT_LOAD" in str(exc)):
            raise

    _, _, _, _, _, _, shoff, _, ehsize, _, _, ss, sn, si = _ELF_HEADER.unpack_from(data)
    if ss != _ELF_SECTION.size or not 0 < si < sn < 0xFF00 or shoff < ehsize or shoff + ss * sn > len(data):
        raise ValueError("invalid ELF64 section header table")
    shstr_row = _ELF_SECTION.unpack_from(data, shoff + si * ss)
    shstr_off, shstr_len = shstr_row[4], shstr_row[5]
    if shstr_off + shstr_len > len(data) or not shstr_len:
        raise ValueError("invalid ELF64 section name string table")

    text_shndx: int | None = None
    text_vma = 0
    text_file_offset = 0
    text_size = 0
    has_debug_line = False
    symtab_info: tuple[int, int, int] | None = None

    for idx in range(1, sn):
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, _, _, sh_entsize = (
            _ELF_SECTION.unpack_from(data, shoff + idx * ss)
        )
        end = data.find(b"\0", shstr_off + sh_name, min(shstr_off + shstr_len, shstr_off + sh_name + 4096))
        name = data[shstr_off + sh_name : end].decode("ascii")
        if name == ".text" and sh_type == _SHT_PROGBITS and (sh_flags & _SHF_EXECINSTR):
            text_shndx = idx
            text_vma = sh_addr
            text_file_offset = sh_offset
            text_size = sh_size
        elif name in {".debug_line", ".zdebug_line"} and sh_size > 0:
            has_debug_line = True
        elif sh_type == _SHT_SYMTAB and sh_entsize == _ELF_SYMBOL.size and sh_link > 0:
            symtab_info = (sh_offset, sh_size, sh_link)

    if text_shndx is None:
        raise ValueError("device ELF contains no executable .text section")

    saw_aic = bool(image_name and _ELF_AIC_NAME_RE.search(image_name))
    saw_aiv = bool(image_name and _ELF_AIV_NAME_RE.search(image_name))
    funcs: list[tuple[int, int, int, str]] = []
    if symtab_info is not None:
        sym_off, sym_size, str_idx = symtab_info
        str_row = _ELF_SECTION.unpack_from(data, shoff + str_idx * ss)
        str_off, str_len = str_row[4], str_row[5]
        for pos in range(sym_off, sym_off + sym_size, _ELF_SYMBOL.size):
            st_name, st_info, _, st_shndx, st_value, st_size = _ELF_SYMBOL.unpack_from(data, pos)
            if st_name == 0 or st_name >= str_len:
                continue
            stop = data.find(b"\0", str_off + st_name, min(str_off + str_len, str_off + st_name + 4096))
            if stop <= str_off + st_name:
                continue
            sym_name = data[str_off + st_name : stop].decode("utf-8", errors="replace")
            st_type = st_info & 0x0F
            st_bind = st_info >> 4
            if st_type != _STT_FUNC or st_shndx != text_shndx or st_size == 0:
                continue
            if sym_name.startswith(_SYNTHETIC_SYMBOL_PREFIXES):
                continue
            clean_name = sym_name[: -len("$local")] if sym_name.endswith("$local") else sym_name
            if clean_name.endswith("_mix_aic"):
                saw_aic = True
            elif clean_name.endswith("_mix_aiv"):
                saw_aiv = True
            funcs.append((st_value, st_value + st_size, st_bind, sym_name))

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
            if _classify_elf_bytes(data) == "device":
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
    kind = _classify_elf_bytes(data)
    if kind == "device":
        return _inspect_device_elf_bytes(data, image_name=path.name).text_vma

    deadline = Deadline.from_timeout(timeout_s)
    with tempfile.TemporaryDirectory(prefix="mindie-elf-base-") as tmp:
        extracted, skipped_errors = _extract_embedded_device_elfs(path, Path(tmp), objdump=objdump, deadline=deadline)
        if not extracted:
            suffix = f" (skipped: {'; '.join(skipped_errors)})" if skipped_errors else ""
            raise ValueError(f"no Ascend device ELF (machine 0x{_DEVICE_MACHINE:x}) found inside {path}{suffix}")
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
    queries: Sequence[tuple[int, int | None, str | None, str | None, str | None]],
    *,
    pc_start: int | None,
    symbolizer_bin: Path | None,
    deadline: Deadline,
) -> tuple[SymbolizedFault, ...]:
    outcomes: list[SymbolizedFault | None] = [None] * len(queries)
    pending_indices: list[int] = []
    pending_addrs: list[int] = []

    for idx, (pc_val, offset_override, error_code, core_type, _entry_name) in enumerate(queries):
        lookup, range_err = _compute_lookup_address(
            pc_val,
            pc_start=pc_start,
            offset_override=offset_override,
            layout=layout,
        )
        if lookup is None:
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(pc_val),
                adjusted_offset_hex=hex(offset_override) if offset_override is not None else hex(pc_val),
                error_code=error_code,
                core_type=core_type,
                frames=(),
                status="out_of_text_range",
                detail=range_err,
            )
            continue

        if not layout.has_debug_line:
            sym_name = _lookup_symtab_function(layout, lookup)
            hint_fn = f" (nearest ELF function symbol: {sym_name})" if sym_name else ""
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(pc_val),
                adjusted_offset_hex=hex(lookup),
                error_code=error_code,
                core_type=core_type,
                frames=(),
                status="no_debug_lineinfo",
                detail=f"device ELF lacks .debug_line section; recompile with -lineinfo or -g{hint_fn}",
            )
            continue

        if symbolizer_bin is None:
            outcomes[idx] = SymbolizedFault(
                pc_hex=hex(pc_val),
                adjusted_offset_hex=hex(lookup),
                error_code=error_code,
                core_type=core_type,
                frames=(),
                status="symbolizer_error",
                detail="llvm-symbolizer binary not found",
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
                pc_val, _, error_code, core_type, _ = queries[idx]
                outcomes[idx] = SymbolizedFault(
                    pc_hex=hex(pc_val),
                    adjusted_offset_hex=hex(addr),
                    error_code=error_code,
                    core_type=core_type,
                    frames=(),
                    status="symbolizer_error",
                    detail=f"llvm-symbolizer failed (rc={completed.exit_code}): {err_detail}",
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
                    pc_val, _, error_code, core_type, _ = queries[idx]
                    outcomes[idx] = SymbolizedFault(
                        pc_hex=hex(pc_val),
                        adjusted_offset_hex=hex(addr),
                        error_code=error_code,
                        core_type=core_type,
                        frames=(),
                        status="symbolizer_error",
                        detail=f"failed to parse llvm-symbolizer output: {exc}",
                    )
            else:
                for idx, addr, (_, raw_frames) in zip(pending_indices, pending_addrs, parsed_rows, strict=True):
                    pc_val, _, error_code, core_type, _ = queries[idx]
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
                        )
                        outcomes[idx] = SymbolizedFault(
                            pc_hex=hex(pc_val),
                            adjusted_offset_hex=hex(addr),
                            error_code=error_code,
                            core_type=core_type,
                            frames=tuple(valid_frames),
                            status="resolved",
                            detail=detail,
                            ambiguous=False,
                            candidates=(candidate,),
                        )
                    else:
                        outcomes[idx] = SymbolizedFault(
                            pc_hex=hex(pc_val),
                            adjusted_offset_hex=hex(addr),
                            error_code=error_code,
                            core_type=core_type,
                            frames=(),
                            status="no_debug_lineinfo",
                            detail="llvm-symbolizer returned no file:line debug mapping for address",
                        )

    return tuple(item for item in outcomes if item is not None)


def _symbolize_queries(
    binary_path: Path,
    queries: Sequence[tuple[int, int | None, str | None, str | None, str | None]],
    *,
    pc_start: int | None,
    symbolizer: str,
    objdump: str,
    timeout_s: float,
) -> tuple[SymbolizedFault, ...]:
    if not queries:
        return ()
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")

    path = Path(binary_path)
    deadline = Deadline.from_timeout(timeout_s)
    data = _read_binary(path)
    kind = _classify_elf_bytes(data)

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
                    pc_hex=hex(pc_val),
                    adjusted_offset_hex=hex(offset_override) if offset_override is not None else hex(pc_val),
                    error_code=error_code,
                    core_type=core_type,
                    frames=(),
                    status="symbolizer_error",
                    detail=f"failed to extract device ELF via {objdump}: {exc}",
                )
                for pc_val, offset_override, error_code, core_type, _ in queries
            )

        if not extracted:
            suffix = f" (skipped: {'; '.join(skipped_errors)})" if skipped_errors else ""
            return tuple(
                SymbolizedFault(
                    pc_hex=hex(pc_val),
                    adjusted_offset_hex=hex(offset_override) if offset_override is not None else hex(pc_val),
                    error_code=error_code,
                    core_type=core_type,
                    frames=(),
                    status="no_device_elf",
                    detail=f"no embedded Ascend device ELF (machine 0x{_DEVICE_MACHINE:x}) found in {path}{suffix}",
                )
                for pc_val, offset_override, error_code, core_type, _ in queries
            )

        elf_infos = [
            (device_elf, _inspect_device_elf_bytes(_read_binary(device_elf), image_name=device_elf.name))
            for device_elf in extracted
        ]
        query_indices_by_elf: list[list[int]] = [[] for _ in elf_infos]
        for q_idx, (_, _, _, q_core, q_entry) in enumerate(queries):
            for elf_idx in _select_candidate_elf_indices(elf_infos, core_type=q_core, entry_name=q_entry):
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
        for q_idx, (pc_val, offset_override, error_code, core_type, _) in enumerate(queries):
            cands = resolved_candidates_by_query[q_idx]
            if cands:
                unique_frame_sets = list(dict.fromkeys(cand.frames for cand in cands))
                if len(unique_frame_sets) == 1:
                    winner = cands[0]
                    final_results.append(
                        SymbolizedFault(
                            pc_hex=hex(pc_val),
                            adjusted_offset_hex=winner.adjusted_offset_hex,
                            error_code=error_code,
                            core_type=core_type,
                            frames=winner.frames,
                            status="resolved",
                            detail=winner.detail,
                            ambiguous=False,
                            candidates=tuple(cands),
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
                            pc_hex=hex(pc_val),
                            adjusted_offset_hex=cands[0].adjusted_offset_hex,
                            error_code=error_code,
                            core_type=core_type,
                            frames=(),
                            status="ambiguous",
                            detail=f"ambiguous PC across {len(cands)} device ELFs: {cand_summary}",
                            ambiguous=True,
                            candidates=tuple(cands),
                        )
                    )
            else:
                fallback = best_non_resolved[q_idx]
                if fallback is not None:
                    final_results.append(fallback)
                else:
                    final_results.append(
                        SymbolizedFault(
                            pc_hex=hex(pc_val),
                            adjusted_offset_hex=hex(offset_override) if offset_override is not None else hex(pc_val),
                            error_code=error_code,
                            core_type=core_type,
                            frames=(),
                            status="no_device_elf",
                            detail=f"no matching device ELF found in {path}",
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
    queries = tuple((_parse_int_address(pc), None, None, norm_core, norm_entry) for pc in pcs)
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
) -> tuple[str, ...]:
    hints: list[str] = []
    seen: set[str] = set()

    def add(message: str) -> None:
        if message not in seen:
            seen.add(message)
            hints.append(message)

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
            "Re-run the failing shape under `mssanitizer --tool memcheck` and `--tool synccheck` using a "
            "`-g --cce-enable-sanitizer` build to catch the exact illegal byte address or missing pipe fence."
        )

    return tuple(hints)


def diagnose_fault_log(
    binary_path: Path,
    log_text: str,
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
    symbolizer: str = "llvm-symbolizer",
    objdump: str = "msobjdump",
    timeout_s: float = 15.0,
) -> FaultDiagnosisReport:
    """Extract PCs from a crash log, symbolize against `binary_path`, and attach remediation hints."""
    norm_core = _normalize_core_type(core_type)
    norm_entry = entry_name.strip() if isinstance(entry_name, str) and entry_name.strip() else None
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

    if not records:
        return FaultDiagnosisReport(
            binary_path=str(binary_path),
            error_codes=error_codes,
            records=(),
            faults=(),
            remediation_hints=_build_fault_remediation_hints(error_codes, (), log_text),
            status="no_fault_pcs",
        )

    queries = tuple(
        (
            _parse_int_address(rec.pc_hex),
            rec.offset_bytes,
            rec.error_code,
            rec.core_type or norm_core,
            rec.entry_name or norm_entry,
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
    )
    resolved_count = sum(1 for fault in faults if fault.status == "resolved")
    if resolved_count == len(faults):
        status: FaultDiagnosisStatus = "resolved"
    elif resolved_count > 0:
        status = "partial"
    else:
        status = "unresolved"

    return FaultDiagnosisReport(
        binary_path=str(binary_path),
        error_codes=error_codes,
        records=records,
        faults=faults,
        remediation_hints=_build_fault_remediation_hints(error_codes, faults, log_text),
        status=status,
    )


def symbolize_device_fault(
    binary_path: Path,
    log_text: str,
    *,
    pc_start: int | None = None,
    core_type: str | None = None,
    entry_name: str | None = None,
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
    ) -> FaultDiagnosisReport:
        return diagnose_fault_log(
            binary_path,
            log_text,
            pc_start=pc_start,
            core_type=core_type,
            entry_name=entry_name,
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
    ) -> FaultDiagnosisReport:
        return self.diagnose_fault_log(
            binary_path,
            log_text,
            pc_start=pc_start,
            core_type=core_type,
            entry_name=entry_name,
        )


# ---------------------------------------------------------------------------
# 5-PIPE Ablation Analyzer & Top-Down OptimizationHint Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PipeAblationSample:
    """Measured latency for either the full baseline kernel or one ablated hardware pipe."""

    pipe: AblationPipe
    median_us: float
    samples_us: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.pipe not in _VALID_ABLATION_PIPES:
            raise ValueError(f"unsupported ablation pipe: {self.pipe!r}")
        if isinstance(self.median_us, bool) or not isinstance(self.median_us, (int, float)):
            raise ValueError("median_us must be a finite number")
        if not math.isfinite(self.median_us) or self.median_us < 0.0:
            raise ValueError("median_us must be finite and non-negative")
        if self.pipe == "baseline" and self.median_us <= 0.0:
            raise ValueError("baseline median_us must be strictly positive")
        for sample in self.samples_us:
            if isinstance(sample, bool) or not isinstance(sample, (int, float)) or not math.isfinite(sample) or sample < 0.0:
                raise ValueError("samples_us entries must be finite and non-negative")
        if self.samples_us:
            recomputed = float(statistics.median(self.samples_us))
            if self.pipe == "baseline" and recomputed <= 0.0:
                raise ValueError("baseline median(samples_us) must be strictly positive")
            if not math.isclose(float(self.median_us), recomputed, rel_tol=1e-3, abs_tol=1e-6):
                raise ValueError(
                    f"median_us ({self.median_us}) disagrees with median(samples_us) ({recomputed}) "
                    f"for pipe {self.pipe!r}"
                )

    @property
    def effective_median_us(self) -> float:
        """Return median recomputed directly from raw `samples_us` when present."""
        return float(statistics.median(self.samples_us)) if self.samples_us else float(self.median_us)


@dataclass(frozen=True, slots=True)
class PipeMarginalCost:
    """Marginal exposed latency attributed to one ablated hardware pipe."""

    pipe: str
    ablated_us: float
    marginal_exposed_us: float
    exposed_share: float
    hidden_by_overlap: bool


@dataclass(frozen=True, slots=True)
class OptimizationHint:
    """Actionable hardware-grounded optimization hint emitted by ablation/BIU/cycle diagnostics."""

    code: str
    severity: HintSeverity
    bottleneck_pipe: str
    summary: str
    evidence: str
    suggested_mutation: str


@dataclass(frozen=True, slots=True)
class PipeAblationReport:
    """Complete 5-PIPE ablation decomposition and prioritized optimization hints.

    Note: `unaccounted_residual_share` captures `(baseline_us - sum(marginal_exposed_us)) / baseline_us`,
    which mixes cross-pipe overlap, scalar/sync overhead, launch overhead, and non-additive coupling;
    it is intentionally NOT labeled as interval overlap (derive true overlap from BIU or CycleRing traces).
    """

    baseline_us: float
    dominant_pipe: str
    total_exposed_us: float
    unaccounted_residual_us: float
    unaccounted_residual_share: float
    pipes: tuple[PipeMarginalCost, ...]
    hints: tuple[OptimizationHint, ...]


def analyze_pipe_ablation(
    samples: Sequence[PipeAblationSample],
    *,
    active_cores: int | None = None,
    total_cores: int | None = None,
    l_star_us: float | None = None,
    real_stride_ratio: float | None = None,
    barrier_count: int | None = None,
) -> PipeAblationReport:
    """Decompose 5-PIPE ablation latency measurements into exposed pipe cost and optimization hints."""
    if not samples:
        raise ValueError("ablation samples must be non-empty")

    by_pipe: dict[str, PipeAblationSample] = {}
    for sample in samples:
        if sample.pipe in by_pipe:
            raise ValueError(f"duplicate ablation pipe sample: {sample.pipe}")
        by_pipe[sample.pipe] = sample

    if "baseline" not in by_pipe:
        raise ValueError("ablation samples must include a 'baseline' measurement")
    if len(by_pipe) < 2:
        raise ValueError("ablation samples must include at least one ablated pipe besides 'baseline'")

    if (active_cores is None) != (total_cores is None):
        raise ValueError("active_cores and total_cores must be provided together")
    if active_cores is not None and total_cores is not None and (
        isinstance(active_cores, bool)
        or isinstance(total_cores, bool)
        or not isinstance(active_cores, int)
        or not isinstance(total_cores, int)
        or total_cores <= 0
        or not 0 <= active_cores <= total_cores
    ):
        raise ValueError("invalid active_cores/total_cores bounds")

    if l_star_us is not None and (
        isinstance(l_star_us, bool)
        or not isinstance(l_star_us, (int, float))
        or not math.isfinite(l_star_us)
        or l_star_us <= 0.0
    ):
        raise ValueError("l_star_us must be finite and strictly positive")
    if real_stride_ratio is not None and (
        isinstance(real_stride_ratio, bool)
        or not isinstance(real_stride_ratio, (int, float))
        or not math.isfinite(real_stride_ratio)
        or real_stride_ratio <= 0.0
    ):
        raise ValueError("real_stride_ratio must be finite and strictly positive")
    if barrier_count is not None and (
        isinstance(barrier_count, bool) or not isinstance(barrier_count, int) or barrier_count < 0
    ):
        raise ValueError("barrier_count must be a non-negative integer")

    baseline_us = by_pipe["baseline"].effective_median_us
    marginal_rows: list[PipeMarginalCost] = []
    for pipe in _ABLATION_PIPE_ORDER:
        ablation_sample = by_pipe.get(pipe)
        if ablation_sample is None:
            continue
        ablated_us = ablation_sample.effective_median_us
        marginal_us = max(0.0, baseline_us - ablated_us)
        exposed_share = marginal_us / baseline_us
        marginal_rows.append(
            PipeMarginalCost(
                pipe=pipe,
                ablated_us=ablated_us,
                marginal_exposed_us=marginal_us,
                exposed_share=exposed_share,
                hidden_by_overlap=exposed_share < 0.05,
            )
        )

    pipes = tuple(marginal_rows)
    total_exposed_us = sum(row.marginal_exposed_us for row in pipes)
    unaccounted_residual_us = baseline_us - total_exposed_us
    unaccounted_residual_share = unaccounted_residual_us / baseline_us

    top_pipe = max(pipes, key=lambda row: row.marginal_exposed_us)
    dominant_pipe = top_pipe.pipe if top_pipe.marginal_exposed_us > 0.0 else "scalar_or_sync"

    hints: list[OptimizationHint] = []
    by_cost = {row.pipe: row for row in pipes}

    significant_pipes = [row for row in pipes if row.exposed_share >= 0.15]
    if total_exposed_us > 0.90 * baseline_us and len(significant_pipes) >= 2:
        pipe_desc = ", ".join(f"{r.pipe}={r.exposed_share * 100:.1f}% ({r.marginal_exposed_us:.2f}us)" for r in significant_pipes)
        hints.append(
            OptimizationHint(
                code="SERIAL_PIPE_NO_OVERLAP",
                severity="high",
                bottleneck_pipe=dominant_pipe,
                summary="Multiple hardware pipes are executing serially with near-zero cross-pipe overlap.",
                evidence=(
                    f"sum(marginal_exposed_us)={total_exposed_us:.2f}us is "
                    f"{total_exposed_us / baseline_us * 100:.1f}% of baseline {baseline_us:.2f}us "
                    f"across {len(significant_pipes)} significant pipes ({pipe_desc})."
                ),
                suggested_mutation=(
                    "Introduce ping-pong double buffering (software pipelining) across MTE2/Cube/Fixpipe/Vec, "
                    "replace coarse PipeBarrier<PIPE_ALL> with fine-grained SetFlag/WaitFlag pairs, and "
                    "decouple AIC/AIV tile queues so producer and consumer pipes overlap."
                ),
            )
        )

    if active_cores is not None and total_cores is not None and active_cores < 0.5 * total_cores:
        util_pct = active_cores / total_cores * 100.0
        hints.append(
            OptimizationHint(
                code="CORE_UNDERUTILIZATION_TRY_SPLIT_K",
                severity="high",
                bottleneck_pipe=dominant_pipe,
                summary="Fewer than half of available NPU cores are active, leaving parallel bandwidth and compute idle.",
                evidence=f"active_cores={active_cores} / total_cores={total_cores} ({util_pct:.1f}% core occupancy).",
                suggested_mutation=(
                    "Enable Split-K or finer tile partitioning along reduction/head/expert dimensions so "
                    "active_cores approaches total_cores without exceeding L1/UB scratchpad capacity."
                ),
            )
        )

    if dominant_pipe == "mte2" and real_stride_ratio is not None and real_stride_ratio >= 1.25:
        mte2 = by_cost["mte2"]
        hints.append(
            OptimizationHint(
                code="HBM_STRIDE_BANK_CONFLICT",
                severity="high",
                bottleneck_pipe="mte2",
                summary="MTE2 dominates runtime while strided HBM reads suffer severe bandwidth degradation.",
                evidence=(
                    f"mte2 exposed={mte2.marginal_exposed_us:.2f}us ({mte2.exposed_share * 100:.1f}% of baseline) "
                    f"with real_stride_ratio={real_stride_ratio:.2f}x vs contiguous load."
                ),
                suggested_mutation=(
                    "Coalesce GM->L1/UB bursts (contiguous inner tile or ND2NZ/page-packed layout), pad power-of-two "
                    "row strides to break HBM bank/channel resonance, or prefetch bursts across wider burst-lengths."
                ),
            )
        )

    fixpipe = by_cost.get("fixpipe")
    if fixpipe is not None and fixpipe.exposed_share >= 0.25:
        hints.append(
            OptimizationHint(
                code="FIXPIPE_L0C_BOTTLENECK",
                severity="high" if dominant_pipe == "fixpipe" else "medium",
                bottleneck_pipe="fixpipe",
                summary="Fixpipe L0C drain accounts for a large exposed share of kernel latency.",
                evidence=(
                    f"fixpipe marginal_exposed_us={fixpipe.marginal_exposed_us:.2f}us "
                    f"({fixpipe.exposed_share * 100:.1f}% of baseline {baseline_us:.2f}us)."
                ),
                suggested_mutation=(
                    "Fuse quantization/scale/post-op into Fixpipe epilogue, increase K-accumulation depth before "
                    "draining L0C, and double-buffer L0C->UB/GM ping-pong slices to hide Fixpipe behind Cube."
                ),
            )
        )

    unaccounted_us = baseline_us - total_exposed_us
    if unaccounted_us > 0.30 * baseline_us:
        unaccounted_share = unaccounted_us / baseline_us
        extra_bits: list[str] = []
        if barrier_count is not None:
            extra_bits.append(f"barrier_count={barrier_count}")
        if l_star_us is not None:
            extra_bits.append(f"L*={l_star_us:.2f}us (headroom={baseline_us / l_star_us:.2f}x)")
        extra_str = f"; {', '.join(extra_bits)}" if extra_bits else ""
        high_severity = (
            unaccounted_share > 0.50
            or (barrier_count is not None and barrier_count > 0)
            or (l_star_us is not None and baseline_us > 1.25 * l_star_us)
        )
        hints.append(
            OptimizationHint(
                code="UNACCOUNTED_SCALAR_OR_SYNC_OVERHEAD",
                severity="high" if high_severity else "medium",
                bottleneck_pipe="scalar_or_sync" if dominant_pipe == "scalar_or_sync" else dominant_pipe,
                summary="More than 30% of baseline time remains unexposed by single-pipe ablations.",
                evidence=(
                    f"baseline_us - sum(marginal_exposed_us)={unaccounted_us:.2f}us "
                    f"({unaccounted_share * 100:.1f}% of baseline {baseline_us:.2f}us){extra_str}. "
                    "Indicates scalar loop/addressing cost, global barrier drain, launch latency, or deep multi-pipe overlap."
                ),
                suggested_mutation=(
                    "Audit scalar loop induction/tiling math and redundant global/cross-core barriers; "
                    "verify against roofline L* and cycle-ring WORK vs WAIT spans to separate true overlap from sync stalls."
                ),
            )
        )

    return PipeAblationReport(
        baseline_us=baseline_us,
        dominant_pipe=dominant_pipe,
        total_exposed_us=total_exposed_us,
        unaccounted_residual_us=unaccounted_residual_us,
        unaccounted_residual_share=unaccounted_residual_share,
        pipes=pipes,
        hints=tuple(hints),
    )


# ---------------------------------------------------------------------------
# Real biu_perf.db & CycleRing Span Analyzer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BiuPipeMetrics:
    """Aggregated hardware pipe activity parsed from a real `biu_perf.db` table."""

    pipe: str
    event_count: int
    total_ticks: int
    union_ticks: int | None
    busy_ratio: float | None
    core_types: tuple[str, ...]
    groups: tuple[int, ...]
    active_lanes: int = 1


@dataclass(frozen=True, slots=True)
class BiuPipeSummary:
    """Parsed BIU hardware pipe utilization summary with explicit schema/error reporting."""

    db_path: str
    table_name: str
    columns: tuple[str, ...]
    status: BiuParseStatus
    error: str
    total_events: int
    window_ticks: int
    dominant_pipe: str
    pipes: tuple[BiuPipeMetrics, ...]
    hints: tuple[OptimizationHint, ...]


def _merge_interval_length(intervals: Sequence[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    cur_start, cur_end = ordered[0]
    total = 0
    for start, end in ordered[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


def _pick_column(columns_lower: Mapping[str, str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in columns_lower:
            return columns_lower[candidate]
    return None


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def parse_biu_perf_db(db_path: Path) -> BiuPipeSummary:
    """Parse CANN `biu_perf.db` (`BiuInstrStatus`) using `core.sqlite.open_database` with explicit schema checks."""
    path = Path(db_path)

    def failure(
        status: BiuParseStatus,
        error: str,
        *,
        table_name: str = "",
        columns: tuple[str, ...] = (),
    ) -> BiuPipeSummary:
        return BiuPipeSummary(
            db_path=str(path),
            table_name=table_name,
            columns=columns,
            status=status,
            error=error,
            total_events=0,
            window_ticks=0,
            dominant_pipe="",
            pipes=(),
            hints=(),
        )

    if not path.is_file():
        return failure("missing_db", f"biu_perf.db not found: {path}")

    try:
        conn = open_database(path, policy=readonly_snapshot_policy(path))
        if conn is None:
            return failure("missing_db", f"biu_perf.db not found: {path}")
        with closing(conn):
            tables = [
                str(row[0])
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            ]
            target_table = ""
            for preferred in ("BiuInstrStatus", "biu_instr_status", "BiuPerf", "biu_perf"):
                for table in tables:
                    if table.lower() == preferred.lower():
                        target_table = table
                        break
                if target_table:
                    break
            if not target_table:
                return failure(
                    "missing_table",
                    f"BiuInstrStatus table not found in {path} (available tables: {tables})",
                )

            columns = tuple(str(row[1]) for row in conn.execute(f"PRAGMA table_info({_quote_ident(target_table)})"))
            if not columns:
                return failure("unsupported_schema", f"table {target_table} has no columns", table_name=target_table)
            columns_lower = {col.lower(): col for col in columns}
            pipe_col = _pick_column(columns_lower, ("instruction", "pipe", "pipe_name", "instr_type", "unit"))
            dur_col = _pick_column(columns_lower, ("duration", "duration_ticks", "cycles", "active_cycles"))
            ts_col = _pick_column(columns_lower, ("timestamp", "start_time", "start_tick", "time_stamp"))
            core_col = _pick_column(columns_lower, ("core_type", "core"))
            group_col = _pick_column(columns_lower, ("group_id", "group"))
            block_col = _pick_column(columns_lower, ("block_id", "core_id", "lane_id", "subcore_id", "block"))

            if pipe_col is None or dur_col is None:
                return failure(
                    "unsupported_schema",
                    f"table {target_table} lacks required pipe/duration columns: {columns}",
                    table_name=target_table,
                    columns=columns,
                )

            select_exprs = [
                _quote_ident(pipe_col),
                _quote_ident(dur_col),
                _quote_ident(ts_col) if ts_col is not None else "NULL",
                _quote_ident(core_col) if core_col is not None else "NULL",
                _quote_ident(group_col) if group_col is not None else "NULL",
                _quote_ident(block_col) if block_col is not None else "NULL",
            ]
            sql = f"SELECT {', '.join(select_exprs)} FROM {_quote_ident(target_table)} ORDER BY rowid"
            rows = conn.execute(sql).fetchall()
    except TimeoutError:
        raise
    except (OSError, sqlite3.DatabaseError) as exc:
        return failure("db_error", f"failed to read SQLite database {path}: {exc}")

    if not rows:
        return failure(
            "empty_table",
            f"table {target_table} in {path} contains zero rows",
            table_name=target_table,
            columns=columns,
        )

    event_counts: dict[str, int] = defaultdict(int)
    total_ticks_by_pipe: dict[str, int] = defaultdict(int)
    lanes_by_pipe: dict[str, set[tuple[str | None, str | None, str | None]]] = defaultdict(set)
    intervals_by_pipe_lane: dict[str, dict[tuple[str | None, str | None, str | None], list[tuple[int, int]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    cores_by_pipe: dict[str, set[str]] = defaultdict(set)
    groups_by_pipe: dict[str, set[int]] = defaultdict(set)
    min_ts: int | None = None
    max_end: int | None = None
    valid_events = 0
    timestamped_events = 0
    missing_ts_events = 0

    for raw_pipe, raw_dur, raw_ts, raw_core, raw_group, raw_block in rows:
        if raw_pipe is None or raw_dur is None:
            continue
        pipe_name = str(raw_pipe).strip()
        if not pipe_name:
            continue
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or not math.isfinite(raw_dur) or raw_dur <= 0:
            return failure(
                "unsupported_schema",
                f"invalid non-positive duration {raw_dur!r} in {target_table}",
                table_name=target_table,
                columns=columns,
            )
        dur = int(round(raw_dur))
        event_counts[pipe_name] += 1
        total_ticks_by_pipe[pipe_name] += dur
        valid_events += 1

        core_key = str(raw_core).strip().lower() if raw_core is not None and str(raw_core).strip() else None
        group_key = str(raw_group).strip() if raw_group is not None and type(raw_group) is not bool else None
        block_key = str(raw_block).strip() if raw_block is not None and type(raw_block) is not bool else None
        lane_key = (group_key, core_key, block_key)
        lanes_by_pipe[pipe_name].add(lane_key)

        if raw_ts is not None:
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(raw_ts) or raw_ts < 0:
                return failure(
                    "unsupported_schema",
                    f"invalid timestamp {raw_ts!r} in {target_table}",
                    table_name=target_table,
                    columns=columns,
                )
            start = int(round(raw_ts))
            end = start + dur
            intervals_by_pipe_lane[pipe_name][lane_key].append((start, end))
            min_ts = start if min_ts is None else min(min_ts, start)
            max_end = end if max_end is None else max(max_end, end)
            timestamped_events += 1
        else:
            missing_ts_events += 1

        if raw_core is not None and str(raw_core).strip():
            cores_by_pipe[pipe_name].add(str(raw_core).strip())
        if type(raw_group) is int:
            groups_by_pipe[pipe_name].add(raw_group)

    if valid_events == 0:
        return failure(
            "empty_table",
            f"table {target_table} in {path} contains no valid BIU pipe rows",
            table_name=target_table,
            columns=columns,
        )

    if (
        ts_col is None
        or missing_ts_events > 0
        or timestamped_events != valid_events
        or min_ts is None
        or max_end is None
        or max_end <= min_ts
    ):
        window_status: BiuParseStatus = (
            "incomplete_timestamps" if (timestamped_events > 0 and missing_ts_events > 0) else "unknown_window"
        )
        window_err = (
            f"{missing_ts_events}/{valid_events} BIU rows missing timestamps; utilization denominator is incomplete"
            if window_status == "incomplete_timestamps"
            else f"table {target_table} lacks valid timestamps or non-zero capture window; utilization is unknown"
        )
        unknown_metrics = [
            BiuPipeMetrics(
                pipe=pipe_name,
                event_count=event_counts[pipe_name],
                total_ticks=total_ticks_by_pipe[pipe_name],
                union_ticks=None,
                busy_ratio=None,
                core_types=tuple(sorted(cores_by_pipe[pipe_name])),
                groups=tuple(sorted(groups_by_pipe[pipe_name])),
                active_lanes=max(1, len(lanes_by_pipe[pipe_name])),
            )
            for pipe_name in sorted(event_counts)
        ]
        unknown_metrics.sort(key=lambda item: (-item.total_ticks, item.pipe))
        return BiuPipeSummary(
            db_path=str(path),
            table_name=target_table,
            columns=columns,
            status=window_status,
            error=window_err,
            total_events=valid_events,
            window_ticks=0,
            dominant_pipe=unknown_metrics[0].pipe,
            pipes=tuple(unknown_metrics),
            hints=(),
        )

    window_ticks = max_end - min_ts

    pipe_metrics: list[BiuPipeMetrics] = []
    for pipe_name in sorted(event_counts):
        lane_map = intervals_by_pipe_lane[pipe_name]
        lane_unions = {lane: _merge_interval_length(spans) for lane, spans in lane_map.items()}
        active_lanes = max(1, len(lane_unions))
        union_ticks = sum(lane_unions.values())
        busy_ratio = min(1.0, union_ticks / (active_lanes * window_ticks))
        pipe_metrics.append(
            BiuPipeMetrics(
                pipe=pipe_name,
                event_count=event_counts[pipe_name],
                total_ticks=total_ticks_by_pipe[pipe_name],
                union_ticks=union_ticks,
                busy_ratio=busy_ratio,
                core_types=tuple(sorted(cores_by_pipe[pipe_name])),
                groups=tuple(sorted(groups_by_pipe[pipe_name])),
                active_lanes=active_lanes,
            )
        )

    pipe_metrics.sort(key=lambda item: (-(item.busy_ratio or 0.0), -item.total_ticks, item.pipe))
    dominant = pipe_metrics[0]

    hints: list[OptimizationHint] = []
    if dominant.busy_ratio is not None and dominant.busy_ratio < 0.30:
        hints.append(
            OptimizationHint(
                code="LOW_BIU_PIPE_UTILIZATION",
                severity="high",
                bottleneck_pipe=dominant.pipe.lower(),
                summary="All observed BIU hardware pipes have <30% busy ratio over the capture window.",
                evidence=(
                    f"top pipe {dominant.pipe} busy_ratio={dominant.busy_ratio * 100:.1f}% "
                    f"({dominant.union_ticks}/{dominant.active_lanes * window_ticks} lane-ticks across "
                    f"{dominant.active_lanes} active lane(s), {valid_events} events)."
                ),
                suggested_mutation=(
                    "Inspect barrier stalls, scalar loop overhead, or insufficient work per core; "
                    "pair with cycle-ring WORK vs WAIT spans."
                ),
            )
        )

    upper_map = {item.pipe.upper(): item for item in pipe_metrics}
    fixp = upper_map.get("FIXP") or upper_map.get("FIXPIPE")
    if (
        fixp is not None
        and fixp.busy_ratio is not None
        and fixp.busy_ratio >= 0.45
        and dominant.pipe.upper() in {"FIXP", "FIXPIPE"}
    ):
        hints.append(
            OptimizationHint(
                code="FIXPIPE_L0C_BOTTLENECK",
                severity="high",
                bottleneck_pipe="fixpipe",
                summary="BIU trace shows Fixpipe dominates the hardware execution window.",
                evidence=(
                    f"{fixp.pipe} busy_ratio={fixp.busy_ratio * 100:.1f}% "
                    f"({fixp.union_ticks}/{fixp.active_lanes * window_ticks} lane-ticks across "
                    f"{fixp.active_lanes} active lane(s))."
                ),
                suggested_mutation="Increase K-loop accumulation before L0C drain and fuse epilogue operations into Fixpipe.",
            )
        )

    mte2 = upper_map.get("MTE2")
    cube = upper_map.get("CUBE")
    if (
        mte2 is not None
        and mte2.busy_ratio is not None
        and mte2.busy_ratio >= 0.60
        and cube is not None
        and cube.busy_ratio is not None
        and cube.busy_ratio < 0.30
    ):
        hints.append(
            OptimizationHint(
                code="MTE2_MEMORY_BOUND_STARVING_CUBE",
                severity="high",
                bottleneck_pipe="mte2",
                summary="MTE2 is heavily saturated while Cube utilization stays below 30%.",
                evidence=(
                    f"MTE2 busy_ratio={mte2.busy_ratio * 100:.1f}% vs CUBE busy_ratio={cube.busy_ratio * 100:.1f}% "
                    f"over {window_ticks} ticks."
                ),
                suggested_mutation=(
                    "Increase L1/L0 data reuse (larger M/N tiles or swizzled L2 tile order), apply quantized weights, "
                    "and prefetch next K-tile asynchronously into double-buffered L1."
                ),
            )
        )

    return BiuPipeSummary(
        db_path=str(path),
        table_name=target_table,
        columns=columns,
        status="parsed",
        error="",
        total_events=valid_events,
        window_ticks=window_ticks,
        dominant_pipe=dominant.pipe,
        pipes=tuple(pipe_metrics),
        hints=tuple(hints),
    )


@dataclass(frozen=True, slots=True)
class PhaseCycleStats:
    """Per-phase WORK vs WAIT vs ASYNC cycle breakdown from `cycle_timer.hpp` records."""

    phase_id: int
    phase_name: str
    record_count: int
    work_ticks: int
    wait_ticks: int
    async_ticks: int
    total_ticks: int
    wait_share: float
    work_us: float
    wait_us: float
    async_us: float


@dataclass(frozen=True, slots=True)
class CycleSpanSummary:
    """Aggregated `CycleRingRecord` WORK vs WAIT analysis and sync-stall hints."""

    record_count: int
    lane_count: int
    cycle_hz: int
    total_work_ticks: int
    total_wait_ticks: int
    total_async_ticks: int
    overall_wait_share: float
    worst_wait_phase: str
    phases: tuple[PhaseCycleStats, ...]
    hints: tuple[OptimizationHint, ...]


def _require_uint_field(record: Mapping[str, int], key: str) -> int:
    if key not in record:
        raise ValueError(f"cycle record missing required field: {key}")
    val = record[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"cycle record field {key} must be a non-negative integer, got {val!r}")
    return val


def analyze_cycle_spans(
    records: Sequence[Mapping[str, int]],
    *,
    cycle_hz: int = _SYSTEM_CYCLE_HZ,
    wait_threshold: float = 0.25,
    phase_names: Mapping[int, str] | None = None,
) -> CycleSpanSummary:
    """Analyze `(start_tick, end_tick, phase_id, kind_id, lane_id)` records from `cycle_timer.hpp`."""
    if not records:
        raise ValueError("cycle records must be non-empty")
    if isinstance(cycle_hz, bool) or not isinstance(cycle_hz, int) or cycle_hz <= 0:
        raise ValueError("cycle_hz must be a positive integer")
    if (
        isinstance(wait_threshold, bool)
        or not isinstance(wait_threshold, (int, float))
        or not math.isfinite(wait_threshold)
        or not (0.0 < wait_threshold <= 1.0)
    ):
        raise ValueError("wait_threshold must be in (0.0, 1.0]")

    lane_phase_kind_spans: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    phase_record_counts: dict[int, int] = defaultdict(int)
    lane_bounds: dict[int, tuple[int, int]] = {}
    phase_ids: set[int] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"cycle record at index {idx} must be a mapping")
        start_tick = _require_uint_field(rec, "start_tick")
        end_tick = _require_uint_field(rec, "end_tick")
        if end_tick < start_tick:
            raise ValueError(f"cycle record at index {idx} has backwards ticks: {start_tick} > {end_tick}")
        phase_id = _require_uint_field(rec, "phase_id")
        kind_id = _require_uint_field(rec, "kind_id")
        if kind_id not in (0, 1, 2):
            raise ValueError(f"cycle record at index {idx} has unsupported kind_id {kind_id} (expected 0/1/2)")
        lane_id = _require_uint_field(rec, "lane_id")

        phase_ids.add(phase_id)
        phase_record_counts[phase_id] += 1
        if end_tick > start_tick:
            lane_phase_kind_spans[(lane_id, phase_id, kind_id)].append((start_tick, end_tick))
        if lane_id not in lane_bounds:
            lane_bounds[lane_id] = (start_tick, end_tick)
        else:
            prev_lo, prev_hi = lane_bounds[lane_id]
            lane_bounds[lane_id] = (min(prev_lo, start_tick), max(prev_hi, end_tick))

    work_by_phase: dict[int, int] = defaultdict(int)
    wait_by_phase: dict[int, int] = defaultdict(int)
    async_by_phase: dict[int, int] = defaultdict(int)
    for (_, phase_id, kind_id), spans in lane_phase_kind_spans.items():
        merged = _merge_interval_length(spans)
        if kind_id == 0:
            work_by_phase[phase_id] += merged
        elif kind_id == 1:
            wait_by_phase[phase_id] += merged
        else:
            async_by_phase[phase_id] += merged

    us_per_tick = 1_000_000.0 / cycle_hz
    phase_rows: list[PhaseCycleStats] = []
    for pid in sorted(phase_ids):
        if phase_names is not None and pid in phase_names:
            pname = str(phase_names[pid])
        elif pid < len(_DEFAULT_CYCLE_PHASES):
            pname = _DEFAULT_CYCLE_PHASES[pid]
        else:
            pname = f"phase_{pid}"
        work_t = work_by_phase[pid]
        wait_t = wait_by_phase[pid]
        async_t = async_by_phase[pid]
        active_t = work_t + wait_t
        wait_share = wait_t / active_t if active_t > 0 else 0.0
        phase_rows.append(
            PhaseCycleStats(
                phase_id=pid,
                phase_name=pname,
                record_count=phase_record_counts[pid],
                work_ticks=work_t,
                wait_ticks=wait_t,
                async_ticks=async_t,
                total_ticks=work_t + wait_t + async_t,
                wait_share=wait_share,
                work_us=work_t * us_per_tick,
                wait_us=wait_t * us_per_tick,
                async_us=async_t * us_per_tick,
            )
        )

    total_work = sum(row.work_ticks for row in phase_rows)
    total_wait = sum(row.wait_ticks for row in phase_rows)
    total_async = sum(row.async_ticks for row in phase_rows)
    denom = total_work + total_wait
    overall_wait_share = total_wait / denom if denom > 0 else 0.0

    if total_wait > 0:
        worst_row = max(phase_rows, key=lambda row: (row.wait_ticks, row.wait_share, -row.phase_id))
    else:
        worst_row = max(phase_rows, key=lambda row: (row.total_ticks, -row.phase_id))

    hints: list[OptimizationHint] = []
    for row in sorted(phase_rows, key=lambda item: (-item.wait_share, -item.wait_ticks, item.phase_id)):
        if row.wait_ticks > 0 and row.wait_share >= wait_threshold:
            hints.append(
                OptimizationHint(
                    code="CYCLE_PHASE_WAIT_STALL",
                    severity="high" if row.wait_share >= 0.40 else "medium",
                    bottleneck_pipe="sync",
                    summary=f"Phase '{row.phase_name}' spends {row.wait_share * 100:.1f}% of active cycles waiting.",
                    evidence=(
                        f"phase_id={row.phase_id} ({row.phase_name}): wait={row.wait_ticks} ticks "
                        f"({row.wait_us:.2f}us) vs work={row.work_ticks} ticks ({row.work_us:.2f}us), "
                        f"threshold={wait_threshold * 100:.1f}%."
                    ),
                    suggested_mutation=(
                        f"Overlap producer/consumer work in phase '{row.phase_name}' using deeper ping-pong buffering, "
                        "hoist prefetch earlier across loop iterations, or split coarse cross-core barriers."
                    ),
                )
            )

    if len(lane_bounds) >= 2:
        spans_by_lane = [hi - lo for lo, hi in lane_bounds.values() if hi > lo]
        if len(spans_by_lane) >= 2:
            min_span = min(spans_by_lane)
            max_span = max(spans_by_lane)
            imbalance = max_span / min_span
            if imbalance >= 1.30:
                hints.append(
                    OptimizationHint(
                        code="LANE_LOAD_IMBALANCE",
                        severity="high" if imbalance >= 1.50 else "medium",
                        bottleneck_pipe="schedule",
                        summary="Significant execution-time skew detected across active lanes/cores.",
                        evidence=(
                            f"max_lane_span={max_span} ticks ({max_span * us_per_tick:.2f}us) vs "
                            f"min_lane_span={min_span} ticks ({min_span * us_per_tick:.2f}us), "
                            f"skew_ratio={imbalance:.2f}x across {len(lane_bounds)} lanes."
                        ),
                        suggested_mutation=(
                            "Rebalance tile assignment across lanes using finer tile granularity, Split-K, "
                            "or persistent work-stealing queues so straggler lanes do not gate tail completion."
                        ),
                    )
                )

    return CycleSpanSummary(
        record_count=len(records),
        lane_count=len(lane_bounds),
        cycle_hz=cycle_hz,
        total_work_ticks=total_work,
        total_wait_ticks=total_wait,
        total_async_ticks=total_async,
        overall_wait_share=overall_wait_share,
        worst_wait_phase=worst_row.phase_name,
        phases=tuple(phase_rows),
        hints=tuple(hints),
    )


analyze_cycle_ring_records = analyze_cycle_spans
