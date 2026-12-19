# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure no-I/O little-endian ELF64 header, segment, section and symbol table parser.

[Role] Shared foundational ELF64 binary parser for both Direct-ELF build validation
(`mindie_agent.kernel.build`) and device PC fault symbolization
(`mindie_agent.debugger.exception_dump`), eliminating any `debugger -> kernel` edge.
[Invariants]
- Strictly pure bytes-in / frozen-record-out parsing: zero filesystem, network, or subprocess I/O.
- Imports only Python stdlib and `mindie_agent.contracts.elf64`.
- Rejects truncated, overlapping, misaligned, out-of-bounds, or unsupported extended-index ELFs.
[Timeouts & Locks] Pure CPU byte parsing; no I/O or locks.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import struct
from typing import Literal

from mindie_agent.contracts.elf64 import (
    ASCEND_META_PREFIX,
    DEVICE_ELF_MACHINE,
    HOST_ELF_MACHINES,
    ElfInfo,
    ElfKind,
    ElfProgramSegment,
    ElfSection,
    ElfSymbol,
)

__all__ = (
    "ASCEND_META_PREFIX",
    "DEVICE_ELF_MACHINE",
    "HOST_ELF_MACHINES",
    "MAX_ELF_BYTES",
    "ElfInfo",
    "ElfKind",
    "ElfProgramSegment",
    "ElfSection",
    "ElfSymbol",
    "classify_elf64_target",
    "parse_elf64",
    "parse_elf64_symbols",
    "peek_elf64_header",
)

MAX_ELF_BYTES = 256 * 1024 * 1024

_UINT64_MAX = (1 << 64) - 1
_ELF = struct.Struct("<16sHHIQQQIHHHHHH")
_PROGRAM = struct.Struct("<IIQQQQQQ")
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_SHT_SYMTAB = 2
_SHT_STRTAB = 3


def _extent(offset: int, size: int, limit: int, label: str) -> None:
    if offset > limit or size > limit - offset:
        raise ValueError(f"ELF {label} out of bounds")


def peek_elf64_header(data: bytes) -> tuple[int, int] | None:
    """Return `(e_type, e_machine)` if `data` starts with a little-endian ELF64 header, else `None`."""
    if len(data) < _ELF.size:
        return None
    ident, typ, machine, version, *_ = _ELF.unpack_from(data)
    if ident[:7] != b"\x7fELF\x02\x01\x01" or version != 1:
        return None
    return typ, machine


def parse_elf64(data: bytes, *, allow_zero_device_entry: bool = False) -> ElfInfo:
    """Parse little-endian ELF64 bytes, rejecting malformed headers, overlaps and extended indices.

    Set `allow_zero_device_entry=True` only for fault-inspection paths where `ld.lld -m aicorelinux
    -Ttext <non-zero>` leaves `e_entry == 0` outside `PT_LOAD`.
    """
    _extent(0, _ELF.size, len(data), "header")
    ident, typ, machine, version, entry, phoff, shoff, _, size, ps, pn, ss, sn, si = _ELF.unpack_from(data)
    if ident[:7] != b"\x7fELF\x02\x01\x01" or version != 1 or size != _ELF.size:
        raise ValueError("invalid ELF64 header or byte order")
    if typ == 1 and machine in (DEVICE_ELF_MACHINE, *HOST_ELF_MACHINES):
        kind = ElfKind.RELOCATABLE
    elif typ == 2 and machine == DEVICE_ELF_MACHINE:
        kind = ElfKind.DEVICE
    elif typ == 3 and machine in HOST_ELF_MACHINES:
        kind = ElfKind.HOST
    else:
        raise ValueError("wrong ELF type or architecture")
    if ss != _SECTION.size or not 0 < si < sn < 0xFF00 or shoff < size or shoff % 8:
        raise ValueError("invalid section table")
    _extent(shoff, ss * sn, len(data), "section table")
    if pn:
        if ps != _PROGRAM.size or phoff < size or phoff % 8 or pn == 0xFFFF:
            raise ValueError("invalid program header table")
        _extent(phoff, ps * pn, len(data), "program headers")
        if max(shoff, phoff) < min(shoff + ss * sn, phoff + ps * pn):
            raise ValueError("overlapping ELF tables")
    elif phoff or ps not in (0, _PROGRAM.size):
        raise ValueError("invalid empty program header table")

    loads: list[tuple[int, int, int, int]] = []
    dynamic: list[tuple[int, int, int]] = []
    segments: list[ElfProgramSegment] = []
    for i in range(pn):
        ptype, flags, offset, va, _, filesz, memsz, align = _PROGRAM.unpack_from(data, phoff + i * ps)
        _extent(offset, filesz, len(data), "segment")
        _extent(va, memsz, _UINT64_MAX, "virtual segment")
        if align & (align - 1) or (ptype in (1, 2) and filesz > memsz):
            raise ValueError("invalid program header alignment or size")
        segments.append(ElfProgramSegment(ptype, flags, offset, va, filesz, memsz, align))
        if ptype == 1 and filesz:
            loads.append((offset, offset + filesz, va, flags))
        elif ptype == 2:
            if not filesz:
                raise ValueError("empty PT_DYNAMIC")
            dynamic.append((offset, filesz, va))

    if kind is ElfKind.RELOCATABLE and pn:
        raise ValueError("relocatable has program headers")
    if kind is ElfKind.RELOCATABLE:
        pass
    elif not loads:
        raise ValueError("linked ELF missing PT_LOAD")
    if (kind is ElfKind.DEVICE and dynamic) or (kind is ElfKind.HOST and len(dynamic) != 1):
        raise ValueError("unexpected PT_DYNAMIC configuration")
    for offset, filesz, va in dynamic:
        if not any(a <= offset and offset + filesz <= b and va == v + offset - a for a, b, v, _ in loads):
            raise ValueError("PT_DYNAMIC outside PT_LOAD")
    if (
        kind is ElfKind.DEVICE
        and not any(va <= entry < va + end - start and flags & 1 for start, end, va, flags in loads)
        and not (allow_zero_device_entry and entry == 0)
    ):
        raise ValueError("device entry outside executable PT_LOAD")
    if any(_SECTION.unpack_from(data, shoff)):
        raise ValueError("invalid null section")

    tab = _SECTION.unpack_from(data, shoff + si * ss)
    origin, length = tab[4:6]
    _extent(origin, length, len(data), "section name string table")
    if tab[1] != _SHT_STRTAB or not length or data[origin] or data[origin + length - 1]:
        raise ValueError("invalid ELF section name string table")

    sections: list[ElfSection] = []
    ranges: list[tuple[int, int]] = []
    executable = False
    for i in range(1, sn):
        name, stype, flags, va, offset, n, link, _, align, stride = _SECTION.unpack_from(data, shoff + i * ss)
        if name >= length or link >= sn or (align & (align - 1)) or (stride and n % stride):
            raise ValueError("invalid section name, link, alignment or stride")
        stop = data.find(b"\0", origin + name, min(origin + length, origin + name + 4096))
        if stop < 0:
            raise ValueError("unterminated or overlong section name")
        label = data[origin + name : stop].decode("ascii")
        _extent(va, n, _UINT64_MAX, "section address")
        if stype != 8:  # SHT_NOBITS has no file payload.
            _extent(offset, n, len(data), "section")
            if n:
                ranges.append((offset, offset + n))
            if n and (
                offset < size
                or max(shoff, offset) < min(shoff + ss * sn, offset + n)
                or (pn and max(phoff, offset) < min(phoff + ps * pn, offset + n))
            ):
                raise ValueError("section overlaps ELF header or table")
        if stype == _SHT_STRTAB and (not n or data[offset] or data[offset + n - 1]):
            raise ValueError("invalid ELF string table")
        if stype in (_SHT_SYMTAB, 11) and (
            not link or stride != _SYMBOL.size or _SECTION.unpack_from(data, shoff + link * ss)[1] != _SHT_STRTAB
        ):
            raise ValueError("invalid symbol table or string table link")
        if label.startswith(ASCEND_META_PREFIX) and (stype != 7 or not n):
            raise ValueError("entry metadata must be a nonempty NOTE")
        if stype == 1 and flags & 4 and n and kind is ElfKind.DEVICE:
            if not flags & 2:
                raise ValueError("device code lacks allocation flag")
            if not any(
                a <= offset and offset + n <= b and va == v + offset - a and perm & 1
                for a, b, v, perm in loads
            ):
                raise ValueError("executable section outside PT_LOAD")
            executable = True
        sections.append(
            ElfSection(
                name=label,
                kind=stype,
                offset=offset,
                size=n,
                flags=flags,
                addr=va,
                link=link,
                entsize=stride,
                index=i,
            )
        )

    ranges.sort()
    if any(start < prior_end for (_, prior_end), (start, _) in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("overlapping ELF sections")
    if kind is ElfKind.DEVICE and not executable:
        raise ValueError("device ELF contains no executable code")
    return ElfInfo(
        kind=kind,
        machine=machine,
        sections=tuple(sections),
        load_segments=len(loads),
        entry=entry,
        segments=tuple(segments),
    )


def parse_elf64_symbols(data: bytes, info: ElfInfo) -> tuple[ElfSymbol, ...]:
    """Decode validated `.symtab` symbols from `data` using parsed `ElfInfo` sections."""
    sections_by_index = {sec.index: sec for sec in info.sections}
    sym_sections = [
        sec for sec in info.sections if sec.kind == _SHT_SYMTAB and sec.entsize == _SYMBOL.size and sec.link > 0
    ]
    if not sym_sections:
        return ()

    symbols: list[ElfSymbol] = []
    for sym_sec in sym_sections:
        str_sec = sections_by_index.get(sym_sec.link)
        if str_sec is None or str_sec.kind != _SHT_STRTAB:
            raise ValueError("symbol table linked to non-string section")
        _extent(sym_sec.offset, sym_sec.size, len(data), "symbol table")
        _extent(str_sec.offset, str_sec.size, len(data), "symbol string table")
        if sym_sec.size % _SYMBOL.size:
            raise ValueError("misaligned symbol table size")
        str_off = str_sec.offset
        str_len = str_sec.size
        for pos in range(sym_sec.offset, sym_sec.offset + sym_sec.size, _SYMBOL.size):
            st_name, st_info, _, st_shndx, st_value, st_size = _SYMBOL.unpack_from(data, pos)
            if st_name == 0 or st_name >= str_len:
                continue
            stop = data.find(b"\0", str_off + st_name, min(str_off + str_len, str_off + st_name + 4096))
            if stop <= str_off + st_name:
                continue
            sym_name = data[str_off + st_name : stop].decode("utf-8", errors="replace")
            symbols.append(
                ElfSymbol(
                    name=sym_name,
                    addr=st_value,
                    size=st_size,
                    bind=st_info >> 4,
                    sym_type=st_info & 0x0F,
                    shndx=st_shndx,
                )
            )
    return tuple(symbols)


def classify_elf64_target(data: bytes) -> Literal["device", "host_fat"]:
    """Classify an ELF64 binary as an Ascend device image (`0x1029`) or host fat container."""
    try:
        info = parse_elf64(data, allow_zero_device_entry=True)
    except ValueError as exc:
        header = peek_elf64_header(data)
        if header is not None:
            typ, machine = header
            if typ == 2 and machine in HOST_ELF_MACHINES:
                return "host_fat"
        raise ValueError(f"invalid or unsupported ELF64 binary: {exc}") from exc

    if info.kind is ElfKind.DEVICE:
        return "device"
    if info.kind is ElfKind.RELOCATABLE and info.machine == DEVICE_ELF_MACHINE:
        return "device"
    return "host_fat"
