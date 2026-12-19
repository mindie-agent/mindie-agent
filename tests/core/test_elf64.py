# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure no-I/O tests for `mindie_agent.core.elf64` shared ELF64 parser."""

from __future__ import annotations

import ast
import struct
from pathlib import Path

import pytest
from mindie_agent.contracts.elf64 import (
    ASCEND_META_PREFIX,
    DEVICE_ELF_MACHINE,
    ElfKind,
)
from mindie_agent.core.elf64 import (
    classify_elf64_target,
    parse_elf64,
    parse_elf64_symbols,
    peek_elf64_header,
)


def _align(value: int, step: int = 8) -> int:
    return (value + step - 1) & ~(step - 1)


def _build_device_elf(
    *,
    entry: int = 0x1000,
    text_vma: int = 0x1000,
    text_size: int = 0x80,
    meta_entries: tuple[str, ...] = ("probe",),
    include_debug_line: bool = True,
    func_symbols: tuple[tuple[str, int, int, int], ...] = (("probe_kernel", 0, 0x60, 1),),
) -> bytes:
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")
    sym = struct.Struct("<IBBHQQ")

    text_bytes = b"\x00\x00\x60\x41" * (text_size // 4)
    strtab_parts = [b"\x00"]
    sym_entries = [sym.pack(0, 0, 0, 0, 0, 0)]
    for name, rel_addr, size, bind in func_symbols:
        name_off = sum(len(part) for part in strtab_parts)
        strtab_parts.append(name.encode("ascii") + b"\x00")
        sym_entries.append(sym.pack(name_off, (bind << 4) | 2, 0, 1, text_vma + rel_addr, size))
    strtab_bytes = b"".join(strtab_parts)
    symtab_bytes = b"".join(sym_entries)

    section_specs: list[tuple[str, int, int, int, bytes, int, int, int]] = [
        (".text", 1, 6, text_vma, text_bytes, 0, 4, 0),
    ]
    for meta in meta_entries:
        section_specs.append((ASCEND_META_PREFIX + meta, 7, 0, 0, b"\x10\x00\x0c\x00" + b"\x00" * 12, 0, 4, 0))
    if include_debug_line:
        section_specs.append((".debug_line", 1, 0, 0, b"\x01\x02\x03\x04", 0, 1, 0))
    strtab_shndx = len(section_specs) + 2
    section_specs.append((".symtab", 2, 0, 0, symtab_bytes, strtab_shndx, 8, 24))
    section_specs.append((".strtab", 3, 0, 0, strtab_bytes, 0, 1, 0))

    shstr_parts = [b"\x00"]
    name_offsets: list[int] = []
    for sec_name, *_ in section_specs:
        name_offsets.append(sum(len(p) for p in shstr_parts))
        shstr_parts.append(sec_name.encode("ascii") + b"\x00")
    shstr_name_off = sum(len(p) for p in shstr_parts)
    shstr_parts.append(b".shstrtab\x00")
    shstr_bytes = b"".join(shstr_parts)

    phoff = elf_hdr.size
    cursor = _align(phoff + phdr.size, 16)
    body = bytearray(b"\x00" * cursor)
    placed_sections: list[bytes] = [shdr.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    text_file_off = 0
    for (sec_name, sh_type, sh_flags, sh_addr, payload, sh_link, sh_align, sh_entsize), name_off in zip(
        section_specs, name_offsets, strict=True
    ):
        cursor = _align(len(body), max(1, sh_align))
        body.extend(b"\x00" * (cursor - len(body)))
        if sec_name == ".text":
            text_file_off = cursor
        body.extend(payload)
        placed_sections.append(
            shdr.pack(name_off, sh_type, sh_flags, sh_addr, cursor, len(payload), sh_link, 0, sh_align, sh_entsize)
        )

    shstr_off = len(body)
    body.extend(shstr_bytes)
    shstr_shndx = len(placed_sections)
    placed_sections.append(shdr.pack(shstr_name_off, 3, 0, 0, shstr_off, len(shstr_bytes), 0, 0, 1, 0))
    shoff = _align(len(body), 8)
    body.extend(b"\x00" * (shoff - len(body)))
    for raw_shdr in placed_sections:
        body.extend(raw_shdr)

    body[0 : elf_hdr.size] = elf_hdr.pack(
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,
        DEVICE_ELF_MACHINE,
        1,
        entry,
        phoff,
        shoff,
        0,
        elf_hdr.size,
        phdr.size,
        1,
        shdr.size,
        len(placed_sections),
        shstr_shndx,
    )
    body[phoff : phoff + phdr.size] = phdr.pack(
        1, 5, text_file_off, text_vma, text_vma, len(text_bytes), len(text_bytes), 0x1000
    )
    return bytes(body)


def _build_host_so(machine: int = 183) -> bytes:
    elf_hdr = struct.Struct("<16sHHIQQQIHHHHHH")
    phdr = struct.Struct("<IIQQQQQQ")
    shdr = struct.Struct("<IIQQQQIIQQ")

    dyn_payload = b"\x00" * 32
    shstr = b"\x00.dynamic\x00.shstrtab\x00"
    phoff = elf_hdr.size
    data_off = _align(phoff + 2 * phdr.size, 16)
    body = bytearray(b"\x00" * data_off)
    body.extend(dyn_payload)
    shstr_off = len(body)
    body.extend(shstr)
    shoff = _align(len(body), 8)
    body.extend(b"\x00" * (shoff - len(body)))

    sections = [
        shdr.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        shdr.pack(1, 6, 3, data_off, data_off, len(dyn_payload), 0, 0, 8, 16),
        shdr.pack(10, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0),
    ]
    for sec in sections:
        body.extend(sec)

    body[0 : elf_hdr.size] = elf_hdr.pack(
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,
        machine,
        1,
        0,
        phoff,
        shoff,
        0,
        elf_hdr.size,
        phdr.size,
        2,
        shdr.size,
        len(sections),
        2,
    )
    body[phoff : phoff + phdr.size] = phdr.pack(
        1, 5, data_off, data_off, data_off, len(dyn_payload), len(dyn_payload), 0x1000
    )
    body[phoff + phdr.size : phoff + 2 * phdr.size] = phdr.pack(
        2, 6, data_off, data_off, data_off, len(dyn_payload), len(dyn_payload), 8
    )
    return bytes(body)


@pytest.mark.tier0
def test_core_elf64_module_is_pure_no_io() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    elf_py = repo_root / "mindie_agent" / "core" / "elf64.py"
    tree = ast.parse(elf_py.read_text(encoding="utf-8"), filename=str(elf_py))
    forbidden_modules = {"os", "pathlib", "io", "subprocess", "socket", "shutil", "tempfile"}
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    violations = [
        mod
        for mod in imported
        if mod.split(".")[0] in forbidden_modules
        or mod.startswith(("mindie_agent.kernel", "mindie_agent.debugger"))
    ]
    assert violations == []


@pytest.mark.tier0
def test_parse_elf64_device_and_host_images_and_symbols() -> None:
    dev_bytes = _build_device_elf(entry=0x1000, text_vma=0x1000, meta_entries=("probe_a", "probe_b"))
    header = peek_elf64_header(dev_bytes)
    assert header == (2, DEVICE_ELF_MACHINE)
    assert classify_elf64_target(dev_bytes) == "device"

    info = parse_elf64(dev_bytes)
    assert info.kind is ElfKind.DEVICE
    assert info.machine == DEVICE_ELF_MACHINE
    assert info.entry == 0x1000
    assert info.load_segments == 1
    assert len(info.segments) == 1
    sec_by_name = {s.name: s for s in info.sections}
    assert ".debug_line" in sec_by_name
    assert info.metadata == (".ascend.meta.probe_a", ".ascend.meta.probe_b")
    text = sec_by_name[".text"]
    assert text.addr == 0x1000 and text.size == 0x80

    syms = parse_elf64_symbols(dev_bytes, info)
    assert len(syms) == 1
    assert syms[0].name == "probe_kernel"
    assert syms[0].sym_type == 2
    assert syms[0].addr == 0x1000 and syms[0].size == 0x60

    # Entry 0x0 outside PT_LOAD (.text at 0x1000) allowed ONLY when allow_zero_device_entry=True
    zero_entry_bytes = _build_device_elf(entry=0x0, text_vma=0x1000)
    with pytest.raises(ValueError, match="entry"):
        parse_elf64(zero_entry_bytes, allow_zero_device_entry=False)
    zero_info = parse_elf64(zero_entry_bytes, allow_zero_device_entry=True)
    assert zero_info.entry == 0x0 and zero_info.kind is ElfKind.DEVICE

    # Host AArch64 and x86_64 shared objects classify cleanly as host_fat
    for mach in (183, 62):
        so_bytes = _build_host_so(machine=mach)
        assert classify_elf64_target(so_bytes) == "host_fat"
        so_info = parse_elf64(so_bytes)
        assert so_info.kind is ElfKind.HOST
        assert so_info.machine == mach
        assert any(seg.kind == 2 for seg in so_info.segments)


@pytest.mark.tier0
def test_parse_elf64_rejects_corrupt_and_truncated_inputs() -> None:
    assert peek_elf64_header(b"\x7fELF") is None
    with pytest.raises(ValueError):
        classify_elf64_target(b"not an elf")
    with pytest.raises(ValueError):
        parse_elf64(b"not an elf" * 20)
    valid = _build_device_elf()
    with pytest.raises(ValueError):
        parse_elf64(valid[: len(valid) - 16])
    # Corrupt e_machine (unsupported architecture) must fail closed.
    corrupt_machine = bytearray(valid)
    struct.pack_into("<H", corrupt_machine, 18, 0xFFFF)
    with pytest.raises(ValueError):
        parse_elf64(bytes(corrupt_machine))
