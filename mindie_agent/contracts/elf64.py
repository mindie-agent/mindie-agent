# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib-only ELF64 structural contracts shared across core, kernel and debugger.

[Role] Hold immutable ELF64 section, segment, symbol and image descriptor records so
`core/elf64.py`, `kernel/build.py` and `debugger/exception_dump.py` share one canonical
vocabulary without introducing forbidden cross-engine edges.
[Invariants]
- Pure Python stdlib imports only; zero filesystem, subprocess, or network I/O.
- All records are `@dataclass(frozen=True, slots=True)` or `StrEnum`.
[Timeouts & Locks] Pure type declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = (
    "ASCEND_META_PREFIX",
    "DEVICE_ELF_MACHINE",
    "HOST_ELF_MACHINES",
    "ElfInfo",
    "ElfKind",
    "ElfProgramSegment",
    "ElfSection",
    "ElfSymbol",
)

DEVICE_ELF_MACHINE = 0x1029
HOST_ELF_MACHINES: frozenset[int] = frozenset({62, 183})
ASCEND_META_PREFIX = ".ascend.meta."


class ElfKind(StrEnum):
    """Supported ELF64 file classes for Ascend device objects and host containers."""

    RELOCATABLE = "ET_REL"
    DEVICE = "ET_EXEC"
    HOST = "ET_DYN"


@dataclass(frozen=True, slots=True)
class ElfProgramSegment:
    """One validated ELF64 program header entry."""

    kind: int
    flags: int
    offset: int
    vaddr: int
    filesz: int
    memsz: int
    align: int


@dataclass(frozen=True, slots=True)
class ElfSection:
    """One validated non-null ELF64 section header entry."""

    name: str
    kind: int
    offset: int
    size: int
    flags: int = 0
    addr: int = 0
    link: int = 0
    entsize: int = 0
    index: int = 0


@dataclass(frozen=True, slots=True)
class ElfSymbol:
    """One decoded ELF64 `.symtab` symbol entry."""

    name: str
    addr: int
    size: int
    bind: int
    sym_type: int
    shndx: int


@dataclass(frozen=True, slots=True)
class ElfInfo:
    """Parsed structural summary of a validated little-endian ELF64 binary."""

    kind: ElfKind
    machine: int
    sections: tuple[ElfSection, ...]
    load_segments: int
    entry: int = 0
    segments: tuple[ElfProgramSegment, ...] = ()

    @property
    def metadata(self) -> tuple[str, ...]:
        """Return Ascend entry metadata NOTE section names in section-table order."""
        return tuple(s.name for s in self.sections if s.name.startswith(ASCEND_META_PREFIX))
