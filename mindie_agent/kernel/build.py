# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Direct-ELF inspection, reproducible compiler inputs and immutable cache publication."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    UINT64_MAX,
    BuildArtifact,
    BuildMode,
    ElfKind,
    FieldKind,
    ParameterABI,
    require_sha256,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned

_DEVICE_MACHINE = 0x1029
_ELF = struct.Struct("<16sHHIQQQIHHHHHH")
_PROGRAM = struct.Struct("<IIQQQQQQ")
_SECTION = struct.Struct("<IIQQQQIIQQ")
_METADATA = ".ascend.meta."
_MAX_ELF_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Section:
    name: str
    kind: int
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class ElfInfo:
    kind: ElfKind
    machine: int
    sections: tuple[Section, ...]
    load_segments: int

    @property
    def metadata(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sections if s.name.startswith(_METADATA))


def _extent(offset: int, size: int, limit: int, label: str) -> None:
    if offset > limit or size > limit - offset:
        raise ValueError(f"ELF {label} out of bounds")


def parse_elf64(data: bytes) -> ElfInfo:
    """Parse little-endian ELF64, rejecting unsupported extended indices explicitly."""
    _extent(0, _ELF.size, len(data), "header")
    ident, typ, machine, version, entry, phoff, shoff, _, size, ps, pn, ss, sn, si = _ELF.unpack_from(data)
    if ident[:7] != b"\x7fELF\x02\x01\x01" or version != 1 or size != _ELF.size:
        raise ValueError("invalid ELF64 header or byte order")
    if typ == 1 and machine in (_DEVICE_MACHINE, 62, 183):
        kind = ElfKind.RELOCATABLE
    elif typ == 2 and machine == _DEVICE_MACHINE:
        kind = ElfKind.DEVICE
    elif typ == 3 and machine in (62, 183):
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
    loads = []
    dynamic = []
    for i in range(pn):
        ptype, flags, offset, va, _, filesz, memsz, align = _PROGRAM.unpack_from(data, phoff + i * ps)
        _extent(offset, filesz, len(data), "segment")
        _extent(va, memsz, UINT64_MAX, "virtual segment")
        if align & (align - 1) or (ptype in (1, 2) and filesz > memsz):
            raise ValueError("invalid program header alignment or size")
        if ptype == 1 and filesz:
            loads.append((offset, offset + filesz, va, flags))
        elif ptype == 2:
            if not filesz:
                raise ValueError("empty PT_DYNAMIC")
            dynamic.append((offset, filesz, va))
    if kind is ElfKind.RELOCATABLE and pn:
        raise ValueError("relocatable has program headers")
    if kind is not ElfKind.RELOCATABLE and not loads:
        raise ValueError("linked ELF missing PT_LOAD")
    if (kind is ElfKind.DEVICE and dynamic) or (kind is ElfKind.HOST and len(dynamic) != 1):
        raise ValueError("unexpected PT_DYNAMIC configuration")
    for offset, filesz, va in dynamic:
        if not any(a <= offset and offset + filesz <= b and va == v + offset - a for a, b, v, _ in loads):
            raise ValueError("PT_DYNAMIC outside PT_LOAD")
    if kind is ElfKind.DEVICE and not any(va <= entry < va + end - start and flags & 1 for start, end, va, flags in loads):
        raise ValueError("device entry outside executable PT_LOAD")
    if any(_SECTION.unpack_from(data, shoff)):
        raise ValueError("invalid null section")
    tab = _SECTION.unpack_from(data, shoff + si * ss)
    origin, length = tab[4:6]
    _extent(origin, length, len(data), "section name string table")
    if tab[1] != 3 or not length or data[origin] or data[origin + length - 1]:
        raise ValueError("invalid ELF section name string table")
    sections = []
    ranges = []
    executable = False
    for i in range(1, sn):
        name, stype, flags, va, offset, n, link, _, align, stride = _SECTION.unpack_from(data, shoff + i * ss)
        if name >= length or link >= sn or (align & (align - 1)) or (stride and n % stride):
            raise ValueError("invalid section name, link, alignment or stride")
        stop = data.find(b"\0", origin + name, min(origin + length, origin + name + 4096))
        if stop < 0:
            raise ValueError("unterminated or overlong section name")
        label = data[origin + name:stop].decode("ascii")
        _extent(va, n, UINT64_MAX, "section address")
        if stype != 8:  # SHT_NOBITS has no file payload.
            _extent(offset, n, len(data), "section")
            if n:
                ranges.append((offset, offset + n))
            if n and (offset < size or max(shoff, offset) < min(shoff + ss * sn, offset + n)
                      or (pn and max(phoff, offset) < min(phoff + ps * pn, offset + n))):
                raise ValueError("section overlaps ELF header or table")
        if stype == 3 and (not n or data[offset] or data[offset + n - 1]):
            raise ValueError("invalid ELF string table")
        if stype in (2, 11) and (
            not link or stride != 24 or _SECTION.unpack_from(data, shoff + link * ss)[1] != 3
        ):
            raise ValueError("invalid symbol table or string table link")
        if label.startswith(_METADATA) and (stype != 7 or not n):
            raise ValueError("entry metadata must be a nonempty NOTE")
        if stype == 1 and flags & 4 and n and kind is ElfKind.DEVICE:
            if not flags & 2:
                raise ValueError("device code lacks allocation flag")
            if not any(a <= offset and offset + n <= b and va == v + offset - a and perm & 1
                       for a, b, v, perm in loads):
                raise ValueError("executable section outside PT_LOAD")
            executable = True
        sections.append(Section(label, stype, offset, n))
    ranges.sort()
    if any(start < prior_end for (_, prior_end), (start, _) in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("overlapping ELF sections")
    if kind is ElfKind.DEVICE and not executable:
        raise ValueError("device ELF contains no executable code")
    return ElfInfo(kind, machine, tuple(sections), len(loads))


def validate_entries(metadata: Sequence[str], entries: Sequence[str]) -> tuple[str, ...]:
    """Match the complete expected manifest. Suffixes are reserved for MIX subentries."""
    if not entries or len(set(entries)) != len(entries) or len(set(metadata)) != len(metadata):
        raise ValueError("empty or ambiguous entry manifest")
    available = set(metadata)
    mixes: list[str] = []
    for entry in entries:
        if not re.fullmatch(r"[A-Za-z_]\w*", entry, re.ASCII) or entry.endswith(("_mix_aic", "_mix_aiv")):
            raise ValueError("ambiguous or invalid logical entry")
        label = _METADATA + entry
        pair = {label + "_mix_aic", label + "_mix_aiv"}
        if label in available:
            if pair & available:
                raise ValueError("ambiguous single and MIX metadata")
            available.remove(label)
        elif pair <= available:
            available.difference_update(pair)
            mixes.append(entry)
        else:
            raise ValueError(f"missing entry or incomplete MIX pair: {entry}")
    if available:
        raise ValueError(f"unknown entry metadata: {sorted(available)}")
    return tuple(mixes)


def _validate_abi(payload: bytes, abi: ParameterABI) -> None:
    """CANN 9.3 kernel-info and argument TLVs. Refuse unknown parameter layouts."""
    cursor = 0
    info = []
    fields = []
    while cursor < len(payload):
        _extent(cursor, 4, len(payload), "metadata TLV")
        tag, length = struct.unpack_from("<HH", payload, cursor)
        cursor += 4
        _extent(cursor, length, len(payload), "metadata payload")
        if tag == 0x10:
            if length != 12:
                raise ValueError("unknown kernel ABI info")
            info.append(struct.unpack_from("<II", payload, cursor))
        if tag == 0x11:
            if length != 36:
                raise ValueError("unknown argument ABI info")
            fields.append(struct.unpack_from("<IIIHH", payload, cursor + 4))
        cursor += length
    expected = [
        (i, f.offset, f.size, f.alignment, 2 if f.kind is FieldKind.POINTER else 1)
        for i, f in enumerate(abi.fields)
    ]
    if info != [(len(abi.fields), abi.size)] or fields != expected:
        raise ValueError("device parameter ABI mismatch")


def validate_device_elf(data: bytes, entries: Sequence[str], abi: ParameterABI | None = None) -> ElfInfo:
    info = parse_elf64(data)
    if info.kind is not ElfKind.DEVICE:
        raise ValueError("a linked device ET_EXEC is required")
    validate_entries(info.metadata, entries)
    if abi is not None:
        for s in info.sections:
            if s.name.startswith(_METADATA):
                _validate_abi(data[s.offset:s.offset + s.size], abi)
    return info


class BuildKind(StrEnum):
    DEVICE_ELF = "device_elf"
    SHARED_LIB = "shared_lib"


class PipeAblationKind(StrEnum):
    NONE = "none"
    DROP_MTE2 = "drop_mte2"
    DROP_CUBE = "drop_cube"
    DROP_FIXPIPE = "drop_fixpipe"
    DROP_VEC = "drop_vec"
    DROP_MTE3 = "drop_mte3"

    @property
    def macro(self) -> str | None:
        return _PIPE_ABLATION_MACROS[self]


_PIPE_ABLATION_MACROS: dict[PipeAblationKind, str | None] = {
    PipeAblationKind.NONE: None,
    PipeAblationKind.DROP_MTE2: "MINDIE_DROP_PIPE_MTE2=1",
    PipeAblationKind.DROP_CUBE: "MINDIE_DROP_PIPE_CUBE=1",
    PipeAblationKind.DROP_FIXPIPE: "MINDIE_DROP_PIPE_FIXPIPE=1",
    PipeAblationKind.DROP_VEC: "MINDIE_DROP_PIPE_VEC=1",
    PipeAblationKind.DROP_MTE3: "MINDIE_DROP_PIPE_MTE3=1",
}
_PIPE_ABLATION_PREFIX = "MINDIE_DROP_PIPE_"

_ALLOWED_STANDALONE_FLAGS = frozenset({
    "-O0",
    "-O1",
    "-O2",
    "-O3",
    "-g",
    "-lineinfo",
    "--cce-disable-vf-stack-reserved-ubuf",
    "-fPIC",
    "-shared",
    "--npu-arch=dav-3510",
    "--npu-arch=dav-c220",
    "--cce-aicore-arch=dav-3510",
    "--cce-aicore-arch=dav-c220",
    "--cce-aicore-only",
    "-std=c++17",
    "-std=c++20",
})
_ALLOWED_MLLVM_FLAGS = frozenset({
    "-cce-aicore-sync-bar-all=false",
    "-cce-aicore-sync-bar-all=true",
    "-simplifycfg-hoist-common=false",
    "-simplifycfg-hoist-common=true",
    "-cce-aicore-merge-function=false",
    "-cce-aicore-merge-function=true",
    "-cce-aicore-dcpreload-args=false",
    "-cce-aicore-dcpreload-args=true",
})
_ALLOWED_X_LANGS = frozenset({"asc", "cce", "c++"})


def _validate_macros(macros: Sequence[str]) -> None:
    if any(not re.fullmatch(r"[A-Za-z_]\w*(?:=[^\r\n\x00]*)?", macro, re.ASCII) for macro in macros):
        raise ValueError("invalid compiler definition")


def _validate_flags(flags: Sequence[str]) -> None:
    idx = 0
    total = len(flags)
    while idx < total:
        flag = flags[idx]
        if flag == "-mllvm":
            if idx + 1 >= total or flags[idx + 1] not in _ALLOWED_MLLVM_FLAGS:
                raise ValueError("unsupported external compiler flag")
            idx += 2
        elif flag == "-x":
            if idx + 1 >= total or flags[idx + 1] not in _ALLOWED_X_LANGS:
                raise ValueError("unsupported external compiler flag")
            idx += 2
        elif flag in _ALLOWED_STANDALONE_FLAGS:
            idx += 1
        else:
            raise ValueError("unsupported external compiler flag")


@dataclass(frozen=True, slots=True)
class BuildRequest:
    source: Path
    entries: tuple[str, ...]
    abi: ParameterABI
    mode: BuildMode
    sdk: str
    includes: tuple[Path, ...] = ()
    macros: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    build_kind: BuildKind = BuildKind.DEVICE_ELF

    def __post_init__(self) -> None:
        if (self.source.suffix != ".asc" or not self.sdk.strip()
                or not isinstance(self.mode, BuildMode) or not isinstance(self.build_kind, BuildKind)):
            raise ValueError("expected an Ascend C source, SDK identity and explicit build mode")
        _validate_macros(self.macros)
        _validate_flags(self.flags)
        validate_entries(tuple(_METADATA + name for name in self.entries), self.entries)

    @property
    def compile_flags(self) -> tuple[str, ...]:
        has_arch = any(f.startswith(("--npu-arch=", "--cce-aicore-arch=")) for f in self.flags)
        arch = () if has_arch else ("--npu-arch=dav-3510",)
        if self.build_kind is BuildKind.SHARED_LIB:
            has_fpic = "-fPIC" in self.flags
            has_shared = "-shared" in self.flags
            return (
                *arch,
                "-std=c++20",
                "-O2",
                *(("-fPIC",) if not has_fpic else ()),
                *(("-shared",) if not has_shared else ()),
                *(f"-I{directory.absolute()}" for directory in self.includes),
                *(f"-D{macro}" for macro in self.macros),
                *self.flags,
                *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
            )
        has_device_only = "--cce-aicore-only" in self.flags
        return (
            *arch,
            *(("--cce-aicore-only",) if not has_device_only else ()),
            "-std=c++20",
            "-O2",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
            *(f"-I{directory.absolute()}" for directory in self.includes),
            *(f"-D{macro}" for macro in self.macros),
            *self.flags,
            *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
        )


_LINK = ("-m", "aicorelinux", "-Ttext", "0", "--no-mmap-output-file")
_ENV = (
    "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "COMPILER_PATH", "LIBRARY_PATH",
    "SOURCE_DATE_EPOCH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH", "SDKROOT",
)


@dataclass(frozen=True, slots=True)
class BuildInputs:
    source: Path
    preprocessed: bytes
    dependencies: tuple[Path, ...]
    compiler: str
    linker: str
    sdk: str
    abi_sha256: str
    mode: BuildMode
    compile_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    environment: tuple[tuple[str, str | None], ...]
    entries: tuple[str, ...]


def _framed_sha256(parts: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def _strings(items: Iterable[str]) -> bytes:
    return bytes.fromhex(_framed_sha256(s.encode() for s in items))


def _file_identity(path: Path) -> bytes:
    with path.open("rb") as f:
        content = hashlib.file_digest(f, "sha256").hexdigest()
    return _strings((str(path.absolute()), str(path.resolve(strict=True)), content))


def build_key(inputs: BuildInputs) -> str:
    """V1 deliberately preserves every path, including __FILE__ and include search roots."""
    require_sha256(inputs.abi_sha256)
    if not inputs.preprocessed or not inputs.dependencies or not all((inputs.compiler, inputs.linker, inputs.sdk)):
        raise ValueError("controlled preprocessing and resolved dependencies required")
    return _framed_sha256((
        b"mindie.direct-elf/1",
        _file_identity(inputs.source),
        inputs.preprocessed,
        bytes.fromhex(_framed_sha256(_file_identity(p) for p in inputs.dependencies)),
        _strings((inputs.compiler, inputs.linker, inputs.sdk, inputs.abi_sha256, inputs.mode.value)),
        _strings(inputs.compile_flags),
        _strings(inputs.link_flags),
        _strings(inputs.entries),
        bytes.fromhex(_framed_sha256(_strings((k,) if v is None else (k, v)) for k, v in inputs.environment)),
    ))


def read_depfile(text: str, cwd: Path) -> tuple[Path, ...]:
    """Parse a single compiler-generated make rule with escaped paths."""
    text = text.replace("\\\r\n", "").replace("\\\n", "").strip()
    target, separator, deps = text.partition(":")
    if not target or not separator or "\n" in deps:
        raise ValueError("expected one compiler dependency rule")
    paths = tuple(cwd / s.replace("$$", "$") for s in shlex.split(deps))
    if not paths or not all(p.is_file() for p in paths):
        raise ValueError("empty or unresolved compiler dependencies")
    return paths


def _run(argv: tuple[str, ...], cwd: Path, deadline: Deadline) -> bytes:
    with tempfile.TemporaryDirectory(prefix="mindie-cc-tmp-") as cc_tmp:
        completed = run_owned(ProcessSpec(
            argv,
            deadline,
            cwd=cwd,
            env_overrides=(("TMPDIR", cc_tmp), ("TEMP", cc_tmp), ("TMP", cc_tmp)),
            max_capture_bytes=128 * 1024 * 1024,
        ))
    if completed.timed_out:
        raise TimeoutError(f"{argv[0]} exceeded the build deadline")
    if (completed.outcome is not OutcomeState.SUCCEEDED or completed.exit_code != 0 or completed.output_errors
            or completed.stdout_truncated or completed.stderr_truncated):
        raise RuntimeError(f"{argv[0]} failed or truncated output: {completed.stderr[-4096:].decode(errors='replace')}")
    return completed.stdout


def _resolve_cann_executable(name: str) -> str | None:
    """Resolve compiler/linker from PATH first, then standard Ascend CANN install roots."""
    found = shutil.which(name)
    if found is not None:
        return found
    roots: list[Path] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(Path(val))
    ascend_root = Path("/usr/local/Ascend")
    if ascend_root.is_dir():
        for fixed in ("cann", "ascend-toolkit/latest"):
            cand_root = ascend_root / fixed
            if cand_root.is_dir():
                roots.append(cand_root)
        for child in sorted(ascend_root.glob("cann-*"), reverse=True):
            if child.is_dir():
                roots.append(child)
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for rel in ("bin", "tools/bisheng_compiler/bin"):
            candidate = root / rel / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


_INVALID_SDK_TOKENS = frozenset({"", "latest", "unknown", "cann", "cann-unknown"})
_SDK_METADATA_RELPATHS = (
    Path("ascend_toolkit_install.info"),
    Path("aarch64-linux") / "ascend_toolkit_install.info",
    Path("x86_64-linux") / "ascend_toolkit_install.info",
    Path("compiler") / "version.info",
    Path("version.info"),
    Path("runtime") / "version.info",
)


def _normalize_sdk_version(raw: str, *, prefix: str = "cann-") -> str | None:
    token = raw.strip().strip('"').strip("'")
    if token.lower() in _INVALID_SDK_TOKENS or not re.search(r"\d", token):
        return None
    if token.lower().startswith(("cann-", "bisheng-")):
        return token
    return f"{prefix}{token}"


def _parse_version_info_file(path: Path) -> str | None:
    if not path.is_file() or not os.access(path, os.R_OK):
        return None
    raw = safe_read_bounded(path, root=path.parent, max_bytes=65536).data
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" in stripped:
            key, _, val = stripped.partition("=")
            if key.strip().lower() == "version":
                normalized = _normalize_sdk_version(val)
                if normalized is not None:
                    return normalized
        elif ":" in stripped:
            key, _, val = stripped.partition(":")
            if key.strip().lower().endswith("version"):
                normalized = _normalize_sdk_version(val)
                if normalized is not None:
                    return normalized
    return None


def _version_from_install_root(root: Path) -> str | None:
    if not root.is_dir():
        return None
    for rel in _SDK_METADATA_RELPATHS:
        found = _parse_version_info_file(root / rel)
        if found is not None:
            return found
    return None


def _version_from_compiler_stdout(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        ver_match = re.search(r"version\s+([0-9][0-9A-Za-z._-]*)", stripped, re.IGNORECASE)
        if ver_match:
            ver = ver_match.group(1)
            commit_match = re.search(r"clang-([0-9a-fA-F]{7,16})", stripped)
            tag = f"{ver}-{commit_match.group(1)}" if commit_match else ver
            return _normalize_sdk_version(tag, prefix="bisheng-")
        num_match = re.search(r"\b(\d+\.\d+(?:\.[0-9A-Za-z]+)*)\b", stripped)
        if num_match:
            return _normalize_sdk_version(num_match.group(1), prefix="bisheng-")
    return None


def detect_sdk_identity(*, compiler: str = "bisheng", timeout_s: float = 10.0) -> str:
    """Resolve versioned CANN SDK identity from the active bisheng install or version metadata."""
    executable = _resolve_cann_executable(compiler)
    if executable is None:
        direct = Path(compiler)
        if direct.is_file() and os.access(direct, os.X_OK):
            executable = str(direct.absolute())

    if executable is not None:
        resolved_bin = Path(executable).resolve()
        ancestors = tuple(resolved_bin.parents)[:4]
        for ancestor in ancestors:
            if ancestor == ancestor.parent:
                break
            found = _version_from_install_root(ancestor)
            if found is not None:
                return found
        version_bytes = _run(
            (str(Path(executable).absolute()), "--version"),
            resolved_bin.parent,
            Deadline.from_timeout(timeout_s),
        )
        parsed = _version_from_compiler_stdout(version_bytes.decode("utf-8", errors="replace"))
        if parsed is not None:
            return parsed

    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key, "").strip()
        if not val:
            continue
        found = _version_from_install_root(Path(val).resolve())
        if found is not None:
            return found

    raise ValueError(
        "unable to determine versioned CANN SDK identity from bisheng installation or version.info; "
        "pass --sdk explicitly"
    )


def _tool(name: str, cwd: Path, deadline: Deadline) -> tuple[str, str]:
    executable = _resolve_cann_executable(name)
    if executable is None:
        raise FileNotFoundError(f"missing compiler tool: {name}")
    # Keep argv[0] even when the installed driver is a symlink (ld.lld -> lld).
    path = Path(executable).absolute()
    version = _run((str(path), "--version"), cwd, deadline).decode().strip()
    if not version:
        raise ValueError(f"no tool version from {path}")
    return str(path), _framed_sha256((_file_identity(path), version.encode()))


@dataclass(frozen=True, slots=True)
class BuildResult:
    artifact: BuildArtifact
    directory: Path
    cache_hit: bool

    @property
    def elf(self) -> Path:
        return self.directory / "kernel.elf"


def _read(path: Path, limit: int) -> bytes:
    result = safe_read_bounded(path, root=path.parent, max_bytes=limit)
    if result.truncated:
        raise ValueError(f"oversized build input: {path}")
    return result.data


def _private(path: Path) -> None:
    st = path.stat()
    if path.is_symlink() or st.st_mode & 0o022 or (os.name == "posix" and st.st_uid != os.getuid()):
        raise ValueError(f"untrusted cache publisher or permissions: {path}")


def _check_stage(stage: Path, cache: Path) -> None:
    """The leased and synchronous paths must use the same publisher boundary."""
    _private(cache)
    if stage.parent.resolve() != cache.resolve() or not stage.name.startswith(".stage-"):
        raise ValueError("publication requires a private sibling directory")
    _private(stage)
    if not stage.is_dir() or stage.stat().st_mode & 0o077:
        raise ValueError("build directory must be private")


def discard_stage(stage: Path, cache: Path) -> None:
    """Retire only an owned stage after a verified hit or a lost publication race."""
    _check_stage(stage, cache)
    shutil.rmtree(stage)


def read_artifact(directory: Path, key: str) -> BuildArtifact:
    require_sha256(key)
    manifest = directory / "manifest.json"
    elf = directory / "kernel.elf"
    for path in (directory, manifest, elf):
        _private(path)
    artifact = KERNEL_CODEC.loads(_read(manifest, 1 << 20), expect=BuildArtifact)
    if not isinstance(artifact, BuildArtifact) or artifact.build_key != key:
        raise ValueError("cache build key mismatch")
    data = _read(elf, _MAX_ELF_BYTES)
    if hashlib.sha256(data).hexdigest() != artifact.artifact_sha256:
        raise ValueError("cache artifact digest mismatch")
    validate_device_elf(data, artifact.entries, artifact.abi)
    return artifact


def publish(stage: Path, cache: Path, artifact: BuildArtifact) -> BuildResult:
    """Publish only a completed private directory on the cache filesystem.

    The owner waits for child exit and output drain. A compile-lease coordinator
    additionally verifies release before it calls this function.
    """
    _check_stage(stage, cache)
    if any(p.name not in {"manifest.json", "kernel.elf", "unit.d"} or not p.is_file() or p.is_symlink()
           for p in stage.iterdir()):
        raise ValueError("unexpected file in staged artifact")
    if read_artifact(stage, artifact.build_key) != artifact:
        raise ValueError("staged manifest mismatch")
    target = cache / artifact.build_key
    try:
        stage.rename(target)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        if read_artifact(target, artifact.build_key) != artifact:
            raise ValueError("non-deterministic artifact for identical build inputs") from exc
        return BuildResult(artifact, target, True)
    return BuildResult(artifact, target, False)


def _preprocess(
    request: BuildRequest, stage: Path, compiler: str, compiler_id: str, linker_id: str, deadline: Deadline,
) -> str:
    source = request.source.absolute()
    dep = stage / "expanded.d"
    output = _run((compiler, *request.compile_flags, "-E", "-MD", "-MF", str(dep), "-MT", "kernel",
                   str(source)), source.parent, deadline)
    resolved = read_depfile(dep.read_text(encoding="utf-8"), source.parent)
    return build_key(BuildInputs(
        source, output, resolved, compiler_id, linker_id, request.sdk, request.abi.digest, request.mode,
        request.compile_flags, _LINK, tuple((k, os.environ.get(k)) for k in _ENV), request.entries,
    ))


def stage_build(request: BuildRequest, stage: Path, deadline: Deadline) -> BuildResult:
    """Run inside a private directory, leaving publication to the job owner."""
    _check_stage(stage, stage.parent)
    if any(stage.iterdir()):
        raise ValueError("empty private build directory required")
    source = request.source.absolute()
    compiler, cc = _tool("bisheng", stage, deadline)
    linker, ld = _tool("ld.lld", stage, deadline)
    key = _preprocess(request, stage, compiler, cc, ld, deadline)
    target = stage.parent / key
    if target.exists():
        cached = read_artifact(target, key)
        if (cached.entries, cached.abi, cached.mode) != (request.entries, request.abi, request.mode):
            raise ValueError("cached manifest differs from request")
        return BuildResult(cached, target, True)
    obj, dep = stage / "unit.o", stage / "unit.d"
    _run((compiler, *request.compile_flags, "-MD", "-MF", str(dep), "-MT", "kernel", str(source),
          "-o", str(obj)), source.parent, deadline)
    unit = parse_elf64(_read(obj, _MAX_ELF_BYTES))
    if unit.kind is not ElfKind.RELOCATABLE or unit.machine != _DEVICE_MACHINE:
        raise ValueError("compiler failed to emit a relocatable object")
    elf = stage / "kernel.elf"
    _run((linker, *_LINK, str(obj), "-o", str(elf)), stage, deadline)
    if (_preprocess(request, stage, compiler, cc, ld, deadline) != key
            or read_depfile(dep.read_text(encoding="utf-8"), source.parent)
            != read_depfile((stage / "expanded.d").read_text(encoding="utf-8"), source.parent)):
        raise ValueError("compiler inputs changed during build")
    data = _read(elf, _MAX_ELF_BYTES)
    validate_device_elf(data, request.entries, request.abi)
    artifact = BuildArtifact(key, hashlib.sha256(data).hexdigest(), request.entries, request.abi, request.mode)
    (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(artifact))
    obj.unlink()
    (stage / "expanded.d").unlink()
    return BuildResult(artifact, stage, False)


def compile_device(request: BuildRequest, root: Path, *, timeout_s: float = 60) -> BuildResult:
    """Synchronous target-local path. Leased jobs use stage_build then a separate publish."""
    if request.build_kind is not BuildKind.DEVICE_ELF:
        raise ValueError("compile_device requires BuildKind.DEVICE_ELF; use compile_shared_lib for SHARED_LIB")
    cache = root.absolute() / request.mode.value
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(cache)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as private:
        result = stage_build(request, Path(private), Deadline.from_timeout(timeout_s))
        if result.cache_hit:
            return result
        return publish(result.directory, cache, result.artifact)


@dataclass(frozen=True, slots=True)
class SharedLibRequest:
    source: Path
    sdk: str
    mode: BuildMode = BuildMode.RELEASE
    includes: tuple[Path, ...] = ()
    macros: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.source.suffix not in {".asc", ".cpp", ".cc"}
                or not self.sdk.strip() or not isinstance(self.mode, BuildMode)):
            raise ValueError("expected an Ascend C or C++ source, SDK identity and explicit build mode")
        _validate_macros(self.macros)
        _validate_flags(self.flags)
        if "--cce-aicore-only" in self.flags:
            raise ValueError("shared library compilation cannot use --cce-aicore-only")

    @property
    def preprocess_flags(self) -> tuple[str, ...]:
        has_arch = any(f.startswith(("--npu-arch=", "--cce-aicore-arch=")) for f in self.flags)
        has_std = any(f.startswith("-std=") for f in self.flags)
        has_fpic = "-fPIC" in self.flags
        cleaned = tuple(f for f in self.flags if f != "-shared")
        return (
            *(("--npu-arch=dav-3510",) if not has_arch else ()),
            *(("-std=c++20",) if not has_std else ()),
            "-O2",
            *(("-fPIC",) if not has_fpic else ()),
            *(f"-I{directory.absolute()}" for directory in self.includes),
            *(f"-D{macro}" for macro in self.macros),
            *cleaned,
            *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
        )

    @property
    def compile_flags(self) -> tuple[str, ...]:
        return (*self.preprocess_flags, "-shared")


@dataclass(frozen=True, slots=True)
class SharedLibArtifact:
    build_key: str
    artifact_sha256: str
    mode: BuildMode
    sdk: str

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)
        if not isinstance(self.mode, BuildMode) or not self.sdk.strip() or self.build_key == self.artifact_sha256:
            raise ValueError("distinct build and shared-library byte identities required")

    def to_bytes(self) -> bytes:
        doc = {
            "schema": "mindie.shared-lib-artifact/1",
            "build_key": self.build_key,
            "artifact_sha256": self.artifact_sha256,
            "mode": self.mode.value,
            "sdk": self.sdk,
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> SharedLibArtifact:
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != "mindie.shared-lib-artifact/1":
            raise ValueError("invalid shared-library manifest schema")
        return cls(
            build_key=str(doc["build_key"]),
            artifact_sha256=str(doc["artifact_sha256"]),
            mode=BuildMode(str(doc["mode"])),
            sdk=str(doc["sdk"]),
        )


@dataclass(frozen=True, slots=True)
class SharedLibBuildResult:
    artifact: SharedLibArtifact
    directory: Path
    cache_hit: bool

    @property
    def library(self) -> Path:
        return self.directory / "kernel.so"


def read_shared_lib_artifact(directory: Path, key: str) -> SharedLibArtifact:
    require_sha256(key)
    manifest = directory / "manifest.json"
    lib = directory / "kernel.so"
    for path in (directory, manifest, lib):
        _private(path)
    artifact = SharedLibArtifact.from_bytes(_read(manifest, 1 << 20))
    if artifact.build_key != key:
        raise ValueError("cache build key mismatch")
    data = _read(lib, _MAX_ELF_BYTES)
    if hashlib.sha256(data).hexdigest() != artifact.artifact_sha256:
        raise ValueError("cache artifact digest mismatch")
    info = parse_elf64(data)
    if info.kind is not ElfKind.HOST:
        raise ValueError("a linked host ET_DYN shared library is required")
    return artifact


def publish_shared_lib(stage: Path, cache: Path, artifact: SharedLibArtifact) -> SharedLibBuildResult:
    """Atomically publish a validated private shared-library stage into the cache."""
    _check_stage(stage, cache)
    if any(p.name not in {"manifest.json", "kernel.so", "unit.d"} or not p.is_file() or p.is_symlink()
           for p in stage.iterdir()):
        raise ValueError("unexpected file in staged shared-library artifact")
    if read_shared_lib_artifact(stage, artifact.build_key) != artifact:
        raise ValueError("staged shared-library manifest mismatch")
    target = cache / artifact.build_key
    try:
        stage.rename(target)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        if read_shared_lib_artifact(target, artifact.build_key) != artifact:
            raise ValueError("non-deterministic shared library for identical build inputs") from exc
        return SharedLibBuildResult(artifact, target, True)
    return SharedLibBuildResult(artifact, target, False)


def _shared_lib_build_key(
    request: SharedLibRequest,
    preprocessed: bytes,
    dependencies: tuple[Path, ...],
    compiler_id: str,
    environment: tuple[tuple[str, str | None], ...],
) -> str:
    if not preprocessed or not dependencies or not compiler_id:
        raise ValueError("controlled preprocessing and resolved dependencies required")
    return _framed_sha256((
        b"mindie.shared-lib/1",
        _file_identity(request.source),
        preprocessed,
        bytes.fromhex(_framed_sha256(_file_identity(p) for p in dependencies)),
        _strings((compiler_id, request.sdk, request.mode.value)),
        _strings(request.compile_flags),
        bytes.fromhex(_framed_sha256(_strings((k,) if v is None else (k, v)) for k, v in environment)),
    ))


def _preprocess_shared_lib(
    request: SharedLibRequest,
    stage: Path,
    compiler: str,
    compiler_id: str,
    deadline: Deadline,
) -> tuple[str, tuple[Path, ...], tuple[Path, ...]]:
    source = request.source.absolute()
    dep = stage / "expanded.d"
    output = _run(
        (compiler, *request.preprocess_flags, "-E", "-MD", "-MF", str(dep), "-MT", "kernel", str(source)),
        source.parent,
        deadline,
    )
    resolved = read_depfile(dep.read_text(encoding="utf-8"), source.parent)
    all_deps: tuple[Path, ...] = resolved
    expected_compile_deps: tuple[Path, ...] = resolved
    preprocessed = output
    # Dual-side bisheng -shared compilation of .asc writes the host-pass depfile to unit.d.
    if Path(compiler).name == "bisheng" and request.source.suffix == ".asc":
        host_dep = stage / "expanded_host.d"
        host_output = _run(
            (
                compiler,
                *request.preprocess_flags,
                "--cce-host-only",
                "-E",
                "-MD",
                "-MF",
                str(host_dep),
                "-MT",
                "kernel",
                str(source),
            ),
            source.parent,
            deadline,
        )
        host_deps = read_depfile(host_dep.read_text(encoding="utf-8"), source.parent)
        preprocessed = bytes.fromhex(_framed_sha256((output, host_output)))
        all_deps = tuple(dict.fromkeys((*resolved, *host_deps)))
        expected_compile_deps = host_deps
    env = tuple((k, os.environ.get(k)) for k in _ENV)
    return _shared_lib_build_key(request, preprocessed, all_deps, compiler_id, env), all_deps, expected_compile_deps


def compile_shared_lib(
    request: SharedLibRequest | BuildRequest,
    root: Path,
    *,
    timeout_s: float = 120.0,
    compiler: str = "bisheng",
) -> SharedLibBuildResult:
    """Compile a bisheng -fPIC -shared .so library into a content-addressed atomic cache."""
    if isinstance(request, BuildRequest):
        req = SharedLibRequest(
            source=request.source,
            sdk=request.sdk,
            mode=request.mode,
            includes=request.includes,
            macros=request.macros,
            flags=tuple(f for f in request.flags if f != "--cce-aicore-only"),
        )
    else:
        req = request
    cache = root.absolute() / "shared_lib" / req.mode.value
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(cache)
    deadline = Deadline.from_timeout(timeout_s)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as private:
        stage = Path(private)
        _check_stage(stage, cache)
        cc_path, cc_id = _tool(compiler, stage, deadline)
        key, deps, _ = _preprocess_shared_lib(req, stage, cc_path, cc_id, deadline)
        target = cache / key
        if target.exists():
            cached = read_shared_lib_artifact(target, key)
            if (cached.mode, cached.sdk) != (req.mode, req.sdk):
                raise ValueError("cached shared-library manifest differs from request")
            return SharedLibBuildResult(cached, target, True)
        source = req.source.absolute()
        lib_out = stage / "kernel.so"
        dep_out = stage / "unit.d"
        _run(
            (cc_path, *req.compile_flags, "-MD", "-MF", str(dep_out), "-MT", "kernel", str(source), "-o", str(lib_out)),
            source.parent,
            deadline,
        )
        key2, deps2, expected_compile_deps2 = _preprocess_shared_lib(req, stage, cc_path, cc_id, deadline)
        compile_deps = read_depfile(dep_out.read_text(encoding="utf-8"), source.parent)
        if key2 != key or deps2 != deps or compile_deps != expected_compile_deps2:
            raise ValueError("compiler inputs changed during shared-library build")
        data = _read(lib_out, _MAX_ELF_BYTES)
        info = parse_elf64(data)
        if info.kind is not ElfKind.HOST:
            raise ValueError("compiler failed to emit a linked host ET_DYN shared library")
        artifact = SharedLibArtifact(key, hashlib.sha256(data).hexdigest(), req.mode, req.sdk)
        (stage / "manifest.json").write_bytes(artifact.to_bytes())
        (stage / "expanded.d").unlink()
        (stage / "expanded_host.d").unlink(missing_ok=True)
        return publish_shared_lib(stage, cache, artifact)


def ablation_request(request: BuildRequest, ablation: PipeAblationKind) -> BuildRequest:
    """Return a BuildRequest with the requested single-pipe ablation macro applied."""
    if not isinstance(ablation, PipeAblationKind):
        raise ValueError(f"unsupported pipe ablation kind: {ablation!r}")
    if any(m.startswith(_PIPE_ABLATION_PREFIX) for m in request.macros):
        raise ValueError("base request must not predefine MINDIE_DROP_PIPE_* macros")
    macro = ablation.macro
    if macro is None:
        return request
    return replace(request, macros=(*request.macros, macro))


@dataclass(frozen=True, slots=True)
class PipeAblationVariant:
    ablation: PipeAblationKind
    macro: str | None
    request: BuildRequest
    result: BuildResult


@dataclass(frozen=True, slots=True)
class PipeAblationMatrix:
    baseline: PipeAblationVariant
    variants: tuple[PipeAblationVariant, ...]

    def get(self, ablation: PipeAblationKind) -> PipeAblationVariant:
        for variant in self.variants:
            if variant.ablation is ablation:
                return variant
        raise KeyError(ablation)


def build_pipe_ablation_matrix(
    request: BuildRequest,
    root: Path,
    *,
    ablations: Sequence[PipeAblationKind] = (
        PipeAblationKind.DROP_MTE2,
        PipeAblationKind.DROP_CUBE,
        PipeAblationKind.DROP_FIXPIPE,
        PipeAblationKind.DROP_VEC,
        PipeAblationKind.DROP_MTE3,
    ),
    timeout_s: float = 60.0,
    builder: Callable[[BuildRequest, Path, float], BuildResult] | None = None,
) -> PipeAblationMatrix:
    """Build baseline plus selected single-pipe ablation variants into content-addressed cache entries."""
    build_fn = builder if builder is not None else (lambda req, out, t: compile_device(req, out, timeout_s=t))
    ordered: list[PipeAblationKind] = [PipeAblationKind.NONE]
    for kind in ablations:
        if not isinstance(kind, PipeAblationKind):
            raise ValueError(f"unsupported pipe ablation kind: {kind!r}")
        if kind not in ordered:
            ordered.append(kind)
    built: list[PipeAblationVariant] = []
    for kind in ordered:
        variant_req = ablation_request(request, kind)
        res = build_fn(variant_req, root, timeout_s)
        built.append(PipeAblationVariant(kind, kind.macro, variant_req, res))
    return PipeAblationMatrix(built[0], tuple(built))


@dataclass(frozen=True, slots=True)
class Diagnostic:
    path: str
    line: int
    column: int
    severity: str
    message: str


@dataclass(frozen=True, slots=True)
class ClangDiagnostics:
    cold_ms: float
    warm_ms: float | None
    findings: tuple[Diagnostic, ...]


def parse_clangd(log: str, *, cold_ms: float, warm_ms: float | None = None) -> ClangDiagnostics:
    """Parse optional compiler-format diagnostics. Empty output is not proof of safety."""
    import math

    if not (math.isfinite(cold_ms) and cold_ms >= 0):
        raise ValueError("expected measured cold_ms")
    if warm_ms is not None and not (math.isfinite(warm_ms) and warm_ms >= 0):
        raise ValueError("expected measured warm_ms")
    findings = []
    for row in log.splitlines():
        m = re.fullmatch(r"(.+):(\d+):(\d+): (warning|note|error|fatal error): (.+)", row)
        if m:
            findings.append(Diagnostic(m[1], int(m[2]), int(m[3]), m[4], m[5]))
    return ClangDiagnostics(cold_ms, warm_ms, tuple(findings))


def syntax_precheck(
    source: Path,
    includes: Sequence[Path] = (),
    macros: Sequence[str] = (),
    flags: Sequence[str] = (),
    *,
    compiler: str | None = None,
    timeout_s: float = 15.0,
    measure_warm: bool = False,
) -> ClangDiagnostics:
    """Run fast syntax-only validation via bisheng -fsyntax-only (or clangd-ascend if present)."""
    src = source.absolute()
    if not src.is_file():
        raise FileNotFoundError(f"missing source for syntax precheck: {src}")
    _validate_macros(macros)
    _validate_flags(flags)
    if compiler is not None:
        resolved = _resolve_cann_executable(compiler)
        if resolved is None:
            candidate = Path(compiler)
            if not candidate.is_file():
                raise FileNotFoundError(f"missing syntax precheck tool: {compiler}")
            resolved = str(candidate.absolute())
    else:
        resolved = _resolve_cann_executable("bisheng") or _resolve_cann_executable("clangd-ascend")
        if resolved is None:
            raise FileNotFoundError("missing syntax precheck tool: bisheng or clangd-ascend")
    tool_name = Path(resolved).name
    if tool_name.startswith("clangd"):
        argv: tuple[str, ...] = (resolved, f"--check={src}")
    elif tool_name == "bisheng":
        has_arch = any(f.startswith(("--npu-arch=", "--cce-aicore-arch=")) for f in flags)
        has_std = any(f.startswith("-std=") for f in flags)
        has_device_only = "--cce-aicore-only" in flags
        cleaned = tuple(f for f in flags if f != "-shared")
        argv = (
            resolved,
            *(("--npu-arch=dav-3510",) if not has_arch else ()),
            *(("--cce-aicore-only",) if not has_device_only and "-shared" not in flags else ()),
            *(("-std=c++20",) if not has_std else ()),
            "-fsyntax-only",
            *(f"-I{Path(d).absolute()}" for d in includes),
            *(f"-D{m}" for m in macros),
            *cleaned,
            str(src),
        )
    else:
        has_std = any(f.startswith("-std=") for f in flags)
        cleaned = tuple(f for f in flags if f not in {"-shared", "--cce-aicore-only"})
        argv = (
            resolved,
            *(("-std=c++20",) if not has_std else ()),
            "-fsyntax-only",
            *(f"-I{Path(d).absolute()}" for d in includes),
            *(f"-D{m}" for m in macros),
            *cleaned,
            str(src),
        )
    deadline = Deadline.from_timeout(timeout_s)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mindie-cc-tmp-") as cc_tmp:
        completed = run_owned(
            ProcessSpec(
                argv,
                deadline,
                cwd=src.parent,
                env_overrides=(("TMPDIR", cc_tmp), ("TEMP", cc_tmp), ("TMP", cc_tmp)),
                max_capture_bytes=16 * 1024 * 1024,
            )
        )
    cold_ms = (time.perf_counter() - t0) * 1000.0
    if completed.timed_out:
        raise TimeoutError(f"{tool_name} exceeded syntax precheck deadline")
    stderr_text = completed.stderr.decode("utf-8", errors="replace")
    stdout_text = completed.stdout.decode("utf-8", errors="replace")
    combined = stderr_text if stderr_text.strip() else stdout_text
    warm_ms: float | None = None
    if measure_warm:
        t1 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="mindie-cc-tmp-") as cc_tmp:
            warm_done = run_owned(
                ProcessSpec(
                    argv,
                    deadline,
                    cwd=src.parent,
                    env_overrides=(("TMPDIR", cc_tmp), ("TEMP", cc_tmp), ("TMP", cc_tmp)),
                    max_capture_bytes=16 * 1024 * 1024,
                )
            )
        warm_ms = (time.perf_counter() - t1) * 1000.0
        if warm_done.timed_out:
            raise TimeoutError(f"{tool_name} exceeded syntax precheck warm deadline")
    report = parse_clangd(combined, cold_ms=cold_ms, warm_ms=warm_ms)
    if completed.exit_code != 0 and not any(f.severity in {"error", "fatal error"} for f in report.findings):
        raise RuntimeError(f"{tool_name} syntax precheck failed ({completed.exit_code}): {combined[-2048:]}")
    return report
