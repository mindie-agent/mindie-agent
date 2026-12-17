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
import os
import re
import shlex
import shutil
import struct
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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

    def __post_init__(self) -> None:
        if self.source.suffix != ".asc" or not self.sdk.strip() or not isinstance(self.mode, BuildMode):
            raise ValueError("expected an Ascend C source, SDK identity and explicit build mode")
        if any(not re.fullmatch(r"[A-Za-z_]\w*(?:=.*)?", macro, re.ASCII) for macro in self.macros):
            raise ValueError("invalid compiler definition")
        if any(flag not in {"-O0", "-O1", "-O2", "-O3", "-g", "--cce-disable-vf-stack-reserved-ubuf"}
               for flag in self.flags):
            raise ValueError("unsupported external compiler flag")
        validate_entries(tuple(_METADATA + name for name in self.entries), self.entries)

    @property
    def compile_flags(self) -> tuple[str, ...]:
        return (
            "--npu-arch=dav-3510", "--cce-aicore-only", "-std=c++20", "-O2",
            "-mllvm", "-cce-aicore-dcpreload-args=false",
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
    completed = run_owned(ProcessSpec(argv, deadline, cwd=cwd, max_capture_bytes=128 * 1024 * 1024))
    if completed.timed_out:
        raise TimeoutError(f"{argv[0]} exceeded the build deadline")
    if (completed.outcome is not OutcomeState.SUCCEEDED or completed.exit_code != 0 or completed.output_errors
            or completed.stdout_truncated or completed.stderr_truncated):
        raise RuntimeError(f"{argv[0]} failed or truncated output: {completed.stderr[-4096:].decode(errors='replace')}")
    return completed.stdout


def _tool(name: str, cwd: Path, deadline: Deadline) -> tuple[str, str]:
    executable = shutil.which(name)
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
    cache = root.absolute() / request.mode.value
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(cache)
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as private:
        result = stage_build(request, Path(private), Deadline.from_timeout(timeout_s))
        if result.cache_hit:
            return result
        return publish(result.directory, cache, result.artifact)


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
    warm_ms: float
    findings: tuple[Diagnostic, ...]


def parse_clangd(log: str, *, cold_ms: float, warm_ms: float) -> ClangDiagnostics:
    """Parse optional compiler-format diagnostics. Empty output is not proof of safety."""
    import math

    if not all(math.isfinite(t) and t >= 0 for t in (cold_ms, warm_ms)):
        raise ValueError("expected measured cold and warm times")
    findings = []
    for row in log.splitlines():
        m = re.fullmatch(r"(.+):(\d+):(\d+): (warning|note|error|fatal error): (.+)", row)
        if m:
            findings.append(Diagnostic(m[1], int(m[2]), int(m[3]), m[4], m[5]))
    return ClangDiagnostics(cold_ms, warm_ms, tuple(findings))
