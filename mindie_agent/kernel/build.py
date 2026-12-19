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
import importlib.util
import json
import os
import re
import shlex
import shutil
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.elf64 import (
    ASCEND_META_PREFIX as _METADATA,
)
from mindie_agent.contracts.elf64 import (
    DEVICE_ELF_MACHINE as _DEVICE_MACHINE,
)
from mindie_agent.contracts.elf64 import (
    ElfInfo,
    ElfKind,
)
from mindie_agent.contracts.kernel import (
    CANONICAL_SKU_PROFILES,
    CANONICAL_SKUS,
    CYCLE_TIMER_MACRO,
    DEBUG_TRACE_MACROS,
    KERNEL_CODEC,
    PIPE_ABLATION_MACRO_PREFIX,
    BuildArtifact,
    BuildMode,
    BuildPurpose,
    FieldKind,
    KernelBackend,
    ParameterABI,
    SkuHardwareProfile,
    SoftwareAvailabilityReport,
    TargetEnvironmentCapability,
    ToolAvailability,
    ToolProbeStatus,
    parse_unique_build_defines,
    require_canonical_sku,
    require_sha256,
    resolve_exact_sku_profile,
    validate_build_purpose_and_defines,
    validate_sku_arch_and_defines,
)
from mindie_agent.core.elf64 import (
    MAX_ELF_BYTES as _MAX_ELF_BYTES,
)
from mindie_agent.core.elf64 import (
    parse_elf64,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned


def _extent(offset: int, size: int, limit: int, label: str) -> None:
    if offset > limit or size > limit - offset:
        raise ValueError(f"ELF {label} out of bounds")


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
_PIPE_ABLATION_PREFIX = PIPE_ABLATION_MACRO_PREFIX

A5_NPU_ARCH = CANONICAL_SKU_PROFILES["Ascend950DT_9582"].npu_arch
A3_NPU_ARCH = CANONICAL_SKU_PROFILES["Ascend910_9382"].npu_arch

_CYCLE_TIMER_MACRO = CYCLE_TIMER_MACRO
_DEBUG_TRACE_MACROS = DEBUG_TRACE_MACROS
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(?:"([^"\n]+)"|<([^>\n]+)>)', re.MULTILINE)
_MAX_TRANSITIVE_INCLUDES = 256
_MAX_INCLUDE_FILE_BYTES = 4 * 1024 * 1024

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


def _validate_unique_macros(macros: Sequence[str], constexpr_defines: Sequence[str] = ()) -> dict[str, str]:
    """Validate macro syntax and reject duplicate or conflicting macro definitions across inputs."""
    return parse_unique_build_defines(macros, constexpr_defines)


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


def validate_sku_build_flags(
    sku: str,
    flags: Sequence[str],
    macros: Sequence[str] = (),
    constexpr_defines: Sequence[str] = (),
) -> SkuHardwareProfile:
    """Validate canonical SKU against all arch flags and MINDIE_TARGET_ARCH_* macros."""
    _validate_flags(flags)
    profile = validate_sku_arch_and_defines(sku, flags, macros, constexpr_defines)
    assert profile is not None
    return profile


def resolve_build_purpose(
    mode: BuildMode,
    purpose: BuildPurpose | None,
    macros: Sequence[str] = (),
    flags: Sequence[str] = (),
    constexpr_defines: Sequence[str] = (),
) -> tuple[BuildPurpose, tuple[str, ...]]:
    """Resolve and validate artifact BuildPurpose against mode, macros, and compiler flags."""
    return validate_build_purpose_and_defines(mode, purpose, macros, flags, constexpr_defines)


def debug_trace_build_request(request: BuildRequest) -> BuildRequest:
    """Return a validated ``BuildPurpose.DEBUG_TRACE`` copy of ``request`` injecting ``MINDIE_DEBUG_TRACE=1``."""
    if request.mode is BuildMode.SANITIZER:
        raise ValueError("debug-trace build cannot be combined with BuildMode.SANITIZER")
    if request.purpose is not None and request.purpose is not BuildPurpose.DEBUG_TRACE:
        raise ValueError(f"debug-trace build conflicts with purpose={request.purpose.value!r}")
    defined = _validate_unique_macros(request.macros, request.constexpr_defines)
    macros = request.macros
    if "MINDIE_DEBUG_TRACE" not in defined:
        macros = (*macros, "MINDIE_DEBUG_TRACE=1")
    return replace(request, purpose=BuildPurpose.DEBUG_TRACE, macros=macros)


def debug_trace_shared_lib_request(request: SharedLibRequest) -> SharedLibRequest:
    """Return a validated ``BuildPurpose.DEBUG_TRACE`` copy of ``SharedLibRequest``."""
    if request.mode is BuildMode.SANITIZER:
        raise ValueError("debug-trace build cannot be combined with BuildMode.SANITIZER")
    if request.purpose is not None and request.purpose is not BuildPurpose.DEBUG_TRACE:
        raise ValueError(f"debug-trace build conflicts with purpose={request.purpose.value!r}")
    defined = _validate_unique_macros(request.macros, request.constexpr_defines)
    macros = request.macros
    if "MINDIE_DEBUG_TRACE" not in defined:
        macros = (*macros, "MINDIE_DEBUG_TRACE=1")
    return replace(request, purpose=BuildPurpose.DEBUG_TRACE, macros=macros)


def collect_transitive_includes(
    sources: Sequence[Path],
    include_dirs: Sequence[Path] = (),
) -> tuple[Path, ...]:
    """Deterministically collect transitive local #include header dependencies."""
    search_roots = tuple(Path(d).resolve() for d in include_dirs if Path(d).is_dir())
    ordered: list[Path] = []
    seen: set[Path] = set()
    queue: list[Path] = []

    for src in sources:
        candidate = Path(src)
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(candidate)
                queue.append(resolved)

    cursor = 0
    while cursor < len(queue) and len(ordered) < _MAX_TRANSITIVE_INCLUDES:
        current = queue[cursor]
        cursor += 1
        read = safe_read_bounded(current, root=current.parent, max_bytes=_MAX_INCLUDE_FILE_BYTES)
        text = read.data.decode("utf-8", errors="ignore")
        for match in _INCLUDE_RE.finditer(text):
            quoted, angled = match.group(1), match.group(2)
            rel_name = quoted or angled
            if not rel_name:
                continue
            candidates: list[Path] = []
            if quoted is not None:
                candidates.append(current.parent / quoted)
            candidates.extend(root / rel_name for root in search_roots)
            if angled is not None:
                candidates.append(current.parent / angled)
            for cand in candidates:
                if cand.is_file():
                    resolved_cand = cand.resolve()
                    if resolved_cand not in seen:
                        seen.add(resolved_cand)
                        ordered.append(cand)
                        queue.append(resolved_cand)
                    break

    return tuple(ordered)


def _extract_include_dirs_from_flags(compile_flags: Sequence[str]) -> tuple[Path, ...]:
    dirs: list[Path] = []
    idx = 0
    total = len(compile_flags)
    while idx < total:
        flag = compile_flags[idx]
        if flag.startswith("-I") and len(flag) > 2:
            dirs.append(Path(flag[2:]))
            idx += 1
        elif flag == "-I" and idx + 1 < total:
            dirs.append(Path(compile_flags[idx + 1]))
            idx += 2
        else:
            idx += 1
    return tuple(dirs)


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
    sku: str = ""
    purpose: BuildPurpose | None = None
    template_version: str = ""
    constexpr_defines: tuple[str, ...] = ()
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    lowering: str = ""
    tile_candidate_id: str = ""

    def __post_init__(self) -> None:
        if self.source.suffix == ".py":
            raise ValueError(
                "Python DSL source (.py) cannot be passed to bisheng; use backend-specific TileLang/Triton lowering"
            )
        if (
            self.source.suffix != ".asc"
            or not self.sdk.strip()
            or not isinstance(self.mode, BuildMode)
            or not isinstance(self.build_kind, BuildKind)
            or not isinstance(self.backend, KernelBackend)
        ):
            raise ValueError("expected an Ascend C source, SDK identity and explicit build mode")
        if self.build_kind is BuildKind.DEVICE_ELF and self.backend is not KernelBackend.DIRECT_ELF:
            raise ValueError("BuildKind.DEVICE_ELF requires backend=KernelBackend.DIRECT_ELF")
        if self.build_kind is BuildKind.SHARED_LIB and self.backend not in (
            KernelBackend.DIRECT_ELF,
            KernelBackend.SHARED_LIB,
        ):
            raise ValueError("BuildKind.SHARED_LIB requires backend=KernelBackend.SHARED_LIB")
        validate_sku_build_flags(self.sku, self.flags, self.macros, self.constexpr_defines)
        resolve_build_purpose(self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines)
        validate_entries(tuple(_METADATA + name for name in self.entries), self.entries)

    @property
    def profile(self) -> SkuHardwareProfile:
        return resolve_exact_sku_profile(self.sku)

    @property
    def effective_purpose(self) -> BuildPurpose:
        resolved, _ = resolve_build_purpose(
            self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines
        )
        return resolved

    @property
    def purpose_flags(self) -> tuple[str, ...]:
        _, pflags = resolve_build_purpose(
            self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines
        )
        return pflags

    @property
    def compile_flags(self) -> tuple[str, ...]:
        prof = self.profile
        defined = _validate_unique_macros(self.macros, self.constexpr_defines)
        has_arch = any(f.startswith(("--npu-arch=", "--cce-aicore-arch=")) for f in self.flags)
        has_std = any(f.startswith("-std=") for f in self.flags)
        has_opt = any(f in {"-O0", "-O1", "-O2", "-O3"} for f in self.flags)
        arch = () if has_arch else (f"--npu-arch={prof.npu_arch}",)
        sku_define = () if prof.sku_macro in defined else (f"-D{prof.sku_macro}=1",)
        std = () if has_std else ("-std=c++20",)
        opt = () if has_opt else ("-O2",)
        purpose = self.effective_purpose
        extra_purpose_defines: list[str] = []
        if purpose is BuildPurpose.CYCLE_TRACE and _CYCLE_TIMER_MACRO not in defined:
            extra_purpose_defines.append(f"-D{_CYCLE_TIMER_MACRO}=1")
        if purpose is BuildPurpose.DEBUG_TRACE and not any(k in defined for k in _DEBUG_TRACE_MACROS):
            extra_purpose_defines.append("-DMINDIE_DEBUG_TRACE=1")
        if self.build_kind is BuildKind.SHARED_LIB:
            has_fpic = "-fPIC" in self.flags
            has_shared = "-shared" in self.flags
            return (
                *arch,
                *std,
                *opt,
                *(("-fPIC",) if not has_fpic else ()),
                *(("-shared",) if not has_shared else ()),
                *(f"-I{directory.absolute()}" for directory in self.includes),
                *sku_define,
                *(f"-D{macro}" for macro in self.macros),
                *(f"-D{macro}" for macro in self.constexpr_defines),
                *extra_purpose_defines,
                *self.flags,
                *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
            )
        has_device_only = "--cce-aicore-only" in self.flags
        has_dcpreload = any(f.startswith("-cce-aicore-dcpreload-args=") for f in self.flags)
        return (
            *arch,
            *(("--cce-aicore-only",) if not has_device_only else ()),
            *std,
            *opt,
            *(("-mllvm", "-cce-aicore-dcpreload-args=false") if not has_dcpreload else ()),
            *(f"-I{directory.absolute()}" for directory in self.includes),
            *sku_define,
            *(f"-D{macro}" for macro in self.macros),
            *(f"-D{macro}" for macro in self.constexpr_defines),
            *extra_purpose_defines,
            *self.flags,
            *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
        )


DIRECT_ELF_LINK_FLAGS: tuple[str, ...] = ("-m", "aicorelinux", "-Ttext", "0", "--no-mmap-output-file")
_LINK = DIRECT_ELF_LINK_FLAGS


def direct_elf_compile_command(
    request: BuildRequest,
    obj_path: Path,
    *,
    compiler: str = "bisheng",
    dep_path: Path | None = None,
) -> tuple[str, ...]:
    """Return the canonical Direct-ELF device compilation argv for `bisheng`."""
    if request.build_kind is not BuildKind.DEVICE_ELF:
        raise ValueError("direct_elf_compile_command requires BuildKind.DEVICE_ELF")
    dep_flags: tuple[str, ...] = (
        ("-MD", "-MF", str(dep_path), "-MT", "kernel") if dep_path is not None else ()
    )
    return (
        compiler,
        *request.compile_flags,
        *dep_flags,
        str(request.source.absolute()),
        "-o",
        str(obj_path),
    )


def direct_elf_link_command(
    obj_path: Path,
    elf_path: Path,
    *,
    linker: str = "ld.lld",
) -> tuple[str, ...]:
    """Return the canonical Direct-ELF device link argv for `ld.lld`."""
    return (linker, *DIRECT_ELF_LINK_FLAGS, str(obj_path), "-o", str(elf_path))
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
    sku: str = ""
    purpose: BuildPurpose = BuildPurpose.RELEASE
    template_version: str = ""
    constexpr_defines: tuple[str, ...] = ()
    backend: KernelBackend = KernelBackend.DIRECT_ELF
    lowering: str = ""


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
    """Content-addressed V2 build key covering SKU, purpose, backend, lowering, constexpr, and transitive headers."""
    require_sha256(inputs.abi_sha256)
    if not isinstance(inputs.purpose, BuildPurpose):
        raise ValueError("build_key requires an explicit BuildPurpose")
    if not isinstance(inputs.backend, KernelBackend):
        raise ValueError("build_key requires an explicit KernelBackend")
    if inputs.sku:
        require_canonical_sku(inputs.sku)
    if not inputs.preprocessed or not inputs.dependencies or not all((inputs.compiler, inputs.linker, inputs.sdk)):
        raise ValueError("controlled preprocessing and resolved dependencies required")
    include_dirs = _extract_include_dirs_from_flags(inputs.compile_flags)
    discovered = collect_transitive_includes((inputs.source, *inputs.dependencies), include_dirs)
    dep_order: list[Path] = []
    seen_resolved: set[Path] = set()
    for dep in (*inputs.dependencies, *discovered):
        resolved = dep.resolve(strict=True)
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            dep_order.append(dep)
    return _framed_sha256((
        b"mindie.direct-elf/2",
        _file_identity(inputs.source),
        inputs.preprocessed,
        bytes.fromhex(_framed_sha256(_file_identity(p) for p in dep_order)),
        _strings((
            inputs.compiler,
            inputs.linker,
            inputs.sdk,
            inputs.abi_sha256,
            inputs.mode.value,
            inputs.purpose.value,
            inputs.sku,
            inputs.backend.value,
            inputs.template_version,
            inputs.lowering,
        )),
        _strings(inputs.constexpr_defines),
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


def _run_capture(argv: tuple[str, ...], cwd: Path, deadline: Deadline) -> tuple[bytes, bytes]:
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
    return completed.stdout, completed.stderr


def _run(argv: tuple[str, ...], cwd: Path, deadline: Deadline) -> bytes:
    stdout, _stderr = _run_capture(argv, cwd, deadline)
    return stdout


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


REQUIRED_COMPILED_MEMORY_ARENAS: tuple[str, ...] = ("L1", "L0A", "L0B", "L0C", "UB")
BUILD_RESOURCES_SCHEMA: str = "mindie-build-resources/1"
BUILD_RESOURCES_FILENAME: str = "resources.json"
_RESOURCE_SECTION_NAMES: frozenset[str] = frozenset({".mindie.resources", ".note.mindie.resources"})
_COMPILER_RESOURCE_LINE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(L1|L0A|L0B|L0C|UB)(?:\s+(?:usage|bytes|size|mem|memory|peak))?\s*[:=]\s*"
    r"(\d+)\s*(bytes?|B|KB|KiB|MB|MiB)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CapturedSourceFile:
    """Immutable compile-time snapshot of one source file or transitive included header."""

    path: Path
    is_primary: bool
    content_sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        require_sha256(self.content_sha256)
        if type(self.is_primary) is not bool:
            raise ValueError("CapturedSourceFile.is_primary must be a boolean")
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError(f"CapturedSourceFile.size_bytes must be a positive int, got {self.size_bytes!r}")

    @property
    def role(self) -> Literal["primary_source", "included_header"]:
        return "primary_source" if self.is_primary else "included_header"


def capture_compile_time_sources(
    primary_source: Path,
    dependencies: Sequence[Path] = (),
    include_dirs: Sequence[Path] = (),
) -> tuple[CapturedSourceFile, ...]:
    """Capture immutable SHA-256 and byte sizes of primary source + transitive headers AT COMPILE TIME."""
    resolved_primary = Path(primary_source).resolve(strict=True)
    discovered = collect_transitive_includes((resolved_primary, *dependencies), include_dirs)
    seen: dict[Path, bool] = {resolved_primary: True}
    for dep in (*dependencies, *discovered):
        dep_path = Path(dep)
        if not dep_path.is_file():
            continue
        resolved = dep_path.resolve(strict=True)
        if resolved not in seen:
            seen[resolved] = (resolved == resolved_primary)
    snapshots: list[CapturedSourceFile] = []
    for resolved_path in sorted(seen, key=lambda p: str(p)):
        raw = _read(resolved_path, _MAX_INCLUDE_FILE_BYTES)
        if not raw:
            raise ValueError(f"empty source or header file cannot be captured: {resolved_path}")
        snapshots.append(
            CapturedSourceFile(
                path=resolved_path,
                is_primary=seen[resolved_path],
                content_sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
            )
        )
    return tuple(snapshots)


def parse_compiler_resource_usage(log_text: str) -> dict[str, int]:
    """Parse per-arena SRAM byte measurements emitted by compiler diagnostics (never fabricates)."""
    measured: dict[str, int] = {}
    for match in _COMPILER_RESOURCE_LINE_RE.finditer(log_text):
        arena = match.group(1).upper()
        raw_num = int(match.group(2))
        unit = (match.group(3) or "B").lower()
        if unit in ("kb", "kib"):
            value = raw_num * 1024
        elif unit in ("mb", "mib"):
            value = raw_num * 1024 * 1024
        else:
            value = raw_num
        measured[arena] = max(measured.get(arena, 0), value)
    return measured


def measure_compiled_elf_resources(
    elf_bytes: bytes,
    *,
    compiler_log: str = "",
) -> tuple[tuple[str, int], ...]:
    """Extract verified per-arena compiler resource usage from compiler output and/or ELF resource section."""
    measured = parse_compiler_resource_usage(compiler_log)
    if elf_bytes.startswith(b"\x7fELF"):
        info = parse_elf64(elf_bytes)
        for sec in info.sections:
            if sec.name in _RESOURCE_SECTION_NAMES and sec.size > 0:
                payload = elf_bytes[sec.offset : sec.offset + sec.size].rstrip(b"\x00")
                doc = json.loads(payload.decode("utf-8"))
                if not isinstance(doc, dict):
                    raise ValueError(f"ELF resource section {sec.name!r} must contain a JSON object")
                for raw_key, raw_val in doc.items():
                    arena = str(raw_key).upper()
                    if arena not in REQUIRED_COMPILED_MEMORY_ARENAS:
                        raise ValueError(f"unsupported memory arena {raw_key!r} in ELF section {sec.name!r}")
                    if type(raw_val) is not int or raw_val < 0:
                        raise ValueError(f"invalid byte count for {arena} in ELF section {sec.name!r}: {raw_val!r}")
                    measured[arena] = max(measured.get(arena, 0), raw_val)
    return tuple(sorted(measured.items()))


def _merge_compiled_resources(
    *sources: Sequence[tuple[str, int]],
) -> tuple[tuple[str, int], ...]:
    merged: dict[str, int] = {}
    for seq in sources:
        for raw_arena, raw_val in seq:
            arena = str(raw_arena).upper()
            if arena not in REQUIRED_COMPILED_MEMORY_ARENAS:
                raise ValueError(f"unsupported compiled memory arena {raw_arena!r}")
            if type(raw_val) is not int or raw_val < 0:
                raise ValueError(f"invalid compiled byte count for {arena}: {raw_val!r}")
            merged[arena] = max(merged.get(arena, 0), raw_val)
    return tuple(sorted(merged.items()))


def write_build_resources(
    directory: Path,
    artifact: BuildArtifact,
    resources_bytes: Sequence[tuple[str, int]],
    *,
    tile_candidate_id: str = "",
) -> Path:
    """Persist artifact-bound compiler resource measurements as a private sidecar in the cache directory."""
    normalized = _merge_compiled_resources(resources_bytes)
    if not normalized:
        raise ValueError("cannot write empty build resources sidecar")
    if type(tile_candidate_id) is not str:
        raise ValueError("tile_candidate_id must be a string")
    payload = {
        "schema": BUILD_RESOURCES_SCHEMA,
        "build_key": artifact.build_key,
        "artifact_sha256": artifact.artifact_sha256,
        "tile_candidate_id": tile_candidate_id,
        "arenas": {k: v for k, v in normalized},
    }
    res_path = directory / BUILD_RESOURCES_FILENAME
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    res_path.write_bytes(raw)
    if os.name == "posix":
        res_path.chmod(0o600)
    return res_path


def read_verified_build_resources(
    directory: Path,
    artifact: BuildArtifact,
) -> tuple[tuple[str, int], ...]:
    """Read and verify an optional artifact-bound `resources.json` sidecar from a build cache directory."""
    res_path = directory / BUILD_RESOURCES_FILENAME
    if not res_path.exists():
        return ()
    _private(res_path)
    raw = _read(res_path, 64 * 1024)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupt build resources sidecar: {res_path}") from exc
    expected_keys = {"schema", "build_key", "artifact_sha256", "tile_candidate_id", "arenas"}
    if not isinstance(doc, dict) or set(doc.keys()) != expected_keys:
        raise ValueError(f"invalid build resources sidecar schema keys: {res_path}")
    if doc["schema"] != BUILD_RESOURCES_SCHEMA:
        raise ValueError(f"unsupported build resources schema {doc['schema']!r}")
    if doc["build_key"] != artifact.build_key:
        raise ValueError("build resources sidecar build_key mismatch")
    if doc["artifact_sha256"] != artifact.artifact_sha256:
        raise ValueError("build resources sidecar artifact_sha256 mismatch")
    if type(doc["tile_candidate_id"]) is not str:
        raise ValueError("build resources sidecar tile_candidate_id must be a string")
    arenas_raw = doc["arenas"]
    if not isinstance(arenas_raw, dict) or not arenas_raw:
        raise ValueError("build resources sidecar arenas must be a non-empty JSON object")
    items: list[tuple[str, int]] = []
    seen: set[str] = set()
    for raw_key, raw_val in arenas_raw.items():
        arena = str(raw_key).upper()
        if arena not in REQUIRED_COMPILED_MEMORY_ARENAS:
            raise ValueError(f"unsupported memory arena {raw_key!r} in build resources sidecar")
        if arena in seen:
            raise ValueError(f"duplicate memory arena {arena!r} in build resources sidecar")
        if type(raw_val) is not int or raw_val < 0:
            raise ValueError(f"invalid byte count for {arena} in build resources sidecar: {raw_val!r}")
        seen.add(arena)
        items.append((arena, raw_val))
    return tuple(sorted(items))


@dataclass(frozen=True, slots=True)
class BuildResult:
    artifact: BuildArtifact
    directory: Path
    cache_hit: bool
    source_snapshot: tuple[CapturedSourceFile, ...] = ()
    compile_flags: tuple[str, ...] = ()
    tile_candidate_id: str = ""
    compiler_resources_bytes: tuple[tuple[str, int], ...] = ()

    @property
    def elf(self) -> Path:
        return self.directory / "kernel.elf"

    def read_verified_elf_bytes(self) -> bytes:
        """Read compiled ELF bytes and verify they match the authoritative BuildArtifact SHA-256."""
        elf_path = self.elf
        _private(elf_path)
        data = _read(elf_path, _MAX_ELF_BYTES)
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != self.artifact.artifact_sha256:
            raise ValueError(
                f"ELF bytes digest {actual_sha} disagrees with authoritative "
                f"BuildArtifact.artifact_sha256 {self.artifact.artifact_sha256}"
            )
        return data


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
    read_verified_build_resources(directory, artifact)
    return artifact


def publish(
    stage: Path,
    cache: Path,
    artifact: BuildArtifact,
    *,
    source_snapshot: tuple[CapturedSourceFile, ...] = (),
    compile_flags: tuple[str, ...] = (),
    tile_candidate_id: str = "",
    compiler_resources_bytes: tuple[tuple[str, int], ...] = (),
) -> BuildResult:
    """Publish only a completed private directory on the cache filesystem.

    The owner waits for child exit and output drain. A compile-lease coordinator
    additionally verifies release before it calls this function.
    """
    _check_stage(stage, cache)
    allowed_names = {"manifest.json", "kernel.elf", "unit.d", BUILD_RESOURCES_FILENAME}
    if any(p.name not in allowed_names or not p.is_file() or p.is_symlink()
           for p in stage.iterdir()):
        raise ValueError("unexpected file in staged artifact")
    if read_artifact(stage, artifact.build_key) != artifact:
        raise ValueError("staged manifest mismatch")
    staged_res = read_verified_build_resources(stage, artifact)
    norm_arg_res = _merge_compiled_resources(compiler_resources_bytes)
    if staged_res and norm_arg_res and staged_res != norm_arg_res:
        raise ValueError("staged resources.json disagrees with compiler_resources_bytes")
    effective_res = staged_res if staged_res else norm_arg_res
    target = cache / artifact.build_key
    try:
        stage.rename(target)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        cached_art = read_artifact(target, artifact.build_key)
        if cached_art != artifact:
            raise ValueError("non-deterministic artifact for identical build inputs") from exc
        cached_res = read_verified_build_resources(target, cached_art)
        if staged_res and cached_res and staged_res != cached_res:
            raise ValueError("non-deterministic build resources for identical build inputs") from exc
        merged_res = _merge_compiled_resources(cached_res, effective_res)
        return BuildResult(
            artifact,
            target,
            True,
            source_snapshot=source_snapshot,
            compile_flags=compile_flags,
            tile_candidate_id=tile_candidate_id,
            compiler_resources_bytes=merged_res,
        )
    return BuildResult(
        artifact,
        target,
        False,
        source_snapshot=source_snapshot,
        compile_flags=compile_flags,
        tile_candidate_id=tile_candidate_id,
        compiler_resources_bytes=effective_res,
    )


def _preprocess_with_snapshot(
    request: BuildRequest, stage: Path, compiler: str, compiler_id: str, linker_id: str, deadline: Deadline,
) -> tuple[str, tuple[CapturedSourceFile, ...]]:
    source = request.source.absolute()
    dep = stage / "expanded.d"
    output = _run((compiler, *request.compile_flags, "-E", "-MD", "-MF", str(dep), "-MT", "kernel",
                   str(source)), source.parent, deadline)
    resolved = read_depfile(dep.read_text(encoding="utf-8"), source.parent)
    snapshot = capture_compile_time_sources(source, resolved, request.includes)
    key = build_key(BuildInputs(
        source,
        output,
        resolved,
        compiler_id,
        linker_id,
        request.sdk,
        request.abi.digest,
        request.mode,
        request.compile_flags,
        _LINK,
        tuple((k, os.environ.get(k)) for k in _ENV),
        request.entries,
        sku=request.sku,
        purpose=request.effective_purpose,
        template_version=request.template_version,
        constexpr_defines=request.constexpr_defines,
        backend=request.backend,
        lowering=request.lowering,
    ))
    return key, snapshot


def _preprocess(
    request: BuildRequest, stage: Path, compiler: str, compiler_id: str, linker_id: str, deadline: Deadline,
) -> str:
    key, _snapshot = _preprocess_with_snapshot(request, stage, compiler, compiler_id, linker_id, deadline)
    return key


def stage_build(request: BuildRequest, stage: Path, deadline: Deadline) -> BuildResult:
    """Run inside a private directory, leaving publication to the job owner."""
    _check_stage(stage, stage.parent)
    if any(stage.iterdir()):
        raise ValueError("empty private build directory required")
    source = request.source.absolute()
    compiler, cc = _tool("bisheng", stage, deadline)
    linker, ld = _tool("ld.lld", stage, deadline)
    key, pre_snapshot = _preprocess_with_snapshot(request, stage, compiler, cc, ld, deadline)
    target = stage.parent / key
    if target.exists():
        cached = read_artifact(target, key)
        if (
            cached.entries,
            cached.abi,
            cached.mode,
            cached.purpose,
            cached.sku,
            cached.backend,
            cached.template_version,
            cached.lowering,
        ) != (
            request.entries,
            request.abi,
            request.mode,
            request.effective_purpose,
            request.sku,
            request.backend,
            request.template_version,
            request.lowering,
        ):
            raise ValueError("cached manifest differs from request")
        cached_elf = _read(target / "kernel.elf", _MAX_ELF_BYTES)
        sidecar_res = read_verified_build_resources(target, cached)
        elf_res = measure_compiled_elf_resources(cached_elf)
        cached_res = _merge_compiled_resources(sidecar_res, elf_res)
        return BuildResult(
            cached,
            target,
            True,
            source_snapshot=pre_snapshot,
            compile_flags=request.compile_flags,
            tile_candidate_id=request.tile_candidate_id,
            compiler_resources_bytes=cached_res,
        )
    obj, dep = stage / "unit.o", stage / "unit.d"
    cc_stdout, cc_stderr = _run_capture(
        direct_elf_compile_command(request, obj, compiler=compiler, dep_path=dep),
        source.parent,
        deadline,
    )
    unit = parse_elf64(_read(obj, _MAX_ELF_BYTES))
    if unit.kind is not ElfKind.RELOCATABLE or unit.machine != _DEVICE_MACHINE:
        raise ValueError("compiler failed to emit a relocatable object")
    elf = stage / "kernel.elf"
    _run(direct_elf_link_command(obj, elf, linker=linker), stage, deadline)
    post_key, post_snapshot = _preprocess_with_snapshot(request, stage, compiler, cc, ld, deadline)
    if (post_key != key
            or post_snapshot != pre_snapshot
            or read_depfile(dep.read_text(encoding="utf-8"), source.parent)
            != read_depfile((stage / "expanded.d").read_text(encoding="utf-8"), source.parent)):
        raise ValueError("compiler inputs changed during build")
    data = _read(elf, _MAX_ELF_BYTES)
    validate_device_elf(data, request.entries, request.abi)
    compiler_log = (cc_stdout + b"\n" + cc_stderr).decode("utf-8", errors="replace")
    measured_resources = measure_compiled_elf_resources(data, compiler_log=compiler_log)
    artifact = BuildArtifact(
        key,
        hashlib.sha256(data).hexdigest(),
        request.entries,
        request.abi,
        request.mode,
        purpose=request.effective_purpose,
        sku=request.sku,
        backend=request.backend,
        template_version=request.template_version,
        lowering=request.lowering,
        purpose_flags=request.purpose_flags,
    )
    (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(artifact))
    if measured_resources:
        write_build_resources(stage, artifact, measured_resources, tile_candidate_id=request.tile_candidate_id)
    obj.unlink()
    (stage / "expanded.d").unlink()
    return BuildResult(
        artifact,
        stage,
        False,
        source_snapshot=pre_snapshot,
        compile_flags=request.compile_flags,
        tile_candidate_id=request.tile_candidate_id,
        compiler_resources_bytes=measured_resources,
    )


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
        return publish(
            result.directory,
            cache,
            result.artifact,
            source_snapshot=result.source_snapshot,
            compile_flags=result.compile_flags,
            tile_candidate_id=result.tile_candidate_id,
            compiler_resources_bytes=result.compiler_resources_bytes,
        )


@dataclass(frozen=True, slots=True)
class SharedLibRequest:
    source: Path
    sdk: str
    mode: BuildMode = BuildMode.RELEASE
    includes: tuple[Path, ...] = ()
    macros: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    sku: str = ""
    purpose: BuildPurpose | None = None
    template_version: str = ""
    constexpr_defines: tuple[str, ...] = ()
    lowering: str = ""

    def __post_init__(self) -> None:
        if self.source.suffix == ".py":
            raise ValueError(
                "Python DSL source (.py) requires backend-specific lowering; "
                "shared library requires an Ascend C or C++ source file"
            )
        if (self.source.suffix not in {".asc", ".cpp", ".cc"}
                or not self.sdk.strip() or not isinstance(self.mode, BuildMode)):
            raise ValueError("expected an Ascend C or C++ source, SDK identity and explicit build mode")
        if "--cce-aicore-only" in self.flags:
            raise ValueError("shared library compilation cannot use --cce-aicore-only")
        validate_sku_build_flags(self.sku, self.flags, self.macros, self.constexpr_defines)
        resolve_build_purpose(self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines)

    @property
    def profile(self) -> SkuHardwareProfile:
        return resolve_exact_sku_profile(self.sku)

    @property
    def effective_purpose(self) -> BuildPurpose:
        resolved, _ = resolve_build_purpose(
            self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines
        )
        return resolved

    @property
    def purpose_flags(self) -> tuple[str, ...]:
        _, pflags = resolve_build_purpose(
            self.mode, self.purpose, self.macros, self.flags, self.constexpr_defines
        )
        return pflags

    @property
    def preprocess_flags(self) -> tuple[str, ...]:
        prof = self.profile
        defined = _validate_unique_macros(self.macros, self.constexpr_defines)
        has_arch = any(f.startswith(("--npu-arch=", "--cce-aicore-arch=")) for f in self.flags)
        has_std = any(f.startswith("-std=") for f in self.flags)
        has_fpic = "-fPIC" in self.flags
        cleaned = tuple(f for f in self.flags if f != "-shared")
        sku_define = () if prof.sku_macro in defined else (f"-D{prof.sku_macro}=1",)
        purpose = self.effective_purpose
        extra_purpose_defines: list[str] = []
        if purpose is BuildPurpose.CYCLE_TRACE and _CYCLE_TIMER_MACRO not in defined:
            extra_purpose_defines.append(f"-D{_CYCLE_TIMER_MACRO}=1")
        if purpose is BuildPurpose.DEBUG_TRACE and not any(k in defined for k in _DEBUG_TRACE_MACROS):
            extra_purpose_defines.append("-DMINDIE_DEBUG_TRACE=1")
        return (
            *((f"--npu-arch={prof.npu_arch}",) if not has_arch else ()),
            *(("-std=c++20",) if not has_std else ()),
            "-O2",
            *(("-fPIC",) if not has_fpic else ()),
            *(f"-I{directory.absolute()}" for directory in self.includes),
            *sku_define,
            *(f"-D{macro}" for macro in self.macros),
            *(f"-D{macro}" for macro in self.constexpr_defines),
            *extra_purpose_defines,
            *cleaned,
            *(("-g", "--cce-enable-sanitizer") if self.mode is BuildMode.SANITIZER else ()),
        )

    @property
    def compile_flags(self) -> tuple[str, ...]:
        return (*self.preprocess_flags, "-shared")


SHARED_LIB_ARTIFACT_SCHEMA: str = "mindie.shared-lib-artifact/2"


@dataclass(frozen=True, slots=True)
class SharedLibArtifact:
    build_key: str
    artifact_sha256: str
    mode: BuildMode
    sdk: str
    purpose: BuildPurpose = BuildPurpose.RELEASE
    sku: str = ""
    backend: KernelBackend = KernelBackend.SHARED_LIB
    template_version: str = ""
    lowering: str = ""
    purpose_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_sha256(self.build_key)
        require_sha256(self.artifact_sha256)
        if not isinstance(self.mode, BuildMode) or not self.sdk.strip() or self.build_key == self.artifact_sha256:
            raise ValueError("distinct build and shared-library byte identities required")
        if not isinstance(self.purpose, BuildPurpose):
            raise ValueError("shared library artifact requires explicit BuildPurpose")
        if not isinstance(self.backend, KernelBackend):
            raise ValueError("shared library artifact requires explicit KernelBackend")
        if self.mode is BuildMode.SANITIZER and self.purpose is not BuildPurpose.SANITIZER:
            raise ValueError("sanitizer mode shared-library artifact must declare purpose='sanitizer'")
        if self.purpose is BuildPurpose.SANITIZER and self.mode is not BuildMode.SANITIZER:
            raise ValueError("purpose='sanitizer' shared-library artifact requires mode='sanitizer'")
        if self.sku and self.sku not in CANONICAL_SKUS:
            raise ValueError(f"shared library sku must be canonical in {CANONICAL_SKUS}, got {self.sku!r}")

    @property
    def is_release_eligible(self) -> bool:
        return self.mode is BuildMode.RELEASE and self.purpose is BuildPurpose.RELEASE

    def to_bytes(self) -> bytes:
        doc = {
            "schema": SHARED_LIB_ARTIFACT_SCHEMA,
            "build_key": self.build_key,
            "artifact_sha256": self.artifact_sha256,
            "mode": self.mode.value,
            "sdk": self.sdk,
            "purpose": self.purpose.value,
            "sku": self.sku,
            "backend": self.backend.value,
            "template_version": self.template_version,
            "lowering": self.lowering,
            "purpose_flags": list(self.purpose_flags),
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> SharedLibArtifact:
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != SHARED_LIB_ARTIFACT_SCHEMA:
            raise ValueError(f"invalid shared-library manifest schema; expected {SHARED_LIB_ARTIFACT_SCHEMA!r}")
        raw_pflags = doc.get("purpose_flags", [])
        if not isinstance(raw_pflags, list) or not all(isinstance(item, str) for item in raw_pflags):
            raise ValueError("invalid purpose_flags in shared-library manifest")
        return cls(
            build_key=str(doc["build_key"]),
            artifact_sha256=str(doc["artifact_sha256"]),
            mode=BuildMode(str(doc["mode"])),
            sdk=str(doc["sdk"]),
            purpose=BuildPurpose(str(doc["purpose"])),
            sku=str(doc["sku"]),
            backend=KernelBackend(str(doc["backend"])),
            template_version=str(doc.get("template_version", "")),
            lowering=str(doc.get("lowering", "")),
            purpose_flags=tuple(raw_pflags),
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
    discovered = collect_transitive_includes((request.source, *dependencies), request.includes)
    dep_order: list[Path] = []
    seen_resolved: set[Path] = set()
    for dep in (*dependencies, *discovered):
        resolved = dep.resolve(strict=True)
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            dep_order.append(dep)
    return _framed_sha256((
        b"mindie.shared-lib/2",
        _file_identity(request.source),
        preprocessed,
        bytes.fromhex(_framed_sha256(_file_identity(p) for p in dep_order)),
        _strings((
            compiler_id,
            request.sdk,
            request.mode.value,
            request.effective_purpose.value,
            request.sku,
            KernelBackend.SHARED_LIB.value,
            request.template_version,
            request.lowering,
        )),
        _strings(request.constexpr_defines),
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
            sku=request.sku,
            purpose=request.purpose,
            template_version=request.template_version,
            constexpr_defines=request.constexpr_defines,
            lowering=request.lowering,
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
            if (cached.mode, cached.sdk, cached.purpose, cached.sku) != (
                req.mode,
                req.sdk,
                req.effective_purpose,
                req.sku,
            ):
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
        artifact = SharedLibArtifact(
            key,
            hashlib.sha256(data).hexdigest(),
            req.mode,
            req.sdk,
            purpose=req.effective_purpose,
            sku=req.sku,
            backend=KernelBackend.SHARED_LIB,
            template_version=req.template_version,
            lowering=req.lowering,
            purpose_flags=req.purpose_flags,
        )
        (stage / "manifest.json").write_bytes(artifact.to_bytes())
        (stage / "expanded.d").unlink()
        (stage / "expanded_host.d").unlink(missing_ok=True)
        return publish_shared_lib(stage, cache, artifact)


def ablation_request(request: BuildRequest, ablation: PipeAblationKind) -> BuildRequest:
    """Return a BuildRequest with the requested single-pipe ablation macro and diagnostic purpose applied."""
    if not isinstance(ablation, PipeAblationKind):
        raise ValueError(f"unsupported pipe ablation kind: {ablation!r}")
    if any(m.startswith(_PIPE_ABLATION_PREFIX) for m in request.macros):
        raise ValueError("base request must not predefine MINDIE_DROP_PIPE_* macros")
    macro = ablation.macro
    if macro is None:
        return request
    if request.purpose not in (None, BuildPurpose.RELEASE):
        assert request.purpose is not None
        raise ValueError(
            f"cannot apply pipe ablation {ablation.value!r} on request with explicit diagnostic "
            f"purpose={request.purpose.value!r}"
        )
    return replace(request, macros=(*request.macros, macro), purpose=BuildPurpose.PIPE_DROP)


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
    raw_output: str = ""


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
    return ClangDiagnostics(cold_ms, warm_ms, tuple(findings), raw_output=log)


def read_sibling_motif_sku(source: Path) -> str | None:
    """Read explicit canonical SKU from a sibling `.mindie_motif_manifest.json` if present."""
    manifest_path = source.absolute().parent / ".mindie_motif_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return None
    raw = safe_read_bounded(manifest_path, root=manifest_path.parent, max_bytes=256 * 1024).data
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != "mindie-motif-project/1":
        raise ValueError(f"invalid motif manifest schema in {manifest_path}")
    sku = doc.get("sku")
    if not isinstance(sku, str):
        raise ValueError(f"missing canonical sku in {manifest_path}")
    return require_canonical_sku(sku)


def resolve_executable_sku(source: Path, explicit_sku: str | None) -> str:
    """Resolve and cross-check canonical SKU for an executable build (never silently defaulting A3 to A5)."""
    manifest_sku = read_sibling_motif_sku(source)
    if explicit_sku is not None:
        canonical = require_canonical_sku(explicit_sku)
        if manifest_sku is not None and manifest_sku != canonical:
            raise ValueError(
                f"refusing SKU mismatch: starter manifest targets {manifest_sku!r}, "
                f"but build requested {canonical!r}"
            )
        return canonical
    if manifest_sku is not None:
        return manifest_sku
    raise ValueError(
        f"executable build requires explicit canonical --sku in {CANONICAL_SKUS} "
        "(refusing to silently default to Ascend950DT_9582)"
    )


def syntax_precheck(
    source: Path,
    includes: Sequence[Path] = (),
    macros: Sequence[str] = (),
    flags: Sequence[str] = (),
    *,
    compiler: str | None = None,
    sku: str | None = None,
    timeout_s: float = 15.0,
    measure_warm: bool = False,
) -> ClangDiagnostics:
    """Run fast syntax-only validation via bisheng -fsyntax-only (or clangd-ascend if present)."""
    src = source.absolute()
    if src.suffix == ".py":
        raise ValueError("Python DSL source (.py) cannot be checked with bisheng/clangd C++ syntax precheck")
    if not src.is_file():
        raise FileNotFoundError(f"missing source for syntax precheck: {src}")
    _validate_unique_macros(macros)
    _validate_flags(flags)
    resolved_profile: SkuHardwareProfile | None = None
    manifest_sku = read_sibling_motif_sku(src)
    if sku is not None:
        resolved_profile = validate_sku_build_flags(sku, flags, macros)
        if manifest_sku is not None and manifest_sku != resolved_profile.sku:
            raise ValueError(
                f"refusing SKU mismatch: starter manifest targets {manifest_sku!r}, "
                f"but syntax_precheck requested {resolved_profile.sku!r}"
            )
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
        if resolved_profile is None:
            if manifest_sku is not None:
                resolved_profile = validate_sku_build_flags(manifest_sku, flags, macros)
            elif not has_arch:
                raise ValueError(
                    f"bisheng syntax_precheck requires explicit canonical --sku in {CANONICAL_SKUS} "
                    "or explicit --npu-arch flag (refusing to silently default to A5)"
                )
        has_std = any(f.startswith("-std=") for f in flags)
        has_device_only = "--cce-aicore-only" in flags
        cleaned = tuple(f for f in flags if f != "-shared")
        defined = _validate_unique_macros(macros)
        arch_flag = (
            ()
            if has_arch or resolved_profile is None
            else (f"--npu-arch={resolved_profile.npu_arch}",)
        )
        sku_define = (
            ()
            if resolved_profile is None or resolved_profile.sku_macro in defined
            else (f"-D{resolved_profile.sku_macro}=1",)
        )
        argv = (
            resolved,
            *arch_flag,
            *(("--cce-aicore-only",) if not has_device_only and "-shared" not in flags else ()),
            *(("-std=c++20",) if not has_std else ()),
            "-fsyntax-only",
            *(f"-I{Path(d).absolute()}" for d in includes),
            *sku_define,
            *(f"-D{m}" for m in macros),
            *cleaned,
            str(src),
        )
    else:
        has_std = any(f.startswith("-std=") for f in flags)
        cleaned = tuple(f for f in flags if f not in {"-shared", "--cce-aicore-only"})
        defined = _validate_unique_macros(macros)
        sku_define = (
            ()
            if resolved_profile is None or resolved_profile.sku_macro in defined
            else (f"-D{resolved_profile.sku_macro}=1",)
        )
        argv = (
            resolved,
            *(("-std=c++20",) if not has_std else ()),
            "-fsyntax-only",
            *(f"-I{Path(d).absolute()}" for d in includes),
            *sku_define,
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


def _probe_cli_tool(name: str, *, version_args: tuple[str, ...] = ("--version",), timeout_s: float = 5.0) -> ToolAvailability:
    """Probe one target CLI tool without fabricating availability on error."""
    executable = _resolve_cann_executable(name)
    if executable is None:
        return ToolAvailability(name=name, status=ToolProbeStatus.MISSING, detail=f"{name} not found in PATH or CANN root")
    path = str(Path(executable).absolute())
    done = run_owned(
        ProcessSpec(
            (path, *version_args),
            Deadline.from_timeout(timeout_s),
            cwd=Path(path).parent,
            max_capture_bytes=64 * 1024,
        )
    )
    if done.timed_out:
        return ToolAvailability(name=name, status=ToolProbeStatus.PROBE_FAILED, path=path, detail="version probe timed out")
    text = (done.stdout or done.stderr).decode("utf-8", errors="replace").strip()
    first_line = text.splitlines()[0].strip() if text else ""
    if done.exit_code != 0 and not first_line:
        return ToolAvailability(
            name=name,
            status=ToolProbeStatus.PROBE_FAILED,
            path=path,
            detail=f"version probe exited with code {done.exit_code}",
        )
    return ToolAvailability(
        name=name,
        status=ToolProbeStatus.AVAILABLE,
        version=first_line or "detected",
        path=path,
        detail="ok",
    )


def _probe_python_package(package_name: str, *, timeout_s: float = 5.0) -> ToolAvailability:
    """Probe an optional target Python package via metadata/subprocess without importing it into control plane."""
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        return ToolAvailability(
            name=package_name,
            status=ToolProbeStatus.MISSING,
            detail=f"python package {package_name!r} not installed in active interpreter",
        )
    origin = spec.origin if isinstance(spec.origin, str) else None
    code = (
        f"import importlib.metadata as m; "
        f"print(m.version({package_name!r}))"
    )
    done = run_owned(
        ProcessSpec(
            (sys.executable, "-c", code),
            Deadline.from_timeout(timeout_s),
            max_capture_bytes=16 * 1024,
        )
    )
    if done.timed_out:
        return ToolAvailability(
            name=package_name,
            status=ToolProbeStatus.PROBE_FAILED,
            path=origin,
            detail="package metadata probe timed out",
        )
    version_text = done.stdout.decode("utf-8", errors="replace").strip()
    version = version_text.splitlines()[0].strip() if done.exit_code == 0 and version_text else None
    return ToolAvailability(
        name=package_name,
        status=ToolProbeStatus.AVAILABLE,
        version=version or "installed",
        path=origin,
        detail="installed",
    )


_NPU_SMI_SKU_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])(?:Ascend)?950DT_9582(?![A-Za-z0-9])"), "Ascend950DT_9582"),
    (re.compile(r"(?<![A-Za-z0-9])(?:Ascend)?910_9382(?![A-Za-z0-9])"), "Ascend910_9382"),
    (re.compile(r"(?<![A-Za-z0-9])(?:Ascend)?910_9362(?![A-Za-z0-9])"), "Ascend910_9362"),
    (re.compile(r"(?<![A-Za-z0-9_])9582(?![A-Za-z0-9_])"), "Ascend950DT_9582"),
    (re.compile(r"(?<![A-Za-z0-9_])9382(?![A-Za-z0-9_])"), "Ascend910_9382"),
    (re.compile(r"(?<![A-Za-z0-9_])9362(?![A-Za-z0-9_])"), "Ascend910_9362"),
)


def parse_npu_smi_info_output(text: str) -> tuple[str | None, str | None]:
    """Parse canonical SKU and driver version from `npu-smi info` stdout."""
    driver_match = re.search(r"Version:\s*([0-9][0-9A-Za-z._-]*)", text)
    driver_ver = driver_match.group(1) if driver_match else None
    sku: str | None = None
    for pattern, canonical in _NPU_SMI_SKU_PATTERNS:
        if pattern.search(text) is not None:
            sku = canonical
            break
    return sku, driver_ver


def _probe_npu_smi_sku_and_driver(*, timeout_s: float = 5.0) -> tuple[str | None, str | None]:
    """Read exact detected SKU and driver version from `npu-smi info` if available."""
    npu_smi = shutil.which("npu-smi")
    if npu_smi is None:
        return None, None
    done = run_owned(
        ProcessSpec((npu_smi, "info"), Deadline.from_timeout(timeout_s), max_capture_bytes=128 * 1024)
    )
    if done.timed_out or done.exit_code != 0:
        return None, None
    return parse_npu_smi_info_output(done.stdout.decode("utf-8", errors="replace"))


def probe_software_availability(
    *,
    expected_sku: str | None = None,
    timeout_s: float = 10.0,
) -> SoftwareAvailabilityReport:
    """Probe target software stack availability on demand (never invoked by --help/--schema/tile-solve)."""
    if expected_sku is not None:
        require_canonical_sku(expected_sku)
    detected_sku, driver_ver = _probe_npu_smi_sku_and_driver(timeout_s=min(timeout_s, 5.0))
    compiler = _probe_cli_tool("bisheng", timeout_s=min(timeout_s, 5.0))
    linker = _probe_cli_tool("ld.lld", timeout_s=min(timeout_s, 5.0))
    mssanitizer = _probe_cli_tool("mssanitizer", timeout_s=min(timeout_s, 5.0))
    npu_check = _probe_cli_tool("npu-check", timeout_s=min(timeout_s, 5.0))
    npu_compute = _probe_cli_tool("npu-compute", timeout_s=min(timeout_s, 5.0))
    msprof = _probe_cli_tool("msprof", version_args=("--help",), timeout_s=min(timeout_s, 5.0))
    torch_npu = _probe_python_package("torch_npu", timeout_s=min(timeout_s, 5.0))
    tilelang = _probe_python_package("tilelang", timeout_s=min(timeout_s, 5.0))
    triton = _probe_python_package("triton", timeout_s=min(timeout_s, 5.0))

    cann_version: str | None = None
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            found = _version_from_install_root(Path(val).resolve())
            if found is not None:
                cann_version = found
                break
    if cann_version is None and compiler.path is not None:
        for ancestor in tuple(Path(compiler.path).resolve().parents)[:4]:
            found = _version_from_install_root(ancestor)
            if found is not None:
                cann_version = found
                break

    can_compile = (
        compiler.status is ToolProbeStatus.AVAILABLE and linker.status is ToolProbeStatus.AVAILABLE
    )
    can_load = torch_npu.status is ToolProbeStatus.AVAILABLE and detected_sku is not None
    can_capture = can_load
    can_read_counters = (
        npu_compute.status is ToolProbeStatus.AVAILABLE or msprof.status is ToolProbeStatus.AVAILABLE
    )
    can_cross_die = can_load

    return SoftwareAvailabilityReport(
        detected_sku=detected_sku,
        cann_version=cann_version,
        driver_version=driver_ver,
        compiler=compiler,
        linker=linker,
        torch_npu=torch_npu,
        tilelang=tilelang,
        triton=triton,
        mssanitizer=mssanitizer,
        npu_check=npu_check,
        npu_compute=npu_compute,
        msprof=msprof,
        can_compile=can_compile,
        can_load=can_load,
        can_capture=can_capture,
        can_read_counters=can_read_counters,
        can_cross_die_transfer=can_cross_die,
    )


def probe_target_environment(
    sku: str,
    *,
    timeout_s: float = 10.0,
) -> TargetEnvironmentCapability:
    """Pair static canonical hardware capabilities with live target software probe results."""
    profile = resolve_exact_sku_profile(sku)
    return TargetEnvironmentCapability(
        hardware=profile.hardware_capabilities(),
        software=probe_software_availability(expected_sku=profile.sku, timeout_s=timeout_s),
    )
