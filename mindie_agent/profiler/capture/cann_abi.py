# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN 9.x public ABI discovery, version gate, and cached shim compilation.

[Role]
  Locate a CANN 9.x (>= 9.0) installation, verify required public C headers
  (``mspti.h``, ``acl/acl_rt.h``, ``acl/acl_prof.h``) and shared libraries,
  construct library-resolved runtime environments, and compile/cache the
  native ``libmindie_cann9_capture.so`` preload shim.

[Invariants]
  * CANN < 9.0 metadata is available for diagnostics. Capture backends
    require CANN 9.0 or later.
  * Explicit ``cann_root`` never silently falls back to another installation.
  * Compiled shims are keyed by ``(abi_version, cann_version, innerversion,
    arch, source_sha256)`` and published atomically via ``os.replace``.
  * The shim cache is bounded: at most ``SHIM_CACHE_MAX_ENTRIES`` published
    variants survive a build; ``*.tmp.*`` leaves older than ``SHIM_TMP_STALE_S``
    are swept only when a non-blocking probe proves no live builder owns the
    cache.  Pruning never fails a build.
  * One stable ``.cann_abi_build.lock`` serializes compile, publish, and
    eviction; per-variant ``.*.lock`` siblings are never created or unlinked.
  * A compiler timeout raises ``ShimBuildTimeoutError``, a ``TimeoutError`` subtype.
    Caller deadlines propagate unchanged. Unpublished binaries are removed.

[Timeouts & Locks]
  ``ensure_capture_shim_binary`` enforces a bounded ``timeout_s`` compiler
  budget under the directory build lock plus a process-local thread lock.

[Side-Effect Policy]
  Discovery is read-only.  Shim compilation writes only inside the isolated
  ``cache_root`` (default ``$MINDIE_DATA_HOME/profiler/cann9_shim``).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.contracts.cann_abi import extract_cann_version_from_text, parse_cann_version
from mindie_agent.contracts.cann_abi import parse_cann_install_info as parse_cann_install_info
from mindie_agent.core.ascend_env import candidate_cann_roots, preferred_cann_arch_dirs
from mindie_agent.core.io import retire_to_trash, staged_atomic_publish, sweep_trash
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.sources import _dfx_trace, _host_exec
from mindie_agent.profiler.sources.events import (
    ProfilerError,
    ProfilerLockTimeoutError,
    ProfilerUsageError,
)
from mindie_agent.profiler.sources.storage_locks import exclusive_lock

SHIM_ABI_VERSION = "cann9-native-capture-v3"
SHIM_SOURCE_FILENAME = "_cann9_capture_shim.c"
SHIM_HEADER_FILENAME = "_cann9_capture_mspti.h"
SHIM_CACHE_MAX_ENTRIES = 8
SHIM_BUILD_LOCK_TIMEOUT_S = 60.0
SHIM_TMP_STALE_S = 3600.0
_SHIM_GLOB = "libmindie_cann9_capture_*.so"
_BUILD_LOCK_NAME = ".cann_abi_build.lock"
_SHIM_TMP_GLOBS = ("*.tmp.*", f".{_SHIM_GLOB}.*.tmp")
_SHIM_STAGE_GLOB = f".{_SHIM_GLOB}.tmp.*"
_BUILD_TRASH_NAME = ".cann_abi_trash"
_INJECTION_SYMBOLS = ("aclrtApiInjectionSetFunc", "aclrtApiInjectionGetFunc")
_PROFILER_SYMBOLS = {
    "fast": (
        "msptiSubscribe", "msptiUnsubscribe", "msptiActivityRegisterCallbacks",
        "msptiActivityEnable", "msptiActivityDisable", "msptiActivityGetNextRecord",
        "msptiActivityFlushAll", "msptiGetTimestamp",
    ),
    "deep": (
        "aclprofInit", "aclprofFinalize", "aclprofCreateConfig",
        "aclprofDestroyConfig", "aclprofStart", "aclprofStop",
    ),
}


class ShimBuildTimeoutError(TimeoutError):
    """The shim builder exhausted its own time budget."""


@dataclass(frozen=True, slots=True)
class Cann9Installation:
    """Discovered CANN toolkit paths and version."""

    cann_root: Path
    arch_dir: Path
    arch: str
    version: str
    major_version: int
    minor_version: int
    innerversion: str
    acl_include_dir: Path
    mspti_include_dir: Path
    libascendcl_so: Path
    libmsprofiler_so: Path
    libmspti_so: Path
    msprof_bin: Path

    def as_dict(self) -> dict[str, object]:
        return {
            "cann_root": str(self.cann_root),
            "arch_dir": str(self.arch_dir),
            "arch": self.arch,
            "version": self.version,
            "major_version": self.major_version,
            "minor_version": self.minor_version,
            "innerversion": self.innerversion,
            "libascendcl_so": str(self.libascendcl_so),
            "libmsprofiler_so": str(self.libmsprofiler_so),
            "libmspti_so": str(self.libmspti_so),
            "msprof_bin": str(self.msprof_bin),
        }


def parse_cann_version_tuple(version: str) -> tuple[int, int, str]:
    """Adapt a CANN release to the historical tuple with its original suffix."""
    text = (version or "").strip()
    parts = text.split(".", 2)
    suffix = parts[2] if len(parts) == 3 else ""
    try:
        spec = parse_cann_version(text)
    except ValueError as exc:
        # This API also exposes opaque vendor suffixes and release series that
        # have no ordering contract.
        if (
            len(parts) >= 2
            and all(field.isdecimal() for field in parts[:2])
            and (len(parts) == 2 or re.fullmatch(r"[0-9A-Za-z._-]+", suffix))
        ):
            return int(parts[0]), int(parts[1]), suffix
        raise ProfilerUsageError(f"unrecognized CANN version string {version!r}") from exc
    return spec.major, spec.minor, suffix


def _resolve_arch_dir(cann_root: Path, host_machine: str | None = None) -> Path:
    for dirname in preferred_cann_arch_dirs(host_machine):
        arch_dir = cann_root / dirname
        if (arch_dir / "ascend_toolkit_install.info").is_file():
            return arch_dir
    raise ProfilerUsageError(
        f"no <arch>-linux/ascend_toolkit_install.info under {cann_root}"
    )


def _validate_cann9_root(
    cann_root: Path,
    *,
    host_machine: str | None = None,
) -> Cann9Installation:
    if not cann_root.is_dir():
        raise ProfilerUsageError(f"CANN root does not exist: {cann_root}")
    resolved_root = cann_root.resolve()
    arch_dir = _resolve_arch_dir(resolved_root, host_machine=host_machine)
    info_path = arch_dir / "ascend_toolkit_install.info"
    try:
        info = parse_cann_install_info(info_path.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot read {info_path}: {exc}") from exc

    version = info.get("version", "")
    try:
        major, minor, _ = parse_cann_version_tuple(version)
    except ProfilerUsageError:
        release = extract_cann_version_from_text(version)
        if release is None or release == version:
            raise
        version = release
        major, minor, _ = parse_cann_version_tuple(version)
    arch = info.get("arch") or arch_dir.name.split("-", 1)[0]
    innerversion = info.get("innerversion") or "unknown"

    acl_include_dirs = (arch_dir / "include", resolved_root / "include")
    acl_include_dir = next(
        (
            path
            for path in acl_include_dirs
            if (path / "acl" / "acl_rt.h").is_file() and (path / "acl" / "acl_prof.h").is_file()
        ),
        next(
            (path for path in acl_include_dirs if (path / "acl").is_dir()),
            acl_include_dirs[0],
        ),
    )
    mspti_dirs = (resolved_root / "tools" / "mspti", arch_dir / "tools" / "mspti")
    mspti_inc_candidates = (
        *(path / "include" for path in mspti_dirs),
        arch_dir / "include",
        resolved_root / "include",
    )
    mspti_include_dir = next(
        (inc for inc in mspti_inc_candidates if (inc / "mspti.h").is_file()),
        mspti_dirs[0] / "include",
    )
    libascendcl_so = arch_dir / "lib64" / "libascendcl.so"
    libmsprofiler_so = arch_dir / "lib64" / "libmsprofiler.so"
    mspti_libs = (
        *(path / "lib64" / "libmspti.so" for path in mspti_dirs),
        arch_dir / "lib64" / "libmspti.so",
        resolved_root / "lib64" / "libmspti.so",
    )
    libmspti_so = next((path for path in mspti_libs if path.is_file()), mspti_libs[0])
    msprof_candidates = (
        resolved_root / "tools" / "profiler" / "bin" / "msprof",
        arch_dir / "bin" / "msprof",
        resolved_root / "bin" / "msprof",
    )
    msprof_bin = next((path for path in msprof_candidates if path.is_file()), msprof_candidates[0])

    return Cann9Installation(
        cann_root=resolved_root,
        arch_dir=arch_dir,
        arch=arch,
        version=version,
        major_version=major,
        minor_version=minor,
        innerversion=innerversion,
        acl_include_dir=acl_include_dir,
        mspti_include_dir=mspti_include_dir,
        libascendcl_so=libascendcl_so,
        libmsprofiler_so=libmsprofiler_so,
        libmspti_so=libmspti_so,
        msprof_bin=msprof_bin,
    )


def discover_cann9(
    cann_root: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    ascend_base: str | os.PathLike[str] = "/usr/local/Ascend",
    host_machine: str | None = None,
) -> Cann9Installation:
    """Discover the toolkit without requiring optional profiling components."""

    require_linux_capture()

    if cann_root is not None:
        return _validate_cann9_root(
            Path(cann_root).expanduser(), host_machine=host_machine
        )

    errors: list[str] = []
    legacy_install = None
    for candidate in candidate_cann_roots(environ=env, ascend_base=ascend_base):
        if not candidate.exists():
            continue
        try:
            install = _validate_cann9_root(candidate, host_machine=host_machine)
        except ProfilerUsageError as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        if install.major_version >= 9:
            return install
        if legacy_install is None:
            legacy_install = install

    if legacy_install is not None:
        return legacy_install  # Preserve version diagnostics when no CANN 9.x is available.
    detail = "; ".join(errors) if errors else f"no CANN installation under {ascend_base}"
    raise ProfilerUsageError(
        f"unable to locate a valid CANN installation ({detail})"
    )


def require_linux_capture() -> None:
    if sys.platform != "linux":
        raise ProfilerUsageError("native NPU capture requires a Linux Ascend host")


def resolve_msprof(install: Cann9Installation | None, *, allow_host_msprof: bool = True) -> str | None:
    msprof_bin = getattr(install, "msprof_bin", None)
    candidates = [Path(msprof_bin)] if msprof_bin else []
    for name in ("arch_dir", "cann_root"):
        if directory := getattr(install, name, None):
            candidates.append(Path(directory) / "bin" / "msprof")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    return _host_exec.which_native("msprof") if allow_host_msprof else None


def capability_matrix(
    install: Cann9Installation | None,
    *,
    gear: str = "fast",
    allow_host_msprof: bool = True,
    probe_timeout_s: float = 10.0,
) -> dict[str, object]:
    """Select a backend for one gear using an isolated, bounded runtime ABI probe."""
    require_linux_capture()
    if not math.isfinite(probe_timeout_s) or probe_timeout_s <= 0:
        raise ProfilerUsageError(f"probe_timeout_s must be finite and > 0, got {probe_timeout_s}")
    version = (getattr(install, "major_version", 0), getattr(install, "minor_version", 0))
    result: dict[str, object] = {
        "native_shim": False,
        "msprof": resolve_msprof(install, allow_host_msprof=allow_host_msprof),
        "cann_version": getattr(install, "version", None),
        "missing_paths": [],
        "probe_timed_out": False,
        "probe_exit_code": None,
        "probe_stderr": "",
        "probe_error": None,
    }
    if not isinstance(install, Cann9Installation):
        return {**result, "probe_reason": "CANN installation unavailable"}
    if version < (9, 2):
        return {**result, "probe_reason": "CANN version is below 9.2"}

    acl = install.acl_include_dir / "acl"
    profiler_header = acl / "acl_prof.h"
    deep = gear.strip().lower() in {"deep", "l2", "gear2", "aclprof"}
    backend = install.libmsprofiler_so if deep else install.libmspti_so
    symbols = _PROFILER_SYMBOLS["deep" if deep else "fast"]
    paths = (
        acl / "acl_rt.h", profiler_header, install.mspti_include_dir / "mspti.h",
        install.libascendcl_so, backend,
    )
    try:
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            return {**result, "missing_paths": missing, "probe_reason": "missing ABI paths"}
        if deep and not result["msprof"]:
            return {**result, "probe_reason": "msprof executable unavailable for deep capture"}
        if deep and "ACL_PROF_AICORE_SHAPE" not in profiler_header.read_text(encoding="utf-8", errors="replace"):
            return {**result, "probe_reason": f"{profiler_header} lacks ACL_PROF_AICORE_SHAPE"}

        probe_env = build_cann_runtime_env(install)
        probe_env.pop("LD_PRELOAD", None)
        probe = run_owned(ProcessSpec(
            argv=(sys.executable, "-I", "-S", "-c",
                  "import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); "
                  "lib.aclrtApiInjectionSetFunc; lib.aclrtApiInjectionGetFunc; "
                  "backend = ctypes.CDLL(sys.argv[2]); "
                  "tuple(getattr(backend, symbol) for symbol in sys.argv[3:])",
                  str(install.libascendcl_so), str(backend), *symbols),
            deadline=Deadline.from_timeout(probe_timeout_s, cleanup_grace_s=0.0),
            env_overrides=tuple(probe_env.items()),
            env_unset=("LD_PRELOAD",), max_capture_bytes=1024,
        ))
    except TimeoutError:
        raise
    except OSError as exc:
        return {**result, "probe_reason": "ABI probe I/O error", "probe_error": str(exc)}

    native = not probe.timed_out and not probe.cancelled and probe.exit_code == 0
    reason = "ABI probe passed"
    if probe.timed_out:
        reason = f"ABI probe timed out after {probe_timeout_s:g}s"
    elif probe.cancelled:
        reason = "ABI probe cancelled"
    elif not native:
        reason = "ABI probe failed"
    return {
        **result,
        "native_shim": native,
        "probe_reason": reason,
        "probe_timed_out": probe.timed_out,
        "probe_exit_code": probe.exit_code,
        "probe_stderr": probe.stderr.decode("utf-8", errors="replace").strip(),
    }


def build_cann_runtime_env(
    install: Cann9Installation,
    base_env: Mapping[str, str] | None = None,
    *,
    driver_root: str | os.PathLike[str] = "/usr/local/Ascend/driver",
    cpu_only: bool = False,
) -> dict[str, str]:
    """Return a clean environment matching CANN 9.x ``set_env.sh`` + MSPTI/profiler."""

    env = dict(os.environ if base_env is None else base_env)
    drv = Path(driver_root).expanduser().resolve()
    root = Path(install.cann_root).expanduser().resolve()
    arch_dir = Path(install.arch_dir).expanduser().resolve()
    tiling_dir = (
        root / "opp" / "built-in" / "op_impl" / "ai_core" / "tbe" / "op_tiling" / "lib" / "linux" / install.arch
    )
    lib_dirs = [
        root / "lib64",
        root / "lib64" / "plugin" / "opskernel",
        root / "lib64" / "plugin" / "nnengine",
        arch_dir / "lib64",
        arch_dir / "lib64" / "plugin" / "opskernel",
        arch_dir / "lib64" / "plugin" / "nnengine",
        tiling_dir,
        root / "tools" / "mspti" / "lib64",
        arch_dir / "tools" / "mspti" / "lib64",
        root / "tools" / "profiler" / "lib64",
    ]
    driver_dirs = (drv / "lib64", drv / "lib64" / "common", drv / "lib64" / "driver")
    if cpu_only:
        # Only resolve missing driver symbols from devlib. Its other stubs
        # cannot replace the real CANN libraries needed by torch_npu.
        devlib = arch_dir / "devlib"
        if not (devlib / "libascend_hal.so").is_file():
            raise ProfilerUsageError(f"--cpu-only requires the CANN offline library under {devlib}")
        lib_dirs.append(devlib)
    else:
        lib_dirs.extend(driver_dirs)
    ordered_libs: list[str] = []
    for p in lib_dirs:
        s = str(p)
        if p.is_dir() and s not in ordered_libs:
            ordered_libs.append(s)
    for item in env.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if item and item not in ordered_libs:
            ordered_libs.append(item)
    if not cpu_only and not any((p / "libascend_hal.so").is_file() for p in driver_dirs):
        for devlib in (root / "devlib", arch_dir / "devlib"):
            s = str(devlib)
            if devlib.is_dir() and s not in ordered_libs:
                ordered_libs.append(s)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(ordered_libs)

    env["ASCEND_HOME_PATH"] = str(root)
    env["ASCEND_TOOLKIT_HOME"] = str(root)
    env["ASCEND_AICPU_PATH"] = str(root)
    if (root / "opp").is_dir():
        env["ASCEND_OPP_PATH"] = str(root / "opp")
    if (root / "toolkit").is_dir():
        env["TOOLCHAIN_HOME"] = str(root / "toolkit")

    py_dirs = [
        str(p)
        for p in (
            root / "python" / "site-packages",
            arch_dir / "python" / "site-packages",
            root / "latest" / "python" / "site-packages",
            arch_dir / "fwkplugin" / "python" / "site-packages",
            root / "opp" / "built-in" / "op_impl" / "ai_core" / "tbe",
        )
        if p.is_dir()
    ]
    if py_dirs:
        for item in env.get("PYTHONPATH", "").split(os.pathsep):
            if item and item not in py_dirs:
                py_dirs.append(item)
        env["PYTHONPATH"] = os.pathsep.join(py_dirs)

    bin_dirs = [
        str(p)
        for p in (
            root / "bin",
            root / "tools" / "ccec_compiler" / "bin",
            root / "tools" / "profiler" / "bin",
            arch_dir / "bin",
        )
        if p.is_dir()
    ]
    for item in env.get("PATH", "").split(os.pathsep):
        if item and item not in bin_dirs:
            bin_dirs.append(item)
    env["PATH"] = os.pathsep.join(bin_dirs)
    return env


def default_shim_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    env_map = os.environ if env is None else env
    data_home = (env_map.get("MINDIE_DATA_HOME") or "").strip()
    if data_home:
        root = Path(data_home).expanduser()
    else:
        root = Path.home() / ".local" / "share" / "mindie"
    return (root / "profiler" / "cann9_shim").resolve()


def shim_source_path() -> Path:
    path = Path(__file__).resolve().with_name(SHIM_SOURCE_FILENAME)
    if not path.is_file():
        raise ProfilerError(f"missing native capture C source: {path}")
    return path


def validate_shim_lru_max(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= SHIM_CACHE_MAX_ENTRIES:
        raise ProfilerUsageError(f"--shim-lru-max must be in 1..{SHIM_CACHE_MAX_ENTRIES}, got {limit!r}")


def _shim_sources() -> tuple[Path, bytes, bytes]:
    source = shim_source_path()
    header = source.with_name(SHIM_HEADER_FILENAME)
    if not header.is_file():
        raise ProfilerError(f"missing native capture C header: {header}")
    source_bytes, header_bytes = source.read_bytes(), header.read_bytes()
    if not source_bytes.strip() or not header_bytes.strip():
        raise ProfilerError("empty packaged native capture C source or header")
    return source, source_bytes, header_bytes


def check_capture_shim(
    cann_root: str | None = None, *, gear: str = "fast",
) -> dict[str, object]:
    """Check packaged sources offline and probe the toolkit ABI when present."""
    from .native_capture_shm import MINDIE_CAPTURE_ABI_VERSION

    source, source_bytes, header_bytes = _shim_sources()
    symbols = (*_INJECTION_SYMBOLS, *_PROFILER_SYMBOLS[gear])
    header_version = re.search(rb"(?m)^#define\s+MINDIE_CAPTURE_ABI_VERSION\s+(\d+)[uU]?\s*$", header_bytes)
    if not header_version or int(header_version[1]) != MINDIE_CAPTURE_ABI_VERSION:
        raise ProfilerError("packaged capture shim shared-memory ABI version does not match the controller")
    if f'#include "{SHIM_HEADER_FILENAME}"'.encode() not in source_bytes:
        raise ProfilerError("packaged capture shim source omits its ABI header")
    if missing := [name for name in symbols if name.encode() not in source_bytes + header_bytes]:
        raise ProfilerError(f"packaged capture shim source omits required symbols: {', '.join(missing)}")
    result: dict[str, object] = {
        "schema_version": "mindie-profiler-shim-check/1", "gear": gear,
        "shim_abi_version": SHIM_ABI_VERSION,
        "shared_memory_abi_version": MINDIE_CAPTURE_ABI_VERSION,
        "required_symbols": list(symbols),
        "source_sha256": {
            source.name: hashlib.sha256(source_bytes).hexdigest(),
            SHIM_HEADER_FILENAME: hashlib.sha256(header_bytes).hexdigest(),
        },
    }
    try:
        install = discover_cann9(cann_root)
    except ProfilerUsageError as exc:
        if cann_root is not None:
            raise
        result.update(abi_status="unavailable", native_shim=False, probe_reason=str(exc))
    else:
        capability = capability_matrix(install, gear=gear, allow_host_msprof=cann_root is None)
        native = capability["native_shim"]
        result.update(capability, abi_status="verified" if native else "failed")
    result["ok"] = result["abi_status"] != "failed"
    return result


def resolve_shim_compiler(compiler: str) -> str:
    candidates = ("gcc", "cc", "clang") if compiler == "gcc" else (compiler,)
    for candidate in candidates:
        if resolved := _host_exec.which_native(candidate):
            return str(Path(resolved).absolute())
    raise ProfilerError(f"failed to find C compiler {compiler!r} for CANN capture shim")


def compute_shim_cache_key(
    install: Cann9Installation, source_bytes: bytes, *, compiler: str | None = None, gear_tag: str = "fast",
) -> str:
    digest = hashlib.sha256()
    digest.update(SHIM_ABI_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(install.version.encode("utf-8"))
    digest.update(b"\0")
    digest.update(install.innerversion.encode("utf-8"))
    digest.update(b"\0")
    digest.update(install.arch.encode("utf-8"))
    digest.update(b"\0")
    paths = [install.acl_include_dir, install.mspti_include_dir, install.libascendcl_so, install.libmsprofiler_so]
    if gear_tag == "fast":
        paths.append(install.libmspti_so)
    if compiler is not None:
        paths.append(Path(compiler))
    for path in paths:
        digest.update(f"\0{path}\0{path.resolve()}".encode())
        if path.exists():
            info = path.stat()
            digest.update(f"\0{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}".encode())
    for name in ("PATH", "CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "GCC_EXEC_PREFIX", "COMPILER_PATH"):
        digest.update(f"\0{name}={os.environ.get(name, '')}".encode())
    digest.update(source_bytes)
    return digest.hexdigest()[:20]


def _sweep_stale_temporaries(target_dir: Path) -> None:
    """Retire orphaned build artifacts while holding the cache build lock."""
    trash_dir = target_dir / _BUILD_TRASH_NAME
    now = time.time()
    for pattern in _SHIM_TMP_GLOBS:
        for stale in target_dir.glob(pattern):
            try:
                info = stale.lstat()
                owned_stage = stat.S_ISDIR(info.st_mode) and stale.match(_SHIM_STAGE_GLOB)
                if (owned_stage or not stat.S_ISDIR(info.st_mode)) and now - info.st_mtime > SHIM_TMP_STALE_S:
                    retire_to_trash(stale, trash_dir)
            except TimeoutError:
                raise
            except OSError as exc:
                _dfx_trace.record_degraded("capture_shim_stale_cleanup_failed", str(exc))
                continue
    sweep_trash(trash_dir)


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("capture_shim_file_probe_failed", str(exc))
        return False


def _list_published_shims(target_dir: Path) -> list[Path]:
    published: list[Path] = []
    for candidate in target_dir.glob(_SHIM_GLOB):
        try:
            if candidate.is_file():
                published.append(candidate)
        except TimeoutError:
            raise
        except OSError as exc:
            _dfx_trace.record_degraded("capture_shim_candidate_probe_failed", str(exc))
            continue
    return published


def _prune_shim_cache(
    target_dir: Path,
    *,
    keep: Path,
    shim_lru_max: int = SHIM_CACHE_MAX_ENTRIES,
) -> None:
    """Bound published shim variants; lock files are never eviction targets.

    A shim that is currently mapped cannot be unlinked on Windows; failure is
    best effort so retention never turns a successful build into a failure.
    The stable ``.cann_abi_build.lock`` and any legacy per-variant locks keep
    their inode identity for the whole lifetime of the cache directory.
    """

    limit = max(1, int(shim_lru_max))
    published = _list_published_shims(target_dir)
    keep_key = os.path.abspath(str(keep))
    others = [path for path in published if os.path.abspath(str(path)) != keep_key]
    if len(others) + 1 <= limit:
        return

    def _mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except TimeoutError:
            raise
        except OSError as exc:
            _dfx_trace.record_degraded("capture_shim_mtime_probe_failed", str(exc))
            return 0

    others.sort(key=_mtime)
    superseded = others[: len(others) - (limit - 1)]
    for victim in superseded:
        try:
            victim.unlink(missing_ok=True)
        except TimeoutError:
            raise
        except OSError as exc:
            _dfx_trace.record_degraded("capture_shim_prune_failed", str(exc))
            continue


def _compile_shim(
    install: Cann9Installation,
    *,
    gear_tag: str,
    so_path: Path,
    src_path: Path,
    compiler: str,
    deadline: Deadline,
) -> None:
    """Compile one unpublished shim object with a collision-free temp name."""

    acl_lib_dir = install.libascendcl_so.parent
    mspti_lib_dir = install.libmspti_so.parent
    rpath = (
        f"{mspti_lib_dir}:{acl_lib_dir}"
        if gear_tag == "fast"
        else str(acl_lib_dir)
    )
    with tempfile.TemporaryDirectory(dir=so_path.parent, prefix=f".{so_path.name}.tmp.") as stage:
        tmp_so = Path(stage) / so_path.name
        cmd = [
            compiler,
            "-shared",
            "-fPIC",
            "-O2",
            "-std=gnu11",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            *(["-DMINDIE_CAPTURE_MSPTI_ONLY"] if gear_tag == "fast" else []),
            f"-I{src_path.parent}",
            "-isystem",
            str(install.mspti_include_dir),
            "-isystem",
            str(install.acl_include_dir),
            str(src_path),
            "-o",
            str(tmp_so),
            f"-L{acl_lib_dir}",
        ]
        cmd.append("-Wl,--no-as-needed")
        if gear_tag == "fast":
            cmd.extend([f"-L{mspti_lib_dir}", "-lmspti"])
        cmd.extend(
            [
                "-lascendcl",
                "-Wl,--as-needed",
                f"-Wl,-rpath,{rpath}",
                "-ldl",
                "-lpthread",
                "-lm",
            ]
        )
        compile_budget_s = deadline.remaining_s()
        try:
            proc = run_owned(ProcessSpec(
                argv=tuple(cmd), deadline=deadline, max_capture_bytes=8192,
            ))
        except TimeoutError:
            raise
        except OSError as exc:
            raise ProfilerError(
                f"failed to invoke C compiler {compiler!r} for CANN 9.x shim: {exc}"
            ) from exc
        if proc.timed_out:
            raise ShimBuildTimeoutError(
                f"C compiler {compiler!r} exceeded timeout_s={compile_budget_s:.2f}s shim build deadline"
            )
        if proc.exit_code != 0 or not _is_nonempty_file(tmp_so):
            stderr = (proc.stderr or proc.stdout).decode(errors="replace").strip()
            raise ProfilerError(
                f"failed to compile CANN 9.x capture shim (rc={proc.exit_code}): {stderr[:800]}"
            )
        with tmp_so.open("rb") as binary:
            mode = stat.S_IMODE(os.fstat(binary.fileno()).st_mode)
            staged_atomic_publish(so_path, binary, mode=mode, deadline=deadline)


def _touch_shim_recency(path: Path) -> None:
    """Refresh mtime on cache hit so ``_prune_shim_cache`` evicts true LRU."""

    try:
        os.utime(path, None)
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("capture_shim_recency_update_failed", str(exc))


def ensure_capture_shim_binary(
    install: Cann9Installation,
    *,
    gear: str = "fast",
    cache_root: str | os.PathLike[str] | None = None,
    compiler: str = "gcc",
    timeout_s: float = 45.0,
    lock_timeout_s: float | None = None,
    deadline: Deadline | None = None,
    shim_lru_max: int = SHIM_CACHE_MAX_ENTRIES,
) -> Path:
    """Compile and atomically cache ``libmindie_cann9_capture.so`` for ``install``."""

    require_linux_capture()
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ProfilerUsageError(f"compiler timeout_s must be > 0, got {timeout_s}")
    validate_shim_lru_max(shim_lru_max)
    build_deadline = Deadline.from_timeout(timeout_s, cleanup_grace_s=0.0)
    if deadline is not None:
        build_deadline = build_deadline.tighter(Deadline.from_monotonic(deadline.deadline_monotonic))
    if lock_timeout_s is not None and (not math.isfinite(lock_timeout_s) or lock_timeout_s < 0):
        raise ProfilerUsageError("shim lock_timeout_s must be finite and >= 0")
    compiler = resolve_shim_compiler(compiler)
    gear_tag = (
        "fast"
        if (gear or "fast").strip().lower() in {"fast", "l0", "l1", "gear1", "mspti"}
        else "deep"
    )
    src_path, source, header = _shim_sources()
    source_bytes = gear_tag.encode("utf-8") + b"\0" + source + b"\0" + header
    cache_key = compute_shim_cache_key(install, source_bytes, compiler=compiler, gear_tag=gear_tag)
    target_dir = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else default_shim_cache_dir()
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_ver = re.sub(r"[^0-9A-Za-z._-]+", "_", install.version)
    so_path = (
        target_dir
        / f"libmindie_cann9_capture_{gear_tag}_{safe_ver}_{install.arch}_{cache_key}.so"
    )
    lock_path = target_dir / _BUILD_LOCK_NAME
    if _is_nonempty_file(so_path) and len(_list_published_shims(target_dir)) <= shim_lru_max:
        _touch_shim_recency(so_path)
        return so_path

    if build_deadline.is_expired():
        raise ShimBuildTimeoutError("capture deadline exhausted before acquiring the shim build lock")
    lock_budget = SHIM_BUILD_LOCK_TIMEOUT_S
    if lock_timeout_s is not None:
        lock_budget = min(lock_budget, lock_timeout_s)
    effective_lock_timeout_s = max(0.0, min(lock_budget, build_deadline.remaining_s()))
    with exclusive_lock(lock_path, blocking=True, require_os=True, timeout_s=effective_lock_timeout_s) as acquired:
        if not acquired:
            raise ProfilerLockTimeoutError(f"timed out waiting for shim build lock: {lock_path}")
        _sweep_stale_temporaries(target_dir)
        if build_deadline.is_expired():
            raise ShimBuildTimeoutError("capture deadline exhausted before compiling the shim")
        if _is_nonempty_file(so_path):
            _touch_shim_recency(so_path)
        else:
            _compile_shim(
                install, gear_tag=gear_tag, so_path=so_path, src_path=src_path,
                compiler=compiler, deadline=build_deadline,
            )
        _prune_shim_cache(target_dir, keep=so_path, shim_lru_max=shim_lru_max)
        return so_path
