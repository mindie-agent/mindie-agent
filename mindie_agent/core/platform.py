# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 cross-platform paths, WSL2 DrvFS/PE detection, WindowsApps/PE32 checks, and RAM breaker.

[Role] Pure leaf platform introspection with zero internal core imports and zero child-process spawning.
[Invariants]
- Zero child-process spawning; all OS introspection uses procfs/sysfs/ctypes/stdlib.
- Zero disk side effects on import or directory resolution.
- check_local_ram_circuit_breaker is opt-in for heavy local tasks only (never called on hot CLI/MCP paths).
- Always handles TimeoutError before OSError.
"""

from __future__ import annotations

import ctypes
import logging
import ntpath
import os
import re
import stat
import struct
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, cast
from urllib.parse import quote

if TYPE_CHECKING:
    from enum import StrEnum
else:
    try:
        from enum import StrEnum
    except ImportError:
        # Remote zipapps also run on Python 3.8–3.10.
        class StrEnum(str, Enum):  # noqa: UP042 - Python 3.8–3.10 has no StrEnum.
            __str__ = str.__str__


_R = TypeVar("_R", covariant=True)


class _NativeFunction(Protocol[_R]):
    """A ctypes function with a return type determined by its configured restype."""

    argtypes: Sequence[object]
    restype: type[object]

    def __call__(self, *args: object) -> _R: ...


def _native_pointer(pointee: type[object]) -> type[object]:
    return cast("Callable[[type[object]], type[object]]", ctypes.POINTER)(pointee)


class _WindowsRegistry(Protocol):
    HKEY_LOCAL_MACHINE: int

    def OpenKey(self, key: int, sub_key: str) -> AbstractContextManager[object]: ...
    def QueryValueEx(self, key: object, value_name: str) -> tuple[object, int]: ...


class _WindowsCtypes(Protocol):
    # These attributes exist at runtime only on Windows, including when loaded lazily.
    def WinDLL(self, name: str, *, use_last_error: bool = False) -> ctypes.CDLL: ...
    def get_last_error(self) -> int: ...


_WINDOWS_CTYPES = cast(_WindowsCtypes, ctypes)


__all__ = (
    "LocalRamCheckResult",
    "LocalSwapUsage",
    "PlatformKind",
    "SwapMetricKind",
    "check_local_ram_circuit_breaker",
    "check_win_path_budget",
    "current_platform",
    "darwin_memory_pressure_reason",
    "is_pe_binary",
    "is_subpath",
    "is_win_long_paths_enabled",
    "is_windowsapps_stub",
    "is_wsl_drvfs",
    "is_wsl_windows_shim",
    "path_identity",
    "read_local_swap_usage",
    "register_platform_degraded_hook",
    "resolve_cache_home",
    "resolve_config_home",
    "resolve_data_home",
    "resolve_diagnostics_root",
    "resolve_effective_cache_home",
    "resolve_exp_ledger_path",
    "resolve_machines_path",
    "resolve_reporter_db_path",
    "is_pe_binary_header",
    "resolve_git",
    "sqlite_file_uri",
    "strip_extended_path_prefix",
    "to_win_extended_path",
    "verify_pe32_gui_subsystem",
    "which_native",
)

_MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_WSL_INTEROP_PATH = Path("/proc/sys/fs/binfmt_misc/WSLInterop")
_PROC_VERSION_PATH = Path("/proc/version")
_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_SELF_CGROUP_PATH = Path("/proc/self/cgroup")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_DARWIN_VM_PRESSURE_WARN = 2
_DARWIN_VM_PRESSURE_CRITICAL = 4

_DRVFS_TYPES = frozenset({"9p", "drvfs"})
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_IMAGE_SUBSYSTEM_WINDOWS_GUI = 2
_PE32_MAGIC = 0x010B
_PE32_PLUS_MAGIC = 0x020B
_MAX_PE_HEADER_OFFSET = 16 * 1024 * 1024
_WIN_EXTENDED_PATH_THRESHOLD = 240
_MOUNTINFO_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_WIN_DRIVE_BYTES_RE = re.compile(rb"[A-Za-z]:\\")

_WHICH_LOCK = threading.Lock()
_DEGRADED_HOOK: Callable[[str, str], None] | None = None
_WHICH_CACHE: dict[tuple[str, tuple[str, ...], str, str, str, tuple[Path, int, int] | None], Path | None] = {}
_WHICH_CACHE_MAX = 256
_DEFAULT_WSL_INTEROP_PATH = _WSL_INTEROP_PATH
_DEFAULT_PROC_VERSION_PATH = _PROC_VERSION_PATH
_LINUX_WSL_PROC_CACHE: bool | None = None


def register_platform_degraded_hook(cb: Callable[[str, str], None] | None) -> None:
    """Register a dependency-inverted callback for Tier-0/1 platform degradation signals."""
    global _DEGRADED_HOOK
    _DEGRADED_HOOK = cb


def _notify_degraded(code: str, detail: str) -> None:
    """Emit a degradation signal without introducing upward imports into observability."""
    cb: object = _DEGRADED_HOOK
    if cb is None:
        obs_mod = sys.modules.get("mindie_agent.core.observability")
        cb = cast("Mapping[str, object]", vars(obs_mod)).get("record_degraded") if obs_mod is not None else None
    if callable(cb):
        try:
            cast("Callable[[str, str], None]", cb)(code, detail)
        except TimeoutError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).warning("platform_observer_failed: %s", type(exc).__name__)
    else:
        logging.getLogger(__name__).warning("%s: %s", code, detail)


class PlatformProbeError(RuntimeError):
    """The operating system could not supply a trustworthy host measurement."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(f"{error_code}: {message}")
        self.error_code = error_code


class PlatformKind(StrEnum):
    DARWIN = "darwin"
    LINUX = "linux"
    WSL2 = "wsl2"
    WIN32 = "win32"


SwapMetricKind = Literal["swap", "commit_charge", "darwin_dynamic_swap"]


@dataclass(frozen=True, slots=True)
class LocalSwapUsage:
    """Local swap or Windows commit telemetry. Darwin used_pct is relative to physical RAM."""

    total_bytes: int
    used_bytes: int
    free_bytes: int
    used_pct: float
    platform: PlatformKind
    metric_kind: SwapMetricKind = "swap"
    commit_total_bytes: int = 0
    commit_used_bytes: int = 0
    commit_free_bytes: int = 0
    commit_used_pct: float = 0.0
    pagefile_total_bytes: int = 0
    vm_pressure_level: int = 0


@dataclass(frozen=True, slots=True)
class LocalRamCheckResult:
    """Local RAM and pressure check. Darwin swap_used_pct is relative to physical RAM."""

    ok: bool
    available_bytes: int
    required_min_bytes: int
    total_bytes: int
    platform: PlatformKind
    remediation: str | None = None
    swap_total_bytes: int = 0
    swap_used_bytes: int = 0
    swap_used_pct: float = 0.0
    swap_saturated: bool = False
    max_swap_used_pct: float = 80.0
    swap_metric_kind: SwapMetricKind = "swap"
    commit_total_bytes: int = 0
    commit_used_bytes: int = 0
    commit_used_pct: float = 0.0
    vm_pressure_level: int = 0


def _is_wsl_environment(
    *,
    interop_path: Path | None = None,
    proc_version_path: Path | None = None,
) -> bool:
    global _LINUX_WSL_PROC_CACHE
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    eff_interop = _WSL_INTEROP_PATH if interop_path is None else interop_path
    eff_version = _PROC_VERSION_PATH if proc_version_path is None else proc_version_path
    use_cache = (
        interop_path is None
        and proc_version_path is None
        and eff_interop == _DEFAULT_WSL_INTEROP_PATH
        and eff_version == _DEFAULT_PROC_VERSION_PATH
    )
    if use_cache and _LINUX_WSL_PROC_CACHE is not None:
        return _LINUX_WSL_PROC_CACHE
    try:
        if eff_interop.exists():
            if use_cache:
                _LINUX_WSL_PROC_CACHE = True
            return True
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("wsl_interop_probe_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False
    try:
        version_text = eff_version.read_text(encoding="utf-8", errors="ignore").lower()
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("wsl_proc_version_read_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False
    result = "microsoft" in version_text
    if use_cache:
        _LINUX_WSL_PROC_CACHE = result
    return result


def current_platform(
    *,
    interop_path: Path | None = None,
    proc_version_path: Path | None = None,
) -> PlatformKind:
    """Detect the current host platform without spawning subprocesses."""
    host_platform = sys.platform
    if host_platform == "darwin":
        return PlatformKind.DARWIN
    if host_platform == "win32":
        return PlatformKind.WIN32
    if host_platform.startswith("linux"):
        return (
            PlatformKind.WSL2
            if _is_wsl_environment(interop_path=interop_path, proc_version_path=proc_version_path)
            else PlatformKind.LINUX
        )
    return PlatformKind.LINUX


def _unescape_mount_path(raw: str) -> str:
    def unescape(match: re.Match[str]) -> str:
        return chr(int(cast(str, match.group(1)), 8))

    return _MOUNTINFO_OCTAL_RE.sub(unescape, raw)


def _parse_mountinfo_text(content: str) -> tuple[tuple[str, str], ...]:
    entries: list[tuple[str, str]] = []
    for line in content.splitlines():
        left, separator, right = line.partition(" - ")
        left_parts, right_parts = left.split(), right.split()
        if not separator or len(left_parts) < 6 or len(right_parts) < 3:
            raise ValueError("Malformed mountinfo record")
        mount_point = _unescape_mount_path(left_parts[4])
        if not mount_point.startswith("/"):
            raise ValueError("Invalid mountinfo mount point")
        entries.append((mount_point, right_parts[0].lower()))
    return tuple(entries)


def _mountinfo_signature(mountinfo_path: Path) -> tuple[Path, int, int]:
    try:
        st = mountinfo_path.stat()
        return (mountinfo_path.absolute(), st.st_mtime_ns, st.st_size)
    except TimeoutError:
        raise
    except OSError:
        return (mountinfo_path.absolute(), 0, 0)


def _match_mount_fs_type(real_path: str, entries: Sequence[tuple[str, str]]) -> str | None:
    best_len = -1
    best_fs: str | None = None
    for mount_point, fs_type in entries:
        if mount_point == "/":
            matched = real_path.startswith("/")
        else:
            trimmed = mount_point.rstrip("/")
            matched = real_path == trimmed or real_path.startswith(trimmed + "/")
        if matched and len(mount_point) > best_len:
            best_len = len(mount_point)
            best_fs = fs_type
    return best_fs


def is_wsl_drvfs(path: Path | str, *, mountinfo_path: Path | None = None) -> bool:
    """Classify WSL mounts or raise WSL_MOUNT_TYPE_UNKNOWN when classification fails."""
    if not os.environ.get("WSL_DISTRO_NAME") and current_platform() is not PlatformKind.WSL2:
        return False
    target = _MOUNTINFO_PATH if mountinfo_path is None else mountinfo_path
    try:
        entries = _parse_mountinfo_text(target.read_text(encoding="utf-8", errors="surrogateescape"))
        fs_type = _match_mount_fs_type(os.path.realpath(path), entries)
        if fs_type is None:
            raise ValueError("No matching mount record")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        detail = f"Cannot classify the mount for {path} using {target}: {exc}"
        _notify_degraded("wsl_mount_type_unknown", detail)
        raise PlatformProbeError("WSL_MOUNT_TYPE_UNKNOWN", detail) from exc
    return fs_type in _DRVFS_TYPES


class _WinStat(Protocol):
    st_reparse_tag: int
    st_file_attributes: int


class _WindowsOSError(Protocol):
    winerror: int | None


def is_windowsapps_stub(path: Path | str) -> bool:
    """Return True if path is a zero-byte or reparse-point stub inside WindowsApps."""
    normalized = strip_extended_path_prefix(path).replace("\\", "/")
    parts = [part.lower() for part in normalized.split("/") if part]
    if "windowsapps" not in parts:
        return False
    try:
        st = os.lstat(path)
    except TimeoutError:
        raise
    except OSError as exc:
        if sys.platform == "win32":
            try:
                if cast(_WindowsOSError, exc).winerror in {5, 1920}:
                    return True
            except AttributeError:
                # OSError instances created without a Win32 error code lack winerror.
                _notify_degraded("windowsapps_stub_probe_failed", type(exc).__name__)
                return False
        _notify_degraded("windowsapps_stub_probe_failed", type(exc).__name__)
        return False
    if st.st_size == 0:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    if os.name != "nt":
        return False
    win_stat = cast(_WinStat, st)
    return win_stat.st_reparse_tag != 0 or bool(win_stat.st_file_attributes & _FILE_ATTRIBUTE_REPARSE_POINT)


def is_pe_binary_header(header: bytes) -> bool:
    """Recognize the DOS MZ magic used by PE images."""
    return header.startswith(b"MZ")


def is_pe_binary(path: Path | str) -> bool:
    """Return True if the target file starts with the DOS/PE 'MZ' magic bytes."""
    try:
        with open(path, "rb") as fh:
            return is_pe_binary_header(fh.read(2))
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("pe_header_read_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False


def verify_pe32_gui_subsystem(path: Path | str) -> bool:
    """Return True iff path is a valid PE32/PE32+ image targeting IMAGE_SUBSYSTEM_WINDOWS_GUI (2)."""
    try:
        with open(path, "rb") as fh:
            dos_header = fh.read(0x40)
            if len(dos_header) < 0x40 or dos_header[:2] != b"MZ":
                return False
            (pe_offset,) = cast("tuple[int]", struct.unpack_from("<I", dos_header, 0x3C))
            if pe_offset < 0x40 or pe_offset > _MAX_PE_HEADER_OFFSET:
                return False
            fh.seek(pe_offset)
            pe_and_coff = fh.read(24)
            if len(pe_and_coff) < 24 or pe_and_coff[:4] != b"PE\x00\x00":
                return False
            (opt_header_size,) = cast("tuple[int]", struct.unpack_from("<H", pe_and_coff, 20))
            if opt_header_size < 70:
                return False
            opt_head = fh.read(70)
            if len(opt_head) < 70:
                return False
            (magic,) = cast("tuple[int]", struct.unpack_from("<H", opt_head, 0))
            if magic not in (_PE32_MAGIC, _PE32_PLUS_MAGIC):
                return False
            (subsystem,) = cast("tuple[int]", struct.unpack_from("<H", opt_head, 68))
            return subsystem == _IMAGE_SUBSYSTEM_WINDOWS_GUI
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("pe_subsystem_read_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False


def is_wsl_windows_shim(path: Path | str) -> bool:
    """Return True if path is a Windows npm cmd-shim/CRLF/exe script incompatible with native WSL2."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("wsl_shim_read_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False
    if not head:
        return False
    if head[:2] == b"MZ":
        return True
    if not head.startswith(b"#!"):
        return False
    if b"\r\n" in head:
        return True
    lower = head.lower()
    if b".exe" in lower or b"cygpath" in lower:
        return True
    return _WIN_DRIVE_BYTES_RE.search(head) is not None


def _is_candidate_usable(cand: Path, plat: PlatformKind, mountinfo_path: Path) -> bool:
    try:
        if not cand.is_file():
            return False
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("executable_probe_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return False
    if is_windowsapps_stub(cand):
        return False
    if plat is PlatformKind.WIN32:
        if not cand.suffix:
            return is_pe_binary(cand)
        return True
    if not os.access(cand, os.X_OK):
        return False
    if plat is PlatformKind.WSL2:
        cand_str = str(cand)
        if (cand_str.startswith("/mnt/") or is_wsl_drvfs(cand, mountinfo_path=mountinfo_path)) and (
            is_pe_binary(cand) or is_wsl_windows_shim(cand)
        ):
            return False
    return True


def _candidate_names(name: str, plat: PlatformKind, pathext_env: str) -> tuple[str, ...]:
    if plat is not PlatformKind.WIN32:
        return (name,)
    exts = [ext for ext in pathext_env.split(os.pathsep) if ext] if pathext_env else [
        ".COM",
        ".EXE",
        ".BAT",
        ".CMD",
    ]
    lower_name = name.lower()
    if any(lower_name.endswith(ext.lower()) for ext in exts):
        return (name,)
    # On Windows, PATHEXT candidates (.EXE/.CMD/.BAT/...) MUST precede extensionless files
    # so npm POSIX shims (e.g. `codex` next to `codex.cmd`) never shadow executable wrappers.
    return tuple([*(f"{name}{ext}" for ext in exts), name])


def _lookup_env_value(env: Mapping[str, str], key: str, *, case_insensitive: bool) -> str:
    if key in env:
        return env[key]
    if not case_insensitive:
        return ""
    folded = key.casefold()
    for env_key, env_val in env.items():
        if env_key.casefold() == folded:
            return env_val
    return ""


def which_native(
    name: str,
    *,
    extra_dirs: Sequence[Path] = (),
    mountinfo_path: Path = _MOUNTINFO_PATH,
    platform_override: PlatformKind | None = None,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Locate a native executable on PATH, skipping WindowsApps stubs and WSL2 /mnt PE/shim binaries."""
    if not name:
        return None
    plat = current_platform() if platform_override is None else platform_override
    active_env = os.environ if env is None else env
    case_insensitive = plat is PlatformKind.WIN32
    path_env = _lookup_env_value(active_env, "PATH", case_insensitive=case_insensitive)
    pathext_env = (
        _lookup_env_value(active_env, "PATHEXT", case_insensitive=True)
        if plat is PlatformKind.WIN32
        else ""
    )
    extra_tuple = tuple(str(d) for d in extra_dirs)
    mount_signature = _mountinfo_signature(mountinfo_path) if plat is PlatformKind.WSL2 else None
    cache_key = (name, extra_tuple, path_env, pathext_env, plat.value, mount_signature)

    cache_hit = False
    cached: Path | None = None
    with _WHICH_LOCK:
        if cache_key in _WHICH_CACHE:
            cache_hit = True
            cached = _WHICH_CACHE[cache_key]
    if cache_hit and (cached is None or _is_candidate_usable(cached, plat, mountinfo_path)):
        return cached

    found: Path | None = None
    has_sep = os.sep in name or (os.altsep is not None and os.altsep in name)
    if has_sep:
        direct = Path(name)
        if plat is PlatformKind.WIN32 and not direct.suffix:
            for cand_name in _candidate_names(direct.name, plat, pathext_env):
                candidate = direct.parent / cand_name
                if _is_candidate_usable(candidate, plat, mountinfo_path):
                    found = candidate
                    break
        elif _is_candidate_usable(direct, plat, mountinfo_path):
            found = direct
    else:
        search_dirs = [Path(d) for d in extra_dirs]
        search_dirs.extend(Path(p) for p in path_env.split(os.pathsep) if p)
        names = _candidate_names(name, plat, pathext_env)
        for directory in search_dirs:
            for cand_name in names:
                candidate = directory / cand_name
                if _is_candidate_usable(candidate, plat, mountinfo_path):
                    found = candidate
                    break
            if found is not None:
                break

    with _WHICH_LOCK:
        if len(_WHICH_CACHE) >= _WHICH_CACHE_MAX:
            _WHICH_CACHE.clear()
        _WHICH_CACHE[cache_key] = found
    return found


def strip_extended_path_prefix(path: Path | str) -> str:
    """Strip Windows extended-length path prefixes (\\\\?\\ and \\\\?\\UNC\\)."""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    if text.startswith("//?/UNC/"):
        return "//" + text[8:]
    if text.startswith("//?/"):
        return text[4:]
    return text


def to_win_extended_path(
    path: Path | str,
    *,
    force: bool = False,
    platform_override: PlatformKind | None = None,
) -> str:
    """Prefix Windows paths >=240 chars with \\\\?\\ (or \\\\?\\UNC\\) for MAX_PATH safety."""
    text = str(path)
    plat = current_platform() if platform_override is None else platform_override
    if not force and plat is not PlatformKind.WIN32:
        return text
    if text.startswith("\\\\?\\"):
        return text
    if text.startswith("//?/"):
        return "\\\\?\\" + text[4:].replace("/", "\\")
    is_win_abs = bool(_WIN_DRIVE_RE.match(text)) or text.startswith(("\\\\", "//"))
    if not is_win_abs:
        if sys.platform == "win32":
            text = os.path.abspath(text)
        else:
            return text
    norm = ntpath.normpath(text.replace("/", "\\"))
    if not force and len(norm) < _WIN_EXTENDED_PATH_THRESHOLD:
        return norm
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    if _WIN_DRIVE_RE.match(norm):
        return "\\\\?\\" + norm
    return norm


def is_win_long_paths_enabled() -> bool:
    """Return True on POSIX or when Windows HKLM LongPathsEnabled == 1."""
    if current_platform() is not PlatformKind.WIN32:
        return True
    host_platform = sys.platform
    if host_platform != "win32":
        return False
    try:
        import winreg

        registry = cast(_WindowsRegistry, winreg)
        with registry.OpenKey(
            registry.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            val, _ = registry.QueryValueEx(key, "LongPathsEnabled")
            return int(cast("int | str | bytes", val)) == 1
    except TimeoutError:
        raise
    except (ImportError, OSError, ValueError) as exc:
        _notify_degraded("windows_long_paths_probe_failed", f"{type(exc).__name__} (errno={exc.errno if isinstance(exc, OSError) else None})")
        return False


def check_win_path_budget(
    data_home: Path | str,
    *,
    max_len: int = 110,
    platform_override: PlatformKind | None = None,
    long_paths_enabled: bool | None = None,
) -> tuple[bool, str | None]:
    """Preflight check whether data_home fits Win11 MAX_PATH budget when LongPathsEnabled=0."""
    plat = current_platform() if platform_override is None else platform_override
    lp_enabled = is_win_long_paths_enabled() if long_paths_enabled is None else long_paths_enabled
    if plat is not PlatformKind.WIN32 or lp_enabled:
        return (True, None)
    cleaned = strip_extended_path_prefix(data_home)
    if len(cleaned) <= max_len:
        return (True, None)
    return (
        False,
        f"Windows LongPathsEnabled=0 and MINDIE_DATA_HOME length ({len(cleaned)} > {max_len}) "
        "risks MAX_PATH=260 failure; set MINDIE_DATA_HOME to a short path (e.g. C:\\ma) "
        "or enable Windows LongPathsEnabled=1.",
    )


def path_identity(path: Path | str) -> str:
    """Return a canonical normalized path identity string."""
    stripped = strip_extended_path_prefix(path)
    resolved = strip_extended_path_prefix(os.path.realpath(stripped))
    return os.path.normcase(os.path.normpath(resolved))


def sqlite_file_uri(path: Path | str, *, readonly: bool = False) -> str:
    """Build a valid RFC 8089 SQLite file: URI with extended prefixes stripped and special chars escaped."""
    cleaned = strip_extended_path_prefix(path)
    query = "?mode=ro" if readonly else ""

    if cleaned.startswith("\\\\") or cleaned.startswith("//"):
        unc_body = cleaned.lstrip("\\/").replace("\\", "/")
        parts = unc_body.split("/", 1)
        host = quote(parts[0], safe="")
        rest = quote("/" + parts[1], safe="/:") if len(parts) > 1 else ""
        return f"file://{host}{rest}{query}"

    if _WIN_DRIVE_RE.match(cleaned):
        posix_win = cleaned.replace("\\", "/")
        encoded = quote(posix_win, safe="/:")
        return f"file:///{encoded}{query}"

    abs_path = os.path.abspath(cleaned).replace("\\", "/")
    if _WIN_DRIVE_RE.match(abs_path):
        encoded = quote(abs_path, safe="/:")
        return f"file:///{encoded}{query}"
    if not abs_path.startswith("/"):
        abs_path = "/" + abs_path
    encoded = quote(abs_path, safe="/")
    return f"file://{encoded}{query}"


def is_subpath(child: Path | str, root: Path | str) -> bool:
    """Return True iff resolved child resides inside (or equals) resolved root."""
    child_norm = path_identity(child)
    root_norm = path_identity(root)
    try:
        common = os.path.commonpath([child_norm, root_norm])
    except ValueError as exc:
        _notify_degraded("path_comparison_failed", type(exc).__name__)
        return False
    return common == root_norm


def resolve_git(*, platform_override: PlatformKind | None = None) -> Path | None:
    """Locate the native git executable without spawning any subprocess."""
    plat = current_platform() if platform_override is None else platform_override
    extra: list[Path] = []
    if plat is PlatformKind.WIN32:
        for env_key, sub in (
            ("ProgramFiles", Path("Git") / "cmd"),
            ("ProgramFiles(x86)", Path("Git") / "cmd"),
            ("LOCALAPPDATA", Path("Programs") / "Git" / "cmd"),
            ("SCOOP", Path("shims")),
            ("SCOOP", Path("apps") / "git" / "current" / "cmd"),
            ("USERPROFILE", Path("scoop") / "shims"),
            ("USERPROFILE", Path("scoop") / "apps" / "git" / "current" / "cmd"),
        ):
            base = os.environ.get(env_key)
            if base:
                extra.append(Path(base) / sub)
    return which_native("git", extra_dirs=tuple(extra), platform_override=platform_override)


def resolve_config_home() -> Path:
    """Resolve MindIE-Agent configuration directory (~/.mindie by default) without creating it."""
    override = os.environ.get("MINDIE_CONFIG_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".mindie"


def resolve_data_home() -> Path:
    """Resolve MindIE-Agent persistent data directory without creating it."""
    override = os.environ.get("MINDIE_DATA_HOME")
    if override:
        return Path(override).expanduser()
    if current_platform() is PlatformKind.WIN32:
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
        return root / "mindie-agent"
    xdg = os.environ.get("XDG_DATA_HOME")
    root = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return root / "mindie-agent"


def resolve_cache_home() -> Path:
    """Resolve MindIE-Agent same-volume cache directory ($MINDIE_DATA_HOME/cache) without creating it."""
    override = os.environ.get("MINDIE_CACHE_HOME")
    if override:
        return Path(override).expanduser()
    return resolve_data_home() / "cache"


def resolve_effective_cache_home(
    data_home: Path | str | None = None, *, cache_home: Path | str | None = None,
    prefer_explicit_data_home: bool = False,
) -> Path:
    """Resolve an explicit cache, its environment override, or the data-home default."""
    if cache_home is not None:
        return Path(cache_home).expanduser()
    if data_home is not None and prefer_explicit_data_home:
        return Path(data_home).expanduser() / "cache"
    if override := os.environ.get("MINDIE_CACHE_HOME", "").strip():
        return Path(override).expanduser()
    base = resolve_data_home() if data_home is None else Path(data_home).expanduser()
    return base / "cache"


def resolve_machines_path(config_home: Path | str | None = None) -> Path:
    base = resolve_config_home() if config_home is None else Path(config_home).expanduser()
    return base / "machines.json"


def resolve_exp_ledger_path(data_home: Path | str | None = None) -> Path:
    if override := os.environ.get("MINDIE_EXP_LEDGER", "").strip():
        return Path(override).expanduser()
    base = resolve_data_home() if data_home is None else Path(data_home).expanduser()
    return base / "exp-ledger.sqlite3"


def resolve_reporter_db_path(
    diagnostics_root: Path | str | None = None, *, data_home: Path | str | None = None,
) -> Path:
    base = resolve_diagnostics_root(data_home) if diagnostics_root is None else Path(diagnostics_root).expanduser()
    return base / "state" / "reporter.sqlite3"


def resolve_diagnostics_root(
    data_home: Path | str | None = None, *, diagnostics_root: Path | str | None = None,
) -> Path:
    """Resolve an explicit diagnostics root, explicit data home, or configured default."""
    if diagnostics_root is not None:
        return Path(diagnostics_root).expanduser()
    if data_home is not None:
        return Path(data_home).expanduser() / "diagnostics"
    if override := os.environ.get("MINDIE_DIAGNOSTICS_ROOT"):
        return Path(override).expanduser()
    return resolve_data_home() / "diagnostics"


def _read_linux_memory_counters(
    meminfo_path: Path | None, keys: tuple[str, str], error_code: str,
) -> tuple[int, int]:
    target = _PROC_MEMINFO_PATH if meminfo_path is None else meminfo_path
    counters: dict[str, int] = {}
    try:
        for line in target.read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key not in keys:
                continue
            fields = value.split()
            if (len(fields) != 2 or not fields[0].isdigit()
                    or fields[1] != "kB" or key in counters):
                raise ValueError(f"Invalid {key} counter")
            counters[key] = int(fields[0]) * 1024
        total, free = (counters[key] for key in keys)
        if free > total or (keys[0] == "MemTotal" and total == 0):
            raise ValueError(f"Inconsistent {keys[0]} and {keys[1]} counters")
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise PlatformProbeError(error_code, f"Cannot read {keys} from {target}: {exc}") from exc
    return total, free


def _read_linux_meminfo(meminfo_path: Path | None = None) -> tuple[int, int]:
    return _read_linux_memory_counters(
        meminfo_path, ("MemTotal", "MemAvailable"), "PHYSICAL_MEMORY_PROBE_UNAVAILABLE",
    )


def _read_linux_memory_budget(
    *,
    meminfo_path: Path | None = None,
    cgroup_path: Path | None = None,
    cgroup_root: Path | None = None,
) -> tuple[int, int]:
    total, available = _read_linux_meminfo(meminfo_path)
    eff_cgroup_path = _PROC_SELF_CGROUP_PATH if cgroup_path is None else cgroup_path
    eff_cgroup_root = _CGROUP_V2_ROOT if cgroup_root is None else cgroup_root
    try:
        memberships = eff_cgroup_path.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
        member = next((line[3:] for line in memberships if line.startswith("0::")), None)
        if member is None:
            return total, available
        relative = Path(member.lstrip("/"))
        if ".." in relative.parts:
            raise ValueError(f"Cgroup membership escapes the mounted hierarchy: {member}")
        group = eff_cgroup_root / relative if str(relative) not in ("", ".") else eff_cgroup_root
        for ancestor in (group, *group.parents):
            limit_path = ancestor / "memory.max"
            try:
                limit = limit_path.read_text(encoding="ascii").strip()
            except FileNotFoundError:
                # The memory controller can be absent at a level, including the root.
                limit = "max"
            if limit != "max":
                usage = (ancestor / "memory.current").read_text(encoding="ascii").strip()
                if not (limit.isdecimal() and usage.isdecimal()):
                    raise ValueError(f"Invalid cgroup memory counters at {ancestor}")
                total = min(total, int(limit))
                available = min(available, max(0, int(limit) - int(usage)))
            if ancestor == eff_cgroup_root:
                break
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PlatformProbeError(
            "PHYSICAL_MEMORY_PROBE_UNAVAILABLE", f"Cannot read cgroup v2 memory budget: {exc}",
        ) from exc
    return total, available


class _CFieldOffset(Protocol):
    offset: int


class _DarwinVMStatisticsLayout(Protocol):
    purgeable_count: _CFieldOffset


class _DarwinVMStatistics64(ctypes.Structure):
    free_count: int
    inactive_count: int
    purgeable_count: int

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


def _load_darwin_memory_library(error_code: str) -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        sysctlbyname = cast("_NativeFunction[int]", lib.sysctlbyname)
        sysctlbyname.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, _native_pointer(ctypes.c_size_t),
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        sysctlbyname.restype = ctypes.c_int
    except TimeoutError:
        raise
    except (OSError, AttributeError) as exc:
        raise PlatformProbeError(error_code, f"Cannot load Darwin memory telemetry: {exc}") from exc
    return lib


def _read_darwin_sysctl(
    lib: ctypes.CDLL, name: bytes, value: ctypes.Structure | ctypes.c_uint64 | ctypes.c_int32, error_code: str,
) -> None:
    size = ctypes.c_size_t(ctypes.sizeof(value))
    ctypes.set_errno(0)
    result = cast("_NativeFunction[int]", lib.sysctlbyname)(name, ctypes.byref(value), ctypes.byref(size), None, 0)
    if result != 0 or size.value != ctypes.sizeof(value):
        raise PlatformProbeError(
            error_code, f"Darwin {name!r} probe failed (status={result}, errno={ctypes.get_errno()}, size={size.value})",
        )


def _read_darwin_physical_total(lib: ctypes.CDLL, error_code: str) -> int:
    total = ctypes.c_uint64()
    _read_darwin_sysctl(lib, b"hw.memsize", total, error_code)
    if not total.value:
        raise PlatformProbeError(error_code, "Darwin physical memory total is zero")
    return total.value


def _read_darwin_memory() -> tuple[int, int]:
    error_code = "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"
    lib = _load_darwin_memory_library(error_code)
    try:
        lib.mach_host_self.restype = ctypes.c_uint32
        host_page_size = cast("_NativeFunction[int]", lib.host_page_size)
        host_page_size.argtypes = [ctypes.c_uint32, _native_pointer(ctypes.c_size_t)]
        host_page_size.restype = ctypes.c_int
        host_statistics64 = cast("_NativeFunction[int]", lib.host_statistics64)
        host_statistics64.argtypes = [
            ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, _native_pointer(ctypes.c_uint32),
        ]
        host_statistics64.restype = ctypes.c_int
    except AttributeError as exc:
        raise PlatformProbeError(error_code, f"Darwin memory API unavailable: {exc}") from exc

    total = _read_darwin_physical_total(lib, error_code)
    host = cast("_NativeFunction[int]", lib.mach_host_self)()
    page_size = ctypes.c_size_t()
    result = host_page_size(host, ctypes.byref(page_size))
    if result != 0 or not page_size.value:
        raise PlatformProbeError(error_code, f"Darwin host_page_size failed (status={result})")
    vm_stat = _DarwinVMStatistics64()
    word_size = ctypes.sizeof(ctypes.c_uint32)
    count = ctypes.c_uint32(ctypes.sizeof(vm_stat) // word_size)
    result = host_statistics64(host, 4, ctypes.byref(vm_stat), ctypes.byref(count))
    if result != 0 or count.value * word_size <= cast(_DarwinVMStatisticsLayout, _DarwinVMStatistics64).purgeable_count.offset:
        raise PlatformProbeError(
            error_code, f"Darwin host_statistics64 failed (status={result}, count={count.value})",
        )
    available = (vm_stat.free_count + vm_stat.inactive_count + vm_stat.purgeable_count) * page_size.value
    if available > total:
        raise PlatformProbeError(error_code, "Inconsistent Darwin physical memory counters")
    return total, available


class _WinMemoryStatusEx(ctypes.Structure):
    dwLength: int
    ullTotalPhys: int
    ullAvailPhys: int
    ullTotalPageFile: int
    ullAvailPageFile: int

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _read_win32_memory_status(error_code: str) -> _WinMemoryStatusEx:
    try:
        kernel32 = _WINDOWS_CTYPES.WinDLL("kernel32", use_last_error=True)
        probe = cast("_NativeFunction[int]", kernel32.GlobalMemoryStatusEx)
    except TimeoutError:
        raise
    except (OSError, AttributeError) as exc:
        raise PlatformProbeError(error_code, f"GlobalMemoryStatusEx unavailable: {exc}") from exc
    probe.argtypes = [_native_pointer(cast("type[ctypes.Structure]", _WinMemoryStatusEx))]
    probe.restype = ctypes.c_int
    status = _WinMemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if not probe(ctypes.byref(status)):
        raise PlatformProbeError(
            error_code, f"GlobalMemoryStatusEx failed (winerror={_WINDOWS_CTYPES.get_last_error()})",
        )
    return status


def _read_win32_memory() -> tuple[int, int]:
    code = "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"
    status = _read_win32_memory_status(code)
    total, available = status.ullTotalPhys, status.ullAvailPhys
    if not total or available > total:
        raise PlatformProbeError(code, "Inconsistent Windows physical memory counters")
    return total, available


def _read_linux_swapinfo(meminfo_path: Path | None = None) -> tuple[int, int, int]:
    total, free = _read_linux_memory_counters(
        meminfo_path, ("SwapTotal", "SwapFree"), "SWAP_PROBE_UNAVAILABLE",
    )
    return total, total - free, free


class _DarwinXswUsage(ctypes.Structure):
    """macOS <sys/sysctl.h> struct xsw_usage returned by sysctlbyname('vm.swapusage')."""

    xsu_total: int
    xsu_avail: int
    xsu_used: int

    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_int32),
    ]


def _read_darwin_swap() -> LocalSwapUsage:
    code = "SWAP_PROBE_UNAVAILABLE"
    lib = _load_darwin_memory_library(code)
    xsw = _DarwinXswUsage()
    _read_darwin_sysctl(lib, b"vm.swapusage", xsw, code)
    total, used, free = xsw.xsu_total, xsw.xsu_used, xsw.xsu_avail
    if used > total or free > total:
        raise PlatformProbeError(code, "Inconsistent Darwin swap counters")
    pressure = ctypes.c_int32()
    _read_darwin_sysctl(lib, b"kern.memorystatus_vm_pressure_level", pressure, code)
    phys_total = _read_darwin_physical_total(lib, code)
    # Dynamic swapfile allocation measures current backing space. Use physical RAM for pressure.
    return LocalSwapUsage(
        total_bytes=total,
        used_bytes=used,
        free_bytes=free,
        used_pct=used / phys_total * 100.0,
        platform=PlatformKind.DARWIN,
        metric_kind="darwin_dynamic_swap",
        vm_pressure_level=pressure.value,
    )


def darwin_memory_pressure_reason(
    vm_pressure_level: int, swap_used_pct: float, max_swap_used_pct: float,
) -> str | None:
    """Describe Darwin pressure when the kernel warns or swap exceeds the RAM-relative limit."""
    if vm_pressure_level >= _DARWIN_VM_PRESSURE_WARN:
        level = "CRITICAL" if vm_pressure_level >= _DARWIN_VM_PRESSURE_CRITICAL else "WARN"
        return f"Local macOS kernel memory pressure is {level} (level {vm_pressure_level})"
    if swap_used_pct >= max_swap_used_pct:
        return f"Local macOS swap uses {swap_used_pct:.1f}% of physical RAM (limit {max_swap_used_pct:.0f}%)"
    return None


def _read_win32_commit_charge() -> tuple[int, int, int, int]:
    code = "COMMIT_CHARGE_PROBE_UNAVAILABLE"
    status = _read_win32_memory_status(code)
    phys_total, total, free = status.ullTotalPhys, status.ullTotalPageFile, status.ullAvailPageFile
    if not phys_total or not total or free > total:
        raise PlatformProbeError(code, "Inconsistent Windows commit-charge counters")
    return total, total - free, free, max(0, total - phys_total)


def read_local_swap_usage(
    plat: PlatformKind | None = None,
    *,
    meminfo_path: Path | None = None,
) -> LocalSwapUsage:
    """Read cross-OS local swap (POSIX) or Windows virtual commit-charge telemetry without subprocesses."""
    active_plat = current_platform() if plat is None else plat
    if active_plat is PlatformKind.WIN32:
        commit_total, commit_used, commit_free, pagefile_total = _read_win32_commit_charge()
        commit_used_pct = round((commit_used / commit_total) * 100.0, 2) if commit_total > 0 else 0.0
        return LocalSwapUsage(
            total_bytes=0,
            used_bytes=0,
            free_bytes=0,
            used_pct=0.0,
            platform=active_plat,
            metric_kind="commit_charge",
            commit_total_bytes=commit_total,
            commit_used_bytes=commit_used,
            commit_free_bytes=commit_free,
            commit_used_pct=commit_used_pct,
            pagefile_total_bytes=pagefile_total,
        )
    if active_plat is PlatformKind.DARWIN:
        return _read_darwin_swap()
    total, used, free = _read_linux_swapinfo(meminfo_path)
    used_pct = round((used / total) * 100.0, 2) if total > 0 else 0.0
    return LocalSwapUsage(
        total_bytes=total,
        used_bytes=used,
        free_bytes=free,
        used_pct=used_pct,
        platform=active_plat,
        metric_kind="swap",
    )


def _read_memory_bytes(
    plat: PlatformKind | None = None,
    *,
    meminfo_path: Path | None = None,
    cgroup_path: Path | None = None,
    cgroup_root: Path | None = None,
) -> tuple[int, int]:
    active_plat = current_platform() if plat is None else plat
    if active_plat is PlatformKind.DARWIN:
        return _read_darwin_memory()
    if active_plat is PlatformKind.WIN32:
        return _read_win32_memory()
    return _read_linux_memory_budget(
        meminfo_path=meminfo_path,
        cgroup_path=cgroup_path,
        cgroup_root=cgroup_root,
    )


def check_local_ram_circuit_breaker(
    *,
    min_available_bytes: int = 2 * 1024 * 1024 * 1024,
    max_swap_used_pct: float = 80.0,
    platform_override: PlatformKind | None = None,
    meminfo_path: Path | None = None,
    cgroup_path: Path | None = None,
    cgroup_root: Path | None = None,
    memory_snapshot: tuple[int, int] | None = None,
    swap_snapshot: LocalSwapUsage | None = None,
) -> LocalRamCheckResult:
    """Pre-flight check local available RAM and swap/commit saturation before heavy local compute tasks."""
    if min_available_bytes < 0:
        raise ValueError(f"min_available_bytes must be >= 0, got {min_available_bytes}")
    if max_swap_used_pct <= 0.0 or max_swap_used_pct > 100.0:
        raise ValueError(f"max_swap_used_pct must be in (0, 100], got {max_swap_used_pct}")
    plat = current_platform() if platform_override is None else platform_override
    total_bytes, avail_bytes = (
        memory_snapshot
        if memory_snapshot is not None
        else _read_memory_bytes(
            plat,
            meminfo_path=meminfo_path,
            cgroup_path=cgroup_path,
            cgroup_root=cgroup_root,
        )
    )
    swap = swap_snapshot if swap_snapshot is not None else read_local_swap_usage(plat, meminfo_path=meminfo_path)
    ram_ok = avail_bytes >= min_available_bytes
    is_darwin_metric = swap.metric_kind == "darwin_dynamic_swap"
    is_commit_metric = swap.metric_kind == "commit_charge"
    darwin_pressure = None
    if is_darwin_metric:
        darwin_pressure = darwin_memory_pressure_reason(swap.vm_pressure_level, swap.used_pct, max_swap_used_pct)
        swap_saturated = darwin_pressure is not None
    elif is_commit_metric:
        swap_saturated = swap.commit_total_bytes > 0 and swap.commit_used_pct >= max_swap_used_pct
    else:
        # Linux can leave cold pages in swap even when physical RAM is plentiful.
        ample_ram = (
            plat in (PlatformKind.LINUX, PlatformKind.WSL2)
            and avail_bytes >= max(32 * 1024**3, 4 * min_available_bytes)
            and avail_bytes * 4 >= total_bytes
        )
        swap_saturated = not ample_ram and swap.total_bytes > 0 and swap.used_pct >= max_swap_used_pct
    ok = ram_ok and not swap_saturated
    remediation: str | None = None
    if not ok:
        parts: list[str] = []
        if not ram_ok:
            avail_gib = avail_bytes / (1024**3)
            req_gib = min_available_bytes / (1024**3)
            parts.append(
                f"Local available RAM ({avail_gib:.2f} GiB) is below required minimum ({req_gib:.2f} GiB)"
            )
        if swap_saturated:
            if darwin_pressure is not None:
                parts.append(darwin_pressure)
            elif is_commit_metric:
                commit_used_gib = swap.commit_used_bytes / (1024**3)
                commit_tot_gib = swap.commit_total_bytes / (1024**3)
                parts.append(
                    f"local Windows commit charge is saturated ({swap.commit_used_pct:.1f}% >= {max_swap_used_pct:.0f}%, "
                    f"{commit_used_gib:.2f}/{commit_tot_gib:.2f} GiB)"
                )
            else:
                swap_used_gib = swap.used_bytes / (1024**3)
                swap_tot_gib = swap.total_bytes / (1024**3)
                parts.append(
                    f"local swap utilization is saturated ({swap.used_pct:.1f}% >= {max_swap_used_pct:.0f}%, "
                    f"{swap_used_gib:.2f}/{swap_tot_gib:.2f} GiB)"
                )
        problem = "; ".join(parts)
        remediation = (
            (problem if is_darwin_metric else problem.capitalize())
            + "; offload to a remote Linux/Ascend server via '--target auto' or '--target <alias>'."
        )
    return LocalRamCheckResult(
        ok=ok,
        available_bytes=avail_bytes,
        required_min_bytes=min_available_bytes,
        total_bytes=total_bytes,
        platform=plat,
        remediation=remediation,
        swap_total_bytes=swap.total_bytes,
        swap_used_bytes=swap.used_bytes,
        swap_used_pct=swap.used_pct,
        swap_saturated=swap_saturated,
        max_swap_used_pct=max_swap_used_pct,
        swap_metric_kind=swap.metric_kind,
        commit_total_bytes=swap.commit_total_bytes,
        commit_used_bytes=swap.commit_used_bytes,
        commit_used_pct=swap.commit_used_pct,
        vm_pressure_level=swap.vm_pressure_level,
    )
