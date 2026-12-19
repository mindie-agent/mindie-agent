#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Single-file zero-dependency MindIE-Agent installer (PEP 723, Python 3.11+ stdlib only).

[Role] One-step direct installer with <30ms zero-write `--dry-run`, offline `--wheelhouse-dir`,
HTTPS-only `release-channel.json` + `SHA256SUMS` (<=128 MiB cap), isolated `.venv` slot build,
<1s probe, <50L stable shim, CAS `pointers.json`, <=2 generation `.inuse`/`.trash` GC, and
P4.1 Receipt Honesty.
[Invariants]
- Zero third-party imports; runs standalone on any Python 3.11+ machine without bootstrap-venv.
- `--dry-run` / `--dry` performs strictly 0 disk writes and 0 directory creations (<30ms).
- Rejects WSL2 DrvFS targets (exit 10) and refuses HTTP downgrade redirects.
- Never overwrites saved `channel_url` on `--wheelhouse-dir` or existing `privacy.json`.
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Honors singleflight `update.lock` (contention -> exit 11) and `pointers.lock`.
[Side-Effect Policy] Zero side effects on import or `--dry-run`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_TYPE_CHECKING = False
if _TYPE_CHECKING:
    import subprocess
    from typing import Any

ALL_HOST_IDS: tuple[str, ...] = ("codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode")
_VALID_HOSTS: frozenset[str] = frozenset(ALL_HOST_IDS)
_VALID_PRIVACY: frozenset[str] = frozenset(
    {"local-only", "local-assist", "diag-only", "contribute-kb", "contribute-all"}
)
_VALID_SURFACES: frozenset[str] = frozenset({"all", "remote", "kb", "workflow"})
DEFAULT_CHANNEL_URL: str = (
    "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json"
)
MIN_FREE_DISK_BYTES: int = 256 * 1024 * 1024
MAX_DOWNLOAD_BYTES: int = 128 * 1024 * 1024
MAX_MANIFEST_BYTES: int = 256 * 1024
_CHUNK_BYTES: int = 65536
_WIN_FILE_LOCK_RANGE = (0x7FFF0000, 1)
# Match core.locks and cover both the launcher's byte zero and the legacy sentinel byte.
_WIN_GENERATION_LOCK_RANGE = (0, _WIN_FILE_LOCK_RANGE[0] + 1)
_DRVFS_TYPES: frozenset[str] = frozenset({"9p", "drvfs"})
_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_HOST_BINARIES: dict[str, tuple[str, ...]] = {
    "codex": ("codex",),
    "cc": ("claude",),
    "agy": ("antigravity", "agy"),
    "dsh": ("dsh",),
    "kimi": ("kimi",),
    "wb": ("workbuddy", "codebuddy", "wb"),
    "oc": ("opencode", "oc"),
    "omp": ("omp",),
    "zcode": ("zcode",),
}
_MAC_APPLICATIONS_DIR = Path("/Applications")
_MAC_HOST_BUNDLES = {"agy": "Antigravity.app", "wb": "WorkBuddy.app", "zcode": "ZCode.app"}
_SHIM_TEMPLATE: str = """#!/usr/bin/env python3
import contextlib, ctypes, json, os, pathlib, subprocess, sys
WIN, Path, _SELF, _MISSING = os.name == "nt", pathlib.Path, pathlib.Path(__file__).resolve(), object(); PLAT = "win32" if WIN else ("darwin" if sys.platform == "darwin" else ("wsl2" if os.environ.get("WSL_DISTRO_NAME") else "linux"))
def _emit(code, msg, slot=None, rem="Run `mindie update apply --repair` or `mindie update rollback`.", deg=False, fb=None): sys.stderr.write(json.dumps({"schema": "mindie-startup-error/1", "error_code": code, "message": msg, "remediation": rem, "active_generation": slot, "platform": PLAT, "reportable": False, "native_escape_hint": "Continue via native shell/ssh."} | ({"degraded": True, "fallback_slot": fb} if deg else {}), ensure_ascii=False) + "\\n"); sys.stderr.flush()
def _read_optional(path):
    try: path.lstat()
    except FileNotFoundError: return _MISSING
    return json.loads(path.read_text(encoding="utf-8-sig"))
def _ready_ok(slot_dir):
    if (marker := _read_optional(slot_dir / ".ready")) is _MISSING: return True
    if not isinstance(marker, dict) or not isinstance(pkg := marker.get("pkg"), str) or not pkg.strip() or pkg.startswith(("/", "\\\\")) or ":" in pkg or ".." in (parts := Path(pkg.replace("\\\\", "/")).parts) or parts[-2:] != ("mindie_agent", "__init__.py"): return False
    return (target := (slot_dir / pkg).resolve(strict=True)).is_relative_to(slot_dir.resolve(strict=True)) and target.is_file()
def _win_lease(k32, handle, slot, *, release=False):
    fn, flags = (k32.UnlockFileEx, ()) if release else (k32.LockFileEx, (1,)); overlapped = (ctypes.c_uint64 * 4)()
    fn.argtypes = [ctypes.c_void_p, *([ctypes.c_uint32] * (3 + len(flags))), ctypes.c_void_p]; fn.restype = ctypes.c_int
    if fn(handle, *flags, 0, 1, 0, ctypes.byref(overlapped)): return
    if (error := ctypes.get_last_error()) == 33 and not release: _emit("LOCK_DEFERRED", "Runtime slot is locked for retirement.", slot, "Retry after the runtime update completes."); raise SystemExit(11)
    if not release and error in (1, 50): _emit("LOCK_BACKEND_UNSUPPORTED", f"LockFileEx is unsupported on this storage (winerror={error}).", slot, "Choose a runtime root on lock-capable storage with --data-home or MINDIE_DATA_HOME."); raise SystemExit(10)
    raise ctypes.WinError(error)
def _stdio(s):
    try: return s if s.fileno() >= 0 else None
    except (AttributeError, OSError, ValueError): return None
def main():
    try:
        if (homes := _read_optional(path := _SELF.parent / "launcher.json")) is _MISSING: homes = {}
        elif not isinstance(homes, dict) or homes.get("schema") != "mindie-shim-homes/1" or not {"data_home", "python"} <= homes.keys() or any(not isinstance(homes[k], str) or not homes[k].strip() or "\\x00" in homes[k] or not Path(homes[k]).is_absolute() for k in ("data_home", "config_home", "python") if k in homes): raise ValueError("expected an object with absolute path fields")
        data = Path(os.environ.get("MINDIE_DATA_HOME") or homes.get("data_home") or (_SELF.parent.parent if _SELF.parent.name == "current" else (Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local")) if WIN else Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share"))) / "mindie-agent")); path = data / "runtime/pointers.json"
        if not isinstance(ptrs := _read_optional(path), dict): raise FileNotFoundError("pointers absent") if ptrs is _MISSING else ValueError("expected an object")
    except (OSError, ValueError) as exc: _emit("RUNTIME_MISSING" if isinstance(exc, FileNotFoundError) and path.name == "pointers.json" else "CONFIG_CORRUPT", f"Cannot read {path}: {exc}"); raise SystemExit(10)
    os.environ.update({k: v for k, v in (("MINDIE_DATA_HOME", str(data)), ("MINDIE_CONFIG_HOME", homes.get("config_home"))) if not os.environ.get(k) and v})
    for idx, key in enumerate(("current", "previous")):
        if not isinstance((slot := ptrs.get(key)), str) or not slot or "/" in slot or "\\\\" in slot or slot in (".", ".."): continue
        slot_dir = data / "runtime/runtimes" / slot; py = slot_dir / (".venv/Scripts/python.exe" if WIN else ".venv/bin/python"); argv = [str(py), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", *sys.argv[1:]]
        try:
            if not _ready_ok(slot_dir) or not py.is_file() or py.stat().st_size == 0 or (not WIN and not os.access(py, os.X_OK)): continue
        except (OSError, ValueError, RuntimeError): continue
        try:
            with contextlib.ExitStack() as lease:
                fd = os.open(slot_dir / ".inuse", os.O_CREAT | (os.O_RDWR if WIN else os.O_RDONLY), 0o644); lease.callback(os.close, fd)
                if WIN: import msvcrt; k32 = ctypes.WinDLL("kernel32", use_last_error=True); handle = msvcrt.get_osfhandle(fd); _win_lease(k32, handle, slot); lease.callback(_win_lease, k32, handle, slot, release=True)
                else: import fcntl; fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                os.environ["MINDIE_SHIM_ACTIVE_SLOT"] = slot
                if idx == 1: os.environ["MINDIE_SHIM_FALLBACK_FROM"] = str(ptrs.get("current") or ""); _emit("RUNTIME_MISSING", f"Active slot broken; fell back to previous={slot}", ptrs.get("current"), deg=True, fb=slot)
                if not WIN: os.set_inheritable(fd, True); os.environ["MINDIE_INUSE_FD"] = str(fd); os.execv(str(py), argv)
                k32.GetConsoleWindow.restype = ctypes.c_void_p; raise SystemExit(subprocess.run(argv, stdin=_stdio(sys.stdin), stdout=_stdio(sys.stdout), stderr=_stdio(sys.stderr), close_fds=False, creationflags=0x08000000 if not k32.GetConsoleWindow() else 0).returncode)
        except OSError as exc: deferred = not WIN and isinstance(exc, BlockingIOError); _emit("LOCK_DEFERRED" if deferred else "RUNTIME_START_FAILED", str(exc), slot); raise SystemExit(11 if deferred else 1)
        except KeyboardInterrupt: raise SystemExit(130)
    _emit("RUNTIME_MISSING", "Neither current nor previous runtime slot is usable.", ptrs.get("current")); raise SystemExit(10)
if __name__ == "__main__": main()
"""


class _InstallCliError(Exception):
    def __init__(
        self, message: str, *, exit_code: int = 10, error_code: str = "PRECONDITION_DENIED",
        remediation: str = "", winerror: int | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.error_code = error_code
        self.remediation = remediation
        self.winerror = winerror


def _current_platform() -> str:
    if sys.platform == "darwin":
        return "darwin"
    if sys.platform == "win32":
        return "win32"
    if os.environ.get("WSL_DISTRO_NAME") or Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists():
        return "wsl2"
    return "linux"


def _resolve_data_home(override: Path | None) -> Path:
    if override is not None:
        return override.expanduser()
    env = os.environ.get("MINDIE_DATA_HOME")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "mindie-agent"
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share") / "mindie-agent"


def _resolve_config_home(override: Path | None) -> Path:
    if override is not None:
        return override.expanduser()
    env = os.environ.get("MINDIE_CONFIG_HOME")
    return Path(env).expanduser() if env else Path.home() / ".mindie"


def _is_wsl_drvfs(path: Path) -> bool:
    if not (os.environ.get("WSL_DISTRO_NAME") or Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists()):
        return False
    mountinfo = Path("/proc/self/mountinfo")
    try:
        text = mountinfo.read_text(encoding="utf-8", errors="replace")
    except TimeoutError:
        raise
    except OSError:
        return False
    real = os.path.realpath(str(path))
    best_len = -1
    best_fs = ""
    for line in text.splitlines():
        sep = line.find(" - ")
        if sep < 0:
            continue
        left = line[:sep].split()
        right = line[sep + 3 :].split()
        if len(left) < 5 or not right:
            continue
        mp = left[4].replace("\\040", " ")
        matched = real.startswith("/") if mp == "/" else (real == mp.rstrip("/") or real.startswith(mp.rstrip("/") + "/"))
        if matched and len(mp) > best_len:
            best_len = len(mp)
            best_fs = right[0].lower()
    return best_fs in _DRVFS_TYPES


def _is_windowsapps_stub(path: Path) -> bool:
    parts = [p.lower() for p in str(path).replace("\\", "/").split("/") if p]
    if "windowsapps" not in parts:
        return False
    try:
        st = os.lstat(path)
    except TimeoutError:
        raise
    except PermissionError:
        return True
    except OSError:
        return False
    return bool(
        st.st_size == 0
        or getattr(st, "st_reparse_tag", 0) != 0
        or (getattr(st, "st_file_attributes", 0) & 0x400)
    )


def _is_pe_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"MZ"
    except TimeoutError:
        raise
    except OSError:
        return False


def _which_posix(name: str, search_path: str | None) -> str | None:
    if os.path.dirname(name):
        return name if os.path.isfile(name) and os.access(name, os.X_OK) else None
    raw_path = os.environ.get("PATH", os.defpath) if search_path is None else search_path
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        cand = os.path.join(entry, name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _which_native(name: str, plat: str) -> Path | None:
    search_path: str | None = None
    if plat == "wsl2":
        raw_path = os.environ.get("PATH", "")
        if raw_path:
            posix_entries = [
                entry
                for entry in raw_path.split(os.pathsep)
                if entry and not (entry.startswith("/mnt/") and len(entry) >= 6 and entry[5].isalpha() and (len(entry) == 6 or entry[6] == "/"))
            ]
            search_path = os.pathsep.join(posix_entries)
    if os.name == "nt":
        import shutil

        raw = shutil.which(name, path=search_path)
    else:
        raw = _which_posix(name, search_path)
    if not raw:
        return None
    cand = Path(raw)
    if _is_windowsapps_stub(cand):
        return None
    if plat == "wsl2" and (str(cand).startswith("/mnt/") or _is_wsl_drvfs(cand)) and _is_pe_binary(cand):
        return None
    return cand


def _detect_host_binary(host_id: str, plat: str) -> Path | None:
    for name in _HOST_BINARIES[host_id]:
        if found := _which_native(name, plat):
            return found
    if plat != "darwin" or host_id not in _MAC_HOST_BUNDLES:
        return None

    import plistlib

    contents = _MAC_APPLICATIONS_DIR / _MAC_HOST_BUNDLES[host_id] / "Contents"
    manifest = contents / "Info.plist"
    try:
        with manifest.open("rb") as stream:
            metadata = plistlib.load(stream)
    except FileNotFoundError:
        return None
    except plistlib.InvalidFileException as exc:
        raise _InstallCliError(f"Invalid property list: {manifest}", error_code="HOST_BUNDLE_INVALID") from exc
    name = metadata.get("CFBundleExecutable") if isinstance(metadata, dict) else None
    if not isinstance(name, str) or name in ("", ".", "..") or any(char in name for char in "/\\\0"):
        raise _InstallCliError(f"Invalid CFBundleExecutable in {manifest}", error_code="HOST_BUNDLE_INVALID")
    return _which_native(str(contents / "MacOS" / name), plat)


def _is_generational_path(path: Path | str) -> bool:
    norm = str(path).replace("\\", "/").lower()
    return "/runtimes/" in norm or "/generations/" in norm


def _is_nt_platform() -> bool:
    return os.name == "nt"


def to_win_extended_path(path: Path | str, *, force: bool = False) -> str:
    """Prefix Windows absolute paths with \\\\?\\ (or \\\\?\\UNC\\) for Win11 MAX_PATH safety; no-op on POSIX."""
    text = str(path)
    if not force and not _is_nt_platform():
        return text
    if text.startswith("\\\\?\\"):
        return text
    if text.startswith("//?/"):
        return "\\\\?\\" + text[4:].replace("/", "\\")
    is_drive = len(text) >= 3 and text[0].isalpha() and text[1] == ":" and text[2] in ("\\", "/")
    is_unc = text.startswith(("\\\\", "//"))
    if not (is_drive or is_unc):
        if _is_nt_platform():
            text = os.path.abspath(text)
            is_drive = len(text) >= 3 and text[0].isalpha() and text[1] == ":" and text[2] in ("\\", "/")
            is_unc = text.startswith(("\\\\", "//"))
        if not (is_drive or is_unc):
            return text
    import ntpath

    norm = ntpath.normpath(text.replace("/", "\\"))
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    if len(norm) >= 3 and norm[0].isalpha() and norm[1] == ":" and norm[2] == "\\":
        return "\\\\?\\" + norm
    return norm


def _strip_win_extended_prefix(path: Path | str) -> str:
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    return text


def _is_long_path_error(exc: OSError, target: Path | str) -> bool:
    import errno

    if exc.errno == errno.ENAMETOOLONG:
        return True
    winerr = getattr(exc, "winerror", None)
    if winerr == 206:
        return True
    if winerr == 123:  # NTFS can report an overlong component as ERROR_INVALID_NAME.
        import ntpath

        _, tail = ntpath.splitdrive(_strip_win_extended_prefix(target))
        components = tail.replace("/", "\\").split("\\")
        return any(len(part.encode("utf-16-le", "surrogatepass")) > 2 * 255 for part in components)
    return bool(_is_nt_platform() and winerr == 3 and len(str(target)) > 240)


_WIN_MAX_PATH: int = 260
_WIN_MAX_DIR_PATH: int = 248


def _win_long_paths_enabled() -> bool:
    if not _is_nt_platform():
        return True
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
            return bool(int(val) == 1)
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError, ImportError):
        return False


def _normalize_win_path_len_str(path: Path | str) -> str:
    raw = _strip_win_extended_prefix(path)
    is_win_abs = (
        (len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("\\", "/"))
        or raw.startswith(("\\\\", "//"))
    )
    if is_win_abs:
        import ntpath

        return ntpath.normpath(raw.replace("/", "\\"))
    return _strip_win_extended_prefix(os.path.abspath(raw))


def _check_win_path_length(label: str, path: Path, limit: int) -> None:
    norm = _normalize_win_path_len_str(path)
    if len(norm) >= limit:
        raise _InstallCliError(
            f"Subprocess path '{label}' exceeds Windows MAX_PATH safe limit "
            f"({len(norm)} >= {limit} chars, LongPathsEnabled=0): {norm}. "
            "Remediation: set MINDIE_DATA_HOME to a shorter path (e.g. C:\\mindie) "
            "or enable Windows LongPathsEnabled=1 in registry.",
            exit_code=10,
            error_code="LONG_PATH_EXCEEDED",
        )


def _validate_win_subprocess_paths(
    *,
    venv_dir: Path,
    cand_py: Path,
    signed_python: Path,
    wh_dir: Path,
    shim_path: Path,
    wrapper_path: Path,
    uv_cache: Path,
    uv_bin: Path | None = None,
) -> None:
    """Fail fast with LONG_PATH_EXCEEDED before slot build when Win32 MAX_PATH would break subprocesses."""
    if not _is_nt_platform() or _win_long_paths_enabled():
        return
    dir_checks: list[tuple[str, Path]] = [
        ("venv_dir", venv_dir),
        ("wheelhouse_dir", wh_dir),
        ("uv_cache", uv_cache),
    ]
    file_checks: list[tuple[str, Path]] = [
        ("slot_python", cand_py),
        ("signed_python", signed_python),
        ("shim_path", shim_path),
        ("cli_wrapper", wrapper_path),
    ]
    if uv_bin is not None:
        file_checks.append(("uv_bin", uv_bin))

    for label, path in dir_checks:
        _check_win_path_length(label, path, _WIN_MAX_DIR_PATH)
    for label, path in file_checks:
        _check_win_path_length(label, path, _WIN_MAX_PATH)


def _raise_if_long_path_error(exc: OSError, target: Path | str) -> None:
    if _is_long_path_error(exc, target):
        raise _InstallCliError(
            f"Path exceeds Windows MAX_PATH limit ({len(str(target))} chars): {target}. "
            "Remediation: set MINDIE_DATA_HOME to a shorter path (e.g. C:\\mindie) "
            "or enable Windows LongPathsEnabled=1 in registry.",
            exit_code=10,
            error_code="LONG_PATH_EXCEEDED",
        ) from exc


def sanitize_url(url: str) -> str:
    """Strip embedded userinfo credentials, query parameters, and fragments from a URL."""
    import urllib.parse

    raw = str(url).strip()
    if not raw:
        return ""
    try:
        parts = urllib.parse.urlsplit(raw)
    except ValueError:
        return "[REDACTED:INVALID_URL]"
    netloc = parts.netloc
    if "@" in netloc:
        _, host_part = netloc.rsplit("@", 1)
        netloc = f"[REDACTED:URL_CREDS]@{host_part}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _sanitize_text_urls(text: str) -> str:
    import re

    return re.sub(
        r"(?:https?|file)://[^\s'\"<>)\]}]+",
        lambda m: sanitize_url(m.group(0)),
        str(text),
        flags=re.IGNORECASE,
    )


def _is_insecure_tls_enabled(cli_flag: bool = False) -> bool:
    if cli_flag:
        return True
    return os.environ.get("MINDIE_INSECURE_TLS", "").strip().lower() in ("1", "true", "yes", "on")


def _active_https_proxy() -> str | None:
    import urllib.request

    proxies = urllib.request.getproxies_environment()
    for key in ("https", "all"):
        val = str(proxies.get(key, "")).strip()
        if val:
            return val
    for key in ("https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def _probe_python_min_version(cand: Path, min_version: tuple[int, int] = (3, 11)) -> bool:
    import subprocess

    try:
        proc = subprocess.run(
            [str(cand), "-c", "import sys; sys.stdout.write('%d.%d' % sys.version_info[:2])"],
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=_win_creationflags(),
        )
    except subprocess.TimeoutExpired:
        return False
    except TimeoutError:
        raise
    except OSError:
        return False
    if proc.returncode != 0:
        return False
    raw = (proc.stdout or "").strip()
    parts = raw.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return False
    return (int(parts[0]), int(parts[1])) >= min_version


def _resolve_signed_python(plat: str) -> Path:
    candidates: list[tuple[Path, bool]] = []
    seen: set[str] = set()

    def _add(cand: Path | str | None, *, from_current_runtime: bool = False) -> None:
        if not cand:
            return
        p = Path(cand)
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            candidates.append((p, from_current_runtime))

    _add(sys.executable, from_current_runtime=True)
    _add(getattr(sys, "_base_executable", None), from_current_runtime=True)
    base_prefix = getattr(sys, "base_prefix", None)
    if base_prefix:
        bp = Path(base_prefix)
        if plat == "win32":
            _add(bp / "python.exe", from_current_runtime=True)
        else:
            _add(bp / "bin" / "python3")
            _add(bp / "bin" / "python")

    def _usable(cand: Path, *, from_current_runtime: bool = False) -> bool:
        if _is_generational_path(cand):
            return False
        try:
            if not cand.is_file():
                return False
        except TimeoutError:
            raise
        except OSError:
            return False
        if _is_windowsapps_stub(cand):
            return False
        if plat != "win32" and not os.access(cand, os.X_OK):
            return False
        if plat == "wsl2" and (str(cand).startswith("/mnt/") or _is_wsl_drvfs(cand)) and _is_pe_binary(cand):
            return False
        if from_current_runtime and sys.version_info >= (3, 11):
            return True
        return _probe_python_min_version(cand, (3, 11))

    for cand, from_runtime in candidates:
        if _usable(cand, from_current_runtime=from_runtime):
            return cand

    names = (
        ("python.exe", "python3.13", "python3.12", "python3.11", "python3", "python")
        if plat == "win32"
        else ("python3.13", "python3.12", "python3.11", "python3", "python")
    )
    for name in names:
        found = _which_native(name, plat)
        if found is not None and _usable(found):
            return found

    if plat != "win32":
        std_dirs: list[Path] = [
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
            Path("/Library/Frameworks/Python.framework/Versions/3.13/bin"),
            Path("/Library/Frameworks/Python.framework/Versions/3.12/bin"),
            Path("/Library/Frameworks/Python.framework/Versions/3.11/bin"),
            Path.home() / ".pyenv" / "shims",
            Path.home() / ".local" / "bin",
            Path("/usr/bin"),
        ]
        for sdir in std_dirs:
            for name in ("python3.13", "python3.12", "python3.11", "python3"):
                cand = sdir / name
                if _usable(cand):
                    return cand

    raise _InstallCliError("No usable native/signed Python 3.11+ found.", exit_code=10, error_code="PYTHON_UNAVAILABLE")


def _check_free_disk_bytes(target: Path) -> int:
    probe = target.expanduser()
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    try:
        if os.name != "nt" and hasattr(os, "statvfs"):
            vfs = os.statvfs(probe)
            free = int(vfs.f_bavail * vfs.f_frsize)
        else:
            import shutil

            free = int(shutil.disk_usage(probe).free)
    except TimeoutError:
        raise
    except OSError as exc:
        raise _InstallCliError(f"Disk space check failed for {target}: {exc}", exit_code=10) from exc
    if free < MIN_FREE_DISK_BYTES:
        raise _InstallCliError(
            f"Insufficient free disk space at {probe}: {free} B < {MIN_FREE_DISK_BYTES} B.",
            exit_code=10,
            error_code="DISK_SPACE_LOW",
        )
    return free


def _detect_gh_hosts_readonly(plat: str) -> bool:
    cands: list[Path] = []
    if os.environ.get("GH_CONFIG_DIR"):
        cands.append(Path(os.environ["GH_CONFIG_DIR"]).expanduser() / "hosts.yml")
    if plat == "win32" and os.environ.get("APPDATA"):
        cands.append(Path(os.environ["APPDATA"]) / "GitHub CLI" / "hosts.yml")
    if os.environ.get("XDG_CONFIG_HOME"):
        cands.append(Path(os.environ["XDG_CONFIG_HOME"]).expanduser() / "gh" / "hosts.yml")
    cands.append(Path.home() / ".config" / "gh" / "hosts.yml")
    for p in cands:
        try:
            if p.is_file():
                return True
        except TimeoutError:
            raise
        except OSError:
            continue
    return False


def _read_saved_channel_url(config_home: Path) -> str | None:
    cfg = config_home / "config.json"
    try:
        try:
            cfg.lstat()
        except FileNotFoundError:
            return None
        parsed = json.loads(cfg.read_text(encoding="utf-8-sig"))
        if not isinstance(parsed, dict):
            raise ValueError("expected a JSON object")
        if "channel_url" not in parsed:
            return None
        saved = parsed["channel_url"]
        if not isinstance(saved, str) or not saved.strip():
            raise ValueError("channel_url must be a nonempty URL")
        import urllib.parse

        url = urllib.parse.urlsplit(saved.strip())
        if not ((url.scheme == "https" and url.hostname) or (url.scheme == "file" and url.path)):
            raise ValueError("channel_url must use HTTPS or file")
        return saved.strip()
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise _InstallCliError(f"Invalid saved channel at {cfg}: {exc}", error_code="CHANNEL_CONFIG_INVALID") from exc


def _parse_hosts(raw_tokens: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_tokens or ["auto"]:
        for part in raw.split(","):
            tok = part.strip().lower()
            if not tok:
                continue
            if tok not in ("all", "auto") and tok not in _VALID_HOSTS:
                raise _InstallCliError(
                    f"Unknown host {tok!r}; expected 'all', 'auto' or one of {', '.join(ALL_HOST_IDS)}.",
                    exit_code=2,
                    error_code="UNKNOWN_HOST",
                )
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
    return tuple(out) or ("auto",)


def _parse_cli_args(argv: list[str]) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "hosts": [],
        "dry_run": False,
        "upgrade": False,
        "check_env": False,
        "airgap": False,
        "no_uv": False,
        "skip_corpora": False,
        "no_shell_rc": False,
        "clean_shadow": False,
        "insecure": False,
        "wheelhouse_dir": None,
        "bundle_dir": None,
        "corpora": None,
        "ca_bundle": None,
        "index_url": None,
        "channel_url": None,
        "privacy": None,
        "surface": "all",
        "json": False,
        "non_interactive": False,
        "data_home": None,
        "config_home": None,
        "allow_file_url": False,
        "help": False,
    }
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg in ("-h", "--help"):
            opts["help"] = True
            return opts
        if arg in ("--dry-run", "--dry"):
            opts["dry_run"] = True
            i += 1
            continue
        if arg == "--upgrade":
            opts["upgrade"] = True
            i += 1
            continue
        if arg == "--check-env":
            opts["check_env"] = True
            i += 1
            continue
        if arg == "--airgap":
            opts["airgap"] = True
            i += 1
            continue
        if arg == "--no-uv":
            opts["no_uv"] = True
            i += 1
            continue
        if arg == "--skip-corpora":
            opts["skip_corpora"] = True
            i += 1
            continue
        if arg == "--no-shell-rc":
            opts["no_shell_rc"] = True
            i += 1
            continue
        if arg == "--clean-shadow":
            opts["clean_shadow"] = True
            i += 1
            continue
        if arg == "--insecure":
            opts["insecure"] = True
            i += 1
            continue
        if arg == "--json":
            opts["json"] = True
            i += 1
            continue
        if arg == "--non-interactive":
            opts["non_interactive"] = True
            i += 1
            continue
        if arg == "--allow-file-url":
            opts["allow_file_url"] = True
            i += 1
            continue

        key, eq_val = (arg.split("=", 1) + [None])[:2] if "=" in arg else (arg, None)
        if key in (
            "--host",
            "--wheelhouse-dir",
            "--wheelhouse",
            "--bundle-dir",
            "--corpora",
            "--ca-bundle",
            "--index-url",
            "--channel-url",
            "--privacy",
            "--surface",
            "--data-home",
            "--config-home",
        ):
            if eq_val is None:
                if i + 1 >= n:
                    raise _InstallCliError(f"Option {key} requires a value.", exit_code=2, error_code="USAGE_ERROR")
                val = argv[i + 1]
                i += 2
            else:
                val = eq_val
                i += 1
            if key == "--host":
                opts["hosts"].append(val)
            elif key in ("--wheelhouse-dir", "--wheelhouse"):
                opts["wheelhouse_dir"] = Path(val)
            elif key == "--bundle-dir":
                opts["bundle_dir"] = Path(val)
            elif key == "--corpora":
                opts["corpora"] = Path(val)
            elif key == "--ca-bundle":
                opts["ca_bundle"] = Path(val)
            elif key == "--index-url":
                opts["index_url"] = val
            elif key == "--channel-url":
                opts["channel_url"] = val
            elif key == "--privacy":
                if val not in _VALID_PRIVACY:
                    raise _InstallCliError(f"Invalid --privacy {val!r}.", exit_code=2, error_code="USAGE_ERROR")
                opts["privacy"] = val
            elif key == "--surface":
                parts: list[str] = []
                for raw_tok in val.split(","):
                    tok = raw_tok.strip().lower()
                    if not tok:
                        continue
                    if tok not in _VALID_SURFACES:
                        raise _InstallCliError(f"Invalid --surface {val!r}.", exit_code=2, error_code="USAGE_ERROR")
                    if tok not in parts:
                        parts.append(tok)
                if not parts:
                    raise _InstallCliError(f"Invalid --surface {val!r}.", exit_code=2, error_code="USAGE_ERROR")
                opts["surface"] = ",".join(parts)
            elif key == "--data-home":
                opts["data_home"] = Path(val)
            elif key == "--config-home":
                opts["config_home"] = Path(val)
            continue
        raise _InstallCliError(f"Unrecognized argument: {arg}", exit_code=2, error_code="USAGE_ERROR")
    if opts["bundle_dir"] is None:
        env_bundle = os.environ.get("MINDIE_BUNDLE_DIR", "").strip()
        if env_bundle:
            opts["bundle_dir"] = Path(env_bundle)
    opts["hosts"] = _parse_hosts(opts["hosts"])
    return opts


def _build_dry_run_plan(opts: dict[str, Any], started: float) -> dict[str, Any]:
    plat = _current_platform()
    data_home = _resolve_data_home(opts["data_home"])
    config_home = _resolve_config_home(opts["config_home"])
    if _is_wsl_drvfs(data_home):
        raise _InstallCliError(
            f"Refusing writable runtime on WSL2 DrvFS: {data_home}",
            exit_code=10,
            error_code="DRVFS_UNSUPPORTED",
        )
    free_bytes = _check_free_disk_bytes(data_home)
    signed_python = _resolve_signed_python(plat)
    gh_hosts = _detect_gh_hosts_readonly(plat)
    requested_hosts = opts["hosts"]

    detections: list[dict[str, Any]] = []
    detected_installed: list[str] = []
    for hid in ALL_HOST_IDS:
        found_bin = _detect_host_binary(hid, plat)
        installed = found_bin is not None
        if installed:
            detected_installed.append(hid)
        detections.append(
            {
                "host_id": hid,
                "installed": installed,
                "binary_path": str(found_bin) if found_bin is not None else None,
            }
        )

    selected_hosts: list[str] = []
    if "auto" in requested_hosts:
        selected_hosts.extend(detected_installed)
    for tok in requested_hosts:
        for host in ALL_HOST_IDS if tok == "all" else (tok,):
            if host != "auto" and host not in selected_hosts:
                selected_hosts.append(host)

    shim_path = data_home / "current" / "mindie_shim.py"
    wrapper_path = data_home / "bin" / ("mindie-agent.cmd" if plat == "win32" else "mindie-agent")
    pointers_path = data_home / "runtime" / "pointers.json"
    privacy_path = config_home / "privacy.json"
    privacy_would_create = not privacy_path.is_file()
    env_channel = os.environ.get("MINDIE_CHANNEL_URL", "").strip() or None
    wheelhouse_dir: Path | None = opts["wheelhouse_dir"]
    bundle_dir: Path | None = opts["bundle_dir"]
    airgap = bool(opts["airgap"]) or os.environ.get("MINDIE_OFFLINE", "").strip() == "1"
    is_offline_plan = airgap or bundle_dir is not None or wheelhouse_dir is not None
    effective_channel = (
        _read_saved_channel_url(config_home)
        if is_offline_plan
        else (opts["channel_url"] or env_channel or _read_saved_channel_url(config_home) or DEFAULT_CHANNEL_URL)
    )

    if bundle_dir is not None:
        source_action = f"install_offline_bundle:{bundle_dir}"
    elif wheelhouse_dir is not None:
        source_action = f"install_offline_wheelhouse:{wheelhouse_dir}"
    elif airgap:
        source_action = "install_offline_airgap:local_bundle_required"
    else:
        source_action = f"fetch_release_channel:{effective_channel}"

    actions = [
        source_action,
        f"build_isolated_venv:{data_home / 'runtime' / 'runtimes'}",
        "probe_candidate_slot:<1s",
        f"write_stable_shim:{shim_path}",
        f"write_cli_wrapper:{wrapper_path}",
        f"cas_switch_pointers:{pointers_path}",
        "gc_retired_slots:max_generations=2",
    ]
    if privacy_would_create:
        actions.append(f"init_privacy_consent:{privacy_path}:tier={opts['privacy'] or 'local-only'}")
    for hid in selected_hosts:
        actions.append(f"register_host:{hid}:{shim_path}")

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "schema": "mindie-install-plan/1",
        "platform": plat,
        "data_home": str(data_home),
        "config_home": str(config_home),
        "shim_path": str(shim_path),
        "cli_wrapper_path": str(wrapper_path),
        "pointers_path": str(pointers_path),
        "privacy_path": str(privacy_path),
        "signed_python": str(signed_python),
        "airgap": airgap,
        "bundle_dir": str(bundle_dir) if bundle_dir is not None else None,
        "wheelhouse_dir": str(wheelhouse_dir) if wheelhouse_dir is not None else None,
        "effective_channel_url": effective_channel,
        "requested_hosts": list(requested_hosts),
        "selected_hosts": selected_hosts,
        "privacy_tier": opts["privacy"] or "local-only",
        "privacy_would_create": privacy_would_create,
        "gh_hosts_present": gh_hosts,
        "free_disk_bytes": free_bytes,
        "detections": detections,
        "actions": actions,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    import tempfile

    parent_ext = to_win_extended_path(path.parent)
    target_ext = to_win_extended_path(path)
    try:
        os.makedirs(parent_ext, exist_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        _raise_if_long_path_error(exc, path.parent)
        raise
    tmp_ext: str | None = None
    try:
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=parent_ext, prefix=".m.", suffix=".tmp", delete=False
            ) as fh:
                tmp_ext = to_win_extended_path(fh.name)
                fh.write(data)
                fh.flush()
        except TimeoutError:
            raise
        except OSError as exc:
            _raise_if_long_path_error(exc, path)
            raise
        if mode is not None and not _is_nt_platform():
            os.chmod(tmp_ext, mode)
        try:
            os.replace(tmp_ext, target_ext)
        except TimeoutError:
            raise
        except OSError as exc:
            _raise_if_long_path_error(exc, path)
            raise
        tmp_ext = None
    finally:
        if tmp_ext is not None:
            try:
                os.unlink(tmp_ext)
            except TimeoutError:
                raise
            except OSError:
                tmp_ext = None


def _win_creationflags() -> int:
    if os.name != "nt":
        return 0
    import ctypes

    return 0x08000000 if not ctypes.windll.kernel32.GetConsoleWindow() else 0  # type: ignore[attr-defined]


def _safe_extract_standalone(archive: Path, dest: Path) -> None:
    import stat
    import tarfile
    import zipfile

    try:
        os.makedirs(to_win_extended_path(dest), exist_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        _raise_if_long_path_error(exc, dest)
        raise
    dest_resolved = Path(_strip_win_extended_prefix(dest.resolve()))

    def _safe_target(member_name: str) -> Path:
        norm = member_name.replace("\\", "/")
        if not norm or "\x00" in norm or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
            raise _InstallCliError(f"Unsafe archive path: {member_name!r}", exit_code=10)
        parts = [p for p in norm.split("/") if p and p != "."]
        for seg in parts:
            if seg == ".." or seg.rstrip(" .").split(".", 1)[0].upper() in _WIN_RESERVED_NAMES:
                raise _InstallCliError(f"Unsafe archive segment: {member_name!r}", exit_code=10)
        cand = Path(os.path.normpath(str(dest_resolved.joinpath(*parts))))
        if os.path.commonpath([str(cand), str(dest_resolved)]) != str(dest_resolved):
            raise _InstallCliError(f"Archive path escapes root: {member_name!r}", exit_code=10)
        return cand

    total = 0
    limit = MAX_DOWNLOAD_BYTES * 2
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if ((info.external_attr >> 16) & 0o170000) == stat.S_IFLNK:
                    raise _InstallCliError(f"Forbidden symlink in ZIP: {info.filename!r}", exit_code=10)
                target = _safe_target(info.filename)
                if info.is_dir() or info.filename.endswith("/"):
                    try:
                        os.makedirs(to_win_extended_path(target), exist_ok=True)
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        _raise_if_long_path_error(exc, target)
                        raise
                    continue
                try:
                    os.makedirs(to_win_extended_path(target.parent), exist_ok=True)
                    with zf.open(info, "r") as src, open(to_win_extended_path(target), "wb") as dst:
                        while chunk := src.read(_CHUNK_BYTES):
                            total += len(chunk)
                            if total > limit:
                                raise _InstallCliError("Archive exceeded uncompressed size cap.", exit_code=10)
                            dst.write(chunk)
                except TimeoutError:
                    raise
                except OSError as exc:
                    _raise_if_long_path_error(exc, target)
                    raise
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise _InstallCliError(f"Forbidden link/device in TAR: {member.name!r}", exit_code=10)
                target = _safe_target(member.name)
                if member.isdir():
                    try:
                        os.makedirs(to_win_extended_path(target), exist_ok=True)
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        _raise_if_long_path_error(exc, target)
                        raise
                    continue
                if not member.isfile():
                    raise _InstallCliError(f"Unsupported TAR entry: {member.name!r}", exit_code=10)
                src = tf.extractfile(member)
                if src is None:
                    continue
                try:
                    os.makedirs(to_win_extended_path(target.parent), exist_ok=True)
                    with src, open(to_win_extended_path(target), "wb") as dst:
                        while chunk := src.read(_CHUNK_BYTES):
                            total += len(chunk)
                            if total > limit:
                                raise _InstallCliError("Archive exceeded uncompressed size cap.", exit_code=10)
                            dst.write(chunk)
                except TimeoutError:
                    raise
                except OSError as exc:
                    _raise_if_long_path_error(exc, target)
                    raise
        return
    raise _InstallCliError(f"Unsupported archive format: {archive}", exit_code=10)


def _is_html_interstitial(prefix: bytes, content_type: str | None = None) -> bool:
    if content_type and any(tok in content_type.lower() for tok in ("text/html", "application/xhtml+xml")):
        return True
    head = prefix.lstrip()[:256].lower()
    return head.startswith((b"<!doctype html", b"<html", b"<head", b"<title", b"<!--")) or b"<html" in head


def _parse_sha256sums_standalone(text: str) -> dict[str, str]:
    import re

    clean = text.lstrip("\ufeff")
    if _is_html_interstitial(clean[:512].encode("utf-8", errors="ignore")):
        raise _InstallCliError(
            "Received HTML interstitial instead of SHA256SUMS.",
            exit_code=10,
            error_code="GITCODE_RELEASE_BLOCKED",
        )
    line_re = re.compile(r"^([0-9a-fA-F]{64})\s+[* ]?(.+)$")
    entries: dict[str, str] = {}
    for lineno, raw in enumerate(clean.splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = line_re.match(s)
        if m is None:
            raise _InstallCliError(f"Malformed SHA256SUMS line {lineno}", exit_code=10, error_code="CHECKSUM_MISMATCH")
        digest, name = m.group(1).lower(), m.group(2).strip()
        if not name or name in entries:
            raise _InstallCliError(f"Invalid or duplicate SHA256SUMS entry at line {lineno}", exit_code=10, error_code="CHECKSUM_MISMATCH")
        entries[name] = digest
    if not entries:
        raise _InstallCliError("SHA256SUMS contains no checksum entries.", exit_code=10, error_code="CHECKSUM_MISMATCH")
    return entries


def _lookup_sha256sum_standalone(entries: dict[str, str], filename: str) -> str | None:
    if filename in entries:
        return entries[filename]
    norm = filename.lstrip("./")
    if norm in entries:
        return entries[norm]
    base = Path(norm).name
    for k, v in entries.items():
        if Path(k.lstrip("./")).name == base:
            return v
    return None


def _win_k32_lock_fns() -> tuple[Any, Any]:
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    k32.LockFileEx.restype = ctypes.c_int
    k32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    k32.UnlockFileEx.restype = ctypes.c_int
    return k32.LockFileEx, k32.UnlockFileEx


def _win_overlapped(offset: int) -> Any:
    import ctypes

    class _WinOverlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    return _WinOverlapped(Offset=offset)


def _try_standalone_lock(fd: int, *, generation: bool = False) -> bool:
    if _is_nt_platform():
        import ctypes
        import msvcrt

        lock_fn, _ = _win_k32_lock_fns()
        offset, length = _WIN_GENERATION_LOCK_RANGE if generation else _WIN_FILE_LOCK_RANGE
        overlapped = _win_overlapped(offset)
        if lock_fn(msvcrt.get_osfhandle(fd), 3, 0, length, 0, ctypes.byref(overlapped)):
            return True
        error = ctypes.get_last_error()
        if error == 33:  # ERROR_LOCK_VIOLATION
            return False
        if error in (1, 50):  # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED
            raise _InstallCliError(
                f"LockFileEx is unsupported on this storage (winerror={error}).",
                error_code="LOCK_BACKEND_UNSUPPORTED",
                remediation="Choose a runtime root on lock-capable storage with --data-home or MINDIE_DATA_HOME.",
                winerror=error,
            )
        raise ctypes.WinError(error)

    import errno
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
            return False
        raise
    return True


def _acquire_standalone_lock(lock_path: Path, *, timeout_s: float = 0.0) -> int:
    try:
        os.makedirs(to_win_extended_path(lock_path.parent), exist_ok=True)
        fd = os.open(to_win_extended_path(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    except TimeoutError:
        raise
    except OSError as exc:
        _raise_if_long_path_error(exc, lock_path)
        raise
    deadline = time.monotonic() + max(0.0, timeout_s)
    acquired = False
    try:
        while not (acquired := _try_standalone_lock(fd)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _InstallCliError(
                    f"Lock contention on {lock_path}; another install/update is running.",
                    exit_code=11,
                    error_code="LOCK_DEFERRED",
                )
            time.sleep(min(0.05, remaining))
        return fd
    finally:
        if not acquired:
            os.close(fd)


def _release_standalone_lock(fd: int, *, generation: bool = False) -> None:
    try:
        if _is_nt_platform():
            import ctypes
            import msvcrt

            _, unlock_fn = _win_k32_lock_fns()
            offset, length = _WIN_GENERATION_LOCK_RANGE if generation else _WIN_FILE_LOCK_RANGE
            overlapped = _win_overlapped(offset)
            if not unlock_fn(msvcrt.get_osfhandle(fd), 0, length, 0, ctypes.byref(overlapped)):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _open_retirement_lock(path: Path) -> int:
    if not _is_nt_platform():
        return os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)

    import ctypes
    import msvcrt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    # Open the lease file itself (FILE_FLAG_OPEN_REPARSE_POINT) on a synchronous handle.
    handle = k32.CreateFileW(to_win_extended_path(path), 0xC0000000, 7, None, 4, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = None
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY | os.O_NOINHERIT)
        return fd
    finally:
        if fd is None and not k32.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


def _collect_standalone_slots(runtimes: Path, trash: Path, protected: set[str | None]) -> None:
    import stat

    windows = _is_nt_platform()
    for slot in sorted(Path(to_win_extended_path(runtimes)).iterdir()):
        if slot.name in protected:
            continue
        info = slot.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_reparse_tag", 0):
            continue
        fd = _open_retirement_lock(slot / ".inuse")
        acquired = False
        try:
            acquired = _try_standalone_lock(fd, generation=True)
            if not acquired:
                continue
            os.makedirs(to_win_extended_path(trash), exist_ok=True)
            retired = Path(to_win_extended_path(trash / f"{slot.name}.{os.getpid()}.{time.time_ns()}"))
            if windows:
                # NTFS prevents renaming a directory containing an open .inuse file.
                # Detach the interpreter under the lease so stale shim readers cannot launch it.
                venv = slot / ".venv"
                if os.path.lexists(venv):
                    os.rename(venv, retired.with_name(retired.name + ".venv"))
            else:
                os.rename(slot, retired)
        finally:
            if acquired:
                _release_standalone_lock(fd, generation=True)
            else:
                os.close(fd)
        if windows:
            os.rename(slot, retired)
    trash_path = Path(to_win_extended_path(trash))
    if trash_path.exists():
        import shutil

        shutil.rmtree(trash_path)


def _resolve_ca_bundle_standalone(explicit: Path | None) -> str | None:
    candidates: list[str] = []
    if explicit is not None:
        p = explicit.expanduser()
        if not p.is_file():
            raise _InstallCliError(f"CA bundle not found: {p}", exit_code=10, error_code="CA_BUNDLE_INVALID")
        return str(p)
    for var in ("MINDIE_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PIP_CERT"):
        val = os.environ.get(var, "").strip()
        if val:
            candidates.append(val)
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file():
            return str(p)
    return None


def _run_check_env(opts: dict[str, Any], started: float) -> dict[str, Any]:
    plat = _current_platform()
    data_home = _resolve_data_home(opts["data_home"])
    config_home = _resolve_config_home(opts["config_home"])
    ca = _resolve_ca_bundle_standalone(opts["ca_bundle"])
    py = None
    try:
        py = str(_resolve_signed_python(plat))
    except _InstallCliError:
        py = None
    uv = _which_native("uv", plat)
    proxy_keys = [k for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy") if os.environ.get(k)]
    return {
        "schema": "mindie-check-env/1",
        "zero_write": True,
        "platform": plat,
        "data_home": str(data_home),
        "config_home": str(config_home),
        "drvfs_blocked": _is_wsl_drvfs(data_home),
        "signed_python": py,
        "uv_binary": str(uv) if uv else None,
        "ca_bundle_resolved": ca,
        "offline": bool(opts["airgap"]) or os.environ.get("MINDIE_OFFLINE", "").strip() == "1",
        "proxy_vars_present": proxy_keys,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _download_https_standalone(
    url: str,
    *,
    allow_file_url: bool,
    max_bytes: int,
    dest_path: Path | None = None,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    ca_bundle: Path | None = None,
    airgap: bool = False,
    insecure: bool = False,
) -> bytes:
    import contextlib
    import hashlib
    import http.client
    import ssl
    import tempfile
    import urllib.error
    import urllib.parse
    import urllib.request

    safe_url = sanitize_url(url)
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme != "https" and not (allow_file_url and scheme == "file"):
        raise _InstallCliError(f"HTTPS-only URL required, got {safe_url!r}", exit_code=10, error_code="CHANNEL_INVALID")
    if scheme != "file" and (airgap or os.environ.get("MINDIE_OFFLINE", "").strip() == "1"):
        raise _InstallCliError(
            f"Outbound network forbidden in --airgap/offline mode for {safe_url}",
            exit_code=10,
            error_code="INCOMPLETE_AIRGAP_BUNDLE",
        )

    class _HttpsOnlyScrubRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            if urllib.parse.urlsplit(newurl).scheme.lower() != "https":
                raise _InstallCliError(f"Redirect downgraded from HTTPS: {sanitize_url(newurl)!r}", exit_code=10)
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is not None:
                for hdr in ("Authorization", "Proxy-Authorization"):
                    new_req.remove_header(hdr)
                    new_req.unredirected_hdrs.pop(hdr, None)
            return new_req

    def _maybe_raise_https_proxy_hint(cause: BaseException, orig_exc: BaseException) -> None:
        proxy = _active_https_proxy()
        if not proxy or not proxy.lower().startswith("https://"):
            return
        if isinstance(cause, ssl.SSLCertVerificationError):
            return
        if isinstance(cause, (ssl.SSLError, http.client.BadStatusLine, ConnectionResetError, EOFError)) or (
            isinstance(cause, OSError) and any(tok in str(cause).lower() for tok in ("eof", "wrong version", "ssl", "bad status", "tunnel", "connection reset"))
        ):
            safe_proxy = sanitize_url(proxy)
            raise _InstallCliError(
                f"Proxy TLS/protocol failure via {safe_proxy} fetching {safe_url}: {_sanitize_text_urls(str(cause))}. "
                "Hint: for standard HTTP CONNECT proxies like :8080 use `HTTPS_PROXY=http://...`; "
                "for TLS-to-proxy use `curl` or `--airgap`.",
                exit_code=10,
                error_code="PROXY_TLS_UNSUPPORTED",
            ) from orig_exc

    content_type: str | None = None
    if scheme == "file":
        local_path = Path(urllib.request.url2pathname(urllib.parse.unquote(parsed.path)))
        try:
            stream: Any = local_path.open("rb")
        except TimeoutError:
            raise
        except OSError as exc:
            raise _InstallCliError(f"Cannot read local file URL {safe_url}: {_sanitize_text_urls(str(exc))}", exit_code=1) from exc
    else:
        ca_file = _resolve_ca_bundle_standalone(ca_bundle)
        ctx = ssl.create_default_context(cafile=ca_file)
        if _is_insecure_tls_enabled(insecure):
            sys.stderr.write(
                "[WARN] TLS certificate verification disabled via explicit --insecure / MINDIE_INSECURE_TLS=1.\n"
            )
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url, headers={"User-Agent": "mindie-agent-installer/0.2.0"})
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx),
            _HttpsOnlyScrubRedirect(),
        )
        try:
            stream = opener.open(req, timeout=30.0)
            if getattr(stream, "headers", None):
                content_type = stream.headers.get("Content-Type")
        except TimeoutError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 407:
                raise _InstallCliError("Proxy authentication required (HTTP 407).", exit_code=10, error_code="PROXY_AUTH_REQUIRED") from exc
            raise _InstallCliError(f"HTTP {exc.code} fetching {safe_url}: {_sanitize_text_urls(str(exc.reason))}", exit_code=1) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(f"Timed out fetching {safe_url}") from exc
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise _InstallCliError(
                    f"Corporate/untrusted TLS CA for {safe_url}: {_sanitize_text_urls(str(exc.reason))}",
                    exit_code=10,
                    error_code="CORP_CA_UNTRUSTED",
                ) from exc
            if isinstance(exc.reason, BaseException):
                _maybe_raise_https_proxy_hint(exc.reason, exc)
            raise _InstallCliError(f"Network error fetching {safe_url}: {_sanitize_text_urls(str(exc.reason))}", exit_code=1) from exc
        except (http.client.HTTPException, EOFError) as exc:
            _maybe_raise_https_proxy_hint(exc, exc)
            raise _InstallCliError(f"Download error fetching {safe_url}: {_sanitize_text_urls(str(exc))}", exit_code=1) from exc
        except OSError as exc:
            _maybe_raise_https_proxy_hint(exc, exc)
            raise _InstallCliError(f"Download error fetching {safe_url}: {_sanitize_text_urls(str(exc))}", exit_code=1) from exc

    hasher = hashlib.sha256()
    total = 0
    buf = bytearray()
    tmp_ext: str | None = None
    sniffed = False
    try:
        with contextlib.ExitStack() as stack:
            fh = None
            if dest_path is not None:
                dest_parent_ext = to_win_extended_path(dest_path.parent)
                try:
                    os.makedirs(dest_parent_ext, exist_ok=True)
                    fh = stack.enter_context(
                        tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=dest_parent_ext,
                            prefix=".dl.",
                            suffix=".part",
                            delete=False,
                        )
                    )
                    tmp_ext = to_win_extended_path(fh.name)
                except TimeoutError:
                    raise
                except OSError as exc:
                    _raise_if_long_path_error(exc, dest_path)
                    raise
            while True:
                try:
                    chunk = stream.read(_CHUNK_BYTES)
                except TimeoutError:
                    raise
                except OSError as exc:
                    raise _InstallCliError(f"Stream failed for {safe_url}: {_sanitize_text_urls(str(exc))}", exit_code=1) from exc
                if not chunk:
                    break
                if scheme != "file" and not sniffed:
                    sniffed = True
                    if _is_html_interstitial(chunk[:512], content_type=content_type):
                        raise _InstallCliError(
                            f"Received HTML interstitial from {safe_url}",
                            exit_code=10,
                            error_code="GITCODE_RELEASE_BLOCKED",
                        )
                total += len(chunk)
                if total > max_bytes:
                    raise _InstallCliError(f"Download exceeded {max_bytes} B cap for {safe_url}", exit_code=1)
                hasher.update(chunk)
                if fh is not None:
                    fh.write(chunk)
                else:
                    buf.extend(chunk)
            if fh is not None:
                fh.flush()

        if expected_bytes is not None and total != expected_bytes:
            raise _InstallCliError(f"Size mismatch for {safe_url}: expected {expected_bytes}, got {total}", exit_code=1)
        if expected_sha256 is not None and hasher.hexdigest() != expected_sha256.lower():
            raise _InstallCliError(f"SHA-256 mismatch for {safe_url}", exit_code=1, error_code="CHECKSUM_MISMATCH")
        if dest_path is not None and tmp_ext is not None:
            try:
                os.replace(tmp_ext, to_win_extended_path(dest_path))
            except TimeoutError:
                raise
            except OSError as exc:
                _raise_if_long_path_error(exc, dest_path)
                raise
            tmp_ext = None
        return bytes(buf)
    finally:
        stream.close()
        if tmp_ext is not None:
            try:
                os.unlink(tmp_ext)
            except TimeoutError:
                raise
            except OSError:
                tmp_ext = None


def _read_corpora_manifest_version(rel_dir: Path) -> str:
    import re

    path = rel_dir / "corpus-manifest.json"
    try:
        with open(to_win_extended_path(path), encoding="utf-8-sig") as fh:
            parsed = json.load(fh)
        if not isinstance(parsed, dict) or parsed.get("schema") != "mindie-corpus/3":
            raise ValueError("expected mindie-corpus/3 metadata")
        version = parsed.get("corpus_version")
        if not isinstance(version, str) or not re.fullmatch(
            r"[0-9]+(?:\.[0-9]+)+(?:a[0-9]+|b[0-9]+|rc[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?",
            version.strip(),
        ):
            raise ValueError("missing or invalid corpus_version")
        return version.strip()
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise _InstallCliError(f"Invalid corpus identity at {path}: {exc}", error_code="CORPORA_MANIFEST_INVALID") from exc


def _safe_compact_suffix_standalone(norm_path: str, *, default: str) -> str:
    filename = norm_path.rsplit("/", 1)[-1]
    if "." in filename and not filename.startswith("."):
        ext = "." + filename.rsplit(".", 1)[1].lower()
        if 1 < len(ext) <= 12 and ext[1:].isascii() and ext[1:].isalnum():
            return ext
    return default


def _compact_feed_relpath_standalone(logical_relpath: str) -> str:
    import hashlib

    norm = _strip_win_extended_prefix(logical_relpath).replace("\\", "/").lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or "\x00" in norm:
        raise _InstallCliError(f"Unsafe corpus relpath: {logical_relpath!r}", exit_code=10)
    if norm == "corpus-manifest.json":
        return norm
    if norm.startswith("nodes/"):
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        suffix = _safe_compact_suffix_standalone(norm, default=".md" if norm.endswith(".md") else "")
        return f"n/{digest[:2]}/{digest[:16]}{suffix}"
    if norm.startswith("evidence/"):
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        suffix = _safe_compact_suffix_standalone(norm, default="")
        return f"e/{digest[:2]}/{digest[:16]}{suffix}"
    if norm.startswith("vocab/") and len(norm) <= 64:
        return norm
    if "/" not in norm and len(norm) <= 64:
        return norm
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    suffix = _safe_compact_suffix_standalone(norm, default="")
    bucket = "v" if norm.startswith("vocab/") else "x"
    return f"{bucket}/{digest[:2]}/{digest[:16]}{suffix}"


def _extract_corpora_archive_compact_standalone(archive: Path, dest: Path) -> None:
    import hashlib
    import stat
    import tarfile
    import zipfile

    try:
        os.makedirs(to_win_extended_path(dest), exist_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        _raise_if_long_path_error(exc, dest)
        raise
    dest_resolved = Path(_strip_win_extended_prefix(dest.resolve()))
    illegal_chars = frozenset('<>:"|?*')

    def _norm_member(member_name: str) -> str | None:
        norm = _strip_win_extended_prefix(member_name).replace("\\", "/")
        if not norm or "\x00" in norm or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
            raise _InstallCliError(f"Unsafe archive path: {member_name!r}", exit_code=10)
        parts = [p for p in norm.split("/") if p and p != "."]
        if not parts:
            return None
        for seg in parts:
            if (
                seg == ".."
                or any(ord(ch) < 32 or ch in illegal_chars for ch in seg)
                or seg.endswith((" ", "."))
                or seg.rstrip(" .").split(".", 1)[0].upper() in _WIN_RESERVED_NAMES
            ):
                raise _InstallCliError(f"Unsafe archive segment: {member_name!r}", exit_code=10)
        return "/".join(parts)

    def _detect_wrapper(entries: list[tuple[str, bool]]) -> str | None:
        files = {r for r, is_dir in entries if not is_dir}
        if "corpus-manifest.json" in files:
            return None
        tops = {
            r.split("/", 1)[0]
            for r, _ in entries
            if not r.startswith(".") and r.split("/", 1)[0] != "__MACOSX"
        }
        if len(tops) == 1:
            w = next(iter(tops))
            if f"{w}/corpus-manifest.json" in files:
                return w
        return None

    used: dict[str, str] = {}
    files_map: dict[str, str] = {}
    present_dirs: set[str] = set()
    total = 0
    limit = MAX_DOWNLOAD_BYTES * 2

    def _alloc(logical: str) -> str:
        cand = _compact_feed_relpath_standalone(logical)
        prev = used.get(cand)
        if prev is None or prev == logical:
            used[cand] = logical
            return cand
        bucket = "n" if logical.startswith("nodes/") else (
            "e" if logical.startswith("evidence/") else ("v" if logical.startswith("vocab/") else "x")
        )
        suffix = _safe_compact_suffix_standalone(logical, default="")
        for salt in range(1, 1024):
            digest = hashlib.sha256(f"{logical}\0{salt}".encode()).hexdigest()
            alt = f"{bucket}/{digest[:2]}/{digest[:16]}{suffix}"
            if alt not in used:
                used[alt] = logical
                return alt
        raise _InstallCliError(f"Compact path collision for {logical!r}", exit_code=10)

    def _write_stream(logical: str, src_fh: Any) -> None:
        nonlocal total
        if "/" in logical:
            present_dirs.add(logical.split("/", 1)[0])
        if logical == "compact-paths.json":
            return
        compact_rel = _alloc(logical)
        target = dest_resolved / compact_rel
        try:
            os.makedirs(to_win_extended_path(target.parent), exist_ok=True)
            with open(to_win_extended_path(target), "wb") as dst:
                while chunk := src_fh.read(_CHUNK_BYTES):
                    total += len(chunk)
                    if total > limit:
                        raise _InstallCliError("Archive exceeded uncompressed size cap.", exit_code=10)
                    dst.write(chunk)
        except TimeoutError:
            raise
        except OSError as exc:
            _raise_if_long_path_error(exc, target)
            raise
        if logical.startswith(("nodes/", "evidence/")) or compact_rel != logical:
            files_map[logical] = compact_rel

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive, "r") as zf:
            z_items: list[tuple[zipfile.ZipInfo, str, bool]] = []
            for info in zf.infolist():
                if ((info.external_attr >> 16) & 0o170000) == stat.S_IFLNK:
                    raise _InstallCliError(f"Forbidden symlink in ZIP: {info.filename!r}", exit_code=10)
                norm = _norm_member(info.filename)
                if norm is not None:
                    z_items.append((info, norm, info.is_dir() or info.filename.endswith("/")))
            wrapper = _detect_wrapper([(n, d) for _, n, d in z_items])
            prefix = f"{wrapper}/" if wrapper is not None else ""
            for info, norm, is_dir in z_items:
                if wrapper is not None:
                    if norm == wrapper or not norm.startswith(prefix):
                        continue
                    logical = norm[len(prefix) :]
                else:
                    logical = norm
                if not logical:
                    continue
                if is_dir:
                    present_dirs.add(logical.split("/", 1)[0])
                    if logical == "vocab" or (logical.startswith("vocab/") and len(logical) <= 64):
                        os.makedirs(to_win_extended_path(dest_resolved / logical), exist_ok=True)
                    continue
                with zf.open(info, "r") as src:
                    _write_stream(logical, src)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as tf:
            t_items: list[tuple[tarfile.TarInfo, str, bool]] = []
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise _InstallCliError(f"Forbidden link/device in TAR: {member.name!r}", exit_code=10)
                norm = _norm_member(member.name)
                if norm is None:
                    continue
                if member.isdir():
                    t_items.append((member, norm, True))
                    continue
                if not member.isfile():
                    raise _InstallCliError(f"Unsupported TAR entry: {member.name!r}", exit_code=10)
                t_items.append((member, norm, False))
            wrapper = _detect_wrapper([(n, d) for _, n, d in t_items])
            prefix = f"{wrapper}/" if wrapper is not None else ""
            for member, norm, is_dir in t_items:
                if wrapper is not None:
                    if norm == wrapper or not norm.startswith(prefix):
                        continue
                    logical = norm[len(prefix) :]
                else:
                    logical = norm
                if not logical:
                    continue
                if is_dir:
                    present_dirs.add(logical.split("/", 1)[0])
                    if logical == "vocab" or (logical.startswith("vocab/") and len(logical) <= 64):
                        os.makedirs(to_win_extended_path(dest_resolved / logical), exist_ok=True)
                    continue
                src = tf.extractfile(member)
                if src is not None:
                    with src:
                        _write_stream(logical, src)
    else:
        raise _InstallCliError(f"Unsupported archive format: {archive}", exit_code=10)

    if "vocab" in present_dirs:
        os.makedirs(to_win_extended_path(dest_resolved / "vocab"), exist_ok=True)
    manifest_payload = {
        "schema": "mindie-kb-compact-paths/1",
        "dirs": sorted(present_dirs),
        "files": dict(sorted(files_map.items())),
    }
    _atomic_write_bytes(
        dest_resolved / "compact-paths.json",
        (json.dumps(manifest_payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"),
    )


def _ingest_corpora_standalone(archive_path: Path, data_home: Path, expected_sha256: str | None = None) -> Path:
    import hashlib
    from datetime import datetime, timezone

    if not archive_path.is_file():
        raise _InstallCliError(f"Corpora archive missing: {archive_path}", exit_code=10, error_code="CORPORA_MISSING")
    h = hashlib.sha256()
    with archive_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if expected_sha256 is not None and actual != expected_sha256.strip().lower():
        raise _InstallCliError("Corpora SHA-256 mismatch.", exit_code=1, error_code="CHECKSUM_MISMATCH")
    feeds_root = data_home / "kb" / "feeds"
    rel_tag = actual[:16]
    rel_dir = feeds_root / "r" / rel_tag
    if not os.path.isdir(to_win_extended_path(rel_dir)):
        short4 = f"{time.time_ns() & 0xFFFF:04x}"
        stage = feeds_root / "r" / f".s-{short4}"
        try:
            _extract_corpora_archive_compact_standalone(archive_path, stage)
            corpus_version = _read_corpora_manifest_version(stage)
            try:
                os.replace(to_win_extended_path(stage), to_win_extended_path(rel_dir))
            except TimeoutError:
                raise
            except OSError as exc:
                _raise_if_long_path_error(exc, rel_dir)
                raise
        except BaseException:
            if os.path.exists(to_win_extended_path(stage)):
                import shutil

                shutil.rmtree(to_win_extended_path(stage), ignore_errors=True)
            raise
    else:
        corpus_version = _read_corpora_manifest_version(rel_dir)
    pointer_doc = {
        "schema_version": "mindie-kb-feeds-pointer/1",
        "release_sha": actual,
        "release_dir": rel_tag,
        "corpus_version": corpus_version,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
    }
    _atomic_write_bytes(
        feeds_root / "active-pointer.json",
        (json.dumps(pointer_doc, indent=2) + "\n").encode("utf-8"),
    )
    return rel_dir


def _warm_kb_snapshot_standalone(python_bin: Path, data_home: Path, env: dict[str, str]) -> bool:
    import subprocess
    """Warm `<data_home>/kb/snapshots/` index via installed runtime (non-fatal with warning on failure)."""

    warm_env = dict(env)
    warm_env["MINDIE_DATA_HOME"] = str(data_home)
    cmd = [
        str(python_bin),
        "-I",
        "-B",
        "-X",
        "utf8",
        "-m",
        "mindie_agent",
        "kb",
        "index",
        "--kb-root",
        str(data_home / "kb"),
        "--json",
    ]
    # Preserve PYTHONPATH when explicitly supplied by caller (e.g. direct source tests).
    if "PYTHONPATH" in env:
        cmd.remove("-I")
    try:
        proc = subprocess.run(
            cmd,
            env=warm_env,
            capture_output=True,
            timeout=30.0,
            creationflags=_win_creationflags(),
        )
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f"install.py [WARN]: KB snapshot warming failed (non-fatal): {exc}\n")
        return False
    if proc.returncode != 0:
        detail = (
            proc.stderr.decode("utf-8", errors="replace").strip()
            or proc.stdout.decode("utf-8", errors="replace").strip()
        )[:200]
        sys.stderr.write(f"install.py [WARN]: KB snapshot warming exited {proc.returncode} (non-fatal): {detail}\n")
        return False
    return True


def _build_slot_install_env(
    *,
    base_env: dict[str, str],
    uv_cache: Path,
    airgap: bool,
    ca_bundle: Path | None,
    index_url: str | None,
    insecure: bool = False,
) -> dict[str, str]:
    env = dict(base_env)
    if airgap:
        for key in [k for k in env if k.upper().startswith("PIP_")]:
            env.pop(key, None)
        env["MINDIE_OFFLINE"] = "1"
        env["PIP_CONFIG_FILE"] = os.devnull
        env["PIP_NO_INDEX"] = "1"
    elif index_url:
        env["UV_INDEX_URL"] = index_url
        env["PIP_INDEX_URL"] = index_url
    env["UV_CACHE_DIR"] = os.path.abspath(str(uv_cache))
    env["UV_NATIVE_TLS"] = "true"
    env["UV_SYSTEM_CERTS"] = "true"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    env["UV_OFFLINE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if ca_bundle is not None:
        ca_abs = os.path.abspath(str(ca_bundle))
        for k in ("MINDIE_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "PIP_CERT"):
            env[k] = ca_abs
    if _is_insecure_tls_enabled(insecure):
        env["MINDIE_INSECURE_TLS"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def _write_win_cli_wrapper_standalone(wrapper_path: Path, signed_python: Path) -> None:
    """Write 100% pure-ASCII Win32 `.cmd` wrapper (+ UTF-8 sidecar for non-ASCII Python paths)."""
    import shlex

    py_str = str(signed_python)
    _atomic_write_bytes(
        wrapper_path.with_suffix(""),
        (
            '#!/bin/sh\n'
            'basedir=$(dirname "$0")\n'
            f'exec {shlex.quote(signed_python.as_posix())} -S -B -X utf8 "$basedir/../current/mindie_shim.py" "$@"\n'
        ).encode(),
        mode=0o755,
    )
    # End the batch context before launching Python so uninstall can delete this wrapper.
    handoff = "(goto) 2>nul & "
    if py_str.isascii():
        py_esc = py_str.replace("%", "%%")
        wrapper_bytes = (
            f'@echo off\r\nsetlocal\r\n{handoff}"{py_esc}" -B -X utf8 "%~dp0..\\current\\mindie_shim.py" %*'
        ).encode("ascii")
        _atomic_write_bytes(wrapper_path, wrapper_bytes)
        return

    launcher_json = {
        "schema": "mindie-cli-launcher/1",
        "python": py_str,
        "shim": "..\\current\\mindie_shim.py",
    }
    ps1_body = (
        "$cfg = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'mindie-agent.launcher.json')"
        " -Encoding UTF8 -Raw -ErrorAction Stop | ConvertFrom-Json\n"
        "$shim = Join-Path $PSScriptRoot $cfg.shim\n"
        "& $cfg.python -B -X utf8 $shim @args\n"
        "if ($null -eq $LASTEXITCODE) { exit 1 }\n"
        "exit $LASTEXITCODE\n"
    )
    cmd_lines = (
        "@echo off",
        "setlocal",
        'set "_SYSROOT=%SystemRoot%"',
        'if "%_SYSROOT%"=="" set "_SYSROOT=C:\\Windows"',
        (
            f'{handoff}"%_SYSROOT%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"'
            " -NoProfile -NonInteractive -ExecutionPolicy Bypass"
            ' -File "%~dp0mindie-agent.launcher.ps1" %*'
        ),
    )
    _atomic_write_bytes(wrapper_path, "\r\n".join(cmd_lines).encode("ascii"))
    _atomic_write_bytes(
        wrapper_path.parent / "mindie-agent.launcher.json",
        (json.dumps(launcher_json, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    _atomic_write_bytes(
        wrapper_path.parent / "mindie-agent.launcher.ps1",
        ps1_body.encode("ascii"),
    )


def _discover_sibling_corpora_standalone(wheelhouse_src: Path) -> tuple[Path | None, str | None]:
    """Auto-discover sibling `mindie-corpora-*.tar.gz` next to a wheelhouse dir/archive & verify SHA256SUMS if present."""
    src_abs = wheelhouse_src.expanduser().resolve()
    search_dirs: list[Path] = [src_abs, src_abs.parent] if src_abs.is_dir() else [src_abs.parent]
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        cands = sorted(sdir.glob("mindie-corpora-*.tar.gz"))
        if not cands:
            continue
        chosen = cands[-1]
        sums_file = sdir / "SHA256SUMS"
        expected_sha: str | None = None
        if sums_file.is_file():
            sums_map = _parse_sha256sums_standalone(sums_file.read_text(encoding="utf-8-sig"))
            expected_sha = _lookup_sha256sum_standalone(sums_map, chosen.name)
            if expected_sha is None:
                raise _InstallCliError(
                    f"Sibling corpora {chosen.name} is missing from {sums_file}.",
                    exit_code=10,
                    error_code="CHECKSUM_MISMATCH",
                )
        return chosen, expected_sha
    return None, None


def _expose_posix_user_bin_symlinks_standalone(data_home: Path, plat: str) -> list[str]:
    """Best-effort expose `~/.local/bin/{mindie,mindie-agent}` symlinks on POSIX when writable."""
    if plat == "win32":
        return []
    base = data_home.expanduser().resolve()
    user_bin = Path.home() / ".local" / "bin"
    try:
        user_bin.mkdir(parents=True, exist_ok=True)
    except TimeoutError:
        raise
    except OSError:
        return []
    exposed: list[str] = []
    for name in ("mindie", "mindie-agent"):
        target = base / "bin" / name
        if not target.is_file():
            continue
        link = user_bin / name
        try:
            if link.is_symlink():
                raw_dest = os.readlink(link)
                dest_path = Path(raw_dest)
                if not dest_path.is_absolute():
                    dest_path = (link.parent / dest_path).resolve()
                owned = (
                    dest_path == target
                    or str(dest_path).startswith(str(base) + os.sep)
                    or (
                        dest_path.name in ("mindie", "mindie-agent")
                        and dest_path.parent.name == "bin"
                        and (dest_path.parent.parent / "current" / "mindie_shim.py").exists()
                    )
                )
                if not owned:
                    continue
                if dest_path != target:
                    tmp_link = user_bin / f".{name}.{os.getpid()}.tmp"
                    try:
                        if tmp_link.exists() or tmp_link.is_symlink():
                            tmp_link.unlink()
                        os.symlink(str(target), str(tmp_link))
                        os.replace(tmp_link, link)
                    except BaseException:
                        if tmp_link.is_symlink():
                            tmp_link.unlink()
                        raise
                exposed.append(str(link))
            elif not link.exists():
                os.symlink(str(target), str(link))
                exposed.append(str(link))
        except TimeoutError:
            raise
        except OSError:
            continue
    return exposed


def _find_uv_binary_standalone(plat: str) -> Path | None:
    found = _which_native("uv", plat)
    if found is not None:
        return found
    cands: list[Path] = []
    if plat == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            cands.append(Path(local_app) / "uv" / "uv.exe")
        cands.extend([Path.home() / ".local" / "bin" / "uv.exe", Path.home() / ".cargo" / "bin" / "uv.exe"])
    else:
        cands.extend([Path.home() / ".local" / "bin" / "uv", Path.home() / ".cargo" / "bin" / "uv", Path("/usr/local/bin/uv")])
    for cand in cands:
        try:
            if not cand.is_file():
                continue
            if plat != "win32" and not os.access(cand, os.X_OK):
                continue
            if plat == "wsl2" and (str(cand).startswith("/mnt/") or _is_wsl_drvfs(cand)) and _is_pe_binary(cand):
                continue
            return cand
        except TimeoutError:
            raise
        except OSError:
            continue
    return None


def _read_standalone_pointers(path: Path) -> dict[str, Any] | None:
    def safe_slot_id(value: object) -> bool:
        return (
            isinstance(value, str) and bool(value.strip())
            and value not in (".", "..")
            and not any(char in value for char in "/\\:\x00")
        )

    try:
        try:
            path.lstat()
        except FileNotFoundError:
            return None
        with open(to_win_extended_path(path), encoding="utf-8-sig") as source:
            raw = json.load(source)
        if not (
            isinstance(raw, dict) and raw.get("schema") == "mindie-runtime-pointers/1"
            and safe_slot_id(raw.get("current")) and "previous" in raw
            and (raw["previous"] is None or safe_slot_id(raw["previous"]))
            and type(raw.get("channel_revision")) is int and raw["channel_revision"] >= 0
            and isinstance(raw.get("updated_at"), str) and raw["updated_at"].strip()
        ):
            raise ValueError("expected all runtime pointer fields")
        return raw
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise _InstallCliError(f"Invalid runtime pointers at {path}: {exc}", error_code="CONFIG_CORRUPT") from exc


class _WheelSet:
    __slots__ = ("platform", "python_abi", "wheel_set_sha256")

    def __init__(self, platform: str, python_abi: str, wheel_set_sha256: str) -> None:
        self.platform = platform
        self.python_abi = python_abi
        self.wheel_set_sha256 = wheel_set_sha256

    def _asdict(self) -> dict[str, str]:
        return {
            "platform": self.platform,
            "python_abi": self.python_abi,
            "wheel_set_sha256": self.wheel_set_sha256,
        }


def _file_sha256(path: Path) -> str:
    import hashlib

    with open(to_win_extended_path(path), "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _standalone_wheel_set(
    wheeldir: Path, source: Path | None, checksums: dict[str, str] | None, plat: str, python: Path,
) -> _WheelSet:
    import hashlib
    import platform
    import re

    sums_paths = [wheeldir / "SHA256SUMS"]
    if source is not None and source.is_file():
        sums_paths.append(source.parent / "SHA256SUMS")
    for path in sums_paths:
        if path.is_file():
            checksums = _parse_sha256sums_standalone(path.read_text(encoding="utf-8-sig"))
            break

    def verify(name: str, digest: str, expected: str | None) -> None:
        if digest != expected:
            raise _InstallCliError(
                f"SHA256SUMS does not match {name}: expected {expected}, got {digest}.",
                error_code="WHEELHOUSE_CHECKSUM_MISMATCH",
            )

    pairs = [(wheel.name, _file_sha256(wheel)) for wheel in sorted(wheeldir.glob("*.whl"))]
    if checksums is not None:
        archive_sum = None
        if source is not None and source.is_file():
            archive_sum = _lookup_sha256sum_standalone(checksums, source.name)
            if archive_sum is not None:
                verify(source.name, _file_sha256(source), archive_sum)
        if (source is not None and archive_sum is None) or any(name.endswith(".whl") for name in checksums):
            for name, digest in pairs:
                verify(name, digest, _lookup_sha256sum_standalone(checksums, name))

    arch = platform.machine().strip().lower()
    platform_key = f"{plat}-{'x86_64' if arch == 'amd64' else arch or 'unknown'}"
    abi = f"py{sys.version_info.major}{sys.version_info.minor}"
    if not python.samefile(sys.executable):
        import subprocess

        proc = subprocess.run(
            [str(python), "-I", "-c", "import sys; print('py%d%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=5.0, creationflags=_win_creationflags(),
        )
        abi = proc.stdout.strip()
        if proc.returncode != 0 or re.fullmatch(r"py[0-9]+", abi) is None:
            raise _InstallCliError(f"Could not identify the ABI of {python}.", error_code="PYTHON_UNAVAILABLE")
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    return _WheelSet(platform_key, abi, digest)


def _require_matching_slot(slot_dir: Path, wheel_set: _WheelSet) -> None:
    ready_path = to_win_extended_path(slot_dir / ".ready")
    try:
        with open(ready_path, encoding="utf-8-sig") as source:
            ready = json.load(source)
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        raise _InstallCliError(
            f"Cannot read {ready_path}: {exc}. Re-run install with --upgrade to replace the active generation.",
            error_code="WHEEL_SET_CHANGED",
        ) from exc
    if (
        not isinstance(ready, dict) or ready.get("schema") != "mindie-slot-ready/1"
        or any(ready.get(key) != value for key, value in wheel_set._asdict().items())
    ):
        raise _InstallCliError(
            "The supplied wheel set does not match the active slot's recorded platform, Python ABI and digest. "
            "Re-run install with --upgrade to replace the active generation.",
            error_code="WHEEL_SET_CHANGED",
        )
    pkg = ready.get("pkg")
    if isinstance(pkg, str):
        path = Path(pkg.replace("\\", "/"))
        if (
            not pkg.startswith(("/", "\\")) and ":" not in pkg and ".." not in path.parts
            and path.parts[-2:] == ("mindie_agent", "__init__.py")
        ):
            root = Path(to_win_extended_path(slot_dir)).resolve()
            target = (root / path).resolve()
            if target.is_relative_to(root) and target.is_file():
                return
    raise _InstallCliError(
        "The active slot's .ready package entry is unusable. Re-run install with --upgrade to replace it.",
        error_code="ACTIVE_SLOT_BROKEN",
    )


def _subprocess_detail(result: subprocess.CompletedProcess[bytes]) -> str:
    stderr = result.stderr.decode("utf-8", errors="replace").strip()
    stdout = result.stdout.decode("utf-8", errors="replace").strip()
    return "\n".join(line for line in (stderr, stdout) if line) or f"exit={result.returncode}"


def _register_standalone_hosts(
    hosts: list[str], python: str, data_home: Path, signed_python: Path, surface: str, env: dict[str, str],
    *, requested: tuple[str, ...],
) -> tuple[list[dict[str, Any]], str | None]:
    import subprocess

    if not hosts:
        return [], None
    command = [
        python, "-I", "-B", "-X", "utf8", "-m", "mindie_agent.install.installer",
        "--apply-hosts-only", "--data-home", str(data_home), "--signed-python", str(signed_python),
        "--surface", surface, "--json",
    ]
    selection = requested if "all" in requested else hosts
    for host in selection:
        command.extend(["--host", host])
    try:
        result = subprocess.run(command, env=env, capture_output=True, timeout=60.0, creationflags=_win_creationflags())
    except (TimeoutError, OSError, subprocess.TimeoutExpired) as exc:
        return [], f"Could not run host registration: {exc}"

    stderr = result.stderr.decode("utf-8", errors="replace").strip()
    try:
        receipts = json.loads(result.stdout)
    except (UnicodeError, json.JSONDecodeError) as exc:
        return [], f"Host registration produced invalid receipt JSON: {stderr or exc}"
    if not isinstance(receipts, list) or not all(
        isinstance(item, dict) and item.get("host_id") in hosts
        and isinstance(item.get("outcome"), str) and isinstance(item.get("message"), str)
        for item in receipts
    ):
        return [], "Host registration produced an invalid receipt list."
    failed = [
        f"{item['host_id']}: {item['message']}" for item in receipts
        if item["outcome"] != "succeeded" and not (item["outcome"] == "skipped" and item.get("skipped") is True)
    ]
    reported = {item["host_id"] for item in receipts}
    failed.extend(f"{host}: no registration receipt returned" for host in hosts if host not in reported)
    if failed:
        return receipts, "Host registration failed for " + ", ".join(failed)
    if result.returncode != 0:
        return receipts, f"Host registration exited {result.returncode}: {stderr}"
    return receipts, None


def _run_standalone_install(opts: dict[str, Any], started: float) -> tuple[int, dict[str, Any]]:
    import hashlib
    import re
    import shlex
    import shutil
    import subprocess
    import tempfile
    import urllib.parse
    from datetime import datetime, timezone

    plan = _build_dry_run_plan(opts, started)
    plat = str(plan["platform"])
    data_home = Path(plan["data_home"])
    config_home = Path(plan["config_home"])
    signed_python = Path(plan["signed_python"])
    airgap = bool(opts["airgap"]) or os.environ.get("MINDIE_OFFLINE", "").strip() == "1"
    skip_corpora = bool(opts["skip_corpora"])
    no_uv = bool(opts["no_uv"])
    insecure = bool(opts["insecure"])
    ca_bundle: Path | None = opts["ca_bundle"]
    index_url: str | None = opts["index_url"]
    wheelhouse_src: Path | None = opts["wheelhouse_dir"]
    bundle_dir: Path | None = opts["bundle_dir"]
    corpora_src: Path | None = opts["corpora"]
    corpora_sha: str | None = None
    allow_file_url = bool(opts["allow_file_url"]) or (
        isinstance(opts["channel_url"], str) and opts["channel_url"].startswith("file://")
    )

    if _is_nt_platform() and not _win_long_paths_enabled():
        _check_win_path_length("data_home", data_home, _WIN_MAX_DIR_PATH)
    update_lock_fd = _acquire_standalone_lock(data_home / "runtime" / "update.lock", timeout_s=0.0)
    unpublished_slot: Path | None = None
    try:
        pointers_path = Path(plan["pointers_path"])
        prior_pointers = _read_standalone_pointers(pointers_path)
        runtimes_dir = data_home / "runtime" / "runtimes"
        if prior_pointers is None and runtimes_dir.is_dir() and any(runtimes_dir.iterdir()):
            raise _InstallCliError("Runtime slots exist without protective pointers.", error_code="CONFIG_CORRUPT")
        tmp_root = Path(tempfile.mkdtemp(prefix="mindie-standalone-install-"))
        try:
            channel_rev = 1 if prior_pointers is None else prior_pointers["channel_revision"] + 1
            checksums: dict[str, str] | None = None

            if bundle_dir is not None:
                if not bundle_dir.is_dir():
                    raise _InstallCliError(f"Bundle dir not found: {bundle_dir}", exit_code=10, error_code="INCOMPLETE_AIRGAP_BUNDLE")
                sums_file = bundle_dir / "SHA256SUMS"
                checksums = _parse_sha256sums_standalone(sums_file.read_text(encoding="utf-8-sig")) if sums_file.is_file() else None
                if airgap and checksums is None:
                    raise _InstallCliError("Missing SHA256SUMS in --bundle-dir.", exit_code=10, error_code="INCOMPLETE_AIRGAP_BUNDLE")
                wh_cands = sorted(bundle_dir.glob("mindie-agent-*-wheelhouse*.tar.gz")) + sorted(bundle_dir.glob("*wheelhouse*.zip"))
                if wheelhouse_src is None:
                    loose_wheels = bundle_dir / "wheelhouse"
                    if wh_cands:
                        wheelhouse_src = wh_cands[-1]
                    elif loose_wheels.is_dir():
                        wheelhouse_src = loose_wheels
                    elif any(bundle_dir.glob("mindie_agent-*.whl")):
                        wheelhouse_src = bundle_dir
                if wheelhouse_src is None:
                    raise _InstallCliError(f"No wheelhouse found in {bundle_dir}", exit_code=10, error_code="INCOMPLETE_AIRGAP_BUNDLE")
                if corpora_src is None and not skip_corpora:
                    c_cands = sorted(bundle_dir.glob("mindie-corpora-*.tar.gz"))
                    if c_cands:
                        corpora_src = c_cands[-1]
                    elif airgap:
                        raise _InstallCliError("Missing mindie-corpora-*.tar.gz in --bundle-dir.", exit_code=10, error_code="INCOMPLETE_AIRGAP_BUNDLE")
                if checksums is not None:
                    if wheelhouse_src.is_file():
                        exp_wh = _lookup_sha256sum_standalone(checksums, wheelhouse_src.name)
                        if exp_wh is None:
                            raise _InstallCliError(f"{wheelhouse_src.name} missing from SHA256SUMS.", exit_code=10, error_code="CHECKSUM_MISMATCH")
                        act_wh = _file_sha256(wheelhouse_src)
                        if act_wh != exp_wh:
                            raise _InstallCliError("Wheelhouse SHA-256 mismatch.", exit_code=1, error_code="CHECKSUM_MISMATCH")
                    if corpora_src is not None and corpora_src.is_file():
                        exp_cp = _lookup_sha256sum_standalone(checksums, corpora_src.name)
                        if exp_cp is None:
                            raise _InstallCliError(f"{corpora_src.name} missing from SHA256SUMS.", exit_code=10, error_code="CHECKSUM_MISMATCH")
                        corpora_sha = exp_cp

            if wheelhouse_src is not None:
                if not wheelhouse_src.exists():
                    raise _InstallCliError(f"Wheelhouse not found: {wheelhouse_src}", exit_code=10)
                if corpora_src is None and not skip_corpora:
                    sib_corp, sib_sha = _discover_sibling_corpora_standalone(wheelhouse_src)
                    if sib_corp is not None:
                        corpora_src = sib_corp
                        corpora_sha = sib_sha
                    elif bundle_dir is None and os.environ.get("_MINDIE_NO_CORPORA_WARNED") != "1":
                        sys.stderr.write(
                            "[WARN] --wheelhouse-dir has no --corpora and no sibling mindie-corpora-*.tar.gz; "
                            "0 KB units installed. Remediation: pass --corpora <mindie-corpora-*.tar.gz> "
                            "or run 'mindie kb sync --offline-bundle <path>'.\n"
                        )
                if wheelhouse_src.is_dir():
                    wh_dir = wheelhouse_src
                else:
                    wh_dir = tmp_root / "wh"
                    _safe_extract_standalone(wheelhouse_src, wh_dir)
                    if not list(wh_dir.glob("*.whl")):
                        subs = [p for p in wh_dir.iterdir() if p.is_dir() and list(p.glob("*.whl"))]
                        if subs:
                            wh_dir = subs[0]
                whl_re = re.compile(r"^mindie[_-]agent-([^-]+)-.+\.whl$", re.IGNORECASE)
                vers = [m.group(1) for p in sorted(wh_dir.glob("*.whl")) if (m := whl_re.match(p.name))]
                if not vers:
                    raise _InstallCliError(f"No mindie-agent wheel found in {wh_dir}", exit_code=10)
                target_version = vers[-1]
            else:
                ch_url = str(plan["effective_channel_url"])
                ch_data = json.loads(
                    _download_https_standalone(
                        ch_url,
                        allow_file_url=allow_file_url,
                        max_bytes=MAX_MANIFEST_BYTES,
                        ca_bundle=ca_bundle,
                        airgap=airgap,
                        insecure=insecure,
                    ).decode("utf-8-sig")
                )
                if ch_data.get("schema") != "mindie-release-channel/1":
                    raise _InstallCliError("Invalid release-channel.json schema.", exit_code=10)
                target_version = str(ch_data["version"])
                channel_rev = int(ch_data["revision"])
                pkg = ch_data["package"]
                sums_text = _download_https_standalone(
                    pkg["sha256sums_url"],
                    allow_file_url=allow_file_url,
                    max_bytes=MAX_MANIFEST_BYTES,
                    ca_bundle=ca_bundle,
                    airgap=airgap,
                    insecure=insecure,
                ).decode("utf-8-sig")
                checksums = _parse_sha256sums_standalone(sums_text)
                wh_name = Path(urllib.parse.unquote(urllib.parse.urlsplit(pkg["wheelhouse_url"]).path)).name
                sums_wh = _lookup_sha256sum_standalone(checksums, wh_name)
                if sums_wh is None or sums_wh != str(pkg["wheelhouse_sha256"]).lower():
                    raise _InstallCliError("Wheelhouse filename/digest mismatch in SHA256SUMS.", exit_code=1, error_code="CHECKSUM_MISMATCH")
                dl_archive = tmp_root / "wheelhouse.tar.gz"
                _download_https_standalone(
                    pkg["wheelhouse_url"],
                    allow_file_url=allow_file_url,
                    max_bytes=MAX_DOWNLOAD_BYTES,
                    dest_path=dl_archive,
                    expected_sha256=pkg["wheelhouse_sha256"],
                    expected_bytes=int(pkg["wheelhouse_bytes"]),
                    ca_bundle=ca_bundle,
                    airgap=airgap,
                    insecure=insecure,
                )
                wh_dir = tmp_root / "wh"
                _safe_extract_standalone(dl_archive, wh_dir)
                if not list(wh_dir.glob("*.whl")):
                    subs = [p for p in wh_dir.iterdir() if p.is_dir() and list(p.glob("*.whl"))]
                    if subs:
                        wh_dir = subs[0]
                if corpora_src is None and not skip_corpora and isinstance(ch_data.get("corpora"), dict):
                    corp = ch_data["corpora"]
                    corp_url = str(corp.get("bundle_url") or "")
                    corp_sha = str(corp.get("bundle_sha256") or "").lower()
                    if corp_url and corp_sha:
                        corp_name = Path(urllib.parse.unquote(urllib.parse.urlsplit(corp_url).path)).name
                        sums_cp = _lookup_sha256sum_standalone(checksums, corp_name)
                        if sums_cp is None or sums_cp != corp_sha:
                            raise _InstallCliError("Corpora digest mismatch in SHA256SUMS.", exit_code=1, error_code="CHECKSUM_MISMATCH")
                        dl_corp = tmp_root / (corp_name or "corpora.tar.gz")
                        _download_https_standalone(
                            corp_url,
                            allow_file_url=allow_file_url,
                            max_bytes=MAX_DOWNLOAD_BYTES,
                            dest_path=dl_corp,
                            expected_sha256=corp_sha,
                            expected_bytes=int(corp["bundle_bytes"]) if corp.get("bundle_bytes") else None,
                            ca_bundle=ca_bundle,
                            airgap=airgap,
                            insecure=insecure,
                        )
                        corpora_src = dl_corp
                        corpora_sha = corp_sha

            wheel_set = _standalone_wheel_set(wh_dir, wheelhouse_src, checksums, plat, signed_python)
            reused = prior_pointers is not None and not opts["upgrade"]
            if reused:
                slot_id = prior_pointers["current"]
                channel_rev = prior_pointers["channel_revision"]
                _require_matching_slot(runtimes_dir / slot_id, wheel_set)
            else:
                h8 = hashlib.sha256(f"{target_version}|{os.getpid()}|{time.time_ns()}".encode()).hexdigest()[:8]
                slot_id = f"{wheel_set.platform}-{wheel_set.python_abi}-{target_version}-{h8}"
            trash_dir = data_home / "runtime" / ".trash"
            slot_dir = runtimes_dir / slot_id
            venv_dir = slot_dir / ".venv"
            uv_cache = Path(os.path.abspath(os.environ.get("UV_CACHE_DIR") or str(data_home / "uv-cache")))
            wh_dir_abs = Path(_strip_win_extended_prefix(os.path.abspath(str(wh_dir))))
            venv_dir_abs = _strip_win_extended_prefix(os.path.abspath(str(venv_dir)))
            signed_python_abs = _strip_win_extended_prefix(os.path.abspath(str(signed_python)))
            cand_py = venv_dir / ("Scripts/python.exe" if plat == "win32" else "bin/python")
            if reused and not Path(to_win_extended_path(cand_py)).is_file():
                raise _InstallCliError(
                    "The active slot's interpreter is missing. Re-run install with --upgrade to replace it.",
                    error_code="ACTIVE_SLOT_BROKEN",
                )
            cand_py_abs = _strip_win_extended_prefix(os.path.abspath(str(cand_py)))
            shim_path = Path(plan["shim_path"])
            wrapper_path = Path(plan["cli_wrapper_path"])
            # Windows 11 Smart App Control (WDAC) blocks unsigned Rust trampolines from `uv venv` (WinError 4551).
            uv_bin = None if reused or no_uv or plat == "win32" else _find_uv_binary_standalone(plat)
            uv_bin_abs = _strip_win_extended_prefix(os.path.abspath(str(uv_bin))) if uv_bin is not None else None

            env = _build_slot_install_env(
                base_env=dict(os.environ),
                uv_cache=uv_cache,
                airgap=airgap,
                ca_bundle=ca_bundle,
                index_url=index_url,
                insecure=insecure,
            )
            cflags = _win_creationflags()
            if not reused:
                _validate_win_subprocess_paths(
                    venv_dir=Path(venv_dir_abs),
                    cand_py=Path(cand_py_abs),
                    signed_python=Path(signed_python_abs),
                    wh_dir=wh_dir_abs,
                    shim_path=shim_path,
                    wrapper_path=wrapper_path,
                    uv_cache=uv_cache,
                    uv_bin=Path(uv_bin_abs) if uv_bin_abs is not None else None,
                )

                for req_dir in (runtimes_dir, uv_cache):
                    try:
                        os.makedirs(to_win_extended_path(req_dir), exist_ok=True)
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        _raise_if_long_path_error(exc, req_dir)
                        raise
                try:
                    os.mkdir(to_win_extended_path(slot_dir))
                except TimeoutError:
                    raise
                except OSError as exc:
                    _raise_if_long_path_error(exc, slot_dir)
                    raise

                unpublished_slot = slot_dir
                if uv_bin_abs is not None:
                    venv_cmd = [
                        uv_bin_abs, "venv", "--no-python-downloads", "--python", signed_python_abs, venv_dir_abs,
                    ]
                    pip_cmd = [
                        uv_bin_abs, "pip", "install", "--offline", "--no-cache", "--no-python-downloads", "--native-tls",
                        "--python", cand_py_abs, "--no-index", "--find-links", str(wh_dir_abs), "--only-binary=:all:",
                    ]
                    if (wh_dir_abs / "requirements.txt").is_file():
                        pip_cmd.extend(["--override", "requirements.txt"])
                    backend = "uv"
                else:
                    venv_cmd = [signed_python_abs, "-m", "venv", venv_dir_abs]
                    pip_cmd = [
                        cand_py_abs, "-m", "pip", "install", "--no-cache-dir", "--no-index", "--find-links", str(wh_dir_abs),
                        "--only-binary=:all:", "--no-build-isolation",
                    ]
                    backend = "python -m"
                v_proc = subprocess.run(
                    venv_cmd, env=env, capture_output=True, timeout=120.0, creationflags=cflags,
                )
                if v_proc.returncode != 0:
                    detail = _subprocess_detail(v_proc)
                    detail_low = detail.lower()
                    is_wdac = plat == "win32" and (
                        "4551" in detail_low
                        or "application control" in detail_low
                        or "smart app control" in detail_low
                        or "应用程序控制" in detail
                    )
                    if is_wdac:
                        raise _InstallCliError(
                            f"{backend} venv blocked by Windows Smart App Control (WinError 4551): {detail}. "
                            "Use official signed CPython 3.11+ from python.org (`py -3`).",
                            error_code="WIN_APP_CONTROL_BLOCKED",
                        )
                    code = "UV_DOWNLOAD_BLOCKED" if uv_bin_abs and "python-build-standalone" in detail_low else "SLOT_BUILD_FAILED"
                    raise _InstallCliError(f"{backend} venv failed: {detail}", error_code=code)
                p_proc = subprocess.run(
                    [*pip_cmd, "mindie-agent"], cwd=wh_dir_abs, env=env, capture_output=True,
                    timeout=180.0, creationflags=cflags,
                )
                if p_proc.returncode != 0:
                    backend = "uv pip" if uv_bin_abs else "pip"
                    raise _InstallCliError(f"{backend} install failed: {_subprocess_detail(p_proc)}", error_code="SLOT_BUILD_FAILED")

                venv_ext = Path(to_win_extended_path(venv_dir))
                slot_ext = Path(to_win_extended_path(slot_dir))
                pkg_hits = sorted(venv_ext.rglob("mindie_agent/__init__.py"))
                if not pkg_hits or not pkg_hits[0].resolve(strict=True).is_relative_to(slot_ext.resolve(strict=True)):
                    raise _InstallCliError("Candidate slot lacks a contained MindIE package.", error_code="SLOT_BUILD_FAILED")
                rel_pkg = pkg_hits[0].relative_to(slot_ext).as_posix()
                ready = {"schema": "mindie-slot-ready/1", "pkg": rel_pkg, **wheel_set._asdict()}
                _atomic_write_bytes(
                    slot_dir / ".ready", (json.dumps(ready, separators=(",", ":")) + "\n").encode("utf-8"),
                )

            probe_error = "PROBE_FAILED"
            probe_remediation = ""
            if reused:
                probe_error = "ACTIVE_SLOT_BROKEN"
                probe_remediation = " Re-run install with --upgrade to replace it."
            # Exercise the selected runtime before exposing it to hosts.
            probe_a = subprocess.run(
                [cand_py_abs, "-I", "-B", "-X", "utf8", "-c", "import sys,mindie_agent;assert mindie_agent.__version__==sys.argv[1] and 'torch' not in sys.modules and 'torch_npu' not in sys.modules", target_version],
                env=env, capture_output=True, timeout=2.0, creationflags=cflags,
            )
            if probe_a.returncode != 0 or probe_a.stdout:
                raise _InstallCliError(
                    f"Runtime slot failed Probe A.{probe_remediation}",
                    exit_code=10 if reused else 1, error_code=probe_error,
                )
            mcp_in = (
                b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"mindie-probe","version":"1"}}}\n'
                b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n'
            )
            probe_b = subprocess.run(
                [cand_py_abs, "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "mcp", "serve", "--surface", "kb"],
                input=mcp_in, env=env, capture_output=True, timeout=3.0, creationflags=cflags,
            )
            if probe_b.returncode != 0 or not probe_b.stdout or probe_b.stdout[:1] not in (b"{", b"C"):
                raise _InstallCliError(
                    f"Runtime slot failed Probe B.{probe_remediation}",
                    exit_code=10 if reused else 1, error_code=probe_error,
                )

            if corpora_src is not None and not skip_corpora and (not reused or opts["corpora"] is not None):
                _ingest_corpora_standalone(corpora_src, data_home, expected_sha256=corpora_sha)
                _warm_kb_snapshot_standalone(Path(cand_py_abs), data_home, env)
        finally:
            shutil.rmtree(to_win_extended_path(tmp_root))

        # Write 49L shim, current/launcher.json custom-home metadata, and dual CLI wrappers (mindie + mindie-agent)
        homes_path = data_home / "current" / "launcher.json"
        persisted_cfg: str | None = None
        if opts["config_home"] is not None:
            persisted_cfg = str(config_home.expanduser().resolve())
        elif os.environ.get("MINDIE_CONFIG_HOME", "").strip():
            persisted_cfg = str(Path(os.environ["MINDIE_CONFIG_HOME"]).expanduser().resolve())
        else:
            try:
                try:
                    homes_path.lstat()
                except FileNotFoundError:
                    pass
                else:
                    existing_homes = json.loads(homes_path.read_text(encoding="utf-8-sig"))
                    if (
                        not isinstance(existing_homes, dict) or existing_homes.get("schema") != "mindie-shim-homes/1"
                        or not {"data_home", "python"} <= existing_homes.keys()
                    ):
                        raise ValueError("expected mindie-shim-homes/1 with data_home and python")
                    for key in ("data_home", "config_home", "python"):
                        if key in existing_homes:
                            value = existing_homes[key]
                            if not isinstance(value, str) or not value.strip() or "\x00" in value or not Path(value).is_absolute():
                                raise ValueError(f"{key} must be an absolute path")
                    persisted_cfg = existing_homes.get("config_home")
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                raise _InstallCliError(f"Invalid launcher metadata at {homes_path}: {exc}", error_code="CONFIG_CORRUPT") from exc
        launcher_meta: dict[str, str] = {
            "schema": "mindie-shim-homes/1",
            "data_home": str(data_home.expanduser().resolve()),
            "python": str(signed_python),
        }
        if persisted_cfg:
            launcher_meta["config_home"] = persisted_cfg
        _atomic_write_bytes(shim_path, _SHIM_TEMPLATE.encode("utf-8"), mode=0o755)
        _atomic_write_bytes(
            homes_path,
            (json.dumps(launcher_meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        alias_wrapper_path = data_home / "bin" / ("mindie.cmd" if plat == "win32" else "mindie")
        if plat == "win32":
            _write_win_cli_wrapper_standalone(wrapper_path, signed_python)
            _write_win_cli_wrapper_standalone(alias_wrapper_path, signed_python)
        else:
            shim_abs_q = shlex.quote(str(shim_path.expanduser().resolve()))
            wrapper_bytes = f'#!/usr/bin/env sh\nexec {shlex.quote(str(signed_python))} -S -B -X utf8 {shim_abs_q} "$@"\n'.encode()
            _atomic_write_bytes(wrapper_path, wrapper_bytes, mode=0o755)
            _atomic_write_bytes(alias_wrapper_path, wrapper_bytes, mode=0o755)
        exposed_symlinks = _expose_posix_user_bin_symlinks_standalone(data_home, plat)

        if reused:
            previous_slot_id = prior_pointers["previous"]
        else:
            # Publish the new generation and retire only slots no longer protected by either pointer.
            previous_slot_id = prior_pointers["current"] if prior_pointers is not None else None
            ptr_lock_fd = _acquire_standalone_lock(data_home / "runtime" / "pointers.lock", timeout_s=10.0)
            try:
                if _read_standalone_pointers(pointers_path) != prior_pointers:
                    raise _InstallCliError("Runtime pointers changed during install.", error_code="POINTER_CAS_MISMATCH")
                pointers_payload = {
                    "schema": "mindie-runtime-pointers/1",
                    "current": slot_id,
                    "previous": previous_slot_id,
                    "channel_revision": channel_rev,
                    "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
                }
                _atomic_write_bytes(pointers_path, (json.dumps(pointers_payload, indent=2) + "\n").encode("utf-8"))
                unpublished_slot = None
                _collect_standalone_slots(runtimes_dir, trash_dir, {slot_id, previous_slot_id})
            finally:
                _release_standalone_lock(ptr_lock_fd)

        if opts["channel_url"] and not airgap:
            cfg_path = config_home / "config.json"
            cfg_doc: dict[str, Any] = {}
            if os.path.isfile(to_win_extended_path(cfg_path)):
                try:
                    with open(to_win_extended_path(cfg_path), encoding="utf-8-sig") as cfh:
                        loaded_cfg = json.load(cfh)
                    if not isinstance(loaded_cfg, dict):
                        raise _InstallCliError(f"Corrupt {cfg_path}", exit_code=10, error_code="CONFIG_CORRUPT")
                    cfg_doc = dict(loaded_cfg)
                except TimeoutError:
                    raise
                except (OSError, json.JSONDecodeError) as exc:
                    raise _InstallCliError(f"Corrupt {cfg_path}: {exc}", exit_code=10, error_code="CONFIG_CORRUPT") from exc
            cfg_doc["channel_url"] = str(opts["channel_url"]).strip()
            _atomic_write_bytes(cfg_path, (json.dumps(cfg_doc, indent=2) + "\n").encode("utf-8"))

        # Privacy consent: write default local-only only if missing
        privacy_path = Path(plan["privacy_path"])
        privacy_init = False
        if not os.path.isfile(to_win_extended_path(privacy_path)):
            privacy_payload = {
                "schema": "mindie-consent/1",
                "tier": opts["privacy"] or "local-only",
                "choice_revision": 1,
                "scope_key": "global",
                "project_roots": [],
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
                "updated_by": "install",
            }
            _atomic_write_bytes(privacy_path, (json.dumps(privacy_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"), mode=0o600)
            privacy_init = True

        env.update(MINDIE_DATA_HOME=str(data_home), MINDIE_CONFIG_HOME=str(config_home))
        host_receipts, host_error = _register_standalone_hosts(
            plan["selected_hosts"], cand_py_abs, data_home, signed_python, str(opts["surface"]), env,
            requested=opts["hosts"],
        )

        # Delegate shell-RC wiring, PATH-shadow detection, and optional shadow cleanup to the new slot.
        path_guard_meta: dict[str, Any] = {"shell_rc_updated": [], "path_shadows": [], "shadow_cleanup": None}
        pg_code = (
            "import json, sys; from pathlib import Path; "
            "from mindie_agent.install.path_guard import ("
            "clean_shadowed_cli_installs, detect_cli_path_shadows, ensure_managed_bin_in_shell_rc); "
            "dh, no_rc, clean = Path(sys.argv[1]), sys.argv[2] == '1', sys.argv[3] == '1'; "
            "rc_u = [] if no_rc else [str(p) for p in ensure_managed_bin_in_shell_rc(dh).updated_files]; "
            "aud = detect_cli_path_shadows(dh); cln = None; "
            "\nif clean and aud.shadows:\n"
            " cln = clean_shadowed_cli_installs(aud).to_dict(); aud = detect_cli_path_shadows(dh)\n"
            "print(json.dumps({'shell_rc_updated': rc_u, 'path_shadows': [s.to_dict() for s in aud.shadows], 'shadow_cleanup': cln}))"
        )
        try:
            pg_res = subprocess.run(
                [
                    cand_py_abs, "-I", "-B", "-X", "utf8", "-c", pg_code,
                    str(data_home), "1" if opts["no_shell_rc"] else "0", "1" if opts["clean_shadow"] else "0",
                ],
                env=env, capture_output=True, text=True, timeout=35.0, creationflags=cflags,
            )
            if pg_res.returncode == 0 and pg_res.stdout.strip():
                loaded_pg = json.loads(pg_res.stdout.strip().splitlines()[-1])
                if isinstance(loaded_pg, dict):
                    path_guard_meta = loaded_pg
        except TimeoutError:
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            sys.stderr.write(f"[WARN] PATH shadow check skipped ({type(exc).__name__}: {exc})\n")

        rc = 1 if host_error else 0
        cache_override = os.environ.get("MINDIE_CACHE_HOME", "").strip() if opts["data_home"] is None else ""
        cache_home = Path(cache_override).expanduser() if cache_override else data_home / "cache"
        receipt_path = cache_home / "install-receipt.json"
        receipt_data = {
            "schema": "mindie-install-receipt/1",
            "outcome": "failed" if host_error else "succeeded",
            "dry_run": False,
            "exit_code": rc,
            "error_code": "HOST_REGISTRATION_FAILED" if host_error else None,
            "message": _sanitize_text_urls(host_error) if host_error else f"Runtime ready in slot {slot_id}.",
            "slot_id": slot_id,
            "previous_slot_id": previous_slot_id,
            "version": target_version,
            "channel_revision": channel_rev,
            "privacy_initialized": privacy_init,
            "shim_path": str(shim_path),
            "cli_wrapper_path": str(wrapper_path),
            "cli_alias_path": str(alias_wrapper_path),
            "exposed_symlinks": exposed_symlinks,
            "shell_rc_updated": path_guard_meta.get("shell_rc_updated", []),
            "path_shadows": path_guard_meta.get("path_shadows", []),
            "shadow_cleanup": path_guard_meta.get("shadow_cleanup"),
            "host_receipts": host_receipts,
            "receipt_path": str(receipt_path),
            "receipt_unconfirmed": False,
            "receipt_warning": None,
        }
        try:
            _atomic_write_bytes(receipt_path, (json.dumps(receipt_data, indent=2) + "\n").encode("utf-8"))
        except OSError as exc:
            receipt_data["receipt_path"] = None
            receipt_data["receipt_unconfirmed"] = True
            receipt_data["receipt_warning"] = f"Local install receipt write failed ({receipt_path}): {exc}"

        receipt_data["plan"] = plan
        return rc, receipt_data
    finally:
        try:
            if unpublished_slot is not None:
                shutil.rmtree(to_win_extended_path(unpublished_slot))
        finally:
            _release_standalone_lock(update_lock_fd)


def _write_install_error(exc: _InstallCliError, *, as_json: bool) -> int:
    message = _sanitize_text_urls(str(exc))
    remediation = _sanitize_text_urls(exc.remediation)
    if as_json:
        payload = {
            "outcome": "failed", "error_code": exc.error_code, "message": message, "exit_code": exc.exit_code,
        }
        if remediation:
            payload["remediation"] = remediation
        if exc.winerror is not None:
            payload["winerror"] = exc.winerror
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stderr.write(f"install.py [{exc.error_code}]: {message}\n")
        if remediation:
            sys.stderr.write(remediation + "\n")
    return exc.exit_code


def main(argv: list[str] | None = None) -> int:
    import contextlib

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            with contextlib.suppress(OSError, ValueError):
                reconf(encoding="utf-8", errors="replace")
    started = time.perf_counter()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        opts = _parse_cli_args(raw_argv)
    except _InstallCliError as exc:
        return _write_install_error(exc, as_json="--json" in raw_argv)

    if opts["help"]:
        sys.stdout.write(
            "usage: install.py [--host all|auto|ID[,ID...]]... [--upgrade] [--dry-run|--dry] [--check-env] "
            "[--airgap] [--bundle-dir DIR] [--wheelhouse DIR] [--corpora FILE] [--ca-bundle PEM] [--index-url URL] "
            "[--insecure] [--no-uv] [--skip-corpora] [--no-shell-rc] [--clean-shadow] [--channel-url URL] [--privacy TIER] [--surface all|remote|kb|workflow] "
            "[--data-home DIR] [--config-home DIR] [--json] [--non-interactive]\n"
            f"Host IDs are {', '.join(ALL_HOST_IDS)}.\n"
        )
        return 0

    try:
        if opts["check_env"]:
            probe = _run_check_env(opts, started)
            if opts["json"]:
                sys.stdout.write(json.dumps(probe, ensure_ascii=False, indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"MindIE-Agent env check ({probe['platform']}, {probe['elapsed_ms']:.1f}ms, zero writes)\n"
                    f"  data_home: {probe['data_home']}\n"
                    f"  signed_python: {probe['signed_python']}\n"
                    f"  ca_bundle: {probe['ca_bundle_resolved']}\n"
                )
            return 0

        if opts["dry_run"]:
            plan = _build_dry_run_plan(opts, started)
            if opts["json"]:
                receipt = {
                    "schema": "mindie-install-receipt/1",
                    "outcome": "succeeded",
                    "dry_run": True,
                    "exit_code": 0,
                    "error_code": None,
                    "message": "Dry-run plan computed with zero disk writes.",
                    "privacy_initialized": False,
                    "receipt_path": None,
                    "receipt_unconfirmed": False,
                    "receipt_warning": None,
                    "runtime": None,
                    "host_receipts": [],
                    "plan": plan,
                }
                sys.stdout.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"MindIE-Agent install dry-run ({plan['platform']}, {plan['elapsed_ms']:.1f}ms, 0 disk writes)\n"
                    f"  data_home: {plan['data_home']}\n"
                    f"  shim_path: {plan['shim_path']}\n"
                    f"  hosts: {', '.join(plan['selected_hosts']) or '(none detected)'}\n"
                    f"  actions: {len(plan['actions'])}\n"
                )
            return 0

        # Always execute the standalone slot builder directly so an older mindie_agent
        # checkout in CWD or ambient site-packages can never hijack an upgrade.
        import subprocess

        try:
            rc, payload = _run_standalone_install(opts, started)
        except subprocess.SubprocessError as exc:
            return _write_install_error(
                _InstallCliError(
                    str(exc), exit_code=1, error_code=type(exc).__name__, winerror=getattr(exc, "winerror", None),
                ),
                as_json=opts["json"],
            )
    except _InstallCliError as exc:
        return _write_install_error(exc, as_json=opts["json"])
    except TimeoutError as exc:
        return _write_install_error(
            _InstallCliError(str(exc), exit_code=1, error_code="TimeoutError"), as_json=opts["json"],
        )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        return _write_install_error(
            _InstallCliError(
                str(exc), exit_code=1, error_code=type(exc).__name__, winerror=getattr(exc, "winerror", None),
            ),
            as_json=opts["json"],
        )

    if opts["json"]:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        if rc:
            sys.stderr.write(f"install.py [{payload['error_code']}]: {payload['message']}\n")
            if payload.get("receipt_path"):
                sys.stderr.write(f"  receipt: {payload['receipt_path']}\n")
        if warning := payload.get("receipt_warning"):
            sys.stderr.write(f"  warning: {warning}\n")
        plat = _current_platform()
        plan_obj = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
        data_home = _resolve_data_home(opts["data_home"])
        bin_dir = data_home / "bin"
        shim_disp = payload.get("shim_path") or plan_obj.get("shim_path") or str(data_home / "current" / "mindie_shim.py")
        cli_alias = payload.get("cli_alias_path") or str(bin_dir / ("mindie.cmd" if plat == "win32" else "mindie"))
        exposed = payload.get("exposed_symlinks") or []
        raw_path_entries = [os.path.normcase(os.path.normpath(p)) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        path_set = set(raw_path_entries)
        bin_on_path = os.path.normcase(os.path.normpath(str(bin_dir))) in path_set
        user_bin_on_path = bool(exposed) and os.path.normcase(os.path.normpath(str(Path.home() / ".local" / "bin"))) in path_set
        hosts_list = [
            str(r.get("host_id"))
            for r in (payload.get("host_receipts") or [])
            if isinstance(r, dict) and r.get("host_id")
        ] or list(plan_obj.get("selected_hosts") or [])
        lines = [
            f"MindIE-Agent install: {payload.get('outcome', 'ok')}",
            f"  shim: {shim_disp}",
            f"  cli:  {cli_alias}",
            f"  hosts: {', '.join(hosts_list) if hosts_list else '(none detected)'}",
        ]
        lines.extend(
            f"  {receipt['message']}"
            for receipt in payload.get("host_receipts", [])
            if receipt.get("skipped") is True
        )
        if exposed:
            lines.append(f"  symlinks: {', '.join(str(p) for p in exposed)}")
        rc_updated = payload.get("shell_rc_updated") or []
        if rc_updated:
            lines.append(f"  shell_rc: {', '.join(str(p) for p in rc_updated)}")
        shadows = payload.get("path_shadows") or []
        if shadows:
            sys.stderr.write(
                "[WARN] CLI_PATH_SHADOWED: another `mindie`/`mindie-agent` precedes the managed CLI in PATH:\n"
            )
            for entry in shadows:
                sys.stderr.write(
                    f"  - {entry.get('command')} ({entry.get('source')}): "
                    f"{entry.get('shadow_path')} -> {entry.get('resolved_path')} [{entry.get('kind')}]\n"
                    f"    fix: {entry.get('remediation')}\n"
                )
        if not (bin_on_path or user_bin_on_path or rc_updated):
            if plat == "win32":
                lines.append(f'  PATH: $env:PATH = "{bin_dir};$env:PATH"')
            else:
                add_dir = str(Path.home() / ".local" / "bin") if exposed else str(bin_dir)
                lines.append(f'  PATH: export PATH="{add_dir}:$PATH"')
        next_cmd = "mindie doctor" if (bin_on_path or user_bin_on_path) else f"{cli_alias} doctor"
        lines.append(f"  next: {next_cmd}")
        sys.stdout.write("\n".join(lines) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
