# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Non-generational stable entry shim (<50L) and CLI wrapper generator/verifier.

[Role] Renders, writes, and read-only verifies `<MINDIE_DATA_HOME>/current/mindie_shim.py`
and `<MINDIE_DATA_HOME>/bin/mindie-agent[.cmd]` so all 8 host integrations target a single
non-generational path across upgrades.
[Invariants]
- Generated `mindie_shim.py` is strictly <50 lines, pure stdlib, and emits 0 stdout bytes.
- POSIX shim inherits `.inuse` shared flock across `os.execv`; Windows 11 SAC shim uses signed
  `python.exe -B -X utf8` + `LockFileEx` shared read lock + `CREATE_NO_WINDOW` (never `os.execv`
  or unsigned `.exe` wrappers).
- Broken active slot falls back to `previous` with single-line `mindie-startup-error/1` JSON on
  stderr; double failure exits 10.
- `verify_shim_readonly()` performs zero disk writes and never creates directories.
[Timeouts & Locks] Pure filesystem reads/atomic writes; shim startup never waits on `update.lock`.
[Side-Effect Policy] Zero side effects on import; only `write_shim_and_wrapper()` writes disk.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_bytes, atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import DrvFSUnsupportedError, PreconditionError
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_pe_binary,
    is_windowsapps_stub,
    is_wsl_drvfs,
    resolve_data_home,
    which_native,
)
from mindie_agent.core.result import StartupErrorEnvelope

__all__ = (
    "LAUNCHER_HOMES_REL_PATH",
    "MAX_SHIM_LINES",
    "POSIX_ALIAS_REL_PATH",
    "POSIX_BIN_REL_PATH",
    "SHIM_REL_PATH",
    "VALID_SURFACE_TOKENS",
    "WIN_ALIAS_CMD_REL_PATH",
    "WIN_CMD_REL_PATH",
    "ShimInstallResult",
    "ShimVerification",
    "build_host_mcp_command",
    "cli_alias_wrapper_path_for",
    "cli_wrapper_path_for",
    "expose_posix_user_bin_symlinks",
    "format_startup_error",
    "normalize_surface_spec",
    "remove_posix_user_bin_symlinks",
    "render_cli_wrapper",
    "render_shim_source",
    "resolve_signed_python",
    "shim_path_for",
    "verify_shim_readonly",
    "write_shim_and_wrapper",
)

MAX_SHIM_LINES: int = 50
SHIM_REL_PATH: Path = Path("current") / "mindie_shim.py"
LAUNCHER_HOMES_REL_PATH: Path = Path("current") / "launcher.json"
POSIX_BIN_REL_PATH: Path = Path("bin") / "mindie-agent"
POSIX_ALIAS_REL_PATH: Path = Path("bin") / "mindie"
WIN_CMD_REL_PATH: Path = Path("bin") / "mindie-agent.cmd"
WIN_ALIAS_CMD_REL_PATH: Path = Path("bin") / "mindie.cmd"
VALID_SURFACE_TOKENS: frozenset[str] = frozenset({"all", "remote", "kb", "workflow"})
WIN_LAUNCHER_JSON_NAME: str = "mindie-agent.launcher.json"
WIN_LAUNCHER_PS1_NAME: str = "mindie-agent.launcher.ps1"
_WIN_LAUNCHER_PS1_BODY: str = (
    "$cfg = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'mindie-agent.launcher.json')"
    " -Encoding UTF8 -Raw -ErrorAction Stop | ConvertFrom-Json\n"
    "$shim = Join-Path $PSScriptRoot $cfg.shim\n"
    "& $cfg.python -B -X utf8 $shim @args\n"
    "if ($null -eq $LASTEXITCODE) { exit 1 }\n"
    "exit $LASTEXITCODE\n"
)

# Strictly 49 lines (<50L), pure stdlib, zero stdout noise, launcher.json custom-home persistence,
# .ready self-heal fallback, POSIX flock+execv, Windows Win64 LockFileEx + fileno()-guarded stdio + CREATE_NO_WINDOW.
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


@dataclass(frozen=True, slots=True)
class ShimVerification:
    """Read-only verification summary for `<MINDIE_DATA_HOME>/current/mindie_shim.py`."""

    ok: bool
    shim_path: Path
    exists: bool
    line_count: int
    matches_template: bool
    executable: bool
    wrapper_path: Path
    wrapper_exists: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ShimInstallResult:
    """Immutable receipt for writing the stable entry shim and CLI wrapper."""

    shim_path: Path
    cli_wrapper_path: Path
    line_count: int
    signed_python: Path
    cli_alias_path: Path | None = None


def shim_path_for(data_home: Path | None = None) -> Path:
    """Return the stable non-generational shim path without creating directories."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    return base / SHIM_REL_PATH


def cli_wrapper_path_for(
    data_home: Path | None = None,
    *,
    platform_kind: PlatformKind | None = None,
) -> Path:
    """Return the PATH-stable CLI wrapper path (`bin/mindie-agent[.cmd]`) without creating dirs."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    plat = current_platform() if platform_kind is None else platform_kind
    rel = WIN_CMD_REL_PATH if plat is PlatformKind.WIN32 else POSIX_BIN_REL_PATH
    return base / rel


def cli_alias_wrapper_path_for(
    data_home: Path | None = None,
    *,
    platform_kind: PlatformKind | None = None,
) -> Path:
    """Return the short PATH-stable CLI alias path (`bin/mindie[.cmd]`) without creating dirs."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    plat = current_platform() if platform_kind is None else platform_kind
    rel = WIN_ALIAS_CMD_REL_PATH if plat is PlatformKind.WIN32 else POSIX_ALIAS_REL_PATH
    return base / rel


def normalize_surface_spec(surface: str) -> str:
    """Validate and normalize an MCP `--surface` spec (single or comma-separated additive)."""
    parts: list[str] = []
    seen: set[str] = set()
    for raw in str(surface).split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok not in VALID_SURFACE_TOKENS:
            allowed = ", ".join(sorted(VALID_SURFACE_TOKENS))
            raise PreconditionError(
                "INVALID_SURFACE",
                f"Unknown MCP surface token {tok!r}; expected one or more of: {allowed}.",
                "Pass --surface all, remote, kb, workflow, or a comma-separated combination such as all,workflow.",
            )
        if tok not in seen:
            seen.add(tok)
            parts.append(tok)
    if not parts:
        raise PreconditionError(
            "INVALID_SURFACE",
            "Empty --surface specification.",
            "Pass --surface all (default) or a valid comma-separated surface list.",
        )
    return ",".join(parts)


def _is_generational_path(path: Path | str) -> bool:
    norm = str(path).replace("\\", "/").lower()
    return "/runtimes/" in norm or "/generations/" in norm


def _is_usable_python(candidate: Path, plat: PlatformKind) -> bool:
    if _is_generational_path(candidate):
        return False
    try:
        if not candidate.is_file():
            return False
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("shim_python_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return False
    if is_windowsapps_stub(candidate):
        return False
    if plat is PlatformKind.WIN32:
        return True
    if not os.access(candidate, os.X_OK):
        return False
    return not (
        plat is PlatformKind.WSL2
        and (str(candidate).startswith("/mnt/") or is_wsl_drvfs(candidate))
        and is_pe_binary(candidate)
    )


def resolve_signed_python(
    *,
    preferred: Path | None = None,
    platform_kind: PlatformKind | None = None,
) -> Path:
    """Resolve a stable non-generational native/signed Python interpreter."""
    plat = current_platform() if platform_kind is None else platform_kind
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(cand: Path | str | None) -> None:
        if not cand:
            return
        p = Path(cand)
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    _add(preferred)
    _add(sys.executable)
    _add(getattr(sys, "_base_executable", None))
    base_prefix = getattr(sys, "base_prefix", None)
    if base_prefix:
        bp = Path(base_prefix)
        if plat is PlatformKind.WIN32:
            _add(bp / "python.exe")
        else:
            _add(bp / "bin" / "python3")
            _add(bp / "bin" / "python")

    for cand in candidates:
        if _is_usable_python(cand, plat):
            return cand

    for name in ("python.exe", "python3", "python") if plat is PlatformKind.WIN32 else ("python3", "python"):
        found = which_native(name)
        if found is not None and _is_usable_python(found, plat):
            return found

    raise PreconditionError(
        "PYTHON_UNAVAILABLE",
        "No usable native/signed Python 3.11+ interpreter found (WindowsApps stubs & generational paths excluded).",
        "Install Python 3.11+ from python.org or a native package manager and ensure it is on PATH.",
    )


def render_shim_source() -> str:
    """Return the canonical <50L LF-terminated `mindie_shim.py` source."""
    return _SHIM_TEMPLATE


def render_win_launcher_sidecars(signed_python: Path) -> dict[str, bytes]:
    """Render UTF-8 companion launcher metadata & ASCII PowerShell fallback for non-ASCII Win32 paths."""
    meta = {
        "schema": "mindie-cli-launcher/1",
        "python": str(signed_python),
        "shim": "..\\current\\mindie_shim.py",
    }
    return {
        WIN_LAUNCHER_JSON_NAME: (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        WIN_LAUNCHER_PS1_NAME: _WIN_LAUNCHER_PS1_BODY.encode("ascii"),
    }


def render_cli_wrapper(
    *,
    signed_python: Path,
    platform_kind: PlatformKind | None = None,
    shim_path: Path | None = None,
) -> bytes:
    """Render pure-ASCII Win32 `bin/mindie-agent.cmd` (CRLF) or POSIX `bin/mindie-agent`."""
    plat = current_platform() if platform_kind is None else platform_kind
    if plat is PlatformKind.WIN32:
        py_str = str(signed_python)
        # End the batch context before launching Python so uninstall can delete this wrapper.
        handoff = "(goto) 2>nul & "
        if py_str.isascii():
            py_escaped = py_str.replace("%", "%%")
            lines = (
                "@echo off",
                "setlocal",
                f'{handoff}"{py_escaped}" -B -X utf8 "%~dp0..\\current\\mindie_shim.py" %*',
            )
            return "\r\n".join(lines).encode("ascii")
        # Non-ASCII interpreter path (e.g. Chinese username on CP936 cmd.exe):
        # keep .cmd 100% pure ASCII and dispatch directly via UTF-8 sidecar launcher
        lines = (
            "@echo off",
            "setlocal",
            'set "_SYSROOT=%SystemRoot%"',
            'if "%_SYSROOT%"=="" set "_SYSROOT=C:\\Windows"',
            (
                f'{handoff}"%_SYSROOT%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"'
                " -NoProfile -NonInteractive -ExecutionPolicy Bypass"
                f' -File "%~dp0{WIN_LAUNCHER_PS1_NAME}" %*'
            ),
        )
        return "\r\n".join(lines).encode("ascii")

    installed_home = shlex.quote(str(shim_path.parent.parent)) if shim_path is not None else '"$(dirname "$0")/.."'
    shim_target = shlex.quote(str(shim_path)) if shim_path is not None else '"$installed_home/current/mindie_shim.py"'
    startup_error = shlex.quote(format_startup_error(
        "RUNTIME_MISSING",
        "No usable Python interpreter or runtime launcher is available.",
        remediation="Run `mindie update apply --repair` or reinstall MindIE-Agent.",
        platform_kind=plat,
    ).rstrip("\n"))
    # The updater serializes its pointer record with one field per line.
    # The Python launcher still parses and validates the authoritative JSON.
    script = f"""#!/bin/sh
installed_home={installed_home}
data_home=${{MINDIE_DATA_HOME:-"$installed_home"}}
launcher={shim_target}
if [ -r "$launcher" ]; then
    current=
    previous=
    pointers="$data_home/runtime/pointers.json"
    if [ -r "$pointers" ]; then
        while IFS= read -r line; do
            case "$line" in
                '  "current": "'*) current=${{line#'  "current": "'}}; current=${{current%%'"'*}} ;;
                '  "previous": "'*) previous=${{line#'  "previous": "'}}; previous=${{previous%%'"'*}} ;;
            esac
        done < "$pointers"
    fi
    broken_python=
    for slot in "$current" "$previous"; do
        case "$slot" in ''|.|..|*[!A-Za-z0-9_.+-]*) continue ;; esac
        python="$data_home/runtime/runtimes/$slot/.venv/bin/python"
        if [ -x "$python" ]; then
            if "$python" -I -S -B -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
                exec "$python" -I -S -B -X utf8 "$launcher" "$@"
            fi
            broken_python=yes
        fi
    done
    if [ -z "$broken_python" ] && python3 -I -S -B -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
        exec python3 -I -S -B -X utf8 "$launcher" "$@"
    fi
fi
printf '%s\\n' {startup_error} >&2
exit 10
"""
    return script.encode("utf-8")


def build_host_mcp_command(
    host_id: str,
    *,
    shim_path: Path,
    signed_python: Path,
    surface: str = "all",
    platform_kind: PlatformKind | None = None,
) -> tuple[str, ...]:
    """Build the non-generational MCP server command for any of the 8 hosts."""
    shim_str = str(shim_path)
    if _is_generational_path(shim_str):
        raise PreconditionError(
            "GENERATIONAL_PATH_FORBIDDEN",
            f"Host MCP command must point to current/mindie_shim.py, not generational path: {shim_path}",
            "Point all host configs to <MINDIE_DATA_HOME>/current/mindie_shim.py.",
        )

    _ = current_platform() if platform_kind is None else platform_kind
    if _is_generational_path(signed_python):
        raise PreconditionError(
            "GENERATIONAL_PATH_FORBIDDEN",
            f"Host MCP Python must be stable non-generational interpreter, got: {signed_python}",
            "Resolve a stable base Python interpreter outside runtime/runtimes/ and runtime/generations/.",
        )
    norm_surface = normalize_surface_spec(surface)
    tail: list[str] = ["mcp", "serve", "--host", host_id]
    if norm_surface != "all":
        tail.extend(["--surface", norm_surface])
    return (str(signed_python), "-B", "-X", "utf8", shim_str, *tail)


def read_launcher_homes(homes_path: Path) -> dict[str, str]:
    """Read optional launcher metadata without masking a damaged sidecar."""
    try:
        if not homes_path.exists() and not homes_path.is_symlink():
            return {}
        homes = json.loads(homes_path.read_text(encoding="utf-8-sig"))
        if (
            not isinstance(homes, dict) or homes.get("schema") != "mindie-shim-homes/1"
            or not {"data_home", "python"} <= homes.keys()
        ):
            raise ValueError("expected mindie-shim-homes/1 with data_home and python")
        paths: dict[str, str] = {}
        for field in ("data_home", "config_home", "python"):
            if field in homes:
                value = homes[field]
                if not isinstance(value, str) or not value.strip() or "\x00" in value or not Path(value).is_absolute():
                    raise ValueError(f"{field} must be an absolute path")
                paths[field] = value
        return paths
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PreconditionError(
            "CONFIG_CORRUPT",
            f"Invalid launcher metadata at {homes_path}: {exc}",
            "Restore launcher.json or explicitly supply the config home to repair it.",
        ) from exc


def expose_posix_user_bin_symlinks(
    data_home: Path,
    *,
    platform_kind: PlatformKind | None = None,
) -> tuple[Path, ...]:
    """Best-effort expose `~/.local/bin/{mindie,mindie-agent}` symlinks on POSIX when writable."""
    plat = current_platform() if platform_kind is None else platform_kind
    if plat is PlatformKind.WIN32:
        return ()
    base = Path(data_home).expanduser().resolve()
    user_bin = Path.home() / ".local" / "bin"
    try:
        user_bin.mkdir(parents=True, exist_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("user_bin_creation_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return ()
    exposed: list[Path] = []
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
                    or dest_path.name in ("mindie", "mindie-agent")
                    and dest_path.parent.name == "bin"
                    and (dest_path.parent.parent / "current" / "mindie_shim.py").exists()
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
                exposed.append(link)
            elif not link.exists():
                os.symlink(str(target), str(link))
                exposed.append(link)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("user_bin_link_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
    return tuple(exposed)


def remove_posix_user_bin_symlinks(
    data_home: Path,
    *,
    platform_kind: PlatformKind | None = None,
    dry_run: bool = False,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Remove managed user-bin symlinks and return removed paths and cleanup errors."""
    plat = current_platform() if platform_kind is None else platform_kind
    if plat is PlatformKind.WIN32:
        return (), ()
    base = Path(data_home).expanduser().resolve()
    user_bin = Path.home() / ".local" / "bin"
    removed: list[Path] = []
    errors: list[str] = []
    for name in ("mindie", "mindie-agent"):
        link = user_bin / name
        try:
            if not link.is_symlink():
                continue
            raw_dest = os.readlink(link)
            dest_path = Path(raw_dest)
            if not dest_path.is_absolute():
                dest_path = (link.parent / dest_path).resolve()
            else:
                dest_path = dest_path.resolve()
            if dest_path == (base / "bin" / name) or str(dest_path).startswith(str(base) + os.sep):
                if not dry_run:
                    link.unlink()
                removed.append(link)
        except TimeoutError:
            raise
        except OSError as exc:
            errors.append(f"{link}: {exc.strerror or str(exc)}")
    return tuple(removed), tuple(errors)


def write_shim_and_wrapper(
    *,
    data_home: Path | None = None,
    signed_python: Path | None = None,
    platform_kind: PlatformKind | None = None,
    config_home: Path | None = None,
) -> ShimInstallResult:
    """Atomically install `current/mindie_shim.py`, `current/launcher.json`, and `bin/{mindie,mindie-agent}[.cmd]`."""
    raw_base = resolve_data_home() if data_home is None else Path(data_home)
    if is_wsl_drvfs(raw_base):
        raise DrvFSUnsupportedError(raw_base, "drvfs")
    base = raw_base.expanduser().resolve()
    if is_wsl_drvfs(base):
        raise DrvFSUnsupportedError(base, "drvfs")

    plat = current_platform() if platform_kind is None else platform_kind
    python_path = resolve_signed_python(preferred=signed_python, platform_kind=plat)
    shim_source = render_shim_source()
    line_count = len(shim_source.splitlines())
    if line_count >= MAX_SHIM_LINES:
        raise PreconditionError(
            "SHIM_TOO_LONG",
            f"Generated shim has {line_count} lines; limit is < {MAX_SHIM_LINES}.",
            "Keep mindie_shim.py strictly under 50 lines.",
        )

    shim_dest = shim_path_for(base)
    wrapper_dest = cli_wrapper_path_for(base, platform_kind=plat)
    alias_dest = cli_alias_wrapper_path_for(base, platform_kind=plat)
    homes_dest = base / LAUNCHER_HOMES_REL_PATH

    persisted_cfg: str | None = None
    if config_home is not None:
        persisted_cfg = str(Path(config_home).expanduser().resolve())
    elif os.environ.get("MINDIE_CONFIG_HOME", "").strip():
        persisted_cfg = str(Path(os.environ["MINDIE_CONFIG_HOME"]).expanduser().resolve())
    else:
        persisted_cfg = read_launcher_homes(homes_dest).get("config_home")
    launcher_meta: dict[str, str] = {
        "schema": "mindie-shim-homes/1",
        "data_home": str(base.expanduser().resolve()),
        "python": str(python_path),
    }
    if persisted_cfg:
        launcher_meta["config_home"] = persisted_cfg

    atomic_write_text(shim_dest, shim_source, mode=0o755)
    atomic_write_text(homes_dest, json.dumps(launcher_meta, ensure_ascii=False, indent=2) + "\n")
    wrapper_bytes = render_cli_wrapper(
        signed_python=python_path,
        platform_kind=plat,
        shim_path=None if plat is PlatformKind.WIN32 else shim_dest.expanduser().resolve(),
    )
    wrapper_mode = None if plat is PlatformKind.WIN32 else 0o755
    atomic_write_bytes(wrapper_dest, wrapper_bytes, mode=wrapper_mode)
    atomic_write_bytes(alias_dest, wrapper_bytes, mode=wrapper_mode)
    if plat is PlatformKind.WIN32:
        _write_windows_companions(base, python_path)
    return ShimInstallResult(
        shim_path=shim_dest,
        cli_wrapper_path=wrapper_dest,
        line_count=line_count,
        signed_python=python_path,
        cli_alias_path=alias_dest,
    )


def _write_windows_companions(base: Path, python_path: Path) -> None:
    python = shlex.quote(python_path.as_posix())
    script = (
        '#!/bin/sh\n'
        'basedir=$(dirname "$0")\n'
        f'exec {python} -S -B -X utf8 "$basedir/../current/mindie_shim.py" "$@"\n'
    ).encode()
    for rel_path in (POSIX_BIN_REL_PATH, POSIX_ALIAS_REL_PATH):
        atomic_write_bytes(base / rel_path, script, mode=0o755)
    if not str(python_path).isascii():
        for fname, content in render_win_launcher_sidecars(python_path).items():
            atomic_write_bytes(base / "bin" / fname, content)


def _check_shim_ast_invariants(source: str, shim_path: Path) -> list[str]:
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=str(shim_path))
    except SyntaxError as exc:
        return [f"shim_syntax_error:{exc.msg}"]

    if "mindie-startup-error/1" not in source:
        errors.append("shim_missing_startup_error_schema")
    if "0x08000000" not in source:
        errors.append("shim_missing_win_create_no_window")

    # Verify os.execv/os.execve are strictly guarded by `if not WIN:` (never unconditional on Win).
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "execve":
                errors.append("shim_forbidden_execve")
            if node.func.attr == "execv" and "if not WIN:" not in source:
                errors.append("shim_unguarded_execv_on_windows")
    return errors


def verify_shim_readonly(
    *,
    data_home: Path | None = None,
    platform_kind: PlatformKind | None = None,
) -> ShimVerification:
    """Strictly read-only verify the stable shim and CLI wrapper (0 disk writes)."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    plat = current_platform() if platform_kind is None else platform_kind
    shim_path = shim_path_for(base)
    wrapper_path = cli_wrapper_path_for(base, platform_kind=plat)

    try:
        shim_exists = shim_path.is_file()
        wrapper_exists = wrapper_path.is_file()
    except TimeoutError:
        raise
    except OSError as exc:
        return ShimVerification(
            ok=False,
            shim_path=shim_path,
            exists=False,
            line_count=0,
            matches_template=False,
            executable=False,
            wrapper_path=wrapper_path,
            wrapper_exists=False,
            errors=(f"shim_stat_failed:{type(exc).__name__}",),
        )

    if not shim_exists:
        return ShimVerification(
            ok=False,
            shim_path=shim_path,
            exists=False,
            line_count=0,
            matches_template=False,
            executable=False,
            wrapper_path=wrapper_path,
            wrapper_exists=wrapper_exists,
            errors=("shim_missing",),
        )

    try:
        content = shim_path.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        return ShimVerification(
            ok=False,
            shim_path=shim_path,
            exists=True,
            line_count=0,
            matches_template=False,
            executable=False,
            wrapper_path=wrapper_path,
            wrapper_exists=wrapper_exists,
            errors=(f"shim_unreadable:{type(exc).__name__}",),
        )

    lines = content.splitlines()
    line_count = len(lines)
    errors: list[str] = []
    if "\r\n" in content:
        errors.append("shim_contains_crlf")
    if line_count >= MAX_SHIM_LINES:
        errors.append(f"shim_line_limit_exceeded:{line_count}>={MAX_SHIM_LINES}")
    errors.extend(_check_shim_ast_invariants(content, shim_path))
    try:
        read_launcher_homes(shim_path.parent / "launcher.json")
    except PreconditionError as exc:
        errors.append(str(exc))

    executable = True if plat is PlatformKind.WIN32 else os.access(shim_path, os.X_OK)
    if not executable:
        errors.append("shim_not_executable")

    matches_template = content == render_shim_source()
    return ShimVerification(
        ok=len(errors) == 0,
        shim_path=shim_path,
        exists=True,
        line_count=line_count,
        matches_template=matches_template,
        executable=executable,
        wrapper_path=wrapper_path,
        wrapper_exists=wrapper_exists,
        errors=tuple(errors),
    )


def format_startup_error(
    error_code: Literal[
        "RUNTIME_MISSING",
        "DRVFS_UNSUPPORTED",
        "PROBE_FAILED",
        "CONFIG_CORRUPT",
        "PERMISSION_DENIED",
    ],
    message: str,
    *,
    remediation: str,
    active_generation: str | None = None,
    platform_kind: PlatformKind | None = None,
) -> str:
    """Format a compact single-line `mindie-startup-error/1` JSON envelope."""
    plat = current_platform() if platform_kind is None else platform_kind
    return StartupErrorEnvelope(
        error_code=error_code,
        message=message,
        remediation=remediation,
        active_generation=active_generation,
        platform=plat,
    ).to_json_line()
