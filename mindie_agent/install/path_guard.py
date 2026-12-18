# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI PATH shadow detection, idempotent shell-RC wiring, and safe shadow cleanup.

[Role] Prevents stale editable/wheel installs in pyenv, conda, venv, or ambient PATH
entries from silently shadowing the managed `<data_home>/bin/{mindie,mindie-agent}` CLI.
[Invariants]
- `detect_cli_path_shadows()` is strictly read-only (0 disk writes, safe for `doctor` and `--dry-run`).
- `ensure_managed_bin_in_shell_rc()` only touches POSIX shell RC files when `data_home`
  lives under the target `home_dir` (never mutating a user's real `~/.zshrc` during
  isolated `--data-home /tmp/...` runs) and appends an idempotent fenced block at the
  end of each RC file so managed CLI wrappers run after `pyenv init` / `conda init`
  without affecting `python` or `pip`.
- `clean_shadowed_cli_installs()` only runs `pip uninstall -y mindie-agent` against
  resolved shadowing Python interpreters outside `data_home` (never deleting git checkouts).
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Subprocesses run via `core.process.run_owned` with bounded `Deadline`.
[Side-Effect Policy] Zero side effects on import or read-only audit.
"""

from __future__ import annotations

import os
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import PlatformKind, current_platform
from mindie_agent.core.process import ProcessSpec, run_owned

__all__ = (
    "SHELL_RC_END_MARKER",
    "SHELL_RC_START_MARKER",
    "CliPathAudit",
    "ShadowCleanResult",
    "ShadowedCliEntry",
    "ShellRcUpdate",
    "clean_shadowed_cli_installs",
    "detect_cli_path_shadows",
    "ensure_managed_bin_in_shell_rc",
    "remove_managed_bin_from_shell_rc",
)

SHELL_RC_START_MARKER: str = "# >>> mindie-agent managed cli >>>"
SHELL_RC_END_MARKER: str = "# <<< mindie-agent managed cli <<<"
_CLI_COMMANDS: tuple[Literal["mindie", "mindie-agent"], ...] = ("mindie", "mindie-agent")
_LOGIN_SHELL_NAMES: frozenset[str] = frozenset({"zsh", "bash"})


@dataclass(frozen=True, slots=True)
class ShadowedCliEntry:
    """One non-managed `mindie` / `mindie-agent` executable preceding the managed bin in PATH."""

    command: Literal["mindie", "mindie-agent"]
    shadow_path: Path
    resolved_path: Path
    managed_path: Path
    source: Literal["current_path", "login_shell_path"]
    kind: Literal["pyenv_shim", "conda", "pip_env", "homebrew", "other"]
    python_executable: Path | None
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "shadow_path": str(self.shadow_path),
            "resolved_path": str(self.resolved_path),
            "managed_path": str(self.managed_path),
            "source": self.source,
            "kind": self.kind,
            "python_executable": str(self.python_executable) if self.python_executable is not None else None,
            "remediation": self.remediation,
        }


@dataclass(frozen=True, slots=True)
class CliPathAudit:
    """Read-only result of scanning current and login-shell PATH for shadowed CLI binaries."""

    managed_bin_dir: Path
    shadows: tuple[ShadowedCliEntry, ...]
    managed_on_current_path: bool
    managed_on_login_path: bool | None
    checked_login_shell: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "managed_bin_dir": str(self.managed_bin_dir),
            "shadows": [item.to_dict() for item in self.shadows],
            "managed_on_current_path": self.managed_on_current_path,
            "managed_on_login_path": self.managed_on_login_path,
            "checked_login_shell": self.checked_login_shell,
        }


@dataclass(frozen=True, slots=True)
class ShellRcUpdate:
    """Result of wiring the dedicated managed CLI bin dir into POSIX shell RC files."""

    updated_files: tuple[Path, ...]
    skipped_reason: str | None = None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "updated_files": [str(p) for p in self.updated_files],
            "skipped_reason": self.skipped_reason,
            "errors": list(self.errors),
        }


@dataclass(frozen=True, slots=True)
class ShadowCleanResult:
    """Result of explicitly uninstalling shadowed pip/editable `mindie-agent` installs."""

    cleaned_entries: tuple[str, ...]
    rehashed_pyenv: bool
    skipped_entries: tuple[str, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cleaned_entries": list(self.cleaned_entries),
            "rehashed_pyenv": self.rehashed_pyenv,
            "skipped_entries": list(self.skipped_entries),
            "errors": list(self.errors),
        }


def _norm_path(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _is_under_dir(candidate: Path, parent: Path) -> bool:
    try:
        return candidate.resolve().is_relative_to(parent.resolve())
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("path_guard_resolve_failed", f"{candidate}: {type(exc).__name__}")
        return False


def _is_executable_file(path: Path, plat: PlatformKind) -> bool:
    try:
        if not path.is_file():
            return False
        if plat is PlatformKind.WIN32:
            return True
        return os.access(path, os.X_OK)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("path_guard_stat_failed", f"{path}: {type(exc).__name__}")
        return False


def _candidate_names(command: str, plat: PlatformKind) -> tuple[str, ...]:
    if plat is PlatformKind.WIN32:
        return (f"{command}.cmd", f"{command}.exe", f"{command}.bat", command)
    return (command,)


def _extract_shebang_python(script_path: Path) -> Path | None:
    try:
        with script_path.open("rb") as fh:
            first_line = fh.readline(512)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("path_guard_shebang_read_failed", f"{script_path}: {type(exc).__name__}")
        return None
    if not first_line.startswith(b"#!"):
        return None
    text = first_line[2:].decode("utf-8", errors="ignore").strip()
    if not text:
        return None
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        record_degraded("path_guard_shebang_parse_failed", f"{script_path}: {exc}")
        return None
    if not tokens:
        return None
    if Path(tokens[0]).name == "env" and len(tokens) >= 2:
        cand = tokens[1]
        if "python" not in Path(cand).name.lower():
            return None
        found = shutil.which(cand)
        return Path(found).resolve() if found else None
    if "python" in Path(tokens[0]).name.lower():
        py = Path(tokens[0])
        return py if py.is_file() else None
    return None


def _resolve_pyenv_shim_target(command: str, *, timeout_s: float = 1.0) -> tuple[Path | None, Path | None]:
    pyenv_bin = shutil.which("pyenv")
    if not pyenv_bin:
        return None, None
    res = run_owned(
        ProcessSpec(
            argv=(pyenv_bin, "which", command),
            deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0.2),
            max_capture_bytes=4096,
        )
    )
    if res.outcome is not OutcomeState.SUCCEEDED:
        return None, None
    target_str = res.stdout.decode("utf-8", errors="replace").strip().splitlines()
    if not target_str:
        return None, None
    target = Path(target_str[0].strip())
    if not target.is_file():
        return None, None
    return target, _extract_shebang_python(target)


def _classify_shadow(
    command: Literal["mindie", "mindie-agent"],
    candidate: Path,
    managed_path: Path,
) -> tuple[
    Path,
    Literal["pyenv_shim", "conda", "pip_env", "homebrew", "other"],
    Path | None,
    str,
]:
    try:
        resolved = candidate.resolve()
    except TimeoutError:
        raise
    except OSError:
        resolved = candidate

    parts_lower = [p.lower() for p in candidate.parts]
    resolved_lower = [p.lower() for p in resolved.parts]
    python_exec: Path | None = None
    kind: Literal["pyenv_shim", "conda", "pip_env", "homebrew", "other"] = "other"

    if ".pyenv" in parts_lower and "shims" in parts_lower:
        kind = "pyenv_shim"
        real_target, py_exec = _resolve_pyenv_shim_target(command)
        if real_target is not None:
            resolved = real_target
        python_exec = py_exec
    else:
        python_exec = _extract_shebang_python(resolved)
        if any(tok in parts_lower or tok in resolved_lower for tok in ("conda", "miniconda", "miniconda3", "anaconda", "anaconda3", "mambaforge", "miniforge3")):
            kind = "conda"
        elif "/opt/homebrew/" in str(resolved) or "/usr/local/cellar/" in str(resolved).lower():
            kind = "homebrew"
        elif python_exec is not None:
            kind = "pip_env"

    if kind == "pyenv_shim" and python_exec is not None:
        remediation = (
            f"Run `{shlex.quote(str(python_exec))} -m pip uninstall -y mindie-agent && pyenv rehash`, "
            f"or re-run install with `--clean-shadow` so {managed_path.parent} takes precedence."
        )
    elif python_exec is not None:
        remediation = (
            f"Run `{shlex.quote(str(python_exec))} -m pip uninstall -y mindie-agent`, "
            f"or ensure `{managed_path.parent}` appears ahead of `{candidate.parent}` in PATH."
        )
    else:
        remediation = f"Remove or reorder `{candidate}` so `{managed_path.parent}` appears earlier in PATH."
    return resolved, kind, python_exec, remediation


def _probe_login_shell_path(
    plat: PlatformKind,
    *,
    timeout_s: float = 1.5,
) -> tuple[str | None, str | None]:
    if plat is PlatformKind.WIN32:
        return None, None
    shell_path = os.environ.get("SHELL", "").strip()
    if not shell_path:
        return None, None
    shell_name = Path(shell_path).name
    if shell_name not in _LOGIN_SHELL_NAMES or not Path(shell_path).is_file():
        return None, None
    marker = "__MINDIE_PATH__="
    res = run_owned(
        ProcessSpec(
            argv=(shell_path, "-lic", f'printf "{marker}%s\\n" "$PATH"'),
            deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0.2),
            max_capture_bytes=16384,
        )
    )
    if res.outcome is not OutcomeState.SUCCEEDED:
        return shell_name, None
    for line in reversed(res.stdout.decode("utf-8", errors="replace").splitlines()):
        if marker in line:
            extracted = line.split(marker, 1)[1].strip()
            if extracted:
                return shell_name, extracted
    return shell_name, None


def _scan_path_entries(
    raw_path: str,
    *,
    source: Literal["current_path", "login_shell_path"],
    managed_bin_dir: Path,
    plat: PlatformKind,
) -> tuple[list[ShadowedCliEntry], bool]:
    dirs = [Path(p).expanduser() for p in raw_path.split(os.pathsep) if p.strip()]
    managed_bin_norm = _norm_path(managed_bin_dir)
    managed_present = False
    for d in dirs:
        if _norm_path(d) == managed_bin_norm:
            managed_present = True
            break
        # Also recognize ~/.local/bin symlink pointing directly at managed_bin_dir.
        for cmd in _CLI_COMMANDS:
            for cname in _candidate_names(cmd, plat):
                cand = d / cname
                if cand.is_symlink() and _is_under_dir(cand, managed_bin_dir):
                    managed_present = True
                    break
            if managed_present:
                break
        if managed_present:
            break

    shadows: list[ShadowedCliEntry] = []
    for cmd in _CLI_COMMANDS:
        managed_path = managed_bin_dir / (f"{cmd}.cmd" if plat is PlatformKind.WIN32 else cmd)
        for d in dirs:
            if _norm_path(d) == managed_bin_norm:
                break
            found_managed = False
            found_shadow: Path | None = None
            for cname in _candidate_names(cmd, plat):
                cand = d / cname
                if not _is_executable_file(cand, plat):
                    continue
                if _is_under_dir(cand, managed_bin_dir):
                    found_managed = True
                    break
                found_shadow = cand
                break
            if found_managed:
                break
            if found_shadow is not None:
                resolved, kind, py_exec, remediation = _classify_shadow(cmd, found_shadow, managed_path)
                shadows.append(
                    ShadowedCliEntry(
                        command=cmd,
                        shadow_path=found_shadow,
                        resolved_path=resolved,
                        managed_path=managed_path,
                        source=source,
                        kind=kind,
                        python_executable=py_exec,
                        remediation=remediation,
                    )
                )
                break
    return shadows, managed_present


def detect_cli_path_shadows(
    data_home: Path,
    *,
    platform_kind: PlatformKind | None = None,
    current_path: str | None = None,
    probe_login_shell: bool = True,
    login_shell_timeout_s: float = 1.5,
) -> CliPathAudit:
    """Read-only scan of current and login-shell PATH for shadowed `mindie` / `mindie-agent` binaries."""
    plat = current_platform() if platform_kind is None else platform_kind
    managed_bin_dir = (Path(data_home).expanduser().resolve()) / "bin"
    raw_cur = os.environ.get("PATH", "") if current_path is None else current_path

    cur_shadows, cur_present = _scan_path_entries(
        raw_cur,
        source="current_path",
        managed_bin_dir=managed_bin_dir,
        plat=plat,
    )
    seen: set[tuple[str, str]] = {(s.command, _norm_path(s.shadow_path)) for s in cur_shadows}
    all_shadows = list(cur_shadows)

    checked_shell: str | None = None
    login_present: bool | None = None
    if probe_login_shell and plat is not PlatformKind.WIN32:
        checked_shell, login_raw = _probe_login_shell_path(plat, timeout_s=login_shell_timeout_s)
        if login_raw is not None:
            login_shadows, login_present = _scan_path_entries(
                login_raw,
                source="login_shell_path",
                managed_bin_dir=managed_bin_dir,
                plat=plat,
            )
            for item in login_shadows:
                key = (item.command, _norm_path(item.shadow_path))
                if key not in seen:
                    seen.add(key)
                    all_shadows.append(item)

    return CliPathAudit(
        managed_bin_dir=managed_bin_dir,
        shadows=tuple(all_shadows),
        managed_on_current_path=cur_present,
        managed_on_login_path=login_present,
        checked_login_shell=checked_shell,
    )


def _target_shell_rc_files(home_dir: Path) -> tuple[Path, ...]:
    shell_name = Path(os.environ.get("SHELL", "")).name
    candidates: list[Path] = []
    preferred: tuple[Path, ...]
    if shell_name == "zsh":
        preferred = (home_dir / ".zshrc", home_dir / ".zprofile")
        fallback = home_dir / ".zshrc"
    elif shell_name == "bash":
        preferred = (home_dir / ".bashrc", home_dir / ".bash_profile")
        fallback = home_dir / ".bashrc"
    else:
        preferred = (home_dir / ".zshrc", home_dir / ".bashrc", home_dir / ".profile")
        fallback = home_dir / ".profile"

    for path in preferred:
        if path.is_file():
            candidates.append(path)
    if not candidates:
        candidates.append(fallback)
    return tuple(candidates)


def _render_shell_rc_block(managed_bin_dir: Path, home_dir: Path) -> str:
    try:
        rel = managed_bin_dir.resolve().relative_to(home_dir.resolve())
        export_val = f'"$HOME/{rel.as_posix()}:$PATH"'
    except ValueError:
        export_val = f'{shlex.quote(str(managed_bin_dir.resolve()))}:"$PATH"'
    return (
        f"{SHELL_RC_START_MARKER}\n"
        f"export PATH={export_val}\n"
        f"{SHELL_RC_END_MARKER}\n"
    )


def _strip_shell_rc_block(content: str) -> tuple[str, bool]:
    lines = content.splitlines(keepends=True)
    out: list[str] = []
    in_block = False
    removed = False
    for line in lines:
        stripped = line.strip()
        if stripped == SHELL_RC_START_MARKER:
            in_block = True
            removed = True
            continue
        if in_block:
            if stripped == SHELL_RC_END_MARKER:
                in_block = False
            continue
        out.append(line)
    return "".join(out), removed


def ensure_managed_bin_in_shell_rc(
    data_home: Path,
    *,
    platform_kind: PlatformKind | None = None,
    home_dir: Path | None = None,
    dry_run: bool = False,
) -> ShellRcUpdate:
    """Append an idempotent managed-bin PATH block at the end of POSIX shell RC files."""
    plat = current_platform() if platform_kind is None else platform_kind
    if plat is PlatformKind.WIN32:
        return ShellRcUpdate(updated_files=(), skipped_reason="win32")

    resolved_home = (Path.home() if home_dir is None else Path(home_dir)).expanduser().resolve()
    resolved_data = Path(data_home).expanduser().resolve()
    if not _is_under_dir(resolved_data, resolved_home):
        return ShellRcUpdate(updated_files=(), skipped_reason="data_home_outside_home")

    managed_bin_dir = resolved_data / "bin"
    block = _render_shell_rc_block(managed_bin_dir, resolved_home)
    updated: list[Path] = []
    errors: list[str] = []

    for rc_path in _target_shell_rc_files(resolved_home):
        try:
            existing = rc_path.read_text(encoding="utf-8") if rc_path.is_file() else ""
            cleaned, _ = _strip_shell_rc_block(existing)
            sep = "" if (not cleaned or cleaned.endswith("\n")) else "\n"
            new_content = cleaned + sep + block
            if new_content == existing:
                continue
            if not dry_run:
                atomic_write_text(rc_path, new_content)
            updated.append(rc_path)
        except TimeoutError:
            raise
        except OSError as exc:
            errors.append(f"{rc_path}: {exc.strerror or str(exc)}")
    return ShellRcUpdate(updated_files=tuple(updated), skipped_reason=None, errors=tuple(errors))


def remove_managed_bin_from_shell_rc(
    data_home: Path,
    *,
    platform_kind: PlatformKind | None = None,
    home_dir: Path | None = None,
    dry_run: bool = False,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Strip the fenced `# >>> mindie-agent managed cli >>>` block on full uninstall."""
    plat = current_platform() if platform_kind is None else platform_kind
    if plat is PlatformKind.WIN32:
        return (), ()
    resolved_home = (Path.home() if home_dir is None else Path(home_dir)).expanduser().resolve()
    resolved_data = Path(data_home).expanduser().resolve()
    if not _is_under_dir(resolved_data, resolved_home):
        return (), ()

    updated: list[Path] = []
    errors: list[str] = []
    for name in (".zshrc", ".zprofile", ".bashrc", ".bash_profile", ".profile"):
        rc_path = resolved_home / name
        if not rc_path.is_file():
            continue
        try:
            existing = rc_path.read_text(encoding="utf-8")
            cleaned, removed = _strip_shell_rc_block(existing)
            if not removed:
                continue
            if not dry_run:
                atomic_write_text(rc_path, cleaned)
            updated.append(rc_path)
        except TimeoutError:
            raise
        except OSError as exc:
            errors.append(f"{rc_path}: {exc.strerror or str(exc)}")
    return tuple(updated), tuple(errors)


def clean_shadowed_cli_installs(
    audit: CliPathAudit,
    *,
    dry_run: bool = False,
) -> ShadowCleanResult:
    """Safely uninstall shadowed pip/editable `mindie-agent` distributions outside `data_home`."""
    managed_root = audit.managed_bin_dir.parent.resolve()
    cleaned: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    seen_pythons: set[str] = set()
    need_pyenv_rehash = False

    for item in audit.shadows:
        if item.python_executable is None:
            skipped.append(f"{item.shadow_path} (no owning Python interpreter resolved)")
            continue
        py_path = item.python_executable
        if _is_under_dir(py_path, managed_root):
            skipped.append(f"{py_path} (inside managed data_home)")
            continue
        py_key = _norm_path(py_path)
        if py_key in seen_pythons:
            continue
        seen_pythons.add(py_key)

        show_res = run_owned(
            ProcessSpec(
                argv=(str(py_path), "-m", "pip", "show", "mindie-agent"),
                deadline=Deadline.from_timeout(10.0, cleanup_grace_s=1.0),
                max_capture_bytes=8192,
            )
        )
        if show_res.outcome is not OutcomeState.SUCCEEDED:
            skipped.append(f"{item.shadow_path} (mindie-agent not pip-managed in {py_path})")
            continue
        if dry_run:
            cleaned.append(f"{py_path} ({item.shadow_path})")
            if item.kind == "pyenv_shim":
                need_pyenv_rehash = True
            continue
        uninst = run_owned(
            ProcessSpec(
                argv=(str(py_path), "-m", "pip", "uninstall", "-y", "mindie-agent"),
                deadline=Deadline.from_timeout(30.0, cleanup_grace_s=2.0),
                max_capture_bytes=16384,
            )
        )
        if uninst.outcome is OutcomeState.SUCCEEDED:
            cleaned.append(f"{py_path} ({item.shadow_path})")
            if item.kind == "pyenv_shim":
                need_pyenv_rehash = True
        else:
            detail = (
                uninst.stderr.decode("utf-8", errors="replace").strip()
                or uninst.stdout.decode("utf-8", errors="replace").strip()
            )[:200]
            errors.append(f"{py_path}: pip uninstall failed ({detail})")

    rehashed = False
    if need_pyenv_rehash and not dry_run:
        pyenv_bin = shutil.which("pyenv")
        if pyenv_bin:
            rh = run_owned(
                ProcessSpec(
                    argv=(pyenv_bin, "rehash"),
                    deadline=Deadline.from_timeout(5.0, cleanup_grace_s=0.5),
                    max_capture_bytes=4096,
                )
            )
            rehashed = rh.outcome is OutcomeState.SUCCEEDED
            if not rehashed:
                errors.append("pyenv rehash failed")

    return ShadowCleanResult(
        cleaned_entries=tuple(cleaned),
        rehashed_pyenv=rehashed,
        skipped_entries=tuple(skipped),
        errors=tuple(errors),
    )
