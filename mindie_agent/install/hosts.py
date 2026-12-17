# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""8-host HostInstaller registration drivers (`codex`, `cc`, `agy`, `dsh`, `kimi`, `wb`, `oc`, `omp`).

[Role] Implements the frozen `mindie_agent.install.api.HostInstaller` Protocol for all 8 hosts,
exposing `get_host_installers()` and `HOST_INSTALLERS` for automatic lazy discovery by
`installer.load_host_installers()` and `doctor.run_doctor_checks()`.
[Invariants]
- All 8 host detections run purely locally in <10ms total (zero network, zero subprocesses,
  zero disk writes) and filter WindowsApps 0B stubs & WSL2 MZ/PE binaries via `which_native()`.
- Every host MCP command comes from `shim.build_host_mcp_command()` targeting the stable
  non-generational entry `current/mindie_shim.py` (never `/runtimes/` or `/generations/`).
- 7 hosts strictly have `hooks_count == 0`; only `codex` configures 1 native 3s `Interrupt` hook.
- Kimi registers exclusively via `kimi web` loopback HTTP with `ProxyHandler({})` proxy bypass,
  no redirects, dynamic `mcpCount`/`hookCount` assertions, and <=3s cleanup (never edits `installed.json`).
- WorkBuddy registers a marketplace, a versioned plugin cache, and optional per-account connector state.
- OMP links via `core.process.run_owned(["omp", "plugin", "link", ...])` + JSON readback & rollback.
- All subprocess calls route exclusively through `mindie_agent.core.process`.
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Every external call honors `Deadline`; atomic writes use `core.io.atomic_write_text`.
[Side-Effect Policy] Zero side effects on import, `detect()`, `plan()`, or `verify_readonly()`.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import shutil
import socket
import stat
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from mindie_agent.core.io import atomic_write_bytes, atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_pe_binary,
    is_windowsapps_stub,
    is_wsl_drvfs,
    path_identity,
    resolve_data_home,
    to_win_extended_path,
    which_native,
)
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.task_target import TASK_TARGET_ENV
from mindie_agent.install._ssot_compiled import host_binary_names, resolve_host_config_dir
from mindie_agent.install.api import (
    ALL_HOST_IDS,
    HostDetection,
    HostHealthItem,
    HostId,
    HostInstaller,
    HostInstallPlan,
    HostInstallReceipt,
)
from mindie_agent.install.shim import (
    build_host_mcp_command,
    normalize_surface_spec,
    read_launcher_homes,
    resolve_signed_python,
    shim_path_for,
)

_ALL_SKILL_NAMES: tuple[str, ...] = ("mindie-agent", "mindie-swarm")
_LEGACY_SKILL_NAMES: tuple[str, ...] = ("mindie-optimize", "mindie-workflows")
_CODEX_MCP_KEY: str = "mindie_agent"
_CODEX_TOML_START: str = "# mindie-agent:start"
_CODEX_TOML_END: str = "# mindie-agent:end"

EXPECTED_TOOL_TIMEOUT_MS: int = 660_000
EXPECTED_TOOL_TIMEOUT_S: int = 660
MAX_LOGO_SVG_BYTES: int = 20 * 1024
_BARE_CONSOLE_NAMES: frozenset[str] = frozenset(
    {
        "python",
        "py" + "thon3",
        "python.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "cmd",
        "cmd.exe",
    }
)


def load_ssot(*args: Any, **kwargs: Any) -> Any:
    """Lazy proxy to `plugins_gen.load_ssot` keeping detect/plan import-light."""
    from mindie_agent.install.plugins_gen import load_ssot as _load_ssot

    return _load_ssot(*args, **kwargs)


def compile_host_plugin(*args: Any, **kwargs: Any) -> dict[str, str]:
    """Lazy proxy to `plugins_gen.compile_host_plugin` keeping detect/plan import-light."""
    from mindie_agent.install.plugins_gen import compile_host_plugin as _compile

    return _compile(*args, **kwargs)


def validate_mcp_command(argv: Any, *, host_id: str) -> tuple[str, list[str]]:
    """Lightweight non-generational & non-bare-console MCP command check."""
    if not argv:
        raise PreconditionError(
            "INVALID_MCP_COMMAND",
            f"Empty MCP command for host {host_id!r}",
            "Provide a non-generational stable entry shim command.",
        )
    command = str(argv[0])
    args = [str(tok) for tok in argv[1:]]
    for tok in (command, *args):
        normalized = tok.replace("\\", "/").lower()
        if "/runtimes/" in normalized or "/generations/" in normalized:
            raise PreconditionError(
                "GENERATIONAL_PATH_FORBIDDEN",
                f"Host {host_id!r} MCP command references generational path: {tok!r}",
                "Anchor all host plugins exclusively to <MINDIE_DATA_HOME>/current/mindie_shim.py.",
            )
    if command.strip().lower() in _BARE_CONSOLE_NAMES:
        raise PreconditionError(
            "BARE_CONSOLE_COMMAND_FORBIDDEN",
            f"Host {host_id!r} uses bare console command {command!r}",
            "Use the non-generational stable entry shim or absolute signed Python path.",
        )
    return command, args

__all__ = (
    "HOST_INSTALLERS",
    "AntigravityHostInstaller",
    "ClaudeCodeHostInstaller",
    "CodexHostInstaller",
    "DshHostInstaller",
    "KimiHostInstaller",
    "OmpHostInstaller",
    "OpenCodeHostInstaller",
    "WorkBuddyHostInstaller",
    "ZCodeHostInstaller",
    "get_host_installer",
    "get_host_installers",
    "register_kimi_via_loopback",
    "verify_wb_manifest_consistency",
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Forbid HTTP redirects on loopback plugin registration calls."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirects forbidden for loopback registration (target={newurl})",
            headers,
            fp,
        )


class _TransactionalWriter:
    """Atomic file writer with in-memory snapshots for clean rollback on error."""

    __slots__ = ("_backups", "_created_dirs", "_written")

    def __init__(self) -> None:
        self._backups: dict[Path, bytes | None] = {}
        self._created_dirs: set[Path] = set()
        self._written: list[Path] = []

    def snapshot(self, path: Path) -> None:
        if path in self._backups:
            return
        if not path.exists() and not path.is_symlink():
            self._backups[path] = None
            return
        self._backups[path] = path.read_bytes()

    def write_text(self, path: Path, content: str) -> None:
        self.snapshot(path)
        for parent in path.parents:
            if parent.exists():
                break
            self._created_dirs.add(parent)
        atomic_write_text(path, content)
        if path not in self._written:
            self._written.append(path)

    def write_json(self, path: Path, doc: Mapping[str, Any]) -> None:
        self.write_text(path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")

    @property
    def written_paths(self) -> tuple[Path, ...]:
        return tuple(self._written)

    def rollback(self) -> None:
        for path, prior in reversed(list(self._backups.items())):
            try:
                if prior is None:
                    path.unlink(missing_ok=True)
                else:
                    atomic_write_bytes(path, prior)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("host_install_rollback_failed", f"{path.name}: errno={exc.errno}")
        for path in sorted(self._created_dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                path.rmdir()
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("host_install_rollback_rmdir_failed", f"{path.name}: errno={exc.errno}")


def _json_object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _read_json_safe(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        try:
            path.lstat()
        except FileNotFoundError:
            return None, "missing"
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return None, "json_root_not_object"
    return raw, None


def _read_local_version(binary_path: Path | None, config_dir: Path | None) -> str | None:
    """Strictly local <0.5ms version file read (zero subprocesses, zero network)."""
    candidates: list[Path] = []
    if config_dir is not None and config_dir.is_dir():
        candidates.append(config_dir / "version.json")
        candidates.append(config_dir / "VERSION")
    if binary_path is not None:
        parent = binary_path.parent
        candidates.append(parent / "package.json")
        candidates.append(parent.parent / "package.json")

    for cand in candidates:
        try:
            if not cand.is_file():
                continue
            text = cand.read_text(encoding="utf-8-sig").strip()
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            record_degraded("host_version_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
        if not text:
            continue
        if cand.suffix == ".json":
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                record_degraded("HOST_VERSION_JSON_CORRUPT", f"{cand.name}:{exc}")
                continue
            if isinstance(obj, dict):
                ver = obj.get("version")
                if isinstance(ver, str) and ver.strip():
                    return ver.strip()
        else:
            first_line = text.splitlines()[0].strip()
            if first_line and len(first_line) <= 64:
                return first_line
    return None


def _merge_mcp_json(
    target_path: Path,
    server_name: str,
    server_entry: Mapping[str, Any],
    writer: _TransactionalWriter,
) -> None:
    existing, err = _read_json_safe(target_path)
    if existing is None:
        if err != "missing":
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                f"Cannot merge MCP config at {target_path}: {err}",
                f"Fix JSON syntax in {target_path} before reinstalling.",
            )
        doc: dict[str, Any] = {}
    else:
        doc = dict(existing)

    servers = dict(doc.get("mcpServers")) if isinstance(doc.get("mcpServers"), dict) else {}
    servers[server_name] = dict(server_entry)
    doc["mcpServers"] = servers
    writer.write_text(target_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def _unmerge_mcp_json(
    target_path: Path,
    server_names: tuple[str, ...] = ("mindie-agent", "mindie_agent"),
    *,
    dry_run: bool = False,
) -> list[Path]:
    """Remove only MindIE MCP server entries from a JSON config while preserving all user entries."""
    doc, err = _read_json_safe(target_path)
    if doc is None:
        return []
    servers = doc.get("mcpServers")
    if not isinstance(servers, dict):
        return []
    removed = False
    new_servers = dict(servers)
    for name in server_names:
        if name in new_servers:
            new_servers.pop(name, None)
            removed = True
    if not removed:
        return []
    if not dry_run:
        new_doc = dict(doc)
        new_doc["mcpServers"] = new_servers
        atomic_write_text(target_path, json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n")
    return [target_path]


def _merge_nested_mcp_servers_json(
    target_path: Path,
    server_name: str,
    server_entry: Mapping[str, Any],
    writer: _TransactionalWriter,
) -> None:
    """Atomically merge `mcp.servers.<server_name>` into a JSON config, preserving all unrelated keys."""
    existing, err = _read_json_safe(target_path)
    if existing is None:
        if err != "missing":
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                f"Cannot merge MCP config at {target_path}: {err}",
                f"Fix JSON syntax in {target_path} before reinstalling.",
            )
        doc: dict[str, Any] = {}
    else:
        doc = dict(existing)

    raw_mcp = doc.get("mcp")
    if raw_mcp is not None and not isinstance(raw_mcp, dict):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Expected JSON object for 'mcp' in {target_path}, got {type(raw_mcp).__name__}.",
            f"Fix the 'mcp' field in {target_path} before reinstalling.",
        )
    mcp_obj = dict(raw_mcp) if isinstance(raw_mcp, dict) else {}
    raw_servers = mcp_obj.get("servers")
    if raw_servers is not None and not isinstance(raw_servers, dict):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Expected JSON object for 'mcp.servers' in {target_path}, got {type(raw_servers).__name__}.",
            f"Fix the 'mcp.servers' field in {target_path} before reinstalling.",
        )
    servers = dict(raw_servers) if isinstance(raw_servers, dict) else {}
    servers[server_name] = dict(server_entry)
    mcp_obj["servers"] = servers
    doc["mcp"] = mcp_obj
    writer.write_text(target_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def _unmerge_nested_mcp_servers_json(
    target_path: Path,
    server_names: tuple[str, ...] = ("mindie-agent", "mindie_agent"),
    *,
    dry_run: bool = False,
) -> list[Path]:
    """Remove only MindIE entries from `mcp.servers` in a JSON config while preserving all user entries."""
    doc, _err = _read_json_safe(target_path)
    if doc is None:
        return []
    mcp_obj = doc.get("mcp")
    if not isinstance(mcp_obj, dict):
        return []
    servers = mcp_obj.get("servers")
    if not isinstance(servers, dict):
        return []
    removed = False
    new_servers = dict(servers)
    for name in server_names:
        if name in new_servers:
            new_servers.pop(name, None)
            removed = True
    if not removed:
        return []
    if not dry_run:
        new_doc = dict(doc)
        new_mcp = dict(mcp_obj)
        new_mcp["servers"] = new_servers
        new_doc["mcp"] = new_mcp
        atomic_write_text(target_path, json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n")
    return [target_path]


def _copy_native_skills(
    bundle: Mapping[str, str],
    skills_dir: Path,
    writer: _TransactionalWriter,
) -> None:
    """Copy compiled skills (`mindie-agent`, `mindie-swarm`) + optional Codex openai.yaml into native host skills dir."""
    for sname in _ALL_SKILL_NAMES:
        for rel_suffix, dst_rel in (
            (f"skills/{sname}/SKILL.md", Path(sname) / "SKILL.md"),
            (f"skills/{sname}/agents/openai.yaml", Path(sname) / "agents" / "openai.yaml"),
        ):
            for rel_key, content in bundle.items():
                if rel_key.replace("\\", "/").endswith(rel_suffix):
                    writer.write_text(skills_dir / dst_rel, content)
                    break
    for legacy in _LEGACY_SKILL_NAMES:
        _remove_tree_safe(skills_dir / legacy)


def _is_junction_target(target: str) -> bool:
    """Return True if `target` is a Windows NTFS directory junction / reparse mount point."""
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        try:
            if isjunction(target):
                return True
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("junction_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    try:
        st = os.lstat(target)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("junction_stat_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return False
    if os.path.islink(target):
        return False
    if getattr(st, "st_reparse_tag", 0) != 0:
        return True
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(getattr(st, "st_file_attributes", 0) & reparse_attr)


def _remove_tree_safe(path: Path, *, dry_run: bool = False) -> list[Path]:
    """Remove a directory, symlink, Windows junction, or file safely (never calls rmtree on links/junctions)."""
    target = to_win_extended_path(path)
    try:
        exists = os.path.lexists(target)
    except TimeoutError:
        raise
    except OSError:
        exists = False
    if not exists:
        return []
    if not dry_run:
        if _is_junction_target(target):
            try:
                os.rmdir(target)
            except TimeoutError:
                raise
            except NotADirectoryError:
                os.unlink(target)
        elif os.path.islink(target):
            try:
                os.unlink(target)
            except TimeoutError:
                raise
            except (PermissionError, IsADirectoryError):
                os.rmdir(target)
        elif os.path.isfile(target):
            os.unlink(target)
        else:
            shutil.rmtree(target)
    return [path]


def _has_any_native_skill(skills_dir: Path) -> bool:
    """Return True if any MindIE-owned skill directory exists under `skills_dir`."""
    for sname in _ALL_SKILL_NAMES:
        try:
            if os.path.lexists(to_win_extended_path(skills_dir / sname)):
                return True
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("native_skill_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
    return False


def _mcp_json_has_mindie(path: Path, server_names: tuple[str, ...] = ("mindie-agent", "mindie_agent")) -> bool:
    """Return True if JSON file `path` declares a MindIE entry inside `mcpServers`."""
    doc, _err = _read_json_safe(path)
    if doc is None:
        return False
    servers = doc.get("mcpServers")
    return isinstance(servers, dict) and any(name in servers for name in server_names)


def _remove_native_skills(skills_dir: Path, *, dry_run: bool = False) -> list[Path]:
    """Remove only MindIE-owned skill directories (incl. retired legacy names) from a host skills dir."""
    removed: list[Path] = []
    for sname in (*_ALL_SKILL_NAMES, *_LEGACY_SKILL_NAMES):
        removed.extend(_remove_tree_safe(skills_dir / sname, dry_run=dry_run))
    return removed


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _toml_str_list(values: Any) -> str:
    return "[" + ", ".join(_toml_str(str(v)) for v in values) + "]"


_CODEX_MINDIE_SECTION_RE = re.compile(
    r'^\s*\[mcp_servers\.(?:mindie_agent|mindie-agent|"mindie-agent"|"mindie_agent")(?:\.env)?\]\s*$'
)
_ANY_TOML_SECTION_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")


def _strip_codex_mindie_toml(existing_text: str) -> str:
    """Strip MindIE managed TOML block and any `[mcp_servers.mindie_agent|mindie-agent]` tables."""
    lines = existing_text.lstrip("\ufeff").replace("\r\n", "\n").splitlines()
    out: list[str] = []
    in_managed = False
    in_mindie_table = False
    for line in lines:
        stripped = line.strip()
        if stripped == _CODEX_TOML_START:
            in_managed = True
            in_mindie_table = False
            continue
        if stripped == _CODEX_TOML_END:
            in_managed = False
            in_mindie_table = False
            continue
        if in_managed:
            continue
        if _CODEX_MINDIE_SECTION_RE.match(line):
            in_mindie_table = True
            continue
        if in_mindie_table and _ANY_TOML_SECTION_RE.match(line):
            in_mindie_table = False
        if not in_mindie_table:
            out.append(line)
    cleaned = "\n".join(out).rstrip()
    return (cleaned + "\n") if cleaned else ""


_WIN_ONLY_CODEX_ENV_VARS: frozenset[str] = frozenset({"USERPROFILE", "APPDATA", "LOCALAPPDATA"})
_POSIX_ONLY_CODEX_ENV_VARS: frozenset[str] = frozenset(
    {"HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "TMPDIR", "LANG", "SSH_AUTH_SOCK"}
)
_WSL_ONLY_CODEX_ENV_VARS: frozenset[str] = frozenset({"WSL_DISTRO_NAME"})


def _select_codex_toml_env_vars(
    raw_env_vars: Any,
    *,
    platform_kind: PlatformKind | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Keep platform defaults, active variables and the target selected at host startup."""
    plat = current_platform() if platform_kind is None else platform_kind
    env_map = os.environ if environ is None else environ
    candidates = [str(v) for v in (raw_env_vars or []) if isinstance(v, str) and v.strip()]
    if plat is PlatformKind.WIN32:
        excluded = _POSIX_ONLY_CODEX_ENV_VARS | _WSL_ONLY_CODEX_ENV_VARS
        core = ("USERPROFILE", "APPDATA", "LOCALAPPDATA")
    elif plat is PlatformKind.WSL2:
        excluded = _WIN_ONLY_CODEX_ENV_VARS
        core = ("HOME", "WSL_DISTRO_NAME")
    else:
        excluded = _WIN_ONLY_CODEX_ENV_VARS | _WSL_ONLY_CODEX_ENV_VARS
        core = ("HOME",)
    selected: list[str] = []
    for var in candidates:
        if var in excluded:
            continue
        # Each task can start a new host with a different target long after installation.
        if var == TASK_TARGET_ENV or var in core or bool(str(env_map.get(var, "")).strip()):
            selected.append(var)
    return selected


def _render_codex_mcp_toml_block(
    server_entry: Mapping[str, Any],
    *,
    platform_kind: PlatformKind | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    cmd = str(server_entry["command"])
    args = [str(a) for a in (server_entry.get("args") or [])]
    timeout_sec = int(server_entry.get("timeout", EXPECTED_TOOL_TIMEOUT_S))
    env_vars = _select_codex_toml_env_vars(
        server_entry.get("env_vars"),
        platform_kind=platform_kind,
        environ=environ,
    )
    env_map = dict(server_entry.get("env") or {})
    lines = [
        _CODEX_TOML_START,
        f"[mcp_servers.{_CODEX_MCP_KEY}]",
        f"command = {_toml_str(cmd)}",
        f"args = {_toml_str_list(args)}",
        f"tool_timeout_sec = {timeout_sec}",
    ]
    if env_vars:
        lines.append(f"env_vars = {_toml_str_list(env_vars)}")
    if env_map:
        lines.append("")
        lines.append(f"[mcp_servers.{_CODEX_MCP_KEY}.env]")
        for k, v in sorted(env_map.items()):
            lines.append(f"{k} = {_toml_str(str(v))}")
    lines.append(_CODEX_TOML_END)
    return "\n".join(lines) + "\n"


def _merge_codex_config_toml(
    existing_text: str | None,
    server_entry: Mapping[str, Any],
    *,
    platform_kind: PlatformKind | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Merge `[mcp_servers.mindie_agent]` into Codex `config.toml` and validate with `tomllib`."""
    if existing_text:
        existing_text = existing_text.lstrip("\ufeff")
        try:
            tomllib.loads(existing_text)
        except tomllib.TOMLDecodeError as exc:
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                f"Existing Codex config.toml is invalid TOML: {exc}",
                "Fix syntax errors in ~/.codex/config.toml before reinstalling.",
            ) from exc
    base = _strip_codex_mindie_toml(existing_text) if existing_text else ""
    block = _render_codex_mcp_toml_block(server_entry, platform_kind=platform_kind, environ=environ)
    merged = f"{base.rstrip()}\n\n{block}" if base.strip() else block
    try:
        tomllib.loads(merged)
    except tomllib.TOMLDecodeError as exc:
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Merged Codex config.toml failed TOML validation: {exc}",
            "Inspect ~/.codex/config.toml.",
        ) from exc
    return merged


def _is_mindie_codex_hook(entry: Any) -> bool:
    """Return True if a Codex hook handler entry belongs to MindIE-Agent."""
    return (
        isinstance(entry, dict)
        and entry.get("type") == "mcp_tool"
        and entry.get("server") in (_CODEX_MCP_KEY, "mindie-agent")
        and entry.get("tool") == "mindie_interrupt"
    )


def _codex_hooks_doc_has_mindie(doc: Mapping[str, Any]) -> bool:
    """Return True if a parsed Codex `hooks.json` document contains any MindIE hook entry."""
    raw_hooks = doc.get("hooks")
    if isinstance(raw_hooks, list):
        return any(_is_mindie_codex_hook(item) for item in raw_hooks)
    if not isinstance(raw_hooks, dict):
        return False
    for groups in raw_hooks.values():
        if not isinstance(groups, list):
            continue
        for grp in groups:
            if _is_mindie_codex_hook(grp):
                return True
            if (
                isinstance(grp, dict)
                and isinstance(grp.get("hooks"), list)
                and any(_is_mindie_codex_hook(item) for item in grp["hooks"])
            ):
                return True
    return False


def _strip_codex_mindie_hooks(hooks_map: Mapping[str, Any]) -> dict[str, Any]:
    """Strip only MindIE-Agent hook entries from a Codex event-keyed `hooks` mapping."""
    cleaned: dict[str, Any] = {}
    for event_name, groups in hooks_map.items():
        if not isinstance(groups, list):
            cleaned[str(event_name)] = groups
            continue
        kept_groups: list[Any] = []
        for grp in groups:
            if _is_mindie_codex_hook(grp):
                continue
            if isinstance(grp, dict) and isinstance(grp.get("hooks"), list):
                kept_entries = [item for item in grp["hooks"] if not _is_mindie_codex_hook(item)]
                if kept_entries:
                    new_grp = dict(grp)
                    new_grp["hooks"] = kept_entries
                    kept_groups.append(new_grp)
            else:
                kept_groups.append(grp)
        if kept_groups:
            cleaned[str(event_name)] = kept_groups
    return cleaned


def _merge_codex_hooks_json(
    existing_doc: Mapping[str, Any] | None,
    mindie_hooks_doc: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge MindIE Codex native `Interrupt` matcher-group hook into `$CODEX_HOME/hooks.json`."""
    incoming_hooks = mindie_hooks_doc.get("hooks")
    if not isinstance(incoming_hooks, dict) or not isinstance(incoming_hooks.get("Interrupt"), list):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            "Rendered MindIE Codex hooks payload is missing event-keyed hooks.Interrupt list.",
            "Recompile plugins/ssot.yaml.",
        )

    doc: dict[str, Any] = dict(existing_doc) if existing_doc is not None else {}
    raw_hooks = doc.get("hooks")
    if raw_hooks is None:
        base_hooks: dict[str, Any] = {}
    elif isinstance(raw_hooks, dict):
        base_hooks = _strip_codex_mindie_hooks(raw_hooks)
    elif isinstance(raw_hooks, list):
        if all(_is_mindie_codex_hook(item) for item in raw_hooks):
            base_hooks = {}
        else:
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                "Existing Codex hooks.json uses unsupported legacy list format with non-MindIE hooks.",
                "Migrate ~/.codex/hooks.json to event-keyed object schema before reinstalling.",
            )
    else:
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Existing Codex hooks.json 'hooks' field must be an object, got {type(raw_hooks).__name__}.",
            "Fix ~/.codex/hooks.json before reinstalling.",
        )

    interrupt_groups = list(base_hooks.get("Interrupt") or []) if isinstance(base_hooks.get("Interrupt"), list) else []
    if "Interrupt" in base_hooks and not isinstance(base_hooks["Interrupt"], list):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            "Existing Codex hooks.json 'hooks.Interrupt' must be a list.",
            "Fix ~/.codex/hooks.json before reinstalling.",
        )
    interrupt_groups.extend(incoming_hooks["Interrupt"])
    base_hooks["Interrupt"] = interrupt_groups
    doc["hooks"] = base_hooks
    return doc


def _unmerge_codex_hooks_json(hooks_path: Path, *, dry_run: bool = False) -> list[Path]:
    """Remove only MindIE hook entries from `$CODEX_HOME/hooks.json`, preserving all user hooks."""
    doc, _err = _read_json_safe(hooks_path)
    if doc is None or not _codex_hooks_doc_has_mindie(doc):
        return []
    raw_hooks = doc.get("hooks")
    extra_keys = {k: v for k, v in doc.items() if k != "hooks"}
    if isinstance(raw_hooks, dict):
        cleaned_hooks = _strip_codex_mindie_hooks(raw_hooks)
    elif isinstance(raw_hooks, list):
        kept_list = [item for item in raw_hooks if not _is_mindie_codex_hook(item)]
        cleaned_hooks = kept_list  # type: ignore[assignment]
    else:
        return []

    if not cleaned_hooks and not extra_keys:
        if not dry_run:
            hooks_path.unlink(missing_ok=True)
        return [hooks_path]

    new_doc = dict(extra_keys)
    new_doc["hooks"] = cleaned_hooks
    if not dry_run:
        atomic_write_text(hooks_path, json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n")
    return [hooks_path]


def _verify_codex_hooks_payload(
    doc: Mapping[str, Any],
    *,
    expected_server: str,
    label: str = "codex hooks.json",
) -> tuple[bool, str]:
    """Verify Codex native event-keyed `Interrupt` `mcp_tool` hook bound to `expected_server`."""
    hooks_map = doc.get("hooks")
    if not isinstance(hooks_map, dict):
        return False, f"{label} 'hooks' must be an event-keyed object"
    interrupt_groups = hooks_map.get("Interrupt")
    if not isinstance(interrupt_groups, list):
        return False, f"{label} missing hooks.Interrupt array"
    matched: list[dict[str, Any]] = []
    for grp in interrupt_groups:
        if not isinstance(grp, dict) or not isinstance(grp.get("hooks"), list):
            return False, f"{label} hooks.Interrupt entries must be matcher-group objects with a 'hooks' list"
        for entry in grp["hooks"]:
            if isinstance(entry, dict) and entry.get("tool") == "mindie_interrupt":
                matched.append(entry)
    if len(matched) != 1:
        return False, f"{label} must contain exactly 1 mindie_interrupt Interrupt hook (found {len(matched)})"
    hk = matched[0]
    if hk.get("type") != "mcp_tool":
        return False, f"{label} Interrupt hook type must be 'mcp_tool', got {hk.get('type')!r}"
    if hk.get("server") != expected_server:
        return (
            False,
            f"{label} Interrupt hook server={hk.get('server')!r} does not match Codex MCP key {expected_server!r}",
        )
    args_obj = hk.get("arguments")
    if not isinstance(args_obj, dict) or args_obj.get("turn_id") != "${turn_id}":
        return False, f"{label} Interrupt hook must pass arguments.turn_id='${{turn_id}}'"
    if hk.get("timeout") != 3:
        return False, f"{label} Interrupt hook timeout={hk.get('timeout')!r} != 3"
    return True, "ok"


def _registered_command_surface(
    command: object,
    args: object,
    *,
    host_id: str,
    platform_kind: PlatformKind | None = None,
    data_home: Path | None = None,
) -> str:
    """Validate a materialized registration against the stable launcher command."""
    if not isinstance(command, str) or not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("MCP command and its string argument list are required")
    validate_mcp_command((command, *args), host_id=host_id)
    if any("${" in token or "\x00" in token for token in (command, *args)):
        raise ValueError("MCP command contains a placeholder or NUL")
    plat = current_platform() if platform_kind is None else platform_kind
    python = Path(command)
    if not python.is_absolute() or not _is_native_executable(python, plat):
        raise ValueError(f"MCP executable is missing or unusable: {command}")
    if len(args) < 8:
        raise ValueError("MCP command must include the absolute stable shim and exact host operand")

    shim = Path(args[3])
    # A custom install home is identified by the launcher it persisted beside the shim.
    home = shim.parent.parent
    homes = read_launcher_homes(shim_path_for(home).parent / "launcher.json")
    saved_home = Path(homes["data_home"]) if homes else resolve_data_home()
    expected_home = saved_home if data_home is None else data_home
    if homes and path_identity(saved_home) != path_identity(expected_home):
        raise ValueError(f"MCP launcher points to another data home: {saved_home}")
    expected_shim = shim_path_for(expected_home.expanduser().resolve())
    if not shim.is_absolute():
        raise ValueError(f"MCP shim must be {expected_shim}, got {shim}")
    if shim.is_symlink() or not shim.is_file():
        raise ValueError(f"MCP stable shim is missing or redirected: {shim}")
    resolved_shim = shim.resolve(strict=True)
    if path_identity(resolved_shim) != path_identity(expected_shim):
        raise ValueError(f"MCP shim must be {expected_shim}, got {shim}")
    expected_python = Path(homes["python"]) if "python" in homes else resolve_signed_python(platform_kind=plat)
    if path_identity(python.resolve(strict=True)) != path_identity(expected_python.resolve(strict=True)):
        raise ValueError(f"MCP executable must be {expected_python}, got {python}")

    command_args = list(args[:6])
    surface = None
    flags = iter(args[6:])
    for flag in flags:
        if flag == "--surface" or flag.startswith("--surface="):
            if surface is not None:
                raise ValueError("MCP command declares multiple surfaces")
            value = next(flags, None) if flag == "--surface" else flag.removeprefix("--surface=")
            if value is None or any(not part.strip() for part in value.split(",")):
                raise ValueError("MCP --surface requires a nonempty surface operand")
            surface = normalize_surface_spec(value)
        else:
            command_args.append(flag)
    # Normalize the verified shim path so ancestor symlinks (e.g. /tmp -> /private/tmp) pass canonical shape check.
    command_args[3] = str(expected_shim)
    expected = build_host_mcp_command(host_id, shim_path=expected_shim, signed_python=python, platform_kind=plat)
    if tuple(command_args) != expected[1:]:
        raise ValueError(f"MCP command must use the canonical launcher and exact --host {host_id} operand")
    return "all" if surface is None else surface


def _check_command_health(
    command: Any,
    args: Any,
    *,
    host_id: str,
    platform_kind: PlatformKind | None = None,
    allow_placeholders: bool = False,
) -> tuple[Literal["healthy", "stale_pointer", "misconfigured"], str]:
    try:
        if allow_placeholders and command == "${MINDIE_DATA_HOME}/current/mindie_shim.py":
            if args != ["mcp", "serve", "--surface", "all", "--host", host_id]:
                raise ValueError("Invalid template MCP arguments")
        else:
            _registered_command_surface(command, args, host_id=host_id, platform_kind=platform_kind)
    except TimeoutError:
        raise
    except PreconditionError as exc:
        return ("stale_pointer" if exc.error_code == "GENERATIONAL_PATH_FORBIDDEN" else "misconfigured"), str(exc)
    except (OSError, ValueError, RuntimeError) as exc:
        return "misconfigured", str(exc)
    return "healthy", "ok"


def _write_compiled_bundle(
    bundle: Mapping[str, str],
    root_dir: Path,
    writer: _TransactionalWriter,
) -> None:
    for base in (root_dir / "skills", root_dir / "plugins" / "mindie-agent" / "skills"):
        for legacy in _LEGACY_SKILL_NAMES:
            _remove_tree_safe(base / legacy)
    for rel_path, content in sorted(bundle.items()):
        target = root_dir / rel_path
        if rel_path.replace("\\", "/") == ".codebuddy-plugin/marketplace.json":
            existing, err = _read_json_safe(target)
            if existing is not None:
                inc_plugins = _json_object(json.loads(content)).get("plugins")
                ext_plugins = existing.get("plugins")
                if isinstance(inc_plugins, list) and isinstance(ext_plugins, list):
                    inc_names = {
                        p.get("name") for p in inc_plugins if isinstance(p, dict) and p.get("name")
                    }
                    kept = [
                        p
                        for p in ext_plugins
                        if not (isinstance(p, dict) and p.get("name") in inc_names)
                    ]
                    merged = {**existing, "plugins": [*kept, *inc_plugins]}
                    writer.write_text(target, json.dumps(merged, indent=2, ensure_ascii=False) + "\n")
                    continue
            elif err != "missing":
                raise PreconditionError(
                    "HOST_CONFIG_CORRUPT",
                    f"Cannot merge WB marketplace.json at {target}: {err}",
                    f"Fix JSON syntax in {target} before reinstalling.",
                )
        writer.write_text(target, content)


def verify_wb_manifest_consistency(
    root_dir: Path,
    *,
    allow_placeholders: bool = True,
) -> tuple[bool, str]:
    """Verify WorkBuddy multi-path manifests share identical 660000ms timeout, command, and SVG."""
    plugin_paths = (
        root_dir / "plugins" / "mindie-agent" / "plugin.json",
        root_dir / "plugins" / "mindie-agent" / ".workbuddy-plugin" / "plugin.json",
        root_dir / "plugins" / "mindie-agent" / ".codebuddy-plugin" / "plugin.json",
    )
    mcp_paths = (
        root_dir / "plugins" / "mindie-agent" / ".mcp.json",
        root_dir / "plugins" / "mindie-agent" / "mcp.json",
    )

    ref_cmd_args: tuple[str, tuple[str, ...]] | None = None
    for path in (*plugin_paths, *mcp_paths):
        doc, err = _read_json_safe(path)
        if doc is None:
            return False, f"WB manifest {path.name} invalid: {err}"
        servers = doc.get("mcpServers")
        if not isinstance(servers, dict) or set(servers.keys()) != {"mindie-agent"}:
            return False, f"WB manifest {path} must declare single mcpServers.mindie-agent"
        srv = servers["mindie-agent"]
        if not isinstance(srv, dict):
            return False, f"WB manifest {path} mindie-agent entry invalid"
        if srv.get("timeout") != EXPECTED_TOOL_TIMEOUT_MS:
            return False, f"WB manifest {path} timeout={srv.get('timeout')} != {EXPECTED_TOOL_TIMEOUT_MS}"
        cmd = srv.get("command")
        args = srv.get("args")
        status, detail = _check_command_health(
            cmd, args, host_id="wb", allow_placeholders=allow_placeholders
        )
        if status != "healthy":
            return False, detail
        sig = (str(cmd), tuple(args))
        if ref_cmd_args is None:
            ref_cmd_args = sig
        elif sig != ref_cmd_args:
            return False, f"WB manifest {path} command/args drifted from sibling manifests"
        if path in plugin_paths and doc.get("hooks") not in (None, []):
            return False, f"WB manifest {path} must declare 0 hooks"

    mkt, err = _read_json_safe(root_dir / ".codebuddy-plugin" / "marketplace.json")
    if mkt is None:
        return False, f"WB marketplace.json invalid: {err}"
    plugins_list = mkt.get("plugins")
    if not isinstance(plugins_list, list):
        return False, "WB marketplace.json must contain a plugins list"
    mindie_entries = [
        p for p in plugins_list if isinstance(p, dict) and p.get("name") == "mindie-agent"
    ]
    if len(mindie_entries) != 1:
        return False, "WB marketplace.json must list exactly 1 mindie-agent plugin"
    if mindie_entries[0].get("source") != "./plugins/mindie-agent":
        return False, "WB marketplace.json must point to ./plugins/mindie-agent"

    skill_path = root_dir / "plugins" / "mindie-agent" / "skills" / "mindie-agent" / "SKILL.md"
    try:
        skill_text = skill_path.read_text(encoding="utf-8")
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        return False, f"WB SKILL.md unreadable: {exc}"
    if "user-invocable: false" not in skill_text or "disable-model-invocation" in skill_text:
        return False, "WB SKILL.md violates user-invocable: false invariant"

    svg_path = root_dir / "plugins" / "mindie-agent" / "assets" / "logo.svg"
    try:
        svg_size = svg_path.stat().st_size
    except TimeoutError:
        raise
    except OSError as exc:
        return False, f"WB logo.svg missing: {exc}"
    if svg_size <= 0 or svg_size >= MAX_LOGO_SVG_BYTES:
        return False, f"WB logo.svg size {svg_size}B outside (0, {MAX_LOGO_SVG_BYTES})"

    return True, "ok"


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _validate_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK_HOSTS:
        raise PreconditionError(
            "KIMI_NON_LOOPBACK_URL",
            f"Refusing non-loopback Kimi registration URL: {url!r}",
            "Kimi web API registration is restricted strictly to http://127.0.0.1:<port>.",
        )
    return url.rstrip("/")


def _loopback_json_request(
    opener: urllib.request.OpenerDirector,
    url: str,
    *,
    method: str,
    payload: Mapping[str, Any] | None,
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with opener.open(req, timeout=max(0.1, timeout_s)) as resp:
        raw = resp.read(256 * 1024)
    parsed = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(parsed, dict):
        raise PreconditionError(
            "KIMI_INVALID_RESPONSE",
            f"Expected JSON object from {url}, got {type(parsed).__name__}",
            "Verify the local kimi web API version.",
        )
    return parsed


def _is_native_executable(candidate: Path, plat: PlatformKind) -> bool:
    """Pure stat() native executable check (filters 0B WindowsApps stubs & WSL2 PE binaries)."""
    try:
        st = candidate.stat()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("native_executable_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        return False
    if is_windowsapps_stub(candidate):
        return False
    if plat is PlatformKind.WIN32:
        return True
    if not os.access(candidate, os.X_OK):
        return False
    if plat is PlatformKind.WSL2:
        cand_str = str(candidate)
        if (cand_str.startswith("/mnt/") or is_wsl_drvfs(candidate)) and is_pe_binary(candidate):
            return False
    return True


def _detect_kimi_web_flags(kimi_binary: Path, *, deadline: Deadline) -> tuple[str, ...]:
    """Probe `kimi web --help` to detect kimi 2.3.1 headless loopback flags (never called in detect())."""
    probe_budget_s = min(2.0, max(0.5, deadline.remaining_s()))
    probe_deadline = Deadline.from_timeout(probe_budget_s, cleanup_grace_s=0.5)
    try:
        res = run_owned(
            ProcessSpec(
                argv=(str(kimi_binary), "web", "--help"),
                deadline=probe_deadline,
                max_capture_bytes=32 * 1024,
            )
        )
    except TimeoutError:
        raise
    except (OSError, PreconditionError) as exc:
        record_degraded("kimi_web_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return ()
    if res.outcome is not OutcomeState.SUCCEEDED:
        return ()
    help_text = (
        res.stdout.decode("utf-8", errors="replace")
        + "\n"
        + res.stderr.decode("utf-8", errors="replace")
    )
    flags: list[str] = []
    if "--no-open" in help_text:
        flags.append("--no-open")
    if "--dangerous-bypass-auth" in help_text:
        flags.append("--dangerous-bypass-auth")
    return tuple(flags)


def register_kimi_via_loopback(
    plugin_dir: Path,
    manifest: Mapping[str, Any],
    *,
    kimi_binary: Path | None,
    deadline: Deadline,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Register Kimi plugin via local `kimi web` loopback HTTP with ProxyHandler({}) & <=3s cleanup."""
    expected_mcp_count = len(manifest.get("mcpServers") or {})
    expected_hook_count = len(manifest.get("hooks") or [])
    if expected_mcp_count != 1 or expected_hook_count != 0:
        raise PreconditionError(
            "KIMI_MANIFEST_INVARIANT",
            f"Kimi manifest must have mcpServers==1 and hooks==0, got {expected_mcp_count}/{expected_hook_count}",
            "Recompile plugins/ssot.yaml before registering Kimi.",
        )

    from mindie_agent.core.net import build_loopback_opener

    opener = build_loopback_opener()
    proc = None
    try:
        if base_url is not None:
            endpoint = _validate_loopback_url(base_url)
        else:
            if kimi_binary is None:
                raise PreconditionError(
                    "KIMI_BINARY_MISSING",
                    "kimi binary not found on PATH for loopback registration.",
                    "Install Kimi CLI or set MINDIE_KIMI_WEB_URL to a running local 127.0.0.1 instance.",
                )
            extra_flags = _detect_kimi_web_flags(kimi_binary, deadline=deadline)
            port = _pick_free_loopback_port()
            endpoint = f"http://127.0.0.1:{port}"
            proc = spawn_owned(
                SpawnSpec(
                    argv=(str(kimi_binary), "web", "--host", "127.0.0.1", "--port", str(port), *extra_flags),
                    stdin_pipe=False,
                    stdout_pipe=True,
                    stderr_pipe=True,
                    bypass_proxy_loopback=True,
                )
            )
            ready_deadline = min(time.monotonic() + 5.0, time.monotonic() + max(0.5, deadline.remaining_s()))
            ready = False
            last_probe_error: str | None = None
            while time.monotonic() < ready_deadline:
                if proc.poll() is not None:
                    raise PreconditionError(
                        "KIMI_WEB_EXITED",
                        f"Temporary `kimi web` exited prematurely with code {proc.returncode}.",
                        "Verify `kimi web --host 127.0.0.1 --port <port>` works locally.",
                    )
                for probe_path in ("/api/v1/healthz", "/api/v1/meta", "/api/health"):
                    try:
                        _loopback_json_request(
                            opener,
                            f"{endpoint}{probe_path}",
                            method="GET",
                            payload=None,
                            timeout_s=0.5,
                        )
                        ready = True
                        break
                    except TimeoutError:
                        raise
                    except (urllib.error.URLError, OSError, json.JSONDecodeError, PreconditionError) as exc:
                        last_probe_error = f"{probe_path}: {type(exc).__name__}: {exc}"
                        continue
                if ready:
                    break
                time.sleep(0.05)
            if not ready:
                detail = f" (last error: {last_probe_error})" if last_probe_error else ""
                raise PreconditionError(
                    "KIMI_WEB_TIMEOUT",
                    f"Timed out waiting for temporary `kimi web` on {endpoint}{detail}.",
                    "Check local firewall or run `kimi web` manually.",
                )

        reg_payload = {"pluginPath": str(plugin_dir), "manifest": dict(manifest)}
        try:
            reg_resp = _loopback_json_request(
                opener,
                f"{endpoint}/api/plugins/register",
                method="POST",
                payload=reg_payload,
                timeout_s=min(5.0, max(0.5, deadline.remaining_s())),
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"mode": "v2_file_mode", "mcpCount": expected_mcp_count, "hookCount": expected_hook_count}
            raise
        # Dynamic assertion against actual manifest counts (never hardcoded legacy 3/2).
        actual_mcp = reg_resp.get("mcpCount")
        actual_hooks = reg_resp.get("hookCount")
        if actual_mcp != expected_mcp_count or actual_hooks != expected_hook_count:
            raise PreconditionError(
                "KIMI_REGISTRATION_MISMATCH",
                f"Kimi registration count mismatch: expected mcpCount={expected_mcp_count}, "
                f"hookCount={expected_hook_count}; got mcpCount={actual_mcp!r}, hookCount={actual_hooks!r}",
                "Ensure Kimi registered the single mindie-agent MCP server with 0 hooks.",
            )
        return reg_resp
    finally:
        if proc is not None:
            proc.terminate_tree(grace_s=3.0)
            proc.close()


_MAC_APPLICATIONS_DIR = Path("/Applications")
_MAC_HOST_BUNDLES = {"agy": "Antigravity.app", "wb": "WorkBuddy.app", "zcode": "ZCode.app"}


def _mac_host_binary(host_id: HostId) -> Path | None:
    bundle = _MAC_HOST_BUNDLES[host_id]
    for directory in (_MAC_APPLICATIONS_DIR, Path.home() / "Applications"):
        contents = directory / bundle / "Contents"
        manifest = contents / "Info.plist"
        try:
            with manifest.open("rb") as stream:
                metadata = plistlib.load(stream)
        except FileNotFoundError:
            continue
        except (plistlib.InvalidFileException, ValueError) as exc:
            raise PreconditionError("HOST_BUNDLE_INVALID", f"Invalid property list: {manifest}", "Repair the application bundle.") from exc
        name = _json_object(metadata).get("CFBundleExecutable")
        if not isinstance(name, str) or name in ("", ".", "..") or any(char in name for char in ("/", "\\", "\0")):
            raise PreconditionError("HOST_BUNDLE_INVALID", f"Invalid CFBundleExecutable in {manifest}", "Repair the application bundle.")
        return which_native(str(contents / "MacOS" / name))
    return None


class _BaseHostInstaller(ABC):
    """Shared HostInstaller implementation for all 8 hosts with zero disk side effects on detect/plan."""

    _host_id: HostId
    _hooks_count: int = 0

    def __init__(self, *, platform_kind: PlatformKind | None = None) -> None:
        self._platform_override = platform_kind

    @property
    def host_id(self) -> HostId:
        return self._host_id

    @property
    def _binary_names(self) -> tuple[str, ...]:
        return host_binary_names(self._host_id)

    def _platform(self) -> PlatformKind:
        return current_platform() if self._platform_override is None else self._platform_override

    def _config_dir(self) -> Path:
        return Path(resolve_host_config_dir(self._host_id, platform_name=self._platform().value))

    def _find_binary(self) -> Path | None:
        if self._platform() is PlatformKind.WSL2:
            # Skip Windows PATH entries before touching DrvFS during host detection.
            directories = [
                Path(directory).absolute()
                for directory in os.environ.get("PATH", "").split(os.pathsep)
                if directory and not directory.startswith("/mnt/")
            ]
            return next(
                (
                    found
                    for name in self._binary_names
                    for directory in directories
                    if (found := which_native(str(directory / name))) is not None
                ),
                None,
            )
        for name in self._binary_names:
            found = which_native(name)
            if found is not None:
                return found
        if self._platform() is PlatformKind.DARWIN and self._host_id in _MAC_HOST_BUNDLES:
            return _mac_host_binary(self._host_id)
        return None

    def detect(self) -> HostDetection:
        binary = self._find_binary()
        cfg_dir = self._config_dir()
        cfg_exists = cfg_dir.is_dir()

        installed = (binary is not None) or cfg_exists
        version = _read_local_version(binary, cfg_dir if cfg_exists else None) if installed else None
        notes: list[str] = []
        if binary is not None:
            notes.append(f"binary={binary}")
        if cfg_exists:
            notes.append(f"config_dir={cfg_dir}")
        return HostDetection(
            host_id=self._host_id,
            installed=installed,
            binary_path=binary,
            config_dir=cfg_dir,
            detected_version=version,
            notes=tuple(notes),
        )

    def _build_mcp_command(
        self,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str,
        force_abs: bool = False,
    ) -> tuple[str, ...]:
        raw_s = os.path.expanduser(os.path.expandvars(str(shim_path)))
        raw_p = os.path.expanduser(os.path.expandvars(str(signed_python)))
        s_path = Path(os.path.abspath(raw_s)) if force_abs else Path(raw_s)
        p_path = Path(os.path.abspath(raw_p)) if force_abs else Path(raw_p)
        cmd = build_host_mcp_command(
            self._host_id,
            shim_path=s_path,
            signed_python=p_path,
            surface=surface,
            platform_kind=self._platform(),
        )
        validate_mcp_command(cmd, host_id=self._host_id)
        return cmd

    def _plugin_bundle_root(self, config_dir: Path) -> Path:
        return config_dir / "plugins" / "mindie-agent"

    def _skill_target_path(self, config_dir: Path) -> Path:
        return self._plugin_bundle_root(config_dir) / "skills" / "mindie-agent" / "SKILL.md"

    def _mcp_config_path(self, config_dir: Path) -> Path:
        return config_dir / "mcp.json"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
        )
        mcp_cfg = self._mcp_config_path(cfg_dir)
        skill = self._skill_target_path(cfg_dir)
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(mcp_cfg, skill),
            mcp_command=cmd,
            hooks_count=self._hooks_count,
            skill_path=skill,
            actions=(
                f"write_plugin_bundle:{self._plugin_bundle_root(cfg_dir)}",
                f"register_mcp:{mcp_cfg}",
            ),
        )

    @abstractmethod
    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt: ...

    @abstractmethod
    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt: ...

    def verify_readonly(self, detection: HostDetection) -> HostHealthItem:
        return self._verify_installed_readonly(detection)

    @abstractmethod
    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem: ...


def _codex_marketplace(config: Mapping[str, Any]) -> dict[str, Any]:
    return _json_object(_json_object(config.get("marketplaces")).get(_MINDIE_MARKETPLACE))


def _codex_marketplace_matches(marketplace: Mapping[str, Any], bundle: Path) -> bool:
    source = marketplace.get("source")
    return marketplace.get("source_type") == "local" and isinstance(source, str) and path_identity(source) == path_identity(bundle)


class CodexHostInstaller(_BaseHostInstaller):
    """Codex host driver: native `config.toml` + `$CODEX_HOME/hooks.json` + 2 skills + 660s MCP."""

    _host_id: HostId = "codex"
    _hooks_count: int = 1

    def _plugin_bundle_root(self, config_dir: Path) -> Path:
        return config_dir / "plugins" / "mindie-agent-bundle"

    def _mcp_config_path(self, config_dir: Path) -> Path:
        return config_dir / "config.toml"

    def _hooks_config_path(self, config_dir: Path) -> Path:
        return config_dir / "hooks.json"

    def _skill_target_path(self, config_dir: Path) -> Path:
        return config_dir / "skills" / "mindie-agent" / "SKILL.md"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
        )
        mcp_cfg = self._mcp_config_path(cfg_dir)
        hooks_cfg = self._hooks_config_path(cfg_dir)
        skill = self._skill_target_path(cfg_dir)
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(mcp_cfg, hooks_cfg, skill),
            mcp_command=cmd,
            hooks_count=self._hooks_count,
            skill_path=skill,
            actions=(
                f"write_plugin_bundle:{self._plugin_bundle_root(cfg_dir)}",
                f"register_mcp:{mcp_cfg}",
                f"register_hooks:{hooks_cfg}",
                f"codex_marketplace_add:{self._plugin_bundle_root(cfg_dir)}",
            ),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        writer = _TransactionalWriter()
        try:
            from mindie_agent.install.plugins_gen import render_codex_hooks_payload

            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            bundle_root = self._plugin_bundle_root(cfg_dir)
            _write_compiled_bundle(bundle, bundle_root, writer)
            mcp_doc = json.loads(bundle["plugins/mindie-agent/.mcp.json"])
            server_entry = mcp_doc["mcpServers"][_CODEX_MCP_KEY]
            _merge_mcp_json(cfg_dir / "mcp.json", ssot.mcp.server_name, server_entry, writer)

            toml_path = cfg_dir / "config.toml"
            prior_toml = toml_path.read_text(encoding="utf-8-sig") if toml_path.is_file() else None
            merged_toml = _merge_codex_config_toml(
                prior_toml,
                server_entry,
                platform_kind=self._platform(),
            )
            writer.write_text(toml_path, merged_toml)

            hooks_cfg_path = self._hooks_config_path(cfg_dir)
            existing_hooks, hooks_err = _read_json_safe(hooks_cfg_path)
            if existing_hooks is None and hooks_err != "missing":
                raise PreconditionError(
                    "HOST_CONFIG_CORRUPT",
                    f"Existing Codex hooks.json is invalid: {hooks_err}",
                    "Fix JSON syntax in ~/.codex/hooks.json before reinstalling.",
                )
            mindie_hooks_doc = render_codex_hooks_payload(ssot.hosts[self._host_id].hooks[0])
            merged_hooks = _merge_codex_hooks_json(existing_hooks, mindie_hooks_doc)
            writer.write_text(hooks_cfg_path, json.dumps(merged_hooks, indent=2, ensure_ascii=False) + "\n")

            _copy_native_skills(bundle, cfg_dir / "skills", writer)
            marketplace = _codex_marketplace(tomllib.loads(merged_toml))
            if marketplace and not _codex_marketplace_matches(marketplace, bundle_root):
                raise ValueError(f"Codex marketplace {_MINDIE_MARKETPLACE} belongs to another source.")
            binary = self._find_binary()
            if binary is not None and not marketplace:
                _run_host_plugin(
                    binary, ("marketplace", "add", str(bundle_root.resolve())),
                    cwd=cfg_dir, deadline=deadline, env=(("CODEX_HOME", str(cfg_dir.resolve())),),
                )
            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                writer.rollback()
                return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, health.details)
            toml_env_vars = _select_codex_toml_env_vars(
                server_entry.get("env_vars"),
                platform_kind=self._platform(),
            )
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                f"Configured Codex MCP, 1 Interrupt hook and 2 skills ({len(toml_env_vars)} platform env_vars). {health.details}",
                native_discovery=health.native_discovery,
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        touched: list[Path] = []
        try:
            toml_path = cfg_dir / "config.toml"
            if toml_path.is_file():
                prior = toml_path.read_text(encoding="utf-8-sig")
                bundle = self._plugin_bundle_root(cfg_dir)
                marketplace = _codex_marketplace(tomllib.loads(prior))
                if _codex_marketplace_matches(marketplace, bundle):
                    if not dry_run:
                        binary = detection.binary_path
                        if binary is None:
                            raise ValueError("codex binary not found. Restore Codex to remove its managed marketplace.")
                        _run_host_plugin(
                            binary, ("marketplace", "remove", _MINDIE_MARKETPLACE), cwd=cfg_dir,
                            deadline=Deadline.from_timeout(30.0), env=(("CODEX_HOME", str(cfg_dir.resolve())),),
                        )
                        prior = toml_path.read_text(encoding="utf-8-sig")
                    touched.append(toml_path)
                cleaned = _strip_codex_mindie_toml(prior)
                if cleaned != prior.replace("\r\n", "\n"):
                    if cleaned.strip():
                        tomllib.loads(cleaned)
                    if not dry_run:
                        atomic_write_text(toml_path, cleaned)
                    if toml_path not in touched:
                        touched.append(toml_path)
            touched.extend(_unmerge_codex_hooks_json(self._hooks_config_path(cfg_dir), dry_run=dry_run))
            touched.extend(_unmerge_mcp_json(cfg_dir / "mcp.json", dry_run=dry_run))
            touched.extend(_remove_tree_safe(self._plugin_bundle_root(cfg_dir), dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg_dir / "skills", dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled Codex MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, ValueError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle_root = self._plugin_bundle_root(cfg_dir)
        plugin_mcp = bundle_root / "plugins" / "mindie-agent" / ".mcp.json"
        bundle_hooks_path = bundle_root / "plugins" / "mindie-agent" / "hooks.json"
        native_hooks_path = self._hooks_config_path(cfg_dir)
        toml_path = cfg_dir / "config.toml"
        mcp_json_root = cfg_dir / "mcp.json"

        native_hooks_doc, native_hooks_err = _read_json_safe(native_hooks_path)
        native_has_mindie = native_hooks_doc is not None and _codex_hooks_doc_has_mindie(native_hooks_doc)
        has_bundle = os.path.lexists(to_win_extended_path(bundle_root))
        has_mcp_json_mindie = _mcp_json_has_mindie(mcp_json_root)
        has_skills = _has_any_native_skill(cfg_dir / "skills")

        parsed_t: dict[str, Any] | None = None
        toml_err: str | None = None
        has_toml_mindie = False
        if toml_path.is_file():
            try:
                raw_toml = toml_path.read_text(encoding="utf-8-sig")
                parsed_t = tomllib.loads(raw_toml)
                mcps_probe = parsed_t.get("mcp_servers")
                has_toml_mindie = isinstance(mcps_probe, dict) and any(
                    k in mcps_probe for k in (_CODEX_MCP_KEY, "mindie-agent")
                )
            except TimeoutError:
                raise
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                toml_err = str(exc)
                try:
                    raw_probe = toml_path.read_text(encoding="utf-8-sig", errors="ignore")
                    has_toml_mindie = (
                        _CODEX_TOML_START in raw_probe
                        or _CODEX_MCP_KEY in raw_probe
                        or "mindie-agent" in raw_probe
                    )
                except TimeoutError:
                    raise
                except OSError:
                    has_toml_mindie = False

        if not (has_bundle or has_mcp_json_mindie or has_toml_mindie or native_has_mindie or has_skills):
            return HostHealthItem(
                self._host_id,
                "not_installed",
                "Codex MindIE integration is absent.",
                remediation="Run `mindie-agent install --host codex`.",
            )

        if not toml_path.is_file():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "codex config.toml missing [mcp_servers.mindie_agent]",
                remediation="Re-run `mindie-agent install --host codex`.",
            )
        if parsed_t is None:
            return HostHealthItem(self._host_id, "misconfigured", f"codex config.toml invalid: {toml_err}")
        mcps_t = parsed_t.get("mcp_servers")
        actual_mcp_key: str | None = None
        if isinstance(mcps_t, dict):
            if isinstance(mcps_t.get(_CODEX_MCP_KEY), dict):
                actual_mcp_key = _CODEX_MCP_KEY
            elif isinstance(mcps_t.get("mindie-agent"), dict):
                actual_mcp_key = "mindie-agent"
        if actual_mcp_key is None or not isinstance(mcps_t, dict):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "codex config.toml missing [mcp_servers.mindie_agent]",
                remediation="Re-run `mindie-agent install --host codex`.",
            )
        t_srv = mcps_t[actual_mcp_key]
        t_status, t_detail = _check_command_health(t_srv.get("command"), t_srv.get("args"), host_id="codex", platform_kind=self._platform())
        if t_status != "healthy":
            return HostHealthItem(
                self._host_id,
                t_status,
                t_detail,
                remediation="Re-run `mindie-agent install --host codex`.",
            )
        if t_srv.get("tool_timeout_sec") != EXPECTED_TOOL_TIMEOUT_S:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"codex config.toml tool_timeout_sec={t_srv.get('tool_timeout_sec')} != 660",
                remediation="Re-run `mindie-agent install --host codex`.",
            )

        if native_hooks_doc is None:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"codex native hooks.json invalid: {native_hooks_err}",
                remediation="Re-run `mindie-agent install --host codex`.",
            )
        ok_native_hooks, hooks_detail = _verify_codex_hooks_payload(
            native_hooks_doc,
            expected_server=actual_mcp_key,
            label="codex native hooks.json",
        )
        if not ok_native_hooks:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                hooks_detail,
                remediation="Re-run `mindie-agent install --host codex`.",
            )

        mcp_json_path = plugin_mcp if plugin_mcp.is_file() else (cfg_dir / "mcp.json")
        if mcp_json_path.is_file():
            doc, err = _read_json_safe(mcp_json_path)
            if doc is None:
                return HostHealthItem(self._host_id, "misconfigured", f"codex mcp config invalid: {err}")
            servers = _json_object(doc.get("mcpServers"))
            srv = _json_object(servers.get(_CODEX_MCP_KEY) or servers.get("mindie-agent"))
            if not srv:
                if plugin_mcp.is_file():
                    return HostHealthItem(self._host_id, "misconfigured", "codex .mcp.json missing mindie-agent")
            else:
                status, detail = _check_command_health(srv.get("command"), srv.get("args"), host_id="codex", platform_kind=self._platform())
                if status != "healthy":
                    return HostHealthItem(
                        self._host_id,
                        status,
                        detail,
                        remediation="Re-run `mindie-agent install --host codex`.",
                    )
                if srv.get("timeout") != EXPECTED_TOOL_TIMEOUT_S:
                    return HostHealthItem(self._host_id, "misconfigured", f"codex timeout={srv.get('timeout')} != 660")

        if bundle_hooks_path.is_file():
            bundle_hooks_doc, bh_err = _read_json_safe(bundle_hooks_path)
            if bundle_hooks_doc is None:
                return HostHealthItem(self._host_id, "misconfigured", f"codex bundle hooks.json invalid: {bh_err}")
            ok_bundle_hooks, bh_detail = _verify_codex_hooks_payload(
                bundle_hooks_doc,
                expected_server=actual_mcp_key,
                label="codex bundle hooks.json",
            )
            if not ok_bundle_hooks:
                return HostHealthItem(
                    self._host_id,
                    "misconfigured",
                    bh_detail,
                    remediation="Re-run `mindie-agent install --host codex`.",
                )

        marketplace_registered = _codex_marketplace_matches(_codex_marketplace(parsed_t), bundle_root)
        market_detail = "Marketplace registered." if marketplace_registered else "Marketplace discovery unverified."
        return HostHealthItem(
            self._host_id, "healthy", f"Codex native MCP and Interrupt hook verified. {market_detail}",
            native_discovery="verified" if marketplace_registered else "unverified",
        )


_MINDIE_MARKETPLACE = "mindie-agent-marketplace"
_MINDIE_PLUGIN_ID = f"mindie-agent@{_MINDIE_MARKETPLACE}"


def _run_host_plugin(
    binary: Path, args: tuple[str, ...], *, cwd: Path, deadline: Deadline,
    env: tuple[tuple[str, str], ...] = (),
) -> bytes:
    result = run_owned(ProcessSpec(
        argv=(str(binary), "plugin", *args), cwd=cwd, env_overrides=env,
        deadline=deadline, max_capture_bytes=256 * 1024,
    ))
    if result.outcome is not OutcomeState.SUCCEEDED:
        detail = (result.stderr or result.stdout).decode("utf-8", "replace").strip()
        operation = " ".join(("plugin", *args))
        raise PreconditionError(
            "HOST_PLUGIN_COMMAND_FAILED", f"{binary.name} {operation} failed (exit={result.exit_code}): {detail}",
            "Check the native host command output and retry registration.",
        )
    return result.stdout


class ClaudeCodeHostInstaller(_BaseHostInstaller):
    """Register the user-scoped Claude marketplace plugin and its native MCP and skills."""

    _host_id: HostId = "cc"
    _hooks_count: int = 0

    def _claude_json_path(self, config_dir: Path) -> Path:
        if os.environ.get("CLAUDE_CONFIG_DIR", "").strip():
            return config_dir / ".claude.json"
        return Path.home() / ".claude.json"

    def plan(
        self, detection: HostDetection, *, shim_path: Path, signed_python: Path, surface: str = "all",
    ) -> HostInstallPlan:
        plan = super().plan(detection, shim_path=shim_path, signed_python=signed_python, surface=surface)
        cfg = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle = self._plugin_bundle_root(cfg)
        return replace(
            plan, target_paths=(bundle / ".mcp.json", bundle / ".claude-plugin" / "marketplace.json", *plan.target_paths[1:]),
            missing_binary="claude" if detection.binary_path is None else None,
            actions=(
                plan.actions[0], f"claude_plugin_validate:{bundle}", f"claude_marketplace_add:{bundle}",
                f"claude_plugin_install:{_MINDIE_PLUGIN_ID}", "reconcile_loose_mcp_and_skills",
            ),
        )

    def _marketplace_source(self, cfg: Path) -> Path | None:
        path = cfg / "plugins" / "known_marketplaces.json"
        registry, error = _read_json_safe(path)
        if registry is None and error == "missing":
            return None
        if registry is None:
            raise ValueError(f"Claude marketplace registry is unreadable: {error}")
        if _MINDIE_MARKETPLACE not in registry:
            return None
        source = _json_object(_json_object(registry[_MINDIE_MARKETPLACE]).get("source"))
        path_value = source.get("path")
        if source.get("source") != "directory" or not isinstance(path_value, str):
            raise ValueError(f"Claude marketplace {_MINDIE_MARKETPLACE} belongs to another source.")
        return Path(path_value)

    @staticmethod
    def _installed_plugins(cfg: Path) -> dict[str, Any]:
        path = cfg / "plugins" / "installed_plugins.json"
        registry, error = _read_json_safe(path)
        if registry is None and error == "missing":
            return {}
        if registry is None:
            raise ValueError(f"Claude installed plugin registry is unreadable: {error}")
        return _json_object(registry.get("plugins"))

    @staticmethod
    def _user_record(cfg: Path) -> dict[str, Any] | None:
        rows = ClaudeCodeHostInstaller._installed_plugins(cfg).get(_MINDIE_PLUGIN_ID, [])
        if not isinstance(rows, list):
            raise ValueError(f"Invalid Claude registration for {_MINDIE_PLUGIN_ID}.")
        user_rows = [row for row in rows if _json_object(row).get("scope") == "user"]
        if len(user_rows) > 1:
            raise ValueError(f"Duplicate Claude user registration for {_MINDIE_PLUGIN_ID}.")
        return user_rows[0] if user_rows else None

    @staticmethod
    def _cache_root(cfg: Path) -> Path:
        return cfg / "plugins" / "cache" / _MINDIE_MARKETPLACE / "mindie-agent"

    def _managed_cache(self, cfg: Path, record: Mapping[str, Any], bundle: Path) -> Path:
        cache_path = record.get("installPath")
        cache_root = self._cache_root(cfg)
        if isinstance(cache_path, str):
            cache = Path(cache_path).resolve()
            if cache == bundle.resolve() or cache.parent == cache_root.resolve():
                return cache
        raise ValueError(f"Claude plugin {_MINDIE_PLUGIN_ID} uses an unexpected install path.")

    @staticmethod
    def _plugin_command(binary: Path, cfg: Path, deadline: Deadline, *args: str) -> bytes:
        env = (("CLAUDE_CONFIG_DIR", str(cfg)),) if os.environ.get("CLAUDE_CONFIG_DIR", "").strip() else ()
        return _run_host_plugin(binary, args, cwd=cfg, deadline=deadline, env=env)

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        binary = self._find_binary()
        if binary is None:
            return HostInstallReceipt(
                self._host_id, OutcomeState.FAILED, (), False,
                "claude binary not found on PATH. Install Claude Code and re-run `mindie-agent install --host cc`.",
            )
        cfg = self._config_dir().resolve()
        bundle_root = self._plugin_bundle_root(cfg)
        writer = _TransactionalWriter()
        try:
            source = self._marketplace_source(cfg)
            if source is not None and source.resolve() != bundle_root.resolve():
                raise ValueError(f"Claude marketplace {_MINDIE_MARKETPLACE} already points to {source}.")
            record = self._user_record(cfg)
            if record is not None and source is None:
                raise ValueError(f"Claude plugin {_MINDIE_PLUGIN_ID} has no managed marketplace source.")
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            cache = self._managed_cache(cfg, record, bundle_root) if record is not None else None
            reinstall = cache is not None and any(
                not (target := cache / rel).is_file() or target.read_bytes() != content.encode("utf-8")
                for rel, content in bundle.items()
            )
            _write_compiled_bundle(bundle, bundle_root, writer)
            self._plugin_command(binary, cfg, deadline, "validate", str(bundle_root))
            for path in (
                cfg / "plugins" / "known_marketplaces.json", cfg / "plugins" / "installed_plugins.json",
                cfg / "settings.json", self._claude_json_path(cfg), cfg / "mcp.json",
            ):
                writer.snapshot(path)
            if source is None:
                self._plugin_command(binary, cfg, deadline, "marketplace", "add", str(bundle_root))
            if reinstall:
                for path in cache.rglob("*"):
                    if path.is_file():
                        writer.snapshot(path)
                self._plugin_command(binary, cfg, deadline, "uninstall", "--scope", "user", _MINDIE_PLUGIN_ID)
            if record is None or reinstall:
                self._plugin_command(binary, cfg, deadline, "install", "--scope", "user", _MINDIE_PLUGIN_ID)
            else:
                settings, _ = _read_json_safe(cfg / "settings.json")
                if settings is None or _json_object(settings.get("enabledPlugins")).get(_MINDIE_PLUGIN_ID) is not True:
                    self._plugin_command(binary, cfg, deadline, "enable", "--scope", "user", _MINDIE_PLUGIN_ID)

            native = json.loads(self._plugin_command(binary, cfg, deadline, "list", "--json"))
            if not isinstance(native, list) or not any(
                _json_object(row).get("id") == _MINDIE_PLUGIN_ID and row.get("scope") == "user"
                and row.get("enabled") is True and row.get("version") == ssot.package.version
                for row in native
            ):
                raise ValueError(f"Claude did not report {_MINDIE_PLUGIN_ID} installed and enabled for the user.")
            touched = _unmerge_mcp_json(self._claude_json_path(cfg))
            touched.extend(_unmerge_mcp_json(cfg / "mcp.json"))
            touched.extend(_remove_native_skills(cfg / "skills"))
            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                raise ValueError(health.details)
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))
        return HostInstallReceipt(
            self._host_id, OutcomeState.SUCCEEDED, (*writer.written_paths, *touched), True,
            f"Registered and enabled Claude plugin {_MINDIE_PLUGIN_ID} (1 MCP, 2 skills, 0 hooks).",
            native_discovery="verified",
        )

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle = self._plugin_bundle_root(cfg)
        touched: list[Path] = []
        try:
            source = self._marketplace_source(cfg)
            managed_source = source is not None and source.resolve() == bundle.resolve()
            if managed_source or source is None:
                cache_root = self._cache_root(cfg)
                if cache_root.parent.resolve() != cfg.resolve() / "plugins" / "cache" / _MINDIE_MARKETPLACE:
                    raise ValueError(f"Claude plugin cache has a redirected parent: {cache_root.parent}")
                record = self._user_record(cfg)
                if record is not None:
                    self._managed_cache(cfg, record, bundle)
                if not dry_run and (managed_source or record is not None):
                    binary = detection.binary_path
                    if binary is None:
                        raise ValueError("claude binary not found. Restore Claude Code to remove its managed plugin.")
                    deadline = Deadline.from_timeout(30.0)
                    if record is not None:
                        self._plugin_command(binary, cfg, deadline, "uninstall", "--scope", "user", _MINDIE_PLUGIN_ID)
                        touched.append(cfg / "plugins" / "installed_plugins.json")
                    if managed_source and not any(
                        key.endswith(f"@{_MINDIE_MARKETPLACE}") and rows
                        for key, rows in self._installed_plugins(cfg).items()
                    ):
                        self._plugin_command(binary, cfg, deadline, "marketplace", "remove", _MINDIE_MARKETPLACE)
                installed = self._installed_plugins(cfg)
                if not dry_run and record is not None and self._user_record(cfg) is not None:
                    raise ValueError(f"Claude did not remove the user registration for {_MINDIE_PLUGIN_ID}.")
                if any(
                    key.endswith(f"@{_MINDIE_MARKETPLACE}") and any(not dry_run or row != record for row in rows)
                    for key, rows in installed.items()
                ):
                    return HostInstallReceipt(
                        self._host_id, OutcomeState.SUCCEEDED, tuple(touched), True,
                        "The Claude marketplace still serves other registrations.",
                    )
                if managed_source:
                    touched.append(cfg / "plugins" / "known_marketplaces.json")
                touched.extend(_remove_tree_safe(cache_root, dry_run=dry_run))
            touched.extend(_unmerge_mcp_json(self._claude_json_path(cfg), dry_run=dry_run))
            touched.extend(_unmerge_mcp_json(cfg / "mcp.json", dry_run=dry_run))
            touched.extend(_remove_tree_safe(bundle, dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg / "skills", dry_run=dry_run))
        except TimeoutError:
            raise
        except (OSError, PreconditionError, ValueError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))
        return HostInstallReceipt(
            self._host_id, OutcomeState.SUCCEEDED, tuple(touched), True, "Uninstalled Claude Code MindIE integration.",
        )

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle = self._plugin_bundle_root(cfg)
        loose_mcp = _mcp_json_has_mindie(self._claude_json_path(cfg)) or _mcp_json_has_mindie(cfg / "mcp.json")
        loose_skills = _has_any_native_skill(cfg / "skills")
        repair = "Run `mindie-agent install --host cc`."
        try:
            source = self._marketplace_source(cfg)
            record = self._user_record(cfg)
            if record is None and not (bundle.exists() or loose_mcp or loose_skills):
                return HostHealthItem(self._host_id, "not_installed", "Claude MindIE plugin is absent.")
            if source is None or source.resolve() != bundle.resolve() or record is None:
                raise ValueError(f"Claude plugin {_MINDIE_PLUGIN_ID} is missing its managed marketplace or user registration.")
            settings = _required_native_json(cfg / "settings.json")
            if _json_object(settings.get("enabledPlugins")).get(_MINDIE_PLUGIN_ID) is not True:
                raise ValueError(f"Claude plugin {_MINDIE_PLUGIN_ID} is disabled.")
            cache = self._managed_cache(cfg, record, bundle)
            if loose_mcp or loose_skills:
                raise ValueError("Claude has duplicate loose MindIE MCP or skill registrations.")
            if (cache / "hooks" / "hooks.json").exists() or (cache / "hooks.json").exists():
                raise ValueError("Claude plugin must have zero hooks.")
            if not all((cache / "skills" / name / "SKILL.md").is_file() for name in _ALL_SKILL_NAMES):
                raise ValueError("Claude plugin is missing MindIE skills.")
            srv = _registered_server(_required_native_json(cache / ".mcp.json").get("mcpServers"), "mindie-agent")
            if srv.get("timeout") != EXPECTED_TOOL_TIMEOUT_MS:
                raise ValueError("Claude MindIE MCP timeout must be 660000 ms.")
        except TimeoutError:
            raise
        except (OSError, ValueError, PreconditionError) as exc:
            return HostHealthItem(self._host_id, "misconfigured", str(exc), remediation=repair)
        status, detail = _check_command_health(
            srv.get("command"), srv.get("args"), host_id=self._host_id, platform_kind=self._platform(),
        )
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail, remediation=repair)
        return HostHealthItem(
            self._host_id, "healthy", f"Claude plugin {_MINDIE_PLUGIN_ID} is enabled (1 MCP, 2 skills, 0 hooks).",
            native_discovery="verified",
        )


class AntigravityHostInstaller(_BaseHostInstaller):
    """Google Antigravity (`agy`) driver: absolute non-generational path, 2 skills, `disable-slash-command: true`, 0 hooks."""

    _host_id: HostId = "agy"
    _hooks_count: int = 0

    def _mcp_config_path(self, config_dir: Path) -> Path:
        return self._plugin_bundle_root(config_dir) / "mcp_config.json"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
            force_abs=True,
        )
        mcp_cfg = self._mcp_config_path(cfg_dir)
        skill = self._skill_target_path(cfg_dir)
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(self._plugin_bundle_root(cfg_dir) / "plugin.json", mcp_cfg, skill),
            mcp_command=cmd,
            hooks_count=0,
            skill_path=skill,
            actions=(f"write_agy_plugin:{self._plugin_bundle_root(cfg_dir)}",),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        writer = _TransactionalWriter()
        try:
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            _write_compiled_bundle(bundle, cfg_dir, writer)
            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                writer.rollback()
                return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, health.details)
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                "Configured AGY plugin & 2 skills with absolute non-generational entry (0 hooks).",
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        touched: list[Path] = []
        try:
            touched.extend(_unmerge_mcp_json(cfg_dir / "mcp_config.json", dry_run=dry_run))
            touched.extend(_remove_tree_safe(cfg_dir / "plugins" / "mindie-agent", dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg_dir / "skills", dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled Antigravity MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle_root = self._plugin_bundle_root(cfg_dir)
        plugin_mcp = self._mcp_config_path(cfg_dir)
        has_any = (
            os.path.lexists(to_win_extended_path(bundle_root))
            or _mcp_json_has_mindie(cfg_dir / "mcp_config.json")
            or _has_any_native_skill(cfg_dir / "skills")
        )
        if not has_any:
            return HostHealthItem(
                self._host_id,
                "not_installed",
                "Antigravity MindIE plugin is absent.",
                remediation="Run `mindie-agent install --host agy`.",
            )
        manifest, _err = _read_json_safe(bundle_root / "plugin.json")
        if (
            manifest is None
            or manifest.get("name") != "mindie-agent"
            or manifest.get("logo") != "assets/logo.svg"
            or not (bundle_root / "assets" / "logo.svg").is_file()
        ):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"agy plugin manifest or logo invalid: {bundle_root}",
                remediation="Re-run `mindie-agent install --host agy`.",
            )
        if not all((bundle_root / "skills" / name / "SKILL.md").is_file() for name in _ALL_SKILL_NAMES):
            return HostHealthItem(self._host_id, "misconfigured", "agy plugin bundle is missing skills")
        doc, err = _read_json_safe(plugin_mcp)
        if doc is None:
            return HostHealthItem(self._host_id, "misconfigured", f"agy mcp_config.json invalid: {err}")
        srv = _json_object(_json_object(doc.get("mcpServers")).get("mindie-agent"))
        if not srv:
            return HostHealthItem(self._host_id, "misconfigured", "agy mcp_config.json missing mindie-agent")
        cmd = srv.get("command")
        if not isinstance(cmd, str) or not Path(cmd).is_absolute():
            return HostHealthItem(self._host_id, "misconfigured", f"agy command must be absolute path, got {cmd!r}")
        status, detail = _check_command_health(cmd, srv.get("args"), host_id="agy", platform_kind=self._platform())
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail)
        return HostHealthItem(self._host_id, "healthy", "agy plugin bundle configured (absolute entry, 2 skills, 0 hooks).")


_DSH_PATCH_START = "# mindie-agent:start"
_DSH_PATCH_END = "# mindie-agent:end"
_DSH_MINDIE_IDS: frozenset[str] = frozenset({"mindie-agent-skill", "mindie-agent-host"})
_DSH_ALLOWED_PATCH_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "name",
        "config",
        "inject",
        "disabled",
        "delete",
        "update",
        "replace",
        "remove",
        "move",
        "before",
        "after",
    }
)
_DSH_SILENT_CATCH_RE = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*(?:return\s*;?)?\s*\}")
_DSH_SILENT_PROMISE_CATCH_RE = re.compile(
    r"\.catch\s*\(\s*(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>\s*\{\s*\}\s*\)"
)


class _JsExpr(str):
    """Sentinel string preserving Cordis YAML `!!js` scalar tags across load/dump round-trips."""


def _load_dsh_cordis_yaml(text: str) -> Any:
    """Safely parse DSH Cordis YAML preserving `!!js` tagged scalars without executing code."""
    import yaml

    class _CordisSafeLoader(yaml.SafeLoader):
        pass

    def _construct_js(loader: Any, node: Any) -> _JsExpr:
        return _JsExpr(loader.construct_scalar(node))

    _CordisSafeLoader.add_constructor("tag:yaml.org,2002:js", _construct_js)
    _CordisSafeLoader.add_constructor("!js", _construct_js)
    try:
        return yaml.load(text, Loader=_CordisSafeLoader)
    except yaml.YAMLError as exc:
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Invalid DSH cordis.patch.yml YAML: {exc}",
            "Fix YAML syntax in cordis.patch.yml before reinstalling.",
        ) from exc


def _dump_dsh_cordis_yaml(doc: Any) -> str:
    """Serialize DSH Cordis YAML preserving `!!js` scalar tags cleanly."""
    import yaml

    class _CordisSafeDumper(yaml.SafeDumper):
        pass

    def _represent_js(dumper: Any, data: _JsExpr) -> Any:
        style = ">" if "\n" in str(data) else None
        return dumper.represent_scalar("tag:yaml.org,2002:js", str(data), style=style)

    _CordisSafeDumper.add_representer(_JsExpr, _represent_js)
    dumped = yaml.dump(doc, Dumper=_CordisSafeDumper, sort_keys=False, allow_unicode=True)
    return dumped if dumped.endswith("\n") else dumped + "\n"


def _strip_mindie_from_dsh_doc(doc: Any) -> Any:
    """Remove only MindIE-managed insert/plugins entries from parsed DSH Cordis YAML (list or mapping)."""
    if isinstance(doc, list):
        kept_blocks: list[Any] = []
        for item in doc:
            if isinstance(item, dict) and isinstance(item.get("insert"), list):
                kept_ins = [
                    e
                    for e in item["insert"]
                    if not (isinstance(e, dict) and e.get("id") in _DSH_MINDIE_IDS)
                ]
                new_item = dict(item)
                if kept_ins:
                    new_item["insert"] = kept_ins
                    kept_blocks.append(new_item)
                else:
                    new_item.pop("insert", None)
                    if new_item:
                        kept_blocks.append(new_item)
            else:
                kept_blocks.append(item)
        return kept_blocks
    if isinstance(doc, dict):
        new_doc = dict(doc)
        for list_key in ("insert", "plugins"):
            if isinstance(new_doc.get(list_key), list):
                kept_items = [
                    e
                    for e in new_doc[list_key]
                    if not (isinstance(e, dict) and e.get("id") in _DSH_MINDIE_IDS)
                ]
                if kept_items:
                    new_doc[list_key] = kept_items
                else:
                    new_doc.pop(list_key, None)
        return new_doc
    return doc


def _migrate_dsh_mapping_to_patch_list(doc: Mapping[str, Any]) -> list[Any]:
    """Deterministically migrate a legacy top-level DSH YAML mapping into a Cordis top-level array."""
    migrated_inserts: list[Any] = []
    for list_key in ("plugins", "insert"):
        if list_key in doc:
            raw_val = doc[list_key]
            if raw_val is None:
                continue
            if isinstance(raw_val, list):
                migrated_inserts.extend(raw_val)
            elif list_key == "plugins" and isinstance(raw_val, dict):
                for plugin_id, plugin_cfg in raw_val.items():
                    if str(plugin_id) in _DSH_MINDIE_IDS:
                        continue
                    item: dict[str, Any] = {"id": str(plugin_id), "name": str(plugin_id)}
                    if isinstance(plugin_cfg, dict):
                        for k, v in plugin_cfg.items():
                            if k == "name" and isinstance(v, str) and v.strip():
                                item["name"] = v
                            elif k != "id":
                                item.setdefault("config", {})[k] = v
                    elif plugin_cfg is not None:
                        item["config"] = {"value": plugin_cfg}
                    migrated_inserts.append(item)
            else:
                raise PreconditionError(
                    "HOST_CONFIG_CORRUPT",
                    f"DSH cordis.patch.yml mapping key {list_key!r} must be a list, got {type(raw_val).__name__}.",
                    "Convert cordis.patch.yml to a top-level YAML array of Cordis patch blocks.",
                )

    remaining = {k: v for k, v in doc.items() if k not in ("plugins", "insert")}
    unknown_keys = sorted(str(k) for k in remaining if k not in _DSH_ALLOWED_PATCH_KEYS)
    if unknown_keys:
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Unsupported top-level mapping keys in DSH cordis.patch.yml: {unknown_keys}",
            "Convert cordis.patch.yml to a top-level YAML array (Cordis patchList).",
        )

    blocks: list[Any] = []
    if migrated_inserts:
        blocks.append({"insert": migrated_inserts})
    if remaining:
        blocks.append(dict(remaining))
    return blocks


def _resolve_dsh_host_entry_path(entry_ref: Any, bundle_root: Path) -> Path | None:
    """Resolve a DSH `mindie-agent-host` `name` (`file://` URI or relative path) to a local file Path."""
    if not isinstance(entry_ref, str):
        return None
    ref = entry_ref.strip()
    if not ref:
        return None
    if ref.startswith("file://"):
        parsed_uri = urllib.parse.urlparse(ref)
        raw_path = (
            f"//{parsed_uri.netloc}{parsed_uri.path}"
            if parsed_uri.netloc and parsed_uri.netloc.lower() != "localhost"
            else parsed_uri.path
        )
        local_path = urllib.request.url2pathname(raw_path)
        return Path(local_path) if local_path else None
    if ref.startswith("./") or ref.startswith("../") or "/" in ref or "\\" in ref:
        cand = Path(ref)
        return cand if cand.is_absolute() else (bundle_root / cand)
    return None


def _dsh_patch_has_mindie_marker(patch_txt: str) -> bool:
    """Return True if a DSH `cordis.patch.yml` contains MindIE-Agent managed markers."""
    return (
        _DSH_PATCH_START in patch_txt
        or _DSH_PATCH_END in patch_txt
        or "mindie-agent" in patch_txt
    )


def _merge_dsh_profile_patch(existing_text: str | None, patch_body: str) -> str:
    """Structurally merge MindIE-Agent Cordis patch into top-level array `cordis.patch.yml` (migrating legacy maps)."""
    if existing_text is not None:
        existing_text = existing_text.lstrip("\ufeff")
    patch_items = _load_dsh_cordis_yaml(patch_body)
    if not isinstance(patch_items, list):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            "Rendered MindIE DSH Cordis patch is not a YAML list.",
            "Recompile plugins/ssot.yaml.",
        )

    if existing_text is None or not existing_text.strip():
        result = _dump_dsh_cordis_yaml(patch_items)
        reparsed = _load_dsh_cordis_yaml(result)
        if not isinstance(reparsed, list):
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                "Serialized DSH cordis.patch.yml is not a top-level YAML array.",
                "Inspect cordis.patch.yml.",
            )
        return result

    existing_doc = _load_dsh_cordis_yaml(existing_text)
    if existing_doc is None:
        result = _dump_dsh_cordis_yaml(patch_items)
        reparsed = _load_dsh_cordis_yaml(result)
        if not isinstance(reparsed, list):
            raise PreconditionError(
                "HOST_CONFIG_CORRUPT",
                "Serialized DSH cordis.patch.yml is not a top-level YAML array.",
                "Inspect cordis.patch.yml.",
            )
        return result

    cleaned = _strip_mindie_from_dsh_doc(existing_doc)
    if isinstance(cleaned, list):
        merged_doc: list[Any] = [*cleaned, *patch_items]
    elif isinstance(cleaned, dict):
        migrated_blocks = _migrate_dsh_mapping_to_patch_list(cleaned)
        merged_doc = [*migrated_blocks, *patch_items]
    else:
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            f"Unsupported top-level YAML type in cordis.patch.yml: {type(cleaned).__name__}",
            "Ensure cordis.patch.yml is a top-level YAML array (Cordis patchList).",
        )

    result = _dump_dsh_cordis_yaml(merged_doc)
    reparsed = _load_dsh_cordis_yaml(result)
    if not isinstance(reparsed, list):
        raise PreconditionError(
            "HOST_CONFIG_CORRUPT",
            "Merged DSH cordis.patch.yml failed top-level YAML array validation.",
            "Inspect cordis.patch.yml.",
        )
    return result


class DshHostInstaller(_BaseHostInstaller):
    """DSH 0.2.0-rc.2 Cordis host driver: structural YAML merge in `profiles/<profile>/cordis.patch.yml`, `watch: false`, 0 hooks."""

    _host_id: HostId = "dsh"
    _hooks_count: int = 0

    def _default_profile_name(self) -> str:
        raw = (os.environ.get("DSH_PROFILE") or "headless").strip()
        if not raw or "/" in raw or "\\" in raw or raw in (".", "..", "desktop", "node_modules"):
            return "headless"
        return raw

    def _profile_patch_paths(self, config_dir: Path) -> tuple[Path, ...]:
        default_name = self._default_profile_name()
        names = list(dict.fromkeys(("headless", "web", default_name)))
        profiles_dir = config_dir / "profiles"
        try:
            if profiles_dir.is_dir():
                for child in sorted(profiles_dir.iterdir(), key=lambda p: p.name):
                    if (
                        child.is_dir()
                        and child.name not in ("desktop", "node_modules")
                        and child.name not in names
                    ):
                        names.append(child.name)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("dsh_profiles_scan_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        profile_patches = tuple(profiles_dir / name / "cordis.patch.yml" for name in names)
        root_patch = config_dir / "cordis.patch.yml"
        return (*profile_patches, root_patch) if root_patch.is_file() else profile_patches

    def _mcp_config_path(self, config_dir: Path) -> Path:
        return config_dir / "profiles" / self._default_profile_name() / "cordis.patch.yml"

    def plan(
        self, detection: HostDetection, *, shim_path: Path, signed_python: Path, surface: str = "all",
    ) -> HostInstallPlan:
        plan = super().plan(detection, shim_path=shim_path, signed_python=signed_python, surface=surface)
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        profiles = self._profile_patch_paths(cfg_dir)
        return replace(
            plan, target_paths=(*profiles, *plan.target_paths[1:]),
            actions=(plan.actions[0], *(f"register_mcp:{path}" for path in profiles)),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        writer = _TransactionalWriter()
        try:
            from mindie_agent.install.plugins_gen import _render_dsh_cordis_patch_yml

            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            bundle_root = self._plugin_bundle_root(cfg_dir)
            _write_compiled_bundle(bundle, bundle_root, writer)

            entry_uri = (bundle_root / "index.mjs").resolve().as_uri()
            skills_dir = str((bundle_root / "skills").resolve())
            profile_patch_body = _render_dsh_cordis_patch_yml(
                ssot,
                ssot.hosts[self._host_id],
                entry_ref=entry_uri,
                skills_dir=skills_dir,
            )
            for profile_patch in self._profile_patch_paths(cfg_dir):
                prior_text: str | None = None
                if profile_patch.is_file():
                    prior_text = profile_patch.read_text(encoding="utf-8-sig")
                merged = _merge_dsh_profile_patch(prior_text, profile_patch_body)
                writer.write_text(profile_patch, merged)

            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy" or health.unregistered_profiles:
                writer.rollback()
                return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, health.details)
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                "Configured DSH Cordis profile patch & 3-skill mount (watch=false, 0 hooks).",
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        touched: list[Path] = []
        try:
            for profile_patch in self._profile_patch_paths(cfg_dir):
                if not profile_patch.is_file():
                    continue
                prior_txt = profile_patch.read_text(encoding="utf-8-sig")
                if not _dsh_patch_has_mindie_marker(prior_txt):
                    continue
                parsed = _load_dsh_cordis_yaml(prior_txt)
                cleaned = _strip_mindie_from_dsh_doc(parsed)
                if isinstance(cleaned, dict):
                    cleaned = _migrate_dsh_mapping_to_patch_list(cleaned)
                new_txt = _dump_dsh_cordis_yaml(cleaned) if cleaned else "[]\n"
                _load_dsh_cordis_yaml(new_txt)
                if not dry_run:
                    atomic_write_text(profile_patch, new_txt)
                touched.append(profile_patch)
            touched.extend(_remove_tree_safe(self._plugin_bundle_root(cfg_dir), dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled DSH MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle_root = self._plugin_bundle_root(cfg_dir)
        entry_path = bundle_root / "index.mjs"
        profile_patches = self._profile_patch_paths(cfg_dir)
        unregistered: list[str] = []
        registered = 0
        has_bundle = os.path.lexists(to_win_extended_path(bundle_root))
        for p_path in profile_patches:
            name = p_path.parent.name
            if not p_path.is_file():
                unregistered.append(name)
                continue
            try:
                p_txt = p_path.read_text(encoding="utf-8-sig")
                if not has_bundle and not _dsh_patch_has_mindie_marker(p_txt):
                    continue
                parsed_patch = _load_dsh_cordis_yaml(p_txt)
            except TimeoutError:
                raise
            except (OSError, UnicodeDecodeError, PreconditionError) as exc:
                return HostHealthItem(self._host_id, "misconfigured", f"dsh profile {name}: {exc}")
            if not isinstance(parsed_patch, list):
                return HostHealthItem(
                    self._host_id, "misconfigured",
                    f"dsh cordis.patch.yml ({name}) must be a top-level YAML array (Cordis patchList)",
                    remediation="Re-run `mindie-agent install --host dsh`.",
                )
            if not parsed_patch:
                unregistered.append(name)
                continue
            insert_entries: list[dict[str, Any]] = []
            for blk in parsed_patch:
                if isinstance(blk, dict) and isinstance(blk.get("insert"), list):
                    insert_entries.extend(e for e in blk["insert"] if isinstance(e, dict))

            skills = [entry for entry in insert_entries if entry.get("id") == "mindie-agent-skill"]
            host_entries = [entry for entry in insert_entries if entry.get("id") == "mindie-agent-host"]
            if len(skills) != 1 or len(host_entries) != 1:
                return HostHealthItem(
                    self._host_id,
                    "misconfigured",
                    f"{p_path} must register exactly one MindIE host entry and one skill mount",
                    remediation="Re-run `mindie-agent install --host dsh`.",
                )
            [skill_entry] = skills
            [host_entry] = host_entries
            entry_ref = _resolve_dsh_host_entry_path(host_entry.get("name"), bundle_root)
            if entry_ref is None or path_identity(entry_ref) != path_identity(entry_path):
                return HostHealthItem(
                    self._host_id, "misconfigured",
                    f"{p_path} must reference the canonical DSH plugin path {entry_path}",
                )
            if skill_entry.get("name") != "@deepseek-ai/dsh-skill-filesystem":
                return HostHealthItem(
                    self._host_id,
                    "misconfigured",
                    "dsh cordis.patch.yml must mount @deepseek-ai/dsh-skill-filesystem",
                    remediation="Re-run `mindie-agent install --host dsh`.",
                )
            s_cfg = skill_entry.get("config")
            if not isinstance(s_cfg, dict) or s_cfg.get("watch") is not False:
                return HostHealthItem(
                    self._host_id,
                    "misconfigured",
                    "dsh cordis.patch.yml must set watch: false",
                    remediation="Re-run `mindie-agent install --host dsh`.",
                )
            mount_dirs = s_cfg.get("customSkillDirs")
            expected_skills = (bundle_root / "skills").resolve()
            if mount_dirs != [str(expected_skills)] or not expected_skills.is_dir():
                return HostHealthItem(self._host_id, "misconfigured", f"{p_path} has an invalid MindIE skill mount")
            registered += 1

        if not registered and not has_bundle:
            return HostHealthItem(
                self._host_id, "not_installed", "DSH MindIE plugin is absent.",
                remediation="Run `mindie-agent install --host dsh`.",
            )
        if not registered:
            return HostHealthItem(
                self._host_id, "misconfigured", "No DSH profile registers the MindIE plugin.",
                remediation="Run `mindie-agent install --host dsh`.",
                unregistered_profiles=tuple(unregistered),
            )
        if entry_path.is_symlink():
            return HostHealthItem(self._host_id, "misconfigured", f"DSH plugin entry is redirected: {entry_path}")
        try:
            entry_txt = entry_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"dsh plugin unreadable: {exc}",
                remediation="Re-run `mindie-agent install --host dsh`.",
            )

        if "ctx.mcp.register" in entry_txt:
            return HostHealthItem(self._host_id, "misconfigured", "dsh index.mjs calls nonexistent ctx.mcp.register")
        if "@deepseek-ai/dsh-mcp-client" not in entry_txt and "mcpPluginUrl" not in entry_txt:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "dsh index.mjs missing @deepseek-ai/dsh-mcp-client wiring",
            )
        apply_match = re.search(r"\bfunction\s+apply\s*\(", entry_txt)
        apply_body = entry_txt[apply_match.start() :] if apply_match is not None else entry_txt
        if _DSH_SILENT_CATCH_RE.search(apply_body) or _DSH_SILENT_PROMISE_CATCH_RE.search(apply_body):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "dsh index.mjs silently swallows activation/import errors",
                remediation="Re-run `mindie-agent install --host dsh`.",
            )
        if "/runtimes/" in entry_txt or "/generations/" in entry_txt:
            return HostHealthItem(self._host_id, "stale_pointer", "dsh index.mjs contains generational path")
        try:
            command, args = _dsh_registered_command(entry_txt)
        except ValueError as exc:
            return HostHealthItem(self._host_id, "misconfigured", str(exc))
        status, detail = _check_command_health(command, args, host_id=self._host_id, platform_kind=self._platform())
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail)

        detail = "dsh configured (Cordis array patch, dsh-mcp-client, dsh-skill-filesystem, watch=false, 0 hooks)."
        if unregistered:
            detail += f" Unregistered profiles: {', '.join(unregistered)}."
        return HostHealthItem(
            self._host_id, "healthy", detail,
            remediation="Run `mindie-agent install --host dsh`." if unregistered else None,
            unregistered_profiles=tuple(unregistered),
        )


class KimiHostInstaller(_BaseHostInstaller):
    """Kimi Code driver: atomic `<KIMI_CODE_HOME>/mcp.json` + 2 `skills/` registration (0 kimi web spawn)."""

    _host_id: HostId = "kimi"
    _hooks_count: int = 0

    def _find_binary(self) -> Path | None:
        found = super()._find_binary()
        if found is not None:
            return found
        plat = self._platform()
        names = ("kimi.exe", "kimi") if plat is PlatformKind.WIN32 else ("kimi",)
        cand_dirs = dict.fromkeys((self._config_dir() / "bin", Path.home() / ".kimi-code" / "bin"))
        for cand_dir in cand_dirs:
            for name in names:
                cand = cand_dir / name
                if _is_native_executable(cand, plat):
                    return cand
        return None

    def _plugin_dir(self) -> Path:
        return resolve_data_home() / "plugins" / "kimi"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
            force_abs=True,
        )
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        mcp_json_path = cfg_dir / "mcp.json"
        skill_path = cfg_dir / "skills" / "mindie-agent" / "SKILL.md"
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(mcp_json_path, skill_path),
            mcp_command=cmd,
            hooks_count=0,
            skill_path=skill_path,
            actions=(
                f"merge_kimi_mcp_json:{mcp_json_path}",
                f"write_kimi_skills:{cfg_dir / 'skills'}",
            ),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        mcp_json_path = cfg_dir / "mcp.json"
        plugin_dir = self._plugin_dir()
        writer = _TransactionalWriter()
        try:
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            _write_compiled_bundle(bundle, plugin_dir, writer)
            manifest = json.loads(bundle["kimi.plugin.json"])
            srv_entry = dict(manifest["mcpServers"][ssot.mcp.server_name])
            srv_entry.pop("envVars", None)
            srv_entry.pop("env_vars", None)
            _merge_mcp_json(mcp_json_path, ssot.mcp.server_name, srv_entry, writer)
            _copy_native_skills(bundle, cfg_dir / "skills", writer)

            base_url = os.environ.get("MINDIE_KIMI_WEB_URL") or None
            if base_url:
                register_kimi_via_loopback(
                    plugin_dir,
                    manifest,
                    kimi_binary=self._find_binary(),
                    deadline=deadline,
                    base_url=base_url,
                )
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                f"Registered Kimi MCP in {mcp_json_path} and 2 skills in {cfg_dir / 'skills'} (660000ms MCP, 0 hooks).",
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, urllib.error.URLError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        touched: list[Path] = []
        try:
            touched.extend(_unmerge_mcp_json(cfg_dir / "mcp.json", dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg_dir / "skills", dry_run=dry_run))
            touched.extend(_remove_tree_safe(self._plugin_dir(), dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled Kimi MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        mcp_json_path = cfg_dir / "mcp.json"
        plugin_dir = self._plugin_dir()
        doc, err = _read_json_safe(mcp_json_path)
        servers = _json_object((doc or {}).get("mcpServers"))
        has_native = "mindie-agent" in servers
        has_artifacts = os.path.lexists(to_win_extended_path(plugin_dir)) or _has_any_native_skill(cfg_dir / "skills")
        if not has_native and not has_artifacts and err in (None, "missing"):
            return HostHealthItem(
                self._host_id, "not_installed", "Kimi MindIE registration is absent.",
                remediation="Run `mindie-agent install --host kimi`.",
            )
        srv = servers.get("mindie-agent")
        if not isinstance(srv, dict):
            return HostHealthItem(
                self._host_id, "misconfigured",
                f"Kimi partial install: native registration missing or invalid at {mcp_json_path} ({err or 'no MindIE server object'}).",
                remediation="Re-run `mindie-agent install --host kimi`.",
            )
        status, detail = _check_command_health(
            srv.get("command"), srv.get("args"), host_id="kimi", platform_kind=self._platform()
        )
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail)
        if srv.get("toolTimeoutMs") != EXPECTED_TOOL_TIMEOUT_MS:
            return HostHealthItem(self._host_id, "misconfigured", f"kimi toolTimeoutMs={srv.get('toolTimeoutMs')} != 660000")
        return HostHealthItem(self._host_id, "healthy", f"kimi configured at {mcp_json_path} (660000ms MCP, 0 hooks).")


_ZCODE_ALLOWED_MCP_KEYS: frozenset[str] = frozenset(
    {"type", "command", "args", "cwd", "env", "enabled", "timeoutMs"}
)


class ZCodeHostInstaller(_BaseHostInstaller):
    """ZCode driver: atomic `~/.zcode/cli/config.json` (`mcp.servers`) + `~/.zcode/skills/` registration (0 hooks)."""

    _host_id: HostId = "zcode"
    _hooks_count: int = 0

    def _config_json_path(self, cfg_dir: Path) -> Path:
        return cfg_dir / "cli" / "config.json"

    def _plugin_dir(self) -> Path:
        return resolve_data_home() / "plugins" / "zcode"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
            force_abs=True,
        )
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        config_json_path = self._config_json_path(cfg_dir)
        skill_path = cfg_dir / "skills" / "mindie-agent" / "SKILL.md"
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(config_json_path, skill_path),
            mcp_command=cmd,
            hooks_count=0,
            skill_path=skill_path,
            actions=(
                f"merge_zcode_config_json:{config_json_path}",
                f"write_zcode_skills:{cfg_dir / 'skills'}",
            ),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        config_json_path = self._config_json_path(cfg_dir)
        plugin_dir = self._plugin_dir()
        writer = _TransactionalWriter()
        try:
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            _write_compiled_bundle(bundle, plugin_dir, writer)
            mcp_doc = json.loads(bundle[".mcp.json"])
            raw_srv = dict(mcp_doc["mcpServers"][ssot.mcp.server_name])
            srv_entry = {k: v for k, v in raw_srv.items() if k in _ZCODE_ALLOWED_MCP_KEYS}
            _merge_nested_mcp_servers_json(config_json_path, ssot.mcp.server_name, srv_entry, writer)
            _copy_native_skills(bundle, cfg_dir / "skills", writer)
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                (
                    f"Registered ZCode MCP in {config_json_path} and {len(_ALL_SKILL_NAMES)} skills "
                    f"in {cfg_dir / 'skills'} (660000ms MCP, 0 hooks)."
                ),
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        touched: list[Path] = []
        try:
            touched.extend(_unmerge_nested_mcp_servers_json(self._config_json_path(cfg_dir), dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg_dir / "skills", dry_run=dry_run))
            touched.extend(_remove_tree_safe(self._plugin_dir(), dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled ZCode MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        config_json_path = self._config_json_path(cfg_dir)
        plugin_dir = self._plugin_dir()
        doc, err = _read_json_safe(config_json_path)
        servers = _json_object(_json_object((doc or {}).get("mcp")).get("servers"))
        has_native = "mindie-agent" in servers
        has_artifacts = os.path.lexists(to_win_extended_path(plugin_dir)) or _has_any_native_skill(cfg_dir / "skills")
        if not has_native and not has_artifacts and err in (None, "missing"):
            return HostHealthItem(
                self._host_id,
                "not_installed",
                "ZCode MindIE registration is absent.",
                remediation="Run `mindie-agent install --host zcode`.",
            )
        srv = servers.get("mindie-agent")
        if not isinstance(srv, dict):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"ZCode partial install: native registration missing or invalid at {config_json_path} ({err or 'no MindIE server object'}).",
                remediation="Re-run `mindie-agent install --host zcode`.",
            )
        unknown_keys = sorted(set(srv.keys()) - _ZCODE_ALLOWED_MCP_KEYS)
        if unknown_keys:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"ZCode config.json has unsupported MCP keys: {', '.join(unknown_keys)}",
                remediation="Re-run `mindie-agent install --host zcode`.",
            )
        if srv.get("enabled") is False:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"ZCode MCP server mindie-agent is disabled in {config_json_path}",
                remediation="Set `enabled: true` or re-run `mindie-agent install --host zcode`.",
            )
        cmd = srv.get("command")
        if not isinstance(cmd, str) or not Path(cmd).is_absolute():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"ZCode command must be an absolute path, got {cmd!r}",
                remediation="Re-run `mindie-agent install --host zcode`.",
            )
        status, detail = _check_command_health(
            cmd, srv.get("args"), host_id="zcode", platform_kind=self._platform()
        )
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail)
        if srv.get("timeoutMs") != EXPECTED_TOOL_TIMEOUT_MS:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"zcode timeoutMs={srv.get('timeoutMs')} != 660000",
                remediation="Re-run `mindie-agent install --host zcode`.",
            )
        if not all((cfg_dir / "skills" / name / "SKILL.md").is_file() for name in _ALL_SKILL_NAMES):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"ZCode skills missing under {cfg_dir / 'skills'}",
                remediation="Re-run `mindie-agent install --host zcode`.",
            )
        return HostHealthItem(
            self._host_id,
            "healthy",
            f"zcode configured at {config_json_path} (660000ms MCP, {len(_ALL_SKILL_NAMES)} skills, 0 hooks).",
        )


WB_MARKETPLACE = "mindie-agent-marketplace"
WB_PLUGIN_ID = "mindie-agent@mindie-agent-marketplace"
WB_CONNECTOR_MARKETPLACE = "workbuddy-connector-plugins-official"
WB_CONNECTOR_ID = "mindie-agent@workbuddy-connector-plugins-official"
_WB_BUNDLE_PREFIX = "plugins/mindie-agent/"
_WB_SAFE_SEG_RE = re.compile(r"[A-Za-z0-9._+-]{1,128}")
_WB_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def _wb_safe_segment(value: str) -> bool:
    return value not in (".", "..") and _WB_SAFE_SEG_RE.fullmatch(value) is not None


def _wb_read_registry(path: Path) -> dict[str, Any]:
    doc, err = _read_json_safe(path)
    if doc is not None:
        return doc
    if err == "missing":
        return {}
    raise PreconditionError("HOST_CONFIG_CORRUPT", f"Invalid WorkBuddy registry at {path}: {err}", f"Repair {path}.")


def _wb_upsert_record(
    prior: object, path: Path, version: str, now: str, *, changed: bool,
) -> list[dict[str, Any]]:
    record = _json_object(prior[0]) if isinstance(prior, list) and prior else {}
    identity = {"scope": "user", "installPath": str(path), "version": version}
    if not changed and all(record.get(key) == value for key, value in identity.items()):
        return [record]
    return [{**record, **identity, "installedAt": record.get("installedAt", now), "lastUpdated": now}]


def _wb_without_plugin(entries: list[Any]) -> list[Any]:
    return [entry for entry in entries if _json_object(entry).get("name") != "mindie-agent"]


def _wb_discover_accounts(root: Path, settings: Mapping[str, Any]) -> dict[str, str]:
    accounts: dict[str, str] = {}
    for path in sorted((root / "plugin-account-state").glob("*.json")):
        if _wb_safe_segment(path.stem):
            state = _wb_read_registry(path)
            accounts[path.stem] = str(state.get("identityKey") or "").partition("|")[2]
    snapshot, _ = _read_json_safe(root / "storage" / "skeleton" / "account-snapshot.json")
    primary = _json_object((snapshot or {}).get("primary"))
    uid = str(primary.get("uid") or "").strip()
    if _wb_safe_segment(uid):
        accounts[uid] = str(primary.get("enterpriseId") or "").strip()
    for path in sorted((root / "connectors").glob("*/connector-states.json")):
        state, _ = _read_json_safe(path)
        uid, separator, enterprise = str((state or {}).get("accountIdentityKey") or "").partition("|")
        uid = (uid or path.parent.name).strip()
        if _wb_safe_segment(uid):
            accounts[uid] = enterprise.strip() if separator else accounts.get(uid, "")
    uid = str(_json_object(settings.get("claw")).get("legacyOwnerUid") or "").strip()
    if _wb_safe_segment(uid):
        accounts.setdefault(uid, "")
    return accounts


def _wb_activate_accounts(
    root: Path, settings: Mapping[str, Any], now: str, writer: _TransactionalWriter,
) -> None:
    for uid, enterprise in _wb_discover_accounts(root, settings).items():
        path = root / "plugin-account-state" / f"{uid}.json"
        account = _wb_read_registry(path)
        plugins = _json_object(account.get("plugins"))
        registration = _json_object(plugins.get(WB_CONNECTOR_ID))
        identity = f"{uid}|{enterprise}"
        if registration.get("enabled") is True and account.get("identityKey") == identity:
            continue
        activated = registration.get("activatedAt")
        plugins[WB_CONNECTOR_ID] = {
            "enabled": True,
            "activatedAt": activated if isinstance(activated, str) else now,
            "updatedAt": now,
        }
        account.update(version=1, identityKey=identity, plugins=plugins)
        writer.write_json(path, account)


def _wb_remove_registration(
    path: Path, field: str | None, keys: tuple[str, ...], *, dry_run: bool,
) -> list[Path]:
    doc, _ = _read_json_safe(path)
    if doc is None:
        return []
    registry = doc if field is None else _json_object(doc.get(field))
    if not any(key in registry for key in keys):
        return []
    if not dry_run:
        for key in keys:
            registry.pop(key, None)
        atomic_write_text(path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return [path]


def _wb_remove_marketplace_entry(path: Path, *, dry_run: bool) -> list[Path]:
    doc, _ = _read_json_safe(path)
    if doc is None or not isinstance(doc.get("plugins"), list):
        return []
    kept = _wb_without_plugin(doc["plugins"])
    if len(kept) == len(doc["plugins"]):
        return []
    if not dry_run:
        doc["plugins"] = kept
        atomic_write_text(path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return [path]


def _wb_cache_path(plugins: Path, marketplace: str) -> Path:
    return plugins / "cache" / marketplace / "mindie-agent"


def _wb_owned_paths(plugins: Path) -> tuple[Path, ...]:
    return (
        plugins / "marketplaces" / WB_MARKETPLACE,
        plugins / "cache" / WB_MARKETPLACE,
        _wb_cache_path(plugins, WB_CONNECTOR_MARKETPLACE),
        plugins / "marketplaces" / WB_CONNECTOR_MARKETPLACE / "connectors" / "mindie-agent",
        plugins / "mindie-agent",
    )


def _wb_has_registry_residue(root: Path, plugins: Path) -> bool:
    connector = plugins / "marketplaces" / WB_CONNECTOR_MARKETPLACE
    for catalog_root in (root, connector):
        catalog = catalog_root / ".codebuddy-plugin" / "marketplace.json"
        if _wb_remove_marketplace_entry(catalog, dry_run=True):
            return True
    return any(
        _wb_remove_registration(path, "plugins", (WB_CONNECTOR_ID,), dry_run=True)
        for path in (root / "plugin-account-state").glob("*.json")
    )


def _prune_wb_versions(cache_parent: Path, version: str) -> None:
    from packaging.version import Version

    current = Version(version)
    for sibling in sorted(cache_parent.iterdir()):
        if (
            _WB_VERSION_RE.fullmatch(sibling.name)
            and Version(sibling.name) < current
            and sibling.is_dir()
            and not sibling.is_symlink()
        ):
            _remove_tree_safe(sibling)


class WorkBuddyHostInstaller(_BaseHostInstaller):
    """WorkBuddy 5.9.3 marketplace and per-account connector registration."""

    _host_id: HostId = "wb"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        plugins = cfg_dir / "plugins"
        marketplace = plugins / "marketplaces" / WB_MARKETPLACE
        skill = self._skill_target_path(marketplace)
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(
                marketplace / ".codebuddy-plugin" / "marketplace.json",
                plugins / "known_marketplaces.json",
                plugins / "installed_plugins.json",
                cfg_dir / "settings.json",
                skill,
            ),
            mcp_command=self._build_mcp_command(shim_path=shim_path, signed_python=signed_python, surface=surface),
            hooks_count=0,
            skill_path=skill,
            actions=(f"write_wb_marketplace:{marketplace}", f"register_wb_plugin:{WB_PLUGIN_ID}"),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir().resolve()
        plugins = cfg_dir / "plugins"
        marketplace = plugins / "marketplaces" / WB_MARKETPLACE
        writer = _TransactionalWriter()
        try:
            ssot = load_ssot()
            version = ssot.package.version
            if not _wb_safe_segment(version):
                raise ValueError(f"Invalid WorkBuddy plugin version: {version!r}")
            now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            plugin_bundle = {
                rel.removeprefix(_WB_BUNDLE_PREFIX): content
                for rel, content in bundle.items() if rel.startswith(_WB_BUNDLE_PREFIX)
            }
            cache_parent = _wb_cache_path(plugins, WB_MARKETPLACE)
            _write_compiled_bundle(bundle, marketplace, writer)
            plugin_cache = cache_parent / version
            changed = any(
                not (path := plugin_cache / rel).is_file() or path.read_bytes() != content.encode("utf-8")
                for rel, content in plugin_bundle.items()
            )
            _write_compiled_bundle(plugin_bundle, plugin_cache, writer)

            known_path = plugins / "known_marketplaces.json"
            known = _wb_read_registry(known_path)
            market_registration = {
                "manifestName": WB_MARKETPLACE,
                "type": "directory",
                "source": {"source": "directory", "path": str(marketplace)},
                "installLocation": str(marketplace),
                "description": "MindIE Agent official plugin and connector marketplace for Tencent WorkBuddy",
                "autoUpdate": False,
            }
            prior_market = _json_object(known.get(WB_MARKETPLACE))
            if any(prior_market.get(key) != value for key, value in market_registration.items()):
                known[WB_MARKETPLACE] = {**prior_market, **market_registration, "lastUpdated": now}
                writer.write_json(known_path, known)

            installed_path = plugins / "installed_plugins.json"
            installed = _wb_read_registry(installed_path)
            records = _json_object(installed.get("plugins"))
            records[WB_PLUGIN_ID] = _wb_upsert_record(
                records.get(WB_PLUGIN_ID), plugin_cache, version, now, changed=changed,
            )
            settings_path = cfg_dir / "settings.json"
            settings = _wb_read_registry(settings_path)
            enabled = _json_object(settings.get("enabledPlugins"))
            enabled[WB_PLUGIN_ID] = True
            connector = plugins / "marketplaces" / WB_CONNECTOR_MARKETPLACE
            if connector.is_dir():
                connector_cache = _wb_cache_path(plugins, WB_CONNECTOR_MARKETPLACE) / version
                connector_changed = any(
                    not (path := connector_cache / rel).is_file() or path.read_bytes() != content.encode("utf-8")
                    for rel, content in plugin_bundle.items()
                )
                _write_compiled_bundle(plugin_bundle, connector / "connectors" / "mindie-agent", writer)
                _write_compiled_bundle(plugin_bundle, connector_cache, writer)
                records[WB_CONNECTOR_ID] = _wb_upsert_record(
                    records.get(WB_CONNECTOR_ID), connector_cache, version, now, changed=connector_changed,
                )
                enabled[WB_CONNECTOR_ID] = False
                self._sync_connector_catalog(connector, bundle, writer)
                _wb_activate_accounts(cfg_dir, settings, now, writer)
            installed.update(version=2, plugins=records)
            writer.write_json(installed_path, installed)
            settings["enabledPlugins"] = enabled
            writer.write_json(settings_path, settings)

            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                writer.rollback()
                return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, health.details)
            _prune_wb_versions(cache_parent, version)
            return HostInstallReceipt(
                self._host_id, OutcomeState.SUCCEEDED, writer.written_paths, True, "Registered WorkBuddy plugin."
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    @staticmethod
    def _sync_connector_catalog(
        connector: Path, bundle: Mapping[str, str], writer: _TransactionalWriter,
    ) -> None:
        catalog_key = ".codebuddy-plugin/marketplace.json"
        path = connector / catalog_key
        catalog = _wb_read_registry(path)
        entries = catalog.get("plugins", [])
        if not isinstance(entries, list):
            raise ValueError(f"WorkBuddy connector marketplace plugins must be a list: {path}")
        entry = json.loads(bundle[catalog_key])["plugins"][0]
        catalog["plugins"] = [{**entry, "source": "./connectors/mindie-agent"}, *_wb_without_plugin(entries)]
        writer.write_json(path, catalog)

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        plugins = cfg_dir / "plugins"
        connector = plugins / "marketplaces" / WB_CONNECTOR_MARKETPLACE
        keys = (WB_PLUGIN_ID, WB_CONNECTOR_ID)
        touched: list[Path] = []
        try:
            for path, field, remove_keys in (
                (plugins / "known_marketplaces.json", None, (WB_MARKETPLACE,)),
                (plugins / "installed_plugins.json", "plugins", keys),
                (cfg_dir / "settings.json", "enabledPlugins", keys),
            ):
                touched.extend(_wb_remove_registration(path, field, remove_keys, dry_run=dry_run))
            for path in sorted((cfg_dir / "plugin-account-state").glob("*.json")):
                touched.extend(_wb_remove_registration(path, "plugins", (WB_CONNECTOR_ID,), dry_run=dry_run))
            for root in (cfg_dir, connector):
                touched.extend(_wb_remove_marketplace_entry(root / ".codebuddy-plugin" / "marketplace.json", dry_run=dry_run))
            for path in _wb_owned_paths(plugins):
                touched.extend(_remove_tree_safe(path, dry_run=dry_run))
            return HostInstallReceipt(self._host_id, OutcomeState.SUCCEEDED, tuple(touched), True, "Uninstalled WorkBuddy plugin.")
        except TimeoutError:
            raise
        except OSError as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _registered_cache(self, cfg_dir: Path) -> tuple[Path | None, str | None]:
        plugins = cfg_dir / "plugins"
        known, _ = _read_json_safe(plugins / "known_marketplaces.json")
        installed, _ = _read_json_safe(plugins / "installed_plugins.json")
        settings, _ = _read_json_safe(cfg_dir / "settings.json")
        records = _json_object((installed or {}).get("plugins"))
        enabled = _json_object((settings or {}).get("enabledPlugins"))
        marketplace = plugins / "marketplaces" / WB_MARKETPLACE
        marketplace_entry = _json_object((known or {}).get(WB_MARKETPLACE))
        if (
            marketplace_entry.get("manifestName") != WB_MARKETPLACE
            or marketplace_entry.get("type") != "directory"
            or marketplace_entry.get("installLocation") != str(marketplace)
            or marketplace_entry.get("source") != {"source": "directory", "path": str(marketplace)}
        ):
            return None, "WorkBuddy known_marketplaces.json registration is invalid."
        registration = records.get(WB_PLUGIN_ID)
        if (installed or {}).get("version") != 2 or not isinstance(registration, list) or len(registration) != 1:
            return None, "WorkBuddy installed_plugins.json registration is invalid."
        if enabled.get(WB_PLUGIN_ID) is not True:
            return None, "WorkBuddy settings.json must enable the MindIE plugin."
        record = _json_object(registration[0])
        version = record.get("version")
        if not isinstance(version, str) or not _wb_safe_segment(version):
            return None, "WorkBuddy installed plugin version is invalid."
        cache = _wb_cache_path(plugins, WB_MARKETPLACE) / version
        if record.get("installPath") != str(cache) or record.get("scope") != "user" or not cache.is_dir():
            return None, "WorkBuddy installed plugin cache is missing or invalid."
        return cache, None

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = (detection.config_dir if detection.config_dir is not None else self._config_dir()).resolve()
        plugins = cfg_dir / "plugins"
        known, _ = _read_json_safe(plugins / "known_marketplaces.json")
        installed, _ = _read_json_safe(plugins / "installed_plugins.json")
        settings, _ = _read_json_safe(cfg_dir / "settings.json")
        records = _json_object((installed or {}).get("plugins"))
        enabled = _json_object((settings or {}).get("enabledPlugins"))
        if not (
            WB_MARKETPLACE in (known or {})
            or any(key in records or key in enabled for key in (WB_PLUGIN_ID, WB_CONNECTOR_ID))
            or any(os.path.lexists(to_win_extended_path(path)) for path in _wb_owned_paths(plugins))
            or _wb_has_registry_residue(cfg_dir, plugins)
        ):
            return HostHealthItem(self._host_id, "not_installed", "WorkBuddy MindIE plugin is absent.")

        cache, error = self._registered_cache(cfg_dir)
        if cache is None:
            return HostHealthItem(self._host_id, "misconfigured", error)
        marketplace = plugins / "marketplaces" / WB_MARKETPLACE
        ok, detail = verify_wb_manifest_consistency(marketplace, allow_placeholders=False)
        if not ok:
            return HostHealthItem(self._host_id, "misconfigured", detail)
        mcp, err = _read_json_safe(cache / ".mcp.json")
        if mcp is None:
            return HostHealthItem(self._host_id, "misconfigured", f"WorkBuddy cache .mcp.json invalid: {err}")
        server = _json_object(_json_object(mcp.get("mcpServers")).get("mindie-agent"))
        status, detail = _check_command_health(
            server.get("command"), server.get("args"), host_id=self._host_id, platform_kind=self._platform(),
        )
        if status != "healthy":
            return HostHealthItem(self._host_id, "misconfigured", detail)
        if server.get("timeout") != EXPECTED_TOOL_TIMEOUT_MS:
            return HostHealthItem(self._host_id, "misconfigured", "WorkBuddy cache MCP timeout must be 660000 ms.")
        if not all((cache / "skills" / name / "SKILL.md").is_file() for name in _ALL_SKILL_NAMES):
            return HostHealthItem(self._host_id, "misconfigured", "WorkBuddy cache is missing skills.")
        return HostHealthItem(self._host_id, "healthy", "WorkBuddy marketplace, cache, and settings verified.")


def _is_mindie_oc_plugin_entry(raw_entry: Any, bundle_root: Path) -> bool:
    """Return True if an `opencode.json` `plugins[]` entry refers to MindIE-Agent."""
    text = str(raw_entry).strip()
    if not text:
        return False
    norm = os.path.normcase(os.path.normpath(text))
    bundle_norm = os.path.normcase(os.path.normpath(str(bundle_root)))
    legacy_norm = os.path.normcase(os.path.normpath(str(bundle_root / "index.mjs")))
    try:
        resolved_norm = os.path.normcase(os.path.normpath(str(bundle_root.resolve())))
    except TimeoutError:
        raise
    except OSError:
        resolved_norm = bundle_norm
    if norm in (bundle_norm, resolved_norm, legacy_norm):
        return True
    posix = text.replace("\\", "/").rstrip("/")
    return posix.endswith("/mindie-agent") or posix.endswith("/mindie-agent/index.mjs")


class OpenCodeHostInstaller(_BaseHostInstaller):
    """OpenCode (`oc`) driver: latest OpenCode V2 (`mcp.servers` + `plugins` + V2 `Plugin.define`/`editor.set`) + 2 skills."""

    _host_id: HostId = "oc"
    _hooks_count: int = 0

    def _mcp_config_path(self, config_dir: Path) -> Path:
        return config_dir / "opencode.json"

    def _skill_target_path(self, config_dir: Path) -> Path:
        return config_dir / "skills" / "mindie-agent" / "SKILL.md"

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        writer = _TransactionalWriter()
        try:
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            bundle_root = self._plugin_bundle_root(cfg_dir)
            _write_compiled_bundle(bundle, bundle_root, writer)
            _copy_native_skills(bundle, cfg_dir / "skills", writer)

            cfg_path = cfg_dir / "opencode.json"
            existing, err = _read_json_safe(cfg_path)
            if existing is None and err != "missing":
                raise PreconditionError("OC_CONFIG_CORRUPT", f"Invalid {cfg_path}: {err}", "Fix opencode.json.")
            doc = dict(existing) if existing is not None else {}

            native_entry: dict[str, Any] = {
                "type": "local",
                "command": list(plan.mcp_command),
                "enabled": True,
                "timeout": EXPECTED_TOOL_TIMEOUT_MS,
                "environment": ssot.mcp.static_env_dict(),
            }
            mcp_obj = dict(doc.get("mcp")) if isinstance(doc.get("mcp"), dict) else {}
            dir_str = str(bundle_root)

            raw_plugins = list(doc.get("plugins")) if isinstance(doc.get("plugins"), list) else []
            plugins = [p for p in raw_plugins if not _is_mindie_oc_plugin_entry(p, bundle_root)]
            plugins.append(dir_str)
            doc["plugins"] = plugins

            servers_map = dict(mcp_obj["servers"]) if isinstance(mcp_obj.get("servers"), dict) else {}
            servers_map.pop("mindie_agent", None)
            servers_map[ssot.mcp.server_name] = native_entry
            mcp_obj["servers"] = servers_map
            doc["mcp"] = mcp_obj

            writer.write_text(cfg_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                writer.rollback()
                return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, health.details)
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                writer.written_paths,
                True,
                "Configured OpenCode V2 native config & 2 skills (0 hooks).",
            )
        except TimeoutError:
            writer.rollback()
            raise
        except (OSError, PreconditionError, ValueError, KeyError) as exc:
            writer.rollback()
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle_root = self._plugin_bundle_root(cfg_dir)
        touched: list[Path] = []
        try:
            cfg_path = cfg_dir / "opencode.json"
            doc, _err = _read_json_safe(cfg_path)
            if doc is not None:
                changed = False
                new_doc = dict(doc)
                if isinstance(new_doc.get("plugins"), list):
                    kept_p = [
                        p
                        for p in new_doc["plugins"]
                        if not _is_mindie_oc_plugin_entry(p, bundle_root) and "mindie-agent" not in str(p)
                    ]
                    if len(kept_p) != len(new_doc["plugins"]):
                        new_doc["plugins"] = kept_p
                        changed = True
                if isinstance(new_doc.get("mcp"), dict):
                    mcp_copy = dict(new_doc["mcp"])
                    if isinstance(mcp_copy.get("servers"), dict):
                        srv_copy = dict(mcp_copy["servers"])
                        srv_changed = False
                        for k in ("mindie-agent", "mindie_agent"):
                            if k in srv_copy:
                                srv_copy.pop(k, None)
                                srv_changed = True
                                changed = True
                        if srv_changed and not srv_copy:
                            mcp_copy.pop("servers", None)
                        else:
                            mcp_copy["servers"] = srv_copy
                    new_doc["mcp"] = mcp_copy
                if changed:
                    if not dry_run:
                        atomic_write_text(cfg_path, json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n")
                    touched.append(cfg_path)
            touched.extend(_remove_tree_safe(bundle_root, dry_run=dry_run))
            touched.extend(_remove_native_skills(cfg_dir / "skills", dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled OpenCode MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        bundle_root = self._plugin_bundle_root(cfg_dir)
        entry_path = bundle_root / "index.mjs"
        cfg_path = cfg_dir / "opencode.json"

        doc_chk, doc_err = _read_json_safe(cfg_path)
        has_reg = False
        if doc_chk is not None:
            plugins_chk = doc_chk.get("plugins")
            mcp_chk = doc_chk.get("mcp")
            has_reg = (
                isinstance(plugins_chk, list)
                and any(_is_mindie_oc_plugin_entry(p, bundle_root) for p in plugins_chk)
            ) or (
                isinstance(mcp_chk, dict)
                and isinstance(mcp_chk.get("servers"), dict)
                and ("mindie-agent" in mcp_chk["servers"] or "mindie_agent" in mcp_chk["servers"])
            )
        has_any = (
            os.path.lexists(to_win_extended_path(bundle_root))
            or has_reg
            or _has_any_native_skill(cfg_dir / "skills")
        )
        if not has_any:
            return HostHealthItem(
                self._host_id,
                "not_installed",
                "OpenCode MindIE ESM plugin is absent.",
                remediation="Run `mindie-agent install --host oc`.",
            )
        if not entry_path.is_file():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"opencode.json or skills reference mindie-agent but plugin entry missing: {entry_path}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        if (bundle_root / ".mcp.json").exists():
            return HostHealthItem(self._host_id, "misconfigured", "oc plugin must not emit static .mcp.json")
        try:
            src = entry_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            return HostHealthItem(self._host_id, "misconfigured", f"oc index.mjs unreadable: {exc}")
        if "/runtimes/" in src or "/generations/" in src:
            return HostHealthItem(self._host_id, "stale_pointer", "oc index.mjs contains generational path")
        if "mtimeMs" not in src:
            return HostHealthItem(self._host_id, "misconfigured", "oc index.mjs missing mtimeMs cache")
        if "Plugin.define" not in src and "editor.set" not in src:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "oc index.mjs missing V2 Plugin.define / editor.set contract",
                remediation="Re-run `mindie-agent install --host oc`.",
            )

        if not cfg_path.is_file():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json missing native mindie-agent registration",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        if doc_chk is None:
            return HostHealthItem(self._host_id, "misconfigured", f"opencode.json invalid: {doc_err}")
        doc = doc_chk

        plugins = doc.get("plugins")
        if isinstance(plugins, list) and any(
            str(p).replace("\\", "/").endswith("/mindie-agent/index.mjs") for p in plugins
        ):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json registers index.mjs file instead of plugin directory",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        matched_plugin_entries = (
            [str(p) for p in plugins if _is_mindie_oc_plugin_entry(p, bundle_root)]
            if isinstance(plugins, list)
            else []
        )
        if not matched_plugin_entries:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json V2 mcp.servers.mindie-agent missing plugin directory entry in plugins",
                remediation="Re-run `mindie-agent install --host oc`.",
            )

        mcp_obj = doc.get("mcp")
        if not isinstance(mcp_obj, dict):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json missing mcp configuration object",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        servers_obj = mcp_obj.get("servers")
        v2_srv = servers_obj.get("mindie-agent") if isinstance(servers_obj, dict) else None
        if not isinstance(v2_srv, dict):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json missing V2 mcp.servers.mindie-agent registration",
                remediation="Re-run `mindie-agent install --host oc`.",
            )

        try:
            expected_bundle = bundle_root.resolve(strict=True)
            reg_dir = Path(matched_plugin_entries[0]).resolve(strict=True)
        except TimeoutError:
            raise
        except OSError as exc:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"opencode.json V2 plugin entry unreadable: {exc}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        if os.path.normcase(os.path.normpath(str(reg_dir))) != os.path.normcase(
            os.path.normpath(str(expected_bundle))
        ):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"opencode.json V2 plugin entry points to {reg_dir}, expected {expected_bundle}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        pkg_doc, pkg_err = _read_json_safe(reg_dir / "package.json")
        if pkg_doc is None:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"oc V2 plugin package.json invalid: {pkg_err}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        main_rel = str(pkg_doc.get("main") or "./index.mjs")
        try:
            main_entry = (reg_dir / main_rel).resolve(strict=True)
            if not main_entry.is_relative_to(reg_dir) or not main_entry.is_file():
                return HostHealthItem(
                    self._host_id,
                    "misconfigured",
                    f"oc V2 plugin main entry invalid: {main_rel}",
                    remediation="Re-run `mindie-agent install --host oc`.",
                )
            main_entry.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"oc V2 plugin main entry unreadable: {exc}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )

        if v2_srv.get("enabled", True) is not True:
            return HostHealthItem(self._host_id, "misconfigured", "OpenCode MindIE MCP registration is disabled.")
        if v2_srv.get("type") != "local":
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"opencode.json mindie-agent MCP type must be 'local', got {v2_srv.get('type')!r}",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        cmd_list = v2_srv.get("command")
        if not isinstance(cmd_list, list) or not cmd_list or not all(isinstance(c, str) for c in cmd_list):
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "opencode.json mindie-agent MCP command must be a non-empty list of strings",
                remediation="Re-run `mindie-agent install --host oc`.",
            )
        c_st, c_det = _check_command_health(
            cmd_list[0], cmd_list[1:], host_id="oc", platform_kind=self._platform()
        )
        if c_st != "healthy":
            return HostHealthItem(self._host_id, c_st, c_det, remediation="Re-run `mindie-agent install --host oc`.")

        return HostHealthItem(
            self._host_id,
            "healthy",
            "oc configured (V2 mcp.servers + plugins, 2 skills, mtimeMs <1ms, 0 hooks).",
        )


_OMP_PLUGIN_NAMES = ("mindie-agent", "@mindie-agent/omp-plugin")


def _omp_registry_entries(registry: Mapping[str, Any]) -> list[object]:
    entries = []
    plugins = registry.get("plugins")
    if isinstance(plugins, dict):
        entries.extend(plugins[name] for name in _OMP_PLUGIN_NAMES if name in plugins)
    elif isinstance(plugins, list):
        for entry in plugins:
            if isinstance(entry, dict) and entry.get("name") in _OMP_PLUGIN_NAMES or isinstance(entry, str) and (entry in _OMP_PLUGIN_NAMES or entry.replace("\\", "/").endswith("/plugins/omp")):
                entries.append(entry)
    linked = registry.get("linked")
    if isinstance(linked, list):
        entries.extend(
            entry for entry in linked
            if isinstance(entry, str) and entry.replace("\\", "/").endswith("/plugins/omp")
        )
    deps = registry.get("dependencies")
    if isinstance(deps, dict):
        entries.extend(deps[name] for name in _OMP_PLUGIN_NAMES if name in deps)
    return entries


def _omp_registry_confirms(
    registry: Mapping[str, Any], registry_path: Path, plugin_dir: Path, version: str,
) -> bool:
    row = _json_object(registry.get("plugins")).get(_OMP_PLUGIN_NAMES[1])
    return (
        isinstance(row, dict)
        and row.get("version") == version
        and row.get("enabled") is True
        and _omp_registry_sources_agree(registry, registry_path, plugin_dir)
    )


def _omp_registry_sources_agree(registry: Mapping[str, Any], registry_path: Path, plugin_dir: Path) -> bool:
    expected = plugin_dir.resolve(strict=True)
    for entry in _omp_registry_entries(registry):
        if isinstance(entry, dict):
            paths = [entry[key] for key in ("path", "dir", "source") if key in entry]
        elif isinstance(entry, str) and entry.startswith(("file:", "link:", ".", "/", "\\")):
            paths = [entry]
        else:
            continue
        for path in paths:
            if not isinstance(path, str) or not path.strip():
                return False
            source = path.removeprefix("file:").removeprefix("link:")
            if (registry_path.parent / source).resolve() != expected:
                return False
    return True


def _verify_omp_extension_entries(target_dir: Path) -> tuple[bool, str]:
    """Verify OMP plugin directory resolves cleanly and all declared extension entries are readable files."""
    try:
        resolved_root = target_dir.resolve(strict=True)
    except TimeoutError:
        raise
    except OSError as exc:
        return False, f"OMP plugin target unreadable: {target_dir} ({exc})"
    if not resolved_root.is_dir():
        return False, f"OMP plugin target is not a directory: {resolved_root}"

    pkg_doc, pkg_err = _read_json_safe(resolved_root / "package.json")
    if pkg_doc is None:
        return False, f"OMP plugin package.json invalid: {pkg_err}"

    omp_section = _json_object(pkg_doc.get("omp"))
    raw_entries = omp_section.get("extensions")
    if not isinstance(raw_entries, list) or not raw_entries:
        return False, "OMP package.json must declare omp.extensions"

    for item in raw_entries:
        if not isinstance(item, str) or not item.strip():
            return False, f"OMP package.json declares invalid extension entry: {item!r}"
        rel_entry = item.strip()
        try:
            entry_path = (resolved_root / rel_entry).resolve(strict=True)
        except TimeoutError:
            raise
        except OSError as exc:
            return False, f"OMP extension entry missing or dangling: {rel_entry} ({exc})"
        if not entry_path.is_relative_to(resolved_root):
            return False, f"OMP extension entry escapes plugin directory: {rel_entry} -> {entry_path}"
        if not entry_path.is_file():
            return False, f"OMP extension entry is not a file: {entry_path}"
        try:
            entry_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            return False, f"OMP extension entry unreadable: {entry_path} ({exc})"
    return True, "ok"


def _verify_omp_nm_link(nm_link: Path, plugin_dir: Path) -> tuple[bool, str]:
    """Strictly verify OMP `node_modules/@mindie-agent/omp-plugin` link target and extension readability."""
    try:
        expected_root = plugin_dir.resolve(strict=True)
    except TimeoutError:
        raise
    except OSError as exc:
        return False, f"Expected OMP plugin directory missing or unreadable: {plugin_dir} ({exc})"
    try:
        link = nm_link.lstat()
        junction = getattr(link, "st_reparse_tag", 0) == 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT
        if not stat.S_ISLNK(link.st_mode) and not junction:
            return False, f"OMP node_modules entry is not a symlink or junction: {nm_link}"
        actual_root = nm_link.resolve(strict=True)
    except TimeoutError:
        raise
    except OSError as exc:
        return False, f"OMP node_modules link is dangling or unreadable: {nm_link} ({exc})"
    if not actual_root.is_dir():
        return False, f"OMP node_modules link does not resolve to a directory: {actual_root}"
    actual_norm = os.path.normcase(os.path.normpath(str(actual_root)))
    expected_norm = os.path.normcase(os.path.normpath(str(expected_root)))
    if actual_norm != expected_norm:
        return False, f"OMP node_modules link target mismatch: {actual_root} != {expected_root}"
    return _verify_omp_extension_entries(actual_root)


def _verify_omp_link_state(cfg_dir: Path, plugin_dir: Path) -> tuple[bool, Path, str]:
    """Verify the OMP lock entry and the linked extension that it enables."""
    registry_dir = cfg_dir / "plugins"
    lock_path = registry_dir / "omp-plugins.lock.json"
    pkg_path = registry_dir / "package.json"
    nm_link = registry_dir / "node_modules" / "@mindie-agent" / "omp-plugin"
    package, error = _read_json_safe(plugin_dir / "package.json")
    if package is None or package.get("name") != _OMP_PLUGIN_NAMES[1]:
        return False, plugin_dir, f"Invalid OMP plugin package name or manifest ({error})"
    version = package.get("version")
    if not isinstance(version, str) or not version:
        return False, plugin_dir, "OMP package.json is missing the plugin version"
    lock, error = _read_json_safe(lock_path)
    if lock is None or not _omp_registry_confirms(lock, lock_path, plugin_dir, version):
        return False, lock_path, f"OMP lock row missing or disagrees with the active link ({error or 'wrong registration'})"
    ok, detail = _verify_omp_nm_link(nm_link, plugin_dir)
    if not ok:
        return False, nm_link, detail
    package_registry, error = _read_json_safe(pkg_path)
    if package_registry is None and error != "missing" or (
        package_registry is not None and not _omp_registry_sources_agree(package_registry, pkg_path, plugin_dir)
    ):
        return False, pkg_path, f"{pkg_path.name} disagrees with the active link ({error or 'wrong registration'})"
    return True, lock_path, "ok"


class OmpHostInstaller(_BaseHostInstaller):
    """OMP host driver enforcing G1-G4: windowless `omp plugin link`, `%USERPROFILE%\\.omp` on Win11, lockfile readback, 0 hooks."""

    _host_id: HostId = "omp"
    _hooks_count: int = 0

    def _config_dir(self) -> Path:
        if os.environ.get("OMP_HOME", "").strip():
            return super()._config_dir()
        native = Path.home() / (os.environ.get("PI_CONFIG_DIR") or ".omp").lstrip("/\\")
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        if xdg and (xdg_root := Path(xdg) / "omp").is_dir():
            return xdg_root
        return native

    @staticmethod
    def _link_env(cfg_dir: Path) -> tuple[tuple[str, str], ...]:
        root = cfg_dir.resolve()
        try:
            relative = os.path.relpath(root, Path.home())
        except ValueError:
            # Windows relpath rejects paths on different drives.
            return (
                ("OMP_HOME", str(root)), ("HOME", str(root.parent)), ("USERPROFILE", str(root.parent)),
                ("PI_CONFIG_DIR", root.name), ("PI_CODING_AGENT_DIR", str(root)),
            )
        return (("OMP_HOME", str(root)), ("PI_CONFIG_DIR", relative), ("PI_CODING_AGENT_DIR", str(root)))

    def _plugin_dir(self) -> Path:
        return resolve_data_home() / "plugins" / "omp"

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: str = "all",
    ) -> HostInstallPlan:
        cmd = self._build_mcp_command(
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
            force_abs=True,
        )
        plugin_dir = self._plugin_dir()
        mcp_path = plugin_dir / ".mcp.json"
        skill_path = plugin_dir / "skills" / "mindie-agent" / "SKILL.md"
        return HostInstallPlan(
            host_id=self._host_id,
            target_paths=(
                mcp_path,
                plugin_dir / "package.json",
                plugin_dir / "index.ts",
                plugin_dir / "vendor" / "mindie-host-js" / "index.mjs",
                skill_path,
            ),
            mcp_command=cmd,
            hooks_count=0,
            skill_path=skill_path,
            actions=(
                f"write_omp_plugin:{plugin_dir}",
                f"omp_plugin_link:{plugin_dir}",
                f"verify_omp_lockfile:{self._config_dir() / 'plugins' / 'omp-plugins.lock.json'}",
            ),
            missing_binary="omp" if detection.binary_path is None else None,
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        if deadline.is_expired():
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, "Deadline expired.")
        cfg_dir = self._config_dir()
        plugin_dir = self._plugin_dir()
        lock_path = cfg_dir / "plugins" / "omp-plugins.lock.json"
        pkg_reg_path = cfg_dir / "plugins" / "package.json"
        linked_plugin = cfg_dir / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"
        had_link = os.path.lexists(to_win_extended_path(linked_plugin))
        if had_link and path_identity(linked_plugin) != path_identity(plugin_dir):
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, f"OMP link belongs to another source: {linked_plugin}")
        omp_bin = self._find_binary()
        if omp_bin is None:
            return HostInstallReceipt(
                self._host_id, OutcomeState.FAILED, (), False,
                "omp binary not found on PATH. Install OMP and re-run `mindie-agent install --host omp`.",
            )
        writer = _TransactionalWriter()
        try:
            for registry in (lock_path, pkg_reg_path):
                writer.snapshot(registry)
            ssot = load_ssot()
            bundle = compile_host_plugin(self._host_id, ssot=ssot, mcp_command=plan.mcp_command)
            _write_compiled_bundle(bundle, plugin_dir, writer)

            if not _verify_omp_link_state(cfg_dir, plugin_dir)[0]:
                link_res = run_owned(
                    ProcessSpec(
                        argv=(str(omp_bin), "plugin", "link", str(plugin_dir)),
                        cwd=plugin_dir,
                        env_overrides=self._link_env(cfg_dir),
                        deadline=deadline,
                        max_capture_bytes=64 * 1024,
                    )
                )
                if link_res.outcome is not OutcomeState.SUCCEEDED:
                    stderr_txt = link_res.stderr.decode("utf-8", errors="replace").strip()
                    raise PreconditionError(
                        "OMP_LINK_FAILED",
                        f"`omp plugin link` failed (exit={link_res.exit_code}): {stderr_txt}",
                        "Check OMP CLI health and retry `mindie-agent install --host omp`.",
                    )

            ok_link, confirmed_path, link_detail = _verify_omp_link_state(cfg_dir, plugin_dir)
            if not ok_link:
                raise PreconditionError(
                    "OMP_LINK_NOT_CONFIRMED",
                    f"`mindie-agent` ({plugin_dir}) not confirmed after link: {link_detail}",
                    "Re-run `omp plugin link` and inspect OMP plugin lockfile.",
                )

            health = self._verify_installed_readonly(self.detect())
            if health.status != "healthy":
                raise PreconditionError("OMP_VERIFY_FAILED", health.details, "Re-run `mindie-agent install --host omp`.")

            written = (*writer.written_paths, confirmed_path) if confirmed_path is not None else writer.written_paths
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                written,
                True,
                f"Linked and verified OMP plugin at {plugin_dir} (2 skills, 660000ms MCP, 0 hooks).",
                native_discovery="verified",
            )
        except TimeoutError:
            writer.rollback()
            if not had_link:
                _remove_tree_safe(linked_plugin)
            raise
        except (OSError, PreconditionError, ValueError, KeyError, RuntimeError) as exc:
            writer.rollback()
            if not had_link:
                _remove_tree_safe(linked_plugin)
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, (), False, str(exc))

    def uninstall(self, detection: HostDetection, *, dry_run: bool = False) -> HostInstallReceipt:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        plugin_dir = self._plugin_dir()
        touched: list[Path] = []
        mindie_keys = ("mindie-agent", "@mindie-agent/omp-plugin")
        try:
            for reg_path in (
                cfg_dir / "plugins" / "omp-plugins.lock.json",
                cfg_dir / "plugins" / "package.json",
            ):
                doc, _err = _read_json_safe(reg_path)
                if doc is None:
                    continue
                changed = False
                new_doc = dict(doc)
                if isinstance(new_doc.get("plugins"), dict):
                    p_copy = dict(new_doc["plugins"])
                    for k in mindie_keys:
                        if k in p_copy:
                            p_copy.pop(k, None)
                            changed = True
                    new_doc["plugins"] = p_copy
                elif isinstance(new_doc.get("plugins"), list):
                    kept = [
                        item
                        for item in new_doc["plugins"]
                        if not (
                            (isinstance(item, str) and any(mk in item for mk in mindie_keys))
                            or (isinstance(item, dict) and item.get("name") in mindie_keys)
                        )
                    ]
                    if len(kept) != len(new_doc["plugins"]):
                        new_doc["plugins"] = kept
                        changed = True
                if isinstance(new_doc.get("linked"), list):
                    kept_l = [x for x in new_doc["linked"] if str(x) != str(plugin_dir) and "mindie-agent" not in str(x)]
                    if len(kept_l) != len(new_doc["linked"]):
                        new_doc["linked"] = kept_l
                        changed = True
                if isinstance(new_doc.get("dependencies"), dict):
                    d_copy = dict(new_doc["dependencies"])
                    for k in mindie_keys:
                        if k in d_copy:
                            d_copy.pop(k, None)
                            changed = True
                    new_doc["dependencies"] = d_copy
                if changed:
                    if not dry_run:
                        atomic_write_text(reg_path, json.dumps(new_doc, indent=2, ensure_ascii=False) + "\n")
                    touched.append(reg_path)
            touched.extend(
                _remove_tree_safe(cfg_dir / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin", dry_run=dry_run)
            )
            touched.extend(_remove_tree_safe(plugin_dir, dry_run=dry_run))
            return HostInstallReceipt(
                self._host_id,
                OutcomeState.SUCCEEDED,
                tuple(touched),
                True,
                f"Uninstalled OMP MindIE integration ({len(touched)} path(s)).",
            )
        except TimeoutError:
            raise
        except (OSError, PreconditionError) as exc:
            return HostInstallReceipt(self._host_id, OutcomeState.FAILED, tuple(touched), False, str(exc))

    def _verify_installed_readonly(self, detection: HostDetection) -> HostHealthItem:
        cfg_dir = detection.config_dir if detection.config_dir is not None else self._config_dir()
        plugin_dir = self._plugin_dir()
        mcp_path = plugin_dir / ".mcp.json"
        nm_link = cfg_dir / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"
        has_reg_mindie = False
        for reg_path in (cfg_dir / "plugins/omp-plugins.lock.json", cfg_dir / "plugins/package.json"):
            reg_doc, err = _read_json_safe(reg_path)
            if reg_doc is None and err != "missing":
                return HostHealthItem(self._host_id, "misconfigured", f"OMP registry unreadable at {reg_path}: {err}")
            if reg_doc is not None and _omp_registry_entries(reg_doc):
                has_reg_mindie = True
        try:
            nm_link.lstat()
        except FileNotFoundError:
            nm_present = False
        except TimeoutError:
            raise
        except OSError as exc:
            return HostHealthItem(self._host_id, "misconfigured", f"OMP link unreadable at {nm_link}: {exc}")
        else:
            nm_present = True
        has_any = os.path.lexists(to_win_extended_path(plugin_dir)) or nm_present or has_reg_mindie
        if not has_any:
            return HostHealthItem(
                self._host_id,
                "not_installed",
                "OMP MindIE plugin is absent.",
                remediation="Run `mindie-agent install --host omp`.",
            )
        if not mcp_path.is_file():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"omp partial MindIE artifacts remain without plugin manifest: {mcp_path}",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        if (plugin_dir / "hooks.json").exists():
            return HostHealthItem(self._host_id, "misconfigured", "omp plugin must have 0 hooks")
        doc, err = _read_json_safe(mcp_path)
        if doc is None:
            return HostHealthItem(self._host_id, "misconfigured", f"omp .mcp.json invalid: {err}")
        servers = doc.get("mcpServers")
        if not isinstance(servers, dict) or set(servers.keys()) != {"mindie-agent"}:
            return HostHealthItem(self._host_id, "misconfigured", "omp .mcp.json must declare 1 mindie-agent MCP")
        srv = _json_object(servers["mindie-agent"])
        cmd_val = srv.get("command")
        if not isinstance(cmd_val, str) or not Path(cmd_val).is_absolute():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"omp .mcp.json command must be an absolute resolved path, got {cmd_val!r}",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        status, detail = _check_command_health(
            cmd_val, srv.get("args"), host_id="omp", platform_kind=self._platform()
        )
        if status != "healthy":
            return HostHealthItem(self._host_id, status, detail, remediation="Re-run `mindie-agent install --host omp`.")
        if srv.get("timeout") != EXPECTED_TOOL_TIMEOUT_MS:
            return HostHealthItem(self._host_id, "misconfigured", f"omp timeout={srv.get('timeout')} != 660000")
        env_map = srv.get("env")
        if not isinstance(env_map, dict) or env_map.get("PYTHONUTF8") != "1":
            return HostHealthItem(self._host_id, "misconfigured", "omp .mcp.json missing PYTHONUTF8=1")

        vendor_entry = plugin_dir / "vendor" / "mindie-host-js" / "index.mjs"
        if not vendor_entry.is_file():
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"omp vendored mindie-host-js missing: {vendor_entry}",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        pkg_path = plugin_dir / "package.json"
        try:
            pkg_text = pkg_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                f"omp package.json unreadable: {exc}",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        if '"workspace:*"' in pkg_text or '"workspace:' in pkg_text:
            return HostHealthItem(
                self._host_id,
                "misconfigured",
                "omp package.json must not declare monorepo-only workspace:* dependencies",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        try:
            ok_link, _path, link_detail = _verify_omp_link_state(cfg_dir, plugin_dir)
        except TimeoutError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            return HostHealthItem(self._host_id, "misconfigured", f"OMP link unreadable: {exc}")
        if not ok_link:
            return HostHealthItem(
                self._host_id, "misconfigured", f"OMP active registration: {link_detail}",
                remediation="Re-run `mindie-agent install --host omp`.",
            )
        return HostHealthItem(
            self._host_id, "healthy", "omp configured (660000ms MCP, UTF-8/TLS env, 0 hooks).",
            native_discovery="verified",
        )


def _dsh_registered_command(source: str) -> tuple[object, object]:
    values = {}
    for line in source.splitlines():
        for name in ("DEFAULT_COMMAND", "DEFAULT_ARGS"):
            prefix = f"const {name} = "
            if line.startswith(prefix):
                if name in values:
                    raise ValueError(f"Duplicate DSH {name}")
                values[name] = json.loads(line.removeprefix(prefix).removesuffix(";"))
    if len(values) != 2:
        raise ValueError("DSH native plugin entry has no materialized MCP command")
    return values["DEFAULT_COMMAND"], values["DEFAULT_ARGS"]


def _required_native_json(path: Path) -> dict[str, Any]:
    doc, err = _read_json_safe(path)
    if doc is None:
        raise ValueError(f"Cannot decode {path}: {err}")
    return doc


def _registered_server(servers: object, key: str) -> dict[str, Any]:
    if not isinstance(servers, dict) or not isinstance(server := servers.get(key), dict):
        raise ValueError(f"Native registration has no {key} MCP server object")
    alternate = "mindie-agent" if key == _CODEX_MCP_KEY else _CODEX_MCP_KEY
    if alternate in servers or server.get("enabled", True) is not True:
        raise ValueError(f"Native {key} registration is ambiguous or disabled")
    return server


def read_registered_surface(
    detection: HostDetection,
    *,
    data_home: Path,
    platform_kind: PlatformKind | None = None,
) -> str:
    """Read and validate the command in the registration the host actually loads."""
    cfg, hid = detection.config_dir, detection.host_id
    try:
        if cfg is None:
            raise ValueError("host config directory unavailable")
        bundle = cfg / "plugins" / "mindie-agent"
        path = None
        match hid:
            case "codex":
                native = cfg / "config.toml"
                servers = tomllib.loads(native.read_text(encoding="utf-8-sig")).get("mcp_servers")
                server = _registered_server(servers, _CODEX_MCP_KEY)
                command, args = server.get("command"), server.get("args")
            case "cc":
                drv = ClaudeCodeHostInstaller(platform_kind=platform_kind)
                record = drv._user_record(cfg)
                path = (
                    drv._managed_cache(cfg, record, bundle) / ".mcp.json" if record is not None
                    else drv._claude_json_path(cfg)
                )
            case "agy":
                path = bundle / "mcp_config.json"
            case "dsh":
                drv = DshHostInstaller(platform_kind=platform_kind)
                health = drv.verify_readonly(detection)
                if health.status != "healthy":
                    raise ValueError(health.details)
                command, args = _dsh_registered_command((bundle / "index.mjs").read_text(encoding="utf-8"))
            case "kimi":
                path = cfg / "mcp.json"
            case "wb":
                drv = WorkBuddyHostInstaller(platform_kind=platform_kind)
                cache, error = drv._registered_cache(cfg.resolve())
                if cache is None:
                    raise ValueError(error)
                path = cache / ".mcp.json"
            case "oc":
                native = cfg / "opencode.json"
                mcp = _required_native_json(native).get("mcp")
                server = _registered_server(_json_object(mcp).get("servers"), "mindie-agent")
                argv = server.get("command")
                if server.get("type") != "local" or not isinstance(argv, list) or not argv:
                    raise ValueError(f"Invalid OpenCode local MCP command in {native}")
                command, args = argv[0], argv[1:]
            case "omp":
                plugin_dir = data_home / "plugins" / "omp"
                linked, _registry, detail = _verify_omp_link_state(cfg, plugin_dir)
                if not linked:
                    raise ValueError(detail)
                path = plugin_dir / ".mcp.json"
            case "zcode":
                native = cfg / "cli" / "config.json"
                mcp = _required_native_json(native).get("mcp")
                server = _registered_server(_json_object(mcp).get("servers"), "mindie-agent")
                command, args = server.get("command"), server.get("args")
        if path is not None:
            server = _registered_server(_required_native_json(path).get("mcpServers"), "mindie-agent")
            command, args = server.get("command"), server.get("args")
        return _registered_command_surface(
            command, args, host_id=hid, platform_kind=platform_kind, data_home=data_home,
        )
    except TimeoutError:
        raise
    except (OSError, ValueError, PreconditionError, RuntimeError) as exc:
        raise PreconditionError(
            "HOST_REGISTRATION_UNVERIFIED",
            f"{hid}: {exc}",
            "Repair the native host registration before refreshing it.",
        ) from exc


def _build_default_installers(
    *,
    platform_kind: PlatformKind | None = None,
) -> dict[HostId, HostInstaller]:
    drivers: list[HostInstaller] = [
        CodexHostInstaller(platform_kind=platform_kind),
        ClaudeCodeHostInstaller(platform_kind=platform_kind),
        AntigravityHostInstaller(platform_kind=platform_kind),
        DshHostInstaller(platform_kind=platform_kind),
        KimiHostInstaller(platform_kind=platform_kind),
        WorkBuddyHostInstaller(platform_kind=platform_kind),
        OpenCodeHostInstaller(platform_kind=platform_kind),
        OmpHostInstaller(platform_kind=platform_kind),
        ZCodeHostInstaller(platform_kind=platform_kind),
    ]
    return {drv.host_id: drv for drv in drivers}


HOST_INSTALLERS: Mapping[HostId, HostInstaller] = MappingProxyType(_build_default_installers())


def get_host_installers(*, platform_kind: PlatformKind | None = None) -> dict[HostId, HostInstaller]:
    """Return all 8 HostInstaller drivers in canonical `ALL_HOST_IDS` order."""
    if platform_kind is None:
        return {hid: HOST_INSTALLERS[hid] for hid in ALL_HOST_IDS}
    return _build_default_installers(platform_kind=platform_kind)


def get_host_installer(host_id: HostId, *, platform_kind: PlatformKind | None = None) -> HostInstaller:
    """Return a single HostInstaller driver by HostId."""
    if host_id not in HOST_INSTALLERS:
        raise PreconditionError(
            "UNKNOWN_HOST",
            f"Unsupported host identifier: {host_id!r}",
            f"Choose one of: {', '.join(ALL_HOST_IDS)}.",
        )
    if platform_kind is None:
        return HOST_INSTALLERS[host_id]
    return _build_default_installers(platform_kind=platform_kind)[host_id]
