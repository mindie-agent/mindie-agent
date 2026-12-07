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

"""[Role] CI gate: enforce unified subprocess ownership and zero Windows console popups.

[Invariants]
- Inside mindie_agent/ and mindie_agent/profiler/, ONLY mindie_agent/core/process.py
  and mindie_agent/profiler/sources/_host_exec.py may call subprocess.{Popen,run,call,check_call,check_output}
  or os.{system,popen}.
- Inside mindie_agent/sim/ (Seam S2 standalone wheel invariant), os.{system,popen} remains strictly
  forbidden, and direct subprocess.{Popen,run,call,check_call,check_output} calls are permitted
  ONLY when guarded with Windows CREATE_NO_WINDOW (explicit creationflags=... or **subprocess_window_kwargs()
  / **_SUBPROCESS_KWARGS).
- If plugins/ exists, reject bare Windows console-spawning commands (python/powershell/pwsh/cmd)
  in manifests and unhidden child_process spawns in JS/TS shims.
[Timeouts & Locks] Pure static AST/text scan (<0.3s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ALLOWED_PROCESS_MODULES: frozenset[str] = frozenset(
    {
        'mindie_agent/core/process.py',
        'mindie_agent/profiler/sources/_host_exec.py',
    }
)
# Standalone pure-stdlib Linux remote payloads uploaded over SSH and executed directly
# by remote `python3 -I` (zero `mindie_agent.*` imports, never run on Windows).
REMOTE_LINUX_STANDALONE_PAYLOADS: frozenset[str] = frozenset(
    {
        'mindie_agent/coord/host_queue_remote.py',
        'mindie_agent/remote/subreaper_daemon.py',
        'mindie_agent/remote/rpc_worker.py',
    }
)
FORBIDDEN_SUBPROCESS_ATTRS: frozenset[str] = frozenset(
    {"Popen", "run", "call", "check_call", "check_output"}
)
FORBIDDEN_OS_ATTRS: frozenset[str] = frozenset({"system", "popen"})

PLUGIN_CONFIG_SUFFIXES: frozenset[str] = frozenset({".json", ".yaml", ".yml", ".toml"})
PLUGIN_JS_SUFFIXES: frozenset[str] = frozenset({".js", ".mjs", ".cjs", ".ts"})
PLUGIN_SKIP_DIRS: frozenset[str] = frozenset({"dist", "node_modules", "__pycache__", ".git"})

_CONSOLE_BIN = r"(?:python(?:\.exe)?|powershell(?:\.exe)?|pwsh(?:\.exe)?|cmd(?:\.exe)?)"
_BARE_CONSOLE_CMD_RE = re.compile(
    rf"""(?:["']?command["']?\s*[:=]\s*["']{_CONSOLE_BIN}["']"""
    rf"""|^\s*command\s*:\s*{_CONSOLE_BIN}\s*(?:#.*)?$)""",
    re.IGNORECASE,
)
_JS_SPAWN_RE = re.compile(r"\b(?:spawn|spawnSync|execFile|execFileSync)\s*\(")
_JS_SHELL_EXEC_RE = re.compile(
    r"\b(?:exec|execSync)\s*\([^)]*(?:powershell|pwsh|cmd\.exe)",
    re.IGNORECASE,
)


_SIM_WINDOW_HELPER_NAMES: frozenset[str] = frozenset(
    {
        "subprocess_window_kwargs",
        "_win_subprocess_kwargs",
        "_subproc_kwargs",
        "win_subprocess_kwargs",
    }
)
_SIM_WINDOW_KWARGS_NAMES: frozenset[str] = frozenset(
    {
        "_SUBPROCESS_KWARGS",
        "SUBPROCESS_KWARGS",
        "_WINDOW_KWARGS",
        "WINDOW_KWARGS",
        "_WIN_SUBPROCESS_KWARGS",
    }
)


def _dict_has_create_no_window(node: ast.AST) -> bool:
    """Return True if `node` is a dict literal mapping 'creationflags' to CREATE_NO_WINDOW."""
    if not isinstance(node, ast.Dict):
        return False
    for key, val in zip(node.keys, node.values, strict=False):
        if isinstance(key, ast.Constant) and key.value == "creationflags":
            expr = ast.unparse(val)
            if any(tok in expr for tok in ("CREATE_NO_WINDOW", "0x08000000", "creationflags")):
                return True
    return False


def _has_win_no_window_guard(call_node: ast.Call, source_text: str) -> bool:
    """Return True if a subprocess call passes Windows CREATE_NO_WINDOW or a guarded kwargs helper."""
    has_local_flag_def = "CREATE_NO_WINDOW" in source_text or "0x08000000" in source_text
    for kw in call_node.keywords:
        if kw.arg == "creationflags":
            expr = ast.unparse(kw.value)
            if any(tok in expr for tok in ("CREATE_NO_WINDOW", "0x08000000", "creationflags")):
                return True
        elif kw.arg is None:
            val = kw.value
            if isinstance(val, ast.Call):
                fn = val.func
                fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fn_name in _SIM_WINDOW_HELPER_NAMES:
                    return True
            elif (
                (isinstance(val, ast.Name) and val.id in _SIM_WINDOW_KWARGS_NAMES and has_local_flag_def)
                or _dict_has_create_no_window(val)
                or (
                    isinstance(val, ast.IfExp)
                    and (_dict_has_create_no_window(val.body) or _dict_has_create_no_window(val.orelse))
                )
            ):
                return True
    return False


def _scan_python_file(path: Path, rel: str) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel)

    subprocess_aliases: set[str] = set()
    os_aliases: set[str] = set()
    direct_forbidden: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "subprocess":
                    subprocess_aliases.add(bound)
                elif alias.name == "os":
                    os_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "subprocess":
                for alias in node.names:
                    if alias.name in FORBIDDEN_SUBPROCESS_ATTRS:
                        direct_forbidden[alias.asname or alias.name] = f"subprocess.{alias.name}"
            elif node.module == "os":
                for alias in node.names:
                    if alias.name in FORBIDDEN_OS_ATTRS:
                        direct_forbidden[alias.asname or alias.name] = f"os.{alias.name}"

    is_sim_module = rel.startswith('mindie_agent/sim/')
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        matched: str | None = None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in subprocess_aliases and func.attr in FORBIDDEN_SUBPROCESS_ATTRS:
                matched = f"subprocess.{func.attr}"
            elif func.value.id in os_aliases and func.attr in FORBIDDEN_OS_ATTRS:
                matched = f"os.{func.attr}"
        elif isinstance(func, ast.Name) and func.id in direct_forbidden:
            matched = direct_forbidden[func.id]

        if matched is not None:
            if is_sim_module and matched.startswith("subprocess."):
                if _has_win_no_window_guard(node, source):
                    continue
                violations.append(
                    f"{rel}:{node.lineno}: {matched}() missing Windows CREATE_NO_WINDOW guard "
                    "(pass creationflags=... or **subprocess_window_kwargs())"
                )
                continue
            owner_hint = (
                'mindie_agent.profiler.sources._host_exec.{run_subprocess,popen_subprocess}()'
                if rel.startswith('mindie_agent/profiler/')
                else "mindie_agent.core.process.run_owned()"
            )
            violations.append(
                f"{rel}:{node.lineno}: forbidden direct {matched}() call; "
                f"route through {owner_hint}"
            )
    return violations


def _scan_plugins(plugins_dir: Path, root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(plugins_dir.rglob("*")):
        rel_parts = path.relative_to(plugins_dir).parts
        if any(part in PLUGIN_SKIP_DIRS for part in rel_parts):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()
        if suffix in PLUGIN_CONFIG_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if _BARE_CONSOLE_CMD_RE.search(line):
                    violations.append(
                        f"{rel}:{lineno}: bare Windows console command in plugin manifest"
                    )
        elif suffix in PLUGIN_JS_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            if _JS_SPAWN_RE.search(text) and "windowsHide" not in text:
                violations.append(
                    f"{rel}: child_process spawn/execFile without windowsHide: true"
                )
            for match in _JS_SHELL_EXEC_RE.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{lineno}: bare shell exec of console interpreter")
    return violations


def _scan_standalone_remote_payload(path: Path, rel: str) -> list[str]:
    """Ensure allowlisted remote Linux payloads remain 100% standalone (zero mindie_agent imports)."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent."):
                    violations.append(
                        f"{rel}:{node.lineno}: standalone remote payload must not import {alias.name}"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
        ):
            violations.append(
                f"{rel}:{node.lineno}: standalone remote payload must not import from {node.module}"
            )
    return violations


def check_repo(root: Path) -> list[str]:
    violations: list[str] = []
    src_dir = root / "mindie_agent"
    if src_dir.is_dir():
        for path in sorted(src_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            if rel in ALLOWED_PROCESS_MODULES:
                continue
            if rel in REMOTE_LINUX_STANDALONE_PAYLOADS:
                violations.extend(_scan_standalone_remote_payload(path, rel))
                continue
            violations.extend(_scan_python_file(path, rel))

    plugins_dir = root / "plugins"
    if plugins_dir.is_dir():
        violations.extend(_scan_plugins(plugins_dir, root))
    packages_dir = root / "packages"
    if packages_dir.is_dir():
        violations.extend(_scan_plugins(packages_dir, root))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce subprocess centralization and Windows windowless safety."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    violations = check_repo(root)
    if violations:
        sys.stderr.write("check_win_no_window violations:\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_win_no_window: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
