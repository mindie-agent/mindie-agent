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

"""[Role] 6th CI AST gate: enforce Windows/macOS/Linux cross-platform import & attr safety.

[Invariants]
- XP-01: Forbids unguarded top-level POSIX-only imports (`fcntl`, `termios`, `pty`, `pwd`,
  `grp`, `resource`, `posix`, `syslog`) across `mindie_agent/` except the 3 standalone
  remote Linux payload scripts (`rpc_worker.py`, `subreaper_daemon.py`, `host_queue_remote.py`).
- XP-02: Forbids import-time POSIX-only `os.*` (`setsid`, `getuid`, `geteuid`, `getgid`,
  `fork`, `killpg`, `mkfifo`, `statvfs`, `chown`) and `signal.*` (`SIGKILL`, `SIGHUP`,
  `SIGQUIT`, `SIGUSR1`, `SIGUSR2`, `SIGALRM`, `SIGSTOP`, `SIGTSTP`) attribute evaluations
  at module top level or inside function/method default argument values.
- Respects valid `if sys.platform ...` / `if os.name ...` and `try: import ... except ImportError:` guards.
[Timeouts & Locks] Pure static AST scan (<0.2s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

_POSIX_ONLY_MODULES: frozenset[str] = frozenset(
    {"fcntl", "termios", "pty", "pwd", "grp", "resource", "posix", "syslog"}
)
_POSIX_OS_ATTRS: frozenset[str] = frozenset(
    {"setsid", "getuid", "geteuid", "getgid", "fork", "killpg", "mkfifo", "statvfs", "chown"}
)
_POSIX_SIGNAL_ATTRS: frozenset[str] = frozenset(
    {"SIGKILL", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM", "SIGSTOP", "SIGTSTP"}
)
_REMOTE_LINUX_ALLOWLIST_BASENAMES: frozenset[str] = frozenset(
    {"rpc_worker.py", "subreaper_daemon.py", "host_queue_remote.py"}
)
_REMOTE_LINUX_MARKER = "# mindie: remote-linux-payload"


def _is_remote_linux_payload(source: str, rel: str) -> bool:
    name = Path(rel).name
    if name in _REMOTE_LINUX_ALLOWLIST_BASENAMES:
        return True
    head = "\n".join(source.splitlines()[:20])
    return _REMOTE_LINUX_MARKER in head


def _is_platform_guard_test(test: ast.AST) -> bool:
    """Return True if an `if` condition inspects `sys.platform` or `os.name`."""
    for node in ast.walk(test):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (
                (node.value.id == "sys" and node.attr == "platform")
                or (node.value.id == "os" and node.attr == "name")
            )
        ):
            return True
    return False


def _catches_import_error(handlers: list[ast.ExceptHandler]) -> bool:
    for handler in handlers:
        if handler.type is None:
            return True
        for node in ast.walk(handler.type):
            if isinstance(node, ast.Name) and node.id in (
                "ImportError",
                "ModuleNotFoundError",
                "Exception",
            ):
                return True
    return False


def _scan_expr_for_posix_attrs(
    expr: ast.AST,
    rel: str,
    context_label: str,
    hits: list[tuple[int, str]],
) -> None:
    for node in ast.walk(expr):
        if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
            continue
        if node.value.id == "os" and node.attr in _POSIX_OS_ATTRS:
            hits.append(
                (
                    node.lineno,
                    f"{rel}:{node.lineno}: XP-02 import-time POSIX attribute `os.{node.attr}` "
                    f"in {context_label}; use getattr(os, {node.attr!r}, None) lazily",
                )
            )
        elif node.value.id == "signal" and node.attr in _POSIX_SIGNAL_ATTRS:
            hits.append(
                (
                    node.lineno,
                    f"{rel}:{node.lineno}: XP-02 import-time POSIX attribute `signal.{node.attr}` "
                    f"in {context_label}; use getattr(signal, {node.attr!r}, None) lazily",
                )
            )


def _check_function_defaults(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    rel: str,
    hits: list[tuple[int, str]],
) -> None:
    defaults: list[ast.AST] = [d for d in node.args.defaults if d is not None]
    defaults.extend(d for d in node.args.kw_defaults if d is not None)
    for default_expr in defaults:
        _scan_expr_for_posix_attrs(
            default_expr, rel, f"default argument of `{node.name}`", hits
        )


def _walk_top_level(
    stmts: list[ast.stmt],
    rel: str,
    *,
    platform_guarded: bool,
    import_guarded: bool,
    hits: list[tuple[int, str]],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            if not (platform_guarded or import_guarded):
                for alias in stmt.names:
                    root = alias.name.split(".", 1)[0]
                    if root in _POSIX_ONLY_MODULES:
                        hits.append(
                            (
                                stmt.lineno,
                                f"{rel}:{stmt.lineno}: XP-01 unguarded top-level POSIX import `{root}`",
                            )
                        )
        elif isinstance(stmt, ast.ImportFrom):
            if not (platform_guarded or import_guarded) and stmt.level == 0 and stmt.module:
                root = stmt.module.split(".", 1)[0]
                if root in _POSIX_ONLY_MODULES:
                    hits.append(
                        (
                            stmt.lineno,
                            f"{rel}:{stmt.lineno}: XP-01 unguarded top-level POSIX import `{root}`",
                        )
                    )
        elif isinstance(stmt, ast.If):
            guarded_branch = platform_guarded or _is_platform_guard_test(stmt.test)
            _walk_top_level(
                stmt.body,
                rel,
                platform_guarded=guarded_branch,
                import_guarded=import_guarded,
                hits=hits,
            )
            _walk_top_level(
                stmt.orelse,
                rel,
                platform_guarded=guarded_branch,
                import_guarded=import_guarded,
                hits=hits,
            )
        elif isinstance(stmt, ast.Try):
            imp_guard = import_guarded or _catches_import_error(stmt.handlers)
            _walk_top_level(
                stmt.body,
                rel,
                platform_guarded=platform_guarded,
                import_guarded=imp_guard,
                hits=hits,
            )
            for handler in stmt.handlers:
                _walk_top_level(
                    handler.body,
                    rel,
                    platform_guarded=platform_guarded,
                    import_guarded=import_guarded,
                    hits=hits,
                )
            _walk_top_level(
                stmt.orelse,
                rel,
                platform_guarded=platform_guarded,
                import_guarded=import_guarded,
                hits=hits,
            )
            _walk_top_level(
                stmt.finalbody,
                rel,
                platform_guarded=platform_guarded,
                import_guarded=import_guarded,
                hits=hits,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_function_defaults(stmt, rel, hits)
        elif isinstance(stmt, ast.ClassDef):
            for body_stmt in stmt.body:
                if isinstance(body_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _check_function_defaults(body_stmt, rel, hits)
                elif not platform_guarded and isinstance(
                    body_stmt, (ast.Assign, ast.AnnAssign, ast.Expr)
                ):
                    _scan_expr_for_posix_attrs(body_stmt, rel, f"class `{stmt.name}` body", hits)
        elif not platform_guarded and isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
            _scan_expr_for_posix_attrs(stmt, rel, "module top level", hits)


def scan_source(source: str, rel: str) -> list[str]:
    """Scan Python source text and return XP-01/XP-02 cross-platform safety violations."""
    if _is_remote_linux_payload(source, rel):
        return []
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []
    _walk_top_level(
        tree.body,
        rel,
        platform_guarded=False,
        import_guarded=False,
        hits=hits,
    )
    hits.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in hits]


def scan_file(path: Path, rel: str) -> list[str]:
    """Read and AST-scan a single Python file."""
    return scan_source(path.read_text(encoding="utf-8"), rel)


def check_repo(root: Path) -> list[str]:
    'Scan all production Python modules under `mindie_agent/`.'
    violations: list[str] = []
    base = root / "mindie_agent"
    if not base.is_dir():
        return violations
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        violations.extend(scan_file(path, path.relative_to(root).as_posix()))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce cross-platform POSIX import and import-time attr safety."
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
        sys.stderr.write("check_cross_platform_safety violations:\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_cross_platform_safety: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
