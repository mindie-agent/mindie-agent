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

"""[Role] CI gate: enforce `except TimeoutError` before `except OSError` across mindie_agent/mindie_agent/.

[Invariants]
- Every `try` (and `try`/`except*`) block catching `OSError` must either precede it with a
  dedicated `except TimeoutError` handler or explicitly name `TimeoutError` alongside `OSError`
  in the same exception tuple.
- Prevents `TimeoutError` (a subclass of `OSError` since Python 3.3) from being silently
  swallowed as generic I/O failure.
[Timeouts & Locks] Pure static AST scan (<0.2s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

_TRY_NODE_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _handler_type_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.Tuple):
        names: set[str] = set()
        for elt in node.elts:
            names.update(_handler_type_names(elt))
        return names
    return set()


def scan_source(source: str, rel: str) -> list[str]:
    """Scan Python source text and return `except OSError` ordering violations."""
    tree = ast.parse(source, filename=rel)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, _TRY_NODE_TYPES):
            continue
        seen_timeout = False
        for handler in node.handlers:
            names = _handler_type_names(handler.type)
            if "TimeoutError" in names:
                if "OSError" not in names:
                    seen_timeout = True
            elif "OSError" in names and not seen_timeout:
                hits.append(
                    (
                        handler.lineno,
                        f"{rel}:{handler.lineno}: except OSError without preceding "
                        "except TimeoutError in same try block",
                    )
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
        description='Enforce except TimeoutError before except OSError across mindie_agent/.'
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
        sys.stderr.write("check_timeout_before_oserror violations:\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_timeout_before_oserror: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
