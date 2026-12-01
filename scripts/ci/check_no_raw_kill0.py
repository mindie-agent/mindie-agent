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

"""[Role] CI gate: ban raw signal-zero process probing across mindie_agent/ and tests/.

[Invariants] Every liveness probe must route through mindie_agent.core.process.pid_is_alive()
so Windows never terminates a PID and POSIX verifies ProcessStartSignature.
[Timeouts & Locks] Pure static AST scan (<0.1s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

_TARGET_ATTR = "kill"
_TARGET_MOD = "os"


def _is_zero_int_constant(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value == 0


def _second_signal_arg(call: ast.Call) -> ast.AST | None:
    if len(call.args) >= 2:
        return call.args[1]
    for kw in call.keywords:
        if kw.arg in ("signal", "__signal"):
            return kw.value
    return None


def _scan_file(path: Path, rel: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    os_aliases: set[str] = set()
    kill_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _TARGET_MOD:
                    os_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == _TARGET_MOD:
            for alias in node.names:
                if alias.name == _TARGET_ATTR:
                    kill_aliases.add(alias.asname or alias.name)

    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_target = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in os_aliases
            and func.attr == _TARGET_ATTR
        ) or (isinstance(func, ast.Name) and func.id in kill_aliases)
        if is_target and _is_zero_int_constant(_second_signal_arg(node)):
            violations.append(
                f"{rel}:{node.lineno}: forbidden raw signal-0 probe; "
                "use mindie_agent.core.process.pid_is_alive() instead"
            )
    return violations


def check_repo(root: Path) -> list[str]:
    violations: list[str] = []
    for subdir in ("mindie_agent", "tests"):
        base = root / subdir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            violations.extend(_scan_file(path, path.relative_to(root).as_posix()))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ban raw signal-0 process liveness probes.")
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
        sys.stderr.write("check_no_raw_kill0 violations:\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_no_raw_kill0: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
