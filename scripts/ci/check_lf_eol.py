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

"""[Role] CI gate: enforce Unix LF line endings across repository text files.

[Invariants] Exempts *.cmd, *.bat, and binary files; rejects any other text file containing CRLF.
[Timeouts & Locks] Single read-only scan (<0.2s); bounded git ls-files timeout (10s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXEMPT_SUFFIXES: frozenset[str] = frozenset({".cmd", ".bat"})
BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".7z",
        ".bin",
        ".db",
        ".dll",
        ".dylib",
        ".exe",
        ".gif",
        ".gz",
        ".ico",
        ".jpeg",
        ".jpg",
        ".pdf",
        ".png",
        ".pyc",
        ".pyd",
        ".pyo",
        ".safetensors",
        ".so",
        ".sqlite",
        ".sqlite3",
        ".tar",
        ".ttf",
        ".webp",
        ".whl",
        ".woff",
        ".woff2",
        ".xz",
        ".zip",
        ".zst",
    }
)
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)


def _iter_repo_files(root: Path) -> list[Path]:
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        proc = None

    if proc is not None and proc.returncode == 0:
        files: list[Path] = []
        for raw_entry in proc.stdout.split(b"\x00"):
            if not raw_entry:
                continue
            candidate = root / raw_entry.decode("utf-8", errors="surrogateescape")
            if candidate.is_file() and not candidate.is_symlink():
                files.append(candidate)
        return sorted(set(files))

    walked: list[Path] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_file() and not path.is_symlink():
            walked.append(path)
    return sorted(walked)


def _is_binary(path: Path, head: bytes) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    return b"\x00" in head


def check_repo(root: Path) -> list[str]:
    violations: list[str] = []
    for path in _iter_repo_files(root):
        if path.suffix.lower() in EXEMPT_SUFFIXES:
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            violations.append(f"{path.relative_to(root).as_posix()}: unreadable ({exc})")
            continue
        if _is_binary(path, data[:8192]):
            continue
        if b"\r\n" in data:
            violations.append(path.relative_to(root).as_posix())
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Unix LF line endings across repo files.")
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
        sys.stderr.write("CRLF line endings detected (Unix LF required):\n")
        for rel in violations:
            sys.stderr.write(f"  - {rel}\n")
        return 1
    sys.stdout.write(f"check_lf_eol: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
