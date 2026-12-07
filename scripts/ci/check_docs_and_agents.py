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

"""[Role] CI gate: enforce root & scoped AGENTS.md budgets, Markdown links, and zero local paths.

[Invariants]
- Root AGENTS.md must exist, <= 40 lines, and <= 800 estimated words/tokens.
- Scoped subtree **/AGENTS.md files must stay <= 60 lines and <= 900 estimated words/tokens.
- Relative Markdown links in active docs and all AGENTS.md files must resolve to existing targets.
- Active Markdown docs and all AGENTS.md files must not leak local machine absolute paths.
- Gracefully skips docs/archive/ checks when docs/archive/ does not yet exist.
[Timeouts & Locks] Pure read-only static scan (<0.2s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

MAX_AGENTS_LINES = 40
MAX_AGENTS_TOKENS = 800
MAX_SCOPED_AGENTS_LINES = 60
MAX_SCOPED_AGENTS_TOKENS = 900

SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "dist", "build", "__pycache__"}
)
EXTERNAL_PREFIXES: tuple[str, ...] = (
    "http://",
    "https://",
    "mailto:",
    "file://",
    "conversation://",
    "mindie://",
)

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+")
_FENCE_RE = re.compile(r"(^|\n)```[^\n]*\n.*?(\n```(?=\n|$)|$)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"(?<!\!)\[[^\]]+\]\(([^)]+)\)")

# Constructed dynamically so source-tree redaction scanners never false-positive on this gate.
_LOCAL_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "/"
    + r"(?:Users|home)/"
    + r"|[A-Za-z]:\\"
    + r"Users\\"
    + r")[^\s`'\")\]>]+"
)


def _estimate_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def _strip_code(text: str) -> str:
    without_fences = _FENCE_RE.sub("\n", text)
    return _INLINE_CODE_RE.sub("", without_fences)


def _iter_agents_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for path in sorted(root.rglob("AGENTS.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if rel_parts[:2] == ("plugins", "generated"):
            continue
        if path.is_file() and not path.is_symlink():
            found.append(path)
    return found


def _iter_markdown_files(root: Path) -> list[Path]:
    seen: set[Path] = set()
    found: list[Path] = []

    def _add(candidate: Path) -> None:
        if candidate not in seen and candidate.is_file() and not candidate.is_symlink():
            seen.add(candidate)
            found.append(candidate)

    for top_md in sorted(root.glob("*.md")):
        _add(top_md)
    for agents_md in _iter_agents_files(root):
        _add(agents_md)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for path in sorted(docs_dir.rglob("*.md")):
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            _add(path)
    return found


def _check_single_agents_budget(
    agents_path: Path,
    root: Path,
    *,
    max_lines: int,
    max_tokens: int,
) -> list[str]:
    rel = agents_path.relative_to(root).as_posix()
    text = agents_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tokens = _estimate_tokens(text)
    violations: list[str] = []
    if len(lines) > max_lines:
        violations.append(f"{rel}: {len(lines)} lines exceeds budget <= {max_lines}")
    if tokens > max_tokens:
        violations.append(f"{rel}: ~{tokens} words/tokens exceeds budget <= {max_tokens}")
    return violations


def _check_agents_budget(root: Path) -> list[str]:
    agents_path = root / "AGENTS.md"
    if not agents_path.is_file():
        return ["AGENTS.md: missing repository AGENTS.md"]
    violations = _check_single_agents_budget(
        agents_path,
        root,
        max_lines=MAX_AGENTS_LINES,
        max_tokens=MAX_AGENTS_TOKENS,
    )
    for scoped_path in _iter_agents_files(root):
        if scoped_path == agents_path:
            continue
        violations.extend(
            _check_single_agents_budget(
                scoped_path,
                root,
                max_lines=MAX_SCOPED_AGENTS_LINES,
                max_tokens=MAX_SCOPED_AGENTS_TOKENS,
            )
        )
    return violations


def _check_markdown_file(path: Path, root: Path) -> list[str]:
    rel = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8")
    violations: list[str] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        match = _LOCAL_ABS_PATH_RE.search(line)
        if match is not None:
            violations.append(f"{rel}:{lineno}: forbidden local machine absolute path")

    cleaned = _strip_code(text)
    for match in _MD_LINK_RE.finditer(cleaned):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith("#"):
            continue
        if raw_target.startswith("<") and raw_target.endswith(">"):
            raw_target = raw_target[1:-1].strip()
        target_part = raw_target.split()[0]
        if target_part.startswith(EXTERNAL_PREFIXES):
            continue
        path_only = unquote(target_part.split("#", 1)[0].split("?", 1)[0])
        if not path_only:
            continue
        resolved = (path.parent / path_only).resolve()
        if not resolved.exists():
            violations.append(f"{rel}: broken relative link -> {raw_target}")
    return violations


def _check_archive_dir(root: Path) -> list[str]:
    archive_dir = root / "docs" / "archive"
    if not archive_dir.is_dir():
        return []
    violations: list[str] = []
    for path in sorted(archive_dir.rglob("*.md")):
        if path.name == "README.md" or not path.is_file():
            continue
        if not path.read_text(encoding="utf-8").strip():
            violations.append(f"{path.relative_to(root).as_posix()}: empty archived document")
    return violations


def check_repo(root: Path) -> list[str]:
    violations = _check_agents_budget(root)
    for md_path in _iter_markdown_files(root):
        violations.extend(_check_markdown_file(md_path, root))
    violations.extend(_check_archive_dir(root))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify AGENTS.md budget, Markdown links, and zero local paths."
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
        sys.stderr.write("check_docs_and_agents violations:\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_docs_and_agents: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
