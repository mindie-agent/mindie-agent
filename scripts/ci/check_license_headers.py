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

"""[Role] CI gate: enforce Huawei Mulan PSL v2 license headers across repo source files.
[Invariants] Validates copyright year range (start <= end) and Mulan PSL v2 notice; `--fix` stamps LF-only headers.
[Timeouts & Locks] Pure stdlib static scan (<0.3s). [Side-Effect Policy] Read-only unless `--fix` is passed.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

TARGET_DIRS, ROOT_FILES = ("mindie_agent", "scripts", "packages", "tests"), ("install.sh", "install.ps1")
HASH_EXTS = frozenset({".py", ".sh", ".ps1"})
BLOCK_EXTS = frozenset({".c", ".h", ".js", ".mjs", ".ts"})
ALL_EXTS = HASH_EXTS | BLOCK_EXTS
SKIP_DIRS = frozenset({"__pycache__", "node_modules", ".venv", ".git"})

COPYRIGHT_RE = re.compile(r"Copyright \(c\) Huawei Technologies Co\., Ltd\. (\d{4})-(\d{4})\. All rights reserved\.")
_ENCODING_RE = re.compile(r"^#.*coding[:=]\s*[-\w.]+")
_SPDX_RE = re.compile(r"^(?:#|//)\s*SPDX-License-Identifier:\s*MulanPSL-2\.0\s*$|^/\*\s*SPDX-License-Identifier:\s*MulanPSL-2\.0\s*\*/\s*$")
_NOTICE = (
    "MindIE is licensed under Mulan PSL v2.",
    "You can use this software according to the terms and conditions of the Mulan PSL v2.",
    "You may obtain a copy of Mulan PSL v2 at:",
    "         http://license.coscl.org.cn/MulanPSL2",
    'THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,',
    "EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,",
    "MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.",
    "See the Mulan PSL v2 for more details.",
)
_NOTICE_STRIPPED = tuple(line.strip() for line in _NOTICE)


def _split_preamble(lines: list[str]) -> tuple[list[str], list[str]]:
    idx = 1 if lines and lines[0].startswith("#!") else 0
    if idx < len(lines) and _ENCODING_RE.match(lines[idx]):
        idx += 1
    return lines[:idx], lines[idx:]


def _valid_copyright(line: str) -> bool:
    m = COPYRIGHT_RE.search(line)
    return m is not None and int(m.group(1)) <= int(m.group(2))


def _build_header(suffix: str, years: str = "2026-2026") -> list[str]:
    body = (f"Copyright (c) Huawei Technologies Co., Ltd. {years}. All rights reserved.", *_NOTICE)
    return [f"# {s}" for s in body] if suffix.lower() in HASH_EXTS else ["/*", *(f" * {s}" for s in body), " */"]


def strip_license_header(text: str) -> str:
    """Strip ONLY the standard leading Mulan license header block + at most 1 following blank line."""
    preamble, rest = _split_preamble(text.splitlines(keepends=True))
    consumed = 0
    if len(rest) >= 9 and rest[0].startswith("#") and _valid_copyright(rest[0]) and all(
        rest[i].startswith("#") and rest[i][1:].strip() == _NOTICE_STRIPPED[i - 1] for i in range(1, 9)
    ):
        consumed = 9
    elif len(rest) >= 11 and rest[0].strip() == "/*" and rest[10].strip() == "*/" and rest[1].lstrip().startswith("*") and _valid_copyright(rest[1]) and all(
        rest[i].lstrip().startswith("*") and rest[i].lstrip()[1:].strip() == _NOTICE_STRIPPED[i - 2] for i in range(2, 10)
    ):
        consumed = 11
    if not consumed:
        return text
    skip_blank = 1 if len(rest) > consumed and not rest[consumed].strip() else 0
    return "".join(preamble) + "".join(rest[consumed + skip_blank :])


def _normalize_exclude_prefixes(exclude_prefixes: Sequence[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw in exclude_prefixes or ():
        cleaned = raw.replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if cleaned:
            normalized.append(cleaned)
    return tuple(normalized)


def _is_excluded(rel_posix: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if prefix.endswith("/"):
            if rel_posix.startswith(prefix):
                return True
        elif rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def iter_target_files(
    root: Path, *, exclude_prefixes: Sequence[str] = ()
) -> list[Path]:
    prefixes = _normalize_exclude_prefixes(exclude_prefixes)
    files = [
        p for d in TARGET_DIRS if (root / d).is_dir() for p in (root / d).rglob("*")
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in ALL_EXTS
        and not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
        and not _is_excluded(p.relative_to(root).as_posix(), prefixes)
    ]
    files.extend(
        p for name in ROOT_FILES
        if (p := root / name).is_file() and not p.is_symlink()
        and not _is_excluded(p.relative_to(root).as_posix(), prefixes)
    )
    return sorted(set(files), key=lambda p: p.relative_to(root).as_posix())


def validate_source(text: str, suffix: str) -> str | None:
    _, rest = _split_preamble(text.splitlines())
    start = next((i for i, line in enumerate(rest) if line.strip()), len(rest))
    if start >= len(rest):
        return "missing leading Huawei Mulan PSL v2 license header"
    if suffix.lower() in HASH_EXTS:
        if not rest[start].startswith("#"):
            return "missing leading Huawei Mulan PSL v2 license header"
        end = next((i for i in range(start, len(rest)) if not rest[i].startswith("#")), len(rest))
        block = "\n".join(rest[start:end])
    else:
        if not rest[start].lstrip().startswith("/*"):
            return "missing leading Huawei Mulan PSL v2 license header"
        end = next((i for i in range(start, len(rest)) if "*/" in rest[i]), -1)
        if end < 0:
            return "unclosed leading block comment"
        block = "\n".join(rest[start : end + 1])
    m = COPYRIGHT_RE.search(block)
    if m is None:
        return "missing valid Huawei copyright line in header block"
    if int(m.group(1)) > int(m.group(2)):
        return f"invalid copyright year range {m.group(1)}-{m.group(2)} (start > end)"
    missing = next((req for req in _NOTICE_STRIPPED if req not in block), None)
    return f"missing Mulan PSL v2 notice line: {missing}" if missing else None


def apply_license_header(text: str, suffix: str) -> str:
    if validate_source(text, suffix) is None:
        return text
    preamble, rest = _split_preamble(text.splitlines())
    while rest and (not rest[0].strip() or _SPDX_RE.match(rest[0].strip())):
        rest.pop(0)
    return "\n".join([*preamble, *_build_header(suffix), *(["", *rest] if rest else [])]) + "\n"


def scan_tree(
    root: Path, *, fix: bool = False, exclude_prefixes: Sequence[str] = ()
) -> tuple[list[str], int]:
    violations, fixed = [], 0
    for path in iter_target_files(root, exclude_prefixes=exclude_prefixes):
        text = path.read_text(encoding="utf-8")
        if fix and (updated := apply_license_header(text, path.suffix)) != text:
            path.write_bytes(updated.encode("utf-8"))
            fixed += 1
            text = updated
        if (err := validate_source(text, path.suffix)) is not None:
            violations.append(f"{path.relative_to(root).as_posix()}: {err}")
    return violations, fixed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or stamp Huawei Mulan PSL v2 license headers.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--fix", action="store_true", help="Stamp missing headers (default 2026-2026).")
    parser.add_argument(
        "--exclude-prefix",
        action="append",
        default=[],
        metavar="PREFIX",
        help="Optional repo-relative POSIX prefix to skip (repeatable; default scans all targets).",
    )
    args = parser.parse_args(argv)
    violations, fixed = scan_tree(
        args.root.resolve(), fix=args.fix, exclude_prefixes=args.exclude_prefix
    )
    if violations:
        print("\n".join(f"[FAIL] {item}" for item in violations), file=sys.stderr)
        print(f"[FAIL] license-headers-gate: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    print(f"[OK] license-headers-gate: 0 violations{f' ({fixed} stamped)' if args.fix else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
