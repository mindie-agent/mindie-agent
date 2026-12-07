# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Audit the Lean specification sources for proof escapes."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

FORBIDDEN_RE = re.compile(r"(?<![\w'])(?:sorry|sorryAx|admit|axiom|unsafe|implemented_by|extern|partial)(?![\w'])")
EXPECTED_LEAN_FILES = (
    "MindIESimSpec.lean",
    "AxiomCheck.lean",
    "MindIESimSpec/FourClock.lean",
    "MindIESimSpec/PrefetchAndLedger.lean",
    "MindIESimSpec/ShardingAndLayout.lean",
    "MindIESimSpec/RecoverSSM.lean",
    "MindIESimSpec/AllToAllRounds.lean",
    "MindIESimSpec/RooflineAndMesh.lean",
    "MindIESimSpec/OptimalityCertificate.lean",
    "MindIESimSpec/ClosureInvariants.lean",
)
_RAW_STRING_START = re.compile(r'(?<![\w\'])r(\#*)"')
_CHAR_LITERAL = re.compile(r"(?<![\w'])'(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|[^\n]))'")
_INTERPOLATED_START = re.compile(r'(?<![\w\'])(?:[sfm]!|println!|throwError)\s*"')


def strip_lean_comments_and_strings(text: str) -> str:
    """Mask comments and literal text, keeping code positions and interpolation terms."""
    cleaned = list(text)

    def mask(start: int, stop: int) -> None:
        cleaned[start:stop] = ("\n" if char == "\n" else " " for char in text[start:stop])

    def closing_delimiter(delimiter: str, start: int) -> int:
        stop = text.find(delimiter, start)
        if stop == -1:
            raise ValueError(f"unterminated literal or identifier (expected {delimiter!r})")
        return stop + len(delimiter)

    def quoted(start: int, *, interpolated: bool = False) -> int:
        segment = start
        cursor = start + 1
        while cursor < len(text):
            if text[cursor] == "\\":
                cursor += 2
                continue
            if text[cursor] == '"':
                mask(segment, cursor + 1)
                return cursor + 1
            if interpolated and text[cursor] == "{":
                mask(segment, cursor + 1)
                cursor = scan(cursor + 1, braces=1)
                segment = cursor - 1
            else:
                cursor += 1
        raise ValueError("unterminated string literal")

    def scan(cursor: int, *, braces: int = 0) -> int:
        while cursor < len(text):
            start = cursor
            if text.startswith("--", cursor):
                stop = text.find("\n", cursor)
                cursor = len(text) if stop == -1 else stop
            elif text.startswith("/-", cursor):
                depth = 1
                cursor += 2
                while cursor < len(text) and depth:
                    delimiter = text[cursor:cursor + 2]
                    if delimiter in ("/-", "-/"):
                        depth += 1 if delimiter == "/-" else -1
                        cursor += 2
                    else:
                        cursor += 1
                if depth:
                    raise ValueError("unterminated block comment")
            elif text[cursor] == '"':
                cursor = quoted(cursor)
                continue
            elif raw := _RAW_STRING_START.match(text, cursor):
                cursor = closing_delimiter('"' + raw[1], raw.end())
            elif char := _CHAR_LITERAL.match(text, cursor):
                cursor = char.end()
            elif interpolation := _INTERPOLATED_START.match(text, cursor):
                cursor = quoted(interpolation.end() - 1, interpolated=True)
                continue
            else:
                if braces:
                    braces += (text[cursor] == "{") - (text[cursor] == "}")
                    if not braces:
                        return cursor + 1
                cursor += 1
                continue
            mask(start, cursor)
        if braces:
            raise ValueError("unterminated string interpolation")
        return cursor

    scan(0)
    return "".join(cleaned)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=Path(__file__).resolve().parents[1] / "formal")
    formal = parser.parse_args(argv).formal_dir
    if not formal.is_dir():
        print(f"FAIL: missing formal directory: {formal}", file=sys.stderr)
        return 1

    paths = sorted(formal.rglob("*.lean"))
    missing = set(EXPECTED_LEAN_FILES) - {path.relative_to(formal).as_posix() for path in paths if path.is_file()}
    if missing:
        print(f"FAIL: missing Lean sources: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1

    failed = False
    for path in paths:
        try:
            code = strip_lean_comments_and_strings(path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True
            continue
        for match in FORBIDDEN_RE.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            print(f"{path}:{line}: forbidden Lean token {match[0]!r}", file=sys.stderr)
            failed = True
    if failed:
        return 1
    print(f"PASS: audited {len(paths)} Lean sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
