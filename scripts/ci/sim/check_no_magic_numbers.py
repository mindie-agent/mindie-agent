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

"""Differential numeric-literal gate for ``mindie_sim``.

[Role]
  Compare the working tree against a base commit and report numeric literals
  introduced by changed or new code.  Natural mathematics, structural indices
  (subscripts, slices, ``len`` comparisons and ``round`` digits) and genuine
  module/class-scope UPPER_SNAKE_CASE domain constants are accepted.  Numeric
  word aliases (``ZERO = 0``, ``_SIXTY_FOUR = 64``, ``THREE_FLOAT = 3.0``)
  are never accepted: they hide missing dynamic formulas behind a name.

[Invariants]
  * Booleans, ``None`` and strings are never numeric literals.
  * A unary +/- applied to a numeric constant is one literal occurrence.
  * Tautological number-word assignments are always reported, even when the
    assigned value is a natural literal, and even inside a function body.
  * An allowed UPPER_SNAKE_CASE constant must be a direct module/class-body
    assignment whose name carries a real domain noun.
  * Statement identity is value-masked AST plus enclosing scope, so a moved
    literal is new code while an untouched statement is grandfathered.
  * Untracked implementation files are part of the comparison.

[Timeouts & Locks]
  Bounded subprocess calls to git; no background work or locks.

[Side-Effect Policy]
  Read-only: never writes product files, index state or repository metadata.
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

IMPLEMENTATION_ROOT = 'mindie_agent/sim'
PHYSICS_CORE_ROOTS = (
    'mindie_agent/sim/prediction',
    'mindie_agent/sim/primitives',
    'mindie_agent/sim/backends',
    'mindie_agent/sim/catalog',
    'mindie_agent/sim/templates',
)
PYTHON_SUFFIX = ".py"
NUMERIC_PLACEHOLDER = "__NUM__"
EXIT_OK = 0
EXIT_VIOLATIONS = 1
EXIT_USAGE = 2

# Mathematical identities, sign, parity / FMA factor, half/quarter, and the standard
# decimal / binary unit-conversion bases.  Floating-point tolerances in the
# 1e-6 .. 1e-12 decade are structural comparison aids, not physics constants.
NATURAL_INT_LITERALS = frozenset({
    -2, -1, 0, 1, 2, 100, 1000, 1024, 1_000_000, 1_000_000_000,
})
NATURAL_FLOAT_LITERALS = frozenset({
    -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0,
    100.0, 1000.0, 1024.0, 1_000_000.0, 1_000_000_000.0,
    1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12,
})
BIT_WIDTH_INT_LITERALS = frozenset({4, 8, 16, 32, 64})
_BIT_BYTE_CONTEXT_RE = re.compile(
    r"(?:bit|bits|byte|bytes|dtype|nibble|word|align|pack|elem|fp\d+|bf\d+|int\d+|uint\d+|mxfp\d+)",
    re.IGNORECASE,
)

_TAUTOLOGICAL_TOKENS = frozenset({
    # Cardinal words
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
    "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN",
    "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY", "THIRTY",
    "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY", "HUNDRED",
    "THOUSAND", "MILLION", "BILLION",
    # Fractional / tuple-count words without a domain noun
    "HALF", "QUARTER", "THIRD", "THIRDS",
    # Ordinal / positional words without a domain noun
    "FIRST", "SECOND", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH",
    "NINTH", "TENTH", "LAST",
    # Sign / type / filler tokens
    "NEG", "NEGATIVE", "POS", "POSITIVE", "MINUS", "PLUS",
    "FLOAT", "INT", "INTEGER", "F", "I", "VAL", "VALUE",
    "NUM", "NUMBER", "NUMERIC", "CONST", "CONSTANT", "LITERAL", "LIT",
    "NONE",
})
_TAUTOLOGICAL_TRAILING_WORDS = frozenset({
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
    "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN",
    "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY", "THIRTY",
    "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY", "HUNDRED",
    "THOUSAND", "MILLION", "BILLION", "HALF", "QUARTER", "THIRD", "THIRDS",
    "FIRST", "SECOND", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH",
    "NINTH", "TENTH", "LAST",
})
_DIGIT_TOKEN_RE = re.compile(r"^[FNI]?\d+(?:P\d+)?$")
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_CALIBRATED_TIMING_RULE = "MN_CALIBRATED_TIMING_CONSTANT"
_TIMING_NAME = re.compile(
    r"(?:^|_)(?:TIMING|LATENCY|DURATION|OVERHEAD|BW|BANDWIDTH|THROUGHPUT|"
    r"[KMGTP]BPS|[KMGTP]B_PER_S|NS|US|MS|NSEC|USEC|MSEC|SECONDS|NANOSECONDS|"
    r"MICROSECONDS|MILLISECONDS|SKU)(?:_|$)"
)
_TIME_UNITS = r"(?:NS|US|MS|S|NSEC|USEC|MSEC|SEC|MIN|HR|NANOSECONDS|MICROSECONDS|MILLISECONDS|SECONDS|MINUTES|HOURS)"
_UNIT_CONVERSION = re.compile(
    rf"{_TIME_UNITS}_PER_{_TIME_UNITS}"
    r"|BITS_PER_BYTE|BYTES_PER_(?:KIB|MIB|GIB|TIB|KB|MB|GB|TB|WORD)"
)
_ARCHITECTURE_SPEC = re.compile(
    r"(?:(?:[A-Z]+\d+|[A-Z0-9]+)_)*(?:SRAM|L0[A-C]?|L1|UB|L2|HBM)_"
    r"(?:CAPACITY(?:_BYTES)?|(?:SIZE_)?BYTES|(?:SIZE_)?[KMGT]I?B)"
    r"|(?:[A-Z0-9]+_)*(?:ALIGNMENT|ALIGN_BYTES|TILE_SIZE|TILE_ROWS|TILE_COLS|BITWIDTH|BIT_WIDTH)"
)


@dataclass(frozen=True)
class Occurrence:
    value: object
    key: str
    line: int
    path: str
    context: str
    kind: str = "literal"
    name: str = ""


def _is_numeric_node(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float, complex))
        and not isinstance(node.value, bool)
    )


def _statement_context(node: ast.stmt, path: str) -> str:
    snippet = ast.unparse(node).strip().splitlines()[0]
    return f"{path}: {snippet[:80]}"


class _Masker(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant):
        if _is_numeric_node(node):
            return ast.Constant(value=NUMERIC_PLACEHOLDER)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp):
        if isinstance(node.op, (ast.USub, ast.UAdd)) and _is_numeric_node(node.operand):
            return ast.Constant(value=NUMERIC_PLACEHOLDER)
        return self.generic_visit(node)


def _masked_statement(node: ast.stmt) -> str:
    """Structural identity with numeric values and unary signs masked."""
    return ast.dump(_Masker().visit(deepcopy(node)), include_attributes=False)


def _is_tautological_name(name: str) -> bool:
    tokens = [tok for tok in name.strip("_").split("_") if tok]
    if not tokens:
        return False
    if all(
        tok in _TAUTOLOGICAL_TOKENS or bool(_DIGIT_TOKEN_RE.match(tok))
        for tok in tokens
    ):
        return True
    # A number word in final position after a bare feature abbreviation
    # (``_MTP_THREE``) carries no domain meaning.  Genuine unit nouns
    # (``MS_PER_SECOND``, ``PARTS_PER_MILLION``) and domain-qualified names
    # (``DEPTH_ONE``, ``FOUR_KIB``) remain legitimate.
    if tokens[-1] in _TAUTOLOGICAL_TRAILING_WORDS and "PER" not in tokens:
        return any(tok in {"MTP"} for tok in tokens[:-1])
    return False


def _is_natural_literal(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if type(value) is int:
        return value in NATURAL_INT_LITERALS
    if type(value) is float:
        return value in NATURAL_FLOAT_LITERALS
    return False


def _parents(tree: ast.Module) -> dict[ast.AST, ast.AST]:
    table: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            table[child] = parent
    return table


def _owner_statement(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.stmt | None:
    current: ast.AST | None = node
    while current is not None and not isinstance(current, ast.stmt):
        current = parents.get(current)
    return current if isinstance(current, ast.stmt) else None


def _scope_key(node: ast.stmt, parents: dict[ast.AST, ast.AST]) -> str:
    names: list[str] = []
    current: ast.AST | None = parents.get(node)
    while current is not None and not isinstance(current, ast.Module):
        if isinstance(current, _SCOPE_NODES):
            names.append(f"{type(current).__name__}:{current.name}")
        current = parents.get(current)
    return "/".join(reversed(names))


def _assignment_target_names(node: ast.stmt) -> list[str] | None:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
        return None
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    names: list[str] = []
    for target in targets:
        if not isinstance(target, ast.Name):
            return None
        names.append(target.id)
    return names or None


def _statement_is_tautological_const(node: ast.stmt) -> bool:
    names = _assignment_target_names(node)
    if not names:
        return False
    return any(name.isupper() and _is_tautological_name(name) for name in names)


def _statement_is_allowed(
    node: ast.stmt, parents: dict[ast.AST, ast.AST]
) -> bool:
    scope = parents.get(node)
    if not isinstance(scope, (ast.Module, ast.ClassDef)):
        return False
    names = _assignment_target_names(node)
    if not names:
        return False
    return all(
        name and name.isupper() and not _is_tautological_name(name)
        for name in names
    )


def _calibrated_timing_name(
    path: str, owner: ast.stmt, parents: dict[ast.AST, ast.AST], node: ast.AST,
) -> str:
    if not path.startswith("mindie_agent/sim/prediction/") or not isinstance(owner, (ast.Assign, ast.AnnAssign)):
        return ""
    scope = parents.get(owner)
    while scope is not None and not isinstance(scope, (ast.Module, *_SCOPE_NODES)):
        scope = parents.get(scope)
    if not isinstance(scope, (ast.Module, ast.ClassDef)) or owner.value is None:
        return ""
    ancestor = node
    while ancestor is not owner.value:
        ancestor = parents[ancestor]
        if ancestor is owner:
            return ""
    for name in _assignment_target_names(owner) or ():
        label = name.strip("_").upper()
        if _TIMING_NAME.search(label) and not (_UNIT_CONVERSION.fullmatch(label) or _ARCHITECTURE_SPEC.fullmatch(label)):
            return name
    return ""


def _in_structural_ast_position(
    node: ast.AST, parents: dict[ast.AST, ast.AST]
) -> bool:
    """Exempt slice/subscript indices, len(...) comparisons, and round(..., n)."""
    cur = node
    parent = parents.get(cur)
    if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, (ast.USub, ast.UAdd)):
        cur = parent
        parent = parents.get(cur)
    # 1) Subscript index or slice bound: x[0], x[-1], shape[-2:], hit[3]
    anc = parent
    while anc is not None and not isinstance(anc, ast.stmt):
        if isinstance(anc, ast.Subscript):
            probe: ast.AST | None = cur
            while probe is not None and probe is not anc:
                if probe is anc.slice:
                    return True
                probe = parents.get(probe)
        anc = parents.get(anc)
    # 2) Comparison against len(...), including chained comparisons.
    anc = parent
    while anc is not None and not isinstance(anc, ast.stmt):
        if isinstance(anc, ast.Compare):
            operands = [anc.left, *anc.comparators]
            if any(
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Name)
                and item.func.id == "len"
                for item in operands
            ):
                return True
        anc = parents.get(anc)
    # 3) round(value, ndigits)
    if (
        isinstance(parent, ast.Call)
        and isinstance(parent.func, ast.Name)
        and parent.func.id == "round"
        and len(parent.args) == 2
        and parent.args[1] is cur
    ):
        return True
    # 4) Standard bit/byte widths {4, 8, 16, 32, 64} in bit-shifts (1 << N) and dtype/unit conversions.
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value in BIT_WIDTH_INT_LITERALS:
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.LShift, ast.RShift)) and parent.right is cur:
            return True
        owner = _owner_statement(node, parents)
        if owner is not None and _BIT_BYTE_CONTEXT_RE.search(ast.unparse(owner)):
            if isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
                return True
            if isinstance(parent, (ast.Compare, ast.Dict, ast.Call)):
                return True
    return False


def _value_key(value: object) -> tuple[str, str]:
    return (type(value).__name__, repr(value))


def _numeric_occurrences(
    tree: ast.Module,
) -> list[tuple[ast.stmt, object, int, ast.AST, dict[ast.AST, ast.AST]]]:
    parents = _parents(tree)
    result: list[tuple[ast.stmt, object, int, ast.AST, dict[ast.AST, ast.AST]]] = []
    for node in ast.walk(tree):
        if not _is_numeric_node(node):
            continue
        owner = _owner_statement(node, parents)
        if owner is None:
            continue
        parent = parents.get(node)
        value = node.value
        line = node.lineno
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, (ast.USub, ast.UAdd)):
            value = (-1 if isinstance(parent.op, ast.USub) else 1) * value
            line = parent.lineno
        result.append((owner, value, line, node, parents))
    return result


def _occurrence_key(
    owner: ast.stmt, node: ast.AST, parents: dict[ast.AST, ast.AST]
) -> str:
    key = _masked_statement(owner)
    if _assignment_target_names(owner):
        key = f"{key}@{_scope_key(owner, parents)}"
    return key


def _collect(tree: ast.Module, path: str) -> list[Occurrence]:
    occurrences: list[Occurrence] = []
    for owner, value, line, node, parents in _numeric_occurrences(tree):
        names = _assignment_target_names(owner) or []
        tautological = _statement_is_tautological_const(owner)
        calibrated = _calibrated_timing_name(path, owner, parents, node)
        if calibrated:
            flagged = True
            kind = _CALIBRATED_TIMING_RULE
            name = calibrated
        elif tautological:
            flagged = True
            kind = "tautological"
            name = next(n for n in names if n.isupper() and _is_tautological_name(n))
        elif _statement_is_allowed(owner, parents):
            flagged = False
            kind = "constant"
            name = ""
        else:
            flagged = not (
                _is_natural_literal(value)
                or _in_structural_ast_position(node, parents)
            )
            kind = "literal"
            name = ""
        if not flagged:
            continue
        occurrences.append(Occurrence(
            value,
            _occurrence_key(owner, node, parents),
            line,
            path,
            _statement_context(owner, path),
            kind,
            name,
        ))
    return occurrences


def _grandfathered(tree: ast.Module, path: str) -> Counter:
    counts: Counter = Counter()
    for owner, value, _line, node, parents in _numeric_occurrences(tree):
        if _statement_is_allowed(owner, parents) and not _calibrated_timing_name(path, owner, parents, node):
            continue
        counts[(_occurrence_key(owner, node, parents), _value_key(value))] += 1
    return counts


def _git(root: Path, *args: str) -> str:
    kwargs: dict[str, object] = {}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        **kwargs,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "git " + " ".join(args) + " failed: " + completed.stderr.strip()
        )
    return completed.stdout


def _is_physics_core_path(rel: str) -> bool:
    posix = rel.replace("\\", "/")
    return posix.endswith(PYTHON_SUFFIX) and any(
        posix.startswith(prefix + "/") for prefix in PHYSICS_CORE_ROOTS
    )


def _load_base_modules(root: Path, base: str, changed: list[str]) -> dict[str, ast.Module]:
    result: dict[str, ast.Module] = {}
    names = set(_git(root, "ls-tree", "-r", "--name-only", base, "--", IMPLEMENTATION_ROOT).splitlines())
    for name in sorted(names.intersection(changed)):
        text = _git(root, "show", f"{base}:{name}")
        try:
            result[name] = ast.parse(text)
        except SyntaxError:
            continue
    return result


def _changed_files(root: Path, base: str, target: str | None) -> list[str]:
    refs = (base, target) if target else (base,)
    diff = _git(root, "diff", "--no-renames", "--name-only", "--diff-filter=ACM", *refs, "--", IMPLEMENTATION_ROOT)
    untracked = "" if target else _git(
        root, "ls-files", "--others", "--exclude-standard", "--", IMPLEMENTATION_ROOT
    )
    names = {line for line in diff.splitlines() if _is_physics_core_path(line)}
    names.update(line for line in untracked.splitlines() if _is_physics_core_path(line))
    return sorted(names)


def check(root: Path, base: str, target: str | None = None) -> tuple[list[Occurrence], int]:
    base = _git(root, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
    if target:
        target = _git(root, "rev-parse", "--verify", "--end-of-options", f"{target}^{{commit}}").strip()
    changed = _changed_files(root, base, target)
    base_modules = _load_base_modules(root, base, changed) if changed else {}
    violations: list[Occurrence] = []
    checked = 0
    for name in changed:
        path = root / name
        if not target and not path.is_file():
            continue
        try:
            source = _git(root, "show", f"{target}:{name}") if target else path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise RuntimeError(f"cannot parse {name}: {exc}") from exc
        checked += 1
        occurrences = _collect(tree, name)
        remaining = _grandfathered(base_modules[name], name) if name in base_modules else Counter()
        for item in occurrences:
            key = (item.key, _value_key(item.value))
            if remaining[key] > 0:
                remaining[key] -= 1
            else:
                violations.append(item)
    return violations, checked


def _render(violations: list[Occurrence]) -> str:
    buffer = io.StringIO()
    for item in violations:
        if item.kind == "tautological":
            detail = f"tautological numeric constant {item.name} = {item.value!r}"
        elif item.kind == _CALIBRATED_TIMING_RULE:
            detail = f"[{item.kind}] calibrated timing constant {item.name} = {item.value!r}"
        else:
            detail = f"new numeric literal {item.value!r}"
        buffer.write(
            f"{item.path}:{item.line}: {detail} "
            f"in {item.context.split(': ', 1)[-1]}\n"
        )
    buffer.write(f"new numeric literal violations: {len(violations)}\n")
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base commit to compare against")
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--target", "--head", help="target commit (default: worktree)")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        violations, checked = check(root, args.base, args.target)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    sys.stdout.write(_render(violations))
    if checked:
        print(f"changed implementation files checked: {checked}")
    return EXIT_VIOLATIONS if violations else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
