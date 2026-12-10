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

"""Check changed Python lines for defensive production code and hedged tests.

A nonempty `# anti-defensive-allow: <reason>` comment on or immediately above a
broad handler documents a process boundary. The handler must still report
failure through its return value or exit status. The comment applies only to AD001.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path, PurePosixPath

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFINITIONS = (*_FUNCTIONS, ast.ClassDef)
_SCOPES = (*_DEFINITIONS, ast.Lambda)
_ASSIGNMENTS = (ast.Assign, ast.AnnAssign, ast.NamedExpr)
_NON_CODE_TOKENS = {
    tokenize.ENCODING, tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE,
    tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER,
}
_SHIM_SUFFIXES = ("_fallback", "_legacy", "_compat", "_old", "_backup", "_copy")
_CLASS_SHIM_SUFFIXES = ("Fallback", "Legacy", "Compat", "Old", "Backup", "Copy")
_DEGRADATION_NOTIFIERS = {"_notify_degraded", "record_degraded"}
_ALLOW = "# anti-defensive-allow:"
_TEST_ASSERTION = "AD006_SLOPPY_TEST_ASSERTION"
_OUTCOME_FIELDS = {"rc", "returncode", "exit_code", "status", "verdict"}
_HUNK = re.compile(rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_MESSAGES = {
    "AD001_BROAD_EXCEPT": "Catch specific exceptions or propagate the failure.",
    "AD002_SILENT_DEFAULT_MASKING": "Preserve the failure instead of substituting a default or success.",
    "AD003_DEFENSIVE_TYPE_PYRAMID": "Validate at ingress and use the typed interface directly.",
    "AD004_FORBIDDEN_SHIM_NAME": "Replace the superseded implementation without adding a shim name.",
    "AD005_MUTATION_OR_MONKEYPATCH": "Avoid bypassing object, class, or module ownership.",
    _TEST_ASSERTION: "Assert one expected outcome unconditionally and skip only for explicit prerequisites.",
}


@dataclass(frozen=True, slots=True, order=True)
class Finding:
    file: str
    line: int
    rule: str
    message: str


@dataclass(frozen=True, slots=True)
class ChangedFile:
    path: str
    blob: str
    lines: tuple[int, ...]
    new_name: bool


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=True, timeout=30
    ).stdout


def _commit(root: Path, ref: str) -> str:
    return _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").strip().decode("ascii")


def _patch_lines(patch: bytes) -> dict[str, tuple[int, ...]]:
    changed: dict[str, tuple[int, ...]] = {}
    for section in (b"\n" + patch).split(b"\ndiff --git ")[1:]:
        header, *hunks = section.split(b"\n@@ ")
        if not hunks:
            continue
        name = next(line.removeprefix(b"+++ ") for line in header.split(b"\n") if line.startswith(b"+++ "))
        if name == b"/dev/null":
            continue
        # Git quotes tabs, backslashes and non-ASCII bytes using C escapes.
        name = ast.literal_eval("b" + name.decode("ascii")) if name.startswith(b'"') else name.removesuffix(b"\t")
        lines: list[int] = []
        for hunk in hunks:
            match = _HUNK.match(b"@@ " + hunk)
            if match is None:
                raise ValueError("Invalid Git hunk header")
            start, count = match.groups()
            first = int(start)
            lines.extend(range(first, first + (int(count) if count is not None else 1)))
        changed[os.fsdecode(name.removeprefix(b"b/"))] = tuple(lines)
    return changed


def _changed_files(root: Path, base: str, head: str | None, *paths: str) -> list[ChangedFile]:
    refs = [base] if head is None else [base, head]
    diff = _git(
        root, "-c", "core.quotePath=true", "diff", "--raw", "-z", "--patch", "-U0",
        "--inter-hunk-context=0", "--no-abbrev", "--no-color", "--no-ext-diff",
        "--no-textconv", "--no-relative", "--submodule=short", "--text", "--find-renames", "--dst-prefix=b/",
        *refs, "--", *paths,
    )
    if not diff:
        return []
    raw, _, patch = diff.partition(b"\0\0")
    lines_by_path = _patch_lines(patch)
    records = iter(raw.split(b"\0"))
    files = []
    for metadata in records:
        _, mode, _, blob, status = metadata.decode("ascii").split()
        old_path = PurePosixPath(os.fsdecode(next(records)))
        path = PurePosixPath(os.fsdecode(next(records))) if status.startswith(("R", "C")) else old_path
        if not mode.startswith("100"):
            continue
        name = path.as_posix()
        new_name = status == "A" or (status.startswith(("R", "C")) and old_path.name != path.name)
        files.append(ChangedFile(name, blob, lines_by_path.get(name, ()), new_name))
    return files


def _dotted(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _constant(node: ast.AST | None) -> object:
    return node.value if isinstance(node, ast.Constant) else node


def _field(node: ast.AST) -> object:
    if isinstance(node, ast.Subscript):
        return _constant(node.slice)
    return _dotted(node).rsplit(".", 1)[-1]


def _fields(node: ast.AST | None) -> Iterator[tuple[object, ast.AST, ast.expr]]:
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is not None:
                yield _constant(key), key, value
    elif isinstance(node, ast.Call):
        yield from ((kw.arg, kw, kw.value) for kw in node.keywords)


def _empty(node: ast.expr) -> bool:
    return (
        isinstance(node, (ast.List, ast.Tuple)) and not node.elts
        or isinstance(node, ast.Dict) and not node.keys
        or isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value == 0
    )


def _broad(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Tuple):
        return any(_broad(item) for item in node.elts)
    return node is None or _dotted(node) in {
        "Exception", "BaseException", "builtins.Exception", "builtins.BaseException",
    }


def _main_guard(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
        and _dotted(node.test.left) == "__name__" and _constant(node.test.comparators[0]) == "__main__"
    )


def _nonzero(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value != 0


def _exit_failure(node: ast.Call) -> bool:
    return len(node.args) == 1 and (_nonzero(node.args[0]) or isinstance(_constant(node.args[0]), str))


def _failure_return(value: ast.expr | None) -> bool:
    return value is not None and (
        _nonzero(value) or any(
            key == "ok" and _constant(field) is False for key, _, field in _fields(value)
        )
    )


def _failure_block(
    body: list[ast.stmt], following: bool = False, *, bare_raise: bool = False,
) -> bool:
    """Require a failure (or a bare re-raise) on each path through a handler."""
    system_exit = {"SystemExit", "builtins.SystemExit"}
    failure = following
    for stmt in reversed(body):
        if isinstance(stmt, ast.Return):
            failure = not bare_raise and _failure_return(stmt.value)
        elif isinstance(stmt, ast.Raise):
            if bare_raise:
                failure = stmt.exc is None
            elif isinstance(stmt.exc, ast.Call) and _dotted(stmt.exc.func) in system_exit:
                failure = _exit_failure(stmt.exc)
            else:
                failure = _dotted(stmt.exc) not in system_exit
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if _dotted(stmt.value.func) in {"sys.exit", "os._exit", "exit", "quit"}:
                failure = not bare_raise and _exit_failure(stmt.value)
        elif isinstance(stmt, ast.If):
            failure = _failure_block(stmt.body, failure, bare_raise=bare_raise) and _failure_block(
                stmt.orelse, failure, bare_raise=bare_raise
            )
        elif not isinstance(stmt, (
            ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Pass, ast.Assert, ast.Delete,
            ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
        )):
            failure = False
    return failure


def _probe(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _dotted(node.func) in {"getattr", "hasattr"}


def _reflection_guard(node: ast.Call) -> bool:
    kind = _dotted(node.func)
    return kind == "hasattr" or (kind == "getattr" and len(node.args) == 3)


def _outcome_field(node: ast.expr) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
        return _constant(node.args[0]) in _OUTCOME_FIELDS
    return _field(node) in _OUTCOME_FIELDS


def _outcome_hedges(test: ast.expr) -> Iterator[ast.Compare]:
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _outcome_hedges(value)
    elif isinstance(test, ast.Compare):
        left = test.left
        for op, right in zip(test.ops, test.comparators, strict=True):
            if (
                isinstance(op, ast.In) and _outcome_field(left)
                and isinstance(right, (ast.Tuple, ast.List, ast.Set, ast.Dict))
                and len(right.keys if isinstance(right, ast.Dict) else right.elts) >= 2
            ):
                yield test
                return
            left = right


def _presence_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Compare):
        return len(test.ops) == 1 and isinstance(test.ops[0], ast.IsNot) and any(
            _constant(operand) is None for operand in (test.left, *test.comparators)
        )
    if isinstance(test, ast.BoolOp):
        return any(_presence_guard(value) for value in test.values)
    return not (
        isinstance(test, ast.Constant) or isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
    )


class Scanner:
    def __init__(self, source: bytes, change: ChangedFile) -> None:
        self.change = change
        self.tree = ast.parse(source, filename=change.path)
        self.nodes = list(ast.walk(self.tree))
        self.parents = {child: node for node in self.nodes for child in ast.iter_child_nodes(node)}
        tokens = list(tokenize.tokenize(io.BytesIO(source).readline))
        code_lines = {
            line for tok in tokens if tok.type not in _NON_CODE_TOKENS
            for line in range(tok.start[0], tok.end[0] + 1)
        }
        self.lines = tuple(line for line in change.lines if line in code_lines)
        self.changed = set(self.lines)
        self.comments = {
            tok.start[0]: tok for tok in tokens
            if tok.type == tokenize.COMMENT and tok.string.startswith(_ALLOW)
            and tok.string.removeprefix(_ALLOW).strip()
        }
        self.imports: dict[str, str] = {}
        self.modules: set[str] = set()
        self.classes: set[str] = set()
        self.contracts: set[str] = set()
        self.frozen_dataclasses: set[ast.AST] = set()
        self.generators: set[ast.AST] = set()
        self.external_names: dict[ast.AST | None, set[str]] = defaultdict(set)
        self.findings: set[Finding] = set()

    def ancestors(self, node: ast.AST) -> Iterator[ast.AST]:
        while node in self.parents:
            node = self.parents[node]
            yield node

    def changed_line(self, *nodes: ast.AST | None) -> int | None:
        lines = self.lines
        for node in nodes:
            if isinstance(node, (ast.expr, ast.stmt, ast.keyword)):
                i = bisect_left(lines, node.lineno)
                if i < len(lines) and lines[i] <= node.end_lineno:
                    return lines[i]
        return None

    def add(self, code: str, line: int | None) -> None:
        if line is not None:
            self.findings.add(Finding(self.change.path, line, code, _MESSAGES[code]))

    def qualified(self, node: ast.AST) -> str:
        name = _dotted(node)
        root, sep, tail = name.partition(".")
        return self.imports.get(root, root) + sep + tail

    def collect_names(self) -> None:
        for node in self.nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    self.modules.add(name)
                    self.imports[name] = alias.name if alias.asname else name
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                for alias in node.names:
                    qualified = f"{module}.{alias.name}"
                    name = alias.asname or alias.name
                    self.imports[name] = qualified
                    if alias.name[:1].isupper():
                        self.classes.add(name)
                        if set(module.split(".")) & {"api", "contracts"}:
                            self.contracts.add(name)
            elif isinstance(node, (ast.Yield, ast.YieldFrom)):
                scope = self.scope(node)
                if isinstance(scope, _FUNCTIONS):
                    self.generators.add(scope)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                self.external_names[self.scope(node)].update(node.names)
        for node in self.nodes:
            if isinstance(node, ast.ClassDef):
                self.classes.add(node.name)
                for decorator in node.decorator_list:
                    target = decorator.func if isinstance(decorator, ast.Call) else decorator
                    if self.qualified(target) in {"dataclass", "dataclasses.dataclass"}:
                        self.contracts.add(node.name)
                        if isinstance(decorator, ast.Call) and any(
                            kw.arg == "frozen" and _constant(kw.value) is True for kw in decorator.keywords
                        ):
                            self.frozen_dataclasses.add(node)

    def scope(self, node: ast.AST) -> ast.AST | None:
        return next((parent for parent in self.ancestors(node) if isinstance(parent, _SCOPES)), None)

    def handler(self, node: ast.ExceptHandler) -> None:
        line = node.lineno if node.lineno in self.changed else self.changed_line(node.type)
        if line is None or not _broad(node.type):
            return
        if _failure_block(node.body, bare_raise=True):
            return
        scope = self.scope(node)
        top_level = scope is None or (isinstance(scope, _FUNCTIONS) and self.parents[scope] is self.tree)
        path = PurePosixPath(self.change.path)
        cli = isinstance(scope, _FUNCTIONS) and scope.name in {"main", "_main"} and (
            ast.get_docstring(scope) is not None or "cli" in path.parts or path.name in {"cli.py", "__main__.py"}
        )
        process = scope is None and any(_main_guard(parent) for parent in self.ancestors(node))
        marker = self.comments.get(node.lineno)
        above = self.comments.get(node.lineno - 1)
        documented = marker is not None or (
            above is not None and not above.line[:above.start[1]].strip() and above.start[1] == node.col_offset
        )
        if not (top_level and (cli or process or documented) and _failure_block(node.body)):
            self.add("AD001_BROAD_EXCEPT", line)

    def error_handler(self, node: ast.AST) -> ast.ExceptHandler | None:
        for parent in self.ancestors(node):
            if isinstance(parent, _SCOPES):
                break
            if isinstance(parent, ast.ExceptHandler):
                return parent
        return None

    def notified_before(self, node: ast.Return, handler: ast.ExceptHandler) -> bool:
        child: ast.AST = node
        for parent in self.ancestors(node):
            for _, block in ast.iter_fields(parent):
                if isinstance(block, list) and child in block and any(
                    isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and self.qualified(stmt.value.func).rsplit(".", 1)[-1] in _DEGRADATION_NOTIFIERS
                    for stmt in block[:block.index(child)]
                ):
                    return True
            if parent is handler:
                break
            child = parent
        return False

    def masking(self, node: ast.AST, handler: ast.ExceptHandler) -> None:
        if isinstance(node, (ast.Return, *_ASSIGNMENTS)):
            value = node.value
            if isinstance(node, ast.Return) and value is None:
                if self.scope(node) not in self.generators:
                    self.add("AD002_SILENT_DEFAULT_MASKING", self.changed_line(node))
            elif value is not None:
                default = _empty(value) or _constant(value) is None
                if isinstance(node, ast.Return):
                    targets = [node]
                    if _constant(value) is None and not _broad(handler.type) and self.notified_before(node, handler):
                        return
                else:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    scope = self.scope(node)
                    if default and isinstance(scope, _FUNCTIONS) and all(
                        isinstance(target, ast.Name) and target.id not in self.external_names[scope]
                        for target in targets
                    ) and _failure_block(handler.body):
                        return
                if default or any(
                    self.masks_status(_field(target), value) for target in targets
                ):
                    self.add("AD002_SILENT_DEFAULT_MASKING", self.changed_line(value, *targets))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values[1:]:
                if _empty(value):
                    self.add("AD002_SILENT_DEFAULT_MASKING", self.changed_line(value))
        elif isinstance(node, (ast.Call, ast.Dict)):
            for key, location, value in _fields(node):
                if self.masks_status(key, value):
                    self.add("AD002_SILENT_DEFAULT_MASKING", self.changed_line(value, location))

    @staticmethod
    def masks_status(key: object, value: ast.expr) -> bool:
        return (key == "ok" and _constant(value) is True) or (
            key == "degraded" and _constant(value) is False
        )

    def contract_type(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value in self.contracts
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self.contract_type(node.left) or self.contract_type(node.right)
        if isinstance(node, ast.Subscript) and _dotted(node.value).rsplit(".", 1)[-1] == "Optional":
            return self.contract_type(node.slice)
        name = self.qualified(node)
        return _dotted(node) in self.contracts or (
            bool(set(name.split(".")[:-1]) & {"api", "contracts"})
            and name.rsplit(".", 1)[-1][:1].isupper()
        )

    def typed_names(self) -> dict[ast.AST | None, set[str]]:
        typed: dict[ast.AST | None, set[str]] = defaultdict(set)
        for node in self.nodes:
            if isinstance(node, ast.AnnAssign) and self.contract_type(node.annotation):
                typed[self.scope(node)].add(_dotted(node.target))
        for node in self.nodes:
            if isinstance(node, _FUNCTIONS):
                args = node.args.posonlyargs + node.args.args
                typed[node].update(
                    arg.arg for arg in (*args, *node.args.kwonlyargs)
                    if arg.annotation is not None and self.contract_type(arg.annotation)
                )
                owner = self.parents[node]
                if args and args[0].arg == "self" and isinstance(owner, ast.ClassDef):
                    typed[node].update(f"self.{field}" for field in typed[owner])
        return typed

    def reflection_root(self, node: ast.expr) -> ast.expr:
        while isinstance(node, ast.Call) and _probe(node) and node.args:
            node = node.args[0]
        return node

    def narrows_declared_union(self, node: ast.Call, scope: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        if _dotted(node.func) != "isinstance" or len(node.args) != 2 or not isinstance(node.args[0], ast.Name):
            return False
        name = node.args[0].id
        annotations = {arg.arg: arg.annotation for arg in (
            *scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs,
        )}
        annotation = annotations.get(name)
        origin: ast.AST = scope
        for parent in self.ancestors(node):
            if parent is scope:
                break
            if not isinstance(parent, ast.For):
                continue
            target, iterable = parent.target, parent.iter
            if (isinstance(iterable, ast.Call) and _dotted(iterable.func) == "enumerate" and iterable.args
                and isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 2):
                target, iterable = target.elts[1], iterable.args[0]
            if _dotted(target) != name:
                continue
            container = annotations.get(_dotted(iterable))
            if (
                isinstance(container, ast.Subscript)
                and self.qualified(container.value).rsplit(".", 1)[-1] in {"Sequence", "list"}
            ):
                annotation, origin = container.slice, parent
            else:
                return False
            break
        if not isinstance(annotation, ast.BinOp) or not isinstance(annotation.op, ast.BitOr):
            return False
        choices = set()
        pending = [annotation]
        while pending:
            member = pending.pop()
            if isinstance(member, ast.BinOp) and isinstance(member.op, ast.BitOr):
                pending.extend((member.left, member.right))
            elif _dotted(member) in self.classes:
                choices.add(self.qualified(member))
            else:
                return False
        return self.qualified(node.args[1]) in choices and not any(
            isinstance(candidate, ast.Name) and isinstance(candidate.ctx, ast.Store) and candidate.id == name
            and origin.lineno < candidate.lineno <= node.lineno and self.scope(candidate) is scope
            for candidate in self.nodes
        )

    def chains(self, node: ast.AST, typed: set[str]) -> None:
        if isinstance(node, ast.Call) and _probe(node) and node.args:
            name = _dotted(self.reflection_root(node))
            nested = _probe(node.args[0]) or any(
                _probe(arg) and _dotted(self.reflection_root(arg)) in typed for arg in node.args[2:]
            )
            if name in typed and nested:
                self.add("AD003_DEFENSIVE_TYPE_PYRAMID", self.changed_line(node))
        elif isinstance(node, ast.BoolOp):
            probes: dict[str, list[ast.Call]] = defaultdict(list)
            for value in node.values:
                if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not):
                    value = value.operand
                if isinstance(value, ast.Call) and _probe(value) and value.args:
                    name = _dotted(value.args[0])
                    if name in typed:
                        probes[name].append(value)
            for calls in probes.values():
                if len(calls) >= 2:
                    self.add("AD003_DEFENSIVE_TYPE_PYRAMID", self.changed_line(*calls))

    def setattr_target(self, node: ast.expr, scope: ast.AST | None) -> bool:
        name = _dotted(node)
        if name in self.classes or name in self.modules or name.endswith(".__class__"):
            return True
        if isinstance(node, ast.Subscript):
            return self.qualified(node.value) == "sys.modules"
        if isinstance(node, ast.Call):
            return self.qualified(node.func) in {"type", "builtins.type"}
        if isinstance(scope, _FUNCTIONS) and isinstance(self.parents[scope], ast.ClassDef):
            args = scope.args.posonlyargs + scope.args.args
            if args and name == args[0].arg and any(_dotted(d) == "classmethod" for d in scope.decorator_list):
                return True
        root, _, member = name.partition(".")
        return root in self.modules and member.rsplit(".", 1)[-1][:1].isupper()

    def frozen_post_init(self, node: ast.Call) -> bool:
        scope = self.scope(node)
        if not isinstance(scope, ast.FunctionDef) or scope.name != "__post_init__" or not node.args:
            return False
        args = scope.args.posonlyargs + scope.args.args
        return (
            bool(args) and args[0].arg == "self" and _dotted(node.args[0]) == "self"
            and self.scope(scope) in self.frozen_dataclasses
        )

    def mutation(self, node: ast.Call) -> None:
        name = self.qualified(node.func)
        if (
            name in {"object.__setattr__", "builtins.object.__setattr__"}
            and not self.frozen_post_init(node)
            or name in {"setattr", "builtins.setattr"} and node.args
            and self.setattr_target(node.args[0], self.scope(node))
            or name.startswith("sys.modules.") and name.rsplit(".", 1)[-1] in {
                "update", "setdefault", "pop", "popitem", "clear", "__setitem__", "__delitem__",
            }
        ):
            self.add("AD005_MUTATION_OR_MONKEYPATCH", self.changed_line(node))

    def prerequisite_probe(self, node: ast.expr) -> bool:
        if self.qualified(node) in {"sys.platform", "os.name", "PASS3_CORPUS"}:
            return True
        if isinstance(node, ast.NamedExpr):
            return self.prerequisite_probe(node.value)
        if isinstance(node, ast.Subscript):
            return self.qualified(node.value) == "os.environ" and _constant(node.slice) == "PASS3_CORPUS"
        if not isinstance(node, ast.Call):
            return False
        name = self.qualified(node.func)
        if name in {"shutil.which", "os.geteuid", "os.getuid", "importlib.util.find_spec", "pytest.importorskip"}:
            return True
        if name in {"os.getenv", "os.environ.get"}:
            return bool(node.args) and _constant(node.args[0]) == "PASS3_CORPUS"
        return isinstance(node.func, ast.Attribute) and (
            node.func.attr in {"startswith", "endswith"} and self.qualified(node.func.value) == "sys.platform"
            or node.func.attr in {"exists", "is_dir", "is_file"} and self.qualified(node.func.value) == "PASS3_CORPUS"
        )

    def preceding_value(self, name: ast.Name, guard: ast.If) -> ast.expr:
        # Resolve a local probe assignment in the same block as its guard.
        for _, body in ast.iter_fields(self.parents[guard]):
            if isinstance(body, list) and guard in body:
                for stmt in reversed(body[:body.index(guard)]):
                    if isinstance(stmt, ast.Assign) and any(_dotted(target) == name.id for target in stmt.targets):
                        return stmt.value
                    if isinstance(stmt, ast.AnnAssign) and _dotted(stmt.target) == name.id:
                        return stmt.value if stmt.value is not None else name
        return name

    def prerequisite(self, test: ast.expr, guard: ast.If, *, branch: bool) -> bool:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.prerequisite(test.operand, guard, branch=not branch)
        if isinstance(test, ast.BoolOp):
            # Every way to reach the skip must imply an environmental check.
            combine = any if isinstance(test.op, ast.And) == branch else all
            return combine(self.prerequisite(value, guard, branch=branch) for value in test.values)
        operands = (test.left, *test.comparators) if isinstance(test, ast.Compare) else (test,)
        return any(
            self.prerequisite_probe(self.preceding_value(operand, guard) if isinstance(operand, ast.Name) else operand)
            for operand in operands
        )

    def test_skip_line(self, call: ast.Call) -> int | None:
        path = []
        child: ast.AST = call
        for parent in self.ancestors(call):
            if isinstance(parent, _FUNCTIONS) and parent.name.startswith("test_") and child in parent.body:
                break
            path.append((parent, child))
            child = parent
        else:
            return None
        changed = self.changed_line(call)
        prerequisite = False
        for parent, child in path:
            if isinstance(parent, ast.ExceptHandler):
                return None if prerequisite else changed
            if isinstance(parent, ast.If) and child in (*parent.body, *parent.orelse):
                if changed is None:
                    changed = self.changed_line(parent.test)
                if any(
                    isinstance(expr, ast.expr) and _outcome_field(expr)
                    for expr in ast.walk(parent.test)
                ):
                    return changed
                prerequisite |= self.prerequisite(parent.test, parent, branch=child in parent.body)
        return None if prerequisite else changed

    def scan_tests(self) -> set[Finding]:
        self.collect_names()
        for node in self.nodes:
            if isinstance(node, ast.Assert):
                for comparison in _outcome_hedges(node.test):
                    self.add(_TEST_ASSERTION, self.changed_line(comparison))
            elif isinstance(node, ast.If) and not node.orelse and _presence_guard(node.test) and all(
                isinstance(stmt, ast.Assert) for stmt in node.body
            ):
                self.add(_TEST_ASSERTION, self.changed_line(node))
            elif isinstance(node, ast.Call) and self.qualified(node.func) == "pytest.skip":
                self.add(_TEST_ASSERTION, self.test_skip_line(node))
        return self.findings

    def scan(self) -> set[Finding]:
        self.collect_names()
        reflection: dict[ast.AST, list[ast.Call]] = defaultdict(list)
        guards: dict[tuple[ast.AST, str], list[ast.Call]] = defaultdict(list)
        typed = self.typed_names()
        for node in self.nodes:
            if isinstance(node, ast.ExceptHandler):
                self.handler(node)
            elif isinstance(node, _DEFINITIONS) and node.lineno in self.changed and (
                node.name.endswith(_SHIM_SUFFIXES)
                or isinstance(node, ast.ClassDef) and node.name.endswith(_CLASS_SHIM_SUFFIXES)
            ):
                self.add("AD004_FORBIDDEN_SHIM_NAME", node.lineno)
            if isinstance(node, ast.Call):
                scope = self.scope(node)
                probe = _probe(node)
                if isinstance(scope, _FUNCTIONS) and node.args:
                    if _reflection_guard(node):
                        reflection[scope].append(node)
                    if probe or (_dotted(node.func) == "isinstance" and not self.narrows_declared_union(node, scope)):
                        guards[scope, ast.unparse(node.args[0])].append(node)
                self.mutation(node)
                if probe:
                    self.chains(node, typed[scope])
            elif isinstance(node, ast.BoolOp):
                self.chains(node, typed[self.scope(node)])
            elif isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                target = node.value if isinstance(node, ast.Subscript) else node
                scope = self.scope(node)
                if self.qualified(target) == "sys.modules" or (
                    isinstance(node, ast.Attribute) and self.setattr_target(node.value, scope)
                    and not (isinstance(scope, ast.ClassDef) and _dotted(node.value) == scope.name)
                ):
                    self.add("AD005_MUTATION_OR_MONKEYPATCH", self.changed_line(node))
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and self.qualified(node.target) == "sys.modules":
                self.add("AD005_MUTATION_OR_MONKEYPATCH", self.changed_line(node.target))
            if isinstance(node, (ast.Return, *_ASSIGNMENTS, ast.BoolOp, ast.Call, ast.Dict)):
                handler = self.error_handler(node)
                if handler is not None:
                    self.masking(node, handler)
        for checks in chain(reflection.values(), guards.values()):
            if len(checks) >= 3:
                self.add("AD003_DEFENSIVE_TYPE_PYRAMID", self.changed_line(*sorted(checks, key=lambda node: node.lineno)))
        return self.findings


def check_diff(root: Path, base: str, head: str | None) -> tuple[int, list[Finding]]:
    base = _commit(root, base)
    head = None if head is None else _commit(root, head)
    production = _changed_files(
        root, base, head, ":(glob)mindie_agent/**/*.py", ":(glob,exclude)mindie_agent/**/tests/**",
    )
    tests = _changed_files(root, base, head, ":(glob)tests/**/*.py")
    findings = set()
    for change in production + tests:
        is_test = change.path.startswith("tests/")
        if not is_test and change.new_name and PurePosixPath(change.path).stem.endswith(_SHIM_SUFFIXES):
            rule = "AD004_FORBIDDEN_SHIM_NAME"
            findings.add(Finding(change.path, 1, rule, _MESSAGES[rule]))
        if change.lines:
            source = (root / change.path).read_bytes() if head is None else _git(root, "cat-file", "blob", change.blob)
            scanner = Scanner(source, change)
            findings.update(scanner.scan_tests() if is_test else scanner.scan())
    return len(production) + len(tests), sorted(findings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD~1", help="Base Git commit (default: HEAD~1).")
    parser.add_argument("--head", default="HEAD", help="Target Git commit (default: HEAD).")
    parser.add_argument("--include-worktree", action="store_true", help="Compare the base with tracked working-tree changes.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root (default: current directory).")
    args = parser.parse_args(argv)
    try:
        count, findings = check_diff(args.root, args.base, None if args.include_worktree else args.head)
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError, SyntaxError, ValueError, tokenize.TokenError) as exc:
        error = os.fsdecode(exc.stderr).strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        if args.json:
            print(json.dumps({"ok": False, "error": error}))
        else:
            print(f"check_anti_defensive_diff: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"ok": not findings, "changed_files": count, "findings": [asdict(item) for item in findings]}))
    elif findings:
        for item in findings:
            print(f"{item.file}:{item.line}: {item.rule} {item.message}")
    else:
        print(f"ANTI_DEFENSIVE_DIFF_VERDICT=PASS ({count} changed files, 0 violations)")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
