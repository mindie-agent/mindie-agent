# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Classify import statements by whether they run during module initialization."""

from __future__ import annotations

import ast
from collections.abc import Container, Iterator
from dataclasses import dataclass
from importlib.util import resolve_name

from scripts.ci.check_monorepo_isolation import dotted


@dataclass(frozen=True, slots=True)
class ImportEdges:
    all_targets: frozenset[str]
    at_load: frozenset[str]


def _imports(node: ast.AST, eager: bool = True) -> Iterator[tuple[ast.Import | ast.ImportFrom, bool]]:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node, eager
        return
    if isinstance(node, ast.If) and dotted(node.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
        for child in node.body:
            yield from _imports(child, False)
        for child in node.orelse:
            yield from _imports(child, eager)
        return
    # Class bodies execute immediately. A nested function runs only at call time.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        eager = False
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
            yield from _imports(child, eager)


def import_edges(tree: ast.Module, package: str, modules: Container[str]) -> ImportEdges:
    targets: set[str] = set()
    at_load: set[str] = set()
    for node, eager in _imports(tree):
        for alias in node.names:
            target = alias.name
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                # Importing a sibling submodule doesn't read a re-export on __init__.
                submodule = f"{base}.{alias.name}"
                target = submodule if submodule in modules else base
            targets.add(target)
            if eager:
                at_load.add(target)
    return ImportEdges(frozenset(targets), frozenset(at_load))
