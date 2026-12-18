# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scan all Sim Python sources and ratchet total-typing debt against a Git baseline."""

from __future__ import annotations

import argparse
import ast
import base64
import configparser
import gc
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import tokenize
import zlib
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from fnmatch import fnmatchcase
from functools import cache, lru_cache
from importlib.util import resolve_name
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import NamedTuple

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

ROOT = Path(__file__).resolve().parents[2]
SIM = "mindie_agent.sim"
SIM_PATH = "mindie_agent/sim"
BASELINE = "scripts/ci/sim_total_typing_baseline.json"
CONFIG = "scripts/ci/sim-total-mypy.ini"
SCHEMA = "sim.total_typing_baseline/1"
SCHEMA_V2 = "sim.total_typing_baseline/2"
SUPPORTED_SCHEMAS = (SCHEMA, SCHEMA_V2)
W0_COMMIT = "d51ddc98a5747624fc39059243f0f9f56eaf0b16"
W0_GRANDFATHERED_SHA256 = "83ecc03d98a8c223573a240befca3e197817abf818314d74dd348b5bb676ec20"
# zlib-compressed JSON of the sorted Python source paths at W0_COMMIT.
_W0_GRANDFATHERED_B64 = (
    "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"
    "8LgqOblsbgU7iWtw86J3HfsGRP7f/wPUDEnh"
)
LOCKED_TOTAL_TYPED_DIRS = (SIM_PATH,)
OBJECT_BOUNDARY_ALLOWLIST = tuple(f"{SIM_PATH}/{path}" for path in (
    "schema/json_wire.py", "observations/captures.py", "cli/options.py",
    "cli/__init__.py", "public/api_support.py", "ir/bindings.py",
))
SLOT_RUNTIME_INSPECT_ALLOWLIST = (
    "mindie_agent/sim/ir/bindings.py",
    "mindie_agent/sim/schema/json_wire.py",
)
DUAL_SLOT_RULE = "TT05_DUAL_SLOT_COMPAT"
MAX_NEW_FILE_LOC_RULE = "TT08_MAX_NEW_FILE_LOC"
MAX_NEW_FILE_LOC = 2500
CODEC_BIJECTION_RULE = "TT09_CODEC_BIJECTION"
TT04_CONSTRUCTIVE_RULE = "TT04_CONSTRUCTIVE"
TT04_BAG_RULE = "TT04_BAG"
TT04_DOMAIN_RULE = "TT04_DOMAIN"
TT04_NONINTERFERENCE_RULE = "TT04_NONINTERFERENCE"
TT04_RULES = frozenset({TT04_CONSTRUCTIVE_RULE, TT04_BAG_RULE, TT04_DOMAIN_RULE, TT04_NONINTERFERENCE_RULE})
ALWAYS_ENFORCED_RULES = TT04_RULES | {MAX_NEW_FILE_LOC_RULE, CODEC_BIJECTION_RULE}
CODEC_BIJECTION_PATHS = (f"{SIM_PATH}/ir", f"{SIM_PATH}/schema")
CODEC_BASE_PATH = "mindie_agent/contracts"
CANONICAL_WIRE_PATH = f"{SIM_PATH}/ir/bindings.py"
CANONICAL_WIRE_TAGS = {"$slot", "$f64", "$tuple", "$type"}
LEGACY_SLOT_NAMES = {"legacy_slot", "legacy_slot_value", "LegacySlotView"}
SLOT_REFS = {"Slot", f"{SIM}.ir.total_values.Slot"}
TOTAL_WRAPPER_REFS = SLOT_REFS | {
    "Metric", f"{SIM}.ir.total_values.Metric", "Override", f"{SIM}.schema.overrides.Override",
}
NONE_REFS = {"types.NoneType", "NoneType"}
ALLOWED_ZERO_OR_ONE_SLOTS = (
    (f"{SIM_PATH}/ir/leaf_program.py", "FabricPortWork.explicit_bytes_per_ms"),
)
CANONICAL_OWNERS = {
    "FabricPortWork": f"{SIM}.ir.leaf_program.FabricPortWork",
    "ParallelTopology": f"{SIM}.ir.logical_graph.ParallelTopology",
    "RecurrentStateTransfer": f"{SIM}.ir.leaf_specs.RecurrentStateTransfer",
    "ResolvedHardwareEnv": f"{SIM}.ir.bindings.ResolvedHardwareEnv",
}
PORT_SHADOWS = {"_PortWork", "_FabricWork", "RecurrentPortWork", "AicpuCommTransfer"}
REFLECTION = {"getattr", "hasattr", "setattr", "delattr", "vars"}
DYNAMIC = {"eval", "exec", "globals", "__import__"}
TYPING_NAMES = {"Any", "Optional", "Union", "Literal", "Annotated", "TypeAlias",
                "TypeVar", "NewType", "Tuple", "cast", "no_type_check", "no_type_check_decorator"}
TYPING_MODULES = {"typing", "typing_extensions"}
BUILTIN_NAMES = REFLECTION | DYNAMIC | {
    "object", "dict", "tuple", "list", "set", "frozenset", "type", "isinstance", "issubclass", "Exception", "BaseException",
    "AttributeError", "int", "float", "complex", "str", "bool", "bytes",
}
METADATA = {"metadata", "meta", "md"}
SLOT_PRIMITIVES = {"int", "float", "complex", "str", "bool", "bytes"}
PLURAL_WORDS = {"data", "axes", "indices", "indices_by_rank", "children", "people", "rank_durations_us", "fit_capture_uris", "abi_diff",
                "vertices", "matrices", "series", "status_codes", "species", "corpora"}
SINGULAR_ENDINGS = ("ss", "us", "is", "mhz", "ghz", "_ms", "_ns", "_ps", "_bps", "_gbps", "_mbps")
EVIDENCE = re.compile(
    r"(?:metric|pmu|clock|ratio|latenc|duration|cycles|bandwidth|throughput|"
    r"utilization|achieved|observed|measured|(?:^|[_.])(?:id|[a-z]+_id|lat|bw)(?:$|[_.]))",
    re.I,
)
REAL_ZERO = re.compile(
    r"(?:^|[_.])(?:clock_start|start_clock|(?:queue|slot)_(?:index|idx)|index|idx)(?:$|[_.])",
    re.I,
)
MISSING = re.compile(r"(?:^|[_.])(?:missing|unobserved|not_applicable|unavailable)(?:$|[_.])", re.I)
ZERO_HELPER = re.compile(r"(?:^|_)or_zero$", re.I)
SUPPRESSION = re.compile(r"#\s*(?:type\s*:\s*ignore\b|mypy\s*:)")
TELEMETRY = ("explicit_any", "pipe_none", "getattr", "hasattr", "metadata_get")
STRICT_CONFIG = dict.fromkeys((
    "strict", "warn_unreachable", "disallow_any_explicit", "disallow_any_expr",
    "disallow_any_unimported", "disallow_any_decorated", "disallow_subclassing_any",
    "disallow_any_generics", "no_implicit_optional", "warn_unused_ignores", "warn_redundant_casts",
), "true")
STRICT_CONFIG.update(python_version="3.11", follow_imports="normal", ignore_missing_imports="false")

DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
REFS = (ast.Name, ast.Attribute)
_ITERATION_ITEM = ast.Slice()


def under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def module_name(path: str) -> str:
    return path.rsplit(".", 1)[0].replace("/", ".").removesuffix(".__init__")


def dotted(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def literal(node: ast.AST | None, value: object) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is type(value) and node.value == value


def tuple_items(node: ast.AST) -> list[ast.AST]:
    return node.elts if isinstance(node, ast.Tuple) else [node]


def import_edges(node: ast.Import | ast.ImportFrom, package: str) -> list[tuple[str, str]]:
    if isinstance(node, ast.Import):
        return [(item.asname or item.name.split(".")[0], item.name) for item in node.names]
    module = node.module or ""
    if node.level:
        module = resolve_name("." * node.level + module, package)
    return [(item.asname or item.name, f"{module}.{item.name}") for item in node.names]


def statements(body: list[ast.stmt]):
    """Walk a lexical scope's statements, including every conditional branch."""
    for node in body:
        yield node
        if isinstance(node, DEFS):
            continue
        for _, value in ast.iter_fields(node):
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, ast.stmt):
                    yield from statements(value)
                elif isinstance(first, (ast.ExceptHandler, ast.match_case)):
                    for branch in value:
                        yield from statements(branch.body)


class Scope:
    def __init__(self, prefix: str, package: str, body: list[ast.stmt], parent: Scope | None = None) -> None:
        self.prefix = prefix
        self.package = package
        self.parent = parent
        self.bindings: dict[str, list[str | ast.AST]] = defaultdict(list)
        self.annotations: dict[str, ast.AST] = {}
        self.value_aliases: dict[str, list[ast.expr]] = defaultdict(list)
        self.stars: set[str] = set()
        self.dispatch: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.refs: dict[tuple[object, str], frozenset[str]] = {}
        self.type_arguments: dict[ast.AST, tuple[ast.AST, Scope]] = {}
        self.active_aliases: frozenset[ast.AST] = frozenset()
        self.missing_values: set[str] = set()
        for node in statements(body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for local, target in import_edges(node, package):
                    if local == "*":
                        self.stars.add(target.removesuffix(".*"))
                    elif isinstance(node, ast.Import) and not any(x.asname == local for x in node.names):
                        self.bindings[local].append(local)
                    else:
                        self.bindings[local].append(target)
            elif isinstance(node, DEFS):
                self.bindings[node.name].append(f"{prefix}.{node.name}")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.bindings[target.id].append(node.value)
                    else:
                        self.bind_value(target, node.value)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                self.bind_value(node.target, ast.Subscript(value=node.iter, slice=_ITERATION_ITEM))
            elif isinstance(node, ast.AnnAssign):
                self.annotations[dotted(node.target)] = node.annotation
                if isinstance(node.target, ast.Name) and node.value is not None:
                    self.bindings[node.target.id].append(node.value)

    def bind_value(self, target: ast.AST, value: ast.expr) -> None:
        """Index attribute assignments, unpacking, and loop targets for value reads."""
        if isinstance(target, (ast.Tuple, ast.List)):
            if not any(isinstance(item, ast.Starred) for item in target.elts):
                for index, item in enumerate(target.elts):
                    self.bind_value(item, ast.Subscript(value=value, slice=ast.Constant(index)))
        elif isinstance(target, REFS) and (name := dotted(target)):
            self.value_aliases[name].append(value)


class Symbols:
    """Resolve aliases and re-exports across Sim without importing product modules."""

    def __init__(self) -> None:
        self.modules: dict[str, list[Scope]] = defaultdict(list)
        self.classes: dict[str, set[str]] = {}
        self.exports: dict[str, frozenset[str]] = {}
        self.scope_cache_key = object()

    def exported(self, ref: str, active: frozenset = frozenset()) -> frozenset[str]:
        if ref in self.exports:
            return self.exports[ref]
        module, _, name = ref.rpartition(".")
        scopes = self.modules.get(module)
        if scopes is None or ref in active:
            return frozenset((ref,))
        result = frozenset().union(*(self.names(name, scope, active | {ref}) for scope in scopes))
        if not active:
            self.exports[ref] = result
        return result

    def names(self, ref: str, scope: Scope, active: frozenset = frozenset()) -> frozenset[str]:
        head, dot, tail = ref.partition(".")
        cursor = scope
        while cursor is not None:
            key = (cursor, head)
            if key in active:
                return frozenset()
            if head in cursor.bindings:
                refs = set()
                for item in cursor.bindings[head]:
                    if isinstance(item, str):
                        refs.update(self.exported(item + dot + tail, active))
                    elif isinstance(item, REFS):
                        refs.update(self.names(dotted(item) + dot + tail, cursor, active | {key}))
                    elif literal(item, None) and not tail:
                        refs.add("types.NoneType")
                    elif not tail and cursor.parent is None and (
                        isinstance(alias_body(item), (ast.Subscript, ast.BinOp))
                        or isinstance(item, ast.Call) and self.names(dotted(item.func), cursor, active | {key})
                        & {"typing.TypeVar", "typing_extensions.TypeVar", "TypeVar",
                           "typing.NewType", "typing_extensions.NewType", "NewType"}
                    ):
                        refs.add(f"{cursor.prefix}.{head}")
                return frozenset(refs)
            refs = set()
            for star in cursor.stars:
                if star in self.modules or (
                    star in TYPING_MODULES and head in TYPING_NAMES
                    or star == "builtins" and head in BUILTIN_NAMES
                    or star == "types" and head == "NoneType"
                    or star == "operator" and head == "attrgetter"
                    or star == "inspect" and head in {"getattr_static", "getmembers", "getmembers_static"}
                ):
                    refs.update(self.exported(f"{star}.{ref}", active))
            if refs:
                return frozenset(refs)
            cursor = cursor.parent
        if head in BUILTIN_NAMES:
            return frozenset((f"builtins.{ref}",))
        return frozenset((ref,))

    def resolve(self, node: ast.AST | None, scope: Scope) -> frozenset[str]:
        if not isinstance(node, REFS):
            return frozenset()
        ref = dotted(node)
        key = (self.scope_cache_key, ref)
        if key not in scope.refs:
            scope.refs[key] = self.names(ref, scope)
        return scope.refs[key]

    def type_expr(
        self, node: ast.AST, scope: Scope, seen: frozenset = frozenset(),
        arguments: dict[ast.AST, tuple[ast.AST, Scope]] | None = None,
    ) -> list[tuple[ast.AST, Scope]]:
        """Expand value aliases that carry a type expression, such as a union alias."""
        if arguments is None:
            arguments = scope.type_arguments
        if node in arguments:
            value, owner = arguments[node]
            return self.type_expr(value, owner, seen)
        if not isinstance(node, REFS):
            return [(node, scope)]
        ref = dotted(node)
        if (scope, ref) in seen:
            return []
        if isinstance(node, ast.Name):
            cursor = scope
            while cursor is not None:
                if ref in cursor.bindings:
                    values = [item for item in cursor.bindings[ref] if isinstance(item, ast.AST)]
                    if values:
                        return [
                            expr for item in values
                            for expr in self.type_expr(item, cursor, seen | {(scope, ref)}, arguments)
                        ]
                    break
                cursor = cursor.parent
        expanded = []
        for target in self.names(ref, scope):
            module, _, name = target.rpartition(".")
            for owner in self.modules.get(module, ()):
                for item in owner.bindings.get(name, ()):
                    if isinstance(item, ast.AST):
                        expanded.extend(self.type_expr(item, owner, seen | {(scope, ref)}, arguments))
        return expanded or [(node, scope)]

    def register_classes(self, scope: Scope, body: list[ast.stmt]) -> None:
        for node in statements(body):
            if isinstance(node, ast.ClassDef):
                self.classes[f"{scope.prefix}.{node.name}"] = {
                    item.name if isinstance(item, FUNCTIONS) else dotted(item.target)
                    for item in node.body if isinstance(item, (*FUNCTIONS, ast.AnnAssign))
                }


@dataclass(frozen=True, slots=True)
class Finding:
    rule: str
    path: str
    qualname: str
    line: int
    col: int
    expression: str
    stable_id: str


class Site(NamedTuple):
    rule: str
    qualname: str
    line: int
    col: int
    expression: str


@lru_cache(maxsize=4096)
def forward_ref(value: str) -> ast.AST | None:
    try:
        return ast.parse(value, mode="eval").body
    except SyntaxError:
        # Strings embedded in an annotation can be domain data.
        return None


def alias_body(node: ast.AST) -> ast.AST:
    """Parse a quoted type expression in the context of an alias."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return forward_ref(node.value) or node
    return node


def sentinel(node: ast.AST | None) -> bool:
    return any(literal(node, val) for val in (0, 0.0, "")) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
        and (literal(node.operand, 1) or literal(node.operand, 1.0))
    )


def empty_fallback(node: ast.AST | None) -> bool:
    return sentinel(node) or (
        isinstance(node, (ast.Tuple, ast.List, ast.Set)) and not node.elts
        or isinstance(node, ast.Dict) and not node.keys
        or isinstance(node, ast.Call) and not node.args and not node.keywords
        and dotted(node.func) in {"dict", "list", "tuple", "set", "frozenset"}
    )


def terminal(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))


def evidence(label: str) -> bool:
    return bool(EVIDENCE.search(label) and not REAL_ZERO.search(label))


class AnnotationResolver:
    def __init__(self, symbols: Symbols) -> None:
        self.symbols = symbols

    def typing_ref(self, refs: frozenset[str], name: str) -> bool:
        return name in refs or f"typing.{name}" in refs or f"typing_extensions.{name}" in refs

    def union_parts(self, node: ast.AST, scope: Scope) -> list[ast.AST]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return [node.left, node.right]
        if isinstance(node, ast.Subscript) and self.typing_ref(self.symbols.resolve(node.value, scope), "Union"):
            return tuple_items(node.slice)
        return []

    def type_arguments(self, node: ast.Subscript, scope: Scope) -> list[ast.AST]:
        refs = self.symbols.resolve(node.value, scope)
        if self.typing_ref(refs, "Literal"):
            return []
        parts = tuple_items(node.slice)
        return parts[:1] if self.typing_ref(refs, "Annotated") else parts

    def alias_parameters(self, root: ast.AST, scope: Scope) -> dict[ast.AST, None]:
        """Return free TypeVars in the order they occur in the alias body."""
        parameters: dict[ast.AST, None] = {}
        pending = [root]
        while pending:
            node = pending.pop()
            if isinstance(node, REFS):
                for expr, owner in self.symbols.type_expr(node, scope):
                    if isinstance(expr, ast.Call) and self.typing_ref(
                        self.symbols.resolve(expr.func, owner), "TypeVar"
                    ):
                        parameters[expr] = None
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if (parsed := forward_ref(node.value)) is not None:
                    pending.append(parsed)
            elif isinstance(node, ast.Subscript):
                pending.extend(reversed(self.type_arguments(node, scope)))
            elif isinstance(node, (ast.BinOp, ast.List, ast.Tuple, ast.Starred)):
                pending.extend(reversed(list(ast.iter_child_nodes(node))))
        return parameters

    def specialize(self, node: ast.Subscript, scope: Scope) -> Iterator[tuple[ast.AST, Scope]]:
        """Bind generic aliases' type arguments in the caller's lexical scope."""
        arguments = tuple_items(node.slice)
        for body, owner in self.symbols.type_expr(node.value, scope):
            body = alias_body(body)
            if body in scope.active_aliases or not isinstance(body, (ast.Subscript, ast.BinOp)):
                continue
            parameters = self.alias_parameters(body, owner)
            if parameters and len(parameters) == len(arguments):
                specialized = Scope(owner.prefix, owner.package, [], owner)
                specialized.type_arguments.update(zip(parameters, ((arg, scope) for arg in arguments), strict=True))
                specialized.active_aliases = scope.active_aliases | owner.active_aliases | {body}
                yield body, specialized

    def iter_union_members(self, parts: list[ast.AST], scope: Scope) -> Iterator[tuple[ast.AST, Scope]]:
        pending = [(part, scope) for part in parts]
        seen = set()
        while pending:
            node, owner = pending.pop()
            if (node, owner) in seen:
                continue
            seen.add((node, owner))
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                parsed = alias_body(node)
                if parsed is not node:
                    pending.append((parsed, owner))
                continue
            nested = self.union_parts(node, owner)
            if nested:
                pending.extend((part, owner) for part in nested)
                continue
            if isinstance(node, ast.Subscript) and self.typing_ref(
                self.symbols.resolve(node.value, owner), "Annotated"
            ):
                pending.extend((part, owner) for part in tuple_items(node.slice)[:1])
                continue
            if isinstance(node, ast.Subscript) and (specialized := list(self.specialize(node, owner))):
                pending.extend(specialized)
                continue
            aliases = self.symbols.type_expr(node, owner)
            if aliases != [(node, owner)]:
                pending.extend(aliases)
                continue
            yield node, owner


class Scanner(AnnotationResolver):
    def __init__(self, path: str, symbols: Symbols, scope: Scope, stats: Counter) -> None:
        self.path = path
        self.symbols = symbols
        self.scope = scope
        self.qualname = "<module>"
        self.stats = stats
        self.sites: set[Site] = set()
        self.anchor = None
        self.missing = False
        self.dataclass = False
        self.tt04: TT04Runtime | None = None

    def report(self, rule: str, node: ast.AST, expression: str | None = None, *, offset: int = 0) -> None:
        self.sites.add(Site(rule, self.qualname, node.lineno, node.col_offset + offset,
                            expression if expression is not None else ast.unparse(node)))

    def resolved(self, node: ast.AST | None) -> frozenset[str]:
        return self.symbols.resolve(node, self.scope)

    def is_none_type(self, node: ast.AST) -> bool:
        return literal(node, None) or bool(self.resolved(node) & NONE_REFS)

    def check_slot_alias(self, root: ast.AST) -> None:
        # Direct Slot annotations may carry primitives. Check aliases and NewType bases.
        for expr, owner in self.iter_union_members([root], self.scope):
            if not isinstance(expr, ast.Subscript) or not self.symbols.resolve(expr.value, owner) & SLOT_REFS:
                continue
            if any(
                self.symbols.resolve(alias_body(payload), scope) & _PRIMITIVE_REFS
                for payload, scope in self.symbols.type_expr(alias_body(expr.slice), owner)
            ):
                self.report("TT02_SLOT_PRIMITIVE", root)
                break

    def union_rules(self, node: ast.AST, parts: list[ast.AST], scope: Scope) -> set[str]:
        slot_kinds = set()
        nullable = wrapped = False
        for member, owner in self.iter_union_members(parts, scope):
            subscript = isinstance(member, ast.Subscript)
            refs = self.symbols.resolve(member.value if subscript else member, owner)
            slot_kinds.add(subscript and bool(refs & SLOT_REFS))
            nullable |= literal(member, None) or bool(refs & NONE_REFS) or (
                subscript and self.typing_ref(refs, "Literal")
                and any(literal(value, None) for value in tuple_items(member.slice))
            )
            wrapped |= bool(refs & TOTAL_WRAPPER_REFS)
        rules = set()
        if nullable and (wrapped or isinstance(node, ast.Subscript)):
            rules.add("TT02")
        if len(slot_kinds) == 2:
            rules.add(DUAL_SLOT_RULE)
        return rules

    def inspects_slot(self, node: ast.AST, scope: Scope, seen: frozenset = frozenset()) -> bool:
        if (node, scope) in seen:
            return False
        if self.symbols.resolve(node, scope) & SLOT_REFS:
            return True
        parts = node.elts if isinstance(node, ast.Tuple) else self.union_parts(node, scope)
        if parts:
            return any(self.inspects_slot(part, scope, seen) for part in parts)
        return any(self.inspects_slot(expr, owner, seen | {(node, scope)})
                   for expr, owner in self.symbols.type_expr(node, scope) if expr is not node)

    def annotation(self, root: ast.AST, *, anchor: ast.AST | None = None) -> None:
        if self.tt04 is not None and self.tt04.types.mentions(root, self.scope, _DELETED_TYPES):
            self.report(TT04_BAG_RULE, anchor if anchor is not None else root, ast.unparse(root))
        """Traverse type positions while preserving Literal values and Annotated metadata."""
        pending = [(root, self.scope, False, False)]
        seen = set()
        rules = set()
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            node, scope, values_only, wrapped = state
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if not values_only and (parsed := forward_ref(node.value)) is not None:
                    pending.append((parsed, scope, False, wrapped))
                continue
            refs = self.symbols.resolve(node, scope)
            if not values_only:
                parts = self.union_parts(node, scope)
                if parts:
                    rules.update(self.union_rules(node, parts, scope))
                if dotted(node).rsplit(".", 1)[-1] in LEGACY_SLOT_NAMES:
                    rules.add(DUAL_SLOT_RULE)
            if self.typing_ref(refs, "Any"):
                rules.add("TT01")
            if "builtins.object" in refs and self.path not in OBJECT_BOUNDARY_ALLOWLIST:
                rules.add("TT01_OBJECT_OUTSIDE_BOUNDARY")
            if self.typing_ref(refs, "Optional") or (wrapped and (literal(node, None) or refs & NONE_REFS)):
                rules.add("TT02")
            if isinstance(node, ast.Subscript):
                bases = self.symbols.resolve(node.value, scope)
                parts = tuple_items(node.slice)
                pending.extend((expr, owner, False, wrapped) for expr, owner in self.specialize(node, scope))
                pending.append((node.value, scope, False, wrapped))
                if self.typing_ref(bases, "Annotated"):
                    parts = parts[:1]
                is_literal = self.typing_ref(bases, "Literal")
                wrapped_args = wrapped or bool(bases & TOTAL_WRAPPER_REFS)
                pending.extend((part, scope, is_literal, wrapped_args) for part in parts)
            elif isinstance(node, (ast.BinOp, ast.Tuple, ast.List, ast.Starred)):
                pending.extend((child, scope, values_only, wrapped) for child in ast.iter_child_nodes(node))
            elif isinstance(node, REFS) and not values_only:
                pending.extend((expr, owner, False, wrapped)
                               for expr, owner in self.symbols.type_expr(node, scope) if (expr, owner) != (node, scope))
        for rule in rules:
            self.report(rule, anchor or root, ast.unparse(root),
                        offset=root.col_offset if anchor is not None else 0)

    def type_comment(self, node: ast.AST, comment: str, *, function: bool = False) -> None:
        try:
            parsed = ast.parse(comment, mode="func_type" if function else "eval")
        except SyntaxError as exc:
            raise ValueError(f"{self.path}:{node.lineno}: malformed type comment: {comment}") from exc
        if isinstance(parsed, ast.FunctionType):
            for arg in parsed.argtypes:
                self.annotation(arg, anchor=node)
            self.annotation(parsed.returns, anchor=node)
        else:
            self.annotation(parsed.body, anchor=node)

    def default(self, name: str, annotation: ast.AST | None, value: ast.AST | None) -> None:
        if not isinstance(value, ast.Tuple) or value.elts or annotation is None:
            return
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation = forward_ref(annotation.value)
        if annotation is None:
            return
        plural = name in PLURAL_WORDS or (
            name.endswith("s") and not name.endswith(SINGULAR_ENDINGS)
        )
        if plural or (self.path, self.qualname) in ALLOWED_ZERO_OR_ONE_SLOTS:
            return
        for expr, scope in self.symbols.type_expr(annotation, self.scope):
            if not isinstance(expr, ast.Subscript):
                continue
            refs = self.symbols.resolve(expr.value, scope)
            if "builtins.tuple" not in refs and not self.typing_ref(refs, "Tuple"):
                continue
            parts = tuple_items(expr.slice)
            if len(parts) == 2 and literal(parts[1], Ellipsis) and (
                self.symbols.resolve(parts[0], scope) & _PRIMITIVE_REFS
            ):
                self.report("TT02_UNCONSTRAINED_SLOT", value, f"{name}: {ast.unparse(annotation)} = ()")

    def references(self, node: ast.Name | ast.Attribute, callsite: ast.Call | None) -> None:
        name = node.id if isinstance(node, ast.Name) else node.attr
        if self.anchor is None and name in LEGACY_SLOT_NAMES:
            self.report(DUAL_SLOT_RULE, node)
        if type(node.ctx) is not ast.Load:
            return
        # Most attribute reads are ordinary domain access. Resolve only possible
        # module/assignment aliases and the dunder spellings themselves.
        site = callsite if callsite is not None else node
        if isinstance(node, ast.Attribute):
            if name in {"__dict__", "__getattr__", "__getattribute__", "__setattr__", "__delattr__"}:
                self.report("TT03", site)
            if name in _BAG_MEMBERS and (
                self.is_metadata(node.value) or name == "get" and self.transient_dict(node.value)
            ):
                self.report("TT04", site)
            if name not in (REFLECTION | DYNAMIC | {
                "Any", "cast", "no_type_check", "no_type_check_decorator", "attrgetter",
                "getattr_static", "getmembers", "getmembers_static", "import_module",
            }) and not isinstance(node.value, REFS):
                return
        refs = self.resolved(node)
        if self.anchor is None and self.typing_ref(refs, "Any"):
            self.report("TT01", site)
        if refs & _REFLECTION_REFS:
            self.report("TT03", site)
        if refs & _BYPASS_REFS:
            self.report("TT05", site)

    def transient_dict(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call) and "builtins.dict" in self.resolved(node.func)
            or isinstance(node, ast.Attribute) and node.attr == "__dict__"
        )

    def is_metadata(self, node: ast.AST, seen: frozenset = frozenset()) -> bool:
        ref = dotted(node)
        if ref and ref.rsplit(".", 1)[-1] in METADATA:
            return True
        if isinstance(node, ast.Name) and node.id not in seen:
            scope = self.scope
            while scope is not None:
                if node.id in scope.bindings:
                    return any(self.is_metadata(value, seen | {node.id})
                               for value in scope.bindings[node.id] if isinstance(value, ast.AST))
                scope = scope.parent
        if isinstance(node, ast.Subscript):
            return self.is_metadata(node.value, seen) or literal(node.slice, "metadata")
        if isinstance(node, ast.Dict):
            return any(key is None and self.is_metadata(val, seen)
                       for key, val in zip(node.keys, node.values, strict=True))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self.is_metadata(node.left, seen) or self.is_metadata(node.right, seen)
        if isinstance(node, ast.Call) and "builtins.dict" in self.resolved(node.func):
            return any(self.is_metadata(arg, seen) for arg in node.args)
        return False

    def layer(self, target: str, node: ast.AST) -> None:
        components = target.split(".")
        if target == "mindie_agent.profiler" or target.startswith("mindie_agent.profiler."):
            self.report("TT07", node, target)
        if not target.startswith(SIM + "."):
            return
        area = self.path.removeprefix(SIM_PATH + "/").split("/")[0]
        if area == "ir" and components[2] in {"schema", "prediction"}:
            self.report("TT07", node, target)
        if area == "export" and any(
            part in {"Engine", "engine", "spine", "solve", "dual", "dual_solver", "dual_track_solver",
                     "lower", "lowering", "evaluator"}
            or part.startswith(("lower_", "solve_dual", "evaluate_"))
            or part.endswith(("_lowering", "_solver"))
            for part in components[2:]
        ):
            self.report("TT07", node, target)

    def imports(self, node: ast.Import | ast.ImportFrom) -> None:
        for source, (local, target) in zip(node.names, import_edges(node, self.scope.package), strict=True):
            if local in LEGACY_SLOT_NAMES or LEGACY_SLOT_NAMES.intersection(target.split(".")):
                self.report(DUAL_SLOT_RULE, source, target)
            self.layer(target, source)
            refs = self.symbols.exported(target)
            for ref in refs:
                self.layer(ref, source)
            if self.typing_ref(refs, "Any"):
                self.report("TT01", source, target)
            if refs & _REFLECTION_REFS:
                self.report("TT03", source, target)
            if refs & _BYPASS_REFS:
                self.report("TT05", source, target)
            if local != "*":
                continue
            if target in {"builtins.*", "operator.*", "inspect.*"}:
                self.report("TT03", node, target)
            if target in {"typing.*", "typing_extensions.*"}:
                self.report("TT01", node, target)
                self.report("TT05", node, target)
            for scope in self.symbols.modules.get(target.removesuffix(".*"), ()):
                for name in scope.bindings:
                    if name.startswith("_"):
                        continue
                    refs = self.symbols.exported(f"{scope.prefix}.{name}")
                    for ref in refs:
                        self.layer(ref, source)
                    if self.typing_ref(refs, "Any"):
                        self.report("TT01", source, f"{target}: {name}")
                    if refs & _REFLECTION_REFS:
                        self.report("TT03", source, f"{target}: {name}")
                    if refs & _BYPASS_REFS:
                        self.report("TT05", source, f"{target}: {name}")

    def call(self, node: ast.Call) -> None:
        func = node.func
        name = dotted(func)
        if isinstance(func, ast.Attribute) and func.attr == "value_or" and (
            any(literal(arg, None) for arg in node.args)
            or any(kw.arg == "default" and literal(kw.value, None) for kw in node.keywords)
        ):
            self.report(DUAL_SLOT_RULE, node)
        if isinstance(func, ast.Name) and len(node.args) >= 2 and name in {"getattr", "hasattr"}:
            self.stats[name] += 1
        if isinstance(func, ast.Attribute) and func.attr == "get":
            recv = func.value
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                source = ast.unparse(recv)
                if source in {"meta", "md"} or "metadata" in source:
                    self.stats["metadata_get"] += 1
            if len(node.args) > 1 and sentinel(node.args[1]):
                key = node.args[0]
                label = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else dotted(key)
                if any(evidence(item) for item in (dotted(recv), label)):
                    self.report("TT06", node)
        refs = self.resolved(func)
        if (self.path not in SLOT_RUNTIME_INSPECT_ALLOWLIST
                and refs & {"builtins.isinstance", "builtins.issubclass"} and len(node.args) >= 2
                and self.inspects_slot(node.args[1], self.scope)):
            self.report(DUAL_SLOT_RULE, node)
        if "builtins.dict" in refs and any(self.is_metadata(arg) for arg in node.args):
            self.report("TT04", node)
        if "builtins.getattr" in refs and len(node.args) >= 3 and sentinel(node.args[2]):
            key = node.args[1]
            label = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else dotted(key)
            if evidence(label) or evidence(dotted(node.args[0])):
                self.report("TT06", node)
        if ZERO_HELPER.search(name.rsplit(".", 1)[-1]):
            self.report("TT06", node)
        new_type = self.typing_ref(refs, "NewType")
        if new_type or self.typing_ref(refs, "TypeVar"):
            for constraint in node.args[1:]:
                self.annotation(constraint)
            for kw in node.keywords:
                if kw.arg in {"bound", "default"}:
                    self.annotation(kw.value)
        if new_type:
            base = node.args[1] if len(node.args) > 1 else next(
                (kw.value for kw in node.keywords if kw.arg == "tp"), None
            )
            if base is not None:
                self.check_slot_alias(base)
        if refs & {"importlib.import_module", "builtins.__import__"}:
            self.report("TT05", node)
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                target = node.args[0].value
                if target.startswith("."):
                    target = resolve_name(target, self.scope.package)
                self.layer(target, node)
        self.metric(node, name, refs)

    def metric(self, node: ast.Call, name: str, refs: frozenset[str]) -> None:
        endings = {name.rsplit(".", 1)[-1]} | {ref.rsplit(".", 1)[-1] for ref in refs}
        payload = [*node.args, *(kw.value for kw in node.keywords if kw.arg in {"value", "values", "payload"})]
        if "present" not in endings:
            status = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg in {"state", "status", "kind", "tag"}), None
            )
            if "Metric" not in endings or not literal(status, "present"):
                return
            payload = [part for part in payload if part is not status]
        for arg in payload:
            if isinstance(arg, ast.Name):
                scope = self.scope
                while scope is not None:
                    if arg.id in scope.missing_values:
                        self.report("TT06", node)
                        break
                    if arg.id in scope.bindings:
                        break
                    scope = scope.parent
            for value, _ in self.symbols.type_expr(arg, self.scope):
                if self.missing and any(sentinel(item) for item in tuple_items(value)):
                    self.report("TT06", node)
                if isinstance(value, ast.IfExp):
                    when_true, when_false = self.missing_branches(value.test)
                    if when_true and sentinel(value.body) or when_false and sentinel(value.orelse):
                        self.report("TT06", node)

    def missing_branches(self, test: ast.AST) -> tuple[bool, bool]:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            yes, no = self.missing_branches(test.operand)
            return no, yes or evidence(dotted(test.operand))
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            left, right = test.left, test.comparators[0]
            if self.is_none_type(left) or self.is_none_type(right):
                return isinstance(test.ops[0], (ast.Is, ast.Eq)), isinstance(test.ops[0], (ast.IsNot, ast.NotEq))
        if isinstance(test, ast.BoolOp):
            branches = [self.missing_branches(part) for part in test.values]
            if isinstance(test.op, ast.And):
                return any(yes for yes, _ in branches), all(no for _, no in branches)
            return all(yes for yes, _ in branches), any(no for _, no in branches)
        label = dotted(test)
        if isinstance(test, ast.Call):
            label = dotted(test.func)
        return bool(MISSING.search(label)), evidence(label) or label.endswith((".is_present", ".has_value"))

    def except_handler(self, node: ast.ExceptHandler) -> None:
        refs = set()
        for value in tuple_items(node.type) if node.type is not None else ():
            for expr, scope in self.symbols.type_expr(value, self.scope):
                for item in tuple_items(expr):
                    refs.update(self.symbols.resolve(item, scope))
        if "builtins.AttributeError" in refs:
            self.report("TT04", node, f"except {ast.unparse(node.type)}")
        if node.type is None or refs & {"builtins.Exception", "builtins.BaseException"}:
            for item in statements(node.body):
                if isinstance(item, ast.Return) and item.value is not None and any(
                    empty_fallback(value) for value, _ in self.symbols.type_expr(item.value, self.scope)
                ):
                    self.report("TT04", item)

    def union_members(self, node: ast.AST, scope: Scope, *, union_required: bool = True) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parsed = forward_ref(node.value)
            return self.union_members(parsed, scope, union_required=union_required) if parsed else set()
        result = set()
        for expr, owner in self.symbols.type_expr(node, scope):
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                parts = (expr.left, expr.right)
            elif isinstance(expr, ast.Subscript) and self.typing_ref(self.symbols.resolve(expr.value, owner), "Union"):
                parts = tuple_items(expr.slice)
            elif union_required:
                continue
            elif isinstance(expr, ast.Tuple):
                parts = expr.elts
            else:
                result.update(self.symbols.resolve(expr, owner))
                continue
            for part in parts:
                result.update(self.union_members(part, owner, union_required=False))
        return result

    def subject_types(self, node: ast.AST) -> set[str]:
        subject = dotted(node)
        scope = self.scope
        while scope is not None:
            if subject in scope.annotations:
                return self.union_members(scope.annotations[subject], scope)
            scope = scope.parent
        return set()

    def shadow_reads(self, node: ast.AST, subject: str, union: set[str], classes: set[str],
                     body: list[ast.stmt], *, bound: str = "", fields: tuple[str, ...] = ()) -> None:
        classes &= union
        if not classes:
            return
        reads = set(fields)
        for stmt in body:
            for item in ast.walk(stmt):
                if (isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Load)
                        and dotted(item.value) in {subject, bound or subject}):
                    reads.add(item.attr)
        for attr in reads:
            prior = self.scope.dispatch[subject, attr]
            common = {cls for cls in union if attr in self.symbols.classes.get(cls, ())}
            prior.update(classes)
            if len(prior) > 1 or (classes & common and len(common) > 1):
                self.report("TT05_SHADOW_UNION_DISPATCH", node, f"{subject}.{attr}")

    def check_if_dispatch(self, node: ast.If) -> None:
        test = node.test
        if not isinstance(test, ast.Call) or len(test.args) != 2:
            return
        if "builtins.isinstance" not in self.resolved(test.func):
            return
        subject, classes = test.args
        union = self.subject_types(subject)
        if len(union) < 2:
            return
        matching = self.union_members(classes, self.scope, union_required=False)
        self.shadow_reads(test, dotted(subject), union, matching, node.body)
        if node.orelse and not isinstance(node.orelse[0], ast.If):
            self.shadow_reads(test, dotted(subject), union, union - matching, node.orelse)

    def check_match_dispatch(self, node: ast.Match) -> None:
        union = self.subject_types(node.subject)
        if len(union) < 2:
            return
        for case in node.cases:
            pattern = case.pattern
            bound = ""
            if isinstance(pattern, ast.MatchAs):
                bound = pattern.name or ""
                pattern = pattern.pattern
            alternatives = pattern.patterns if isinstance(pattern, ast.MatchOr) else [pattern]
            for part in alternatives:
                if isinstance(part, ast.MatchClass):
                    self.shadow_reads(part, dotted(node.subject), union, set(self.resolved(part.cls)),
                                      case.body, bound=bound, fields=tuple(part.kwd_attrs))

    def definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        old_scope, old_name, old_missing, old_class = self.scope, self.qualname, self.missing, self.dataclass
        self.qualname = node.name if old_name == "<module>" else f"{old_name}.{node.name}"
        if node.name in LEGACY_SLOT_NAMES:
            self.report(DUAL_SLOT_RULE, node, node.name)
        if ZERO_HELPER.search(node.name):
            self.report("TT06", node, node.name)
        for decorator in node.decorator_list:
            self.walk(decorator)
        if isinstance(node, ast.ClassDef):
            canonical = CANONICAL_OWNERS.get(node.name)
            owner = f"{old_scope.prefix}.{node.name}"
            if node.name in PORT_SHADOWS or canonical is not None and owner != canonical:
                self.report("TT07", node, f"class {node.name}")
            for base in node.bases:
                if self.resolved(base) & set(CANONICAL_OWNERS.values()):
                    self.report("TT07", base, f"class {node.name}({ast.unparse(base)})")
                self.walk(base)
            for kw in node.keywords:
                self.walk(kw.value)
            self.dataclass = any(
                "dataclasses.dataclass" in self.resolved(dec.func if isinstance(dec, ast.Call) else dec)
                for dec in node.decorator_list
            )
        else:
            self.dataclass = False
            self.function_signature(node.args, node.returns)
            if node.type_comment:
                self.type_comment(node, node.type_comment, function=True)
        self.missing = old_missing if isinstance(node, ast.ClassDef) else False
        self.scope = Scope(f"{old_scope.prefix}.{node.name}", old_scope.package, node.body, old_scope)
        self.symbols.register_classes(self.scope, node.body)
        if isinstance(node, FUNCTIONS):
            self.bind_arguments(node.args)
        self.branch(node.body, self.missing)
        self.scope, self.qualname, self.missing, self.dataclass = old_scope, old_name, old_missing, old_class

    def bind_arguments(self, args: ast.arguments) -> None:
        for arg in chain(args.posonlyargs, args.args, args.kwonlyargs,
                         filter(None, (args.vararg, args.kwarg))):
            self.scope.bindings.setdefault(arg.arg, [])
            if arg.annotation is not None:
                self.scope.annotations[arg.arg] = arg.annotation

    def function_signature(self, args: ast.arguments, returns: ast.AST | None) -> None:
        positional = args.posonlyargs + args.args
        defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
        kwonly = zip(args.kwonlyargs, args.kw_defaults, strict=True)
        extra = ((arg, None) for arg in (args.vararg, args.kwarg) if arg is not None)
        old_name = self.qualname
        for arg, default in chain(zip(positional, defaults, strict=True), kwonly, extra):
            self.qualname = f"{old_name}.{arg.arg}"
            if arg.arg in LEGACY_SLOT_NAMES:
                self.report(DUAL_SLOT_RULE, arg, arg.arg)
            if arg.annotation is not None:
                self.walk_annotation(arg.annotation)
            if arg.type_comment:
                self.type_comment(arg, arg.type_comment)
            self.default(arg.arg, arg.annotation, default)
            if default is not None:
                self.walk(default)
        self.qualname = old_name
        if returns is not None:
            self.walk_annotation(returns)

    def walk_annotation(self, node: ast.AST) -> None:
        old_anchor = self.anchor
        self.anchor = node
        self.annotation(node)
        self.walk(node)
        self.anchor = old_anchor

    def fabric_work(self, name: str, annotation: ast.AST) -> None:
        if name.rsplit(".", 1)[-1] != "fabric_work":
            return
        anchor = annotation
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation = forward_ref(annotation.value)
        if annotation is None:
            return
        for expr, scope in self.symbols.type_expr(annotation, self.scope):
            if not isinstance(expr, ast.Subscript):
                continue
            members = [item for item in tuple_items(expr.slice) if not literal(item, Ellipsis)]
            if any(self.symbols.resolve(item, scope) != {CANONICAL_OWNERS["FabricPortWork"]} for item in members):
                self.report("TT07", anchor, f"{name}: {ast.unparse(annotation)}")

    def assignment(self, node: ast.Assign | ast.AnnAssign) -> None:
        annotation = node.annotation if isinstance(node, ast.AnnAssign) else None
        targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
        name = dotted(targets[0])
        old_name = self.qualname
        if name:
            self.qualname = name if old_name == "<module>" else f"{old_name}.{name}"
        if annotation is not None:
            self.walk_annotation(annotation)
            self.fabric_work(name, annotation)
            annotation_refs = self.resolved(annotation.value if isinstance(annotation, ast.Subscript) else annotation)
            if name.rsplit(".", 1)[-1] in METADATA:
                typ = forward_ref(annotation.value) if isinstance(annotation, ast.Constant) and isinstance(
                    annotation.value, str
                ) else annotation
                if typ is not None and any(
                    ref.rsplit(".", 1)[-1] in {"dict", "Dict", "Mapping", "MutableMapping"}
                    for expr, owner in self.symbols.type_expr(typ, self.scope)
                    for ref in self.symbols.resolve(expr.value if isinstance(expr, ast.Subscript) else expr, owner)
                ):
                    self.report("TT04", node, f"{name}: {ast.unparse(annotation)}")
            self.default(name, annotation, node.value)
            if (self.dataclass and isinstance(targets[0], ast.Name) and isinstance(node.value, ast.Call)
                    and "dataclasses.field" in self.resolved(node.value.func)):
                for kw in node.value.keywords:
                    if kw.arg == "default":
                        self.default(name, annotation, kw.value)
        else:
            annotation_refs = frozenset()
        if isinstance(node, ast.Assign) and node.type_comment:
            self.type_comment(node, node.type_comment)
        value = node.value
        if value is not None:
            if name and self.missing and any(sentinel(part) for part in tuple_items(value)):
                self.scope.missing_values.add(name)
            type_alias = self.typing_ref(annotation_refs, "TypeAlias")
            if type_alias or (
                isinstance(node, ast.Assign) and isinstance(targets[0], ast.Name)
                and isinstance(alias_body(value), ast.Subscript)
            ):
                self.check_slot_alias(value)
            implicit_alias = (
                isinstance(targets[0], ast.Name) and (
                    isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr)
                    and (name[:1].isupper() or self.is_none_type(value.left) or self.is_none_type(value.right)
                         or self.union_rules(value, [value.left, value.right], self.scope))
                    or isinstance(value, ast.Subscript) and
                    bool(self.resolved(value.value) & _TYPE_CONSTRUCTORS)
                )
            )
            if type_alias or implicit_alias:
                self.walk_annotation(value)
            else:
                self.walk(value)
        for target in targets:
            if ZERO_HELPER.search(dotted(target).rsplit(".", 1)[-1]):
                self.report("TT06", target)
            self.walk(target)
        self.qualname = old_name

    def branch(self, nodes: list[ast.stmt], missing: bool) -> None:
        previous = self.missing
        self.missing = missing or previous
        for node in nodes:
            self.walk(node)
            if isinstance(node, ast.If):
                yes, no = self.missing_branches(node.test)
                if (no and terminal(node.body)) or (yes and terminal(node.orelse)):
                    self.missing = True
        self.missing = previous

    def walk(self, node: ast.AST, *, callsite: ast.Call | None = None) -> None:
        kind = type(node)
        if self.tt04 is not None and (isinstance(node, (
            ast.Attribute, ast.Subscript, ast.Compare, ast.Match, ast.match_case, ast.MatchClass, ast.For, ast.AsyncFor,
            ast.comprehension, ast.Starred, ast.YieldFrom, ast.Call, ast.Import, ast.ImportFrom,
            ast.Assign, ast.If, ast.IfExp, ast.While, ast.Assert, ast.BoolOp, ast.UnaryOp,
            ast.FormattedValue, ast.keyword, *DEFS,
        )) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)):
            self.tt04.check(self, node)
        if kind is ast.Name:
            if node.id == "Any":
                self.stats["explicit_any"] += 1
            self.references(node, callsite)
            return
        if kind in DEFS:
            if node.name in {"__getattr__", "__getattribute__"}:
                self.report("TT03", node, node.name)
            self.definition(node)
            return
        if kind in (ast.Assign, ast.AnnAssign):
            self.assignment(node)
            return
        if kind is ast.Attribute:
            self.references(node, callsite)
        elif kind is ast.Call:
            self.call(node)
            self.walk(node.func, callsite=node)
            for arg in chain(node.args, node.keywords):
                self.walk(arg)
            return
        elif kind in (ast.Import, ast.ImportFrom):
            self.imports(node)
            return
        elif kind is ast.If:
            self.check_if_dispatch(node)
            self.walk(node.test)
            yes, no = self.missing_branches(node.test)
            self.branch(node.body, yes)
            self.branch(node.orelse, no)
            return
        elif kind is ast.IfExp:
            self.walk(node.test)
            yes, no = self.missing_branches(node.test)
            self.branch([node.body], yes)
            self.branch([node.orelse], no)
            return
        elif kind is ast.ExceptHandler:
            self.except_handler(node)
            if node.type is not None:
                self.walk(node.type)
            self.branch(node.body, True)
            return
        elif kind is ast.Match:
            self.check_match_dispatch(node)
        elif kind is ast.Lambda:
            self.function_signature(node.args, None)
            previous = self.scope
            self.scope = Scope(f"{previous.prefix}.<lambda>", previous.package, [], previous)
            self.bind_arguments(node.args)
            self.walk(node.body)
            self.scope = previous
            return
        elif kind is ast.BinOp:
            if isinstance(node.op, ast.BitOr) and literal(node.right, None):
                self.stats["pipe_none"] += 1
            if isinstance(node.op, ast.BitOr) and self.is_metadata(node):
                self.report("TT04", node)
        elif kind is ast.BoolOp and isinstance(node.op, ast.Or):
            if any(sentinel(part) for part in node.values[1:]) and any(
                evidence(dotted(part)) for part in node.values[:-1]
            ):
                self.report("TT06", node)
        elif kind is ast.keyword and node.arg is None and self.is_metadata(node.value):
            self.report("TT04", node, f"**{ast.unparse(node.value)}")
        elif (kind is ast.Dict and any(
            key is None and self.is_metadata(val) for key, val in zip(node.keys, node.values, strict=True)
        )) or (kind is ast.Subscript and self.is_metadata(node.value)):
            self.report("TT04", node)
        elif kind in (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith) and node.type_comment:
            self.type_comment(node, node.type_comment)
        # Visiting only real child nodes avoids allocating ast.walk queues for
        # operator/context singletons and the numerous leaf constants.
        for attr in node._fields:
            value = getattr(node, attr, None)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        self.walk(item)
            elif isinstance(value, ast.AST) and value._fields:
                self.walk(value)

    def findings(self) -> list[Finding]:
        ordinals = Counter()
        findings = []
        for site in sorted(self.sites, key=lambda item: (item.line, item.col, item.rule, item.qualname, item.expression)):
            key = (site.qualname, site.rule, site.expression)
            ordinal = ordinals[key]
            ordinals[key] += 1
            encoded = f"{self.path}|{site.qualname}|{site.rule}|{site.expression}|{ordinal}".encode()
            stable_id = hashlib.sha1(encoded, usedforsecurity=False).hexdigest()[:16]
            findings.append(Finding(site.rule, self.path, site.qualname, site.line, site.col, site.expression, stable_id))
        return findings


_REFLECTION_REFS = {f"builtins.{name}" for name in REFLECTION} | {
    "operator.attrgetter", "inspect.getattr_static", "inspect.getmembers", "inspect.getmembers_static",
}
_BYPASS_REFS = {f"builtins.{name}" for name in DYNAMIC} | {
    f"{mod}.{name}" for mod in TYPING_MODULES for name in ("cast", "no_type_check", "no_type_check_decorator")
}
_TYPE_CONSTRUCTORS = {
    f"{mod}.{name}" for mod in TYPING_MODULES for name in
    ("Optional", "Union", "Literal", "Annotated", "Tuple", "List", "Dict", "Mapping", "Sequence", "Callable")
} | {"Optional", "Union", "Literal", "Annotated"} | {
    f"builtins.{name}" for name in ("tuple", "list", "dict", "set", "frozenset", "type")
}
_PRIMITIVE_REFS = {f"builtins.{kind}" for kind in SLOT_PRIMITIVES}
_BAG_MEMBERS = {"get", "items", "values", "keys", "pop", "setdefault", "update"}
_RULE = re.compile(r"TT0[1-9](?:_[A-Z0-9_]+)?\Z")
_RULE_SERIES = tuple(f"TT0{n}" for n in range(1, 10))
_STABLE_ID = re.compile(r"[a-f0-9]{16}\Z")


def canonical_wire_site(tree: ast.Module) -> Site | None:
    version, location = None, tree.body[0] if tree.body else None
    tags = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            targets = []
        if targets and any(dotted(target) == "CANONICAL_WIRE_VERSION" for target in targets):
            location, version = node, node.value
        if isinstance(node, ast.ClassDef) and node.name == "_CanonicalEncoder":
            tags.update(key.value for part in ast.walk(node) if isinstance(part, ast.Dict)
                        for key in part.keys if isinstance(key, ast.Constant) and isinstance(key.value, str))
    problems = []
    if not literal(version, "sim.canonical_wire/2"):
        problems.append("expected_version=sim.canonical_wire/2")
    if missing := CANONICAL_WIRE_TAGS - tags:
        problems.append(f"missing_tags={','.join(sorted(missing))}")
    if not problems:
        return None
    line, col = (location.lineno, location.col_offset) if location else (1, 0)
    return Site(CODEC_BIJECTION_RULE, "<module>", line, col, f"canonical_wire:{':'.join(problems)}")


@dataclass(frozen=True, slots=True)
class CodecClass:
    path: str
    scope: Scope
    node: ast.ClassDef
    bases: tuple[str, ...]
    protocol: bool
    dataclass: bool
    fields: dict[str, ast.AnnAssign]
    non_comparing: frozenset[str]
    writer: ast.FunctionDef | ast.AsyncFunctionDef | None


def codec_ref(node: ast.AST, scope: Scope, symbols: Symbols) -> frozenset[str]:
    node = alias_body(node)
    return symbols.resolve(node.value if isinstance(node, ast.Subscript) else node, scope)


def codec_classes(path: str, scope: Scope, body: list[ast.stmt], symbols: Symbols) -> Iterator[CodecClass]:
    for node in statements(body):
        if isinstance(node, ast.ClassDef):
            bases = tuple(ref for base in node.bases
                          for ref in sorted(codec_ref(base, scope, symbols)))
            protocol = any(base in {"Protocol", "typing.Protocol", "typing_extensions.Protocol"} for base in bases)
            is_dataclass = any(symbols.resolve(dec.func if isinstance(dec, ast.Call) else dec, scope)
                               & {"dataclass", "dataclasses.dataclass"} for dec in node.decorator_list)
            fields = {}
            non_comparing = set()
            if is_dataclass and not protocol:
                for field in node.body:
                    if not isinstance(field, ast.AnnAssign) or not field.simple or not isinstance(field.target, ast.Name):
                        continue
                    if codec_ref(field.annotation, scope, symbols) & {
                        "ClassVar", "typing.ClassVar", "typing_extensions.ClassVar", "InitVar", "dataclasses.InitVar",
                    }:
                        continue
                    name = field.target.id
                    fields[name] = field
                    value = field.value
                    if (isinstance(value, ast.Call) and symbols.resolve(value.func, scope) & {"field", "dataclasses.field"}
                            and any(kw.arg == "compare" and literal(kw.value, False) for kw in value.keywords)):
                        non_comparing.add(name)
            writer = next((item for item in reversed(node.body)
                           if isinstance(item, FUNCTIONS) and item.name == "canonical_fields"), None)
            yield CodecClass(path, scope, node, bases, protocol, is_dataclass, fields, frozenset(non_comparing), writer)
        if isinstance(node, DEFS):
            prefix = f"{scope.prefix}.{node.name}"
            yield from codec_classes(path, Scope(prefix, scope.package, node.body, scope), node.body, symbols)


def canonical_values(
    writer: ast.FunctionDef, base_values: Callable[[ast.Call], dict[str, bool] | None],
) -> dict[str, bool] | None:
    """Track literal keys and their field reads on the returned dictionary."""
    mappings: dict[str, dict[str, bool]] = {}

    def has_field_read(value: ast.expr, name: str) -> bool:
        return any(isinstance(part, ast.Attribute) and isinstance(part.ctx, ast.Load)
                   and part.attr == name and dotted(part.value) == "self" for part in ast.walk(value))

    def reads_field(value: ast.expr, name: str) -> bool:
        return has_field_read(value, name) and all(
            has_field_read(part.body, name) and has_field_read(part.orelse, name)
            for part in ast.walk(value) if isinstance(part, ast.IfExp)
        )

    def values(value: ast.expr | None) -> dict[str, bool] | None:
        if isinstance(value, ast.Dict):
            result: dict[str, bool] = {}
            for key, item in zip(value.keys, value.values, strict=True):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    result[key.value] = reads_field(item, key.value)
                elif key is None and (unpacked := values(item)) is not None:
                    result.update(unpacked)
                else:
                    return None
            return result
        if isinstance(value, ast.Name):
            return mappings.get(value.id)
        if isinstance(value, ast.Call):
            inherited = base_values(value)
            return inherited.copy() if inherited is not None else None
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            left, right = values(value.left), values(value.right)
            if left is not None and right is not None:
                return left | right
        return None

    def assignment(node: ast.stmt, *, conditional: bool = False) -> bool:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target] if node.value is not None else []
        else:
            return False
        result = values(node.value) if not conditional else None
        for target in targets:
            if isinstance(target, ast.Name):
                if result is None:
                    mappings.pop(target.id, None)
                else:
                    mappings[target.id] = result
            elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                  and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)):
                if node.value is not None and (mapping := mappings.get(target.value.id)) is not None:
                    name = target.slice.value
                    if not conditional:
                        mapping[name] = reads_field(node.value, name)
                    elif name in mapping:
                        mapping[name] = mapping[name] and reads_field(node.value, name)
            else:
                return False
        return True

    for node in writer.body:
        if isinstance(node, ast.Return):
            return values(node.value)
        if isinstance(node, ast.If):
            for branch in statements([*node.body, *node.orelse]):
                if not isinstance(branch, (ast.If, ast.Pass, ast.Raise)) and not assignment(branch, conditional=True):
                    return None
        elif not (isinstance(node, ast.Pass) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                  or assignment(node)):
            return None
    return None


def codec_sites(modules: Iterator[tuple[str, ast.Module, Scope, list[tokenize.TokenInfo], int]],
                symbols: Symbols) -> dict[str, set[Site]]:
    sites: dict[str, set[Site]] = defaultdict(set)
    classes: dict[str, CodecClass] = {}
    records: list[tuple[str, CodecClass]] = []
    for path, tree, scope, _, _ in modules:
        audited = any(under(path, prefix) for prefix in CODEC_BIJECTION_PATHS)
        if not audited and not under(path, CODEC_BASE_PATH):
            continue
        if path == CANONICAL_WIRE_PATH and (site := canonical_wire_site(tree)) is not None:
            sites[path].add(site)
        for record in codec_classes(path, scope, tree.body, symbols):
            ref = f"{record.scope.prefix}.{record.node.name}"
            if ref not in classes or path.endswith(".py"):
                classes[ref] = record
            if audited and record.dataclass and not record.protocol:
                records.append((ref, record))

    active: set[str] = set()

    @cache
    def mro(ref: str) -> tuple[str, ...]:
        if ref in active:
            return ()
        if ref not in classes:
            return (ref,)
        bases = classes[ref].bases
        active.add(ref)
        parents = [mro(base) for base in bases]
        active.remove(ref)
        if not all(parents):
            return ()
        order = [ref]
        pending = [list(parent) for parent in parents]
        pending.append(list(bases))
        # C3 merge preserves the dispatch order in diamonds and multiple inheritance.
        while remaining := [line for line in pending if line]:
            head = next((line[0] for line in remaining if all(line[0] not in other[1:] for other in remaining)), None)
            if head is None or head in order:
                return ()
            order.append(head)
            for line in remaining:
                if line[0] == head:
                    line.pop(0)
        return tuple(order)

    def writer_owner(order: tuple[str, ...]) -> str | None:
        return next((ref for ref in order if ref in classes and classes[ref].writer is not None), None)

    @cache
    def covered(order: tuple[str, ...], owner: str) -> dict[str, bool] | None:
        record = classes[owner]
        writer = record.writer
        if not isinstance(writer, ast.FunctionDef):
            return None
        args = [*writer.args.posonlyargs, *writer.args.args]

        def base_values(call: ast.Call) -> dict[str, bool] | None:
            if not isinstance(call.func, ast.Attribute) or call.func.attr != "canonical_fields":
                return None
            base = call.func.value
            if isinstance(base, ast.Call) and dotted(base.func) == "super" and not (base.args or base.keywords):
                dispatch = order[order.index(owner) + 1:]
            elif args and call.args and dotted(call.args[0]) == args[0].arg:
                refs = symbols.resolve(base, record.scope) & set(mro(owner)[1:])
                if len(refs) != 1:
                    return None
                dispatch = mro(next(iter(refs)))
            else:
                return None
            target = writer_owner(dispatch)
            return covered(order, target) if target is not None else None

        return canonical_values(writer, base_values)

    for ref, record in records:
        node = record.node
        qualname = ref.removeprefix(f"{module_name(record.path)}.")
        record_sites = sites[record.path]
        is_ir = under(record.path, CODEC_BIJECTION_PATHS[0])
        if is_ir:
            for name in record.non_comparing:
                field = record.fields[name]
                record_sites.add(Site(CODEC_BIJECTION_RULE, qualname, field.lineno, field.col_offset,
                                      f"ir_compare_false_forbidden:{name}"))
        order = mro(ref)
        problems = []
        if not order:
            problems.append(f"canonical_fields_invalid_mro:{node.name}")
        elif (owner := writer_owner(order)) is not None:
            fields = {name: base for ancestor in reversed(order) if (base := classes.get(ancestor)) is not None
                      for name in base.fields}
            # An IR field with compare=False already fails at its declaration.
            required = {name for name, base in fields.items() if name not in base.non_comparing
                        or is_ir and not under(base.path, CODEC_BIJECTION_PATHS[0])}
            values = covered(order, owner)
            keys = values.keys() if values is not None else set()
            if missing := sorted(required - keys):
                problems.append(f"canonical_fields_missing:{node.name}:{','.join(missing)}")
            elif values is None:
                problems.append(f"canonical_fields_dynamic:{node.name}")
            if values is not None:
                if extra := sorted(keys - fields.keys()):
                    problems.append(f"canonical_fields_extra:{node.name}:{','.join(extra)}")
                problems.extend(f"canonical_fields_unbound_value:{node.name}:{name}"
                                for name in sorted(required & keys) if not values[name])
        for problem in problems:
            record_sites.add(Site(CODEC_BIJECTION_RULE, qualname, node.lineno, node.col_offset, problem))
    return sites


_CAUSAL_ROOTS = tuple(f"{SIM}.{ref}" for ref in (
    "ir.logical_graph.LogicalModelGraph", "ir.logical_graph.LogicalOpNode",
    "ir.conservation.VerifiedLogicalProgram",
    "schema.operators.OpSpec", "ir.physical_plan.PhysicalKernelPlan",
    "ir.origin_receipt.EvaluatedOriginReceipt", "hub.spine.ResolvedStepEnvironment",
    "ir.conservation.SourceObligationLedger",
))
_CAUSAL_DIRS = tuple(f"{SIM_PATH}/{name}" for name in (
    "ir", "hub", "modeling", "prediction", "rewrite", "optimization",
))
_BAG_PATHS = (*_CAUSAL_DIRS, f"{SIM_PATH}/schema/operators.py", f"{SIM_PATH}/schema/operators.pyi")
_DELETED_TYPES = {
    "OperatorField", "OperatorFields", "OperatorDeclaration", "LogicalAttrValue",
    "RankOps", "IterationWork",
}
_JSON_BAGS = {"FrozenJsonMapping", "JsonObject", "JsonValue"}
_DELETED_FIELDS = {
    "OpSpec": "metadata", "LogicalOpNode": "attrs",
    "TensorPrecisionABI": "weight_metadata", "StructureOperator": "semantic_attrs",
    "OperatorSequenceRow": "op_spec", "OperatorExportRow": "op_spec",
    "LoweringRequest": "declared_ops",
    "Software": "metadata", "_SoftwareFields": "metadata",
    "ModelSpec": "metadata", "_ModelSpecFields": "metadata",
    "WorkloadSpec": "metadata", "LayerPlan": "metadata",
    "FeatureConfig": "metadata", "_FeatureConfigInput": "metadata",
    "_FeatureOverrides": "metadata", "_ModelChanges": "metadata",
    "OperatorPlan": "metadata", "_RecipeDeclaration": "metadata",
}
_DICT_REFS = {"builtins.dict", "typing.Dict", "typing_extensions.Dict"}
_MAPPING_REFS = {f"{mod}.{name}" for mod in (*TYPING_MODULES, "collections.abc")
                 for name in ("Mapping", "MutableMapping")}
_TUPLE_REFS = {"builtins.tuple", "typing.Tuple", "typing_extensions.Tuple"}
_ENUM_REFS = {"enum.Enum", "enum.IntEnum", "enum.StrEnum"}
_DOMAIN_ID = f"{SIM}.ir.bindings.ValidatedDomainId"
_OPAQUE_PROVENANCE = f"{SIM}.ir.provenance.OpaqueProvenance"
_CANONICAL_TABLE = f"{SIM}.ir.domain_types.CanonicalTable"
_TT04_WRAPPERS = SLOT_REFS | TOTAL_WRAPPER_REFS | {_CANONICAL_TABLE}
_FINITE_FIELD_TOKENS = (
    "format", "mode", "kind", "policy", "origin", "scope", "domain", "role", "strategy", "schedule",
    "layout", "axis", "dtype", "state", "method", "protocol", "variant", "basis", "stage", "phase",
    "unit", "status",
)
_FINITE_FIELD_SUFFIXES = tuple(f"_{name}" for name in _FINITE_FIELD_TOKENS)
_FINITE_FIELD_NAMES = set(_FINITE_FIELD_TOKENS) | {
    "materialization", "residency", "pipe", "dequant", "traffic_model", "gather_position",
    "tp_output_placement", "scale_granularity", "activation", "collective", "precision", "quantization", "pack_format",
}
_DESERIALIZERS = {"json.loads", "yaml.safe_load", "ast.literal_eval"}


def dataclass_flag(record: CodecClass, symbols: Symbols, flag: str) -> bool:
    return any(
        isinstance(dec, ast.Call) and symbols.resolve(dec.func, record.scope) & {"dataclass", "dataclasses.dataclass"}
        and any(kw.arg == flag and literal(kw.value, True) for kw in dec.keywords)
        for dec in record.node.decorator_list
    )


class TT04Types(AnnotationResolver):
    def __init__(self, symbols: Symbols, records: list[CodecClass]) -> None:
        super().__init__(symbols)
        self.classes = {}
        self.lineages: dict[str, tuple[str, ...]] = {}
        for record in records:
            ref = f"{record.scope.prefix}.{record.node.name}"
            if ref not in self.classes or record.path.endswith(".py"):
                self.classes[ref] = record

    def refs(self, node: ast.AST, scope: Scope) -> frozenset[str]:
        return self.symbols.resolve(node.value if isinstance(node, ast.Subscript) else node, scope)

    def parts(self, expr: ast.AST, scope: Scope) -> Iterator[tuple[ast.AST, Scope]]:
        """Inspect the written type and its aliases, skipping Literal data and Annotated metadata."""
        pending = [(expr, scope)]
        seen = set()
        while pending:
            node, owner = pending.pop()
            node = alias_body(node)
            if (node, owner) in seen:
                continue
            seen.add((node, owner))
            yield node, owner
            if isinstance(node, REFS):
                pending.extend(self.symbols.type_expr(node, owner))
            elif isinstance(node, ast.Subscript):
                pending.extend(self.specialize(node, owner))
                pending.extend((item, owner) for item in self.type_arguments(node, owner))
            elif nested := self.union_parts(node, owner):
                pending.extend((item, owner) for item in nested)

    def mentions(self, node: ast.AST, scope: Scope, names: set[str]) -> bool:
        return any(
            dotted(expr.value if isinstance(expr, ast.Subscript) else expr).rsplit(".", 1)[-1] in names
            or any(ref.rsplit(".", 1)[-1] in names for ref in self.refs(expr, owner))
            for expr, owner in self.parts(node, scope)
        )

    def is_string(self, node: ast.AST, scope: Scope, *, newtype: bool = True) -> bool:
        for expr, owner in self.iter_union_members([node], scope):
            if self.symbols.resolve(expr, owner) == {"builtins.str"}:
                return True
            if (newtype and isinstance(expr, ast.Call) and len(expr.args) == 2
                    and self.typing_ref(self.symbols.resolve(expr.func, owner), "NewType")
                    and self.is_string(expr.args[1], owner)):
                return True
        return False

    def homogeneous_tuple(self, node: ast.AST, scope: Scope) -> ast.AST | None:
        if isinstance(node, ast.Subscript) and self.refs(node, scope) & _TUPLE_REFS:
            items = tuple_items(node.slice)
            if len(items) == 2 and literal(items[1], Ellipsis):
                return items[0]
        return None

    def string_pairs(self, node: ast.AST, scope: Scope) -> bool:
        item = self.homogeneous_tuple(node, scope)
        if item is None:
            return False
        for pair, owner in self.iter_union_members([item], scope):
            if isinstance(pair, ast.Subscript) and self.refs(pair, owner) & _TUPLE_REFS:
                items = tuple_items(pair.slice)
                if len(items) == 2 and not literal(items[1], Ellipsis) and self.is_string(items[0], owner):
                    return True
        return False

    def lineage(self, ref: str) -> tuple[str, ...]:
        if ref not in self.lineages:
            self.lineages[ref] = tuple(dict.fromkeys(self.ancestors(ref, frozenset())))
        return self.lineages[ref]

    def ancestors(self, ref: str, seen: frozenset[str]) -> Iterator[str]:
        if ref not in seen:
            yield ref
            if (record := self.classes.get(ref)) is not None:
                for base in record.bases:
                    yield from self.ancestors(base, seen | {ref})

    def closed_table_key(self, node: ast.AST, scope: Scope) -> bool:
        members = self.iter_union_members([node], scope)
        return bool(members) and all(
            (isinstance(item, ast.Subscript) and self.typing_ref(self.refs(item, owner), "Literal"))
            or (bool(refs := self.refs(item, owner)) and all(
                ref == "builtins.int" or _DOMAIN_ID in self.lineage(ref)
                or ref in self.classes and bool(_ENUM_REFS.intersection(self.lineage(ref)))
                for ref in refs
            ))
            for item, owner in members
        )

    def constructive(self, roots: tuple[str, ...], sites: dict[str, set[Site]]) -> set[str]:
        reachable: set[str] = set()
        seen = set()

        def field_problem(node: ast.AST, owner: Scope, path: str) -> str | None:
            members = self.iter_union_members([node], owner)
            if self.mentions(node, owner, _JSON_BAGS | _DELETED_TYPES):
                return "open bag"
            problems = [member_problem(expr, scope, path) for expr, scope in members]
            return next((problem for problem in problems if problem), None) if members else "unresolved type"

        def enter(ref: str, args: list[ast.AST], caller: Scope, path: str) -> None:
            record = self.classes[ref]
            reachable.add(ref)
            owner = Scope(record.scope.prefix, record.scope.package, [], record.scope)
            params = {
                param: None
                for base in record.node.bases if isinstance(base, ast.Subscript)
                for param in self.alias_parameters(base, record.scope)
            }
            # Normalize bindings before tracking recursive products.
            key = (ref, tuple(
                tuple((ast.dump(item), scope.prefix) for item, scope in self.iter_union_members([arg], caller))
                for arg in args
            ))
            if key in seen:
                return
            seen.add(key)
            if len(args) == len(params):
                owner.type_arguments.update(zip(params, ((arg, caller) for arg in args), strict=True))
            for base in record.node.bases:
                for base_ref in sorted(codec_ref(base, owner, self.symbols) & self.classes.keys()):
                    enter(base_ref, tuple_items(base.slice) if isinstance(base, ast.Subscript) else [], owner, path)
            for name, field in record.fields.items():
                if (problem := field_problem(field.annotation, owner, path)) is not None:
                    expression = f"{name}: {ast.unparse(field.annotation)} ({problem})"
                    target = record.path if under(record.path, SIM_PATH) else path
                    if target != record.path:
                        expression = f"{record.path}:{field.lineno} {expression}"
                    sites[target].add(Site(TT04_CONSTRUCTIVE_RULE, record.node.name,
                                           field.lineno if target == record.path else 1, field.col_offset, expression))
                if args and under(record.path, SIM_PATH) and self.bag_field(field.annotation, owner, strict_maps=False):
                    sites[record.path].add(Site(TT04_BAG_RULE, record.node.name, field.lineno, field.col_offset,
                                                f"{name}: {ast.unparse(field.annotation)}"))

        def member_problem(expr: ast.AST, scope: Scope, path: str) -> str | None:
            refs = self.refs(expr, scope)
            args = tuple_items(expr.slice) if isinstance(expr, ast.Subscript) else []
            if isinstance(expr, ast.Subscript):
                if self.typing_ref(refs, "Literal"):
                    return None
                arg_problems = [field_problem(arg, scope, path) for arg in args if not literal(arg, Ellipsis)]
                if self.typing_ref(refs, "Optional"):
                    return next((problem for problem in arg_problems if problem), None)
                if self.string_pairs(expr, scope):
                    return "string-keyed tuple"
                if _CANONICAL_TABLE in refs and (len(args) != 2 or not self.closed_table_key(args[0], scope)):
                    return "open CanonicalTable key"
                if problem := next((item for item in arg_problems if item), None):
                    return problem
            elif isinstance(expr, ast.Call) and len(expr.args) == 2 and self.typing_ref(
                self.symbols.resolve(expr.func, scope), "NewType",
            ):
                if self.is_string(expr.args[1], scope):
                    return "string NewType"
                return field_problem(expr.args[1], scope, path)
            elif literal(expr, None):
                return None
            if not refs:
                return "outside constructive grammar"
            for ref in sorted(refs):
                if ref in _TUPLE_REFS | _TT04_WRAPPERS:
                    if not isinstance(expr, ast.Subscript):
                        return "unparameterized container"
                elif ref in {_OPAQUE_PROVENANCE} | _ENUM_REFS | _CONSTRUCTIVE_LEAVES:
                    if isinstance(expr, ast.Subscript):
                        return "invalid type arguments"
                    continue
                elif ref in self.classes:
                    record = self.classes[ref]
                    lineage = self.lineage(ref)
                    if _ENUM_REFS.intersection(lineage):
                        continue
                    if not (_DOMAIN_ID in lineage or (
                        record.dataclass and dataclass_flag(record, self.symbols, "frozen")
                        and dataclass_flag(record, self.symbols, "slots")
                    )):
                        enter(ref, args, scope, path)
                        return "expected frozen, slotted product"
                else:
                    return "outside constructive grammar"
                if ref in self.classes:
                    enter(ref, args, scope, path)
            return None

        for root in roots:
            if (record := self.classes.get(root)) is not None:
                if not (dataclass_flag(record, self.symbols, "frozen") and dataclass_flag(record, self.symbols, "slots")):
                    sites[record.path].add(Site(TT04_CONSTRUCTIVE_RULE, record.node.name, record.node.lineno,
                                                record.node.col_offset, "causal root must be a frozen, slotted product"))
                enter(root, [], record.scope, record.path)
        return reachable

    def bag_field(self, node: ast.AST, scope: Scope, *, strict_maps: bool) -> bool:
        return self.mentions(node, scope, _JSON_BAGS) or any(
            self.string_pairs(expr, owner) or strict_maps and (
                bool(self.refs(expr, owner) & _DICT_REFS)
                or isinstance(expr, ast.Subscript) and bool(self.refs(expr, owner) & _MAPPING_REFS)
                and self.is_string(tuple_items(expr.slice)[0], owner)
            )
            for expr, owner in self.parts(node, scope)
        )

    def bare_string_field(self, node: ast.AST, scope: Scope) -> bool:
        for expr, owner in self.iter_union_members([node], scope):
            if self.is_string(expr, owner):
                return True
            if isinstance(expr, ast.Subscript):
                refs = self.refs(expr, owner)
                if self.typing_ref(refs, "Optional") and self.bare_string_field(expr.slice, owner):
                    return True
                if refs & SLOT_REFS and self.is_string(expr.slice, owner):
                    return True
        return False


_CONSTRUCTIVE_LEAVES = {f"builtins.{name}" for name in ("bool", "int", "float", "bytes", "str")} | {
    "fractions.Fraction",
} | NONE_REFS


def tt04_field_sites(types: TT04Types, records: list[CodecClass]) -> dict[str, set[Site]]:
    sites: dict[str, set[Site]] = defaultdict(set)
    roots = tuple(dict.fromkeys(ref for root in _CAUSAL_ROOTS for ref in sorted(types.symbols.exported(root))))
    reachable = types.constructive(roots, sites)
    root_bases = {ref for root in roots for ref in types.lineage(root)}
    for record in records:
        path, scope, cls = record.path, record.scope, record.node
        if not under(path, SIM_PATH):
            continue
        ref = f"{scope.prefix}.{cls.name}"
        qualname = ref.removeprefix(f"{module_name(path)}.")
        in_ir = under(path, _CAUSAL_DIRS[0])
        causal = any(under(path, prefix) for prefix in _BAG_PATHS)
        strict_maps = in_ir or path in _BAG_PATHS[-2:] or ref in root_bases
        if ref in reachable or (causal and dataclass_flag(record, types.symbols, "frozen")) or strict_maps:
            for name, field in record.fields.items():
                if types.bag_field(field.annotation, scope, strict_maps=strict_maps):
                    sites[path].add(Site(TT04_BAG_RULE, qualname, field.lineno, field.col_offset,
                                         f"{name}: {ast.unparse(field.annotation)}"))
        filename = PurePosixPath(path).stem
        if in_ir and (fnmatchcase(filename, "op_*contract*") or filename.startswith("op_semantics")):
            for field in cls.body:
                if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
                    continue
                name = field.target.id
                if (name in _FINITE_FIELD_NAMES or name.endswith(_FINITE_FIELD_SUFFIXES)) and (
                    types.bare_string_field(field.annotation, scope)
                ):
                    sites[path].add(Site(TT04_DOMAIN_RULE, qualname, field.lineno, field.col_offset,
                                         f"{name}: {ast.unparse(field.annotation)}"))
        if ref == _OPAQUE_PROVENANCE:
            for item in cls.body:
                if (isinstance(item, FUNCTIONS) and item.name == "entries"
                        or isinstance(item, ast.AnnAssign) and dotted(item.target) == "entries"
                        or isinstance(item, ast.Assign) and any(dotted(target) == "entries" for target in item.targets)):
                    sites[path].add(Site(TT04_NONINTERFERENCE_RULE, qualname, item.lineno, item.col_offset,
                                         "public OpaqueProvenance.entries"))
    for ref, record in types.classes.items():
        name = _DELETED_FIELDS.get(record.node.name)
        if name and under(record.path, SIM_PATH):
            for base in types.lineage(ref):
                if (owner := types.classes.get(base)) is not None and under(owner.path, SIM_PATH):
                    for item in owner.node.body:
                        if (isinstance(item, FUNCTIONS) and item.name == name
                                or isinstance(item, ast.AnnAssign) and dotted(item.target) == name
                                or isinstance(item, ast.Assign) and any(dotted(target) == name for target in item.targets)):
                            sites[owner.path].add(Site(TT04_BAG_RULE, owner.node.name, item.lineno, item.col_offset,
                                                       f"{record.node.name}.{name}"))
    return sites


_PROVENANCE_EXPORTS = {"export_provenance_pairs", "export_provenance_records"}
_PROVENANCE_WRITES = {"from_pairs", "from_diagnostic", "with_entry", "merged"}
_PROVENANCE_BUILTINS = {
    "len", "iter", "next", "list", "tuple", "set", "frozenset", "dict", "bool",
    "repr", "str", "hash", "sorted", "reversed", "min", "max", "any", "all", "enumerate", "sum", "zip",
}
_PROVENANCE_TRUTH_TESTS = {"bool", "builtins.bool", "operator.truth", "operator.not_"}
_PROVENANCE_OBSERVERS = (
    _PROVENANCE_BUILTINS | {f"builtins.{name}" for name in _PROVENANCE_BUILTINS}
    | _REFLECTION_REFS | _PROVENANCE_TRUTH_TESTS
    | {"dataclasses.asdict", "dataclasses.astuple", "operator.length_hint", "operator.getitem"}
)
_PROVENANCE_CONTAINERS = _TUPLE_REFS | {"builtins.list", "builtins.set", "builtins.frozenset"} | {
    f"{mod}.{name}" for mod in (*TYPING_MODULES, "collections.abc")
    for name in ("List", "Set", "FrozenSet", "Sequence", "Iterable", "Iterator")
}


class TT04Runtime:
    """Check reads using declared value types and lexical assignment aliases."""

    def __init__(self, types: TT04Types, modules: dict[str, ast.Module]) -> None:
        self.types = types
        self.symbols = types.symbols
        self.functions = {
            f"{module}.{node.name}": (node, self.symbols.modules[module][0])
            for module, tree in modules.items() for node in statements(tree.body) if isinstance(node, FUNCTIONS)
        }
        self.fields = {ref: self.annotated_fields(record) for ref, record in types.classes.items()}
        self.member_annotations: dict[tuple[str, str, bool], tuple[ast.AST, Scope] | None] = {}
        self.parallel_keys = {
            ref: keys for ref in types.classes if (keys := self.string_tuple_fields(ref))
        }

    def annotated_fields(self, record: CodecClass) -> dict[str, tuple[ast.AST, Scope]]:
        fields = {
            item.target.id: (item.annotation, record.scope) for item in record.node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            and not self.types.typing_ref(codec_ref(item.annotation, record.scope, self.symbols), "ClassVar")
        }
        for method in record.node.body:
            if isinstance(method, FUNCTIONS) and method.name == "__init__":
                args = method.args.posonlyargs + method.args.args
                if args:
                    fields.update({
                        field.target.attr: (field.annotation, record.scope)
                        for field in statements(method.body) if isinstance(field, ast.AnnAssign)
                        and isinstance(field.target, ast.Attribute) and dotted(field.target.value) == args[0].arg
                    })
        return fields

    def string_tuple_fields(self, ref: str) -> set[str]:
        inherited = {
            name: annotation for base in reversed(self.types.lineage(ref))
            for name, annotation in self.fields.get(base, {}).items()
        }
        tuples = {name for name, (annotation, scope) in inherited.items() if any(
            isinstance(expr, ast.Subscript) and self.types.refs(expr, owner) & _TUPLE_REFS
            for expr, owner in self.types.iter_union_members([annotation], scope)
        )}
        if len(tuples) < 2:
            return set()
        return {
            name for name in tuples if any(
                (item := self.types.homogeneous_tuple(expr, owner)) is not None
                and self.types.is_string(item, owner, newtype=False)
                for expr, owner in self.types.iter_union_members([inherited[name][0]], inherited[name][1])
            )
        }

    def member_annotation(self, ref: str, name: str, *, method: bool = False) -> tuple[ast.AST, Scope] | None:
        if ref not in self.types.classes:
            return None
        key = (ref, name, method)
        if key not in self.member_annotations:
            self.member_annotations[key] = self.find_member_annotation(ref, name, method)
        return self.member_annotations[key]

    def find_member_annotation(self, ref: str, name: str, method: bool) -> tuple[ast.AST, Scope] | None:
        for base in self.types.lineage(ref):
            if (record := self.types.classes.get(base)) is None:
                continue
            for member in reversed(record.node.body):
                if (isinstance(member, FUNCTIONS) and member.name == name and member.returns is not None
                        and (method or any(dotted(dec) in {"property", "cached_property"} for dec in member.decorator_list))):
                    return member.returns, record.scope
            if not method and (annotation := self.fields[base].get(name)) is not None:
                return annotation
        return None

    def types_of(
        self,
        node: ast.AST,
        scope: Scope,
        seen: set[tuple[object, ...]] | frozenset[tuple[object, ...]] | None = None,
    ) -> Iterator[tuple[ast.AST, Scope]]:
        visited: set[tuple[object, ...]] = seen if isinstance(seen, set) else (set(seen) if seen else set())
        key: tuple[object, ...] = ("name", id(scope), node.id) if isinstance(node, ast.Name) else (id(node), id(scope))
        if key in visited:
            return
        visited.add(key)
        if isinstance(node, ast.Dict):
            yield node, scope
        elif isinstance(node, ast.Name):
            current = scope
            while current is not None:
                if node.id in current.annotations:
                    yield current.annotations[node.id], current
                    return
                var_key: tuple[object, ...] = ("var", id(current), node.id)
                if var_key in visited:
                    return
                if node.id in current.value_aliases or node.id in current.bindings:
                    visited.add(var_key)
                for value in current.value_aliases.get(node.id, ()):
                    yield from self.types_of(value, current, visited)
                if node.id in current.bindings:
                    for value in current.bindings[node.id]:
                        if isinstance(value, ast.expr):
                            yield from self.types_of(value, current, visited)
                        elif value == f"{SIM}.ir.provenance.EMPTY_PROVENANCE":
                            yield forward_ref(_OPAQUE_PROVENANCE), scope
                    if not current.bindings[node.id] and current.parent is not None:
                        ref = current.parent.prefix
                        record = self.types.classes.get(ref)
                        if record is not None:
                            method_name = current.prefix.rsplit(".", 1)[-1]
                            for method in record.node.body:
                                if isinstance(method, FUNCTIONS) and method.name == method_name:
                                    args = method.args.posonlyargs + method.args.args
                                    if args and args[0].arg == node.id:
                                        yield forward_ref(ref), scope
                                    break
                    break
                current = current.parent
        elif isinstance(node, ast.Attribute):
            name = dotted(node)
            if (annotation := scope.annotations.get(name)) is not None:
                yield annotation, scope
            else:
                for value in scope.value_aliases.get(name, ()):
                    yield from self.types_of(value, scope, visited)
            for typ, owner in self.value_members(node.value, scope, visited):
                refs = self.types.refs(typ, owner)
                if node.attr == "value" and isinstance(typ, ast.Subscript) and refs & TOTAL_WRAPPER_REFS:
                    yield typ.slice, owner
                for ref in refs:
                    if (annotation := self.member_annotation(ref, node.attr)) is not None:
                        yield annotation
        elif isinstance(node, ast.Call):
            refs = self.types.refs(node.func, scope)
            if _OPAQUE_PROVENANCE in refs or any(ref in self.types.classes for ref in refs):
                yield node.func, scope
            for ref in refs:
                if (function := self.functions.get(ref)) is not None and function[0].returns is not None:
                    yield function[0].returns, function[1]
            if isinstance(node.func, ast.Attribute):
                receiver = node.func.value
                write_method = node.func.attr in _PROVENANCE_WRITES
                if write_method and self.symbols.resolve(receiver, scope) & {
                    _OPAQUE_PROVENANCE, f"{SIM}.ir.provenance.EMPTY_PROVENANCE",
                }:
                    yield forward_ref(_OPAQUE_PROVENANCE), scope
                    write_method = False
                for typ, owner in self.value_members(receiver, scope, visited):
                    recv_refs = self.types.refs(typ, owner)
                    if write_method and any(_OPAQUE_PROVENANCE in self.types.lineage(ref) for ref in recv_refs):
                        yield forward_ref(_OPAQUE_PROVENANCE), scope
                        write_method = False
                    for ref in recv_refs:
                        if (annotation := self.member_annotation(ref, node.func.attr, method=True)) is not None:
                            yield annotation
        elif isinstance(node, ast.Subscript):
            iterating = node.slice is _ITERATION_ITEM
            real_slice = isinstance(node.slice, ast.Slice) and not iterating
            if isinstance(node.value, (ast.Tuple, ast.List)) and not real_slice:
                items = node.value.elts
                if (isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
                        and -len(items) <= node.slice.value < len(items)):
                    items = [items[node.slice.value]]
                for item in items:
                    yield from self.types_of(item, scope, visited)
            for typ, owner in self.value_members(node.value, scope, visited):
                if isinstance(typ, ast.Dict):
                    for dict_key, value in zip(typ.keys, typ.values, strict=True):
                        if dict_key is None:
                            continue
                        if iterating:
                            yield from self.types_of(dict_key, owner, visited)
                        elif (not isinstance(node.slice, ast.Constant) or not isinstance(dict_key, ast.Constant)
                              or node.slice.value == dict_key.value):
                            yield from self.types_of(value, owner, visited)
                elif isinstance(typ, ast.Subscript):
                    refs = self.types.refs(typ, owner)
                    args = tuple_items(typ.slice)
                    if refs & (_DICT_REFS | _MAPPING_REFS) and len(args) == 2:
                        yield args[0 if iterating else 1], owner
                    elif args and refs & _PROVENANCE_CONTAINERS:
                        if real_slice:
                            yield typ, owner
                        elif literal(args[-1], Ellipsis):
                            yield args[0], owner
                        elif (isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
                              and refs & _TUPLE_REFS and -len(args) <= node.slice.value < len(args)):
                            yield args[node.slice.value], owner
                        else:
                            yield from ((arg, owner) for arg in args)
        elif isinstance(node, ast.IfExp):
            yield from self.types_of(node.body, scope, visited)
            yield from self.types_of(node.orelse, scope, visited)
        elif isinstance(node, ast.NamedExpr):
            yield from self.types_of(node.value, scope, visited)

    def value_members(
        self,
        node: ast.AST,
        scope: Scope,
        seen: set[tuple[object, ...]] | frozenset[tuple[object, ...]] | None = None,
    ) -> Iterator[tuple[ast.AST, Scope]]:
        for typ, owner in self.types_of(node, scope, seen):
            for member, origin in self.types.iter_union_members([typ], owner):
                if isinstance(member, ast.Subscript) and self.types.typing_ref(self.types.refs(member, origin), "Optional"):
                    yield from self.types.iter_union_members([member.slice], origin)
                else:
                    yield member, origin

    def opaque(
        self,
        node: ast.AST,
        scope: Scope,
        seen: set[tuple[object, ...]] | frozenset[tuple[object, ...]] | None = None,
    ) -> bool:
        if self.symbols.resolve(node, scope) & {f"{SIM}.ir.provenance.EMPTY_PROVENANCE"}:
            return True
        return any(
            any(_OPAQUE_PROVENANCE in self.types.lineage(ref) for ref in self.types.refs(typ, owner))
            for typ, owner in self.value_members(node, scope, seen)
        )

    def check(self, scanner: Scanner, node: ast.AST) -> None:
        scope = scanner.scope
        if (isinstance(node, DEFS) and node.name in _DELETED_TYPES
                or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in _DELETED_TYPES):
            scanner.report(TT04_BAG_RULE, node, node.name if isinstance(node, DEFS) else node.id)
        # AG018 guards the read-only rendering boundary in export/.
        sim_export = under(scanner.path, f"{SIM_PATH}/export")
        provenance_impl = scanner.path == f"{SIM_PATH}/ir/provenance.py"
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and (
            node.attr in _DELETED_FIELDS.values() or node.attr == "entries"
        ):
            refs = {base for typ, owner in self.value_members(node.value, scope)
                    for ref in self.types.refs(typ, owner) for base in self.types.lineage(ref)}
            if any(_DELETED_FIELDS.get(ref.rsplit(".", 1)[-1]) == node.attr for ref in refs):
                scanner.report(TT04_BAG_RULE, node)
            if node.attr == "entries" and _OPAQUE_PROVENANCE in refs:
                scanner.report(TT04_NONINTERFERENCE_RULE, node, "public OpaqueProvenance.entries")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for local, target in import_edges(node, scope.package):
                refs = self.symbols.exported(target)
                names = {ref.rsplit(".", 1)[-1] for ref in (*refs, target, local)}
                if names & _DELETED_TYPES:
                    scanner.report(TT04_BAG_RULE, node)
                if not (sim_export or provenance_impl) and names & _PROVENANCE_EXPORTS:
                    scanner.report(TT04_NONINTERFERENCE_RULE, node)
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "index"
                    and self.parallel_lookup(node.func.value, scope)):
                scanner.report(TT04_BAG_RULE, node, f"parallel tuple lookup: {ast.unparse(node.func.value)}")
            if any(under(scanner.path, prefix) for prefix in _CAUSAL_DIRS) and (
                self.symbols.resolve(node.func, scope) & _DESERIALIZERS
            ):
                scanner.report(TT04_DOMAIN_RULE, node)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Call, ast.Name)):
            for lookup, owner in self.symbols.type_expr(node.slice, scope):
                if (isinstance(lookup, ast.Call) and isinstance(lookup.func, ast.Attribute)
                        and lookup.func.attr == "index" and not self.parallel_lookup(lookup.func.value, owner)
                        and self.parallel_tuple_index(node.value, scope, lookup.func.value, owner)):
                    scanner.report(TT04_BAG_RULE, node.slice, f"parallel tuple lookup: {ast.unparse(lookup.func.value)}")
        if not (sim_export or provenance_impl) and scanner.anchor is None:
            self.provenance_reads(scanner, node)

    def parallel_lookup(self, node: ast.AST, scope: Scope, seen: frozenset = frozenset()) -> bool:
        if (node, scope) in seen:
            return False
        if isinstance(node, ast.Attribute):
            return any(node.attr in self.parallel_keys.get(ref, ())
                       for typ, owner in self.value_members(node.value, scope) for ref in self.types.refs(typ, owner))
        if isinstance(node, ast.Name):
            while scope is not None:
                if node.id in scope.bindings:
                    return any(self.parallel_lookup(value, scope, seen | {(node, scope)})
                               for value in scope.bindings[node.id] if isinstance(value, ast.expr))
                scope = scope.parent
        return False

    def parallel_tuple_index(self, values: ast.AST, scope: Scope, keys: ast.AST, key_scope: Scope) -> bool:
        return dotted(values) != dotted(keys) and any(
            (item := self.types.homogeneous_tuple(typ, owner)) is not None
            and self.types.is_string(item, owner, newtype=False)
            for typ, owner in self.value_members(keys, key_scope)
        ) and any(
            isinstance(typ, ast.Subscript) and self.types.refs(typ, owner) & _TUPLE_REFS
            for typ, owner in self.value_members(values, scope)
        )

    def provenance_reads(self, scanner: Scanner, node: ast.AST) -> None:
        scope = scanner.scope
        operands = ()
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr not in _PROVENANCE_WRITES or isinstance(node, ast.Subscript):
            operands = (node.value,)
        elif isinstance(node, ast.Compare):
            operands = (node.left, *node.comparators)
        elif isinstance(node, ast.Match):
            operands = (node.subject,)
        elif isinstance(node, ast.match_case) and node.guard is not None:
            node = node.guard
            operands = (self.truth_result(node),)
        elif isinstance(node, ast.MatchClass) and self.symbols.resolve(node.cls, scope) & {_OPAQUE_PROVENANCE}:
            scanner.report(TT04_NONINTERFERENCE_RULE, node, "OpaqueProvenance class pattern")
        elif isinstance(node, ast.comprehension):
            if self.opaque(node.iter, scope):
                scanner.report(TT04_NONINTERFERENCE_RULE, node.iter, f"iterate {ast.unparse(node.iter)}")
            for test in node.ifs:
                if self.opaque(self.truth_result(test), scope):
                    scanner.report(TT04_NONINTERFERENCE_RULE, test)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            operands = (node.iter,)
        elif isinstance(node, (ast.Starred, ast.YieldFrom, ast.FormattedValue)) or (
            isinstance(node, ast.keyword) and node.arg is None
        ):
            operands = (node.value,)
        elif isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            operands = (self.truth_result(node.test),)
        elif isinstance(node, ast.BoolOp):
            operands = tuple(self.truth_result(value) for value in node.values[:-1])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operands = (self.truth_result(node.operand),)
        elif isinstance(node, ast.Assign) and any(isinstance(target, (ast.Tuple, ast.List)) for target in node.targets):
            operands = (node.value,)
        elif isinstance(node, ast.Call):
            refs = self.symbols.resolve(node.func, scope)
            if any(ref.rsplit(".", 1)[-1] in _PROVENANCE_EXPORTS for ref in (*refs, dotted(node.func))):
                scanner.report(TT04_NONINTERFERENCE_RULE, node)
            if refs & _PROVENANCE_TRUTH_TESTS:
                operands = tuple(self.truth_result(arg) for arg in node.args)
            elif refs & _PROVENANCE_OBSERVERS:
                operands = tuple(node.args)
        if any(self.opaque(operand, scope) for operand in operands):
            scanner.report(TT04_NONINTERFERENCE_RULE, node)

    @staticmethod
    def truth_result(node: ast.expr) -> ast.expr:
        """The final operand is tested by the enclosing truth context."""
        while isinstance(node, ast.BoolOp):
            node = node.values[-1]
        return node


@dataclass(slots=True)
class Scan:
    files: dict[str, str]
    total_loc: int
    summary: Counter
    findings: list[Finding]

    def entries(self) -> dict[str, dict[str, list[str]]]:
        entries: dict[str, dict[str, list[str]]] = {path: {} for path in self.files}
        for finding in self.findings:
            entries[finding.path].setdefault(finding.rule, []).append(finding.stable_id)
        for rules in entries.values():
            for ids in rules.values():
                ids.sort()
        return entries


def source_paths(root: Path):
    """Reject symlinked sources and directories that could hide unscanned Python."""
    if not (root / SIM_PATH).is_dir():
        raise ValueError(f"missing {SIM_PATH} in {root}")
    if any((root / part).is_symlink() for part in ("mindie_agent", SIM_PATH)):
        raise ValueError(f"symlinked Sim source root in {root}")

    def walk_error(exc: OSError) -> None:
        raise exc

    for folder, dirs, files in os.walk(root / SIM_PATH, onerror=walk_error):
        for name in (*dirs, *files):
            path = Path(folder, name)
            if path.is_symlink() and (name in dirs or path.suffix in {".py", ".pyi"}):
                raise ValueError(f"symlinked Sim source: {path.relative_to(root)}")
            if name in files and path.suffix in {".py", ".pyi"}:
                if not stat.S_ISREG(path.stat().st_mode):
                    raise ValueError(f"non-regular Sim source: {path.relative_to(root)}")
                yield path


def scan_tree(root: Path, *, git_root: Path | None = None, baseline_paths: set[str] | None = None) -> Scan:
    # The ASTs and their lexical indexes form an acyclic object graph. Avoid
    # repeatedly tracing the live trees while the parser allocates their nodes.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _scan_tree(root, git_root or root, baseline_paths)
    finally:
        if was_enabled:
            gc.enable()


def _fork_worker_count(item_count: int) -> int:
    if item_count < 32 or os.name != "posix" or threading.active_count() > 1:
        return 1
    if os.environ.get("MINDIE_CI_SERIAL") == "1":
        return 1
    if "fork" not in multiprocessing.get_all_start_methods():
        return 1
    return min(32, max(1, os.cpu_count() or 1))


_FORK_SCAN_STATE: tuple[
    list[tuple[str, ast.Module, Scope, list[tokenize.TokenInfo], int]],
    Symbols,
    dict[str, set[Site]],
    dict[str, set[Site]],
    TT04Runtime,
    frozenset[str],
    dict[str, str],
] | None = None


def _walk_module_chunk(indices: list[int]) -> tuple[list[tuple[int, list[Finding]]], Counter]:
    assert _FORK_SCAN_STATE is not None
    modules, symbols, codec_findings, tt04_findings, tt04, w0_paths, scan_files = _FORK_SCAN_STATE
    local_stats = Counter(dict.fromkeys((*TELEMETRY, *_RULE_SERIES), 0))
    chunk_out: list[tuple[int, list[Finding]]] = []
    for idx in indices:
        rel, tree, scope, comments, loc = modules[idx]
        scanner = Scanner(rel, symbols, scope, local_stats)
        scanner.sites.update(codec_findings.get(rel, ()))
        scanner.sites.update(tt04_findings.get(rel, ()))
        scanner.tt04 = tt04
        if loc > MAX_NEW_FILE_LOC and rel.endswith(".py") and rel not in w0_paths:
            scanner.sites.add(Site(
                MAX_NEW_FILE_LOC_RULE, "<module>", 1, 0,
                f"{loc} lines exceeds the {MAX_NEW_FILE_LOC}-line limit for new Python files",
            ))
        for token in comments:
            line, col = token.start
            scanner.sites.add(Site("TT05", "<module>", line, col, " ".join(token.string.split())))
        if rel.endswith(".pyi") and rel[:-1] in scan_files:
            scanner.sites.add(Site("TT05", "<module>", 1, 0, f"stub shadows {rel[:-1]}"))
        scanner.walk(tree)
        findings = scanner.findings()
        local_stats.update(item.rule for item in findings)
        local_stats.update(item.rule[:4] for item in findings if len(item.rule) > 4)
        chunk_out.append((idx, findings))
    return chunk_out, local_stats


def _scan_tree(root: Path, git_root: Path, baseline_paths: set[str] | None) -> Scan:
    global _FORK_SCAN_STATE
    paths = sorted(source_paths(root))
    w0_paths = w0_source_paths(git_root, baseline_paths)
    symbols = Symbols()
    stats = Counter(dict.fromkeys((*TELEMETRY, *_RULE_SERIES), 0))
    scan = Scan({}, 0, stats, [])
    modules: list[tuple[str, ast.Module, Scope, list[tokenize.TokenInfo], int]] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        scan.files[rel] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        source = raw.decode(encoding)
        loc = len(source.splitlines())
        scan.total_loc += loc
        tree = ast.parse(source, filename=rel, type_comments=True, feature_version=(3, 11))
        module = module_name(rel)
        package = module if path.stem == "__init__" else module.rpartition(".")[0]
        scope = Scope(module, package, tree.body)
        symbols.modules[module].append(scope)
        symbols.register_classes(scope, tree.body)
        # A lexical prefilter avoids tokenizing files without a possible
        # directive. Only COMMENT tokens can become suppression findings.
        comments = []
        if SUPPRESSION.search(source):
            for token in tokenize.generate_tokens(io.StringIO(source).readline):
                if token.type == tokenize.COMMENT and SUPPRESSION.search(token.string):
                    comments.append(token)
        modules.append((rel, tree, scope, comments, loc))
    codec_symbols = Symbols()
    codec_symbols.modules.update(symbols.modules)
    base_modules = []
    for path in sorted((root / CODEC_BASE_PATH).rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        with tokenize.open(path) as source:
            tree = ast.parse(source.read(), filename=rel, type_comments=True, feature_version=(3, 11))
        module = module_name(rel)
        package = module if path.stem == "__init__" else module.rpartition(".")[0]
        scope = Scope(module, package, tree.body)
        codec_symbols.modules[module].append(scope)
        base_modules.append((rel, tree, scope, [], 0))
    codec_findings = codec_sites(chain(modules, base_modules), codec_symbols)
    tt04_symbols = codec_symbols
    records = [
        record for rel, tree, scope, _, _ in chain(modules, base_modules)
        for record in codec_classes(rel, scope, tree.body, tt04_symbols)
    ]
    tt04_types = TT04Types(tt04_symbols, records)
    tt04_findings = tt04_field_sites(tt04_types, records)
    tt04 = TT04Runtime(tt04_types, {module_name(rel): tree for rel, tree, _, _, _ in chain(base_modules, reversed(modules))})
    for _, _, scope, _, _ in modules:
        scope.refs.clear()

    workers = _fork_worker_count(len(modules))
    if workers > 1:
        # Longest-processing-time (LOC descending) bin-packing avoids straggler tails.
        ranked = sorted(range(len(modules)), key=lambda i: (-modules[i][4], i))
        chunks: list[list[int]] = [[] for _ in range(workers)]
        loads = [0] * workers
        for idx in ranked:
            best = min(range(workers), key=loads.__getitem__)
            chunks[best].append(idx)
            loads[best] += max(1, modules[idx][4])
        chunks = [chunk for chunk in chunks if chunk]
        prev_state = _FORK_SCAN_STATE
        _FORK_SCAN_STATE = (modules, symbols, codec_findings, tt04_findings, tt04, w0_paths, scan.files)
        try:
            ctx = multiprocessing.get_context("fork")
            by_idx: dict[int, list[Finding]] = {}
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as pool:
                for chunk_out, local_stats in pool.map(_walk_module_chunk, chunks):
                    stats.update(local_stats)
                    for idx, findings in chunk_out:
                        by_idx[idx] = findings
            for idx in range(len(modules)):
                scan.findings.extend(by_idx[idx])
        finally:
            _FORK_SCAN_STATE = prev_state
        return scan

    pending = deque(modules)
    while pending:
        rel, tree, scope, comments, loc = pending.popleft()
        scanner = Scanner(rel, symbols, scope, stats)
        scanner.sites.update(codec_findings.get(rel, ()))
        scanner.sites.update(tt04_findings.get(rel, ()))
        scanner.tt04 = tt04
        if loc > MAX_NEW_FILE_LOC and rel.endswith(".py") and rel not in w0_paths:
            scanner.sites.add(Site(
                MAX_NEW_FILE_LOC_RULE, "<module>", 1, 0,
                f"{loc} lines exceeds the {MAX_NEW_FILE_LOC}-line limit for new Python files",
            ))
        for token in comments:
            line, col = token.start
            scanner.sites.add(Site("TT05", "<module>", line, col, " ".join(token.string.split())))
        if rel.endswith(".pyi") and rel[:-1] in scan.files:
            scanner.sites.add(Site("TT05", "<module>", 1, 0, f"stub shadows {rel[:-1]}"))
        scanner.walk(tree)
        findings = scanner.findings()
        scan.findings.extend(findings)
        stats.update(item.rule for item in findings)
        stats.update(item.rule[:4] for item in findings if len(item.rule) > 4)
    return scan


def managed(
    root: Path,
    *argv: str,
    clean_mypy_env: bool = False,
    timeout: int = 120,
) -> tuple[int | None, bytes, bytes]:
    # core.process and its dependency closure are stdlib-only. Use the gate's
    # checkout for the runner, including when scanning fixtures or Git archives.
    checkout = ROOT if (ROOT / "mindie_agent/core/process.py").is_file() else root
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

    result = run_owned(ProcessSpec(
        argv=argv, cwd=root, deadline=Deadline.from_timeout(timeout),
        env_unset=("MYPYPATH", "PYTHONPATH") if clean_mypy_env else (),
    ))
    if result.timed_out or result.cancelled or result.stdout_truncated or result.stderr_truncated:
        raise ValueError(f"could not capture complete output from {argv[0]}")
    return result.exit_code, result.stdout, result.stderr


def git(root: Path, *argv: str) -> bytes:
    code, output, errors = managed(root, "git", *argv)
    if code != 0:
        raise ValueError(f"git {' '.join(argv)}: {errors.decode(errors='replace').strip() or code}")
    return output


def git_commit(root: Path, ref: str) -> str:
    return git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


def valid_path(path: str, *, source: bool = False) -> bool:
    pure = PurePosixPath(path)
    return (
        under(path, SIM_PATH) and pure.as_posix() == path and ".." not in pure.parts
        and "\\" not in path and not any(ord(char) < 32 for char in path)
        and (not source or pure.suffix in {".py", ".pyi"})
    )


def unique_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError(f"duplicate JSON key in baseline: {name}")
        result[name] = value
    return result


def baseline_source_paths(data: dict, key: str) -> list[str]:
    paths = data.get(key)
    if (not isinstance(paths, list)
            or any(not isinstance(path, str) or not valid_path(path, source=True) for path in paths)
            or paths != sorted(set(paths))):
        raise ValueError(f"{key} must contain sorted, unique Sim source paths")
    return paths


def source_inventory_digest(inventory: list[str] | dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def load_baseline(raw: bytes) -> dict:
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or data.get("schema_version") not in SUPPORTED_SCHEMAS:
        raise ValueError(f"expected baseline schema {' or '.join(SUPPORTED_SCHEMAS)}")
    sparse = data["schema_version"] == SCHEMA_V2
    if not isinstance(data.get("base_commit"), str) or not re.fullmatch(r"[a-f0-9]{40,64}", data["base_commit"]):
        raise ValueError("invalid baseline base_commit")
    for name in ("files_scanned", "total_loc"):
        if type(data.get(name)) is not int or data[name] < 0:
            raise ValueError(f"invalid baseline {name}")
    locks = data.get("locked_dirs")
    if (not isinstance(locks, list) or any(not isinstance(path, str) or not valid_path(path) for path in locks)
            or locks != sorted(set(locks))):
        raise ValueError("locked_dirs must contain sorted, unique Sim paths")
    entries = data.get("entries")
    summary = data.get("summary")
    if not isinstance(entries, dict) or not isinstance(summary, dict):
        raise ValueError("baseline entries and summary must be objects")
    counts = Counter(dict.fromkeys(_RULE_SERIES, 0))
    for path, rules in entries.items():
        if not valid_path(path, source=True) or not isinstance(rules, dict):
            raise ValueError(f"invalid baseline path: {path}")
        if sparse and not rules:
            raise ValueError(f"sparse baseline entry must contain findings: {path}")
        for rule, ids in rules.items():
            if (not _RULE.fullmatch(rule) or not isinstance(ids, list) or not ids
                    or any(not isinstance(item, str) or not _STABLE_ID.fullmatch(item) for item in ids)
                    or ids != sorted(ids)):
                raise ValueError(f"invalid baseline multiset: {path} [{rule}]")
            counts[rule] += len(ids)
            if len(rule) > 4:
                counts[rule[:4]] += len(ids)
    for rule in ("TT08", "TT09"):
        if rule not in summary and counts[rule] == 0:
            del counts[rule]
    if (set(summary) - set(TELEMETRY) != set(counts) or set(TELEMETRY) - set(summary)
            or any(type(value) is not int or value < 0 for value in summary.values())
            or any(summary[name] != count for name, count in counts.items())):
        raise ValueError("baseline summary disagrees with entry counts")
    if sparse:
        inventory = baseline_source_paths(data, "source_inventory")
        w0_paths = baseline_source_paths(data, "w0_grandfathered_paths")
        if source_inventory_digest(w0_paths) != W0_GRANDFATHERED_SHA256:
            raise ValueError("baseline w0_grandfathered_paths must match pinned W0 inventory")
        if len(inventory) != data["files_scanned"] or set(entries).difference(inventory):
            raise ValueError("baseline source inventory disagrees with files_scanned or entries")
        if source_inventory_digest(inventory) != data.get("source_inventory_sha256"):
            raise ValueError("baseline source_inventory_sha256 disagrees with source_inventory")
    elif len(entries) != data["files_scanned"]:
        raise ValueError("baseline source inventory disagrees with files_scanned")
    return data


def baseline_data(scan: Scan, commit: str, locks: list[str], config: Path) -> dict:
    inventory = sorted(scan.files)
    return {
        "schema_version": SCHEMA_V2,
        "base_commit": commit,
        "files_scanned": len(scan.files),
        "total_loc": scan.total_loc,
        "locked_dirs": locks,
        "summary": dict(scan.summary),
        "source_inventory": inventory,
        "source_inventory_sha256": source_inventory_digest(inventory),
        "w0_grandfathered_paths": sorted(_pinned_w0_paths()),
        "mypy_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "entries": {path: rules for path, rules in scan.entries().items() if rules},
    }


def excess_entries(current: dict, allowed: dict):
    for path, rules in current.items():
        for rule, ids in rules.items():
            excess = Counter(ids) - Counter(allowed.get(path, {}).get(rule, ()))
            if excess:
                yield path, rule, excess


def git_inventory(root: Path, commit: str) -> dict[str, str]:
    result = {}
    for row in git(root, "ls-tree", "-rz", commit, "--", SIM_PATH).split(b"\0"):
        if not row:
            continue
        header, name = row.split(b"\t", 1)
        path = os.fsdecode(name)
        if PurePosixPath(path).suffix in {".py", ".pyi"}:
            result[path] = header.split()[-1].decode()
    return result


@cache
def _pinned_w0_paths() -> frozenset[str]:
    paths = json.loads(zlib.decompress(base64.b64decode(_W0_GRANDFATHERED_B64)))
    if source_inventory_digest(paths) != W0_GRANDFATHERED_SHA256:
        raise ValueError("embedded grandfathered paths must match pinned W0 inventory")
    return frozenset(paths)


def w0_source_paths(root: Path, baseline_paths: set[str] | None = None) -> frozenset[str]:
    try:
        commit = git_commit(root, W0_COMMIT)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        # Source archives and shallow clones can lack the pinned Git tree.
        pinned = _pinned_w0_paths()
        return pinned if baseline_paths is None else pinned.intersection(baseline_paths)
    paths = sorted(git_inventory(root, commit))
    if source_inventory_digest(paths) != W0_GRANDFATHERED_SHA256:
        raise ValueError("Git grandfathered paths must match pinned W0 inventory")
    return frozenset(paths)


def bootstrap_scan(root: Path, commit: str, scan: Scan) -> Scan:
    """Only the pinned W0 parent may lack a committed baseline."""
    if commit != W0_COMMIT:
        raise ValueError(f"protected commit {commit} has no {BASELINE}")
    if git_inventory(root, commit) == scan.files:
        return scan
    with tempfile.TemporaryDirectory(prefix="sim-total-baseline-") as tmp:
        archive = Path(tmp) / "sim.tar"
        paths = [SIM_PATH]
        if git(root, "ls-tree", commit, "--", CODEC_BASE_PATH):
            paths.append(CODEC_BASE_PATH)
        git(root, "archive", "--format=tar", f"--output={archive}", commit, *paths)
        with tarfile.open(archive) as bundle:
            bundle.extractall(tmp, filter="data")
        return scan_tree(Path(tmp))


def locked(path: str, locks: list[str]) -> bool:
    return any(under(path, prefix) for prefix in locks)


def locked_renames(git_root: Path, root: Path, commit: str,
                   target: str | None, old: list[str], new: list[str]) -> list[str]:
    if not old:
        return []
    records = iter(git(git_root, "diff", "-M", "--name-status", "-z", commit, *([target] if target else []), "--")
                   .decode("utf-8", errors="surrogateescape").rstrip("\0").split("\0"))
    errors = []
    removed = set()
    for status in records:
        if not status:
            break
        path = next(records)
        if status.startswith(("R", "C")):
            destination = next(records)
            if status.startswith("R") and locked(path, old) and not locked(destination, new):
                errors.append(f"locked rename must keep destination locked: {path} -> {destination}")
        elif status == "D" and locked(path, old):
            removed.add(path)
    if not target and removed:
        # Git's ordinary worktree diff omits untracked destinations.
        blobs = git_inventory(git_root, commit)
        by_blob = {blobs[path]: path for path in removed if path in blobs}
        for name in git(git_root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
            dest = os.fsdecode(name)
            if dest and not locked(dest, new) and (root / dest).is_file():
                raw = (root / dest).read_bytes()
                blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
                if blob in by_blob:
                    errors.append(f"locked rename must keep destination locked: {by_blob[blob]} -> {dest}")
    return errors


def protected_checks(root: Path, git_root: Path, ref: str, target: str | None,
                     baseline: dict, scan: Scan) -> list[str]:
    commit = git_commit(git_root, ref)
    target = git_commit(git_root, target) if target else None
    tracked = git(git_root, "ls-tree", commit, "--", BASELINE)
    if tracked:
        original = load_baseline(git(git_root, "show", f"{commit}:{BASELINE}"))
        old_entries, old_locks = original["entries"], original["locked_dirs"]
    else:
        original = None
        old_entries, old_locks = bootstrap_scan(git_root, commit, scan).entries(), []
    locks = baseline["locked_dirs"]
    entries = baseline["entries"]
    sparse = baseline["schema_version"] == SCHEMA_V2
    compare_sparse = sparse or (original is not None and original["schema_version"] == SCHEMA_V2)
    if compare_sparse:
        entries = {path: rules for path, rules in entries.items() if rules}
        old_entries = {path: rules for path, rules in old_entries.items() if rules}
    errors = [f"locked_dirs shrank: {path}" for path in old_locks if not locked(path, locks)]
    if original is not None and original["schema_version"] == SCHEMA_V2 and not sparse:
        errors.append("baseline schema_version cannot downgrade from /2 to /1")
    if sparse:
        w0_paths = baseline["w0_grandfathered_paths"]
        if (w0_paths != sorted(w0_source_paths(git_root))
                or (original is not None and original["schema_version"] == SCHEMA_V2
                    and w0_paths != original["w0_grandfathered_paths"])):
            errors.append("baseline w0_grandfathered_paths must match pinned W0 inventory")
    for path, rule, ids in excess_entries(entries, old_entries):
        errors.append(f"baseline increased: {path} [{rule}] ({ids.total()} new stable ID(s))")
    if original != baseline:
        metadata = ("files_scanned", "total_loc", "summary", "source_inventory_sha256", "mypy_config_sha256")
        if entries != old_entries:
            actual_entries = scan.entries()
            if compare_sparse:
                actual_entries = {path: rules for path, rules in actual_entries.items() if rules}
            if entries != actual_entries:
                errors.append("edited baseline entries must match the current scan")
        if original is None or entries != old_entries or any(
            baseline.get(key) != original.get(key) for key in metadata
        ):
            actual = baseline_data(scan, baseline["base_commit"], locks, root / CONFIG)
            if not sparse:
                # The legacy /1 digest covers blob IDs as well as paths.
                actual["source_inventory_sha256"] = source_inventory_digest(scan.files)
            for key in metadata:
                if baseline.get(key) != actual[key]:
                    errors.append(f"edited baseline {key} must match the current scan")
        if original is None and baseline["base_commit"] != W0_COMMIT:
            errors.append(f"initial baseline must be generated at {W0_COMMIT}")
    errors.extend(locked_renames(git_root, root, commit, target, old_locks, locks))
    return errors


def verify_config(root: Path) -> Path:
    path = root / CONFIG
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(path.read_text(encoding="utf-8"), source=CONFIG)
    if (config.defaults() or config.sections() != ["mypy"]
            or {key: value.lower() for key, value in config["mypy"].items()} != STRICT_CONFIG):
        raise ValueError(f"{CONFIG} must preserve the required strict settings without overrides")
    return path


def mypy_command() -> tuple[str, ...]:
    command = shutil.which("mypy")
    if command:
        return (command,)
    local = Path.home() / ".local" / "bin" / ("mypy.exe" if os.name == "nt" else "mypy")
    if local.is_file() and os.access(local, os.X_OK):
        return (str(local),)
    if importlib.util.find_spec("mypy") is not None:
        return (sys.executable, "-m", "mypy")
    raise ValueError("mypy is required for locked Sim paths and was not found")


def _resolve_mypy_cache(config: Path, follow_args: tuple[str, ...]) -> tuple[str, Path | None]:
    """Return (cache_dir_arg, lock_path) honoring opt-in MINDIE_SIM_MYPY_CACHE_DIR."""
    env_cache = os.environ.get("MINDIE_SIM_MYPY_CACHE_DIR")
    if not env_cache:
        return os.devnull, None
    key_material = (
        f"{sys.version_info[0]}.{sys.version_info[1]}|"
        f"{sys.executable}|{','.join(follow_args)}|"
    ).encode() + config.read_bytes()
    bucket = Path(env_cache) / hashlib.sha256(key_material).hexdigest()[:16]
    bucket.mkdir(parents=True, exist_ok=True)
    return str(bucket), bucket.with_suffix(".lock")


class _PendingMypy:
    """Single-threaded Popen handle so mypy overlaps scan_tree without blocking fork()."""

    def __init__(self, root: Path, config: Path, sources: list[str]) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="sim-total-mypy-")
        self._lock_fp: io.TextIOWrapper | None = None
        self._out_path = Path(self._tmp.name) / "output.txt"
        self._out_fp: io.BufferedWriter | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        try:
            command = mypy_command()
            arguments = Path(self._tmp.name) / "sources.txt"
            arguments.write_text("\n".join(sources) + "\n", encoding="utf-8")
            follow_args = () if SIM_PATH in LOCKED_TOTAL_TYPED_DIRS else ("--follow-imports=silent",)
            cache_arg, lock_path = _resolve_mypy_cache(config, follow_args)
            if lock_path is not None and _fcntl is not None:
                self._lock_fp = lock_path.open("a+", encoding="utf-8")
                _fcntl.flock(self._lock_fp.fileno(), _fcntl.LOCK_EX)
            env = {k: v for k, v in os.environ.items() if k not in ("MYPYPATH", "PYTHONPATH")}
            self._out_fp = self._out_path.open("wb")
            self._proc = subprocess.Popen(
                [
                    *command, "--config-file", str(config), *follow_args,
                    "--python-executable", sys.executable,
                    "--cache-dir", cache_arg, "--no-color-output", f"@{arguments}",
                ],
                cwd=root,
                env=env,
                stdout=self._out_fp,
                stderr=subprocess.STDOUT,
            )
        except BaseException:
            self.abort()
            raise

    def collect(self, *, timeout: int = 240) -> list[str]:
        try:
            assert self._proc is not None
            try:
                code = self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                self._proc.kill()
                self._proc.wait()
                raise ValueError("could not capture complete output from mypy") from exc
            if self._out_fp is not None:
                self._out_fp.flush()
                self._out_fp.close()
                self._out_fp = None
            raw = self._out_path.read_bytes()
            return [] if code == 0 else [
                f"strict mypy failed (exit {code})", *raw.decode(errors="replace").splitlines(),
            ]
        finally:
            self._cleanup()

    def abort(self) -> None:
        try:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        if self._out_fp is not None:
            self._out_fp.close()
            self._out_fp = None
        if self._lock_fp is not None:
            if _fcntl is not None:
                _fcntl.flock(self._lock_fp.fileno(), _fcntl.LOCK_UN)
            self._lock_fp.close()
            self._lock_fp = None
        self._tmp.cleanup()


def check_mypy(root: Path, config: Path, sources: list[str]) -> list[str]:
    if not sources:
        return []
    # Explicit files avoid mypy's directory-discovery exclusions. A response
    # file keeps package-wide locks within Windows command-line limits.
    command = mypy_command()
    follow_args = () if SIM_PATH in LOCKED_TOTAL_TYPED_DIRS else ("--follow-imports=silent",)
    cache_arg, lock_path = _resolve_mypy_cache(config, follow_args)
    lock_fp: io.TextIOWrapper | None = None
    try:
        if lock_path is not None and _fcntl is not None:
            lock_fp = lock_path.open("a+", encoding="utf-8")
            _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix="sim-total-mypy-") as tmp:
            arguments = Path(tmp) / "sources.txt"
            arguments.write_text("\n".join(sources) + "\n", encoding="utf-8")
            code, out, err = managed(
                root, *command, "--config-file", str(config), *follow_args,
                "--python-executable", sys.executable,
                "--cache-dir", cache_arg, "--no-color-output", f"@{arguments}",
                clean_mypy_env=True, timeout=240,
            )
    finally:
        if lock_fp is not None:
            if _fcntl is not None:
                _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_UN)
            lock_fp.close()
    return [] if code == 0 else [
        f"strict mypy failed (exit {code})", *(out + err).decode(errors="replace").splitlines(),
    ]


def uncovered_findings(scan: Scan, baseline: dict) -> list[Finding]:
    locks = baseline["locked_dirs"]
    findings = []
    allowed = baseline["entries"]
    counts = {(path, rule): Counter(ids) for path, rules in allowed.items() for rule, ids in rules.items()}
    # Slot names in pre-existing, unlocked files are advisory until the file is
    # locked. Baseline occurrences remain tracked so new occurrences cannot be
    # disguised as existing debt.
    for finding in scan.findings:
        key = (finding.path, finding.rule)
        ids = counts.get(key, {})
        if (finding.rule in ALWAYS_ENFORCED_RULES or locked(finding.path, locks)
                or not ids.get(finding.stable_id)):
            findings.append(finding)
        else:
            ids[finding.stable_id] -= 1
    return findings


def verify(root: Path, git_root: Path, args: argparse.Namespace, scan: Scan,
           baseline: dict, config: Path,
           pending_mypy: _PendingMypy | None = None) -> tuple[list[Finding], list[str]]:
    locks = baseline["locked_dirs"]
    errors = [f"required locked path missing: {path}"
              for path in LOCKED_TOTAL_TYPED_DIRS if not locked(path, locks)]
    if baseline["schema_version"] == SCHEMA_V2:
        inventory = sorted(scan.files)
        if baseline["source_inventory"] != inventory:
            errors.append("baseline source_inventory must match the current scan")
        if baseline["source_inventory_sha256"] != source_inventory_digest(inventory):
            errors.append("baseline source_inventory_sha256 must match the current scan")
    for path in locks:
        if not any(under(source, path) for source in scan.files):
            errors.append(f"locked path has no Python sources: {path}")
    findings = uncovered_findings(scan, baseline)
    if args.base:
        errors.extend(protected_checks(root, git_root, args.base, args.target, baseline, scan))
    if (args.verify or args.check_locked_mypy or args.require_mypy) and not errors:
        if pending_mypy is not None:
            errors.extend(pending_mypy.collect())
        else:
            errors.extend(check_mypy(root, config, [path for path in scan.files if locked(path, locks)]))
    elif pending_mypy is not None:
        pending_mypy.abort()
    return findings, errors


def emit(args: argparse.Namespace, scan: Scan | None, findings: list[Finding], errors: list[str]) -> int:
    status = "FAIL" if findings or errors else "PASS"
    if args.json:
        print(json.dumps({
            "status": status, "files_scanned": len(scan.files) if scan else 0,
            "total_loc": scan.total_loc if scan else 0, "summary": dict(scan.summary) if scan else {},
            "findings": [asdict(item) for item in findings], "errors": errors,
        }, sort_keys=True))
    else:
        for item in findings[:30]:
            print(f"[{item.rule}] {item.path}:{item.line}:{item.col} {item.qualname}: {item.expression}")
        for error in errors:
            print(error)
        if scan is not None:
            print(" ".join(f"{key}={scan.summary[key]}" for key in TELEMETRY))
            print(f"sim_total_typing: {status} ({len(scan.files)} files, {scan.total_loc} LOC, {len(findings)} new/locked)")
        else:
            print(f"sim_total_typing: {status}")
    return int(status == "FAIL")


_EXTERNAL_FULL = ("mindie_agent/contracts", "scripts/dev")
_EXTERNAL_RATCHET = ("mindie_agent/profiler/sim_export", "mindie_agent/integrations")
_EXTERNAL_REFLECTION = {"getattr", "hasattr"}


# These are the modules that own JSON and canonical wire decoding. A file
# named "wire.py" in a business package does not acquire an exemption.
_DICT_CODECS = frozenset({
    f"{SIM_PATH}/schema/json_wire.py",
    f"{SIM_PATH}/schema/json_codec.py",
    CANONICAL_WIRE_PATH,
})
_MAPPING_TYPES = _DICT_REFS | _MAPPING_REFS | {"Mapping", "MutableMapping"}


def _static_tables(module: Scope, symbols: Symbols) -> set[str]:
    """Only a single module-level declaration can establish a constant table."""
    tables: set[str] = set()
    for name, bindings in module.bindings.items():
        if len(bindings) != 1 or not re.fullmatch(r"_*[A-Z][A-Z0-9_]*", name):
            continue
        value = bindings[0]
        if isinstance(value, ast.Call) and "types.MappingProxyType" in symbols.resolve(value.func, module):
            tables.add(name)
            continue
        annotation = module.annotations.get(name)
        if annotation is None:
            continue
        base = alias_body(annotation)
        if isinstance(base, ast.Subscript):
            base = base.value
        if symbols.resolve(base, module) & {"Final", "typing.Final", "typing_extensions.Final"} and (
            isinstance(value, (ast.Dict, ast.DictComp))
            or isinstance(value, ast.Call) and "builtins.dict" in symbols.resolve(value.func, module)
        ):
            tables.add(name)
    return tables


def string_dict_sites(path: str, source: str) -> list[Finding]:
    """One finding per probe, preserving multiplicity and lexical ownership."""
    tree = ast.parse(source, filename=path, feature_version=(3, 11))
    if path in _DICT_CODECS:
        return []
    name = module_name(path)
    package = name if PurePosixPath(path).stem == "__init__" else name.rpartition(".")[0]
    module = Scope("", package, tree.body)
    symbols = Symbols()
    tables = _static_tables(module, symbols)
    findings: list[Finding] = []

    def mapping_type(node: ast.AST, scope: Scope) -> bool:
        if isinstance(node, ast.Tuple):
            return any(mapping_type(item, scope) for item in node.elts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return mapping_type(node.left, scope) or mapping_type(node.right, scope)
        return bool(symbols.resolve(node, scope) & _MAPPING_TYPES)

    def static_table(node: ast.expr, scope: Scope) -> bool:
        if not isinstance(node, ast.Name) or node.id not in tables:
            return False
        while scope.parent is not None:
            if node.id in scope.bindings or node.id in scope.value_aliases:
                return False
            scope = scope.parent
        return True

    def record(node: ast.Call, scope: Scope, rule: str) -> None:
        owner = scope.prefix or "<module>"
        expression = ast.unparse(node)
        key = f"{path}|{owner}|{rule}|{expression}".encode()
        stable_id = hashlib.sha256(key).hexdigest()[:16]
        findings.append(Finding(rule, path, owner, node.lineno, node.col_offset + 1, expression, stable_id))

    def visit(node: ast.AST, scope: Scope, fallback: bool = False) -> None:
        if isinstance(node, (*DEFS, ast.Lambda)):
            label = "<lambda>" if isinstance(node, ast.Lambda) else node.name
            body = [] if isinstance(node, ast.Lambda) else node.body
            scope = Scope(f"{scope.prefix}.{label}".lstrip("."), package, body, scope)
            if not isinstance(node, ast.ClassDef):
                for arg in ast.iter_child_nodes(node.args):
                    if isinstance(arg, ast.arg):
                        scope.bindings[arg.arg].append(arg)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            scope = Scope(scope.prefix, package, [], scope)
            for generator in node.generators:
                scope.bind_value(generator.target, generator.iter)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for operand in node.values[:-1]:
                visit(operand, scope, True)
            visit(node.values[-1], scope, fallback)
            return
        elif isinstance(node, ast.Call) and node.args:
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                    and not static_table(node.func.value, scope)):
                record(node, scope, "STRING_DICT_OR" if fallback else "STRING_DICT_GET")
            elif (len(node.args) == 2 and "builtins.isinstance" in symbols.resolve(node.func, scope)
                  and mapping_type(node.args[1], scope)):
                record(node, scope, "STRING_DICT_SHAPE")
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, module)
    return sorted(findings, key=lambda item: (item.line, item.col))


def _string_dict_probing(
    root: Path, git_root: Path, base_ref: str | None, target_ref: str | None,
) -> tuple[list[Finding], int]:
    """Audit all sources, or charge only new sites against a protected Git tree."""
    base = git_commit(git_root, base_ref) if base_ref else None
    target = git_commit(git_root, target_ref) if target_ref and target_ref.upper() != "WORKTREE" else None
    old = git_inventory(git_root, base) if base else {}
    current = git_inventory(git_root, target) if target else {
        path.relative_to(root).as_posix(): "" for path in source_paths(root)
    }
    findings: list[Finding] = []
    scanned = 0
    for path, blob in sorted(current.items()):
        if target and old.get(path) == blob:
            continue
        raw = git(git_root, "show", f"{target}:{path}") if target else (root / path).read_bytes()
        if not target and path in old and old[path] == hashlib.sha1(
            f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False,
        ).hexdigest():
            continue
        scanned += 1
        sites = string_dict_sites(path, raw.decode(tokenize.detect_encoding(io.BytesIO(raw).readline)[0]))
        if sites and path in old:
            prior = git(git_root, "show", f"{base}:{path}")
            previous = prior.decode(tokenize.detect_encoding(io.BytesIO(prior).readline)[0])
            remaining = Counter(item.stable_id for item in string_dict_sites(path, previous))
            for item in sites:
                if remaining[item.stable_id]:
                    remaining[item.stable_id] -= 1
                else:
                    findings.append(item)
        else:
            findings.extend(sites)
    return findings, scanned


def _external_sites(path: str, source: str, ratchet: bool) -> list[tuple[Finding, int]]:
    tree = ast.parse(source, filename=path)
    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    typing_modules = set(TYPING_MODULES)
    builtin_modules = {"builtins"}
    any_names = {"Any"}
    reflections = set(_EXTERNAL_REFLECTION)
    typing_refs: dict[str, str] = {}
    dict_names = {"dict"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in TYPING_MODULES:
                    typing_modules.add(alias.asname or alias.name)
                elif alias.name == "builtins":
                    builtin_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module in TYPING_MODULES:
                    typing_refs[local] = alias.name
                    if alias.name == "Any":
                        any_names.add(local)
                    elif alias.name == "Dict":
                        dict_names.add(local)
                elif node.module == "builtins" and alias.name in _EXTERNAL_REFLECTION:
                    reflections.add(local)
                elif node.module == "builtins" and alias.name == "dict":
                    dict_names.add(local)

    allowed_lines = {
        token.start[0] for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and token.string.startswith("# ALLOWED_REFLECT:")
    } if "# ALLOWED_REFLECT:" in source else set()
    result: list[tuple[Finding, int]] = []

    def typing_name(node: ast.AST) -> str:
        ref = dotted(node)
        module, _, name = ref.rpartition(".")
        return name if module in typing_modules else typing_refs.get(ref, ref)

    def reflection_ref(node: ast.AST) -> bool:
        name = dotted(node)
        module, _, attr = name.rpartition(".")
        return name in reflections or module in builtin_modules and attr in _EXTERNAL_REFLECTION

    def record(rule: str, expr: ast.AST, origin: ast.AST) -> None:
        scopes: list[str] = []
        enclosing = parents.get(origin)
        while enclosing is not None:
            if isinstance(enclosing, DEFS):
                scopes.append(enclosing.name)
            enclosing = parents.get(enclosing)
        owner = ".".join(reversed(scopes)) or "<module>"
        expression = ast.unparse(expr)
        stable = f"{rule}:{owner}:{ast.dump(expr)}"
        result.append((
            Finding(rule, path, owner, origin.lineno, origin.col_offset + 1, expression, stable),
            origin.end_lineno or origin.lineno,
        ))

    def annotation_strings(node: ast.AST, origin: ast.AST | None = None) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if (parsed := forward_ref(node.value)) is not None:
                annotation_strings(parsed, origin or node)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            if origin is not None and (dotted(node) in any_names or typing_name(node) == "Any"):
                record("EXTERNAL_ANY", node, origin)
        elif isinstance(node, ast.Subscript):
            name = typing_name(node.value)
            if name == "Literal":
                return
            parts = tuple_items(node.slice)
            if origin is not None:
                check_dict(node, origin)
            for part in parts[:1] if name == "Annotated" else parts:
                annotation_strings(part, origin)
        elif isinstance(node, (ast.BinOp, ast.Tuple, ast.List, ast.Starred)):
            for child in ast.iter_child_nodes(node):
                annotation_strings(child, origin)

    def check_dict(node: ast.Subscript, origin: ast.AST) -> None:
        if ratchet and (dotted(node.value) in dict_names or typing_name(node.value) == "Dict"):
            parts = [alias_body(part) for part in tuple_items(node.slice)]
            if [dotted(part) for part in parts] == ["str", "object"]:
                record("EXTERNAL_OPEN_DICT", node, origin)

    for node in nodes:
        if isinstance(node, (ast.Name, ast.Attribute)) and (
            dotted(node) in any_names or typing_name(node) == "Any"
        ):
            record("EXTERNAL_ANY", node, node)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module in TYPING_MODULES:
            for alias in node.names:
                if alias.name == "Any":
                    record("EXTERNAL_ANY", alias, alias)
        elif isinstance(node, ast.Subscript):
            check_dict(node, node)
        elif isinstance(node, ast.Call):
            if node.lineno not in allowed_lines and reflection_ref(node.func):
                record("EXTERNAL_REFLECTION", node, node)
            if node.args and typing_name(node.func) in {"cast", "ForwardRef", "TypeAliasType"}:
                for arg in node.args[1:2] if typing_name(node.func) == "TypeAliasType" else node.args[:1]:
                    annotation_strings(arg)
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            if (
                node.lineno not in allowed_lines and reflection_ref(node)
                and not (isinstance(parent, ast.Call) and parent.func is node)
            ):
                record("EXTERNAL_REFLECTION", node, node)
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            annotation_strings(node.annotation)
            if isinstance(node, ast.AnnAssign) and node.value is not None and typing_name(node.annotation) == "TypeAlias":
                annotation_strings(node.value)
        elif isinstance(node, FUNCTIONS) and node.returns is not None:
            annotation_strings(node.returns)
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.Subscript, ast.BinOp)):
            if isinstance(node.value, (ast.Subscript, ast.BinOp)) or any(
                isinstance(target, ast.Name) and target.id[:1].isupper() for target in node.targets
            ):
                annotation_strings(node.value)
        elif type(node).__name__ == "TypeAlias":
            annotation_strings(node.value)
    return result


def _external_typing(
    root: Path, git_root: Path, base_ref: str | None, target_ref: str | None,
) -> tuple[list[Finding], int]:
    prefixes = (*_EXTERNAL_FULL, *_EXTERNAL_RATCHET)
    base = git_commit(git_root, base_ref) if base_ref else None
    target = git_commit(git_root, target_ref) if target_ref and target_ref.upper() != "WORKTREE" else None
    if target:
        paths = {os.fsdecode(path) for path in git(
            git_root, "ls-tree", "-rz", "--name-only", target, "--", *prefixes,
        ).split(b"\0") if path.endswith(b".py")}
    else:
        paths = {path.relative_to(root).as_posix() for prefix in prefixes for path in (root / prefix).rglob("*.py")
                 if path.is_file() and "__pycache__" not in path.parts}
    changed = paths
    old_paths: set[str] = set()
    if base:
        changed = {os.fsdecode(path) for path in git(
            git_root, "diff", "--no-renames", "--name-only", "-z", base, *([target] if target else []),
            "--", *_EXTERNAL_RATCHET,
        ).split(b"\0")}
        old_paths = {os.fsdecode(path) for path in git(
            git_root, "ls-tree", "-rz", "--name-only", base, "--", *_EXTERNAL_RATCHET,
        ).split(b"\0")}
        changed.update(paths - old_paths)
    findings: list[Finding] = []
    scanned = 0
    for path in sorted(paths):
        ratchet = any(under(path, prefix) for prefix in _EXTERNAL_RATCHET)
        if ratchet and path not in changed and (target or root == git_root):
            continue
        source = (git(git_root, "show", f"{target}:{path}").decode() if target
                  else (root / path).read_text(encoding="utf-8"))
        if not source.strip():
            continue
        scanned += 1
        current = _external_sites(path, source, ratchet)
        if not (current and ratchet and base and path in old_paths):
            findings.extend(item for item, _ in current)
            continue
        previous = git(git_root, "show", f"{base}:{path}").decode()
        remaining = Counter(item.stable_id for item, _ in _external_sites(path, previous, ratchet))
        changed_lines = {
            line for op, _, _, start, end in SequenceMatcher(
                None, previous.splitlines(), source.splitlines(), autojunk=False,
            ).get_opcodes() if op != "equal" for line in range(start + 1, end + 1)
        }
        for item, _ in sorted(current, key=lambda site: any(
            line in changed_lines for line in range(site[0].line, site[1] + 1)
        )):
            if remaining[item.stable_id]:
                remaining[item.stable_id] -= 1
            else:
                findings.append(item)
    return findings, scanned


def _emit_external(args: argparse.Namespace, findings: list[Finding], errors: list[str], scanned: int = 0) -> int:
    status = "FAIL" if findings or errors else "PASS"
    if args.json:
        print(json.dumps({
            "status": status, "files_scanned": scanned,
            "findings": [asdict(item) for item in findings], "errors": errors,
        }, sort_keys=True))
    else:
        for item in findings[:30]:
            print(f"[{item.rule}] {item.path}:{item.line}:{item.col} {item.qualname}: {item.expression}")
        for error in errors:
            print(error)
        mode = "string_dict_probing" if args.check_string_dict_probing else "external_typing"
        print(f"{mode}: {status} ({scanned} files, {len(findings)} findings)")
    return int(status == "FAIL")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--generate-baseline", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check-external-typing", action="store_true",
                        help="Scan Stage-E typing outside Sim independently of the protected baseline.")
    parser.add_argument("--check-string-dict-probing", action="store_true",
                        help="Audit Sim literal-key get and mapping probes. With --base fail only on new sites.")
    parser.add_argument("--base", help="Protected Git commit containing the previous baseline")
    parser.add_argument("--check-locked-mypy", action="store_true")
    parser.add_argument("--require-mypy", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--git-repo", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--target", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not (args.generate_baseline or args.verify or args.base or args.check_locked_mypy or args.require_mypy
            or args.json or args.check_external_typing or args.check_string_dict_probing):
        parser.error("choose --verify, --check-external-typing, --check-string-dict-probing, "
                     "--generate-baseline, --base, --check-locked-mypy or --json")
    if args.check_string_dict_probing and (
        args.verify or args.generate_baseline or args.baseline or args.check_locked_mypy
        or args.require_mypy or args.check_external_typing
    ):
        parser.error("--check-string-dict-probing is independent of baseline, mypy and external modes")
    if args.check_external_typing and (
        args.verify or args.generate_baseline or args.baseline or args.check_locked_mypy or args.require_mypy
    ):
        parser.error("--check-external-typing is independent of simulator baseline and mypy modes")
    if args.generate_baseline and (args.verify or args.base or args.check_locked_mypy or args.require_mypy):
        parser.error("--generate-baseline cannot be combined with verification modes")
    root = args.repo.resolve()
    git_root = args.git_repo.resolve() if args.git_repo else root
    if args.check_external_typing or args.check_string_dict_probing:
        try:
            check = _string_dict_probing if args.check_string_dict_probing else _external_typing
            findings, scanned = check(root, git_root, args.base, args.target)
            return _emit_external(args, findings, [], scanned)
        except TimeoutError:
            raise
        except (OSError, ValueError, SyntaxError, RecursionError, tokenize.TokenError) as exc:
            return _emit_external(args, [], [str(exc)])
    path = args.baseline or root / BASELINE
    scan = None
    try:
        config = verify_config(root)
        baseline = load_baseline(path.read_bytes()) if path.is_file() or not args.generate_baseline else None
        w0_paths = set(baseline["w0_grandfathered_paths"]) if baseline and baseline["schema_version"] == SCHEMA_V2 else None
        pending_mypy: _PendingMypy | None = None
        if (
            not args.generate_baseline
            and baseline is not None
            and (args.verify or args.check_locked_mypy or args.require_mypy)
            and os.environ.get("MINDIE_CI_SERIAL") != "1"
        ):
            locks = baseline["locked_dirs"]
            locked_sources = [
                p.relative_to(root).as_posix()
                for p in sorted(source_paths(root))
                if locked(p.relative_to(root).as_posix(), locks)
            ]
            if len(locked_sources) >= 32:
                try:
                    pending_mypy = _PendingMypy(root, config, locked_sources)
                except ValueError:
                    # Defer missing-mypy errors to verify() so baseline/protected errors win first.
                    pending_mypy = None
        try:
            scan = scan_tree(root, git_root=git_root, baseline_paths=w0_paths)
            if args.generate_baseline:
                if SIM_PATH in LOCKED_TOTAL_TYPED_DIRS:
                    locks = [SIM_PATH]
                else:
                    locks = sorted(set(LOCKED_TOTAL_TYPED_DIRS) | set(baseline["locked_dirs"] if baseline else ()))
                data = baseline_data(scan, git_commit(git_root, "HEAD"), locks, config)
                with tempfile.TemporaryDirectory(prefix=".sim-total-typing-", dir=args.generate_baseline.parent) as tmp:
                    pending = Path(tmp) / "baseline.json"
                    pending.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                    pending.replace(args.generate_baseline)
                return emit(args, scan, [], [])
            findings, errors = verify(root, git_root, args, scan, baseline, config, pending_mypy=pending_mypy)
            pending_mypy = None
            return emit(args, scan, findings, errors)
        finally:
            if pending_mypy is not None:
                pending_mypy.abort()
    except TimeoutError:
        raise
    except (OSError, ValueError, ImportError, SyntaxError, RecursionError, tokenize.TokenError, configparser.Error) as exc:
        return emit(args, scan, [], [str(exc)])


if __name__ == "__main__":
    raise SystemExit(main())
