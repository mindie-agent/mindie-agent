# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check Wave 5R1 simulator boundaries without importing simulation code."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .check_sim_hub_dag import (
        dotted,
        import_names,
        module_name,
        obligation_deriver_imports,
        resolve_alias,
    )
else:
    from check_sim_hub_dag import (
        dotted,
        import_names,
        module_name,
        obligation_deriver_imports,
        resolve_alias,
    )

NO_CASE = "SIM-NO-AMBIENT-CASE-01"
PURITY = "SIM-PURITY-01"
TOTAL_CMP = "SIM-TOTAL-CMP-01"
SINGLE_RECEIPT = "SIM-SINGLE-RECEIPT-01"
RULES = (NO_CASE, PURITY, TOTAL_CMP, SINGLE_RECEIPT)
SIM = "mindie_agent/sim/"
MCP = "mindie_agent/mcp/"
EVALUATOR = SIM + "hub/evaluator.py"
PHYSICAL_PLAN = SIM + "ir/physical_plan.py"
SPINE = SIM + "hub/spine.py"
SURFACES = (SIM + "export/xlsx_summary.py", SIM + "public/reporting.py")
SURFACE_DIRS = (*(SIM + part + "/" for part in ("cli", "agent", "explain", "public", "export", "modeling")), MCP)
PURE_DIRS = tuple(SIM + part + "/" for part in ("ir", "hub", "modeling", "prediction"))
REPLAY_METADATA = frozenset({"_PROJECTIONS", "plan_projection_metadata"})
RECEIPTS = frozenset({"EvaluatedOriginReceipt", "VerifiedLogicalProgram"})
SEALS = frozenset({"plan_sha256", "physical_plan_sha256", "receipt_sha256"})
CONTAINERS = frozenset({"dict", "list", "set", "defaultdict", "OrderedDict", "deque"})
MUTATORS = frozenset({
    "add", "append", "clear", "difference_update", "discard", "extend", "insert", "intersection_update",
    "move_to_end", "pop", "popitem", "remove", "reverse", "setdefault", "sort", "symmetric_difference_update",
    "update", "__setitem__", "__delitem__",
})
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True, slots=True, order=True)
class Violation:
    rule: str
    path: str
    line: int
    detail: str


def parameters(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> tuple[ast.arg, ...]:
    args = function.args
    return (*args.posonlyargs, *args.args, *args.kwonlyargs,
            *(arg for arg in (args.vararg, args.kwarg) if arg is not None))


def assigned(node: ast.AST) -> tuple[list[ast.expr], ast.expr | None]:
    match node:
        case ast.Assign(targets=targets, value=value):
            return targets, value
        case ast.AnnAssign(target=target, value=value):
            return [target], value
        case ast.NamedExpr(target=target, value=value):
            return [target], value
        case _:
            return [], None


class Source:
    def __init__(self, path: str, tree: ast.Module):
        self.path = path
        self.tree = tree
        markers = (ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
        scope_types = (*FUNCTION, ast.ClassDef, ast.Lambda)
        nodes: list[ast.AST] = [tree]
        parents: dict[ast.AST, ast.AST] = {}
        owners: dict[ast.AST, ast.AST] = {tree: tree}
        calls: list[ast.Call] = []
        imports: list[ast.AST] = []
        globals_by_scope: dict[ast.AST, set[str]] = defaultdict(set)
        assigns: list[tuple[ast.AST, ast.AST]] = []
        func_nodes: list[tuple[ast.AST, ast.AST]] = []
        stack: list[tuple[ast.AST, ast.AST]] = [(tree, tree)]
        while stack:
            node, owner = stack.pop()
            child_owner = node if isinstance(node, scope_types) else owner
            for field in node._fields:
                val = getattr(node, field, None)
                if isinstance(val, ast.AST):
                    if not isinstance(val, markers):
                        nodes.append(val)
                        parents[val] = node
                        owners[val] = child_owner
                        stack.append((val, child_owner))
                        if isinstance(val, ast.Call):
                            calls.append(val)
                        elif isinstance(val, (ast.Import, ast.ImportFrom)):
                            imports.append(val)
                        elif isinstance(val, ast.Global):
                            globals_by_scope[child_owner].update(val.names)
                        elif isinstance(val, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                            assigns.append((val, child_owner))
                        elif isinstance(val, (*FUNCTION, ast.Lambda)):
                            func_nodes.append((val, child_owner))
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, ast.AST) and not isinstance(item, markers):
                            nodes.append(item)
                            parents[item] = node
                            owners[item] = child_owner
                            stack.append((item, child_owner))
                            if isinstance(item, ast.Call):
                                calls.append(item)
                            elif isinstance(item, (ast.Import, ast.ImportFrom)):
                                imports.append(item)
                            elif isinstance(item, ast.Global):
                                globals_by_scope[child_owner].update(item.names)
                            elif isinstance(item, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                                assigns.append((item, child_owner))
                            elif isinstance(item, (*FUNCTION, ast.Lambda)):
                                func_nodes.append((item, child_owner))
        self.nodes = nodes
        self.parents = parents
        self.owners = owners
        self.call_nodes = tuple(calls)
        module = module_name(Path(path), Path("."))
        package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
        self.aliases = import_names(imports, package)
        self.bindings = defaultdict(list)
        self.globals = globals_by_scope
        for node, scope in func_nodes:
            if isinstance(node, (*FUNCTION, ast.Lambda)):
                for arg in parameters(node):
                    self.bindings[node, arg.arg].append(arg.annotation)
                if isinstance(node, FUNCTION):
                    self.bindings[scope, node.name].append(node.returns)
        for node, scope in assigns:
            targets, value = assigned(node)
            for target in targets:
                name = dotted(target)
                if name:
                    owner = tree if name in self.globals[scope] else scope
                    self.bindings[owner, name].append(value)
                    if isinstance(node, ast.AnnAssign):
                        self.bindings[owner, name].append(node.annotation)

    def names(self, node: ast.AST) -> set[str]:
        return {name.rpartition(".")[-1] for name in resolve_alias(dotted(node), self.aliases)}

    def calls(self, node: ast.Call, name: str, module: str = "") -> bool:
        def matches(expr: ast.expr) -> bool:
            lexical = dotted(expr)
            return lexical == name or (
                f"{module}.{name}" in resolve_alias(lexical, self.aliases) if module else name in self.names(expr)
            )

        return self.evidence(node.func, self.owners[node], matches) if module else matches(node.func)

    def annotation_has(self, annotation: ast.expr | None, names: frozenset[str]) -> bool:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return False
        return annotation is not None and any(
            self.names(node) & names for node in ast.walk(annotation) if isinstance(node, (ast.Name, ast.Attribute))
        )

    def evidence(self, expr: ast.expr | None, scope: ast.AST, predicate, seen=frozenset()) -> bool:
        if expr is None or expr in seen:
            return False
        if predicate(expr):
            return True
        seen = seen | {expr}
        if isinstance(expr, ast.IfExp):
            return any(self.evidence(branch, scope, predicate, seen) for branch in (expr.body, expr.orelse))
        if isinstance(expr, ast.Call):
            return self.evidence(expr.func, scope, predicate, seen)
        if isinstance(expr, ast.Subscript):
            return self.evidence(expr.value, scope, predicate, seen)
        name = dotted(expr)
        while name:
            if (scope, name) in self.bindings:
                return any(self.evidence(value, scope, predicate, seen) for value in self.bindings[scope, name])
            if scope is self.tree:
                break
            scope = self.owners[scope]
        return False

    def issue(self, rule: str, node: ast.AST, detail: str) -> Violation:
        return Violation(rule, self.path, getattr(node, "lineno", 1), detail)


def replay_functions(source: Source) -> set[ast.AST]:
    functions = {
        (source.owners[node], node.name): node for node in source.nodes if isinstance(node, FUNCTION)
    }
    pending = [node for (owner, name), node in functions.items() if (
        owner is source.tree and name == "evaluate_physical_plan"
    ) or (isinstance(owner, ast.ClassDef) and owner.name == "CanonicalOriginSpine" and name == "evaluate")]
    reached: set[ast.AST] = set()
    while pending:
        fn = pending.pop()
        if fn in reached:
            continue
        reached.add(fn)
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            name = dotted(call.func)
            scope = source.owners[call]
            if name.startswith(("self.", "cls.", "CanonicalOriginSpine.")):
                for parent in ancestors(source, call):
                    if isinstance(parent, ast.ClassDef):
                        method = functions.get((parent, name.rpartition(".")[-1]))
                        if method is not None:
                            pending.append(method)
                        break
            elif name and "." not in name:
                while True:
                    helper = functions.get((scope, name))
                    if helper is not None:
                        pending.append(helper)
                        break
                    if scope is source.tree:
                        break
                    scope = source.owners[scope]
    return reached


def ambient_case(source: Source):
    path = source.path
    whole_file = path in (EVALUATOR, PHYSICAL_PLAN)
    if not (whole_file or path == SPINE or path.startswith(SIM + "prediction/execution/")):
        return
    banned = REPLAY_METADATA | ({"_replay_case"} if whole_file or path == SPINE else set())
    if path == SPINE:
        banned |= {"_logical_graph_bindings"}
    restricted = replay_functions(source) if path in (EVALUATOR, SPINE) else set()
    if path.startswith(SIM + "prediction/execution/"):
        restricted.update(node for node in source.nodes if isinstance(node, FUNCTION) and any(
            source.annotation_has(arg.annotation, frozenset({"PhysicalKernelPlan"})) for arg in parameters(node)
        ))
    for node in source.nodes:
        scope = source.owners[node]
        while scope is not source.tree and scope not in restricted:
            scope = source.owners[scope]
        replay = whole_file or scope in restricted or node in restricted
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported = {part for alias in node.names for part in alias.name.split(".")}
            if imported & (banned | ({"Case"} if replay else set())):
                yield source.issue(NO_CASE, node, "ambient replay import")
        if isinstance(node, (ast.Name, ast.Attribute)):
            names = source.names(node)
            if names & banned or (replay and names & {"Case"}):
                yield source.issue(NO_CASE, node, "ambient replay reference")
        if replay and isinstance(node, (ast.arg, ast.AnnAssign, *FUNCTION)):
            annotation = node.returns if isinstance(node, FUNCTION) else node.annotation
            if isinstance(annotation, ast.Constant) and source.annotation_has(annotation, frozenset({"Case"})):
                yield source.issue(NO_CASE, node, "Case annotation")
        if replay and isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and dotted(node) == "self.case":
            yield source.issue(NO_CASE, node, "self.case read at the physical-plan replay boundary")


def mutable(source: Source, expr: ast.expr, *, empty_only: bool = False) -> bool:
    match expr:
        case ast.Dict(keys=of) | ast.List(elts=of) | ast.Set(elts=of):
            return not empty_only or not of
        case ast.DictComp() | ast.ListComp() | ast.SetComp():
            return not empty_only
        case ast.Call(func=func):
            return bool(source.names(func) & CONTAINERS)
        case ast.Tuple(elts=items) | ast.BoolOp(values=items):
            return any(mutable(source, item, empty_only=empty_only) for item in items)
        case ast.IfExp(body=left, orelse=right):
            return mutable(source, left, empty_only=empty_only) or mutable(source, right, empty_only=empty_only)
        case _:
            return False


def mutable_global(source: Source, expr: ast.expr, scope: ast.AST, seen=frozenset()) -> bool:
    while isinstance(expr, (ast.Subscript, ast.Attribute)):
        expr = expr.value
    if not isinstance(expr, ast.Name) or (scope, expr.id) in seen:
        return False
    seen = seen | {(scope, expr.id)}
    while scope is not source.tree and expr.id not in source.globals[scope]:
        if (scope, expr.id) in source.bindings:
            return any(
                mutable_global(source, value, scope, seen)
                for value in source.bindings[scope, expr.id] if value is not None
            )
        scope = source.owners[scope]
    return source.evidence(expr, source.tree, lambda value: mutable(source, value))


def purity(source: Source):
    if not source.path.startswith(PURE_DIRS):
        return
    strict = source.path.startswith(PURE_DIRS[:2])
    for node in source.nodes:
        scope = source.owners[node]
        targets, value = assigned(node)
        if value is not None and any(
            isinstance(target, ast.Name) and (scope is source.tree or target.id in source.globals[scope])
            and (target.id in {"_PROJECTIONS", "_DIGEST_CACHE"} or mutable(source, value, empty_only=not strict))
            for target in targets
        ):
            yield source.issue(PURITY, node, "mutable module container")
        if isinstance(node, FUNCTION) and any(
            source.names(decorator.func if isinstance(decorator, ast.Call) else decorator)
            & {"cache", "lru_cache", "_bounded_lru_cache"} for decorator in node.decorator_list
        ) and (
            source.annotation_has(node.returns, CONTAINERS | {"MutableMapping", "MutableSequence", "MutableSet"}) or any(
                isinstance(child, ast.Return) and source.owners[child] is node
                and source.evidence(child.value, node, lambda expr: mutable(source, expr))
                for child in ast.walk(node)
            )
        ):
            yield source.issue(PURITY, node, "memoized function returns a mutable container")
        mutation = None
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            mutation = node.value
        elif isinstance(node, ast.AugAssign):
            mutation = node.target
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            mutation = node.func.value
        if mutation is not None and mutable_global(source, mutation, scope):
            yield source.issue(PURITY, node, "mutation of a module container")


def single_receipt(source: Source):
    calls = source.call_nodes
    check_constructor = source.path != EVALUATOR and source.path.startswith((SIM, MCP))
    if source.path in SURFACES and not any(source.calls(node, "verify_surface_projection") for node in calls):
        yield source.issue(SINGLE_RECEIPT, source.tree, "missing verify_surface_projection call")
    for node in calls:
        if check_constructor and source.calls(node, "EvaluatedOriginReceipt"):
            yield source.issue(SINGLE_RECEIPT, node, "EvaluatedOriginReceipt construction outside hub/evaluator.py")
        if source.path.startswith(SURFACE_DIRS) and source.calls(node, "replace", "dataclasses") and (
            any(keyword.arg in SEALS for keyword in node.keywords) or (
                node.args and source.evidence(
                    node.args[0], source.owners[node], lambda expr: source.annotation_has(expr, RECEIPTS),
                )
            )
        ):
            yield source.issue(SINGLE_RECEIPT, node, "replacement of receipt evidence or a sealed digest")
        if source.calls(node, "_report") and source.path.startswith(SIM + "modeling/"):
            yield source.issue(SINGLE_RECEIPT, node, "parallel pricing through _report")


def ancestors(source: Source, node: ast.AST):
    while node in source.parents:
        node = source.parents[node]
        yield node


def check_source(path: str, tree: ast.Module):
    source = Source(path, tree)
    yield from ambient_case(source)
    yield from purity(source)
    yield from single_receipt(source)
    if path.startswith(SIM):
        for node in source.call_nodes:
            if source.calls(node, "field", "dataclasses") and any(
                item.arg == "compare" and not (isinstance(item.value, ast.Constant) and item.value.value is True)
                for item in node.keywords
            ):
                yield source.issue(TOTAL_CMP, node, "dataclass comparison excludes a field")


def audit(root: Path) -> list[Violation]:
    paths = sorted(path for directory in (SIM, MCP) for path in (root / directory).rglob("*.py"))
    found = [
        violation for path in paths
        for violation in check_source(path.relative_to(root).as_posix(), ast.parse(path.read_bytes(), filename=str(path)))
    ]
    found.extend(
        Violation(PURITY, edge.src, edge.line, f"obligation deriver imports {edge.dst} {edge.member}".rstrip())
        for edge in obligation_deriver_imports(root)
    )
    return sorted(set(found))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    violations = audit(args.root)
    counts = Counter(item.rule for item in violations)
    status = "FAIL" if violations else "PASS"
    results = {rule: counts[rule] for rule in RULES}
    details = [f"{item.rule} {item.path}:{item.line} {item.detail}" for item in violations]
    if args.json:
        print(json.dumps({"status": status, "gates": results, "violations": details}, indent=2))
    else:
        for detail in details:
            print(detail)
        for rule, count in results.items():
            print(f"{rule} {'FAIL' if count else 'PASS'} ({count} violations)")
        print(f"SIM_WAVE5R1_GATES_VERDICT={status}")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
