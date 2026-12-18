# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Audit the single-package import graph and production reachability without importing it."""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing
import os
import sys
import threading
import tomllib
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path
from typing import TypeGuard

PACKAGE = "mindie_agent"
REPO = Path(__file__).resolve().parents[2]
SHARED = {"contracts", "core"}
SERVICES = {"remote", "coord", "offload", "knowledge", "diagnostics", "debugger", "check"}
LOWER = SHARED | SERVICES
ENGINES = {"sim", "profiler", "feature_design", "kernel"}
ALLOWED = {
    "contracts": set(),
    "core": {"contracts", "core"},
    **{name: SHARED | {name} for name in ENGINES | SERVICES},
    "coord": SHARED | {"coord", "remote"},
    "offload": SHARED | {"offload", "coord", "remote"},
    "diagnostics": SHARED | {"diagnostics", "remote"},
    "debugger": SHARED | {"debugger", "remote"},
    "check": SHARED | {"check", "remote"},
    "integrations": LOWER | ENGINES | {"integrations"},
    "exp": LOWER | {"exp", "integrations"},
    "workflows": LOWER | {"workflows", "exp", "integrations"},
}
OUTER = {"cli", "mcp", "install", "__main__", "<package>"}
LEGACY_PACKAGES = {"mindie_sim", "mindie_profiler", "src"}
_ENTRY_ROOTS = {
    PACKAGE,
    f"{PACKAGE}.__main__",
    "mindie_agent.mcp.__main__",
    "mindie_agent.remote.rpc_worker",
    "mindie_agent.remote.subreaper_daemon",
    "mindie_agent.coord.host_queue_remote",
    "mindie_agent.profiler.cli.__main__",
}


@dataclass(frozen=True, slots=True)
class Reference:
    target: str
    line: int
    executable: bool = True
    lazy: bool = False
    relative: bool = False


def domain(name: str) -> str:
    return name.split(".")[1] if name != PACKAGE else "<package>"


def module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def production_paths(root: Path) -> list[Path]:
    return sorted((root / PACKAGE).rglob("*.py"))


def import_targets(
    node: ast.Import | ast.ImportFrom, package: str, modules: set[str]
) -> Iterator[str]:
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
        return
    base = node.module or ""
    if node.level:
        if node.level > len(package.split(".")):
            raise ValueError(f"relative import escapes {PACKAGE}")
        base = resolve_name("." * node.level + base, package)
    if base != PACKAGE:
        yield base
    for alias in node.names:
        target = f"{base}.{alias.name}"
        if target in modules or base == PACKAGE:
            yield target


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    return ""


def literal_string(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = literal_string(node.left), literal_string(node.right)
        return left + right if left and right else ""
    return ""


def is_timer_probe(node: ast.AST) -> TypeGuard[ast.Compare]:
    if not isinstance(node, ast.Compare):
        return False
    return any(
        literal_string(key) == "measure"
        and isinstance(op, (ast.In, ast.NotIn))
        and dotted(value).split(".")[-2:] == ["timer", "__dict__"]
        for key, op, value in zip(
            (node.left, *node.comparators[:-1]), node.ops, node.comparators, strict=True
        )
    )


def ancestors(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> Iterator[ast.AST]:
    while node in parents:
        node = parents[node]
        yield node


def type_only(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    while node in parents:
        parent = parents[node]
        if (
            isinstance(parent, ast.If)
            and node in parent.body
            and dotted(parent.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}
        ):
            return True
        node = parent
    return False


def loader_names(tree: ast.Module) -> set[str]:
    loaders = {
        "importlib.import_module",
        "importlib.util.find_spec",
        "__import__",
        "runpy.run_module",
    }
    packages = {"importlib", "runpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name in packages:
                    loaders.update(
                        name.replace(alias.name + ".", alias.asname + ".", 1)
                        for name in tuple(loaders)
                        if name.startswith(alias.name + ".")
                    )
        if isinstance(node, ast.ImportFrom) and node.module in {
            "importlib",
            "importlib.util",
            "runpy",
        }:
            loaders.update(
                alias.asname or alias.name
                for alias in node.names
                if f"{node.module}.{alias.name}" in loaders
            )
    return loaders


def route_target(value: str, package: str, modules: set[str]) -> str:
    if value.startswith(".") and len(value) - len(value.lstrip(".")) <= len(package.split(".")):
        value = resolve_name(value, package)
    target = value.partition(":")[0]
    if target in modules:
        return target
    if value.startswith(f"{PACKAGE}/") and value.endswith(".py"):
        path = Path(value)
        if ".." not in path.parts:
            return module_name(path, Path("."))
    return ""


def string_reference(
    node: ast.Constant, parent: ast.AST, package: str, path: Path, modules: set[str]
) -> str:
    value = node.value
    if not isinstance(value, str) or not value.startswith((PACKAGE, ".")):
        return ""
    is_route = isinstance(parent, (ast.Dict, ast.Tuple, ast.List)) and (
        ":" in value or path.name == "__init__.py" or value.endswith(".py")
    )
    is_module_arg = isinstance(parent, (ast.List, ast.Tuple)) and any(
        literal_string(item) == "-m" and parent.elts[index + 1] is node
        for index, item in enumerate(parent.elts[:-1])
    )
    is_registered_loader = isinstance(parent, ast.Call) and dotted(parent.func) in {
        "_import_workflow_callable",
        "Implementation",
    }
    if is_route or is_module_arg or is_registered_loader:
        return route_target(value, package, modules)
    return ""


def call_reference(
    node: ast.Call, name: str, package: str, loaders: set[str], str_consts: dict[str, str],
) -> tuple[str, bool]:
    function = dotted(node.func)
    arg0 = node.args[0]
    value = literal_string(arg0)
    is_driver_capsule = (
        name == "mindie_agent.sim.frontend.driver" and function == "_load_optional_capsule"
    )
    if not value and is_driver_capsule and isinstance(arg0, ast.Name):
        value = str_consts.get(arg0.id, "")
    if not value:
        return "", False
    if function in loaders or is_driver_capsule:
        return (resolve_name(value, package), True) if value.startswith(".") else (value, False)
    if name == "mindie_agent.mcp.server" and function == "_load_wf_mod":
        return f"mindie_agent.workflows.{value}", False
    return "", False


def _module_str_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = literal_string(stmt.value)
            if val:
                constants[stmt.targets[0].id] = val
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            val = literal_string(stmt.value)
            if val:
                constants[stmt.target.id] = val
    return constants


def references(tree: ast.Module, name: str, path: Path, modules: set[str]) -> Iterator[Reference]:
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    loaders = loader_names(tree)
    str_consts = _module_str_constants(tree)
    for node in ast.walk(tree):
        targets: Iterable[str]
        relative = False
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            targets = import_targets(node, package, modules)
            relative = isinstance(node, ast.ImportFrom) and node.level > 0
        elif isinstance(node, ast.Call) and node.args:
            target, relative = call_reference(node, name, package, loaders, str_consts)
            targets = (target,) if target else ()
        elif isinstance(node, ast.Constant):
            target = string_reference(node, parents[node], package, path, modules)
            targets = (target,) if target else ()
        else:
            continue
        for target in targets:
            yield Reference(
                target,
                node.lineno,
                not type_only(node, parents),
                any(
                    isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for parent in ancestors(node, parents)
                ),
                relative,
            )


def violation(source: str, reference: Reference, legacy: bool) -> str | None:
    name = reference.target
    layer = domain(source)
    top = name.partition(".")[0]
    if top in LEGACY_PACKAGES:
        return f"legacy package reference {name}"
    if top != PACKAGE:
        if layer == "contracts" and top not in sys.stdlib_module_names:
            return f"contracts may only import stdlib, found {name}"
        if layer == "kernel" and top not in sys.stdlib_module_names:
            # Target-side NPU harnesses in kernel/target_kit/ run on target workers
            # and lazily import torch/torch_npu strictly inside execution call sites.
            if (
                source.startswith(f"{PACKAGE}.kernel.target_kit.")
                and reference.lazy
                and top in {"torch", "torch_npu"}
            ):
                return None
            return f"kernel cannot import third-party dependencies, found {name}"
        if layer in LOWER | {"exp", "workflows", "integrations"} | OUTER and top in {
            "torch",
            "torch_npu",
        }:
            return f"control plane imports {name}"
        return None
    target = domain(name)
    if legacy and (
        layer == "bridges" or target == "bridges" and layer in OUTER | {"exp", "workflows"}
    ):
        return None
    # A relative import within contracts assembles the frozen records and codec.
    if layer == target == "contracts" and reference.relative:
        return None
    if target == "bridges" or layer == "bridges":
        return "legacy bridges are forbidden"
    if layer in ALLOWED and target not in ALLOWED[layer]:
        return f"forbidden layer edge {layer} -> {target} ({name})"
    if layer == "integrations" and target in ENGINES and not reference.lazy:
        return f"engine import must be inside an integration call site ({name})"
    return None


def module_chain(name: str, modules: set[str]) -> set[str]:
    parts = name.split(".")
    return {
        candidate
        for end in range(1, len(parts) + 1)
        if (candidate := ".".join(parts[:end])) in modules
    }


def entry_points(root: Path) -> set[str]:
    roots = _ENTRY_ROOTS.copy()
    for engine in ENGINES:
        roots.update({f"{PACKAGE}.{engine}.__main__", f"{PACKAGE}.{engine}.api"})
    config = root / "pyproject.toml"
    if config.is_file():
        project = tomllib.loads(config.read_text(encoding="utf-8"))["project"]
        roots.update(value.partition(":")[0] for value in project.get("scripts", {}).values())
        for group in project.get("entry-points", {}).values():
            roots.update(value.partition(":")[0] for value in group.values())
    return roots


def reachable(roots: set[str], edges: dict[str, set[str]]) -> set[str]:
    queue = deque(roots)
    seen: set[str] = set()
    while queue:
        name = queue.popleft()
        if name not in seen:
            seen.add(name)
            queue.extend(edges[name] - seen)
    return seen


def _fork_worker_count(item_count: int) -> int:
    if item_count < 64 or os.name != "posix" or threading.active_count() > 1:
        return 1
    if os.environ.get("MINDIE_CI_SERIAL") == "1":
        return 1
    if "fork" not in multiprocessing.get_all_start_methods():
        return 1
    return min(16, max(1, os.cpu_count() or 1))


_FORK_INSPECT_STATE: tuple[Path, set[str], bool] | None = None


def _inspect_module_chunk(
    items: list[tuple[str, Path]],
) -> list[tuple[str, list[str], set[str], dict[str, object]]]:
    assert _FORK_INSPECT_STATE is not None
    root, modules, allow_legacy_bridges = _FORK_INSPECT_STATE
    out: list[tuple[str, list[str], set[str], dict[str, object]]] = []
    for name, path in items:
        relative = path.relative_to(root).as_posix()
        item_findings: list[str] = []
        edge_set = module_chain(name, modules) - {name}
        if domain(name) not in ALLOWED.keys() | OUTER | {"bridges"}:
            item_findings.append(f"{relative}: undeclared production layer {domain(name)}")
        try:
            tree = ast.parse(path.read_bytes(), filename=relative)
            for node in ast.walk(tree):
                if is_timer_probe(node):
                    item_findings.append(f"{relative}:{node.lineno}: timer __dict__ measure probe")
            refs = set(references(tree, name, path, modules))
        except TimeoutError:
            raise
        except (OSError, SyntaxError, ValueError, ImportError) as exc:
            item_findings.append(f"{relative}: {exc}")
            refs = set()
        for ref in sorted(
            refs,
            key=lambda item: (item.line, item.target, item.executable, item.lazy, item.relative),
        ):
            error = violation(name, ref, allow_legacy_bridges)
            if error:
                item_findings.append(f"{relative}:{ref.line}: {error}")
            if ref.executable:
                edge_set.update(module_chain(ref.target, modules) - {name})
        out.append((
            name,
            item_findings,
            edge_set,
            {
                "path": relative,
                "imports": sorted({ref.target for ref in refs}),
                "runtime_edges": sorted(edge_set),
            },
        ))
    return out


def inspect(
    root: Path, *, allow_legacy_bridges: bool = False
) -> tuple[dict[str, object], list[str]]:
    global _FORK_INSPECT_STATE
    paths = {module_name(path, root): path for path in production_paths(root)}
    modules = set(paths)
    findings = [] if paths else [f"empty production scan under {PACKAGE}/"]
    if (root / "src").exists() or (root / "src").is_symlink():
        findings.append("legacy src/ tree exists")
    if (root / PACKAGE / "bridges").exists() and not allow_legacy_bridges:
        findings.append("legacy mindie_agent/bridges/ tree exists")
    edges: dict[str, set[str]] = {}
    index: dict[str, dict[str, object]] = {}
    items = list(paths.items())
    workers = _fork_worker_count(len(items))
    prev_state = _FORK_INSPECT_STATE
    _FORK_INSPECT_STATE = (root, modules, allow_legacy_bridges)
    try:
        if workers > 1:
            chunks = [items[idx::workers] for idx in range(workers)]
            chunks = [chunk for chunk in chunks if chunk]
            ctx = multiprocessing.get_context("fork")
            by_name: dict[str, tuple[list[str], set[str], dict[str, object]]] = {}
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as pool:
                for chunk_rows in pool.map(_inspect_module_chunk, chunks):
                    for name, item_findings, edge_set, entry in chunk_rows:
                        by_name[name] = (item_findings, edge_set, entry)
            for name, _ in items:
                item_findings, edge_set, entry = by_name[name]
                findings.extend(item_findings)
                edges[name] = edge_set
                index[name] = entry
        else:
            for name, item_findings, edge_set, entry in _inspect_module_chunk(items):
                findings.extend(item_findings)
                edges[name] = edge_set
                index[name] = entry
    finally:
        _FORK_INSPECT_STATE = prev_state
    roots = entry_points(root) & modules
    if paths and not roots:
        findings.append("no production entry roots found")
    unseen = modules - reachable(roots, edges)
    findings.extend(
        f"{index[name]['path']}: unreachable from production entry points"
        for name in sorted(unseen)
    )
    return {
        "scanned": len(paths),
        "roots": sorted(roots),
        "unreachable": sorted(unseen),
        "modules": index,
    }, findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument(
        "--allow-legacy-bridges", action="store_true", help="temporary W0 bridge allowance"
    )
    parser.add_argument(
        "--dump-map", action="store_true", help="write the JSON module index to stdout"
    )
    args = parser.parse_args(argv)
    index, findings = inspect(args.root.resolve(), allow_legacy_bridges=args.allow_legacy_bridges)
    if args.dump_map:
        print(json.dumps(index, indent=2, sort_keys=True))
    for finding in findings:
        print(finding, file=sys.stderr)
    result = "FAIL" if findings else "PASS"
    print(
        f"MONOREPO_ISOLATION_VERDICT={result} scanned={index['scanned']} findings={len(findings)}",
        file=sys.stderr if findings or args.dump_map else sys.stdout,
    )
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
