# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Enforce the Sim hub's import layers and acyclic module graph without importing Sim."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from unittest.mock import patch

SIM = "mindie_agent.sim"
SIM_PATH = Path("mindie_agent/sim")
REPO_ROOT = Path(__file__).resolve().parents[2]
LAYER_PATHS = (
    ("ir/", "schema/", "spec/"),
    (
        "catalog/", "backends/", "primitives/", "coverage/", "model_catalog.py",
        "hardware_derivation.py", "custom_hardware.py", "feature_mechanisms.py", "workload/",
    ),
    (
        "hub/__init__.py", "hub/hardware_env.py", "hub/abi_resolver.py", "hub/abi/",
        "hub/quant_resolver.py", "hub/feature_resolver.py", "resolve/",
    ),
    (
        "prediction/operators/", "prediction/runtime/", "prediction/engine_periodic/",
        "prediction/scheduling/", "prediction/cache_path/", "prediction/cache_execution/",
        "prediction/__init__.py",
        # Shared Engine submission primitives used by both hub and leaves.
        "prediction/engine.py", "prediction/ownership.py",
        "prediction/program/__init__.py", "prediction/program/pipeline.py", "prediction/program/stages.py",
    ),
    (
        "hub/spine.py", "hub/lowering/", "hub/graph_rewrite.py",
        "hub/evaluator.py", "hub/roofline.py", "hub/leaf_registry.py", "prediction/",
    ),
    ("modeling/", "sweep/", "solve.py", "frontend/"),
    (
        "export/", "explain/", "structure/", "structure_values/", "structure_contracts.py",
        "structure_implementations.py", "structure_subgraphs.py", "observations/",
        "onboarding/", "calibration/", "reconciliation/", "reporting.py", "cohort_accuracy.py",
    ),
    (
        "agent/", "cli/", "api.py", "__init__.py", "__main__.py", "study.py",
        "sku_comparison.py", "runtime_advisor.py", "dfx_trace.py", "subgraph_math.py",
        "structure/__init__.py",
    ),
)
PROJECTIONS = {
    f"{SIM}.{name}" for name in (
        "export", "explain", "structure", "structure_values", "structure_contracts",
        "structure_implementations", "structure_subgraphs", "reporting",
    )
}
SURFACES = {f"{SIM}.agent", f"{SIM}.cli", f"{SIM}.structure"}
FRONTEND_WALL_SOURCES = tuple(f"{SIM}.{name}" for name in (
    "ir", "schema", "catalog", "resolve", "hub", "prediction", "modeling", "observations",
))
FRONTEND_WALL_TARGETS = (f"{SIM}.frontend", f"{SIM}.prediction.frontend")
LOADER = f"{SIM}.primitives.loader"
SINGLETON_NAMES = {
    "default_abi_registry", "_table_band_p50", "resolve_gather_cold_bw", "resolve_dispatch_envelope",
}
RULE_NAMES = {
    "D1": "UPWARD_LAYER_VIOLATION",
    "D1_IR_SCHEMA_VIOLATION": "D1_IR_SCHEMA_VIOLATION",
    "D2": "LEAF_UPWARD_SINGLETON_VIOLATION",
    "D3": "REWRITE_OPT_ISOLATION_VIOLATION",
    "D4": "ORIGIN_PURITY_VIOLATION",
    "D5": "PROJECTION_READ_ONLY_VIOLATION",
    "D6": "LEAF_SINGLETON_CALL_VIOLATION",
    "D7": "NO_UNTYPED_LEAF_DICT_PROBING",
    "D8": "CALIBRATION_FIREWALL_VIOLATION",
    "D9": "SINGLE_ABI_BINDING_OWNER",
    "A1": "ABI_DATA_PURITY",
    "DAG-FE-WALL": "BACKEND_FRONTEND_IMPORT_FORBIDDEN",
    "SIM-PURITY-01": "OBLIGATION_DERIVER_FRONTEND_IMPORT",
}

PROFILER = "mindie_agent.profiler"
PROFILER_SIM_REFERENCE = re.compile(
    rb"\b(?:import_module|__import__)\b|\bmindie_agent\s*\.\s*sim\b|"
    rb"\bfrom\s+(?:mindie_agent\b|\.{2,})\s*import\b",
)
OFFLINE_PACKAGES = tuple(f"{SIM}.{name}" for name in (
    "calibration", "reconciliation", "observations", "onboarding",
))
LEGACY_ABI_NAMES = {"bind_native_call", "IMPLEMENTATIONS", "physical_recipe_registry", "RecipeBook"}
LEGACY_ABI_TOKENS = tuple(name.encode() for name in LEGACY_ABI_NAMES)
ABI_BINDING_ALLOWLIST: dict[str, dict[str, int]] = {}
ABI_TIMING_KEY = re.compile(
    r"latency|duration|elapsed|time_us|time_ms|cost_ms|bw_gbps|bandwidth|throughput|"
    r"tflops|tops|rate|slope|intercept|alpha|beta|fit|calibrat|p50|p95|p99|"
    r"multiplier|scale_factor|overhead_us|floor_ms", re.IGNORECASE,
)


ALL_LEAF_FAMILIES: frozenset[str] = frozenset({
    "attention", "causal_conv", "collectives", "diffusion", "grouped_moe",
    "hyper_connections", "kda", "linear_attention", "matrix", "mc2",
    "mla", "mla_prolog", "moe_routing", "moe_transport", "mx_quant_matrix",
    "paged_mla", "recurrent", "rotary", "sharedkv", "sparse_indexer", "triton", "vector",
})

# Monotonic Gate-Ratchet set: grows as each Phase 2 shard (L1a..L4c) lands.
# Never shrink; `--strict-leaf-purity` requires REFACTORED_LEAF_FAMILIES == ALL_LEAF_FAMILIES.
REFACTORED_LEAF_FAMILIES: frozenset[str] = ALL_LEAF_FAMILIES

_FORBIDDEN_LEAF_ATTRS = frozenset({"metadata", "kernel_params", "additional_config"})
_FORBIDDEN_LEAF_RECEIVERS = frozenset({"metadata", "meta", "additional_config", "kernel_params"})
_FORBIDDEN_LEAF_DICT_METHODS = frozenset({"get", "pop", "setdefault", "items", "keys", "values"})
_FORBIDDEN_REFLECT_CALLS = frozenset({"getattr", "hasattr", "builtins.getattr", "builtins.hasattr"})
_UNTYPED_DICT_HEADS = frozenset({
    "dict", "Mapping", "MutableMapping", "typing.Mapping", "collections.abc.Mapping",
    "typing.MutableMapping", "collections.abc.MutableMapping", "typing.Dict", "builtins.dict",
})
_UNTYPED_VAL_NAMES = frozenset({"Any", "typing.Any", "object"})
# AST contexts and operators are interned tokens with no names, children, or source positions.
_AST_TOKENS = frozenset(
    kind for base in (ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
    for kind in base.__subclasses__()
)
_AST_LEAVES = {ast.Constant, ast.Name, ast.alias}
_AST_IMPORTS = {ast.Import, ast.ImportFrom}



def layer_for(path: str) -> int | None:
    # The more specific L3 families override the L4 prediction/ prefix.
    matches = [
        (len(pattern), layer)
        for layer, patterns in enumerate(LAYER_PATHS)
        for pattern in patterns
        if path == pattern or (pattern.endswith("/") and path.startswith(pattern))
    ]
    return max(matches, default=(0, None))[1]


def within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def qualified(name: str, package: str) -> str:
    if name.startswith("."):
        return resolve_name(name, package)
    return name


def dotted(node: ast.AST) -> str:
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=base, attr=member):
            return f"{dotted(base)}.{member}"
        case _:
            return ""


def literal(node: ast.AST | None) -> str:
    match node:
        case ast.Constant(value=str() as value):
            return value
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            prefix, suffix = literal(left), literal(right)
            return prefix + suffix if prefix and suffix else ""
        case _:
            return ""


@dataclass(frozen=True, slots=True, order=True)
class Edge:
    src: str
    line: int
    dst: str
    kind: str
    type_checking: bool = False
    member: str = ""


def import_base(node: ast.ImportFrom, package: str) -> str:
    return qualified("." * node.level + (node.module or ""), package)


def import_names(nodes: list[ast.AST], package: str) -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for node in nodes:
        match node:
            case ast.Import():
                for alias in node.names:
                    head = alias.name.split(".", 1)[0]
                    names.setdefault(alias.asname or head, set()).add(alias.name if alias.asname else head)
            case ast.ImportFrom():
                base = import_base(node, package)
                for alias in node.names:
                    names.setdefault(alias.asname or alias.name, set()).add(f"{base}.{alias.name}")
    return names


def resolve_alias(name: str, aliases: dict[str, set[str]]) -> set[str]:
    head, separator, tail = name.partition(".")
    bases = aliases.get(head)
    if bases is None:
        return {name}
    return {f"{base}.{tail}" for base in bases} if separator else bases


def contexts(
    node: ast.AST, parents: dict[ast.AST, ast.AST], aliases: dict[str, set[str]]
) -> tuple[bool, bool]:
    lazy = type_checking = False
    while node in parents:
        parent = parents[node]
        lazy |= isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if isinstance(parent, ast.If) and node in parent.body:
            name = dotted(parent.test)
            type_checking |= name == "TYPE_CHECKING" or "typing.TYPE_CHECKING" in resolve_alias(name, aliases)
        node = parent
    return lazy, type_checking


def import_targets(
    node: ast.Import | ast.ImportFrom, package: str, modules: set[str]
) -> list[tuple[str, str]]:
    if isinstance(node, ast.Import):
        return [(alias.name, "") for alias in node.names]
    base = import_base(node, package)
    return [
        (target, "") if (target := f"{base}.{alias.name}") in modules else (base, alias.name)
        for alias in node.names
    ]


def dynamic_target(node: ast.Call, package: str, module: str) -> str:
    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    name = literal(node.args[0] if node.args else keywords.get("name"))
    if not name.startswith("."):
        return name
    base = node.args[1] if len(node.args) > 1 else keywords.get("package")
    if isinstance(base, ast.Name):
        return qualified(name, module if base.id == "__name__" else package) if base.id in {
            "__name__", "__package__",
        } else ""
    return qualified(name, value) if (value := literal(base)) else ""


def table_target(
    node: ast.Constant, parent: ast.AST, package: str, modules: set[str], allow_relative: bool,
) -> str:
    name = literal(node).partition(":")[0]
    if not (within(name, SIM) or (allow_relative and name.startswith("."))) or not isinstance(
        parent, (ast.Dict, ast.List, ast.Tuple, ast.Set, ast.Call)
    ):
        return ""
    if len(name) - len(name.lstrip(".")) > len(package.split(".")):
        return ""
    target = qualified(name, package)
    return target if target in modules else ""


def _leaf_family_of(module: str) -> str | None:
    prefix = f"{SIM}.prediction.operators."
    if not module.startswith(prefix):
        return None
    family = module[len(prefix):].split(".", 1)[0]
    return family if family in ALL_LEAF_FAMILIES else None


def _is_untyped_dict_annotation(node: ast.AST | None, aliases: dict[str, set[str]]) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    base_names = resolve_alias(dotted(node.value), aliases)
    if not (base_names & _UNTYPED_DICT_HEADS):
        return False
    if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
        k_name = dotted(node.slice.elts[0])
        v_names = resolve_alias(dotted(node.slice.elts[1]), aliases)
        return k_name == "str" and bool(v_names & _UNTYPED_VAL_NAMES)
    return False


def last_identifier(node: ast.AST) -> str:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ""


def extract_d7_violations(
    nodes: list[ast.AST], module: str, aliases: dict[str, set[str]]
) -> set[Edge]:
    """Detect untyped dict and reflection probes in refactored L3 leaves."""
    if _leaf_family_of(module) is None:
        return set()
    reflections = {name for name, targets in aliases.items() if targets & _FORBIDDEN_REFLECT_CALLS}
    reflections.update({"getattr", "hasattr"})
    hits: set[Edge] = set()
    for node in nodes:
        match node:
            case ast.Attribute(attr=attr) if attr in _FORBIDDEN_LEAF_ATTRS:
                hits.add(Edge(module, node.lineno, f"attr:{attr}", "d7_untyped_probe"))
            case ast.Subscript(value=recv) if (tail := last_identifier(recv)) in _FORBIDDEN_LEAF_RECEIVERS:
                hits.add(Edge(module, node.lineno, f"subscript:{tail}", "d7_untyped_probe"))
            case ast.Call(func=ast.Attribute(value=recv, attr=attr)) if attr in _FORBIDDEN_LEAF_DICT_METHODS:
                if (tail := last_identifier(recv)) in _FORBIDDEN_LEAF_RECEIVERS:
                    hits.add(Edge(module, node.lineno, f"{attr}:{tail}", "d7_untyped_probe"))
            case ast.Call(func=func) if last_identifier(func) in reflections:
                names = resolve_alias(dotted(func), aliases) & _FORBIDDEN_REFLECT_CALLS
                hits.update(Edge(module, node.lineno, f"reflect:{name}", "d7_untyped_probe") for name in names)
            case ast.arg(annotation=ann) | ast.AnnAssign(annotation=ann) if _is_untyped_dict_annotation(ann, aliases):
                hits.add(Edge(module, node.lineno, "annotation:dict_str_any", "d7_untyped_probe"))
            case ast.FunctionDef(returns=ann) | ast.AsyncFunctionDef(returns=ann) if _is_untyped_dict_annotation(
                ann, aliases
            ):
                hits.add(Edge(module, node.lineno, "return:dict_str_any", "d7_untyped_probe"))
    return hits


def extract(
    tree: ast.Module, module: str, path: Path, modules: set[str],
    *, d7_probes: set[Edge] | None = None, abi_uses: set[Edge] | None = None,
) -> tuple[set[Edge], set[Edge]]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    nodes: list[ast.AST] = [tree]
    parents: dict[ast.AST, ast.AST] = {}
    imports = []
    ast_type = ast.AST
    list_type = list
    leaves = _AST_LEAVES
    tokens = _AST_TOKENS
    imp_types = _AST_IMPORTS
    for parent in nodes:
        if type(parent) in leaves:
            continue
        for field_name in parent._fields:
            field_val = getattr(parent, field_name, None)
            if type(field_val) is list_type:
                for child in field_val:
                    if isinstance(child, ast_type):
                        kind = type(child)
                        if kind not in tokens:
                            nodes.append(child)
                            parents[child] = parent
                            if kind in imp_types:
                                imports.append(child)
            elif isinstance(field_val, ast_type):
                kind = type(field_val)
                if kind not in tokens:
                    nodes.append(field_val)
                    parents[field_val] = parent
                    if kind in imp_types:
                        imports.append(field_val)
    aliases = import_names(imports, package)
    allow_relative_table = path.name in {"__init__.py", "implementation_registry.py"}
    scan_singletons = within(module, f"{SIM}.prediction.operators")
    importers = {"__import__", "importlib.import_module"}
    importer_names = {name for name, targets in aliases.items() if targets & importers}
    importer_names.update({"__import__", "import_module"})
    edges: set[Edge] = set()
    singletons: set[Edge] = set()
    phase_inventory = {
        item for stmt in tree.body
        if module == f"{SIM}.schema.export_format" and isinstance(stmt, ast.AnnAssign)
        and dotted(stmt.target) == "PHASE_WIDE_MODULES" and isinstance(stmt.value, ast.Tuple)
        for item in stmt.value.elts if isinstance(item, ast.Constant)
    }
    for node in nodes:
        match node:
            case ast.Import() | ast.ImportFrom():
                lazy, checking = contexts(node, parents, aliases)
                edge_kind = "lazy_import" if lazy else "import"
                edges.update(
                    Edge(module, node.lineno, target, edge_kind, checking, member)
                    for target, member in import_targets(node, package, modules)
                )
            case ast.Call(func=func) if scan_singletons or last_identifier(func) in importer_names:
                names = resolve_alias(dotted(func), aliases)
                if names & importers and (
                    target := dynamic_target(node, package, module)
                ):
                    checking = contexts(node, parents, aliases)[1]
                    edges.add(Edge(module, node.lineno, target, "import_module", checking))
                if scan_singletons:
                    singletons.update(
                        Edge(module, node.lineno, name, "singleton_call")
                        for name in names
                        if name.split(".")[-1] in SINGLETON_NAMES or name.startswith(LOADER + ".")
                    )
            case ast.Constant(value=str() as value) if value.startswith(SIM) or (
                allow_relative_table and value.startswith(".")
            ):
                if node in phase_inventory:
                    continue
                if target := table_target(node, parents[node], package, modules, allow_relative_table):
                    checking = contexts(node, parents, aliases)[1]
                    edges.add(Edge(module, node.lineno, target, "module_table", checking))
    if d7_probes is not None:
        d7_probes.update(extract_d7_violations(nodes, module, aliases))
    if abi_uses is not None:
        abi_uses.update(legacy_abi_uses(nodes, edges, aliases, module))
    return edges, singletons


def legacy_abi_uses(
    nodes: list[ast.AST], edges: set[Edge], aliases: dict[str, set[str]], module: str,
) -> set[Edge]:
    uses = {
        Edge(module, edge.line, name, "abi_binding")
        for edge in edges if within(edge.dst, SIM)
        for name in LEGACY_ABI_NAMES.intersection((*edge.dst.split("."), edge.member))
    }
    aliased = {name: {target.rsplit(".", 1)[-1] for target in targets} & LEGACY_ABI_NAMES
               for name, targets in aliases.items()}
    for node in nodes:
        match node:
            case ast.Name(id=name):
                names = aliased.get(name, ())
                if name in LEGACY_ABI_NAMES:
                    uses.add(Edge(module, node.lineno, name, "abi_binding"))
                uses.update(Edge(module, node.lineno, name, "abi_binding") for name in names)
                continue
            case ast.Attribute(attr=name):
                names = {name}
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                names = {name}
            case _:
                continue
        uses.update(Edge(module, node.lineno, name, "abi_binding") for name in names & LEGACY_ABI_NAMES)
    return uses


def abi_binding_findings(uses: set[Edge], strict: bool) -> list[dict[str, str | int | bool]]:
    seen: Counter[tuple[str, str]] = Counter()
    violations = []
    for edge in sorted(uses):
        key = (edge.src.removeprefix(f"{SIM}."), edge.dst)
        seen[key] += 1
        if strict or seen[key] > ABI_BINDING_ALLOWLIST.get(key[0], {}).get(key[1], 0):
            violations.append(finding(edge, "D9"))
    return violations


def profiler_edges(root: Path, modules: set[str], errors: list[str]) -> set[Edge]:
    edges: set[Edge] = set()
    for path in sorted((root / "mindie_agent/profiler").rglob("*.py")):
        try:
            source = path.read_bytes()
            if not (b"sim" in source or b"import_module" in source or b"__import__" in source):
                continue
            if not PROFILER_SIM_REFERENCE.search(source):
                continue
            tree = ast.parse(source, filename=str(path))
            imports, _ = extract(tree, module_name(path, root), path, modules)
        except (SyntaxError, ImportError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
            continue
        edges.update(edge for edge in imports if within(edge.dst, SIM) or edge.dst == "mindie_agent")
    return edges


def json_keys(data: object) -> Iterator[tuple[str, str]]:
    """Yield nested JSON keys and their locations, including objects inside arrays."""
    pending = [("", data)]
    while pending:
        parent, value = pending.pop()
        match value:
            case dict():
                for key, child in value.items():
                    location = f"{parent}.{key}" if parent else key
                    yield key, location
                    pending.append((location, child))
            case list():
                pending.extend((f"{parent}[{idx}]", child) for idx, child in enumerate(value))


def abi_payload_sha256(payload: dict) -> str:
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    body["entries"] = sorted(body["entries"], key=lambda entry: entry["entry_id"])
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sealed_abi_catalogs(schema: dict) -> Iterator[tuple[str, str, str, str]]:
    indexes = (schema, schema["legacy_catalog"]) if "legacy_catalog" in schema else (schema,)
    for index in indexes:
        version = index["schema"]
        if version not in {"mindie-sim.abi-catalog/1", "mindie-sim.abi-catalog/2"}:
            raise ValueError(f"unsupported schema {version}")
        arches = set(index["soc_archs"])
        seals = index["sealed_sha256"]
        if arches != set(seals) or not arches:
            raise ValueError("architecture and seal coverage mismatch")
        for arch in sorted(arches):
            name = index.get("arch_files", {}).get(arch) or index["arch_manifest_pattern"].format(arch=arch.lower())
            yield name, version, arch, seals[arch]


def abi_catalog_errors(catalogs: dict[str, dict]) -> Iterator[tuple[str, str]]:
    expected = {name: (version, arch, seal) for name, version, arch, seal in sealed_abi_catalogs(
        catalogs["abi_schema_manifest.json"]
    )}
    for name in sorted(set(catalogs) - expected.keys() - {"abi_schema_manifest.json"}):
        if "entries" in catalogs[name]:
            yield name, "unindexed catalog"
    for name, (version, arch, seal) in sorted(expected.items()):
        if name not in catalogs:
            yield name, "missing sealed catalog"
            continue
        payload = catalogs[name]
        if (payload["schema_version"], payload["device_arch"]) != (version, arch):
            yield name, "schema or architecture mismatch"
        if abi_payload_sha256(payload) != payload["payload_sha256"] or payload["payload_sha256"] != seal:
            yield name, "payload SHA-256 seal mismatch"


def abi_symbol_errors(
    directory: Path,
    resolve: Callable[[str, str, frozenset[str]], frozenset[str]],
    in_window: Callable[[str, str, str | None], bool],
) -> Iterator[tuple[str, str]]:
    """Compare sealed shipping symbols to runtime snapshots for every indexed arch and release."""
    manifest = json.loads((directory / "abi_schema_manifest.json").read_bytes())
    for name, schema, arch, _ in sealed_abi_catalogs(manifest):
        catalog = json.loads((directory / name).read_bytes())
        shipping = [row for row in catalog["entries"]
                    if row["available_on_device"] and row["vllm_ascend_track"] == "merged"]
        if schema.endswith("/1"):
            expected = {row["symbol_or_kernel"] for row in shipping}
            yield from symbol_difference(name, "legacy", expected, resolve(arch, "", frozenset()))
        else:
            yield from matrix_symbol_errors(name, arch, shipping, manifest["cann_timeline"], resolve, in_window)


def matrix_symbol_errors(
    name: str, arch: str, shipping: list[dict], timeline: dict[str, int],
    resolve: Callable[[str, str, frozenset[str]], frozenset[str]],
    in_window: Callable[[str, str, str | None], bool],
) -> Iterator[tuple[str, str]]:
    providers = frozenset(row["optional_provider_pkg"] for row in shipping if row["optional_provider_pkg"])
    for release in sorted(timeline, key=timeline.__getitem__):
        supported = [row for row in shipping if in_window(release, row["min_cann_version"], row["max_cann_version"])]
        for installed in (frozenset(), providers) if providers else (frozenset(),):
            expected = {row[key] for row in supported if row["optional_provider_pkg"] in installed | {None}
                        for key in ("abi_id", "symbol_or_kernel")}
            label = f"{release} providers={','.join(sorted(installed)) or 'none'}"
            yield from symbol_difference(name, label, expected, resolve(arch, release, installed))


def symbol_difference(
    name: str, release: str, expected: set[str], actual: frozenset[str],
) -> Iterator[tuple[str, str]]:
    if expected != actual:
        yield name, f"{release} symbol parity mismatch missing={sorted(expected - actual)} phantom={sorted(actual - expected)}"


def abi_data_findings(directory: Path) -> list[dict[str, str | int | bool]]:
    catalogs = {}
    errors = []
    for path in sorted(directory.rglob("*.json")):
        name = path.relative_to(directory).as_posix()
        try:
            catalogs[name] = data = json.loads(path.read_bytes())
        except (UnicodeError, ValueError) as error:
            errors.append((name, str(error)))
            continue
        errors.extend((name, location) for key, location in json_keys(data) if ABI_TIMING_KEY.search(key))
    try:
        errors.extend(abi_catalog_errors(catalogs))
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        errors.append(("abi_schema_manifest.json", f"invalid catalog or seal: {error}"))
    return [finding(Edge(f"{SIM_PATH}/_data/abi/{name}", 0, detail, "abi_data"), "A1") for name, detail in errors]


def tarjan(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Partition the graph into strongly connected components."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    active: set[str] = set()
    components: list[tuple[str, ...]] = []

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        active.add(node)
        for target in sorted(graph[node]):
            if target not in index:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in active:
                low[node] = min(low[node], index[target])
        if low[node] == index[node]:
            component: list[str] = []
            while not component or component[-1] != node:
                component.append(stack.pop())
                active.remove(component[-1])
            components.append(tuple(sorted(component)))

    for node in sorted(graph):
        if node not in index:
            visit(node)
    return sorted(components)


def forbidden_rules(edge: Edge, layers: dict[str, int]) -> list[str]:
    src, dst = layers.get(edge.src), layers.get(edge.dst)
    impure_ir = within(edge.src, f"{SIM}.ir") and not (
        within(edge.dst, f"{SIM}.ir")
        or within(edge.dst, "mindie_agent.contracts")
        or edge.dst.split(".")[0] in sys.stdlib_module_names
    )
    target = f"{edge.dst}.{edge.member}" if edge.member else edge.dst
    firewall = (
        within(edge.src, PROFILER) and within(target, SIM)
        or src in range(6) and any(within(target, package) for package in OFFLINE_PACKAGES)
    )
    firewall |= within(edge.src, f"{SIM}.schema") and within(target, PROFILER)
    rules = ["D8"] if firewall else []
    if any(within(edge.src, src_pkg) for src_pkg in FRONTEND_WALL_SOURCES) and any(
        within(target, dst_pkg) for dst_pkg in FRONTEND_WALL_TARGETS
    ):
        rules.append("DAG-FE-WALL")
    if within(edge.src, f"{SIM}.ir") and within(target, f"{SIM}.schema"):
        rules.append("D1_IR_SCHEMA_VIOLATION")
    elif impure_ir or (src is not None and dst is not None and src < dst):
        rules.append("D1")
    if src is not None and dst is not None:
        rules.extend(special_rules(edge, src, dst))
    return rules


def special_rules(edge: Edge, src: int, dst: int) -> list[str]:
    rules = []
    if src == 3 and dst != 0 and dst != 3:
        rules.append("D2")
    if (src, dst) == (4, 5) or (
        (src, dst) == (5, 4)
        and not within(edge.src, f"{SIM}.frontend")
        and not (edge.dst == f"{SIM}.hub.spine" and edge.member in {"CanonicalOriginSpine", "StepEvaluator"})
    ):
        rules.append("D3")
    if src in {0, 4} and any(within(edge.dst, package) for package in PROJECTIONS | SURFACES):
        rules.append("D4")
    if dst in {3, 4, 5} and edge.src not in SURFACES and any(
        within(edge.src, package) for package in PROJECTIONS
    ):
        rules.append("D5")
    return rules


def finding(edge: Edge, rule: str) -> dict[str, str | int | bool]:
    return {
        "src": edge.src, "line": edge.line, "dst": edge.dst, "kind": edge.kind,
        "type_checking": edge.type_checking, "member": edge.member, "rule": rule,
        "reason": RULE_NAMES[rule],
    }


def module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def ancestor_packages(module: str, packages: set[str]) -> list[str]:
    parts = module.split(".")
    return [
        candidate for idx in range(3, len(parts))
        if (candidate := ".".join(parts[:idx])) in packages
    ]


def obligation_deriver_imports(root: Path) -> Iterator[Edge]:
    """Follow local imports reachable from the source-obligation owner."""
    owner = f"{SIM}.catalog.obligation_deriver"
    banned = tuple(f"{SIM}.{part}" for part in (
        "prediction", "hub", "modeling", "frontend", "explain", "agent", "export", "cli",
    ))
    modules = {module_name(path, root): path for path in (root / "mindie_agent").rglob("*.py")}
    if owner not in modules:
        return
    packages = {name for name, path in modules.items() if path.name == "__init__.py"}
    pending = [owner, *ancestor_packages(owner, packages)]
    visited = set(pending)
    while pending:
        source = pending.pop()
        path = modules[source]
        edges, _ = extract(ast.parse(path.read_bytes(), filename=str(path)), source, path, set(modules.keys()))
        for edge in sorted(edges):
            target = f"{edge.dst}.{edge.member}" if edge.member else edge.dst
            if any(within(target, package) for package in banned):
                yield edge
                continue
            for dependency in (edge.dst, *ancestor_packages(edge.dst, packages)):
                if dependency in modules and dependency not in visited:
                    visited.add(dependency)
                    pending.append(dependency)


def audit(root: Path, phase: Literal["hub", "all"], strict_leaf_purity: bool = False) -> dict:
    paths = sorted((root / SIM_PATH).rglob("*.py"))
    modules = {module_name(path, root): path for path in paths}
    module_names = set(modules)
    packages = {name for name, path in modules.items() if path.name == "__init__.py" and name != SIM}
    layers = {}
    unclassified = []
    errors = [] if paths else [f"No Python modules under {SIM_PATH}"]
    edges: set[Edge] = set()
    singletons: set[Edge] = set()
    probes: set[Edge] = set()
    abi_uses: set[Edge] = set()
    for module, path in modules.items():
        relative = path.relative_to(root / SIM_PATH).as_posix()
        layer = layer_for(relative)
        if layer is None:
            unclassified.append(f"{SIM_PATH}/{relative}")
        else:
            layers[module] = layer
        try:
            source = path.read_bytes()
            scan_abi = any(token in source for token in LEGACY_ABI_TOKENS) or b"import_module" in source
            imports, calls = extract(
                ast.parse(source, filename=str(path)), module, path, module_names,
                d7_probes=probes, abi_uses=abi_uses if scan_abi or b"__import__" in source else None,
            )
        except (SyntaxError, ImportError) as error:
            errors.append(f"{SIM_PATH}/{relative}: {error}")
            continue
        edges.update(imports)
        singletons.update(calls)

    implicit_pkg_edges = {
        Edge(edge.src, edge.line, pkg, "pkg_init", edge.type_checking)
        for edge in edges
        if edge.dst in module_names
        for pkg in ancestor_packages(edge.dst, packages)
        if not within(edge.src, pkg)
    }
    all_edges = edges | implicit_pkg_edges | profiler_edges(root, module_names, errors)

    graph: dict[str, set[str]] = {module: set() for module, layer in layers.items() if phase == "all" or layer != 3}
    forbidden: list[dict[str, str | int | bool]] = []
    deferred: list[dict[str, str | int | bool]] = []
    for edge in sorted(all_edges):
        if edge.src in graph and edge.dst in graph:
            graph[edge.src].add(edge.dst)
        for rule in forbidden_rules(edge, layers):
            src_layer = layers.get(edge.src)
            dst_layer = layers.get(edge.dst)
            if not strict_leaf_purity and src_layer == 3 and dst_layer in {1, 4} and rule in {"D1", "D2"}:
                deferred.append(finding(edge, rule))
            else:
                forbidden.append(finding(edge, rule))
    singleton_findings = [finding(edge, "D6") for edge in sorted(singletons)]
    d7_violations: list[dict[str, str | int | bool]] = []
    deferred_d7_probes: list[dict[str, str | int | bool]] = []
    for edge in sorted(probes):
        enforced = strict_leaf_purity or _leaf_family_of(edge.src) in REFACTORED_LEAF_FAMILIES
        (d7_violations if enforced else deferred_d7_probes).append(finding(edge, "D7"))
    remaining_leaf_families = sorted(ALL_LEAF_FAMILIES - REFACTORED_LEAF_FAMILIES)
    if not REFACTORED_LEAF_FAMILIES <= ALL_LEAF_FAMILIES:
        errors.append("REFACTORED_LEAF_FAMILIES contains unknown operator families")
    if strict_leaf_purity and remaining_leaf_families:
        errors.append("D7 ratchet incomplete: " + ", ".join(remaining_leaf_families))
    forbidden.extend(abi_binding_findings(abi_uses, strict_leaf_purity))
    try:
        forbidden.extend(finding(edge, "SIM-PURITY-01") for edge in obligation_deriver_imports(root))
    except (SyntaxError, ImportError) as error:
        errors.append(str(error))
    data = root / SIM_PATH / "_data"
    if data.is_dir():
        forbidden.extend(abi_data_findings(data / "abi"))
    components = tarjan(graph)
    cycles = [group for group in components if len(group) > 1 or group[0] in graph[group[0]]]
    hub_sccs = [group for group in cycles if all(layers[name] != 3 for name in group)]
    leaf_sccs = [group for group in cycles if any(layers[name] == 3 for name in group)]
    return {
        "status": "FAIL" if unclassified or errors or forbidden or cycles or d7_violations or (
            strict_leaf_purity and singleton_findings
        ) else "PASS",
        "phase": phase,
        "strict_leaf_purity": strict_leaf_purity,
        "scanned": len(paths),
        "layers": {module: f"L{layer}" for module, layer in sorted(layers.items())},
        "unclassified_files": unclassified,
        "scan_errors": errors,
        "max_scc_size": max(map(len, components), default=0),
        "hub_sccs": hub_sccs,
        "leaf_sccs": leaf_sccs,
        "forbidden_edges": forbidden,
        "deferred_leaf_edges": deferred,
        "d7_violations": d7_violations,
        "deferred_d7_probes": deferred_d7_probes,
        "singleton_violations": singleton_findings if strict_leaf_purity else [],
        "deferred_singleton_calls": [] if strict_leaf_purity else singleton_findings,
    }


def self_test() -> None:
    fixtures = {
        "__init__.py": '_LAZY = {"wire": (".export.wire", "encode")}\n',
        "ir/receipt.py": (
            'import importlib as il\nfrom typing import TYPE_CHECKING\n'
            'if TYPE_CHECKING:\n    from ..resolve import policy\n'
            'il.import_module("mindie_agent.sim.export.wire")\n'
        ),
        "ir/clean.py": "from dataclasses import dataclass\n",
        "catalog/data.py": "VALUE = 1\n",
        "resolve/policy.py": "VALUE = 1\n",
        "hub/__init__.py": "from mindie_agent.sim.hub.spine import run\n",
        "hub/hardware_env.py": "VALUE = 1\n",
        "hub/spine.py": 'from mindie_agent.sim.prediction import implementation_registry\n'
        'def run():\n    from ..export import wire\n',
        "resolve/registry.py": (
            'HANDLERS = {"x": "mindie_agent.sim.hub.spine"}\n'
            'def load():\n    return __import__("mindie_agent.sim.export.wire")\n'
        ),
        "frontend/builder.py": "from mindie_agent.sim.hub import spine\n",
        "prediction/bad_fe_import.py": (
            "from mindie_agent.sim.frontend import builder\n"
            "from mindie_agent.sim.prediction.frontend import legacy_ports\n"
        ),
        "prediction/implementation_registry.py": 'REGISTRY = {"m": "mindie_agent.sim.ir.clean"}\n',
        "primitives/loader.py": "def lookup(): ...\n",
        "export/wire.py": "from mindie_agent.sim.hub.spine import run\n",
        "modeling/solver.py": "from mindie_agent.sim.hub.spine import run\n",
        "modeling/allowed.py": "from mindie_agent.sim.hub.spine import CanonicalOriginSpine\n",
        "prediction/operators/leaf.py": (
            "from typing import TYPE_CHECKING as CHECK\n"
            "from mindie_agent.sim.primitives import loader as tables\n"
            "from . import peer\n"
            "if CHECK:\n    from mindie_agent.sim.resolve import policy\n"
            "def run():\n    from mindie_agent.sim.catalog import data\n"
            "    from mindie_agent.sim.hub import spine\n"
            "    default_abi_registry()\n    tables.lookup()\n"
        ),
        "prediction/operators/peer.py": "from . import leaf\n",
        "prediction/operators/matrix/dirty.py": (
            "from typing import Any as Payload, Mapping as Map\n"
            "from builtins import getattr as read_attr\nimport builtins as b\n"
            "def build(op, payload: dict[str, Payload]) -> dict[str, Payload]:\n"
            "    op.metadata; metadata['k']; meta.get('k'); meta.pop('k', None); metadata.items(); op.kernel_params\n"
            "    additional_config.get('k'); getattr(op, 'x'); hasattr(op, 'x')\n"
            "    read_attr(op, 'x'); b.hasattr(op, 'x')\n"
            "    out: Map[str, object] = {}\n"
            "    return out\n"
        ),
        "prediction/operators/vector/clean.py": (
            "def build(op, hw):\n"
            "    match op.spec:\n"
            "        case spec: return hw.primitive_band('P01_datacopy', spec.metric)\n"
        ),
        "unclassified.py": "",
    }
    with TemporaryDirectory(prefix="sim-hub-dag-") as directory:
        root = Path(directory)
        for name, source in fixtures.items():
            path = root / SIM_PATH / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        with patch(f"{__name__}.REFACTORED_LEAF_FAMILIES", frozenset({"rotary"})):
            hub = audit(root, "hub")
        all_layers = audit(root, "all", strict_leaf_purity=True)
        assert hub["status"] == "FAIL" and all_layers["status"] == "FAIL"
        assert hub["hub_sccs"] == [(f"{SIM}.export.wire", f"{SIM}.hub", f"{SIM}.hub.spine")]
        assert hub["max_scc_size"] == 3 and not hub["leaf_sccs"]
        assert all_layers["leaf_sccs"] == [tuple(f"{SIM}.prediction.operators.{n}" for n in ("leaf", "peer"))]
        assert all_layers["unclassified_files"] == [f"{SIM_PATH}/unclassified.py"]
        assert not hub["singleton_violations"] and len(all_layers["singleton_violations"]) == 2
        assert {item["dst"] for item in all_layers["singleton_violations"]} == {
            "default_abi_registry", f"{LOADER}.lookup",
        }
        hub_forbidden = {(item["src"], item["dst"], item["kind"], item["rule"]) for item in hub["forbidden_edges"]}
        assert {
            (f"{SIM}.hub", f"{SIM}.hub.spine", "import", "D1"),
            (f"{SIM}.resolve.registry", f"{SIM}.hub.spine", "module_table", "D1"),
            (f"{SIM}.resolve.registry", f"{SIM}.export.wire", "import_module", "D1"),
            (f"{SIM}.prediction.bad_fe_import", f"{SIM}.frontend.builder", "import", "DAG-FE-WALL"),
            (f"{SIM}.prediction.bad_fe_import", f"{SIM}.prediction.frontend", "import", "DAG-FE-WALL"),
        } <= hub_forbidden
        assert not any(
            item["src"] == f"{SIM}.frontend.builder" for item in all_layers["forbidden_edges"]
        )
        assert not any(
            item["src"] == f"{SIM}.prediction.operators.leaf" and item["dst"] == f"{SIM}.hub.spine"
            for item in hub["forbidden_edges"]
        )
        forbidden = {
            (item["dst"], item["kind"], item["type_checking"], item["rule"])
            for item in all_layers["forbidden_edges"]
        }
        assert {
            (f"{SIM}.catalog.data", "lazy_import", False, "D2"),
            (f"{SIM}.resolve.policy", "import", True, "D2"),
            (f"{SIM}.resolve.policy", "import", True, "D1"),
            (f"{SIM}.hub.spine", "lazy_import", False, "D2"),
            (f"{SIM}.hub.spine", "import", False, "D3"),
            (f"{SIM}.hub.spine", "import", False, "D5"),
            (f"{SIM}.export.wire", "import_module", False, "D4"),
            (f"{SIM}.export.wire", "lazy_import", False, "D4"),
            (f"{SIM}.frontend.builder", "import", False, "DAG-FE-WALL"),
            (f"{SIM}.prediction.frontend", "import", False, "DAG-FE-WALL"),
        } <= forbidden
        assert not any(item["src"] == f"{SIM}.modeling.allowed" for item in all_layers["forbidden_edges"])
        for name in ("__init__.py", "prediction/implementation_registry.py"):
            package = SIM if name == "__init__.py" else f"{SIM}.prediction.implementation_registry"
            edges, _ = extract(ast.parse(fixtures[name]), package, Path(name), set(all_layers["layers"]))
            assert {edge.kind for edge in edges} == {"module_table"}
        expected = {
            "attr:metadata", "subscript:metadata", "get:meta", "pop:meta", "items:metadata",
            "attr:kernel_params", "get:additional_config", "reflect:getattr", "reflect:hasattr",
            "reflect:builtins.getattr", "reflect:builtins.hasattr",
            "annotation:dict_str_any", "return:dict_str_any",
        }
        assert not hub["d7_violations"] and not all_layers["deferred_d7_probes"]
        assert {f["dst"] for f in hub["deferred_d7_probes"]} == expected
        assert hub["deferred_d7_probes"] == all_layers["d7_violations"]
        assert len(all_layers["d7_violations"]) == 14
        assert {f["src"] for f in all_layers["d7_violations"]} == {
            f"{SIM}.prediction.operators.matrix.dirty",
        }
        with patch(f"{__name__}.REFACTORED_LEAF_FAMILIES", frozenset({"matrix"})):
            ratcheted = audit(root, "hub")
        assert ratcheted["d7_violations"] == all_layers["d7_violations"]
        assert not ratcheted["deferred_d7_probes"]
        for name in set(fixtures) - {"ir/clean.py", "prediction/operators/vector/clean.py"}:
            (root / SIM_PATH / name).unlink()
        assert audit(root, "all")["status"] == "PASS"
        with patch(f"{__name__}.REFACTORED_LEAF_FAMILIES", frozenset({"matrix"})):
            incomplete = audit(root, "all", strict_leaf_purity=True)
        assert incomplete["status"] == "FAIL" and not incomplete["d7_violations"]
        assert incomplete["scan_errors"][0].startswith("D7 ratchet incomplete:")
        assert audit(root, "all", strict_leaf_purity=True)["status"] == "PASS"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--phase", choices=("hub", "all"), default="hub")
    parser.add_argument("--strict-leaf-purity", action="store_true")
    parser.add_argument("--json-report", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("SIM_HUB_DAG_SELF_TEST=PASS")
        return 0
    report = audit(args.root.resolve(), args.phase, args.strict_leaf_purity)
    if args.json_report:
        args.json_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"SIM_HUB_DAG_VERDICT={report['status']} phase={args.phase} scanned={report['scanned']} "
        f"max_scc_size={report['max_scc_size']} "
        + " ".join(f"{key}={len(report[key])}" for key in (
            "unclassified_files", "scan_errors", "hub_sccs", "leaf_sccs", "forbidden_edges",
            "singleton_violations", "deferred_leaf_edges", "deferred_singleton_calls",
            "d7_violations", "deferred_d7_probes",
        ))
    )
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
