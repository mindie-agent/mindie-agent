# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the Sim V2 vendor boundary, single-spine cutover and AG021 consumers."""
from __future__ import annotations

import argparse
import ast
import multiprocessing
import os
import re
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path

if __package__:
    from .check_sim_hub_dag import dotted, dynamic_target, import_names, resolve_alias
    from .sim._arch_governance_runtime import _definition_nodes, _import_nodes, parse_cached_modules
else:
    from check_sim_hub_dag import dotted, dynamic_target, import_names, resolve_alias
    from sim._arch_governance_runtime import _definition_nodes, _import_nodes, parse_cached_modules

ROOT = Path(__file__).resolve().parents[2]
SIM = Path("mindie_agent/sim")
CONTRACTS = Path("mindie_agent/contracts")
ESSENCE = SIM / "ir/feature_plan.py"
STACKS = "mindie_agent.sim.stacks"
PHASES = ("b0_ir", "b1_core", "b2_spine", "b4_strict")
DYNAMIC_IMPORTS = {"importlib.import_module", "builtins.__import__", "__import__"}
RECONCILERS = {
    "mindie_agent.sim.export.reconcile",
    "mindie_agent.sim.observations.campaign_reconcile",
    "mindie_agent.sim.public.calibration_reconciliation",
}
VENDOR_SYMBOL = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"vllm[_-][a-z0-9_]+(?:-[a-z0-9_]+)*|validate_vllm_ascend_dcp_codomain|"
    r"additional_config|enable_dbo|finegrained_tp(?:_config)?|finegrainedtpconfig|"
    r"lmhead_tp_enable|full_decode_only|capturemodev5|deepep[\w]*|mooncake[\w]*|aclnn(?!_symbol\b)[\w]*"
    r")(?![A-Za-z0-9_])", re.IGNORECASE,
)
CANN_ENTRY_SYMBOL = re.compile(r"aclnn[A-Z][A-Za-z0-9_]*\Z")
# The SDK still exposes this exact CANN call entry point for existing callers.
CANN_COMPAT_EXPORT = "simulate_aclnn_call"
CANN_COMPAT_EXPORT_FILES = {SIM / "__init__.py"}
ABI_DECLARATION_FILES = {SIM / path for path in (
    "backends/abi_registry.py", "hub/abi_resolver.py", "hub/abi/descriptors.py",
    "export/matrix_projection.py", "prediction/call_builders.py",
    "prediction/results.py", "frontend/step_boundary.py",
)}
STACK_ADAPTER_DIRS = (SIM / "stacks", SIM / "resolve")
STACK_LAUNCH_INGRESS_FILES = frozenset({
    SIM / "spec/launch.py",
    SIM / "spec/launch_flags.py",
})
EVIDENCE_CATALOG = SIM / "catalog/implementation_evidence.py"
CUTOVER_SYMBOLS = frozenset({
    "eplb_variance_damping", "pending_kind_to_implement", "pipeline_microbatches",
    "_sim_case_report", "_materialized_workflow_hardware", "_legacy_replay", "stage2_framework",
    "q_proj_tp", "o_proj_tp", "dcp_linear_tp", "mlp_tp", "shared_expert_tp",
    "linear_proj_tp", "lm_head_tp", "kda_proj_tp",
})
PROVIDER_TABLES = {
    SIM / "schema/abi.py": {
        "AbiBackendKind", "RegionBackendTarget", "NON_CANN_ABI_BACKENDS", "CANN_PACKAGE_ABI_BACKENDS",
        "_ABI_WIRE_DECODE_KEYS", "_ABI_WIRE_ENCODE_KEYS",
        "_ABI_WIRE_DECODE_BACKENDS", "_ABI_WIRE_ENCODE_BACKENDS",
    },
    CONTRACTS / "abi_invocation.py": {"AbiEcosystem", "ABI_ECOSYSTEMS"},
    SIM / "ir/bindings.py": {"installed_providers", "launch_path"},
    SIM / "ir/pipeline_schedule.py": {"target_backend"},
    SIM / "schema/report.py": {"BACKEND_CANN", "STRUCTURE_BACKEND_MAP"},
    SIM / "spec/diagnostics.py": {"LEGACY_FIELD_REDIRECTS"},
    SIM / "spec/validation.py": {"GraphCaptureMode", "GRAPH_CAPTURE_MODES"},
    SIM / "spec/override_codec.py": {"GRAPH_MODE_ALIASES"},
}
# B0 scans the existing schemas while their owned, live ingress bindings progress
# through B1. These entries permit only the named spellings on their current paths.
ABI_PROVIDER_NAMES = {
    "vllm_ascend", "vllm-ascend", "vllm_ascend_csrc", "deepep",
    "deepep_dispatch", "deepep_combine", "deepep_dispatch_copy_epilogue", "deepep_combine_reduce_epilogue",
}
B0_INGRESS = {
    "ir/__init__.py": {"capturemodev5", "finegrainedtpconfig"},
    "ir/feature_plan.py": {
        "capturemodev5", "finegrainedtpconfig", "finegrained_tp", "full_decode_only",
        "deepep", "deepep_enabled", "deepep_ranks_per_node", "enable_dbo",
        "mooncake_v1", "mooncake_v2", "mooncake_push", "mooncake_hybrid", "mooncake_d2rh",
    },
    "ir/bindings.py": {"aclnn", "vllm_ascend_csrc"},
    "ir/leaf_specs.py": {"enable_dbo", "deepep_low_latency", "deepep_normal"},
    "schema/case.py": {
        "enable_dbo", "full_decode_only", "deepep", "deepep_high_throughput",
        "deepep_low_latency", "vllm_impl", "vllm_version",
    },
    "schema/parallel.py": {"vllm_ascend_sequence_parallel", "lmhead_tp_enable"},
    "schema/runtime_features.py": {"enable_dbo"},
    "schema/stack.py": {"full_decode_only"},
    "schema/step.py": {"vllm-ascend"},
    "schema/structure_contracts.py": {"vllm_ascend_gdn_fused_gating", "vllm_ascend_gdn_decode"},
    "schema/structure_native.py": {
        "aclnn_mixed_quant_sparse_flash_mla", "aclnnmixedquantsparseflashmla", "vllm_ascend_sharedkv_scfa",
    },
}
PHYSICS_PACKAGES = (
    "mindie_agent.sim.hub", "mindie_agent.sim.prediction",
    "mindie_agent.sim.workload", "mindie_agent.sim.modeling", "mindie_agent.sim.sweep",
)
HARDWARE_ESTIMATION = re.compile(
    r"(?:^|_)(?:time_ns|time_ms|latency|bandwidth|bw|bytes_per_s|flops_per_s|"
    r"tflops|peak_flops|peak_ops|service_rate)(?:_|$)",
    re.IGNORECASE,
)
PHYSICS_CALL = re.compile(
    r"(?:^|_)(?:bind|build|compile|derive|evaluate|lower|place|plan|replay|sample|schedule|submit)(?:_|$)"
)


@dataclass(frozen=True, slots=True, order=True)
class Finding:
    path: Path
    line: int
    rule: str
    message: str


def _within(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def _module(path: Path) -> str:
    return ".".join(path.with_suffix("").parts).removesuffix(".__init__")


def _package(path: Path) -> str:
    return _module(path if path.name == "__init__.py" else path.parent)


def _docstrings(nodes: Iterable[ast.AST]) -> set[ast.AST]:
    return {
        node.body[0].value
        for node in nodes
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }


def _abi_declaration_literals(value: ast.AST) -> Iterator[ast.Constant]:
    """Walk declarative ABI containers without descending into executable expressions."""
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        if CANN_ENTRY_SYMBOL.fullmatch(value.value):
            yield value
    elif isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        for item in value.elts:
            yield from _abi_declaration_literals(item)
    elif isinstance(value, ast.Dict):
        for item in (*value.keys, *value.values):
            if item is not None:
                yield from _abi_declaration_literals(item)
    elif isinstance(value, ast.Call) and dotted(value.func) in {"frozenset", "set", "tuple", "list"}:
        for arg in value.args:
            yield from _abi_declaration_literals(arg)
    elif isinstance(value, ast.Call) and dotted(value.func) == "_Abi":
        for item in (*value.args[1:2], *(kw.value for kw in value.keywords if kw.arg == "cann_entry")):
            yield from _abi_declaration_literals(item)


def _declaration_values(value: ast.AST) -> tuple[ast.AST, ...]:
    if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        return tuple(value.elts)
    if isinstance(value, ast.Dict):
        return tuple(value.values)
    return ()


def _source_evidence_literals(value: ast.AST, aliases: dict[str, set[str]]) -> Iterator[ast.Constant]:
    if not isinstance(value, ast.Call):
        for child in _declaration_values(value):
            yield from _source_evidence_literals(child, aliases)
        return
    names = {name.rsplit(".", 1)[-1] for name in resolve_alias(dotted(value.func), aliases)}
    if names & {"_expand_gemms", "_expand_recipes"}:
        for child in value.args:
            yield from _source_evidence_literals(child, aliases)
        return
    if "SourceEvidenceSpec" in names:
        position, field = 0, "reference"
    elif "_s" in names:
        position, field = 4, "source_ref"
    else:
        return
    candidates = (*value.args[position:position + 1], *(kw.value for kw in value.keywords if kw.arg == field))
    for candidate in candidates:
        if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str) and all(
            match[0].lower().startswith(("vllm", "aclnn")) for match in VENDOR_SYMBOL.finditer(candidate.value)
        ):
            yield candidate


def _metadata_literals(
    path: Path, nodes: Sequence[ast.AST], aliases: dict[str, set[str]],
) -> set[ast.AST]:
    literals = set()
    abi_declarations = path in ABI_DECLARATION_FILES or path.is_relative_to(SIM / "prediction/operators")
    if abi_declarations or path == EVIDENCE_CATALOG:
        module = next((node for node in nodes if isinstance(node, ast.Module)), None)
        for statement in module.body if module is not None else ():
            if isinstance(statement, ast.Assign):
                targets, value = statement.targets, statement.value
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                targets, value = (statement.target,), statement.value
            else:
                continue
            if not all(isinstance(target, ast.Name) and target.id.isupper() for target in targets):
                continue
            if abi_declarations:
                literals.update(_abi_declaration_literals(value))
            if path == EVIDENCE_CATALOG:
                literals.update(_source_evidence_literals(value, aliases))
    registry = path.is_relative_to(CONTRACTS / "abi_registry")
    for node in nodes:
        if isinstance(node, ast.Call):
            qualified_callees = resolve_alias(dotted(node.func), aliases)
            callees = {name.rsplit(".", 1)[-1] for name in qualified_callees}
            if callees & {"SourceRef", "DeclarationSource"}:
                literals.update(
                    value for value in (*node.args, *(kw.value for kw in node.keywords))
                    if isinstance(value, ast.Constant)
                )
            if "NativeCallDeclaration" in callees:
                for kw in node.keywords:
                    if kw.arg == "native_kinds":
                        literals.update(_abi_declaration_literals(kw.value))
            if registry and "AbiSignatureTemplate" in callees:
                for kw in node.keywords:
                    if kw.arg == "notes":
                        values = (kw.value,)
                    elif kw.arg == "aliases" and isinstance(kw.value, (ast.Tuple, ast.List)):
                        values = kw.value.elts
                    else:
                        continue
                    literals.update(
                        value for value in values if isinstance(value, ast.Constant) and isinstance(value.value, str)
                    )
            if registry and "_triton" in callees:
                literals.update(
                    value for value in (*node.args[4:5], *(kw.value for kw in node.keywords if kw.arg == "source"))
                    if isinstance(value, ast.Constant) and isinstance(value.value, str)
                )
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
            and any(dotted(target) in PROVIDER_TABLES.get(path, ()) for target in (
                node.targets if isinstance(node, ast.Assign) else (node.target,)
            ))
        ):
            literals.update(item for item in ast.walk(node.value) if isinstance(item, ast.Constant))
        if (
            isinstance(node, ast.AnnAssign)
            and dotted(node.target) in PROVIDER_TABLES.get(path, ())
        ):
            literals.update(item for item in ast.walk(node.annotation) if isinstance(item, ast.Constant))
    return literals


def _tokens(node: ast.AST) -> Iterator[str]:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name) | ast.arg(arg=name) | ast.keyword(arg=str() as name):
            yield name
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            yield name
        case ast.Constant(value=str() as value):
            yield value
        case ast.Import() | ast.ImportFrom():
            for alias in node.names:
                yield alias.name
                if alias.asname is not None:
                    yield alias.asname


def _module_boundary(path: Path, target: str) -> str:
    if not target:
        return ""
    if not path.is_relative_to(SIM / "stacks") and _within(target, STACKS):
        return f"core import of outer adapter {target}"
    if path.is_relative_to(SIM / "ir") and _within(target, "mindie_agent.sim.schema"):
        return f"IR import of wire schema {target}"
    if path.is_relative_to(CONTRACTS) and _within(target, "mindie_agent.sim"):
        return f"contracts import of simulator {target}"
    if path.is_relative_to(SIM / "schema") and _within(target, "mindie_agent.profiler"):
        return f"wire schema import of profiler {target}"
    return ""


def _imports(
    node: ast.AST, path: Path, aliases: dict[str, set[str]],
) -> Iterator[str]:
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        spec = "." * node.level + (node.module or "")
        base = resolve_name(spec, _package(path)) if node.level else spec
        yield base
        yield from (f"{base}.{alias.name}" for alias in node.names)
    elif isinstance(node, ast.Call) and resolve_alias(dotted(node.func), aliases) & DYNAMIC_IMPORTS:
        yield dynamic_target(node, _package(path), _module(path))


def _is_outer_adapter(path: Path) -> bool:
    return (
        any(path.is_relative_to(directory) for directory in STACK_ADAPTER_DIRS)
        or path in STACK_LAUNCH_INGRESS_FILES
    )


def module_findings(
    path: Path, tree: ast.Module, phase: str, ordered_cutover_files: frozenset[Path] = frozenset(),
) -> Iterator[Finding]:
    nodes = list(ast.walk(tree))
    aliases = import_names(nodes, _package(path))
    metadata = _metadata_literals(path, nodes, aliases) | _docstrings(nodes)
    core = not _is_outer_adapter(path)
    legacy = (
        B0_INGRESS.get(path.relative_to(SIM).as_posix(), ())
        if phase == "b0_ir" and path.is_relative_to(SIM) else ()
    )
    abi_registry = path.is_relative_to(CONTRACTS / "abi_registry")
    ordered = phase in {"b1_core", "b2_spine"} and path in ordered_cutover_files
    for node in nodes:
        for target in _imports(node, path, aliases):
            if reason := _module_boundary(path, target):
                yield Finding(path, node.lineno, "AG-DECOUPLE", reason)
            if phase == "b4_strict" and any(_within(target, retired) for retired in RECONCILERS):
                yield Finding(path, node.lineno, "AG-DECOUPLE", f"retired reconciler import {target}")
        if not core:
            if (
                isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mult, ast.FloorDiv))
                and any(HARDWARE_ESTIMATION.search(token) for child in ast.walk(node) for token in _tokens(child))
            ):
                yield Finding(path, node.lineno, "AG-DECOUPLE", "adapter computes hardware timing or bandwidth")
            continue
        if (
            not ordered and isinstance(node, ast.Subscript)
            and dotted(node.value).rsplit(".", 1)[-1] == "metadata"
            and isinstance(node.slice, ast.Constant) and node.slice.value == "graph_segment"
        ):
            yield Finding(path, node.lineno, "AG-DECOUPLE", 'metadata["graph_segment"] bypasses typed IR')
        if (
            phase == "b4_strict" and isinstance(node, ast.Attribute)
            and node.attr in {"create", "for_execution"}
            and any(
                value.rsplit(".", 1)[-1] == "EvaluationContext"
                for value in resolve_alias(dotted(node.value), aliases)
            )
        ):
            yield Finding(path, node.lineno, "AG-DECOUPLE", "legacy EvaluationContext factory")
        if node in metadata or ordered:
            continue
        for token in _tokens(node):
            if path in CANN_COMPAT_EXPORT_FILES and token == CANN_COMPAT_EXPORT:
                continue
            if path == CONTRACTS / "ir/types.py" and token.lower() == "vllm_ascend":
                continue
            if phase == "b4_strict" and token.lower() in CUTOVER_SYMBOLS:
                yield Finding(path, node.lineno, "AG-DECOUPLE", f"retired shim {token}")
            if isinstance(node, ast.Constant) and _within(token, STACKS):
                yield Finding(path, node.lineno, "AG-DECOUPLE", f"core reference to outer adapter {token}")
            for match in VENDOR_SYMBOL.finditer(token):
                name = match.group().lower()
                if name in legacy or (name.startswith("aclnn") and path.is_relative_to(CONTRACTS)):
                    continue
                # The canonical ABI registry records these upstream provider labels.
                if abi_registry and isinstance(node, ast.Constant) and name in ABI_PROVIDER_NAMES:
                    continue
                if path == CONTRACTS / "abi_registry/__init__.py" and name == "vllm_ascend_csrc_templates":
                    continue
                yield Finding(path, node.lineno, "AG-DECOUPLE", f"vendor symbol {match.group()}")


def _essence_reads(node: ast.AST, values: Mapping[str, frozenset[str]], roots: set[str]) -> frozenset[str]:
    fields = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute) and dotted(item.value) in roots:
            fields.add(item.attr)
        if isinstance(item, ast.Name):
            fields.update(values.get(item.id, ()))
    return frozenset(fields)


def _typed_essence_roots(node: ast.FunctionDef | ast.AsyncFunctionDef, aliases: dict[str, set[str]]) -> set[str]:
    return {
        arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        if arg.annotation is not None
        and any(
            name.rsplit(".", 1)[-1] == "EngineFeatureEssenceIR"
            for name in resolve_alias(dotted(arg.annotation), aliases)
        )
    }


GAP_CALLEES = frozenset({
    "mindie_agent.contracts.ir.capability.CapabilityGap",
    "mindie_agent.contracts.ir.capability.FrameworkCapabilityGap",
    "mindie_agent.contracts.ir.CapabilityGap",
    "mindie_agent.contracts.ir.FrameworkCapabilityGap",
})


def _is_init_false_field(expr: ast.expr | None, aliases: Mapping[str, set[str]]) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    callees = {name.rsplit(".", 1)[-1] for name in resolve_alias(dotted(expr.func), aliases)}
    return "field" in callees and any(
        kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False
        for kw in expr.keywords
    )


def _effect_fields(
    statements: Sequence[ast.stmt],
    values: dict[str, frozenset[str]],
    roots: set[str],
    aliases: dict[str, set[str]],
    physics: set[str],
    physics_methods: set[str],
    in_physics_pkg: bool = False,
    control: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Trace typed policy reads to a physics dispatch or a typed CapabilityGap."""
    consumed: set[str] = set()
    for statement in statements:
        if isinstance(statement, ast.If):
            if isinstance(statement.test, ast.Constant):
                branch = statement.body if statement.test.value else statement.orelse
                consumed.update(_effect_fields(branch, values, roots, aliases, physics, physics_methods, in_physics_pkg, control))
                continue
            predicate = control | _essence_reads(statement.test, values, roots)
            for branch in (statement.body, statement.orelse):
                consumed.update(
                    _effect_fields(branch, values.copy(), roots.copy(), aliases, physics, physics_methods, in_physics_pkg, predicate)
                )
            continue
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for item in ast.walk(statement):
            if not isinstance(item, ast.Call):
                continue
            callees = resolve_alias(dotted(item.func), aliases)
            is_physics_method = False
            if (
                isinstance(item.func, ast.Attribute)
                and item.func.attr in physics_methods
                and isinstance(item.func.value, (ast.Name, ast.Attribute, ast.Call))
            ):
                recv_name = dotted(item.func.value)
                recv_root = recv_name.split(".", 1)[0] if recv_name else ""
                recv_imported = bool(recv_root) and recv_root in aliases
                recv_targets = resolve_alias(recv_root, aliases) if recv_imported else set()
                in_phys_recv = any(
                    _within(target, package) for target in recv_targets for package in PHYSICS_PACKAGES
                )
                outside_recv = recv_imported and not in_phys_recv
                is_physics_method = (in_physics_pkg or in_phys_recv) and not outside_recv
            if (callees & physics) or (callees & GAP_CALLEES):
                consumed.update(control | _essence_reads(item, values, roots))
            elif is_physics_method:
                arg_reads = set()
                for arg_node in (*item.args, *(kw.value for kw in item.keywords)):
                    arg_reads.update(_essence_reads(arg_node, values, roots))
                if arg_reads:
                    consumed.update(control | arg_reads)
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            targets = statement.targets if isinstance(statement, ast.Assign) else (statement.target,)
            root_alias = dotted(statement.value) in roots
            reads = _essence_reads(statement.value, values, roots)
            for target in targets:
                name = dotted(target)
                if name:
                    if root_alias:
                        roots.add(name)
                    else:
                        roots.discard(name)
                    values[name] = reads
        if isinstance(statement, (ast.Return, ast.Raise)):
            break
    return frozenset(consumed)


def _extract_physics_defs(path: Path, tree: ast.Module) -> tuple[set[str], set[str]]:
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    mod = _module(path)
    if not any(_within(mod, package) for package in PHYSICS_PACKAGES):
        return set(), set()
    physics = {
        f"{mod}.{node.name}"
        for node in tree.body
        if isinstance(node, functions) and PHYSICS_CALL.search(node.name)
    }
    physics_methods = {
        method.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for method in node.body
        if isinstance(method, functions) and PHYSICS_CALL.search(method.name)
    }
    return physics, physics_methods


def _has_typed_essence_fn(path: Path, tree: ast.Module) -> bool:
    if path == ESSENCE:
        return True
    if not path.is_relative_to(SIM) or path.parts[:3] in {
        (*SIM.parts, "ir"), (*SIM.parts, "schema"),
    }:
        return False
    aliases = import_names(list(_import_nodes(tree)), _package(path))
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    return any(
        isinstance(fn, functions) and bool(_typed_essence_roots(fn, aliases))
        for fn in _definition_nodes(tree)
    )


def essence_consumers(
    modules: Mapping[Path, ast.Module],
    *,
    physics: set[str] | None = None,
    physics_methods: set[str] | None = None,
) -> dict[str, set[Path]]:
    """Index typed reads that reach a defined physics dispatch or typed gap."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    if physics is None or physics_methods is None:
        physics = set()
        physics_methods = set()
        for path, tree in modules.items():
            phys_p, meth_p = _extract_physics_defs(path, tree)
            physics.update(phys_p)
            physics_methods.update(meth_p)
    consumers: dict[str, set[Path]] = {}
    for path, tree in modules.items():
        if not path.is_relative_to(SIM) or path.parts[:3] in {
            (*SIM.parts, "ir"), (*SIM.parts, "schema"),
        }:
            continue
        aliases = import_names(list(_import_nodes(tree)), _package(path))
        for node in tree.body:
            if isinstance(node, functions):
                aliases.setdefault(node.name, set()).add(f"{_module(path)}.{node.name}")
        in_physics_pkg = any(_within(_module(path), package) for package in PHYSICS_PACKAGES)
        for fn in _definition_nodes(tree):
            if isinstance(fn, functions) and (roots := _typed_essence_roots(fn, aliases)):
                for name in _effect_fields(fn.body, {}, roots, aliases, physics, physics_methods, in_physics_pkg):
                    consumers.setdefault(name, set()).add(path)
    return consumers


def check_ag021(
    modules: Mapping[Path, ast.Module],
    *,
    physics: set[str] | None = None,
    physics_methods: set[str] | None = None,
) -> Iterator[Finding]:
    if ESSENCE not in modules:
        yield Finding(ESSENCE, 1, "AG021", "missing EngineFeatureEssenceIR definition")
        return
    classes = [
        node for node in modules[ESSENCE].body
        if isinstance(node, ast.ClassDef) and node.name == "EngineFeatureEssenceIR"
    ]
    if len(classes) != 1:
        yield Finding(ESSENCE, 1, "AG021", "expected one EngineFeatureEssenceIR declaration")
        return
    essence_aliases = import_names(list(ast.walk(modules[ESSENCE])), _package(ESSENCE))
    consumers = essence_consumers(modules, physics=physics, physics_methods=physics_methods)
    for field in classes[0].body:
        if (
            isinstance(field, ast.AnnAssign)
            and isinstance(field.target, ast.Name)
            and field.target.id != "schema_version"
            and not _is_init_false_field(field.value, essence_aliases)
            and field.target.id not in consumers
        ):
            yield Finding(
                ESSENCE, field.lineno, "AG021", f"{field.target.id} lacks a physics consumer or typed CapabilityGap",
            )


def audit_ag021(root: Path) -> tuple[Finding, ...]:
    """Check all current consumers, reusing the strict scan's content-keyed ASTs."""
    declaration = root / ESSENCE
    if not declaration.is_file():
        return (Finding(ESSENCE, 1, "AG021", "missing EngineFeatureEssenceIR definition"),)
    sources = [
        (path, path.read_text(encoding="utf-8"))
        for path in sorted((root / SIM).rglob("*.py"))
        if path == declaration or not path.is_relative_to(root / SIM / "ir")
    ]
    modules: dict[Path, ast.Module] = {}
    for (path, text), tree in zip(sources, parse_cached_modules(sources), strict=True):
        if tree is None:
            # The shared parser returns None for syntax errors. Preserve the
            # filename and the exact parser diagnostic of the standalone audit.
            tree = ast.parse(text, filename=str(path))
        modules[path.relative_to(root)] = tree
    return tuple(check_ag021(modules))


def _ordered_cutovers(_root: Path) -> frozenset[Path]:
    return frozenset()


def _fork_worker_count(item_count: int) -> int:
    if item_count < 64 or os.name != "posix" or threading.active_count() > 1:
        return 1
    if os.environ.get("MINDIE_CI_SERIAL") == "1":
        return 1
    if "fork" not in multiprocessing.get_all_start_methods():
        return 1
    return min(16, max(1, os.cpu_count() or 1))


def _audit_source_chunk(
    args: tuple[Path, list[Path], str, frozenset[Path]],
) -> tuple[list[Finding], set[str], set[str], list[Path]]:
    root, sources, phase, ordered = args
    chunk_findings: list[Finding] = []
    physics: set[str] = set()
    physics_methods: set[str] = set()
    essence_sources: list[Path] = []
    need_ag021 = phase == "b4_strict"
    for source in sources:
        path = source.relative_to(root)
        try:
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as error:
            chunk_findings.append(Finding(path, error.lineno or 1, "AG-DECOUPLE", str(error)))
            continue
        chunk_findings.extend(module_findings(path, tree, phase, ordered))
        if need_ag021:
            phys_p, meth_p = _extract_physics_defs(path, tree)
            physics.update(phys_p)
            physics_methods.update(meth_p)
            if _has_typed_essence_fn(path, tree):
                essence_sources.append(source)
    return chunk_findings, physics, physics_methods, essence_sources


def audit(root: Path, phase: str) -> tuple[Finding, ...]:
    if phase == "b0_ir":
        scan_roots = (CONTRACTS, SIM / "ir", SIM / "schema")
    else:
        scan_roots = (CONTRACTS, SIM, Path("mindie_agent/workflows"))
    ordered = _ordered_cutovers(root) if phase in {"b1_core", "b2_spine"} else frozenset()
    all_sources = [
        source
        for directory in scan_roots
        for source in sorted((root / directory).rglob("*.py"))
    ]
    workers = _fork_worker_count(len(all_sources))
    findings: set[Finding] = set()
    if workers > 1:
        chunks = [all_sources[idx::workers] for idx in range(workers)]
        chunks = [chunk for chunk in chunks if chunk]
        ctx = multiprocessing.get_context("fork")
        physics: set[str] = set()
        physics_methods: set[str] = set()
        essence_sources: list[Path] = []
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as pool:
            for chunk_findings, phys_p, meth_p, ess_p in pool.map(
                _audit_source_chunk,
                [(root, chunk, phase, ordered) for chunk in chunks],
            ):
                findings.update(chunk_findings)
                physics.update(phys_p)
                physics_methods.update(meth_p)
                essence_sources.extend(ess_p)
        if phase == "b4_strict":
            essence_modules: dict[Path, ast.Module] = {}
            for source in sorted(essence_sources):
                path = source.relative_to(root)
                essence_modules[path] = ast.parse(source.read_text(encoding="utf-8"), filename=str(path))
            findings.update(check_ag021(essence_modules, physics=physics, physics_methods=physics_methods))
        return tuple(sorted(findings))

    modules = {}
    for source in all_sources:
        path = source.relative_to(root)
        try:
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as error:
            findings.add(Finding(path, error.lineno or 1, "AG-DECOUPLE", str(error)))
            continue
        modules[path] = tree
        findings.update(module_findings(path, tree, phase, ordered))
    if phase == "b4_strict":
        findings.update(check_ag021(modules))
    return tuple(sorted(findings))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--phase", choices=PHASES, required=True)
    args = parser.parse_args(argv)
    findings = audit(args.root.resolve(), args.phase)
    for item in findings:
        print(f"{item.path.as_posix()}:{item.line}: {item.rule} {item.message}")
    print(f"SIM_DECOUPLE_VERDICT={'FAIL' if findings else 'PASS'} phase={args.phase} violations={len(findings)}")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
