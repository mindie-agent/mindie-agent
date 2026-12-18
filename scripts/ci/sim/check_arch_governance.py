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

"""Architecture governance gate (AG001..AG027) for ``mindie_agent.sim``.

[Role] Enforce governed ``mindie_agent/sim/prediction/operators/<family>/`` package
  boundaries, forbid flat ISA/CANN filename sprawl under ``mindie_agent/sim/**/*.py``,
  block direct leaf imports, block ``service_modes`` / ``compute_peaks``
  capability sniffing, verify ISA provenance, check dispatched recipe ownership
  and physical work conservation, reject silent physical hardware defaults,
  enforce unidirectional layer imports, ensure operator Engine reachability,
  detect per-model-name branching across executable ``mindie_agent/sim/`` +
  ``manifest.json`` (AG014), enforce zero-allowlist UML bijection,
  production-root reachability, and Ascend/neutral hardware targets (AG015),
  ban cross-subpackage imports of private ``_*.py`` modules (AG016), enforce
  single StackLoweringPlan owner (AG017), enforce pure read-only export
  import firewall banning ``prediction.spine``, ``stacks``, ``rewrite``, and
  ``modeling`` inside ``mindie_agent/sim/export/**`` (AG018), forbid parallel
  primitive capacity table structs outside ``mindie_agent/sim/primitives/schema.py``
  (AG019), and forbid reverse subgraph pattern-guessing, ``.recipe`` semantic
  matching and reverse ABI registry imports in ``modeling/**`` (AG020).
[Invariants] ``AG001`` scans strictly ``mindie_agent/sim/**/*.py`` so model catalog
  JSON files (e.g. ``qwen3.5-35b-a3b.json``) are never flagged. Governed
  ``operators/<family>/**`` modules, ``AG014``, ``AG015``, ``AG016``, ``AG017``,
  ``AG018``, ``AG019``, and ``AG020`` allow zero violations in every mode and
  bypass ``--base`` differential subtraction.
[Timeouts & Locks] Bounded local AST scans and git ls-tree/show calls; no locks
  or network access.
[Side-Effect Policy] Read-only; never modifies repository files or git state.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import keyword
import multiprocessing
import os
import re
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache, partial
from itertools import chain
from pathlib import Path, PurePosixPath
from types import MappingProxyType

if __package__:
    from ..check_sim_decouple import audit_ag021
    from ._arch_governance_ag012 import check_ag012
    from ._arch_governance_ag015 import check_ag015
    from ._arch_governance_ratchet import check_ratchet_gates
    from ._arch_governance_runtime import (
        _LEGACY_UPWARD_IMPORTS,
        AG002_NODE_TYPES,
        AG020_A_NODE_TYPES,
        DOCSTRING_HEADER_MAX_LINE,
        FAMILY_PKG_DEPTH,
        GOVERNED_PATH_DEPTH,
        MAX_FLAT_PREDICTION_MODULES,
        MAX_ONBOARDING_FILES,
        MAX_ONBOARDING_LOC,
        MAX_OPERATOR_PACKAGE_FILES,
        MAX_TOPLEVEL_MODULES,
        OPERATORS_PARTS,
        Violation,
        _assert_zero_upward_waivers,
        _check_ag006_flat_prediction,
        _check_ag007,
        _check_ag008_module,
        _check_ag008_repo_bounds,
        _check_ag009_silent_physical_defaults,
        _check_ag010_layer_dag,
        _check_ag010_package_sccs,
        _check_ag011_operator_reachability,
        _check_ag014_zero_model_name_branches,
        _definition_nodes,
        _import_nodes,
        _is_governed_family_path,
        _nodes_of_types,
        _walk_nodes,
        check_ag014_manifest,
        parse_cached_modules,
        resolve_sim_source_path,
        scan_runtime,
        verify_ag007_discrimination,
        verify_ag011_engine_reachability,
    )
    from ._arch_governance_runtime import (
        _check_ag013_anti_hardcoding as _base_ag013_anti_hardcoding,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from check_sim_decouple import audit_ag021

    from sim._arch_governance_ag012 import check_ag012
    from sim._arch_governance_ag015 import check_ag015
    from sim._arch_governance_ratchet import check_ratchet_gates
    from sim._arch_governance_runtime import (  # noqa: F401
        _LEGACY_UPWARD_IMPORTS,
        AG002_NODE_TYPES,
        AG020_A_NODE_TYPES,
        DOCSTRING_HEADER_MAX_LINE,
        FAMILY_PKG_DEPTH,
        GOVERNED_PATH_DEPTH,
        MAX_FLAT_PREDICTION_MODULES,
        MAX_ONBOARDING_FILES,
        MAX_ONBOARDING_LOC,
        MAX_OPERATOR_PACKAGE_FILES,
        MAX_TOPLEVEL_MODULES,
        OPERATORS_PARTS,
        Violation,
        _assert_zero_upward_waivers,
        _check_ag006_flat_prediction,
        _check_ag007,
        _check_ag008_module,
        _check_ag008_repo_bounds,
        _check_ag009_silent_physical_defaults,
        _check_ag010_layer_dag,
        _check_ag010_package_sccs,
        _check_ag011_operator_reachability,
        _check_ag014_zero_model_name_branches,
        _definition_nodes,
        _import_nodes,
        _is_governed_family_path,
        _nodes_of_types,
        _walk_nodes,
        check_ag014_manifest,
        parse_cached_modules,
        resolve_sim_source_path,
        scan_runtime,
        verify_ag007_discrimination,
        verify_ag011_engine_reachability,
    )
    from sim._arch_governance_runtime import (
        _check_ag013_anti_hardcoding as _base_ag013_anti_hardcoding,
    )

SIM_PACKAGE_ROOT = "mindie_agent/sim"
SIM_PARTS = ("mindie_agent", "sim")
GOVERNED_LEAF_NAME_RE = re.compile(r"^arch\d+\.py$")
GOVERNED_LEAF_STEM_RE = re.compile(r"^arch\d+$")
AG001_STEM_RE = re.compile(
    r"(?:arch\d+|cann|(?:^|_)(?:a2|a3|a5)(?:$|_))",
    re.IGNORECASE,
)
UPSTREAM_ABI_RE = re.compile(r"^\s*Upstream-ABI:\s*(\S+)", re.MULTILINE)
HEX_REVISION_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
FINGERPRINT_HEX_LEN = 16
PREVIEW_SHA_LEN = 12
SOURCE_REF_FIELDS = ("repository", "revision", "relative_path", "source_sha256")
EXIT_OK = 0
EXIT_VIOLATIONS = 1
EXIT_USAGE = 2

_INFRA_PREFIXES = ("mindie_agent/sim/schema/", "mindie_agent/sim/backends/")
_SM_INFRA_FILES = frozenset({
    "mindie_agent/sim/custom_hardware.py",
    "mindie_agent/sim/hardware_derivation.py",
    "mindie_agent/sim/prediction/evaluation.py",
    "mindie_agent/sim/prediction/execution.py",
    "mindie_agent/sim/prediction/program.py",
})
_CP_INFRA_FILES = _SM_INFRA_FILES | frozenset({
    "mindie_agent/sim/structure.py",
    "mindie_agent/sim/prediction/network/cost.py",
})

# All flat ISA/CANN sidecars and AG003/AG004 legacy debt have been retired;
# strict mode requires zero allowlist entries.
LEGACY_ALLOWLIST: dict[str, frozenset[str]] = {}

#: Canonical single-owner concept table enforced by AG008.
CANONICAL_CONCEPT_OWNERS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "RequestView": ("mindie_agent/sim/schema/workload.py",),
    "IterationPlan": ("mindie_agent/sim/schema/workload.py",),
    "bind_memory_access": ("mindie_agent/sim/prediction/runtime/l2_residency.py",),
    "AdmissionMemoryView": ("mindie_agent/sim/prediction/runtime/l2_residency.py",),
    "ByteLedger": ("mindie_agent/sim/prediction/runtime/memory_physics.py",),
    "AddressRunPlan": ("mindie_agent/sim/prediction/runtime/memory_physics.py",),
    "MemoryAccessPattern": ("mindie_agent/sim/prediction/runtime/memory_physics.py",),
    "PrimitiveTable": ("mindie_agent/sim/primitives/schema.py",),
    "CalibratedRateOverlay": ("mindie_agent/sim/primitives/loader.py",),
    "Engine": ("mindie_agent/sim/prediction/runtime/engine.py",),
    "ParallelSpec": (
        "mindie_agent/sim/schema/parallel.py",
        "mindie_agent/sim/spec/types.py",
    ),
    "MemoryHierarchySpec": ("mindie_agent/sim/schema/physical_mechanisms.py",),
    "PhysicalMechanismSpec": ("mindie_agent/sim/schema/physical_mechanisms.py",),
    "DatapathCapabilitySpec": ("mindie_agent/sim/schema/datapath.py",),
    "ComputeArchSpec": ("mindie_agent/sim/schema/compute_arch.py",),
    "CalibratedDispatchEnvelope": ("mindie_agent/sim/primitives/loader.py",),
    "RecipeBook": ("mindie_agent/sim/prediction/program/recipes.py",),
    "RecipeContext": ("mindie_agent/sim/prediction/program/binding.py",),
    "PredictionSpine": ("mindie_agent/sim/prediction/spine.py",),
    "CheckpointQuantMap": ("mindie_agent/sim/schema/checkpoint.py",),
    "TensorPrecisionABI": ("mindie_agent/sim/schema/operators.py",),
    "KernelBinding": ("mindie_agent/sim/schema/operators.py",),
    "OwnerScheduleSpec": ("mindie_agent/sim/schema/operators.py",),
    "CachePlaneABI": ("mindie_agent/sim/ir/cache_abi.py",),
    "CacheStateABI": ("mindie_agent/sim/ir/cache_abi.py",),
    "RuntimeQuantPlan": ("mindie_agent/sim/schema/stack_quant.py",),
    "RecipeLoweringBinding": ("mindie_agent/sim/schema/stack_capabilities.py",),
    "StackLoweringPlan": ("mindie_agent/sim/schema/stack_capabilities.py",),
    "ManifestBinding": ("mindie_agent/sim/schema/stack_capabilities.py",),
    "RuntimeStackAdapter": ("mindie_agent/sim/schema/stack_contracts.py",),
    "ScenarioContract": ("mindie_agent/sim/schema/scenario_contracts.py",),
    "SLAContract": ("mindie_agent/sim/schema/scenario_contracts.py",),
    "DeploymentOutcome": ("mindie_agent/sim/schema/scenario_contracts.py",),
    "CoDesignOpportunity": ("mindie_agent/sim/schema/scenario_tradeoffs.py",),
    "AbiQueryKey": ("mindie_agent/sim/schema/abi.py",),
    "ProbedAbiEntry": ("mindie_agent/sim/schema/abi.py",),
    "AbiSupportVerdict": ("mindie_agent/sim/schema/abi.py",),
    "AbiCatalogSnapshot": ("mindie_agent/sim/schema/abi.py",),
    "StackTrackSpec": ("mindie_agent/sim/schema/stack_capabilities.py",),
    "SpeculativeWorkloadPolicy": ("mindie_agent/sim/schema/workload.py",),
    "DSparkPreparePlan": ("mindie_agent/sim/catalog/draft_spec.py",),
    "DraftStepSchedule": ("mindie_agent/sim/catalog/draft_spec.py",),
    "SpeculativeExecutionContract": ("mindie_agent/sim/catalog/draft_spec.py",),
    "SemanticWorkItem": ("mindie_agent/sim/ir/subgraph_conservation.py",),
    "SubgraphConservationReceipt": ("mindie_agent/sim/ir/subgraph_conservation.py",),
    "StageReceipt": ("mindie_agent/sim/schema/step.py",),
    "EngineStepReceipt": ("mindie_agent/sim/schema/step.py",),
    "NativeCallBinding": ("mindie_agent/sim/prediction/native_binding.py",),
    "RawDieL2Bytes": ("mindie_agent/sim/prediction/runtime/l2_residency.py",),
    "UsableL2Bytes": ("mindie_agent/sim/prediction/runtime/l2_residency.py",),
    "RankCoord": ("mindie_agent/sim/schema/parallel.py",),
    "SemanticRegion": ("mindie_agent/sim/schema/subgraphs.py",),
    "SemanticRegionGraph": ("mindie_agent/sim/schema/subgraphs.py",),
    "StateSlotRef": ("mindie_agent/sim/schema/subgraphs.py",),
    "TensorShardingSpec": ("mindie_agent/sim/ir/linear_sharding.py",),
    "ReshardAction": ("mindie_agent/sim/ir/linear_sharding.py",),
    "derive_reshard": ("mindie_agent/sim/ir/linear_sharding.py",),
    "FarkasCertificate": ("mindie_agent/sim/ir/ceiling_ir.py",),
    "DualBoundCertificate": ("mindie_agent/sim/ir/ceiling_ir.py",),
    "ModelingReport": ("mindie_agent/sim/ir/modeling_contracts.py",),
    "BoundSummary": ("mindie_agent/sim/ir/modeling_contracts.py",),
    "ModelingExecution": ("mindie_agent/sim/modeling/contracts.py",),
    "ResourceChoiceProgram": ("mindie_agent/sim/modeling/contracts.py",),
    "check_bound_certificate": ("mindie_agent/sim/modeling/linear_program.py",),
    "check_farkas_dual": ("mindie_agent/sim/modeling/linear_program.py",),
    "build_modeling_report": ("mindie_agent/sim/modeling/report_builder.py",),
    "DualTrackBoundSummary": ("mindie_agent/sim/schema/scenario_geometry.py",),
    "EngineeringAttributionRecord": ("mindie_agent/sim/schema/scenario_geometry.py",),
    "PhysicalFeasibilityVerdict": ("mindie_agent/sim/schema/scenario_geometry.py",),
    "ResolvedLayerGeometry": ("mindie_agent/sim/schema/scenario_geometry.py",),
    "resolve_layer_geometry": ("mindie_agent/sim/schema/scenario_geometry.py",),
    "OperatorAbiValidator": ("mindie_agent/sim/backends/abi_registry.py",),
})

def _is_allowed_isa_leaf(rel: PurePosixPath) -> bool:
    in_pkg, family, filename = _is_governed_family_path(rel)
    return (
        in_pkg and len(rel.parts) == GOVERNED_PATH_DEPTH
        and family is not None
        and bool(GOVERNED_LEAF_NAME_RE.match(filename))
        and family.isidentifier()
        and not keyword.iskeyword(family)
        and not AG001_STEM_RE.search(family)
    )


def _git_subprocess_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False, capture_output=True, text=True,
        **_git_subprocess_kwargs(),
    )
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def _is_git_repo(root: Path) -> bool:
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        check=False, capture_output=True, text=True,
        **_git_subprocess_kwargs(),
    )
    return done.returncode == 0 and done.stdout.strip() == "true"


def _sim_governance_path(path_str: str) -> PurePosixPath:
    path = PurePosixPath(path_str)
    if path.parts[:2] == ("src", "mindie_sim"):
        return PurePosixPath(SIM_PACKAGE_ROOT, *path.parts[2:])
    if path.parts[:1] == ("mindie_sim",):
        return PurePosixPath(SIM_PACKAGE_ROOT, *path.parts[1:])
    return path


def _enumerate_py_files(
    root: Path, *, revision: str | None = None
) -> list[tuple[PurePosixPath, str]]:
    entries: list[tuple[PurePosixPath, str]] = []
    git_prefix = SIM_PACKAGE_ROOT
    if revision is not None:
        names = _git(root, "ls-tree", "-r", "--name-only", revision, "--", git_prefix)
        if not names.strip():
            names = _git(root, "ls-tree", "-r", "--name-only", revision, "--", "src/mindie_sim", "mindie_sim")
        for line in sorted(names.splitlines()):
            if line.endswith(".py"):
                entries.append((_sim_governance_path(line), _git(root, "show", f"{revision}:{line}")))
        return entries

    pkg_dir = root / git_prefix
    if not pkg_dir.is_dir():
        return entries
    if _is_git_repo(root):
        tracked = _git(root, "ls-files", "--", git_prefix).splitlines()
        untracked = _git(
            root, "ls-files", "--others", "--exclude-standard", "--", git_prefix
        ).splitlines()
        for name in sorted({n for n in (*tracked, *untracked) if n.endswith(".py")}):
            disk = root / name
            if disk.is_file():
                entries.append((_sim_governance_path(name), disk.read_text(encoding="utf-8")))
        return entries

    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" not in path.parts:
            rel = _sim_governance_path(path.relative_to(root).as_posix())
            entries.append((rel, path.read_text(encoding="utf-8")))
    return entries


def _parse_governed_files(
    root: Path, files: Sequence[tuple[PurePosixPath, str]],
) -> Iterator[tuple[tuple[PurePosixPath, str], ast.Module | None]]:
    sources = [(resolve_sim_source_path(root, rel), text) for rel, text in files]
    return zip(files, parse_cached_modules(sources), strict=True)


def _package_parts(rel: PurePosixPath) -> tuple[str, ...]:
    parts = list(rel.with_suffix("").parts)
    return tuple(parts[:-1]) if parts else ()


def _resolve_import_from(rel: PurePosixPath, module: str | None, level: int) -> tuple[str, ...]:
    if level == 0:
        return tuple(module.split(".")) if module else ()
    pkg = _package_parts(rel)
    up = level - 1
    base = pkg[: len(pkg) - up] if up <= len(pkg) else ()
    return base + (tuple(module.split(".")) if module else ())


def _is_leaf_parts(parts: tuple[str, ...]) -> tuple[bool, str | None]:
    idx = len(OPERATORS_PARTS)
    if (
        len(parts) >= GOVERNED_PATH_DEPTH and parts[:idx] == OPERATORS_PARTS
        and GOVERNED_LEAF_STEM_RE.match(parts[idx + 1])
    ):
        return True, parts[idx]
    return False, None


def _family_pkg_name(parts: tuple[str, ...]) -> str | None:
    if len(parts) == FAMILY_PKG_DEPTH and parts[: len(OPERATORS_PARTS)] == OPERATORS_PARTS:
        return parts[len(OPERATORS_PARTS)]
    return None


def _fold_string(node: ast.AST, env: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold_string(node.left, env), _fold_string(node.right, env)
        return None if left is None or right is None else left + right
    return None


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    cached = getattr(tree, "_governance_string_constants", None)
    if cached is not None:
        return cached
    constants: dict[str, str] = {}
    for stmt in tree.body:
        target = None
        value = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        if isinstance(target, ast.Name) and value is not None:
            folded = _fold_string(value, constants)
            if folded is not None:
                constants[target.id] = folded
    tree._governance_string_constants = constants
    return constants


def _parents(tree: ast.Module) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in chain((tree,), _walk_nodes(tree)) for child in ast.iter_child_nodes(parent)}


def _enclosing_symbol(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    names: list[str] = []
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(cur.name)
        cur = parents.get(cur)
    return ".".join(reversed(names)) or "<module>"


def _fingerprint(rule: str, rel: PurePosixPath, scope: str, node: ast.AST) -> str:
    raw = f"{rule}|{rel.as_posix()}|{scope}|{ast.dump(node, include_attributes=False)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:FINGERPRINT_HEX_LEN]


def _check_ag001(rel: PurePosixPath) -> list[Violation]:
    if not AG001_STEM_RE.search(rel.stem) or _is_allowed_isa_leaf(rel):
        return []
    msg = (
        f"unmanaged ISA/CANN filename {rel.name!r}; only "
        "mindie_agent/sim/prediction/operators/<family>/arch<N>.py allowed"
    )
    return [Violation("AG001", rel, 1, f"AG001:{rel.as_posix()}", msg)]


def _check_ag002(rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]]) -> list[Violation]:
    violations: list[Violation] = []
    in_pkg, own_family, filename = _is_governed_family_path(rel)
    is_family_init = in_pkg and len(rel.parts) == GOVERNED_PATH_DEPTH and filename == "__init__.py"
    str_consts = _module_string_constants(tree)
    family_aliases: dict[str, str] = {}
    leaf_export_names: set[str] = set()
    dynamic_imports: set[str] = {"__import__"}
    importlib_aliases: set[str] = set()

    def reject(target_family: str, leaf: str, node: ast.AST, reason: str) -> None:
        if is_family_init and own_family == target_family and reason in {"static", "direct_import"}:
            return
        fp = _fingerprint("AG002", rel, _enclosing_symbol(node, get_parents()), node)
        msg = f"forbidden leaf access operators.{target_family}.{leaf} ({reason})"
        violations.append(Violation("AG002", rel, getattr(node, "lineno", 1), fp, msg))

    for node in _nodes_of_types(tree, AG002_NODE_TYPES):
        kind = type(node)
        if kind is ast.Import:
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or "importlib")
                is_leaf, fam = _is_leaf_parts(parts)
                if is_leaf and fam is not None:
                    if is_family_init and own_family == fam and alias.asname:
                        leaf_export_names.add(alias.asname)
                    reject(fam, parts[len(OPERATORS_PARTS) + 1], node, "direct_import")
                fam_pkg = _family_pkg_name(parts)
                if fam_pkg is not None:
                    family_aliases[alias.asname or alias.name] = fam_pkg
        elif kind is ast.ImportFrom:
            base = _resolve_import_from(rel, node.module, node.level)
            if base == ("importlib",):
                for alias in node.names:
                    if alias.name == "import_module":
                        dynamic_imports.add(alias.asname or "import_module")
            is_leaf, fam = _is_leaf_parts(base)
            if is_leaf and fam is not None:
                reject(fam, base[len(OPERATORS_PARTS) + 1], node, "static")
                continue
            fam_pkg = _family_pkg_name(base)
            for alias in node.names:
                if fam_pkg is not None and GOVERNED_LEAF_STEM_RE.match(alias.name):
                    if is_family_init and own_family == fam_pkg:
                        leaf_export_names.add(alias.asname or alias.name)
                    reject(fam_pkg, alias.name, node, "static")
                elif base == OPERATORS_PARTS and alias.name not in {"contracts", "registry"}:
                    family_aliases[alias.asname or alias.name] = alias.name
        elif kind is ast.Attribute:
            if (
                GOVERNED_LEAF_STEM_RE.match(node.attr)
                and isinstance(node.value, ast.Name)
                and node.value.id in family_aliases
            ):
                reject(family_aliases[node.value.id], node.attr, node, "attribute")
        elif kind is ast.Call:
            func = node.func
            if (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= len(("obj", "attr"))
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in family_aliases
            ):
                attr = _fold_string(node.args[1], str_consts)
                if attr is not None and GOVERNED_LEAF_STEM_RE.match(attr):
                    reject(family_aliases[node.args[0].id], attr, node, "getattr")
            is_dyn = (
                (isinstance(func, ast.Name) and func.id in dynamic_imports)
                or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "import_module"
                    and isinstance(func.value, ast.Name)
                    and func.value.id in importlib_aliases
                )
            )
            if is_dyn and node.args:
                target_str = _fold_string(node.args[0], str_consts)
                if target_str:
                    pkg_arg = _fold_string(node.args[1], str_consts) if len(node.args) > 1 else None
                    for kw in node.keywords:
                        if kw.arg == "package":
                            pkg_arg = _fold_string(kw.value, str_consts)
                    full = f"{pkg_arg}.{target_str.lstrip('.')}" if target_str.startswith(".") and pkg_arg else target_str
                    parts = tuple(p for p in full.split(".") if p)
                    is_leaf, fam = _is_leaf_parts(parts)
                    if is_leaf and fam is not None:
                        reject(fam, parts[len(OPERATORS_PARTS) + 1], node, "dynamic_import")

    if is_family_init and own_family is not None:
        for stmt in tree.body:
            seq_node: ast.AST | None = None
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
            ) or isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__" or isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
                seq_node = stmt.value
            if isinstance(seq_node, (ast.List, ast.Tuple, ast.Set)):
                for elt in seq_node.elts:
                    if (
                        isinstance(elt, ast.Constant)
                        and isinstance(elt.value, str)
                        and (elt.value in leaf_export_names or bool(GOVERNED_LEAF_STEM_RE.match(elt.value)))
                    ):
                        fp = _fingerprint("AG002", rel, "<module>", stmt)
                        msg = f"family __init__.py must not re-export leaf {elt.value!r} in __all__"
                        violations.append(Violation("AG002", rel, stmt.lineno, fp, msg))
    return violations


def _is_attr_or_getattr(node: ast.AST, attr: str) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == attr:
        return True
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == attr
    ):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == attr
    )


def _is_tainted_map(node: ast.AST, attr: str, tainted: set[str]) -> bool:
    if _is_attr_or_getattr(node, attr) or (isinstance(node, ast.Name) and node.id in tainted):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and node.args:
            return _is_tainted_map(node.args[0], attr, tainted)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "keys":
            return _is_tainted_map(node.func.value, attr, tainted)
    return False


def _is_tainted_val(
    node: ast.AST, attr: str, maps: set[str], vals: set[str], *, peak_call: bool = False
) -> bool:
    if isinstance(node, ast.Name) and node.id in vals:
        return True
    if isinstance(node, ast.Subscript) and _is_tainted_map(node.value, attr, maps):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and _is_tainted_map(node.func.value, attr, maps):
                return True
            if peak_call and node.func.attr == "peak" and len(node.args) == 1:
                return True
        if isinstance(node.func, ast.Name) and node.func.id in {"float", "int"} and node.args:
            return _is_tainted_val(node.args[0], attr, maps, vals, peak_call=peak_call)
    return False


def _is_bool_condition(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    if isinstance(parent, (ast.If, ast.IfExp, ast.While)) and parent.test is node:
        return True
    if isinstance(parent, ast.BoolOp):
        return True
    if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
        return True
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name):
        return parent.func.id in {"bool", "all", "any"}
    if isinstance(parent, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in parent.ops):
        return any(isinstance(c, ast.Constant) and c.value is None for c in parent.comparators)
    return False


_TAINT_SCOPE_BOUNDARIES = {ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef}
_TAINT_SCOPE_CANDIDATES = {ast.Assign, ast.AnnAssign, ast.Compare, ast.Name, ast.Call, ast.Subscript, ast.Attribute}


def _scope_nodes(stmts: list[ast.stmt]):
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind in _TAINT_SCOPE_BOUNDARIES:
            continue
        if kind in _TAINT_SCOPE_CANDIDATES:
            yield node
        if kind not in {ast.Name, ast.Constant}:
            stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _scan_scope_taint(
    rel: PurePosixPath,
    scope: str,
    body: list[ast.stmt],
    parents: dict[ast.AST, ast.AST],
    *,
    check_sm: bool,
    check_cp: bool,
) -> list[Violation]:
    violations: list[Violation] = []
    sm_maps, sm_vals, cp_maps, cp_vals = set(), set(), set(), set()
    nodes = list(_scope_nodes(body))

    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                if check_sm and _is_tainted_map(node.value, "service_modes", sm_maps):
                    sm_maps.add(target.id)
                elif check_sm and _is_tainted_val(node.value, "service_modes", sm_maps, sm_vals):
                    sm_vals.add(target.id)
                if check_cp and _is_tainted_map(node.value, "compute_peaks", cp_maps):
                    cp_maps.add(target.id)
                elif check_cp and _is_tainted_val(node.value, "compute_peaks", cp_maps, cp_vals, peak_call=True):
                    cp_vals.add(target.id)

    def add(rule: str, node: ast.AST, msg: str) -> None:
        fp = _fingerprint(rule, rel, scope, node)
        violations.append(Violation(rule, rel, getattr(node, "lineno", 1), fp, msg))

    for node in nodes:
        if check_sm:
            if isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators, strict=True):
                    if isinstance(op, (ast.In, ast.NotIn)) and _is_tainted_map(comp, "service_modes", sm_maps):
                        add("AG003", node, "service_modes membership check is forbidden; use DatapathCapabilitySpec")
            if _is_bool_condition(node, parents) and _is_tainted_val(node, "service_modes", sm_maps, sm_vals):
                add("AG003", node, "service_modes .get() truthiness branch is forbidden; use DatapathCapabilitySpec or RecipeContext.service_rate")
        if check_cp:
            if isinstance(node, ast.Compare):
                if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops) and any(
                    _is_tainted_map(c, "compute_peaks", cp_maps) for c in node.comparators
                ):
                    add("AG004", node, "compute_peaks membership sniffing is forbidden; use ComputeArchSpec")
                if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)) for op in node.ops) and any(
                    _is_tainted_val(x, "compute_peaks", cp_maps, cp_vals, peak_call=True)
                    for x in (node.left, *node.comparators)
                ):
                    add("AG004", node, "compute_peaks threshold comparison is forbidden; use ComputeArchSpec/DatapathCapabilitySpec")
            if (
                _is_tainted_val(node, "compute_peaks", cp_maps, cp_vals)
                or _is_tainted_map(node, "compute_peaks", cp_maps)
            ) and _is_bool_condition(node, parents):
                add("AG004", node, "compute_peaks truthiness sniffing is forbidden; use ComputeArchSpec")
    return violations


def _check_ag003_ag004(rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]]) -> list[Violation]:
    rel_str = rel.as_posix()
    check_sm = not (rel_str.startswith(_INFRA_PREFIXES) or rel_str in _SM_INFRA_FILES)
    check_cp = not (rel_str.startswith(_INFRA_PREFIXES) or rel_str in _CP_INFRA_FILES)
    # Map taint requires an attribute or decoded string seed. Compute value taint
    # can also originate at a one-argument .peak() call.
    if not (check_sm or check_cp):
        return []
    seeds = set()
    for node in _nodes_of_types(tree, (ast.Attribute, ast.Constant)):
        kind = type(node)
        if kind is ast.Attribute:
            seed = node.attr
        elif kind is ast.Constant and node.value != "peak":
            seed = node.value
        else:
            continue
        if seed in ("service_modes", "compute_peaks", "peak"):
            seeds.add(seed)
    check_sm = check_sm and "service_modes" in seeds
    check_cp = check_cp and bool(seeds & {"compute_peaks", "peak"})
    if not (check_sm or check_cp):
        return []
    parents = get_parents()
    violations = _scan_scope_taint(rel, "<module>", tree.body, parents, check_sm=check_sm, check_cp=check_cp)
    for node in _definition_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = _enclosing_symbol(node, parents)
            full_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            violations.extend(_scan_scope_taint(rel, full_scope, node.body, parents, check_sm=check_sm, check_cp=check_cp))
    return violations


def _extract_source_ref_fields(call: ast.Call, str_consts: dict[str, str]) -> dict[str, str] | None:
    func_name = call.func.id if isinstance(call.func, ast.Name) else (
        call.func.attr if isinstance(call.func, ast.Attribute) else None
    )
    if func_name != "SourceRef":
        return None
    extracted: dict[str, str] = {}
    for idx, arg in enumerate(call.args):
        if idx >= len(SOURCE_REF_FIELDS):
            return None
        val = _fold_string(arg, str_consts)
        if val is None:
            return None
        extracted[SOURCE_REF_FIELDS[idx]] = val
    for kw in call.keywords:
        if kw.arg in SOURCE_REF_FIELDS:
            val = _fold_string(kw.value, str_consts)
            if val is None:
                return None
            extracted[kw.arg] = val
    return extracted


def _docstring_has_upstream_abi(tree: ast.Module) -> bool:
    if not tree.body:
        return False
    first = tree.body[0]
    if not (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return False
    start_line = int(getattr(first, "lineno", 1))
    if start_line > DOCSTRING_HEADER_MAX_LINE:
        return False
    allowed_lines = max(0, DOCSTRING_HEADER_MAX_LINE - start_line + 1)
    snippet = "\n".join(first.value.value.splitlines()[:allowed_lines])
    return bool(UPSTREAM_ABI_RE.search(snippet))


def _parse_repo_map(entries: Sequence[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for raw in entries or ():
        name, sep, path_str = raw.partition("=")
        name, path_str = name.strip(), path_str.strip()
        if not sep or not name or not path_str:
            raise RuntimeError(f"invalid --repo-map entry {raw!r}; expected <name>=<path>")
        mapping[name] = Path(path_str).resolve()
    return mapping


def _resolve_repo_dir(
    repo: str, *, refs_root: Path | None, repo_map: Mapping[str, Path] | None
) -> Path | None:
    basename = repo.split("/")[-1]
    if repo_map:
        return repo_map.get(repo) or repo_map.get(basename) or (
            refs_root / basename if refs_root is not None else None
        )
    return refs_root / basename if refs_root is not None else None


def _check_ag005(
    rel: PurePosixPath,
    text: str,
    tree: ast.Module,
    *,
    refs_root: Path | None = None,
    repo_map: Mapping[str, Path] | None = None,
) -> list[Violation]:
    del text
    if not _is_allowed_isa_leaf(rel):
        return []
    violations: list[Violation] = []
    pos = rel.as_posix()
    def add_v(line: int, key: str, msg: str) -> None:
        violations.append(Violation("AG005", rel, line, f"AG005:{pos}:{key}", msg))

    if not _docstring_has_upstream_abi(tree):
        add_v(1, "missing_upstream_abi", "ISA leaf module docstring top 30 lines must declare 'Upstream-ABI: <symbol>'")
    str_consts = _module_string_constants(tree)
    sources_node: ast.AST | None = None
    has_strategy = False
    for stmt in tree.body:
        targets = (
            stmt.targets if isinstance(stmt, ast.Assign)
            else ([stmt.target] if isinstance(stmt, ast.AnnAssign) and stmt.value is not None else ())
        )
        for target in targets:
            if isinstance(target, ast.Name):
                if target.id == "SOURCES":
                    sources_node = stmt.value
                elif target.id == "STRATEGY":
                    has_strategy = True
    if not has_strategy:
        add_v(1, "missing_strategy", "ISA leaf must define module-level STRATEGY")
    if not isinstance(sources_node, ast.Tuple) or not sources_node.elts:
        add_v(getattr(sources_node, "lineno", 1), "missing_sources", "ISA leaf must define non-empty SOURCES: tuple[SourceRef, ...]")
        return violations
    for elt in sources_node.elts:
        if not isinstance(elt, ast.Call):
            add_v(getattr(elt, "lineno", 1), "invalid_source_entry", "SOURCES entries must be SourceRef(...) calls")
            continue
        fields = _extract_source_ref_fields(elt, str_consts)
        if fields is None or len(fields) < len(SOURCE_REF_FIELDS):
            add_v(elt.lineno, f"incomplete_source_ref:{elt.lineno}", "SourceRef must statically specify repository, revision, relative_path, source_sha256")
            continue
        repo, rev, rpath, sha = (fields[k].strip() for k in SOURCE_REF_FIELDS)
        if (
            not repo or not HEX_REVISION_RE.match(rev) or not rpath
            or rpath.startswith("/") or ".." in PurePosixPath(rpath).parts
            or not SHA256_HEX_RE.match(sha)
        ):
            add_v(elt.lineno, f"malformed_source_ref:{rpath}", f"malformed SourceRef(repo={repo!r}, rev={rev!r}, path={rpath!r}, sha256={sha[:PREVIEW_SHA_LEN]!r}...)")
            continue
        if refs_root is not None or repo_map:
            repo_dir = _resolve_repo_dir(repo, refs_root=refs_root, repo_map=repo_map)
            if repo_dir is None or not repo_dir.is_dir():
                add_v(elt.lineno, f"refs_repo_missing:{repo}", f"upstream refs repo directory not found: {repo_dir or repo}")
            else:
                rev_type = subprocess.run(
                    ["git", "-C", str(repo_dir), "cat-file", "-t", rev],
                    check=False, capture_output=True, text=True,
                )
                obj_type = subprocess.run(
                    ["git", "-C", str(repo_dir), "cat-file", "-t", f"{rev}:{rpath}"],
                    check=False, capture_output=True, text=True,
                )
                if rev_type.returncode != 0 or rev_type.stdout.strip() != "commit":
                    add_v(elt.lineno, f"invalid_commit:{rev}", f"upstream revision {repo}@{rev} is not a git commit")
                elif obj_type.returncode != 0 or obj_type.stdout.strip() != "blob":
                    add_v(elt.lineno, f"source_missing:{rpath}", f"upstream source {repo}@{rev}:{rpath} is not a git blob")
                else:
                    blob = subprocess.run(
                        ["git", "-C", str(repo_dir), "cat-file", "blob", f"{rev}:{rpath}"],
                        check=False, capture_output=True,
                    )
                    if blob.returncode != 0:
                        add_v(elt.lineno, f"source_missing:{rpath}", f"upstream source {repo}@{rev}:{rpath} not found")
                    else:
                        actual_sha = hashlib.sha256(blob.stdout).hexdigest()
                        if actual_sha != sha:
                            add_v(elt.lineno, f"sha_mismatch:{rpath}", f"SHA-256 mismatch for {rpath}: expected {sha}, got {actual_sha}")
    return violations


_AG013_HARDENED_ROOTS = frozenset({
    "modeling", "export", "solve", "sweep",
})
_AG013_ALLOWED_TIER_TOKENS = frozenset({"K3", "K3_dsl_pipeline"})
_AG013_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_AG013_MODEL_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"kimi(?:[-_]?k\d*(?:\.\d+)?)?"
    r"|k3(?:\.\d+)?"
    r"|qwen(?:\d\w*)?"
    r"|deepseek\w*"
    r"|glm(?:[-_]?\d\w*)?"
    r"|minimax\w*"
    r"|llama(?:[-_]?\d\w*)?"
    r"|gemma(?:[-_]?\d\w*)?"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_AG013_SUFFIX_TABLE_RE = re.compile(
    r"^_?(?:[A-Z0-9_]*_)?(?:SUFFIX(?:ES)?|OP_NAMES?|OP_IDS?|FUSION_SOURCES?)(?:_[A-Z0-9_]*)?$"
)
_AG013_MODULE_STR_TABLE_RE = re.compile(
    r"(?:^|_)(?:suffix(?:es)?|op_names?|op_ids?|fusion_sources?)(?:_|$)",
    re.IGNORECASE,
)
_AG013_TARGET_ETA_RE = re.compile(r"(?:^|_)target_eta(?:$|_)", re.IGNORECASE)
_AG013_EXPORT_PCT_HARD_RE = re.compile(r">=\s*(?:75|78|85)(?:\.0+)?\s*%")
_AG013_EXPORT_PCT_LSTAR_RE = re.compile(
    r"(?:目标|达成|>=|>)\s*(?:\d+(?:\.\d+)?|\{_\})\s*%\s*(?:[A-Za-z0-9_/\s]{0,16})?L\*"
)
_AG013_EXPORT_LSTAR_PCT_RE = re.compile(r"L\*\s*达成率\s*>=\s*(?:\d+(?:\.\d+)?|\{_\})\s*%")
_AG013_EXPORT_SOURCE_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(])(?:vllm[-_]ascend|vllm|cann|mindie[-_]llm|sglang)/[A-Za-z0-9_./-]+\.py(?=$|[\s`'\"):,])",
    re.IGNORECASE,
)
_AG013_AIV_CCU_RE = re.compile(r"\b(?:AIV\s*/\s*CCU|CCU\s*/\s*AIV)\b", re.IGNORECASE)
_AG013_ACLGRAPH_CATCHALL = "避免 ACLGraph 图断裂"
_AG013_GUIDANCE_TARGETS = frozenset({
    "config_howto", "kernel_action", "framework_action",
    "action_note", "action_detail", "default_design_slot", "default_acceptance_slot",
})
_AG013_DISPATCH_KEYS = frozenset({
    "op_id", "suffix", "family", "recipe", "ascend_kernel",
    "submodule", "sku", "dominant_bound",
})
_AG013_HINT_TABLE_NAME_RE = re.compile(
    r"(?:^|_)(?:design_?hints?|op_?hints?|kernel_?hints?|guidance_?table|guidance_?map|action_?templates?|howto_?map|prose_?table)(?:$|_)",
    re.IGNORECASE,
)
_AG013_GUIDANCE_FUNC_RE = re.compile(
    r"(?:guidance|design_slot|acceptance_slot|action_howto|kernel_hint)",
    re.IGNORECASE,
)
_AG013_PLACEHOLDER_DEFAULTS = frozenset({"", "-", "—", "--", "N/A", "none", "None"})
_AG013_PRESCRIPTIVE_MIN_LEN = 6


def _ag013_fold_export_str(node: ast.AST, env: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _ag013_fold_export_str(node.left, env)
        right = _ag013_fold_export_str(node.right, env)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append("{_}")
        return "".join(parts)
    return None


def _ag013_norm_text(raw: str) -> str:
    return " ".join(raw.replace("\u2265", ">=").replace("\u2264", "<=").split())


def _ag013_is_source_ref_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func.id if isinstance(node.func, ast.Name) else (
        node.func.attr if isinstance(node.func, ast.Attribute) else ""
    )
    return fn == "SourceRef"


def _ag013_node_references_key(node: ast.AST, tainted: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in tainted:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in _AG013_DISPATCH_KEYS:
            return True
    return False


def _ag013_unwrap_dict_expr(node: ast.AST) -> ast.Dict | None:
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if fn in {"MappingProxyType", "dict"} and len(node.args) == 1:
            return _ag013_unwrap_dict_expr(node.args[0])
        return None
    if isinstance(node, ast.Dict) and node.keys and all(
        isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys
    ):
        return node
    return None


def _ag013_is_prose_string(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < _AG013_PRESCRIPTIVE_MIN_LEN:
        return False
    return (" " in stripped) or ("\n" in stripped) or any(ord(ch) > 127 for ch in stripped)


def _ag013_dict_has_prose_values(node: ast.AST) -> bool:
    dict_node = _ag013_unwrap_dict_expr(node)
    if dict_node is None:
        return False
    for val in dict_node.values:
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            if _ag013_is_prose_string(val.value):
                return True
        elif isinstance(val, (ast.Tuple, ast.List)):
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and _ag013_is_prose_string(elt.value):
                    return True
    return False


def _ag013_is_literal_map_expr(node: ast.AST) -> bool:
    return _ag013_unwrap_dict_expr(node) is not None


def _ag013_stmt_writes_guidance(stmts: Sequence[ast.stmt], *, is_guidance_fn: bool) -> bool:
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Name) and tgt.id in _AG013_GUIDANCE_TARGETS:
                        return True
                    if isinstance(tgt, ast.Attribute) and tgt.attr in _AG013_GUIDANCE_TARGETS:
                        return True
                    if isinstance(tgt, ast.Tuple):
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name) and elt.id in _AG013_GUIDANCE_TARGETS:
                                return True
            elif is_guidance_fn and isinstance(sub, ast.Return) and isinstance(
                sub.value, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Tuple)
            ):
                return True
    return False


def _ag013_is_prescriptive_default(node: ast.AST, str_consts: Mapping[str, str]) -> str | None:
    folded = _ag013_fold_export_str(node, str_consts)
    if folded is None:
        return None
    stripped = folded.strip()
    if stripped in _AG013_PLACEHOLDER_DEFAULTS or len(stripped) < _AG013_PRESCRIPTIVE_MIN_LEN:
        return None
    return stripped


def _ag013_check_export_receipts(
    tree: ast.Module,
    docs: set[int],
    parents: Mapping[ast.AST, ast.AST],
    emit: Callable[[int, str, str, str], None],
) -> None:
    """Enforce zero canned prose, zero percentage L* targets, zero guessed .py paths, and zero AIV/CCU in export/."""
    str_consts = _module_string_constants(tree)
    literal_maps: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = (stmt.target,), stmt.value
        else:
            continue
        if not _ag013_is_literal_map_expr(value):
            continue
        has_prose = _ag013_dict_has_prose_values(value)
        for tgt in targets:
            if isinstance(tgt, ast.Name):
                literal_maps.add(tgt.id)
                if has_prose and _AG013_HINT_TABLE_NAME_RE.search(tgt.id):
                    emit(
                        int(getattr(stmt, "lineno", 1)),
                        "export_guidance_dispatch",
                        tgt.id,
                        f"canned prose hint table {tgt.id!r} forbidden in export/; emit typed receipts instead",
                    )

    for node in _walk_nodes(tree):
        lineno = int(getattr(node, "lineno", 1))
        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr)):
            if isinstance(node, ast.Constant) and (not isinstance(node.value, str) or id(node) in docs):
                continue
            parent = parents.get(node)
            if isinstance(parent, (ast.BinOp, ast.JoinedStr)):
                continue
            folded = _ag013_fold_export_str(node, str_consts)
            if folded is None:
                continue
            norm = _ag013_norm_text(folded)
            if (
                _AG013_EXPORT_PCT_HARD_RE.search(norm)
                or _AG013_EXPORT_PCT_LSTAR_RE.search(norm)
                or _AG013_EXPORT_LSTAR_PCT_RE.search(norm)
            ):
                emit(
                    lineno, "export_percent_target", norm[:48],
                    f"hardcoded percentage/L* efficiency target {folded!r} forbidden in export/",
                )
            in_source_ref = _ag013_is_source_ref_call(parent) or (
                isinstance(parent, ast.keyword) and _ag013_is_source_ref_call(parents.get(parent))
            )
            if not in_source_ref and _AG013_EXPORT_SOURCE_PATH_RE.search(folded):
                emit(
                    lineno, "export_source_path_guess", folded[:48],
                    f"guessed upstream .py source path {folded!r} forbidden in export/; use verified SourceRef",
                )
            if _AG013_ACLGRAPH_CATCHALL in folded:
                emit(
                    lineno, "export_unbound_guidance", _AG013_ACLGRAPH_CATCHALL,
                    "catch-all canned guidance '避免 ACLGraph 图断裂' forbidden in export/",
                )
            if _AG013_AIV_CCU_RE.search(folded):
                emit(
                    lineno, "export_unbound_guidance", "aiv_ccu_hybrid",
                    f"hybrid AIV/CCU label {folded!r} forbidden in export/; isolate A5 CCU vs A2/A3 AIV",
                )

        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) >= 2:
            head, tail = node.values[0], node.values[-1]
            head_is_src = (
                (isinstance(head, ast.Name) and head.id == "source_ref")
                or (isinstance(head, ast.Attribute) and head.attr == "source_ref")
            )
            if head_is_src:
                tail_str = _ag013_fold_export_str(tail, str_consts)
                if tail_str and ".py" in tail_str:
                    emit(
                        lineno, "export_source_path_guess", tail_str[:48],
                        f"fallback guessed source_ref path {tail_str!r} forbidden in export/",
                    )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "source_ref"
        ):
            def_str = _ag013_fold_export_str(node.args[1], str_consts)
            if def_str and ".py" in def_str:
                emit(
                    lineno, "export_source_path_guess", def_str[:48],
                    f"fallback .get('source_ref', {def_str!r}) forbidden in export/",
                )

    for fn_node in _walk_nodes(tree):
        if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_guidance_fn = bool(_AG013_GUIDANCE_FUNC_RE.search(fn_node.name))
        tainted: set[str] = {
            arg.arg for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
            if arg.arg in _AG013_DISPATCH_KEYS
        }
        body_nodes = list(_scope_nodes(fn_node.body))
        for sub in body_nodes:
            if isinstance(sub, (ast.Assign, ast.AnnAssign)) and sub.value is not None:
                targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                is_key_derived = _ag013_node_references_key(sub.value, tainted)
                for tgt in targets:
                    if isinstance(tgt, ast.Name):
                        if is_key_derived:
                            tainted.add(tgt.id)
                        if tgt.id in _AG013_GUIDANCE_TARGETS:
                            _ag013_check_guidance_rhs(
                                sub.value, int(getattr(sub, "lineno", 1)), tgt.id,
                                tainted, literal_maps, str_consts, emit,
                            )
                    elif isinstance(tgt, ast.Attribute) and tgt.attr in _AG013_GUIDANCE_TARGETS:
                        _ag013_check_guidance_rhs(
                            sub.value, int(getattr(sub, "lineno", 1)), tgt.attr,
                            tainted, literal_maps, str_consts, emit,
                        )
        for sub in body_nodes:
            lineno = int(getattr(sub, "lineno", 1))
            if isinstance(sub, ast.If):
                if _ag013_node_references_key(sub.test, tainted) and _ag013_stmt_writes_guidance(
                    (*sub.body, *sub.orelse), is_guidance_fn=is_guidance_fn,
                ):
                    emit(
                        lineno, "export_guidance_dispatch", fn_node.name,
                        f"op-key prose dispatch branch in {fn_node.name!r} forbidden in export/",
                    )
            elif isinstance(sub, ast.Match):
                if _ag013_node_references_key(sub.subject, tainted) and any(
                    _ag013_stmt_writes_guidance(case.body, is_guidance_fn=is_guidance_fn)
                    for case in sub.cases
                ):
                    emit(
                        lineno, "export_guidance_dispatch", fn_node.name,
                        f"op-key match prose dispatch in {fn_node.name!r} forbidden in export/",
                    )
            elif is_guidance_fn and isinstance(sub, ast.Return) and sub.value is not None:
                _ag013_check_guidance_rhs(
                    sub.value, lineno, fn_node.name, tainted, literal_maps, str_consts, emit,
                )


def _ag013_check_guidance_rhs(
    rhs: ast.AST,
    lineno: int,
    target_name: str,
    tainted: set[str],
    literal_maps: set[str],
    str_consts: Mapping[str, str],
    emit: Callable[[int, str, str, str], None],
) -> None:
    if isinstance(rhs, ast.Subscript) and isinstance(rhs.value, ast.Name) and rhs.value.id in literal_maps:
        if _ag013_node_references_key(rhs.slice, tainted):
            emit(
                lineno, "export_guidance_dispatch", f"{rhs.value.id}->{target_name}",
                f"literal prose map lookup {rhs.value.id}[...] feeding {target_name!r} forbidden in export/",
            )
    elif (
        isinstance(rhs, ast.Call)
        and isinstance(rhs.func, ast.Attribute)
        and rhs.func.attr == "get"
    ):
        if (
            isinstance(rhs.func.value, ast.Name)
            and rhs.func.value.id in literal_maps
            and rhs.args
            and _ag013_node_references_key(rhs.args[0], tainted)
        ):
            emit(
                lineno, "export_guidance_dispatch", f"{rhs.func.value.id}->{target_name}",
                f"literal prose map .get() on {rhs.func.value.id!r} feeding {target_name!r} forbidden in export/",
            )
        if len(rhs.args) >= 2:
            prescriptive = _ag013_is_prescriptive_default(rhs.args[1], str_consts)
            if prescriptive is not None:
                emit(
                    lineno, "export_unbound_guidance", f"{target_name}:get_default",
                    f"unbound prescriptive .get() default {prescriptive!r} on {target_name!r} forbidden in export/",
                )
    elif isinstance(rhs, ast.BoolOp) and isinstance(rhs.op, ast.Or) and len(rhs.values) >= 2:
        prescriptive = _ag013_is_prescriptive_default(rhs.values[-1], str_consts)
        if prescriptive is not None:
            emit(
                lineno, "export_unbound_guidance", f"{target_name}:or_default",
                f"unbound prescriptive fallback {prescriptive!r} on {target_name!r} forbidden in export/",
            )
    elif isinstance(rhs, ast.IfExp) and _ag013_node_references_key(rhs.test, tainted):
        if (
            _ag013_is_prescriptive_default(rhs.body, str_consts) is not None
            or _ag013_is_prescriptive_default(rhs.orelse, str_consts) is not None
        ):
            emit(
                lineno, "export_guidance_dispatch", f"ifexp->{target_name}",
                f"op-key conditional prose expression feeding {target_name!r} forbidden in export/",
            )
    elif isinstance(rhs, ast.Tuple):
        for elt in rhs.elts:
            prescriptive = _ag013_is_prescriptive_default(elt, str_consts)
            if prescriptive is not None:
                emit(
                    lineno, "export_unbound_guidance", f"{target_name}:tuple_literal",
                    f"canned guidance literal {prescriptive!r} returned by {target_name!r} forbidden in export/",
                )


def _ag013_is_string_table_expr(node: ast.AST) -> bool:
    """Return True when ``node`` is a constant container of string literals."""
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if fn in {"frozenset", "set", "tuple", "list", "dict", "MappingProxyType"} and len(node.args) == 1:
            return _ag013_is_string_table_expr(node.args[0])
        return False
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return bool(node.elts) and all(
            (isinstance(el, ast.Constant) and isinstance(el.value, str)) or _ag013_is_string_table_expr(el)
            for el in node.elts
        )
    if isinstance(node, ast.Dict):
        return bool(node.keys) and all(
            isinstance(k, ast.Constant) and isinstance(k.value, str)
            for k in node.keys
        )
    return False


def _ag013_check_module_string_tables(
    tree: ast.Module, emit: Callable[[int, str, str, str], None], top: str,
) -> None:
    """Flag any module-level string-matching constant table matching suffix/op-name patterns."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = (stmt.target,), stmt.value
        else:
            continue
        if not _ag013_is_string_table_expr(value):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and _AG013_MODULE_STR_TABLE_RE.search(target.id):
                emit(
                    int(getattr(stmt, "lineno", 1)),
                    "suffix_table",
                    target.id,
                    f"module-level string-matching table {target.id!r} forbidden in {top}; use typed OpSpec traits/metadata",
                )


def _ag013_docstring_node_ids(tree: ast.Module) -> set[int]:
    ids: set[int] = set()
    for node in chain((tree,), _definition_nodes(tree)):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            ids.add(id(node.body[0].value))
    return ids


@lru_cache(maxsize=4096)
def _ag013_match_model_token(text: str) -> str | None:
    stripped = text.strip()
    if stripped in _AG013_ALLOWED_TIER_TOKENS:
        return None
    normalized = _AG013_CAMEL_BOUNDARY_RE.sub("_", stripped)
    match = _AG013_MODEL_TOKEN_RE.search(normalized)
    if match is None:
        return None
    token = match.group(1)
    if token == "K3" and stripped in _AG013_ALLOWED_TIER_TOKENS:
        return None
    return token


def _check_ag013_anti_hardcoding(
    rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]],
) -> list[Violation]:
    """Hardened AG013: ban model literals/identifiers, static op-suffix tables & TARGET_ETA multipliers."""
    if len(rel.parts) < 3 or rel.parts[:2] != SIM_PARTS:
        return []
    top = rel.parts[2][:-3] if rel.parts[2].endswith(".py") else rel.parts[2]
    if top not in _AG013_HARDENED_ROOTS:
        return list(_base_ag013_anti_hardcoding(rel, tree))

    pos = rel.as_posix()
    docs = _ag013_docstring_node_ids(tree)
    violations: list[Violation] = []
    seen: set[tuple[int, str, str]] = set()

    def _emit(line: int, kind: str, token: str, detail: str) -> None:
        key = (line, kind, token.lower())
        if key not in seen:
            seen.add(key)
            violations.append(Violation(
                "AG013", rel, line, f"AG013:{kind}:{pos}:{key[2]}", detail,
            ))

    _ag013_check_module_string_tables(tree, _emit, top)
    if top == "export":
        _ag013_check_export_receipts(tree, docs, get_parents(), _emit)
    for node in _walk_nodes(tree):
        lineno = int(getattr(node, "lineno", 1))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docs:
                continue
            model_tok = _ag013_match_model_token(node.value)
            if model_tok is not None:
                _emit(
                    lineno, "model_literal", model_tok,
                    f"hardcoded model-specific string {node.value!r} ({model_tok}) forbidden in {top}",
                )
            elif _AG013_TARGET_ETA_RE.search(node.value):
                _emit(
                    lineno, "target_eta", "target_eta",
                    f"heuristic TARGET_ETA multiplier string {node.value!r} forbidden in {top}",
                )
        for field in ("id", "name", "attr", "arg"):
            val = getattr(node, field, None)
            if not isinstance(val, str) or not val:
                continue
            if _AG013_SUFFIX_TABLE_RE.match(val):
                _emit(
                    lineno, "suffix_table", val,
                    f"static op-suffix table {val!r} forbidden in {top}; use typed OpSpec traits/metadata",
                )
            elif _AG013_TARGET_ETA_RE.search(val):
                _emit(
                    lineno, "target_eta", val,
                    f"heuristic TARGET_ETA multiplier identifier {val!r} forbidden in {top}",
                )
            else:
                model_tok = _ag013_match_model_token(val)
                if model_tok is not None:
                    _emit(
                        lineno, "model_identifier", val,
                        f"hardcoded model-specific identifier {val!r} ({model_tok}) forbidden in {top}",
                    )
    return violations


def _ag014_manifest_for_revision(root: Path, revision: str | None) -> list[Violation]:
    manifest_text: str | None = None
    if revision is not None:
        candidates = ("mindie_agent/sim/_data/stacks/vllm_ascend.json",
                      "src/mindie_sim/stacks/vllm_ascend/manifest.json")
        for manifest_rel in candidates:
            try:
                manifest_text = _git(root, "show", f"{revision}:{manifest_rel}")
                break
            except RuntimeError:
                manifest_text = None
    if revision is None or manifest_text is not None:
        return check_ag014_manifest(root, manifest_text=manifest_text)
    return []


def scan_ag014(
    root: Path, /, *, revision: str | None = None,
) -> tuple[Violation, ...]:
    """Scan executable ``mindie_agent/sim/**/*.py`` and ``manifest.json`` for AG014 model-name branches."""
    violations: list[Violation] = []
    files = _enumerate_py_files(root, revision=revision)
    for (rel, _), tree in _parse_governed_files(root, files):
        if tree is None:
            continue
        violations.extend(_check_ag014_zero_model_name_branches(rel, tree))
    violations.extend(_ag014_manifest_for_revision(root, revision))
    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return tuple(violations)


def _is_private_module_segment(segment: str) -> bool:
    return segment.startswith("_") and not (segment.startswith("__") and segment.endswith("__"))


def _tracked_module_parts(rels: Sequence[PurePosixPath]) -> frozenset[tuple[str, ...]]:
    tracked: set[tuple[str, ...]] = set()
    for rel in rels:
        parts = tuple(rel.with_suffix("").parts)
        if parts[:2] != SIM_PARTS:
            continue
        mod = parts[:-1] if parts[-1] == "__init__" else parts
        if mod:
            tracked.add(mod)
        for idx in range(1, len(mod)):
            tracked.add(mod[:idx])
    return frozenset(tracked)


def _private_module_targets(
    parts: tuple[str, ...], tracked_modules: frozenset[tuple[str, ...]],
) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    if parts[:2] != SIM_PARTS:
        return ()
    hits: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for idx in range(1, len(parts)):
        if _is_private_module_segment(parts[idx]):
            prefix = parts[: idx + 1]
            if prefix in tracked_modules:
                hits.append((parts[:idx], prefix))
    return tuple(hits)


def _check_ag016_private_module_encapsulation(
    rel: PurePosixPath,
    tree: ast.Module,
    get_parents: Callable[[], dict[ast.AST, ast.AST]],
    tracked_modules: frozenset[tuple[str, ...]],
) -> list[Violation]:
    """Ban cross-subpackage imports of private ``_*.py`` modules (zero allowlist)."""
    src_pkg = _package_parts(rel)
    violations: list[Violation] = []
    seen: set[tuple[int, tuple[str, ...]]] = set()

    def check_target(parts: tuple[str, ...], node: ast.AST) -> bool:
        for target_pkg, target_mod in _private_module_targets(parts, tracked_modules):
            if src_pkg == target_pkg or src_pkg[: len(target_mod)] == target_mod:
                continue
            lineno = int(getattr(node, "lineno", 1))
            key = (lineno, target_mod)
            if key not in seen:
                seen.add(key)
                scope = _enclosing_symbol(node, get_parents())
                raw_fp = f"AG016|{rel.as_posix()}|{scope}|{'.'.join(target_mod)}|{ast.dump(node, include_attributes=False)}"
                fp = hashlib.sha256(raw_fp.encode("utf-8")).hexdigest()[:FINGERPRINT_HEX_LEN]
                msg = (
                    f"cross-subpackage import of private module {'.'.join(target_mod)!r} "
                    f"from package {'.'.join(src_pkg)!r} is forbidden; import via public package API"
                )
                violations.append(Violation("AG016", rel, lineno, fp, msg))
            return True
        return False

    for node in _import_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_target(tuple(alias.name.split(".")), node)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(rel, node.module, node.level)
            if not check_target(base, node):
                for alias in node.names:
                    if alias.name != "*":
                        check_target(base + (alias.name,), node)
    return violations


def scan_ag016(
    root: Path, /, *, revision: str | None = None,
) -> tuple[Violation, ...]:
    """Scan ``mindie_agent/sim/**/*.py`` for AG016 cross-subpackage private module imports."""
    files = _enumerate_py_files(root, revision=revision)
    tracked_modules = _tracked_module_parts([rel for rel, _ in files])
    violations: list[Violation] = []
    for (rel, _), tree in _parse_governed_files(root, files):
        if tree is None:
            continue
        get_parents = cache(partial(_parents, tree))
        violations.extend(
            _check_ag016_private_module_encapsulation(rel, tree, get_parents, tracked_modules)
        )
    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return tuple(violations)


_AG017_PERMANENT_FRONTEND_PREFIXES: tuple[str, ...] = (
    "mindie_agent/sim/spec/",
    "mindie_agent/sim/resolve/",
    "mindie_agent/sim/frontend/",
    "mindie_agent/sim/explain/",
    "mindie_agent/sim/agent/",
)
_AG017_CONSTRAINED_FRONTEND_PREFIXES: tuple[str, ...] = (
    "mindie_agent/sim/spec/",
    "mindie_agent/sim/frontend/",
    "mindie_agent/sim/explain/",
    "mindie_agent/sim/agent/",
)
_AG017_ALLOWED_PREFIXES: tuple[str, ...] = (
    "mindie_agent/sim/resolve/",
)
_AG017_ALLOWED_FILES: frozenset[str] = frozenset()


def _check_ag017_single_lowering_plan_owner(
    rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]],
) -> list[Violation]:
    """Enforce Pass 1 AST firewall: only resolve/ (and pre-removal stacks/) may build/select StackLoweringPlan.

    Constrained clean-sheet paths ``mindie_agent/sim/{spec,frontend,explain,agent}/``
    must route stack lowering resolution through ``mindie_agent.sim.resolve``;
    no non-existent temporary prefixes are allowlisted.
    """
    pos = rel.as_posix()
    if pos.startswith(_AG017_ALLOWED_PREFIXES) or pos in _AG017_ALLOWED_FILES:
        return []
    plan_aliases: set[str] = {"StackLoweringPlan"}
    select_aliases: set[str] = {"select_lowering_plan"}
    for node in _import_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "StackLoweringPlan":
                    plan_aliases.add(alias.asname or alias.name)
                elif alias.name == "select_lowering_plan":
                    select_aliases.add(alias.asname or alias.name)
    violations: list[Violation] = []
    for node in _nodes_of_types(tree, (ast.Call,)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        hit: str | None = None
        if isinstance(func, ast.Name):
            if func.id in plan_aliases:
                hit = f"StackLoweringPlan(...) construction via {func.id!r}"
            elif func.id in select_aliases:
                hit = f"select_lowering_plan(...) call via {func.id!r}"
        elif isinstance(func, ast.Attribute):
            if func.attr == "StackLoweringPlan":
                hit = "StackLoweringPlan(...) construction"
            elif func.attr == "select_lowering_plan":
                hit = ".select_lowering_plan(...) call"
        if hit is not None:
            fp = _fingerprint("AG017", rel, _enclosing_symbol(node, get_parents()), node)
            if pos.startswith(_AG017_CONSTRAINED_FRONTEND_PREFIXES):
                msg = (
                    f"forbidden {hit} in clean-sheet layer {pos!r}; only mindie_agent/sim/resolve/ "
                    "may build/select StackLoweringPlan"
                )
            else:
                msg = (
                    f"forbidden {hit} outside mindie_agent/sim/resolve/; "
                    "route stack lowering resolution via mindie_agent.sim.resolve"
                )
            violations.append(Violation("AG017", rel, int(getattr(node, "lineno", 1)), fp, msg))
    return violations


_AG018_EXPORT_PREFIX = "mindie_agent/sim/export/"
_AG018_FORBIDDEN_EXPORT_PREFIXES: tuple[str, ...] = (
    'mindie_agent.sim.prediction.spine',
    'mindie_agent.sim.stacks',
    'mindie_agent.sim.modeling',
    'mindie_agent.sim.sweep',
    'mindie_agent.sim.api',
    'mindie_agent.sim.reporting',
)


def _ag018_matches_forbidden(module_name: str) -> str | None:
    for prefix in _AG018_FORBIDDEN_EXPORT_PREFIXES:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return prefix
    return None


def _check_ag018_export_import_firewall(
    rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]],
) -> list[Violation]:
    """Enforce Pass 2 AST firewall: mindie_agent/sim/export/** must never import spine/stacks/modeling/sweep/api/reporting."""
    pos = rel.as_posix()
    if not pos.startswith(_AG018_EXPORT_PREFIX):
        return []
    str_consts = _module_string_constants(tree)
    importlib_aliases: set[str] = set()
    dynamic_import_names: set[str] = {"__import__"}
    violations: list[Violation] = []

    def _emit(node: ast.AST, detail: str) -> None:
        fp = _fingerprint("AG018", rel, _enclosing_symbol(node, get_parents()), node)
        msg = (
            f"forbidden export-layer import ({detail}); mindie_agent/sim/export/** must remain pure "
            "read-only and never import prediction.spine, stacks, modeling, sweep, api, or reporting"
        )
        violations.append(Violation("AG018", rel, int(getattr(node, "lineno", 1)), fp, msg))

    for node in _nodes_of_types(tree, (ast.Import, ast.ImportFrom, ast.Call)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or "importlib")
                hit = _ag018_matches_forbidden(alias.name)
                if hit is not None:
                    _emit(node, f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            base_parts = _resolve_import_from(rel, node.module, node.level)
            base_mod = ".".join(base_parts)
            if base_mod == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        dynamic_import_names.add(alias.asname or "import_module")
            hit = _ag018_matches_forbidden(base_mod)
            if hit is not None:
                _emit(node, f"from {base_mod} import ...")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                full_mod = f"{base_mod}.{alias.name}" if base_mod else alias.name
                if _ag018_matches_forbidden(full_mod) is not None:
                    _emit(node, f"from {base_mod} import {alias.name}")
        elif isinstance(node, ast.Call):
            is_dyn = False
            if isinstance(node.func, ast.Name) and node.func.id in dynamic_import_names or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in importlib_aliases
            ):
                is_dyn = True
            if not is_dyn:
                continue
            if not node.args:
                _emit(node, "dynamic import with missing target")
                continue
            folded = _fold_string(node.args[0], str_consts)
            if folded is None:
                _emit(node, "opaque dynamic import forbidden inside mindie_agent/sim/export/**")
                continue
            if folded.startswith("."):
                pkg_kw = next((kw.value for kw in node.keywords if kw.arg == "package"), None)
                pkg_str = _fold_string(pkg_kw, str_consts) if pkg_kw is not None else None
                if pkg_str is None:
                    _emit(node, f"relative dynamic import {folded!r} without static package")
                    continue
                dots = len(folded) - len(folded.lstrip("."))
                rem = folded.lstrip(".")
                pkg_parts = pkg_str.split(".")
                trim = dots - 1
                base_p = pkg_parts[: len(pkg_parts) - trim] if trim > 0 else pkg_parts
                resolved = ".".join((*base_p, rem)) if rem else ".".join(base_p)
            else:
                resolved = folded
            if _ag018_matches_forbidden(resolved) is not None:
                _emit(node, f"dynamic import {resolved!r}")
    return violations


_AG019_CANONICAL_OWNER = "mindie_agent/sim/primitives/schema.py"
_AG019_FORBIDDEN_CLASS_RE = re.compile(
    r"^(?:_?(?:Primitive|Hardware|Device|Upper|Certified)?Capacity"
    r"(?:Table|Entry|Provider|Spec|Map|Registry|Like)"
    r"|_?UpperCapacity\w*"
    r"|_?Primitive(?:Rate|Capacity)\w*)$",
    re.IGNORECASE,
)
_AG019_FORBIDDEN_METHOD_NAMES = frozenset({
    "upper_capacity", "upper_capacity_per_second", "certified_upper_capacity",
})
_AG019_FORBIDDEN_ALIAS_NAMES = frozenset({
    "CapacityTable", "_CAPACITY_UNIT_SCALE", "normalize_capacity_per_second",
    "_normalize_capacity_per_second", "_provider_capacity_per_second",
})


def _check_ag019_single_primitive_table_owner(
    rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]],
) -> list[Violation]:
    """Enforce Pass 3 AST firewall: forbid parallel primitive capacity table structs outside primitives/schema.py."""
    if rel.as_posix() == _AG019_CANONICAL_OWNER:
        return []
    violations: list[Violation] = []

    def _emit(node: ast.AST, detail: str) -> None:
        fp = _fingerprint("AG019", rel, _enclosing_symbol(node, get_parents()), node)
        msg = (
            f"parallel primitive capacity table definition ({detail}) forbidden outside "
            f"{_AG019_CANONICAL_OWNER}; consume canonical PrimitiveTable directly"
        )
        violations.append(Violation("AG019", rel, int(getattr(node, "lineno", 1)), fp, msg))

    for node in _definition_nodes(tree):
        if isinstance(node, ast.ClassDef):
            if _AG019_FORBIDDEN_CLASS_RE.match(node.name):
                _emit(node, f"class {node.name}")
                continue
            methods = {
                st.name for st in node.body
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            fields: set[str] = set()
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    fields.add(st.target.id)
                elif isinstance(st, ast.Assign):
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name):
                            fields.add(tgt.id)
            if (
                (methods & _AG019_FORBIDDEN_METHOD_NAMES)
                or "certified_upper_capacity" in fields
                or {"sim_rate_p50", "primitive_id"} <= fields
            ):
                _emit(node, f"structural capacity struct class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _AG019_FORBIDDEN_ALIAS_NAMES:
            _emit(node, f"def {node.name}")
    for stmt in tree.body:
        targets: list[str] = []
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias) and isinstance(stmt.name, ast.Name):
            targets = [stmt.name.id]
        for name in targets:
            if name in _AG019_FORBIDDEN_ALIAS_NAMES:
                _emit(stmt, f"alias {name}")
    return violations


_AG020_FORBIDDEN_MODULES = tuple(
    f"mindie_agent.sim.{retired}" for retired in ("rewrite", "optimization", "templates")
)
_AG020_FORBIDDEN_SYMBOLS: frozenset[str] = frozenset({
    "select_catlass_candidates",
    "select_dsl_candidates",
    "_dsl_proposals",
    "_catlass_proposals",
    "_infer_flash_kda_problem",
    "_infer_dsl_problem",
    "_DSL_RECIPE_ALIAS",
})
_AG020_FORBIDDEN_DEF_RE = re.compile(
    r"^_?(?:discover_algebraic_rewrites\w*|match_law\d+\w*|"
    r"locate_moe_dispatch_combine_frame|"
    r"discover_(?:gmm_act|ub_chains|law\d+)_\w*|"
    r"rerun_canonical_law_abi_query)$",
)
_AG020_FORBIDDEN_CONST_RE = re.compile(
    r"^_?(?:NONLINEAR_RECIPE_TOKENS|VIEW_RECIPE_TOKENS|TYPED_MLA_ROLE_MAP|"
    r"RECIPE_PATTERN_TOKENS|SEMANTIC_.*FLOPS?.*)$",
)
_AG020_SEMANTIC_RECIPE_TOKENS: frozenset[str] = frozenset({
    "megamoe", "mla_prolog", "flash_mla", "flash_kda", "recover_ssm",
    "l2norm", "norm_gate", "swiglu", "rmsnorm", "qkv", "gate_up",
    "all2all", "dispatch_ffn_combine", "mc2", "gmm",
})
_AG020_MODELING_PREFIX = "mindie_agent/sim/modeling/"
_AG020_ABI_REGISTRY_MOD = 'mindie_agent.sim.backends.abi_registry'
_AG020_ABI_REGISTRY_SYMS: frozenset[str] = frozenset({
    "ProbedAbiRegistry",
    "default_abi_registry",
})
_AG020_STR_TRANSFORMS: frozenset[str] = frozenset({
    "lower", "upper", "strip", "lstrip", "rstrip", "casefold",
})
_AG020_RE_METHODS: frozenset[str] = frozenset({"search", "match", "fullmatch"})
_ZERO_ALLOWLIST_RULES: frozenset[str] = frozenset({
    "AG014", "AG016", "AG017", "AG018", "AG019", "AG020",
    "AG021-INH", "AG022", "AG023", "AG024", "AG025", "AG026", "AG027",
})


def _ag020_mod_matches(module_name: str, prefixes: tuple[str, ...]) -> str | None:
    for prefix in prefixes:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return prefix
    return None


def _ag020_dynamic_import_target(
    node: ast.Call,
    str_consts: Mapping[str, str],
    importlib_aliases: set[str],
    dynamic_import_names: set[str],
) -> str | None:
    is_dyn = (
        (isinstance(node.func, ast.Name) and node.func.id in dynamic_import_names)
        or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in importlib_aliases
        )
    )
    if not is_dyn or not node.args:
        return None
    folded = _fold_string(node.args[0], str_consts)
    if folded is None:
        return None
    if not folded.startswith("."):
        return folded
    pkg_kw = next((kw.value for kw in node.keywords if kw.arg == "package"), None)
    pkg_str = _fold_string(pkg_kw, str_consts) if pkg_kw is not None else None
    if pkg_str is None:
        return None
    dots = len(folded) - len(folded.lstrip("."))
    rem = folded.lstrip(".")
    pkg_parts = pkg_str.split(".")
    trim = dots - 1
    base_p = pkg_parts[: len(pkg_parts) - trim] if trim > 0 else pkg_parts
    return ".".join((*base_p, rem)) if rem else ".".join(base_p)


def _ag020_collect_import_helpers(
    rel: PurePosixPath, tree: ast.Module,
) -> tuple[set[str], set[str], set[str], set[str]]:
    importlib_aliases: set[str] = set()
    dynamic_import_names: set[str] = {"__import__"}
    re_aliases: set[str] = set()
    re_func_names: set[str] = set()
    for node in _import_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or "importlib")
                elif alias.name == "re":
                    re_aliases.add(alias.asname or "re")
        elif isinstance(node, ast.ImportFrom):
            base_mod = ".".join(_resolve_import_from(rel, node.module, node.level))
            if base_mod == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        dynamic_import_names.add(alias.asname or "import_module")
            elif base_mod == "re":
                for alias in node.names:
                    if alias.name in _AG020_RE_METHODS or alias.name == "compile":
                        re_func_names.add(alias.asname or alias.name)
    return importlib_aliases, dynamic_import_names, re_aliases, re_func_names


_AST_TYPE_ALIAS = getattr(ast, "TypeAlias", None)
_AG020_ASSIGN_TYPES = {ast.Assign, ast.AnnAssign, _AST_TYPE_ALIAS}


def _ag020_extract_assign_names(stmt: ast.AST) -> list[str]:
    if isinstance(stmt, ast.Assign):
        return [t.id for t in stmt.targets if isinstance(t, ast.Name)]
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return [stmt.target.id]
    if type(stmt) is _AST_TYPE_ALIAS and isinstance(stmt.name, ast.Name):
        return [stmt.name.id]
    return []


def _ag020_extract_str_collection(
    expr: ast.AST, str_consts: Mapping[str, str],
) -> tuple[str, ...] | None:
    target = expr
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in {"frozenset", "set", "tuple", "list"}
        and len(expr.args) == 1
    ):
        target = expr.args[0]
    if isinstance(target, (ast.Tuple, ast.List, ast.Set)):
        vals: list[str] = []
        for elt in target.elts:
            s = _fold_string(elt, str_consts)
            if s is not None:
                vals.append(s)
        return tuple(vals)
    return None


def _ag020_module_str_collections(
    tree: ast.Module, str_consts: Mapping[str, str],
) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for stmt in tree.body:
        val: ast.AST | None = None
        names: list[str] = []
        if isinstance(stmt, ast.Assign):
            val = stmt.value
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            val = stmt.value
            names = [stmt.target.id]
        if val is None or not names:
            continue
        coll = _ag020_extract_str_collection(val, str_consts)
        if coll:
            for name in names:
                out[name] = coll
    return out


def _ag020_matching_tokens(
    expr: ast.AST,
    str_consts: Mapping[str, str],
    str_collections: Mapping[str, tuple[str, ...]],
) -> list[str]:
    strings: list[str] = []
    single = _fold_string(expr, str_consts)
    if single is not None:
        strings.append(single)
    elif isinstance(expr, ast.Name) and expr.id in str_collections:
        strings.extend(str_collections[expr.id])
    else:
        coll = _ag020_extract_str_collection(expr, str_consts)
        if coll:
            strings.extend(coll)
    hits: list[str] = []
    for raw in strings:
        low = raw.lower()
        for tok in _AG020_SEMANTIC_RECIPE_TOKENS:
            if tok in low and tok not in hits:
                hits.append(tok)
    return hits


def _ag020_is_recipe_expr(
    expr: ast.AST, recipe_vars: set[str], str_consts: Mapping[str, str],
) -> bool:
    if isinstance(expr, ast.Attribute) and expr.attr == "recipe":
        return True
    if isinstance(expr, ast.Name) and expr.id in recipe_vars:
        return True
    if isinstance(expr, ast.Call):
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _AG020_STR_TRANSFORMS
            and _ag020_is_recipe_expr(expr.func.value, recipe_vars, str_consts)
        ):
            return True
        if isinstance(expr.func, ast.Name) and expr.func.id == "str" and expr.args:
            return _ag020_is_recipe_expr(expr.args[0], recipe_vars, str_consts)
        if isinstance(expr.func, ast.Name) and expr.func.id == "getattr" and len(expr.args) >= 2:
            return _fold_string(expr.args[1], str_consts) == "recipe"
    if isinstance(expr, ast.BoolOp):
        return any(_ag020_is_recipe_expr(v, recipe_vars, str_consts) for v in expr.values)
    if isinstance(expr, ast.IfExp):
        return (
            _ag020_is_recipe_expr(expr.body, recipe_vars, str_consts)
            or _ag020_is_recipe_expr(expr.orelse, recipe_vars, str_consts)
        )
    return False


def _ag020_iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nodes.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return nodes


def _ag020_check_a(
    rel: PurePosixPath,
    tree: ast.Module,
    str_consts: Mapping[str, str],
    importlib_aliases: set[str],
    dynamic_import_names: set[str],
    emit: Callable[[ast.AST, str], None],
) -> None:
    for node in _nodes_of_types(tree, AG020_A_NODE_TYPES):
        kind = type(node)
        if kind is ast.Import:
            for alias in node.names:
                if _ag020_mod_matches(alias.name, _AG020_FORBIDDEN_MODULES) is not None:
                    emit(node, f"AG020-A forbidden import {alias.name}")
        elif kind is ast.ImportFrom:
            base_mod = ".".join(_resolve_import_from(rel, node.module, node.level))
            if _ag020_mod_matches(base_mod, _AG020_FORBIDDEN_MODULES) is not None:
                emit(node, f"AG020-A forbidden import from {base_mod}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                full_mod = f"{base_mod}.{alias.name}" if base_mod else alias.name
                if _ag020_mod_matches(full_mod, _AG020_FORBIDDEN_MODULES) is not None:
                    emit(node, f"AG020-A forbidden import {full_mod}")
                elif (
                    alias.name in _AG020_FORBIDDEN_SYMBOLS
                    or _AG020_FORBIDDEN_DEF_RE.match(alias.name)
                    or _AG020_FORBIDDEN_CONST_RE.match(alias.name)
                ):
                    emit(node, f"AG020-A forbidden reverse-guessing import {alias.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _AG020_FORBIDDEN_SYMBOLS or _AG020_FORBIDDEN_DEF_RE.match(node.name):
                emit(node, f"AG020-A forbidden reverse-guessing def {node.name}")
        elif kind is ast.Attribute and node.attr in _AG020_FORBIDDEN_SYMBOLS:
            emit(node, f"AG020-A forbidden reverse-guessing symbol .{node.attr}")
        elif kind is ast.Call:
            dyn = _ag020_dynamic_import_target(node, str_consts, importlib_aliases, dynamic_import_names)
            if dyn is not None and _ag020_mod_matches(dyn, _AG020_FORBIDDEN_MODULES) is not None:
                emit(node, f"AG020-A forbidden dynamic import {dyn!r}")
        elif kind in _AG020_ASSIGN_TYPES:
            for name in _ag020_extract_assign_names(node):
                if name in _AG020_FORBIDDEN_SYMBOLS or _AG020_FORBIDDEN_CONST_RE.match(name):
                    emit(node, f"AG020-A forbidden constant {name}")


def _ag020_check_b(
    rel: PurePosixPath,
    tree: ast.Module,
    str_consts: Mapping[str, str],
    re_aliases: set[str],
    re_func_names: set[str],
    emit: Callable[[ast.AST, str], None],
) -> None:
    pos = rel.as_posix()
    if not pos.startswith(_AG020_MODELING_PREFIX):
        return
    str_collections = _ag020_module_str_collections(tree, str_consts)
    compiled_re_tokens: dict[str, list[str]] = {}
    for stmt in tree.body:
        names = _ag020_extract_assign_names(stmt)
        val = getattr(stmt, "value", None)
        if not names or not isinstance(val, ast.Call) or not val.args:
            continue
        is_compile = (
            (isinstance(val.func, ast.Attribute) and val.func.attr == "compile"
             and isinstance(val.func.value, ast.Name) and val.func.value.id in re_aliases)
            or (isinstance(val.func, ast.Name) and val.func.id in re_func_names and val.func.id == "compile")
        )
        if is_compile:
            toks = _ag020_matching_tokens(val.args[0], str_consts, str_collections)
            if toks:
                for name in names:
                    compiled_re_tokens[name] = toks

    for scope in chain((tree,), _definition_nodes(tree)):
        scope_nodes = _ag020_iter_scope_nodes(scope)
        recipe_vars: set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in scope_nodes:
                val = getattr(node, "value", None)
                if val is None:
                    continue
                if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                    names = [node.target.id]
                else:
                    names = _ag020_extract_assign_names(node)
                if names and _ag020_is_recipe_expr(val, recipe_vars, str_consts):
                    for name in names:
                        if name not in recipe_vars:
                            recipe_vars.add(name)
                            changed = True
        for node in scope_nodes:
            if isinstance(node, ast.Compare):
                prev = node.left
                for op, comp in zip(node.ops, node.comparators, strict=True):
                    if isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)):
                        left_r = _ag020_is_recipe_expr(prev, recipe_vars, str_consts)
                        right_r = _ag020_is_recipe_expr(comp, recipe_vars, str_consts)
                        toks = (
                            _ag020_matching_tokens(comp, str_consts, str_collections)
                            if left_r else (
                                _ag020_matching_tokens(prev, str_consts, str_collections)
                                if right_r else []
                            )
                        )
                        if toks:
                            emit(node, f"AG020-B .recipe semantic compare ({', '.join(sorted(toks))})")
                    prev = comp
            elif isinstance(node, ast.Call):
                fn = node.func
                if (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in {"startswith", "endswith"}
                    and node.args
                    and _ag020_is_recipe_expr(fn.value, recipe_vars, str_consts)
                ):
                    toks = _ag020_matching_tokens(node.args[0], str_consts, str_collections)
                    if toks:
                        emit(node, f"AG020-B .recipe.{fn.attr} semantic match ({', '.join(sorted(toks))})")
                elif (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in _AG020_RE_METHODS
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in re_aliases
                    and len(node.args) >= 2
                    and _ag020_is_recipe_expr(node.args[1], recipe_vars, str_consts)
                ):
                    toks = _ag020_matching_tokens(node.args[0], str_consts, str_collections)
                    if toks:
                        emit(node, f"AG020-B re.{fn.attr} on .recipe ({', '.join(sorted(toks))})")
                elif (
                    isinstance(fn, ast.Name)
                    and fn.id in re_func_names
                    and fn.id in _AG020_RE_METHODS
                    and len(node.args) >= 2
                    and _ag020_is_recipe_expr(node.args[1], recipe_vars, str_consts)
                ):
                    toks = _ag020_matching_tokens(node.args[0], str_consts, str_collections)
                    if toks:
                        emit(node, f"AG020-B re.{fn.id} on .recipe ({', '.join(sorted(toks))})")
                elif (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in _AG020_RE_METHODS
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in compiled_re_tokens
                    and node.args
                    and _ag020_is_recipe_expr(node.args[0], recipe_vars, str_consts)
                ):
                    toks = compiled_re_tokens[fn.value.id]
                    emit(node, f"AG020-B compiled regex.{fn.attr} on .recipe ({', '.join(sorted(toks))})")


def _ag020_check_c(
    rel: PurePosixPath,
    tree: ast.Module,
    str_consts: Mapping[str, str],
    importlib_aliases: set[str],
    dynamic_import_names: set[str],
    emit: Callable[[ast.AST, str], None],
) -> None:
    pos = rel.as_posix()
    if not pos.startswith(_AG020_MODELING_PREFIX):
        return
    abi_mods = (_AG020_ABI_REGISTRY_MOD,)
    for node in _nodes_of_types(tree, (ast.Import, ast.ImportFrom, ast.Call)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _ag020_mod_matches(alias.name, abi_mods) is not None:
                    emit(node, f"AG020-C forbidden abi_registry import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            base_mod = ".".join(_resolve_import_from(rel, node.module, node.level))
            if _ag020_mod_matches(base_mod, abi_mods) is not None:
                emit(node, f"AG020-C forbidden abi_registry import from {base_mod}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                full_mod = f"{base_mod}.{alias.name}" if base_mod else alias.name
                if (
                    _ag020_mod_matches(full_mod, abi_mods) is not None
                    or alias.name in _AG020_ABI_REGISTRY_SYMS
                ):
                    emit(node, f"AG020-C forbidden abi_registry import {full_mod}")
        elif isinstance(node, ast.Call):
            dyn = _ag020_dynamic_import_target(node, str_consts, importlib_aliases, dynamic_import_names)
            if dyn is not None and _ag020_mod_matches(dyn, abi_mods) is not None:
                emit(node, f"AG020-C forbidden dynamic abi_registry import {dyn!r}")


def _check_ag020_no_reverse_pattern_guessing(
    rel: PurePosixPath, tree: ast.Module, get_parents: Callable[[], dict[ast.AST, ast.AST]],
) -> list[Violation]:
    """Enforce Pass 4 permanent zero-allowlist AST & import firewall (AG020-A/B/C)."""
    str_consts = _module_string_constants(tree)
    importlib_aliases, dynamic_import_names, re_aliases, re_func_names = (
        _ag020_collect_import_helpers(rel, tree)
    )
    violations: list[Violation] = []

    def _emit(node: ast.AST, detail: str) -> None:
        fp = _fingerprint("AG020", rel, _enclosing_symbol(node, get_parents()), node)
        msg = (
            f"Pass 4 firewall violation ({detail}); consume forward SemanticRegion "
            "and the physical execution recorded by the Engine"
        )
        violations.append(Violation("AG020", rel, int(getattr(node, "lineno", 1)), fp, msg))

    _ag020_check_a(rel, tree, str_consts, importlib_aliases, dynamic_import_names, _emit)
    _ag020_check_b(rel, tree, str_consts, re_aliases, re_func_names, _emit)
    _ag020_check_c(rel, tree, str_consts, importlib_aliases, dynamic_import_names, _emit)
    return violations


def scan_ag020(
    root: Path, /, *, revision: str | None = None,
) -> tuple[Violation, ...]:
    """Scan ``mindie_agent/sim/**/*.py`` for AG020 reverse pattern-guessing & ABI firewall violations."""
    violations: list[Violation] = []
    files = _enumerate_py_files(root, revision=revision)
    for (rel, _), tree in _parse_governed_files(root, files):
        if tree is None:
            continue
        violations.extend(_check_ag020_no_reverse_pattern_guessing(rel, tree, cache(partial(_parents, tree))))
    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return tuple(violations)


def _fork_worker_count(item_count: int) -> int:
    if item_count < 64 or os.name != "posix" or threading.active_count() > 1:
        return 1
    if os.environ.get("MINDIE_CI_SERIAL") == "1":
        return 1
    if "fork" not in multiprocessing.get_all_start_methods():
        return 1
    return min(16, max(1, os.cpu_count() or 1))


_FORK_SCAN_REPO_STATE: tuple[
    list[tuple[PurePosixPath, ast.Module]],
    dict[PurePosixPath, str],
    frozenset[tuple[str, ...]],
    Path | None,
    Mapping[str, Path] | None,
    bool,
] | None = None


def _scan_repo_chunk(indices: list[int]) -> list[Violation]:
    assert _FORK_SCAN_REPO_STATE is not None
    parsed_files, texts, tracked_modules, refs_root, repo_map, include_ag014 = _FORK_SCAN_REPO_STATE
    out: list[Violation] = []
    for idx in indices:
        rel, tree = parsed_files[idx]
        text = texts[rel]
        get_parents = cache(partial(_parents, tree))
        out.extend(_check_ag002(rel, tree, get_parents))
        out.extend(_check_ag003_ag004(rel, tree, get_parents))
        out.extend(_check_ag005(rel, text, tree, refs_root=refs_root, repo_map=repo_map))
        out.extend(_check_ag006_flat_prediction(rel, tree))
        out.extend(_check_ag007(rel, tree))
        out.extend(_check_ag008_module(rel, text, tree, CANONICAL_CONCEPT_OWNERS))
        out.extend(_check_ag009_silent_physical_defaults(rel, tree))
        out.extend(_check_ag010_layer_dag(rel, tree))
        out.extend(_check_ag013_anti_hardcoding(rel, tree, get_parents))
        out.extend(_check_ag016_private_module_encapsulation(rel, tree, get_parents, tracked_modules))
        out.extend(_check_ag017_single_lowering_plan_owner(rel, tree, get_parents))
        out.extend(_check_ag018_export_import_firewall(rel, tree, get_parents))
        out.extend(_check_ag019_single_primitive_table_owner(rel, tree, get_parents))
        out.extend(_check_ag020_no_reverse_pattern_guessing(rel, tree, get_parents))
        if include_ag014:
            out.extend(_check_ag014_zero_model_name_branches(rel, tree))
    return out


def scan_repository(
    root: Path, /, *, revision: str | None = None,
    refs_root: Path | None = None, repo_map: Mapping[str, Path] | None = None,
    include_ag014: bool = True,
) -> tuple[Violation, ...]:
    """Return the sorted static findings under ``mindie_agent/sim/**/*.py``."""
    global _FORK_SCAN_REPO_STATE
    _assert_zero_upward_waivers()
    violations: list[Violation] = []
    files = _enumerate_py_files(root, revision=revision)
    tracked_modules = _tracked_module_parts([rel for rel, _ in files])
    parsed_files: list[tuple[PurePosixPath, ast.Module]] = []
    texts: dict[PurePosixPath, str] = {}
    for (rel, text), tree in _parse_governed_files(root, files):
        texts[rel] = text
        violations.extend(_check_ag001(rel))
        if tree is None:
            try:
                tree = ast.parse(text, filename=rel.as_posix())
            except SyntaxError as exc:
                violations.append(Violation(
                    "AG005", rel, int(exc.lineno or 1),
                    f"AG005:{rel.as_posix()}:syntax_error", f"syntax_error:{exc.msg}",
                ))
                continue
        parsed_files.append((rel, tree))
    workers = _fork_worker_count(len(parsed_files))
    prev_state = _FORK_SCAN_REPO_STATE
    _FORK_SCAN_REPO_STATE = (parsed_files, texts, tracked_modules, refs_root, repo_map, include_ag014)
    try:
        if workers > 1:
            n_files = len(parsed_files)
            chunks = [list(range(idx, n_files, workers)) for idx in range(workers)]
            chunks = [chunk for chunk in chunks if chunk]
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as pool:
                for chunk_violations in pool.map(_scan_repo_chunk, chunks):
                    violations.extend(chunk_violations)
        else:
            violations.extend(_scan_repo_chunk(list(range(len(parsed_files)))))
    finally:
        _FORK_SCAN_REPO_STATE = prev_state
    violations.extend(_check_ag008_repo_bounds([rel for rel, _ in files], texts=texts))
    violations.extend(_check_ag010_package_sccs(parsed_files))
    violations.extend(_check_ag011_operator_reachability(parsed_files))
    violations.extend(check_ag015(
        root, revision=revision, require_manifest=False,
        preparsed_py=dict(parsed_files), preloaded_texts=texts,
    ))
    if include_ag014:
        violations.extend(_ag014_manifest_for_revision(root, revision))
    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return tuple(violations)


def filter_allowlisted(violations: Sequence[Violation], /) -> tuple[Violation, ...]:
    """Drop only tracked pre-Stage-3 legacy violations; never waive governed operators or AG014..AG020."""
    kept: list[Violation] = []
    for item in violations:
        in_pkg, _family, _fname = _is_governed_family_path(item.path)
        if (
            in_pkg
            or item.rule in _ZERO_ALLOWLIST_RULES
            or item.rule.startswith("AG015")
            or item.rule not in LEGACY_ALLOWLIST.get(item.path.as_posix(), frozenset())
        ):
            kept.append(item)
    return tuple(kept)


def new_violations(
    current: Sequence[Violation], baseline: Sequence[Violation], /
) -> tuple[Violation, ...]:
    """Multiset differential subtraction preserving governed-package and AG014..AG020 strictness."""
    remaining: Counter[tuple[str, str, str]] = Counter(
        (v.rule, v.path.as_posix(), v.fingerprint) for v in baseline
    )
    added: list[Violation] = []
    for item in current:
        in_pkg, _family, _fname = _is_governed_family_path(item.path)
        if in_pkg or item.rule in _ZERO_ALLOWLIST_RULES or item.rule.startswith("AG015"):
            added.append(item)
            continue
        key = (item.rule, item.path.as_posix(), item.fingerprint)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            added.append(item)
    return tuple(added)


def _strict_task_worker(kind: str, root: Path, conn: object) -> None:
    try:
        if kind == "runtime":
            payload: object = scan_runtime(root)
        elif kind == "ag012":
            payload = tuple(check_ag012(root))
        elif kind == "ratchet":
            payload = tuple(check_ratchet_gates(root))
        else:
            payload = audit_ag021(root)
        conn.send(("ok", payload))
    except RuntimeError as exc:
        conn.send(("err", str(exc)))
    finally:
        conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--base", default=None, help="git base ref for differential scan")
    parser.add_argument("--strict", action="store_true", help="run live checks and ignore legacy allowlist")
    parser.add_argument(
        "--strict-ag014",
        action="store_true",
        help="compatibility no-op; AG014 zero model-name branching is enforced unconditionally by default",
    )
    parser.add_argument("--refs-root", default=None, help="local upstream repos root for SHA-256 check")
    parser.add_argument(
        "--repo-map",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="explicit upstream repo mapping overriding --refs-root (repeatable)",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    refs_root = Path(args.refs_root).resolve() if args.refs_root else None
    try:
        repo_map = _parse_repo_map(args.repo_map)
        parallel_strict = args.strict and args.base is None and _fork_worker_count(100) > 1
        if parallel_strict:
            ctx = multiprocessing.get_context("fork")
            kinds = ("runtime", "ag012", "ratchet", "ag021")
            pipes: dict[str, object] = {}
            procs: dict[str, object] = {}
            for kind in kinds:
                recv_conn, send_conn = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_strict_task_worker, args=(kind, root, send_conn))
                proc.start()
                send_conn.close()
                pipes[kind] = recv_conn
                procs[kind] = proc
            msgs: dict[str, object] = {}
            try:
                all_current = scan_repository(
                    root, refs_root=refs_root, repo_map=repo_map or None, include_ag014=True,
                )
                for kind in kinds:
                    recv_conn = pipes[kind]
                    msgs[kind] = recv_conn.recv() if recv_conn.poll(timeout=300) else None
            finally:
                for kind in kinds:
                    pipes[kind].close()
                for kind in kinds:
                    procs[kind].join()
            for kind in kinds:
                proc = procs[kind]
                msg = msgs.get(kind)
                if proc.exitcode != 0 or msg is None:
                    raise RuntimeError(f"strict governance worker {kind} exited with code {proc.exitcode}")
                if msg[0] != "ok":
                    raise RuntimeError(msg[1])
            active = all_current + msgs["runtime"][1] + msgs["ag012"][1] + msgs["ratchet"][1]
            decouple = msgs["ag021"][1]
        else:
            all_current = scan_repository(
                root, refs_root=refs_root, repo_map=repo_map or None, include_ag014=True,
            )
            if args.base is not None:
                all_base = scan_repository(root, revision=args.base, include_ag014=True)
                active = new_violations(all_current, all_base)
            elif args.strict:
                active = all_current
            else:
                active = filter_allowlisted(all_current)
            decouple = ()
            if args.strict:
                active += scan_runtime(root) + tuple(check_ag012(root)) + tuple(check_ratchet_gates(root))
                decouple = audit_ag021(root)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    for item in active:
        print(f"{item.path.as_posix()}:{item.line}: {item.rule} {item.message}")
    for item in decouple:
        print(f"{item.path.as_posix()}:{item.line}: {item.rule} {item.message}")
    print(f"arch governance violations: {len(active) + len(decouple)}")
    return EXIT_VIOLATIONS if active or decouple else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
