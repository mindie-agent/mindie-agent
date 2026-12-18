# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator ownership, execution physics and runtime structure governance.

[Role] Check static boundaries, live recipe bindings and physical invariants
  for AG006–AG008.
[Invariants] Cache comparisons keep the access constant. Query comparisons keep
  the context and geometry constant and verify causal QK FLOP conservation.
[Timeouts & Locks] Bounded AST scans, registry lookups and local planning.
[Side-Effect Policy] Uses private simulation state and restores the thread's
  profiler after observing dispatch. Reads no measurements.
"""
from __future__ import annotations

import ast
import gc
import json
import multiprocessing
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import import_module
from inspect import unwrap
from math import isfinite
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
    from mindie_agent.sim.hub.spine import ResolvedStepEnvironment
    from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.prediction.runtime.memory_physics import MemoryAccessPattern

_OWNER_MODULE_PREFIXES = ('mindie_agent.sim.prediction.operators.', 'mindie_agent.sim.prediction.sharding.')
# Specialized leaf families can share an operator package.
_LEAF_FAMILY_PACKAGES = {
    "aicpu_comm": "collectives",
    "paired_mla_attention_analytic": "mla",
    "pcp_sparse_mla_prefill": "mla",
}
_NON_DEVICE_INFRA_RECIPES = frozenset({
    ('mindie_agent.sim.prediction.program.binding', "TransferRecipe"),
    ('mindie_agent.sim.prediction.program.recipes', "HostStaging"),
    ('mindie_agent.sim.prediction.program.recipes', "RecurrentScan"),
    ('mindie_agent.sim.prediction.collectives.ring_pairwise', "OneShotCollective"),
    ('mindie_agent.sim.prediction.collectives.ring_pairwise', "PairwiseCollective"),
    ('mindie_agent.sim.prediction.collectives.ring_pairwise', "RingCollective"),
})
_LEAF_REGISTRY_PATH = PurePosixPath("mindie_agent/sim/hub/leaf_registry.py")
_SPINE_PATH = PurePosixPath("mindie_agent/sim/hub/spine.py")
_SHIPPED_CASE = PurePosixPath("tests/sim/fixtures/qwen38-a5.json")
_GATE_PATH = PurePosixPath("scripts/ci/sim/check_arch_governance.py")


def resolve_sim_src_root(root: Path) -> Path:
    """Resolve the root used by the live Sim scan."""
    return root


def resolve_sim_source_path(root: Path, relative: PurePosixPath) -> Path:
    """Resolve a governance path relative to the checkout."""
    return root / relative


@dataclass(frozen=True, slots=True)
class Violation:
    """Single architecture governance finding."""

    rule: str
    path: PurePosixPath
    line: int
    fingerprint: str
    message: str


DOCSTRING_HEADER_MAX_LINE = 30
GOVERNED_PATH_DEPTH = 6
FAMILY_PKG_DEPTH = 5
SIM_PARTS = ("mindie_agent", "sim")
OPERATORS_PARTS = (*SIM_PARTS, "prediction", "operators")
HEURISTIC_IDENTIFIER_RE = re.compile(
    r"(?:^|_)(?:fudge|discount|overlap_decay|heuristic_factor|latency_multiplier)(?:_|$)",
    re.IGNORECASE,
)
CAMEL_CASE_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

#: Lock B downward ratchet on flat top-level ``mindie_agent/sim/prediction/*.py`` files
#: (+25% headroom over baseline count of 38; any uncontrolled sprawl fails AG008).
MAX_FLAT_PREDICTION_MODULES = 48
#: Bounded package directory fan-out ceiling for governed ``operators/<family>/``
#: packages (+25% evolution headroom over 20; unlimited new operator families).
MAX_OPERATOR_PACKAGE_FILES = 25
#: Top-level ``mindie_agent/sim/*.py`` ceiling (+25% evolution headroom over baseline count of 20).
MAX_TOPLEVEL_MODULES = 25
#: Bounded ``mindie_agent/sim/onboarding/**/*.py`` footprint (+25% headroom over 6 / 4,127).
MAX_ONBOARDING_FILES = 8
MAX_ONBOARDING_LOC = 5200
#: Soft module-count ceilings for table-driven ``hub/abi/`` (9) and collapsed ``hub/lowering/`` (13).
MAX_HUB_ABI_FILES = 12
MAX_HUB_LOWERING_FILES = 16
#: Cohesion-First readability ceilings (watched monotonically by Hub Lock-6 ratchet).
COHESIVE_SOFT_MAX_LINES = 1800
MAX_FUNCTION_LINES = 150
MAX_NESTING_DEPTH = 6
_COHESIVE_PIPELINE_RE = re.compile(r"(?<![A-Za-z0-9_])\[Cohesive-Pipeline\]\s*:?\s*\S")

PARALLEL_CONCEPT_CLASS_RE = re.compile(
    r"^(?:Ragged\w*Batch|SequenceBatch|StepBatch|RequestBatch"
    r"|L2CacheView|MemoryCacheView|AdmissionCacheView"
    r"|RateOverlay|PrimitiveOverlay)$"
)
BANNED_BYPASS_KWARGS = frozenset({"ragged_batch", "l2_view", "admission_view"})
OPERATOR_BANNED_BYPASS_KWARGS = frozenset({"memory_view"})
SHARD_FILENAME_RE = re.compile(
    r"(?:_helper|_helpers|_part\d*|_parts|_shard|_mixin|_extra"
    r"|_legacy|_old|_backup|_fallback|_copy\d*)$"
)
_DOMAIN_COPY_OPERATORS = frozenset({
    "mindie_agent/sim/prediction/operators/causal_conv/conv_state_copy.py",
    "mindie_agent/sim/prediction/operators/vector/tensor_copy.py",
})
_LEGACY_SHARD_FILES = frozenset()
_LEGACY_PRIVATE_SHARD_FILES = frozenset({
    "mindie_agent/sim/prediction/operators/attention/_cp_tiling.py",
    "mindie_agent/sim/prediction/operators/attention/_fia.py",
    "mindie_agent/sim/prediction/operators/linear_attention/_gdn_decode_programs.py",
    "mindie_agent/sim/prediction/operators/linear_attention/_gdn_native.py",
    "mindie_agent/sim/prediction/operators/mla_prolog/_lowering.py",
    "mindie_agent/sim/prediction/operators/paged_mla/_lowering.py",
    "mindie_agent/sim/prediction/operators/sparse_indexer/_bf16_access.py",
    "mindie_agent/sim/prediction/operators/sparse_indexer/_bf16_program.py",
    "mindie_agent/sim/prediction/operators/sparse_indexer/_lowering.py",
    "mindie_agent/sim/prediction/runtime/_engine_hbm_bus.py",
    "mindie_agent/sim/prediction/runtime/_periodic_stream.py",
})
_AG009_ROOTS = frozenset({"prediction", "primitives", "backends", "catalog", "modeling"})
_AG009_PARAM_RE = re.compile(
    r"^(?:(?:num|n|max|min|total|active|used|available|die|device|sku|chip|source|default"
    r"|fallback|nominal|core|vector|cube|aic|aiv|host|node|peer|d2d|h2d|d2h|l2|ub|hbm|dram)_)?(?:"
    r"cores|aic|aic_cores|aic_count|aiv|aiv_cores|aiv_count|core_num|core_count"
    r"|clock_hz|core_clock_hz|freq|freq_mhz|freq_ghz|l2_bytes|l2_capacity_bytes"
    r"|ub_bytes|ub_capacity_bytes|hbm_bw|hbm_bw_gbps|link_bw|link_bps"
    r"|h2d_bw|h2d_bps|dma_bps|host_dma_bps)$",
    re.IGNORECASE,
)
_AG009_CONST_RE = re.compile(
    r"^_?(?:[A-Z0-9]+_)?(?:DEFAULT|FALLBACK|NOMINAL|REFERENCE)_"
    r"(?:(?:A\d+|AIC|AIV|CORE|VECTOR|SWIGLU|MX|ROUTER|GATING|HOST|FIA|SOURCE)_)*"
    r"(?:CORES?|AIC(?:_CORES|_COUNT)?|AIV(?:_CORES|_COUNT|_OWNERS|_TILES)?|CORE_NUM"
    r"|CLOCK_HZ|FREQ(?:_MHZ|_GHZ)?|L2_BYTES|L2_CAPACITY_BYTES|UB_BYTES|UB_CAPACITY_BYTES"
    r"|HBM_BW\w*|LINK_BW\w*|LINK_BPS|H2D_BW\w*|HOST_DMA_BPS|HOST_RC_BPS|DMA_BPS)$"
)
_AG009_OR_VAR_RE = re.compile(
    r"(?:^|_)(?:cores|aic|aiv|clock_hz|freq|l2_bytes|l2_capacity_bytes|ub_bytes|ub_capacity_bytes"
    r"|hbm_bw|link_bw|link_uni|h2d_bw|h2d_solo|dma_bps)(?:$|_)",
    re.IGNORECASE,
)
_AG009_FALLBACK_FNS = frozenset({
    "default_hierarchy", "_default_hierarchy", "default_geometry", "_default_geometry",
})
_AG010_L1_PKGS = frozenset({"backends", "primitives", "catalog"})
_AG010_L2_SUBS = frozenset({"program", "runtime", "collectives", "capacity"})
_AG010_L2_SHARDING = frozenset({"local_tp", "routing", "sequence_parallel"})
_AG010_L3_SUBS = frozenset({"operators", "sharding", "execution"})
_AG010_L4_STACK_PKGS = frozenset({"stacks"})
_AG010_L5_PKGS = frozenset({
    "modeling", "observations", "onboarding", "export", "cli", "solve",
})
_AG010_LAYER_NAMES = (
    "L0:schema",
    "L1:hardware",
    "L2:runtime",
    "L3:operators+sharding",
    "L4:stacks",
    "L5:product",
)
#: Ratcheted legacy same-layer package SCCs (zero stacks, zero schema, zero cross-layer).
_LEGACY_PACKAGE_SCCS: frozenset[frozenset[str]] = frozenset({
    frozenset({
        'mindie_agent.sim.prediction.collectives',
        'mindie_agent.sim.prediction.program',
        'mindie_agent.sim.prediction.runtime',
    }),
    frozenset({'mindie_agent.sim.prediction.operators', 'mindie_agent.sim.prediction.sharding'}),
})
#: Ratcheted legacy intra-schema module SCCs (zero new schema cycles allowed).
_LEGACY_SCHEMA_MODULE_SCCS: frozenset[frozenset[str]] = frozenset({
    frozenset({'mindie_agent.sim.schema.compute_arch', 'mindie_agent.sim.schema.compute_arch_presets'}),
})
#: Hard-locked zero upward-import waivers (41 -> 0 eliminated in Pass 3; never re-add).
_LEGACY_UPWARD_IMPORTS: frozenset[tuple[str, str]] = frozenset()


def _assert_zero_upward_waivers() -> None:
    """Enforce permanent zero-waiver lock on AG010 upward-import exemptions."""
    if not (isinstance(_LEGACY_UPWARD_IMPORTS, frozenset) and len(_LEGACY_UPWARD_IMPORTS) == 0):
        raise AssertionError(
            f"_LEGACY_UPWARD_IMPORTS is hard-locked empty; got {len(_LEGACY_UPWARD_IMPORTS)} waiver(s)"
        )


_assert_zero_upward_waivers()
_AG011_DISPATCH_ROOTS = frozenset({
    'mindie_agent.sim.hub.spine',
    'mindie_agent.sim.hub.leaf_registry',
    'mindie_agent.sim.hub.abi_resolver',
    'mindie_agent.sim.prediction.spine',
    'mindie_agent.sim.frontend',
    'mindie_agent.sim.frontend.driver',
    'mindie_agent.sim.prediction.program.recipes',
    'mindie_agent.sim.prediction.call_builders',
    'mindie_agent.sim.prediction.operators',
    'mindie_agent.sim.prediction.runtime.engine',
    'mindie_agent.sim.resolve.deployment',
    'mindie_agent.sim.resolve.quantization',
    'mindie_agent.sim.resolve.stack_hooks',
    'mindie_agent.sim.resolve.stack_rules',
    'mindie_agent.sim.agent.evaluator',
    'mindie_agent.sim.feature_mechanisms',
})
#: Ratcheted legacy standalone operator contract modules (budget=0; all legacy orphans retired).
_LEGACY_UNREACHABLE_OPERATOR_MODULES: frozenset[str] = frozenset()
_FLAT_PLAN_INFRA_FILES = frozenset({
    "mindie_agent/sim/prediction/graph_analysis.py",
    "mindie_agent/sim/prediction/mechanism.py",
    "mindie_agent/sim/prediction/native_binding.py",
    "mindie_agent/sim/prediction/physical_recipe_base.py",
    "mindie_agent/sim/prediction/results.py",
    "mindie_agent/sim/prediction/spine.py",
})
_FLAT_PREDICTION_DEPTH = 4


def _is_governed_family_path(rel: PurePosixPath) -> tuple[bool, str | None, str]:
    parts = rel.parts
    if len(parts) >= GOVERNED_PATH_DEPTH and parts[: len(OPERATORS_PARTS)] == OPERATORS_PARTS:
        return True, parts[len(OPERATORS_PARTS)], rel.name
    return False, None, rel.name


@lru_cache(maxsize=1024)
def _parse_module(key: tuple[str, int, int] | None, text: str) -> ast.Module | None:
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


def parse_cached_module(path: Path, text: str | None = None) -> ast.Module | None:
    """Return a shared read-only AST. Only source-derived indices may be attached."""
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except TimeoutError:
        raise
    except (OSError, RuntimeError):
        key = None
    else:
        key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    if text is None:
        text = path.read_text(encoding="utf-8")
    # Include the exact source to handle revision blobs and same-stat edits.
    return _parse_module(key, text)


_PARSE_BATCH_LOCK = RLock()


def parse_cached_modules(sources: Sequence[tuple[Path, str]]) -> list[ast.Module | None]:
    """Avoid collecting the growing, reachable AST graph during bulk parsing."""
    with _PARSE_BATCH_LOCK:
        enabled = gc.isenabled()
        if not enabled:
            return [parse_cached_module(path, text) for path, text in sources]
        misses = _parse_module.cache_info().misses
        gc.disable()
        try:
            trees = [parse_cached_module(path, text) for path, text in sources]
            # Promote a large cold batch together before allocating rule
            # indices. Warm scans reuse the trees already in old generations.
            if _parse_module.cache_info().misses - misses > 100:
                gc.collect()
            return trees
        finally:
            gc.enable()


def _breadth_first(root: ast.AST) -> list[ast.AST]:
    """Collect nodes in ast.walk order with one pass over their fields."""
    nodes = [root]
    append = nodes.append
    for node in nodes:
        for field in node._fields:
            value = getattr(node, field, None)
            if isinstance(value, ast.AST):
                append(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        append(item)
    return nodes


def _walk_nodes(tree: ast.Module) -> tuple[ast.AST, ...]:
    """Reuse breadth-first descendants for the lifetime of a read-only parsed module."""
    nodes = getattr(tree, "_governance_walk_nodes", None)
    if nodes is None:
        walk = _breadth_first(tree)
        del walk[0]  # Exclude the module itself to avoid a reference cycle.
        tree._governance_walk_nodes = nodes = tuple(walk)
    return nodes


_DEFINITION_TYPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_IMPORT_TYPES = (ast.Import, ast.ImportFrom)
_IMPORT_CALL_TYPES = (*_IMPORT_TYPES, ast.Call)
_ASSIGN_TYPES = (ast.Assign, ast.AnnAssign, getattr(ast, "TypeAlias", None))
AG002_NODE_TYPES = (*_IMPORT_CALL_TYPES, ast.Attribute)
AG020_A_NODE_TYPES = (*AG002_NODE_TYPES, *_DEFINITION_TYPES, *_ASSIGN_TYPES)
_AG009_NODE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Call, ast.Assign, ast.AnnAssign, ast.BoolOp)


_INDEXED_GROUPS = (
    _DEFINITION_TYPES, _IMPORT_TYPES, _IMPORT_CALL_TYPES, (*_IMPORT_TYPES, ast.Constant), AG002_NODE_TYPES,
    AG020_A_NODE_TYPES, _AG009_NODE_TYPES, (ast.Call,), (ast.Attribute, ast.Constant),
    (ast.Constant,), (ast.If, ast.IfExp),
)
_GROUPS_BY_TYPE = {
    kind: tuple(i for i, kinds in enumerate(_INDEXED_GROUPS) if kind in kinds)
    for kind in {kind for kinds in _INDEXED_GROUPS for kind in kinds}
}


def _nodes_of_types(tree: ast.Module, kinds: tuple) -> tuple:
    """Return selected descendants in the same order as _walk_nodes."""
    index = getattr(tree, "_governance_node_index", None)
    if index is None:
        buckets: list[list[ast.AST]] = [[] for _ in _INDEXED_GROUPS]
        groups_for = _GROUPS_BY_TYPE.get
        for node in _walk_nodes(tree):
            for bucket in groups_for(type(node), ()):
                buckets[bucket].append(node)
        index = dict(zip(_INDEXED_GROUPS, map(tuple, buckets), strict=True))
        tree._governance_node_index = index
    return index[kinds]


def _call_nodes(tree: ast.Module) -> tuple[ast.Call, ...]:
    index = getattr(tree, "_governance_node_index", None)
    if index is not None:
        return index[ast.Call,]
    calls = getattr(tree, "_governance_call_nodes", None)
    if calls is None:
        tree._governance_call_nodes = calls = tuple(
            node for node in _breadth_first(tree) if type(node) is ast.Call
        )
    return calls


def _definition_nodes(tree: ast.Module) -> tuple[ast.AST, ...]:
    return _nodes_of_types(tree, _DEFINITION_TYPES)


def _import_nodes(tree: ast.Module) -> tuple[ast.AST, ...]:
    return _nodes_of_types(tree, _IMPORT_TYPES)


@lru_cache(maxsize=4096)
def _is_heuristic_identifier(value: str) -> bool:
    return bool(HEURISTIC_IDENTIFIER_RE.search(CAMEL_CASE_BOUNDARY_RE.sub("_", value)))


@lru_cache(maxsize=128)
def _identifier_fields(kind: type[ast.AST]) -> tuple[str, ...]:
    fields = {"id", "name", "asname", "attr", "arg", "rest", "value"}
    return tuple(field for field in kind._fields if field in fields)


def _check_ag007(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    if not _is_governed_family_path(rel)[0]:
        return []
    violations = []
    seen = set()
    for node in _walk_nodes(tree):
        for field in _identifier_fields(type(node)):
            value = getattr(node, field, None)
            if not isinstance(value, str) or not value.isidentifier():
                continue
            key = (node.lineno, value)
            if key not in seen and _is_heuristic_identifier(value):
                seen.add(key)
                violations.append(Violation(
                    "AG007", rel, node.lineno, f"AG007:{rel.as_posix()}:{value}",
                    f"ad hoc heuristic identifier {value!r} in an operator family",
                ))
    return violations


def _check_ag006_flat_prediction(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    """Forbid OperatorPlan/kernel PlannedRecipe builders in flat mindie_agent/sim/prediction/*.py."""
    pos = rel.as_posix()
    if (
        len(rel.parts) != _FLAT_PREDICTION_DEPTH
        or rel.parts[:3] != (*SIM_PARTS, "prediction")
        or pos in _FLAT_PLAN_INFRA_FILES
    ):
        return []
    violations: list[Violation] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in {"recipes", "build"}:
            violations.append(Violation(
                "AG006", rel, stmt.lineno, f"AG006:flat_builder:{pos}:{stmt.name}",
                f"flat prediction module must not define kernel builder {stmt.name}(); "
                "move into mindie_agent/sim/prediction/operators/<family>/",
            ))
        elif isinstance(stmt, ast.ClassDef):
            for base in stmt.bases:
                bname = base.id if isinstance(base, ast.Name) else (
                    base.attr if isinstance(base, ast.Attribute) else ""
                )
                if bname in {"Recipe", "PlannedRecipe"}:
                    violations.append(Violation(
                        "AG006", rel, stmt.lineno, f"AG006:flat_recipe:{pos}:{stmt.name}",
                        f"flat prediction module must not subclass {bname} ({stmt.name}); "
                        "move into mindie_agent/sim/prediction/operators/<family>/",
                    ))
    for node in _nodes_of_types(tree, (ast.Call,)):
        if isinstance(node, ast.Call):
            fname = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            if fname in {"OperatorPlan", "PlannedRecipe"}:
                violations.append(Violation(
                    "AG006", rel, getattr(node, "lineno", 1),
                    f"AG006:flat_plan_call:{pos}:{fname}",
                    f"flat prediction module must not construct {fname}(...); "
                    "move into mindie_agent/sim/prediction/operators/<family>/",
                ))
                break
    return violations


_NON_DECLARATIVE_EXPR = (
    ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.NamedExpr, ast.IfExp, ast.Await, ast.Yield, ast.YieldFrom,
)
_NESTING_STMTS = (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.Match)


def _declarative_extra_lines(node: ast.AST) -> int:
    if not node._fields:
        return 0
    # An expression or non-definition statement on one line cannot enclose a
    # multiline table. Definitions may have decorators outside their span.
    if (
        isinstance(node, (ast.expr, ast.stmt))
        and not isinstance(node, _DEFINITION_TYPES)
        and node.lineno == node.end_lineno
    ):
        return 0
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set)) and node.lineno and node.end_lineno:
        span = node.end_lineno - node.lineno + 1
        if span > 1 and not any(isinstance(sub, _NON_DECLARATIVE_EXPR) for sub in ast.walk(node)):
            return span - 1
    extra = 0
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, _DEFINITION_TYPES):
            extra += _declarative_extra_lines(child)
    return extra


def _max_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    if isinstance(node, ast.expr) or not node._fields:
        return depth
    if isinstance(node, ast.If):
        best = depth + 1
        for stmt in node.body:
            best = max(best, _max_nesting_depth(stmt, depth + 1))
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            best = max(best, _max_nesting_depth(node.orelse[0], depth))
        else:
            for stmt in node.orelse:
                best = max(best, _max_nesting_depth(stmt, depth + 1))
        return best
    if isinstance(node, _NESTING_STMTS):
        next_depth = depth + 1
        return max((next_depth, *(
            _max_nesting_depth(child, next_depth) for child in ast.iter_child_nodes(node)
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        )))
    return max((depth, *(
        _max_nesting_depth(child, depth) for child in ast.iter_child_nodes(node)
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )))


def _check_cohesive_readability(rel: PurePosixPath, text: str, tree: ast.Module) -> list[Violation]:
    """Enforce [Role] header and function readability budgets on cohesive >1,800L modules."""
    line_count = len(text.splitlines())
    if line_count <= COHESIVE_SOFT_MAX_LINES:
        return []
    pos = rel.as_posix()
    violations: list[Violation] = []
    if "[Role]" not in "\n".join(text.splitlines()[:DOCSTRING_HEADER_MAX_LINE]):
        violations.append(Violation(
            "AG008", rel, 1, f"AG008:cohesive_role:{pos}",
            f"cohesive module ({line_count}L > {COHESIVE_SOFT_MAX_LINES}L) requires top-{DOCSTRING_HEADER_MAX_LINE} [Role] header",
        ))
    for node in _definition_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = node.end_lineno or node.lineno
            eff = max(1, (end_line - node.lineno + 1) - _declarative_extra_lines(node))
            depth = max((0, *(_max_nesting_depth(stmt, 0) for stmt in node.body)))
            doc = ast.get_docstring(node, clean=False)
            cohesive_pipeline = bool(doc and _COHESIVE_PIPELINE_RE.search(doc))
            if eff > MAX_FUNCTION_LINES and not cohesive_pipeline:
                violations.append(Violation(
                    "AG008", rel, node.lineno, f"AG008:fn_lines:{pos}:{node.name}",
                    f"function {node.name} has {eff} non-table lines (soft limit {MAX_FUNCTION_LINES}; declare [Cohesive-Pipeline] in docstring when genuinely cohesive)",
                ))
            if depth > MAX_NESTING_DEPTH:
                violations.append(Violation(
                    "AG008", rel, node.lineno, f"AG008:fn_depth:{pos}:{node.name}",
                    f"function {node.name} has nesting depth {depth} (limit {MAX_NESTING_DEPTH})",
                ))
    return violations


def _check_ag008_module(
    rel: PurePosixPath,
    text: str,
    tree: ast.Module,
    concept_owners: Mapping[str, tuple[str, ...]],
) -> list[Violation]:
    """Enforce canonical concept singletons, bypass-kwarg bans, and anti-shard governance."""
    violations = _check_cohesive_readability(rel, text, tree)
    pos = rel.as_posix()
    in_ops = rel.parts[: len(OPERATORS_PARTS)] == OPERATORS_PARTS

    if SHARD_FILENAME_RE.search(rel.stem) and pos not in _LEGACY_SHARD_FILES and pos not in _DOMAIN_COPY_OPERATORS:
        violations.append(Violation(
            "AG008", rel, 1, f"AG008:shard_file:{pos}",
            f"artificial shard filename {rel.name!r} is banned; keep cohesive domain logic together",
        ))
    if (
        rel.name.startswith("_")
        and rel.name not in {"__init__.py", "__main__.py"}
        and pos not in _LEGACY_PRIVATE_SHARD_FILES
    ):
        violations.append(Violation(
            "AG008", rel, 1, f"AG008:private_shard_file:{pos}",
            f"private overflow shard {rel.name!r} is banned; keep cohesive domain logic in its owning module",
        ))

    for node in _definition_nodes(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            owners = concept_owners.get(node.name)
            if owners is not None and pos not in owners:
                violations.append(Violation(
                    "AG008", rel, node.lineno, f"AG008:duplicate_concept:{pos}:{node.name}",
                    f"canonical concept {node.name!r} belongs exclusively to {owners}",
                ))
        if isinstance(node, ast.ClassDef):
            if PARALLEL_CONCEPT_CLASS_RE.match(node.name):
                violations.append(Violation(
                    "AG008", rel, node.lineno, f"AG008:parallel_concept:{pos}:{node.name}",
                    f"parallel batch/cache/overlay class {node.name!r} is banned; reuse canonical schema owners",
                ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            for arg in all_args:
                if arg.arg in BANNED_BYPASS_KWARGS:
                    violations.append(Violation(
                        "AG008", rel, node.lineno, f"AG008:bypass_arg:{pos}:{node.name}:{arg.arg}",
                        f"ad-hoc bypass parameter {arg.arg!r} is banned; pass canonical context state",
                    ))
                elif in_ops and arg.arg in OPERATOR_BANNED_BYPASS_KWARGS:
                    violations.append(Violation(
                        "AG008", rel, node.lineno, f"AG008:op_bypass_arg:{pos}:{node.name}:{arg.arg}",
                        f"operator parameter {arg.arg!r} bypasses OperatorPlanningContext.admission_memory_view",
                    ))
    return violations


def _check_ag008_repo_bounds(
    rels: Sequence[PurePosixPath], *, texts: Mapping[PurePosixPath, str] | None = None
) -> list[Violation]:
    """Enforce directory module ceilings (+25% headroom) and flat prediction ratchet."""
    violations: list[Violation] = []
    toplevel = [rel for rel in rels if len(rel.parts) == 3 and rel.parts[:2] == SIM_PARTS]
    if len(toplevel) > MAX_TOPLEVEL_MODULES:
        violations.append(Violation(
            "AG008", PurePosixPath(*SIM_PARTS), 1, "AG008:toplevel_module_ceiling",
            f"top-level mindie_agent/sim/*.py count {len(toplevel)} exceeds ceiling {MAX_TOPLEVEL_MODULES}",
        ))
    flat_pred = [
        rel for rel in rels
        if len(rel.parts) == _FLAT_PREDICTION_DEPTH
        and rel.parts[:3] == (*SIM_PARTS, "prediction")
    ]
    if len(flat_pred) > MAX_FLAT_PREDICTION_MODULES:
        violations.append(Violation(
            "AG008", PurePosixPath("mindie_agent/sim/prediction"), 1,
            "AG008:flat_prediction_ratchet",
            f"flat mindie_agent/sim/prediction/*.py count {len(flat_pred)} exceeds ratchet ceiling "
            f"{MAX_FLAT_PREDICTION_MODULES}; consolidate operator modules into prediction/operators/<family>/",
        ))
    onboarding = [rel for rel in rels if len(rel.parts) >= 4 and rel.parts[:3] == (*SIM_PARTS, "onboarding")]
    if len(onboarding) > MAX_ONBOARDING_FILES:
        violations.append(Violation(
            "AG008", PurePosixPath("mindie_agent/sim/onboarding"), 1, "AG008:onboarding_file_ceiling",
            f"onboarding module count {len(onboarding)} exceeds ceiling {MAX_ONBOARDING_FILES}",
        ))
    if texts and onboarding:
        onboarding_loc = sum(len(texts.get(rel, "").splitlines()) for rel in onboarding)
        if onboarding_loc > MAX_ONBOARDING_LOC:
            violations.append(Violation(
                "AG008", PurePosixPath("mindie_agent/sim/onboarding"), 1, "AG008:onboarding_loc_ceiling",
                f"onboarding total LOC {onboarding_loc} exceeds ceiling {MAX_ONBOARDING_LOC}",
            ))
    hub_abi = [rel for rel in rels if len(rel.parts) == 5 and rel.parts[:4] == (*SIM_PARTS, "hub", "abi")]
    if len(hub_abi) > MAX_HUB_ABI_FILES:
        violations.append(Violation(
            "AG008", PurePosixPath("mindie_agent/sim/hub/abi"), 1, "AG008:hub_abi_file_ceiling",
            f"hub/abi module count {len(hub_abi)} exceeds soft ceiling {MAX_HUB_ABI_FILES}",
        ))
    hub_lowering = [rel for rel in rels if len(rel.parts) == 5 and rel.parts[:4] == (*SIM_PARTS, "hub", "lowering")]
    if len(hub_lowering) > MAX_HUB_LOWERING_FILES:
        violations.append(Violation(
            "AG008", PurePosixPath("mindie_agent/sim/hub/lowering"), 1, "AG008:hub_lowering_file_ceiling",
            f"hub/lowering module count {len(hub_lowering)} exceeds soft ceiling {MAX_HUB_LOWERING_FILES}",
        ))
    by_pkg: dict[str, int] = {}
    for rel in rels:
        in_pkg, fam, _fname = _is_governed_family_path(rel)
        if in_pkg and fam is not None and len(rel.parts) == GOVERNED_PATH_DEPTH:
            by_pkg[fam] = by_pkg.get(fam, 0) + 1
    for fam, count in sorted(by_pkg.items()):
        if count > MAX_OPERATOR_PACKAGE_FILES:
            violations.append(Violation(
                "AG008", PurePosixPath(*OPERATORS_PARTS, fam), 1,
                f"AG008:package_fanout:{fam}",
                f"operator package {fam!r} has {count} peer .py files exceeding ceiling "
                f"{MAX_OPERATOR_PACKAGE_FILES}",
            ))
    return violations


def _is_numeric_default_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_default_expr(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow, ast.LShift)
    ):
        return _is_numeric_default_expr(node.left) and _is_numeric_default_expr(node.right)
    return False


def _is_forbidden_phys_default(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return False
    if _is_numeric_default_expr(node):
        return True
    return isinstance(node, ast.Name) and node.id.isupper()


def _check_ag009_silent_physical_defaults(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    """Reject numeric physical hardware defaults, fallback constants, and fallback helpers (AG009)."""
    if (
        len(rel.parts) < 4
        or rel.parts[:2] != SIM_PARTS
        or rel.parts[2] not in _AG009_ROOTS
        or rel.name.startswith("custom_hardware")
        or rel.name == "hardware_derivation.py"
    ):
        return []
    pos = rel.as_posix()
    violations: list[Violation] = []
    for node in _nodes_of_types(tree, _AG009_NODE_TYPES):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _AG009_FALLBACK_FNS:
                violations.append(Violation(
                    "AG009", rel, node.lineno, f"AG009:fallback_fn:{pos}:{node.name}",
                    f"silent hardware fallback function {node.name!r} is banned; require explicit machine/die profile",
                ))
            pos_args = (*node.args.posonlyargs, *node.args.args)
            for arg, default in zip(pos_args[len(pos_args) - len(node.args.defaults):], node.args.defaults, strict=True):
                if _AG009_PARAM_RE.match(arg.arg) and _is_forbidden_phys_default(default):
                    violations.append(Violation(
                        "AG009", rel, node.lineno, f"AG009:param_default:{pos}:{node.name}:{arg.arg}",
                        f"silent physical default {arg.arg}={ast.unparse(default)} in {node.name}(); "
                        "require explicit hardware parameter or None",
                    ))
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                if default is not None and _AG009_PARAM_RE.match(arg.arg) and _is_forbidden_phys_default(default):
                    violations.append(Violation(
                        "AG009", rel, node.lineno, f"AG009:param_default:{pos}:{node.name}:{arg.arg}",
                        f"silent physical default {arg.arg}={ast.unparse(default)} in {node.name}(); "
                        "require explicit hardware parameter or None",
                    ))
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            if fn in _AG009_FALLBACK_FNS:
                violations.append(Violation(
                    "AG009", rel, getattr(node, "lineno", 1), f"AG009:fallback_call:{pos}:{fn}",
                    f"call to silent hardware fallback {fn}() is banned; pass explicit hardware state",
                ))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and _AG009_CONST_RE.match(target.id)
                    and _is_numeric_default_expr(node.value)
                ):
                    violations.append(Violation(
                        "AG009", rel, node.lineno, f"AG009:fallback_const:{pos}:{target.id}",
                        f"silent physical fallback constant {target.id} is banned; read from active die profile",
                    ))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) >= 2:
            rhs = node.values[-1]
            if not _is_forbidden_phys_default(rhs):
                continue
            if isinstance(rhs, ast.Constant) and rhs.value in (0, 0.0):
                continue
            lhs_names = (
                sub.id if isinstance(sub, ast.Name) else sub.attr
                for expr in node.values[:-1]
                for sub in ast.walk(expr)
                if isinstance(sub, (ast.Name, ast.Attribute))
            )
            if any(_AG009_OR_VAR_RE.search(name) for name in lhs_names):
                violations.append(Violation(
                    "AG009", rel, getattr(node, "lineno", 1),
                    f"AG009:or_fallback:{pos}:{getattr(node, 'lineno', 1)}",
                    f"numeric 'or' fallback {ast.unparse(node)!r} on physical hardware quantity is banned",
                ))
    return violations


def _ag010_layer(parts: tuple[str, ...]) -> int | None:
    if len(parts) < 3 or parts[:2] != SIM_PARTS:
        return None
    top = parts[2]
    if top == "schema":
        return 0
    if top in _AG010_L1_PKGS:
        return 1
    if top == "prediction" and len(parts) >= 4:
        if parts[3] in _AG010_L2_SUBS:
            return 2
        if parts[3] == "sharding" and len(parts) >= 5 and parts[4] in _AG010_L2_SHARDING:
            return 2
        if parts[3] in _AG010_L3_SUBS:
            return 3
    if top in _AG010_L4_STACK_PKGS:
        return 4
    if top in _AG010_L5_PKGS or top.startswith(("compose", "sweep")):
        return 5
    return None


def _ag010_bucket(parts: tuple[str, ...]) -> str:
    if len(parts) >= 4 and parts[2] == "prediction":
        return ".".join(parts[:4])
    return ".".join(parts[:3])


def _ag010_scc_package(parts: tuple[str, ...]) -> str | None:
    if len(parts) < 3 or parts[:2] != SIM_PARTS:
        return None
    if (
        len(parts) >= 5
        and parts[2] == "prediction"
        and parts[3] == "sharding"
        and parts[4] in _AG010_L2_SHARDING
    ):
        return 'mindie_agent.sim.prediction.sharding._l2'
    if len(parts) >= 4 and parts[2] in {"prediction", "stacks"}:
        return ".".join(parts[:4])
    return ".".join(parts[:3])


def _tarjan_sccs(graph: Mapping[str, set[str]]) -> list[tuple[str, ...]]:
    """Return all strongly connected components of size >= 2 using iterative Tarjan."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []
    for start in sorted(graph):
        if start in indices:
            continue
        frames: list[tuple[str, list[str], int]] = [(start, sorted(graph.get(start, ())), 0)]
        indices[start] = lowlink[start] = index
        index += 1
        stack.append(start)
        on_stack.add(start)
        while frames:
            node, neighbors, pos = frames[-1]
            if pos < len(neighbors):
                frames[-1] = (node, neighbors, pos + 1)
                nxt = neighbors[pos]
                if nxt not in indices:
                    indices[nxt] = lowlink[nxt] = index
                    index += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    frames.append((nxt, sorted(graph.get(nxt, ())), 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])
            else:
                frames.pop()
                if frames:
                    parent = frames[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == indices[node]:
                    comp: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        comp.append(member)
                        if member == node:
                            break
                    if len(comp) > 1:
                        sccs.append(tuple(sorted(comp)))
    sccs.sort()
    return sccs


def _resolve_relative_import(rel: PurePosixPath, module: str | None, level: int) -> tuple[str, ...]:
    if level == 0:
        return tuple(module.split(".")) if module else ()
    pkg = tuple(rel.with_suffix("").parts[:-1])
    up = level - 1
    base = pkg[: len(pkg) - up] if up <= len(pkg) else ()
    return base + (tuple(module.split(".")) if module else ())


def _iter_runtime_import_nodes(stmts: Sequence[ast.stmt]):
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            test = stmt.test
            is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            )
            if is_tc:
                yield from _iter_runtime_import_nodes(stmt.orelse)
                continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt
            continue
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            val = getattr(stmt, field, None)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, ast.stmt):
                        yield from _iter_runtime_import_nodes((item,))
                    elif hasattr(item, "body") and isinstance(item.body, list):
                        yield from _iter_runtime_import_nodes(item.body)


def _runtime_import_nodes(tree: ast.Module) -> tuple[ast.Import | ast.ImportFrom, ...]:
    nodes = getattr(tree, "_governance_runtime_import_nodes", None)
    if nodes is None:
        nodes = tuple(_iter_runtime_import_nodes(tree.body))
        tree._governance_runtime_import_nodes = nodes
    return nodes


def _check_ag010_layer_dag(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    """Enforce unidirectional L0->L1->L2->L3->L4:stacks->L5:product layer DAG (AG010)."""
    _assert_zero_upward_waivers()
    parts = rel.with_suffix("").parts
    src_layer = _ag010_layer(parts)
    is_core_prediction = parts[:3] == (*SIM_PARTS, "prediction")
    if src_layer is None and not is_core_prediction:
        return []
    pos = rel.as_posix()
    seen: set[str] = set()
    violations: list[Violation] = []
    for node in _runtime_import_nodes(tree):
        targets: list[tuple[str, ...]] = []
        if isinstance(node, ast.Import):
            targets.extend(tuple(alias.name.split(".")) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_relative_import(rel, node.module, node.level)
            base_layer = _ag010_layer(base) if base else None
            if base_layer is not None and src_layer is not None and base_layer > src_layer:
                targets.append(base)
            elif base:
                targets.append(base)
                targets.extend((*base, alias.name) for alias in node.names if alias.name != "*")
        for target in targets:
            dst_layer = _ag010_layer(target)
            if dst_layer is None:
                continue
            bucket = _ag010_bucket(target)
            if src_layer is None:
                if is_core_prediction and dst_layer == 4 and bucket not in seen:
                    seen.add(bucket)
                    violations.append(Violation(
                        "AG010", rel, getattr(node, "lineno", 1),
                        f"AG010:core_imports_stacks:{pos}:{bucket}",
                        f"core prediction module must not import L4:stacks ({bucket})",
                    ))
                continue
            if dst_layer <= src_layer or bucket in seen:
                continue
            seen.add(bucket)
            violations.append(Violation(
                "AG010", rel, getattr(node, "lineno", 1),
                f"AG010:upward_import:{pos}:{bucket}",
                f"upward layer import {_AG010_LAYER_NAMES[src_layer]} -> "
                f"{_AG010_LAYER_NAMES[dst_layer]} ({bucket}) violates unidirectional DAG",
            ))
    return violations


def _check_ag010_package_sccs(
    parsed_files: Sequence[tuple[PurePosixPath, ast.Module]],
) -> list[Violation]:
    """Detect strongly connected import cycles across ``mindie_agent.sim`` packages & strict scopes."""
    pkg_graph: dict[str, set[str]] = {}
    pkg_anchor: dict[str, PurePosixPath] = {}
    mod_graph: dict[str, set[str]] = {}
    mod_rel: dict[str, PurePosixPath] = {}
    for rel, _tree in parsed_files:
        mod = _module_name_of_rel(rel)
        mod_rel[mod] = rel
        mod_graph.setdefault(mod, set())
        parts = rel.with_suffix("").parts
        if _ag010_layer(parts) is not None:
            pkg = _ag010_scc_package(parts)
            if pkg is not None:
                pkg_graph.setdefault(pkg, set())
                pkg_anchor.setdefault(pkg, rel)

    for rel, tree in parsed_files:
        src_mod = _module_name_of_rel(rel)
        parts = rel.with_suffix("").parts
        src_layer = _ag010_layer(parts)
        src_pkg = _ag010_scc_package(parts) if src_layer is not None else None
        for node in _runtime_import_nodes(tree):
            targets: list[tuple[str, ...]] = []
            if isinstance(node, ast.Import):
                targets.extend(tuple(alias.name.split(".")) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_relative_import(rel, node.module, node.level)
                if base:
                    targets.append(base)
                    targets.extend((*base, alias.name) for alias in node.names if alias.name != "*")
            for target in targets:
                dst_mod = ".".join(target)
                if dst_mod in mod_rel and dst_mod != src_mod:
                    mod_graph[src_mod].add(dst_mod)
                if src_layer is None or src_pkg is None:
                    continue
                dst_layer = _ag010_layer(target)
                if dst_layer is None or dst_layer > src_layer:
                    continue
                dst_pkg = _ag010_scc_package(target)
                if dst_pkg is not None and dst_pkg != src_pkg:
                    pkg_graph.setdefault(src_pkg, set()).add(dst_pkg)

    violations: list[Violation] = []
    for comp in _tarjan_sccs(pkg_graph):
        if frozenset(comp) in _LEGACY_PACKAGE_SCCS:
            continue
        anchor = pkg_anchor.get(comp[0], PurePosixPath("mindie_agent/sim/__init__.py"))
        joined = ",".join(comp)
        violations.append(Violation(
            "AG010", anchor, 1, f"AG010:package_scc:{joined}",
            f"strongly connected package import cycle detected: {' <-> '.join(comp)}",
        ))
    for prefix, legacy_set in (
        ('mindie_agent.sim.schema.', _LEGACY_SCHEMA_MODULE_SCCS),
        ('mindie_agent.sim.resolve.', frozenset()),
    ):
        scoped = {
            u: {v for v in vs if v.startswith(prefix)}
            for u, vs in mod_graph.items()
            if u.startswith(prefix)
        }
        for comp in _tarjan_sccs(scoped):
            if frozenset(comp) in legacy_set:
                continue
            anchor = mod_rel.get(comp[0], PurePosixPath("mindie_agent/sim/__init__.py"))
            joined = ",".join(comp)
            violations.append(Violation(
                "AG010", anchor, 1, f"AG010:module_scc:{joined}",
                f"strongly connected module import cycle detected: {' <-> '.join(comp)}",
            ))
    return violations


def _module_name_of_rel(rel: PurePosixPath) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _check_ag011_operator_reachability(
    parsed_files: Sequence[tuple[PurePosixPath, ast.Module]],
) -> list[Violation]:
    """Verify every operators/<family> module is reachable from governed dispatch roots (AG011)."""
    mod_to_rel: dict[str, PurePosixPath] = {}
    mod_to_tree: dict[str, ast.Module] = {}
    for rel, tree in parsed_files:
        mod = _module_name_of_rel(rel)
        mod_to_rel[mod] = rel
        mod_to_tree[mod] = tree
    present_roots = [root for root in _AG011_DISPATCH_ROOTS if root in mod_to_tree]
    if not present_roots:
        return []
    edges: dict[str, set[str]] = {}
    for mod, tree in mod_to_tree.items():
        rel = mod_to_rel[mod]
        deps: set[str] = set()
        for node in _nodes_of_types(tree, (*_IMPORT_TYPES, ast.Constant)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    for idx in range(1, len(parts) + 1):
                        cand = ".".join(parts[:idx])
                        if cand in mod_to_tree:
                            deps.add(cand)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_relative_import(rel, node.module, node.level)
                if base:
                    for idx in range(1, len(base) + 1):
                        cand = ".".join(base[:idx])
                        if cand in mod_to_tree:
                            deps.add(cand)
                    for alias in node.names:
                        if alias.name != "*":
                            cand = ".".join((*base, alias.name))
                            if cand in mod_to_tree:
                                deps.add(cand)
            elif (
                isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value.startswith('mindie_agent.sim.prediction.operators.') and node.value in mod_to_tree
            ):
                deps.add(node.value)
        edges[mod] = deps
    visited = set(present_roots)
    stack = list(present_roots)
    while stack:
        cur = stack.pop()
        for nxt in edges.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    violations: list[Violation] = []
    for mod, rel in sorted(mod_to_rel.items()):
        in_pkg, _fam, _fname = _is_governed_family_path(rel)
        if not in_pkg or mod in visited or rel.as_posix() in _LEGACY_UNREACHABLE_OPERATOR_MODULES:
            continue
        violations.append(Violation(
            "AG011", rel, 1, f"AG011:unreachable_operator:{rel.as_posix()}",
            f"operator module {rel.as_posix()!r} is unreachable from governed leaf/Engine dispatch graph",
        ))
    return violations


_AG013_MODEL_BRANCH_ROOTS = frozenset({
    "structure", "solve", "sweep", "modeling", "export",
})
_AG013_SUFFIX_BAN_ROOTS = frozenset({
    "structure", "solve", "sweep", "modeling",
})
_AG013_MODEL_EXEMPT: frozenset[str] = frozenset()
_AG013_MODEL_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"kimi(?:[-_]?k\d+(?:\.\d+)?)?|k3\.1|qwen\w*|deepseek\w*|glm[-_]?\d\w*|minimax\w*"
    r"|llama(?:[-_]?\d\w*)?|gemma[-_]?\d\w*|step[-_]?5\w*"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_AG013_EXACT_MODEL_LOWER = frozenset({"k3", "glm", "gemma"})
_AG013_BANNED_SUFFIX_TABLES = frozenset({
    "_KNOWN_FUSION_SOURCES",
    "_GDN_PROLOGUE_SUFFIXES",
    "_KDA_PROLOGUE_SUFFIXES",
})
_AG013_SUBMODULE_SUFFIX_RE = re.compile(r"^(?:gdn|kda)$", re.IGNORECASE)


def _is_ag013_model_literal(value: str) -> bool:
    return bool(_AG013_MODEL_TOKEN_RE.search(value)) or value.strip() in _AG013_EXACT_MODEL_LOWER


def _ag013_test_exprs(tree: ast.Module):
    for node in _nodes_of_types(tree, (ast.If, ast.IfExp)):
        if isinstance(node, (ast.If, ast.IfExp)):
            yield node.test


def _check_ag013_anti_hardcoding(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    """Forbid model-name branches and static op-suffix tables in general solver/modeling/export layers (AG013)."""
    if len(rel.parts) < 3 or rel.parts[:2] != SIM_PARTS:
        return []
    top = rel.parts[2][:-3] if rel.parts[2].endswith(".py") else rel.parts[2]
    if top not in _AG013_MODEL_BRANCH_ROOTS:
        return []
    pos = rel.as_posix()
    violations: list[Violation] = []
    seen: set[tuple[int, str]] = set()

    if pos not in _AG013_MODEL_EXEMPT:
        for test in _ag013_test_exprs(tree):
            for sub in ast.walk(test):
                if isinstance(sub, ast.Compare):
                    for node in (sub.left, *sub.comparators):
                        if (
                            isinstance(node, ast.Constant)
                            and isinstance(node.value, str)
                            and _is_ag013_model_literal(node.value)
                        ):
                            key = (getattr(sub, "lineno", 1), node.value.lower())
                            if key not in seen:
                                seen.add(key)
                                violations.append(Violation(
                                    "AG013", rel, key[0],
                                    f"AG013:model_branch:{pos}:{key[1]}",
                                    f"hardcoded model-family branch literal {node.value!r} is forbidden in general {top} logic",
                                ))
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in {"startswith", "endswith"}
                ):
                    for arg in sub.args:
                        if (
                            isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and _is_ag013_model_literal(arg.value)
                        ):
                            key = (getattr(sub, "lineno", 1), arg.value.lower())
                            if key not in seen:
                                seen.add(key)
                                violations.append(Violation(
                                    "AG013", rel, key[0],
                                    f"AG013:model_branch:{pos}:{key[1]}",
                                    f"hardcoded model-family branch literal {arg.value!r} is forbidden in general {top} logic",
                                ))

    if top in _AG013_SUFFIX_BAN_ROOTS:
        for stmt in tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
                for target in targets:
                    if isinstance(target, ast.Name) and target.id in _AG013_BANNED_SUFFIX_TABLES:
                        violations.append(Violation(
                            "AG013", rel, getattr(stmt, "lineno", 1),
                            f"AG013:suffix_table:{pos}:{target.id}",
                            f"static op-suffix fusion table {target.id!r} is forbidden; use typed algebraic traits",
                        ))
        if top in {"solve", "sweep", "modeling"}:
            for test in _ag013_test_exprs(tree):
                for sub in ast.walk(test):
                    if (
                        isinstance(sub, ast.Compare)
                        and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops)
                        and isinstance(sub.left, ast.Constant) and isinstance(sub.left.value, str)
                        and _AG013_SUBMODULE_SUFFIX_RE.match(sub.left.value)
                    ):
                        key = (getattr(sub, "lineno", 1), f"suf:{sub.left.value.lower()}")
                        if key not in seen:
                            seen.add(key)
                            violations.append(Violation(
                                "AG013", rel, key[0],
                                f"AG013:suffix_branch:{pos}:{sub.left.value.lower()}",
                                f"ad-hoc op-suffix substring check {sub.left.value!r} is forbidden in {top}; use typed traits",
                            ))
    return violations


_AG014_CONFIG_EXEMPT_FILES = frozenset({
    "mindie_agent/sim/model_catalog.py",
    "mindie_agent/sim/catalog/config.py",
    "mindie_agent/sim/catalog/composable.py",
    "mindie_agent/sim/catalog/hf_config.py",
    "mindie_agent/sim/catalog/specs.py",
    "mindie_agent/sim/catalog/checkpoint_reader.py",
    "mindie_agent/sim/catalog/npu_checkpoints.py",
})
_AG014_CONFIG_EXEMPT_PREFIXES = ("mindie_agent/sim/model_configs/",)
_AG014_ALLOWED_TIER_TOKENS = frozenset({
    "K1", "K2", "K3", "K1_shipping", "K1_proposed_pr", "K2_epilogue", "K3_dsl_pipeline",
})
#: Verified upstream HuggingFace / vLLM wire-protocol enum tokens (exact match only).
_AG014_UPSTREAM_WIRE_PROTOCOL_TOKENS = frozenset({
    "deepseek_mtp",
    "glm_mtp",
    "glm5_mtp",
    "kimi_mtp",
    "qwen3_5_mtp",
    "qwen3_next_mtp",
})
_AG014_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_AG014_MODEL_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"kimi(?:[-_]?k\d*(?:\.\d+)?)?"
    r"|k3(?:\.\d+|_\d+)?"
    r"|qwen(?:\d\w*)?"
    r"|deepseek\w*"
    r"|glm(?:[-_]?\d\w*)?"
    r"|minimax\w*"
    r"|step[-_]?5\w*"
    r"|gemma(?:[-_]?\d\w*)?"
    r"|longcat\w*"
    r"|bailing\w*"
    r"|nemotron\w*"
    r"|llama(?:[-_]?\d\w*)?"
    r"|mistral\w*|mixtral\w*|internlm\w*|baichuan\w*"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_AG014_IDENTITY_NAMES = frozenset({
    "model_name", "model_id", "canonical_model", "model_type",
    "architectures", "case_id", "model_family",
})
_AG014_IDENTITY_OWNERS = frozenset({
    "model", "model_spec", "target_model", "case", "config", "cfg",
})
_AG014_STR_METHODS = frozenset({"startswith", "endswith", "find", "index"})
_AG014_REGEX_METHODS = frozenset({"search", "match", "fullmatch"})
_AG014_MANIFEST_REL = PurePosixPath("mindie_agent/sim/_data/stacks/vllm_ascend.json")
_AG014_NATIVE_OP_ABI_RE = re.compile(
    r"^[A-Z][A-Za-z0-9]*(?:RmsNorm|LayerNorm|Norm|Attention|Attn|Rope|RoPE|Mla|Matmul|Gemm|Conv|Quant|Kernel|Op|Linear|Projection|Prolog)$"
)


def _ag014_match_token(raw: str, *, allow_native_abi: bool = False) -> str | None:
    stripped = raw.strip()
    if (
        not stripped
        or stripped in _AG014_ALLOWED_TIER_TOKENS
        or stripped.lower() in _AG014_UPSTREAM_WIRE_PROTOCOL_TOKENS
    ):
        return None
    if allow_native_abi and _AG014_NATIVE_OP_ABI_RE.fullmatch(stripped):
        return None
    normalized = _AG014_CAMEL_RE.sub("_", stripped)
    match = _AG014_MODEL_TOKEN_RE.search(normalized)
    if match is None:
        return None
    token = match.group(1)
    if token.lower() == "k3" and stripped in _AG014_ALLOWED_TIER_TOKENS:
        return None
    return token.lower()


def _ag014_fold_str(node: ast.AST, str_consts: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return str_consts.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _ag014_fold_str(node.left, str_consts)
        right = _ag014_fold_str(node.right, str_consts)
        return None if left is None or right is None else left + right
    return None


def _ag014_extract_literal_tokens(
    node: ast.AST, str_consts: Mapping[str, str], *, allow_native_abi: bool = False,
) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        tok = _ag014_match_token(node.value, allow_native_abi=allow_native_abi)
        return {tok} if tok else set()
    if isinstance(node, ast.Name) and node.id in str_consts:
        tok = _ag014_match_token(str_consts[node.id], allow_native_abi=allow_native_abi)
        return {tok} if tok else set()
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        folded = _ag014_fold_str(node, str_consts)
        tok = _ag014_match_token(folded, allow_native_abi=allow_native_abi) if folded is not None else None
        return {tok} if tok else set()
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_ag014_extract_literal_tokens(elt, str_consts, allow_native_abi=allow_native_abi))
        return out
    if isinstance(node, ast.Dict):
        out = set()
        for key in node.keys:
            if key is not None:
                out.update(_ag014_extract_literal_tokens(key, str_consts, allow_native_abi=allow_native_abi))
        return out
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if fn in {"frozenset", "set", "tuple", "list", "dict", "MappingProxyType"} and len(node.args) == 1:
            return _ag014_extract_literal_tokens(node.args[0], str_consts, allow_native_abi=allow_native_abi)
    return set()


def _ag014_extract_any_str_literals(node: ast.AST, str_consts: Mapping[str, str]) -> set[str]:
    folded = _ag014_fold_str(node, str_consts)
    if folded is not None:
        stripped = folded.strip()
        return {stripped} if stripped else set()
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_ag014_extract_any_str_literals(elt, str_consts))
        return out
    if isinstance(node, ast.Dict):
        out = set()
        for key in node.keys:
            if key is not None:
                out.update(_ag014_extract_any_str_literals(key, str_consts))
        return out
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else ""
        )
        if fn in {"frozenset", "set", "tuple", "list", "dict", "MappingProxyType"} and len(node.args) == 1:
            return _ag014_extract_any_str_literals(node.args[0], str_consts)
    return set()


def _ag014_annotation_is_model_spec(
    ann: ast.AST | None,
    spec_names: frozenset[str] = frozenset({"ModelSpec"}),
) -> bool:
    if ann is None:
        return False
    for sub in ast.walk(ann):
        if isinstance(sub, ast.Name) and sub.id in spec_names:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "ModelSpec":
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and any(
            re.search(rf"\b{re.escape(name)}\b", sub.value) for name in spec_names
        ):
            return True
    return False


def _ag014_owner_is_model(node: ast.AST, var_owners: frozenset[str] = frozenset()) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _AG014_IDENTITY_OWNERS or node.id in var_owners
    if isinstance(node, ast.Attribute):
        return node.attr in _AG014_IDENTITY_OWNERS
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return isinstance(node.slice.value, str) and node.slice.value in _AG014_IDENTITY_OWNERS
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value in _AG014_IDENTITY_OWNERS
    return False


def _ag014_is_identity_expr(
    node: ast.AST,
    tainted: set[str],
    var_owners: frozenset[str] = frozenset(),
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in tainted or node.id in _AG014_IDENTITY_NAMES
    if isinstance(node, ast.Attribute):
        if node.attr in _AG014_IDENTITY_NAMES:
            return True
        return node.attr == "name" and _ag014_owner_is_model(node.value, var_owners)
    if isinstance(node, ast.Subscript):
        if _ag014_is_identity_expr(node.value, tainted, var_owners):
            return True
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
            if key in _AG014_IDENTITY_NAMES:
                return True
            return key == "name" and _ag014_owner_is_model(node.value, var_owners)
        return False
    if isinstance(node, ast.Call):
        return _ag014_call_is_identity(node, tainted, var_owners)
    return False


def _ag014_call_is_identity(
    node: ast.Call,
    tainted: set[str],
    var_owners: frozenset[str] = frozenset(),
) -> bool:
    if isinstance(node.func, ast.Attribute):
        if node.func.attr in {"lower", "upper", "casefold", "strip", "lstrip", "rstrip", "replace", "title"}:
            return _ag014_is_identity_expr(node.func.value, tainted, var_owners)
        if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant):
            key = node.args[0].value
            if not isinstance(key, str):
                return False
            if key in _AG014_IDENTITY_NAMES:
                return True
            return key == "name" and _ag014_owner_is_model(node.func.value, var_owners)
        return False
    if isinstance(node.func, ast.Name):
        if node.func.id == "str" and node.args:
            return _ag014_is_identity_expr(node.args[0], tainted, var_owners)
        if node.func.id == "getattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            key = node.args[1].value
            if not isinstance(key, str):
                return False
            if key in _AG014_IDENTITY_NAMES:
                return True
            return key == "name" and _ag014_owner_is_model(node.args[0], var_owners)
    return False


def _ag014_collect_scopes(
    tree: ast.Module,
) -> tuple[list[ast.AST], list[tuple[ast.arguments, list[ast.AST]]], frozenset[str]]:
    """Collect dispatch candidates and assignment inputs in source traversal order."""
    module_nodes: list[ast.AST] = []
    functions: list[tuple[ast.arguments, list[ast.AST]]] = []
    aliases = {"ModelSpec"}
    candidate_types = {ast.Assign, ast.AnnAssign, ast.Compare, ast.Call, ast.Match, ast.Subscript}
    function_types = {ast.FunctionDef, ast.AsyncFunctionDef}
    ignored_children = {ast.Name, ast.Constant}
    stack: list[tuple[ast.AST, list[ast.AST] | None]] = [
        (stmt, module_nodes) for stmt in reversed(tree.body)
    ]
    while stack:
        node, scope = stack.pop()
        kind = type(node)
        if kind in function_types:
            scope = []
            functions.append((node.args, scope))
            stack.extend((stmt, scope) for stmt in reversed(node.body))
            continue
        if kind is ast.ClassDef:
            # Class bodies are outside the module scope. Walk them to find methods and aliases.
            stack.extend((stmt, None) for stmt in reversed(node.body))
            continue
        if kind is ast.ImportFrom:
            aliases.update(alias.asname or alias.name for alias in node.names if alias.name == "ModelSpec")
            continue
        if kind is ast.Call:
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in {"SourceRef", "TemplateSourceRef"}:
                continue
        if scope is not None and kind in candidate_types:
            scope.append(node)
        for field in reversed(node._fields):
            child = getattr(node, field)
            if isinstance(child, ast.AST) and child._fields and type(child) not in ignored_children:
                stack.append((child, scope))
            elif isinstance(child, list):
                for item in reversed(child):
                    if isinstance(item, ast.AST) and item._fields and type(item) not in ignored_children:
                        stack.append((item, scope))
    return module_nodes, functions, frozenset(aliases)


def _ag014_extract_compiled_regex(
    value: ast.AST,
    str_consts: Mapping[str, str],
    regex_pats: Mapping[str, str],
) -> str | None:
    if isinstance(value, ast.Name):
        return regex_pats.get(value.id)
    if isinstance(value, ast.Call):
        fn = value.func.id if isinstance(value.func, ast.Name) else (
            value.func.attr if isinstance(value.func, ast.Attribute) else ""
        )
        if fn == "compile":
            pat_arg = value.args[0] if value.args else next(
                (kw.value for kw in value.keywords if kw.arg == "pattern"), None,
            )
            if pat_arg is not None:
                return _ag014_fold_str(pat_arg, str_consts)
    return None


def _ag014_unwrap_container_alias(value: ast.AST) -> str | None:
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Call) and len(value.args) == 1 and isinstance(value.args[0], ast.Name):
        fn = value.func.id if isinstance(value.func, ast.Name) else (
            value.func.attr if isinstance(value.func, ast.Attribute) else ""
        )
        if fn in {"frozenset", "set", "tuple", "list", "dict", "MappingProxyType"}:
            return value.args[0].id
    return None


def _ag014_collect_tables(
    nodes: Sequence[ast.AST],
    base_strs: Mapping[str, str],
    base_tables: Mapping[str, frozenset[str]],
    base_str_sets: Mapping[str, frozenset[str]],
    base_regexes: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, frozenset[str]], dict[str, frozenset[str]], dict[str, str]]:
    str_consts = dict(base_strs)
    tables = dict(base_tables)
    str_sets = dict(base_str_sets)
    regex_pats = dict(base_regexes)
    for node in nodes:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = (node.target,), node.value
        else:
            continue
        folded = _ag014_fold_str(value, str_consts)
        alias_src = _ag014_unwrap_container_alias(value)
        tokens = (
            set(tables[alias_src]) if alias_src and alias_src in tables
            else _ag014_extract_literal_tokens(value, str_consts, allow_native_abi=True)
        )
        all_strs = (
            set(str_sets[alias_src]) if alias_src and alias_src in str_sets
            else _ag014_extract_any_str_literals(value, str_consts)
        )
        compiled_pat = _ag014_extract_compiled_regex(value, str_consts, regex_pats)
        is_container_set = bool(
            (alias_src and alias_src in str_sets)
            or (all_strs and not isinstance(value, ast.Constant) and folded is None)
        )
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if folded is not None:
                str_consts[target.id] = folded
            if tokens:
                tables[target.id] = frozenset(tokens)
            if is_container_set:
                str_sets[target.id] = frozenset(all_strs)
            if compiled_pat is not None:
                regex_pats[target.id] = compiled_pat
    return str_consts, tables, str_sets, regex_pats


def _ag014_collect_taint(
    nodes: Sequence[ast.AST],
    init: set[str],
    init_var_owners: frozenset[str] = frozenset(),
) -> tuple[set[str], frozenset[str]]:
    tainted = set(init)
    var_owners = set(init_var_owners)
    for node in nodes:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = (node.target,), node.value
        else:
            continue
        frozen_owners = frozenset(var_owners)
        if _ag014_owner_is_model(value, frozen_owners):
            for target in targets:
                if isinstance(target, ast.Name):
                    var_owners.add(target.id)
        if _ag014_is_identity_expr(value, tainted, frozen_owners):
            for target in targets:
                if isinstance(target, ast.Name):
                    tainted.add(target.id)
    return tainted, frozenset(var_owners)


def _ag014_tokens_of_operand(
    node: ast.AST,
    str_consts: Mapping[str, str],
    tables: Mapping[str, frozenset[str]],
    *,
    allow_native_abi: bool = False,
) -> set[str]:
    if isinstance(node, ast.Name) and node.id in tables:
        return set(tables[node.id])
    return _ag014_extract_literal_tokens(node, str_consts, allow_native_abi=allow_native_abi)


def _ag014_any_strs_of_operand(
    node: ast.AST,
    str_consts: Mapping[str, str],
    str_sets: Mapping[str, frozenset[str]],
) -> set[str]:
    if isinstance(node, ast.Name) and node.id in str_sets:
        return set(str_sets[node.id])
    return _ag014_extract_any_str_literals(node, str_consts)


def _ag014_check_match(
    rel: PurePosixPath,
    node: ast.Match,
    lineno: int,
    tainted: set[str],
    var_owners: frozenset[str],
    emit: Callable[[int, str, str, str], None],
) -> None:
    subject_is_id = _ag014_is_identity_expr(node.subject, tainted, var_owners)
    for case in node.cases:
        for sub in ast.walk(case.pattern):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                tok = (sub.value.strip() or None) if subject_is_id else _ag014_match_token(sub.value, allow_native_abi=True)
                if tok is not None:
                    emit(
                        int(getattr(sub, "lineno", lineno)), "model_name_match", tok,
                        f"hardcoded model-name match pattern {sub.value!r} forbidden in {rel.as_posix()}",
                    )


def _ag014_check_lookup(
    rel: PurePosixPath,
    container: ast.AST,
    key_expr: ast.AST | None,
    lineno: int,
    str_consts: Mapping[str, str],
    tables: Mapping[str, frozenset[str]],
    str_sets: Mapping[str, frozenset[str]],
    tainted: set[str],
    var_owners: frozenset[str],
    emit: Callable[[int, str, str, str], None],
) -> None:
    key_is_id = key_expr is not None and _ag014_is_identity_expr(key_expr, tainted, var_owners)
    if isinstance(container, ast.Name):
        if container.id in tables:
            for tok in sorted(tables[container.id]):
                emit(
                    lineno, "model_name_table_lookup", f"{container.id}:{tok}",
                    f"model-name dispatch lookup {container.id} ({tok}) forbidden in {rel.as_posix()}",
                )
        elif key_is_id and container.id in str_sets:
            for tok in sorted(str_sets[container.id]):
                emit(
                    lineno, "model_name_table_lookup", f"{container.id}:{tok}",
                    f"model-name dispatch lookup {container.id} ({tok}) forbidden in {rel.as_posix()}",
                )
    elif isinstance(container, ast.Dict):
        keys = (
            _ag014_extract_any_str_literals(container, str_consts)
            if key_is_id else _ag014_extract_literal_tokens(container, str_consts, allow_native_abi=True)
        )
        for tok in sorted(keys):
            emit(
                lineno, "model_name_table_lookup", f"inline_dict:{tok}",
                f"inline model-name dict dispatch ({tok!r}) forbidden in {rel.as_posix()}",
            )


def _ag014_check_call(
    rel: PurePosixPath,
    node: ast.Call,
    lineno: int,
    str_consts: Mapping[str, str],
    tables: Mapping[str, frozenset[str]],
    str_sets: Mapping[str, frozenset[str]],
    regex_pats: Mapping[str, str],
    tainted: set[str],
    var_owners: frozenset[str],
    emit: Callable[[int, str, str, str], None],
) -> None:
    if not isinstance(node.func, ast.Attribute):
        return
    method = node.func.attr
    if method in _AG014_STR_METHODS:
        recv_is_id = _ag014_is_identity_expr(node.func.value, tainted, var_owners)
        for arg in node.args:
            tokens = (
                _ag014_any_strs_of_operand(arg, str_consts, str_sets)
                if recv_is_id else _ag014_tokens_of_operand(arg, str_consts, tables, allow_native_abi=True)
            )
            for tok in sorted(tokens):
                emit(
                    lineno, "model_name_str_method", tok,
                    f"hardcoded model-name .{method}({tok!r}) check forbidden in {rel.as_posix()}; use structural predicates",
                )
    elif method in _AG014_REGEX_METHODS:
        compiled_pat = _ag014_extract_compiled_regex(node.func.value, str_consts, regex_pats)
        if compiled_pat is not None:
            target_arg = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "string"), None,
            )
            target_is_id = target_arg is not None and _ag014_is_identity_expr(target_arg, tainted, var_owners)
            if target_is_id:
                tokens = {compiled_pat.strip()} if compiled_pat.strip() else set()
            else:
                tok = _ag014_match_token(compiled_pat, allow_native_abi=True)
                tokens = {tok} if tok else set()
        else:
            pat_arg = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "pattern"), None,
            )
            if pat_arg is None:
                return
            target_arg = node.args[1] if len(node.args) >= 2 else next(
                (kw.value for kw in node.keywords if kw.arg == "string"), None,
            )
            target_is_id = target_arg is not None and _ag014_is_identity_expr(target_arg, tainted, var_owners)
            tokens = (
                _ag014_any_strs_of_operand(pat_arg, str_consts, str_sets)
                if target_is_id else _ag014_tokens_of_operand(pat_arg, str_consts, tables, allow_native_abi=True)
            )
        for tok in sorted(tokens):
            emit(
                lineno, "model_name_regex", tok,
                f"hardcoded model-name regex .{method}({tok!r}) forbidden in {rel.as_posix()}; use structural predicates",
            )
    elif method == "get":
        key_arg = node.args[0] if node.args else None
        _ag014_check_lookup(
            rel, node.func.value, key_arg, lineno,
            str_consts, tables, str_sets, tainted, var_owners, emit,
        )


def _ag014_scan_scope(
    rel: PurePosixPath,
    nodes: Sequence[ast.AST],
    init_tainted: set[str],
    init_var_owners: frozenset[str],
    base_strs: Mapping[str, str],
    base_tables: Mapping[str, frozenset[str]],
    base_str_sets: Mapping[str, frozenset[str]],
    base_regexes: Mapping[str, str],
    emit: Callable[[int, str, str, str], None],
) -> None:
    str_consts, tables, str_sets, regex_pats = _ag014_collect_tables(
        nodes, base_strs, base_tables, base_str_sets, base_regexes,
    )
    tainted, var_owners = _ag014_collect_taint(nodes, init_tainted, init_var_owners)
    for node in nodes:
        lineno = int(getattr(node, "lineno", 1))
        if isinstance(node, ast.Compare):
            operands = (node.left, *node.comparators)
            has_id = any(_ag014_is_identity_expr(op, tainted, var_owners) for op in operands)
            for operand in operands:
                tokens = (
                    _ag014_any_strs_of_operand(operand, str_consts, str_sets)
                    if has_id else _ag014_tokens_of_operand(operand, str_consts, tables, allow_native_abi=True)
                )
                for tok in sorted(tokens):
                    emit(
                        lineno, "model_name_compare", tok,
                        f"hardcoded model-name comparison ({tok!r}) forbidden in {rel.as_posix()}; use structural predicates",
                    )
        elif isinstance(node, ast.Call):
            _ag014_check_call(
                rel, node, lineno, str_consts, tables, str_sets, regex_pats, tainted, var_owners, emit,
            )
        elif isinstance(node, ast.Match):
            _ag014_check_match(rel, node, lineno, tainted, var_owners, emit)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            _ag014_check_lookup(
                rel, node.value, node.slice, lineno,
                str_consts, tables, str_sets, tainted, var_owners, emit,
            )


def _check_ag014_zero_model_name_branches(rel: PurePosixPath, tree: ast.Module) -> list[Violation]:
    """Enforce full-package AG014: zero per-model-name branching in executable ``mindie_agent/sim/``."""
    pos = rel.as_posix()
    if (
        len(rel.parts) < 3
        or rel.parts[:2] != SIM_PARTS
        or pos in _AG014_CONFIG_EXEMPT_FILES
        or pos.startswith(_AG014_CONFIG_EXEMPT_PREFIXES)
    ):
        return []
    module_nodes, functions, spec_names = _ag014_collect_scopes(tree)
    mod_strs, mod_tables, mod_str_sets, mod_regexes = _ag014_collect_tables(
        module_nodes, {}, {}, {}, {},
    )
    violations: list[Violation] = []
    seen: set[tuple[int, str, str]] = set()

    def _emit(line: int, kind: str, token: str, detail: str) -> None:
        key = (line, kind, token.lower())
        if key not in seen:
            seen.add(key)
            violations.append(Violation("AG014", rel, line, f"AG014:{kind}:{pos}:{key[2]}", detail))

    _ag014_scan_scope(
        rel, module_nodes, set(), frozenset(),
        mod_strs, mod_tables, mod_str_sets, mod_regexes, _emit,
    )
    for args, nodes in functions:
        all_args = (*args.posonlyargs, *args.args, *args.kwonlyargs)
        arg_names = {a.arg for a in all_args if a.arg in _AG014_IDENTITY_NAMES}
        arg_var_owners = frozenset(
            a.arg for a in all_args if _ag014_annotation_is_model_spec(a.annotation, spec_names)
        )
        _ag014_scan_scope(
            rel, nodes, arg_names, arg_var_owners,
            mod_strs, mod_tables, mod_str_sets, mod_regexes, _emit,
        )
    return violations


def check_ag014_manifest(root: Path, *, manifest_text: str | None = None) -> list[Violation]:
    """Flag any model allowlist/denylist in the vLLM Ascend stack manifest."""
    if manifest_text is None:
        disk = resolve_sim_source_path(root, _AG014_MANIFEST_REL)
        if not disk.is_file():
            return []
        manifest_text = disk.read_text(encoding="utf-8")
    try:
        payload = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        return [Violation(
            "AG014", _AG014_MANIFEST_REL, int(getattr(exc, "lineno", 1)),
            f"AG014:manifest_json_invalid:{_AG014_MANIFEST_REL.as_posix()}",
            f"manifest.json is invalid JSON: {exc.msg}",
        )]
    if not isinstance(payload, Mapping):
        return []
    lines = manifest_text.splitlines()
    violations: list[Violation] = []
    for top_key in ("supported_models", "unmerged_pr_models"):
        top_models = payload.get(top_key)
        has_top = (
            (isinstance(top_models, list) and any(str(m).strip() for m in top_models))
            or (isinstance(top_models, Mapping) and any(str(k).strip() for k in top_models))
            or (isinstance(top_models, str) and bool(top_models.strip()))
        )
        if not has_top:
            continue
        marker = f'"{top_key}"'
        line_no = next((n for n, ln in enumerate(lines, start=1) if marker in ln), 1)
        violations.append(Violation(
            "AG014", _AG014_MANIFEST_REL, line_no,
            f"AG014:manifest_top_models:{top_key}",
            f"manifest.json top-level {top_key!r} specifies non-empty models={top_models!r}; "
            "use structural capability_predicates instead",
        ))
    entries = list(payload.get("bindings") or ()) + list(payload.get("mechanisms") or ())
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            continue
        models = entry.get("models")
        has_models = (
            (isinstance(models, list) and any(str(m).strip() for m in models))
            or (isinstance(models, Mapping) and any(str(k).strip() for k in models))
            or (isinstance(models, str) and bool(models.strip()))
        )
        if not has_models:
            continue
        mech_id = str(entry.get("mechanism_id") or f"entry_{idx}")
        marker = f'"mechanism_id": "{mech_id}"'
        line_no = next((n for n, ln in enumerate(lines, start=1) if marker in ln), 1)
        violations.append(Violation(
            "AG014", _AG014_MANIFEST_REL, line_no,
            f"AG014:manifest_models:{mech_id}",
            f"manifest.json binding {mech_id!r} specifies non-empty models={models!r}; "
            "use structural capability_predicates instead",
        ))
    return violations


def _binding_module(recipe) -> str:
    def module_of(builder):
        # functools.wraps copies __module__ even when the wrapper runs elsewhere.
        return getattr(builder, "__globals__", {}).get(
            "__name__", getattr(builder, "__module__", type(builder).__module__),
        )

    def outside_owner(builder):
        return not isinstance(builder, partial) and not _is_governed_module(module_of(builder))

    builder = unwrap(getattr(recipe, "build", getattr(recipe, "lower", recipe)), stop=outside_owner)
    while isinstance(builder, partial):
        builder = unwrap(builder.func, stop=outside_owner)
    return module_of(builder)


def _is_governed_module(module: str) -> bool:
    for prefix in _OWNER_MODULE_PREFIXES:
        if module.startswith(prefix):
            if prefix != _OWNER_MODULE_PREFIXES[0]:
                return True
            name = module.removeprefix(prefix)
            return "." in name or hasattr(sys.modules.get(module), "__path__")
    return False


def _leaf_owner_package(family: str) -> str:
    return _OWNER_MODULE_PREFIXES[0] + _LEAF_FAMILY_PACKAGES.get(family, family)


def _belongs_to_family(module: str, family: str) -> bool:
    owner = _leaf_owner_package(family)
    return _is_governed_module(module) and (module == owner or module.startswith(f"{owner}."))


def _check_leaf_ownership(registry: DefaultLeafFamilyRegistry) -> list[Violation]:
    from mindie_agent.sim.ir.bindings import assert_non_composite_implementation_id

    violations = []
    for descriptor in registry.descriptors():
        family = descriptor.family_name
        kernel = descriptor.kernel
        builder = _binding_module(kernel.build_program)
        owner = type(kernel).__module__
        if not (_belongs_to_family(owner, family) and _belongs_to_family(builder, family)):
            violations.append(Violation(
                "AG006", _LEAF_REGISTRY_PATH, 1, f"AG006:family:{family}:builder",
                f"leaf {family!r} has a foreign kernel owner or builder: {owner}, {builder}",
            ))
        if not descriptor.owned_implementation_ids:
            violations.append(Violation(
                "AG006", _LEAF_REGISTRY_PATH, 1, f"AG006:family:{family}:implementations",
                f"leaf {family!r} must publish implementation IDs",
            ))
        for name in sorted(descriptor.owned_implementation_ids):
            try:
                assert_non_composite_implementation_id(name)
            except ValueError as exc:
                violations.append(Violation(
                    "AG006", _LEAF_REGISTRY_PATH, 1, f"AG006:implementation:{name}",
                    f"leaf {family!r} owns an invalid implementation ID: {exc}",
                ))
    return violations


def verify_ag006_ownership(root: Path | None = None) -> tuple[Violation, ...]:
    """Check all registered implementation owners, dispatch callbacks, and live leaf routing."""
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
    registry = DefaultLeafFamilyRegistry()
    violations = _check_leaf_ownership(registry)

    violations.extend(_verify_live_dispatch(registry))
    violations.extend(_check_shipped_case(root or Path(__file__).resolve().parents[3], registry))
    return tuple(violations)


_CONV_RECIPE = "ascend_causal_conv1d_update"
_GATING_RECIPE = "ascend_gdn_decode_gating"
_GDN_RECURRENT_RECIPE = "ascend_recurrent_gdn_fp32_state"
_BF16_INDEXER_RECIPE = "bf16_lightning_indexer_v2"
_INDEXER_COMPRESSION = 4
_INDEXER_QUERY_HEADS = 4
_INDEXER_HEAD_DIM = 128
_INDEXER_TOPK = 512
_INDEXER_PAGE_SIZE = 128
_INDEXER_CAUSAL_MASK_MODE = 3


def _check_shipped_case(root: Path, registry: DefaultLeafFamilyRegistry) -> list[Violation]:
    import mindie_agent.sim.frontend.driver  # noqa: F401 - register clean-sheet spine hooks
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
    from mindie_agent.sim.hub.evaluator import leaf_occurrence
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.step import StepRequest

    raw = json.loads((root / _SHIPPED_CASE).read_text(encoding="utf-8"))
    spine = CanonicalOriginSpine(parse_case(raw), leaf_registry=Slot.of(registry))
    resolver = Slot.of(DefaultAbiCapabilityResolver())
    violations = []
    for phase, tokens, context in (("prefill", 1024, 0), ("decode", 1, 1024)):
        request = StepRequest(
            phase, tokens=tokens, context=context, sequences=1, scope="model",
            admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
        )
        try:
            environment = spine.resolve_environment(request)
            invocation = spine.resolve_invocation(request, environment=environment)
            plan = spine.compile_physical_plan(invocation.program, invocation, resolver)
            if not any(kernels for _, kernels in plan.kernels_by_rank):
                raise ModelingError("shipped case has no executable kernels")
            for _, kernels in plan.kernels_by_rank:
                for op in kernels:
                    op.validate_executable_abi()
                    descriptor = registry.lookup(leaf_occurrence(op, registry))
                    if not _belongs_to_family(_binding_module(descriptor.kernel.build_program), descriptor.family_name):
                        raise ModelingError(f"foreign leaf builder for {op.occurrence_key}")
        except ValueError as exc:
            violations.append(Violation(
                "AG006", _SHIPPED_CASE, 1, f"AG006:case:{phase}", f"{phase} typed binding failed: {exc}",
            ))
    return violations


def _observe_leaf_program(spine, op, hardware) -> tuple[LeafExecutionProgram, tuple[str, ...]]:
    """Observe every callback returning the program used by typed lowering."""
    previous = sys.getprofile()
    returns = []

    def observe(frame, event, result):
        if event == "return" and frame.f_code.co_name != "lower_kernel":
            returns.append((result, frame.f_globals["__name__"]))

    try:
        sys.setprofile(observe)
        lowered = spine.lower_kernel(op, hardware)
    finally:
        if previous is None or callable(previous):
            sys.setprofile(previous)
        else:
            previous.enable()
    return lowered.source, tuple(module for result, module in returns if result is lowered.source)


def _gdn_decode_probe(registry: DefaultLeafFamilyRegistry):
    from mindie_agent.sim import (
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        SimulationSpec,
        resolve_scenario,
        resolve_step,
    )
    from mindie_agent.sim.frontend import compile_logical_step
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
    from mindie_agent.sim.ir.total_values import Slot

    spec = SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=HardwareTarget(sku="a5"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec), DecodeRequest(bs=1, ctx=1024))
    compiled = compile_logical_step(step)
    spine = CanonicalOriginSpine(
        compiled.build_result.deployment.as_case(), resource_fusion=False, leaf_registry=Slot.of(registry),
    )
    environment = compiled.environment
    plan = compiled.physical_plan
    variant_recipes = {
        "causal_conv_update": _CONV_RECIPE,
        "gdn_decode": _GDN_RECURRENT_RECIPE,
    }
    kernels = tuple(
        (variant_recipes[kernel.spec.variant], kernel)
        for kernel in plan.kernels_by_rank[0][1]
        if isinstance(kernel.spec, RecurrentKernelSpec) and kernel.spec.variant in variant_recipes
    )
    external_recipes = {_GATING_RECIPE, "decode_q_l2norm", "decode_k_l2norm"}
    external = tuple(
        node.op_id
        for node in compiled.verified_program.graph.nodes_by_rank[0][1]
        if node.semantic_kind in {"gdn_gating", "l2norm"}
        or (
            node.execution.lowering.source.present
            and node.execution.lowering.source.value.name in external_recipes
        )
    )
    return spine, environment, kernels, external


def _resolve_probe_abi(environment: ResolvedStepEnvironment, node, layout):
    from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
    from mindie_agent.sim.ir.total_values import Slot

    return DefaultAbiCapabilityResolver().resolve_abi(
        logical_op=node, hw=environment.hardware, cann_abi_snapshot=environment.abi_snapshot,
        stack_policy=environment.stack_policy, quant_binding=environment.checkpoint_quant.layer_bindings[node.layer_idx],
        requested_layout=layout, feature_plan=Slot.of(environment.feature_plan),
    )


def _probe_occurrence(node, family: str, spec, abi) -> PhysicalKernelOp:
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.ir.total_values import Slot

    return PhysicalKernelOp(
        (0, node.stage, 0, node.op_id), (node.op_id,), family, abi, (), (), spec,
        0, Slot.empty(), 0, "eager", (), (),
    )


def _indexer_occurrence(environment: ResolvedStepEnvironment, query_tokens: int, context_tokens: int) -> PhysicalKernelOp:
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    compressed_rows = (context_tokens + query_tokens) // _INDEXER_COMPRESSION
    spec = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk",
        batch_size=1,
        query_tokens=query_tokens,
        scanned_rows=compressed_rows,
        index_heads=_INDEXER_QUERY_HEADS,
        index_dim=_INDEXER_HEAD_DIM,
        block_size=1,
        page_size=_INDEXER_PAGE_SIZE,
        manager_block_size=_INDEXER_PAGE_SIZE,
        topk_items=_INDEXER_TOPK,
        fused_topk=True,
        causal=True,
        compress_ratio=_INDEXER_COMPRESSION,
        request_spans=((query_tokens, query_tokens + context_tokens),),
        query_dtype=DTypeCode.BF16,
        cache_dtype=DTypeCode.BF16,
        head_weight_dtype=DTypeCode.FP32,
        layout_query="TND",
        layout_key="PA_BBND",
        sparse_mode=Slot.of(_INDEXER_CAUSAL_MASK_MODE),
    )
    symbol = "aclnnLightningIndexer"
    node = LogicalOpNode("lightning_indexer", symbol, 0, "decode", (), (), (), (), "")
    abi = _resolve_probe_abi(environment, node, "TND/PA_BBND")
    return _probe_occurrence(node, "sparse_indexer", spec, abi)


def _verify_live_dispatch(registry: DefaultLeafFamilyRegistry) -> list[Violation]:
    from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, ResourceWorkTerms

    spine, environment, kernels, external = _gdn_decode_probe(registry)
    expected = {
        _CONV_RECIPE: ("causal_conv", _CONV_RECIPE),
        _GDN_RECURRENT_RECIPE: ("linear_attention", "ascend_gdn_decode"),
        _BF16_INDEXER_RECIPE: ("sparse_indexer", "aclnnLightningIndexer"),
    }
    indexer = _indexer_occurrence(environment, 1, 1024)
    probes = (*kernels, (_BF16_INDEXER_RECIPE, indexer))
    violations = []
    if external:
        violations.append(Violation(
            "AG006", _SPINE_PATH, 1, "AG006:dispatch:gdn_decode_preprocess",
            f"fused GDN decode must internalize Q/K normalization and gating; observed {external}",
        ))
    for recipe_id, (family, implementation) in expected.items():
        matches = tuple(op for recipe, op in probes if recipe == recipe_id)
        if len(matches) != 1:
            violations.append(Violation(
                "AG006", _SPINE_PATH, 1, f"AG006:dispatch:{recipe_id}",
                f"expected one live occurrence for {recipe_id!r}, found {len(matches)}",
            ))
            continue
        op, = matches
        abi = op.validate_executable_abi()
        program, modules = _observe_leaf_program(spine, op, environment.hardware)
        spec = op.spec
        if recipe_id == _GDN_RECURRENT_RECIPE and (
            spec.kind != "recurrent" or spec.variant != "gdn_decode"
            or not (spec.fused_qk_l2norm_ops and spec.fused_gdn_gate_ops)
            or spec.state_dtype != "fp32"
            or program.total_work.total_aiv_ops < spec.gdn_decode_work()
            or sum(s.work.total_aiv_ops * n for s, n in program.stage_runs()) < spec.gdn_decode_work()
        ):
            violations.append(Violation(
                "AG006", _SPINE_PATH, 1, "AG006:dispatch:gdn_decode_fusion",
                "fused GDN decode must account for Q/K normalization and gate work",
            ))
        if (
            abi.abi_available is not True or type(program) is not LeafExecutionProgram
            or (program.family, program.implementation_id) != (family, implementation)
            or program.lineage.aclnn_symbol != abi.aclnn_symbol
            # Native kernels can consist entirely of tile waves. Require
            # executed work, including branches, and reject empty issue stages.
            or not any(n > 0 and (s.work != ResourceWorkTerms() or s.hbm_accesses) for s, n in program.stage_runs())
            or not modules or any(not _belongs_to_family(module, family) for module in modules)
        ):
            violations.append(Violation(
                "AG006", _SPINE_PATH, 1, f"AG006:dispatch:{recipe_id}",
                f"live recipe {recipe_id!r} must dispatch to {family}/{implementation}; observed {modules}",
            ))
    return violations


def _cache_ledgers(pattern: MemoryAccessPattern | None):
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.runtime.l2_residency import (
        AdmissionMemoryView,
        bind_memory_access,
    )
    from mindie_agent.sim.prediction.runtime.memory_physics import (
        DEFAULT_SECTOR_BYTES,
        AddressRun,
        AddressRunPlan,
        HbmBusSpec,
        MemoryAccessPattern,
        ReuseKey,
    )

    if pattern is None:
        tensor = "ag007_cache_probe"
        logical = DEFAULT_SECTOR_BYTES - 1
        pattern = MemoryAccessPattern(
            tensor, 0, 0, 0, "read", "mte2_aic", logical,
            AddressRunPlan((AddressRun(0, 1, logical, logical),)),
            Slot.of(ReuseKey(0, tensor, 0)),
        )
    capacity = 2 * pattern.runs.aligned_copy_bytes()
    view = Slot.of(AdmissionMemoryView({pattern.die: capacity}, granule_bytes=Slot.of(DEFAULT_SECTOR_BYTES)))
    bus = HbmBusSpec(pattern.die, 1.0, 1.0, 0.0)

    def bind(*, commit):
        return bind_memory_access(
            pattern, view, hbm_bus=bus, copy_hit_bytes_per_ms=1.0,
            copy_miss_bytes_per_ms=1.0, l2_bytes_per_ms=1.0,
            pipe_row_id=pattern.pipe, l2_row_id="l2", commit=commit,
        ).ledger

    return bind(commit=True), bind(commit=False)


def _indexer_query_probe() -> Callable[[int, int], float]:
    from mindie_agent.sim import (
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        SimulationSpec,
        resolve_scenario,
        resolve_step,
    )
    from mindie_agent.sim.frontend import compile_logical_step
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="a5"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    compiled = compile_logical_step(resolve_step(resolve_scenario(spec), DecodeRequest(bs=1, ctx=1024)))
    spine = CanonicalOriginSpine(compiled.build_result.deployment.as_case(), resource_fusion=False)
    environment = compiled.environment

    def physical_flops(query_tokens: int, context_tokens: int) -> float:
        op = _indexer_occurrence(environment, query_tokens, context_tokens)
        program = spine.lower_kernel(op, environment.hardware).source
        if program.useful_flops.status != "present":
            raise ValueError("sparse indexer must publish useful QK work")
        return sum(flops for _, flops in program.useful_flops.value)

    return physical_flops


def _expected_indexer_qk_flops(query_tokens: int, context_tokens: int) -> int:
    # Each query sees complete compressed key groups through its own token.
    pairs = sum((context_tokens + row + 1) // _INDEXER_COMPRESSION
                for row in range(query_tokens))
    return 2 * pairs * _INDEXER_QUERY_HEADS * _INDEXER_HEAD_DIM


def verify_ag007_discrimination(
    query_work: Callable[[int, int], float] | None = None,
    *,
    context_tokens: int = 1024,
    multi_query_tokens: int = 2,
    pattern: MemoryAccessPattern | None = None,
) -> tuple[str, ...]:
    """Return failed physical checks, verifying exact BF16 QK FLOPs by default.

    A custom query probe takes (query_tokens, context_tokens) and returns a
    physical work counter expected to increase with query tokens. A custom
    pattern can exercise a specific cacheable read through the same binder.
    """
    if context_tokens < 0 or multi_query_tokens <= 1:
        raise ValueError("AG007 requires a nonnegative context and a multi-query probe")
    if pattern is not None and pattern.direction != "read":
        raise ValueError("AG007 requires a read access pattern")

    failures = []
    cold, warm = _cache_ledgers(pattern)
    if (
        (cold.logical_tensor_bytes, cold.aligned_transfer_bytes)
        != (warm.logical_tensor_bytes, warm.aligned_transfer_bytes)
    ):
        failures.append("cold and warm L2 reads changed logical or aligned bytes")
    if cold.dram_bus_transaction_bytes <= warm.dram_bus_transaction_bytes:
        failures.append("cold and warm L2 reads must use less DRAM when warm")

    probe = _indexer_query_probe() if query_work is None else query_work
    single = probe(1, context_tokens)
    multiple = probe(multi_query_tokens, context_tokens)
    if not (isfinite(single) and isfinite(multiple) and 0 <= single < multiple):
        failures.append("same-context multi-query plan must increase physical work")
    if query_work is None:
        for query_tokens, actual in ((1, single), (multi_query_tokens, multiple)):
            expected = _expected_indexer_qk_flops(query_tokens, context_tokens)
            if actual != expected:
                failures.append(
                    f"BF16 indexer QK FLOPs for q={query_tokens}, context={context_tokens} "
                    f"must be {expected}, got {actual:g}"
                )
    return tuple(failures)


def verify_ag011_engine_reachability() -> tuple[Violation, ...]:
    """Verify registered leaf modules stay wired and a typed program executes through Engine."""
    from mindie_agent.sim.hub.evaluator import _typed_engine
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
    from mindie_agent.sim.schema.common import ModelingError

    registry = DefaultLeafFamilyRegistry()
    violations: list[Violation] = []
    for descriptor in registry.descriptors():
        module = type(descriptor.kernel).__module__
        family = descriptor.family_name
        try:
            import_module(module)
            import_module(_leaf_owner_package(family))
        except Exception as exc:
            violations.append(Violation(
                "AG011", _LEAF_REGISTRY_PATH, 1, f"AG011:leaf_import:{family}",
                f"registered leaf {family!r} ({module}) failed import: {exc}",
            ))
    try:
        spine, environment, kernels, _ = _gdn_decode_probe(registry)
        op, = (op for recipe, op in kernels if recipe == _GDN_RECURRENT_RECIPE)
        abi = op.validate_executable_abi()
        lowered = spine.lower_kernel(op, environment.hardware)
        if (
            abi.abi_available is not True
            or lowered.source.family != "linear_attention"
            or lowered.source.implementation_id != "ascend_gdn_decode"
        ):
            raise ModelingError("engine probe must lower a native GDN recurrence")
        engine = _typed_engine(environment.hardware, (op,))
        ready = engine.submit("ag011_probe:ready")
        done = lowered.start(engine, "ag011_probe", ready, owner="ag011_probe", stream_events={})
        engine.advance(until=(done,))
        elapsed = done.time
        if elapsed is None or not isfinite(elapsed) or elapsed <= 0.0:
            raise ModelingError(f"runtime.Engine returned invalid duration {elapsed!r}")
    except ValueError as exc:
        violations.append(Violation(
            "AG011", PurePosixPath("mindie_agent/sim/prediction/runtime/engine.py"), 1,
            "AG011:engine_smoke_failed",
            f"runtime.Engine reachability smoke failed: {exc}",
        ))
    return tuple(violations)


def _run_runtime_probe(args: tuple[str, Path]) -> tuple[Violation, ...] | tuple[str, ...]:
    kind, root = args
    if kind == "ag006":
        return verify_ag006_ownership(root)
    if kind == "ag007":
        return verify_ag007_discrimination()
    return verify_ag011_engine_reachability()


def _can_fork_runtime() -> bool:
    if os.name != "posix" or threading.active_count() > 1:
        return False
    if os.environ.get("MINDIE_CI_SERIAL") == "1":
        return False
    return "fork" in multiprocessing.get_all_start_methods() and (os.cpu_count() or 1) >= 3


def scan_runtime(root: Path) -> tuple[Violation, ...]:
    """Load the requested checkout ahead of installed packages for strict checks."""
    src_root = resolve_sim_src_root(root)
    sys.path.insert(0, str(src_root))
    try:
        sim = import_module('mindie_agent.sim')
        if Path(sim.__file__).resolve().parent != (src_root / "mindie_agent" / "sim").resolve():
            raise RuntimeError("strict architecture governance requires the target checkout's runtime")
        if _can_fork_runtime():
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as pool:
                f_own = pool.submit(_run_runtime_probe, ("ag006", root))
                f_disc = pool.submit(_run_runtime_probe, ("ag007", root))
                f_reach = pool.submit(_run_runtime_probe, ("ag011", root))
                ownership = f_own.result()
                discrimination = f_disc.result()
                reachability = f_reach.result()
        else:
            ownership = verify_ag006_ownership(root)
            discrimination = verify_ag007_discrimination()
            reachability = verify_ag011_engine_reachability()
    finally:
        sys.path.remove(str(src_root))
    return ownership + tuple(
        Violation("AG007", _GATE_PATH, 1, f"AG007:{failure}", failure)
        for failure in discrimination
    ) + reachability
