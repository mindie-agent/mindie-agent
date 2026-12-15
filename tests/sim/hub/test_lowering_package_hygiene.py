# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural hygiene, LOC cap, DAG acyclicity, and facade parity guards for ``hub/lowering/``."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Final

import pytest

pytestmark = pytest.mark.tier0

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_LOWERING_DIR: Final[Path] = _REPO_ROOT / "mindie_agent" / "sim" / "hub" / "lowering"
_LEGACY_MONOLITH: Final[Path] = _REPO_ROOT / "mindie_agent" / "sim" / "hub" / "lowering.py"
_MAX_MODULE_LOC: Final[int] = 850
_MAX_TOTAL_CODE_LOC: Final[int] = 8400
_MAX_TOTAL_AST_IF: Final[int] = 800
_MAX_TOTAL_AST_IFEXP: Final[int] = 900
_MAX_TOTAL_AST_LAMBDA: Final[int] = 2
_MAX_LINE_LENGTH: Final[int] = 200
_MAX_TOTAL_NWS_ALL: Final[int] = 440000
_MAX_TOTAL_LSTR_NC: Final[int] = 470000
_MAX_MODULE_COUNT: Final[int] = 15
_MAX_UPSTREAM_BLOCKED_RECIPE_REFS: Final[int] = 0
_QUERY_PORTS_RX: Final[re.Pattern[str]] = re.compile(r"query_ports\b")
_RECIPE_TOKEN_RX: Final[re.Pattern[str]] = re.compile(r"\.recipe\b|\bsource_recipe\b|\brecipe=")
_OPSPEC_TOKEN_RX: Final[re.Pattern[str]] = re.compile(r"\bOpSpec\b")
_LOCAL_SHAPE_RX: Final[re.Pattern[str]] = re.compile(r"\.local_shape\b")
_TEMP_B_RX: Final[re.Pattern[str]] = re.compile(r"TEMP_B")
_EXPECTED_MODULES: Final[frozenset[str]] = frozenset({
    "__init__", "abi_ports", "abi_query", "compile", "contraction_operands", "contractions",
    "kernel_spec", "physical_inputs", "seal", "semantics", "specs_domain", "specs_matrix_attn",
    "ssa_ops", "types", "values",
})
_FORBIDDEN_LAYER_PREFIXES: Final[tuple[str, ...]] = (
    "mindie_agent.sim.hub.rewrite",
    "mindie_agent.sim.hub.optimization",
    "mindie_agent.sim.hub.spine",
    "mindie_agent.sim.export",
    "mindie_agent.sim.frontend",
    "mindie_agent.sim.agent",
)
_FORBIDDEN_CALLS: Final[frozenset[str]] = frozenset({"getattr", "hasattr"})
_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset({"Any", "object"})


def test_lowering_package_loc_cap_layer5_acyclicity_and_hygiene() -> None:
    assert not _LEGACY_MONOLITH.exists(), "monolithic hub/lowering.py must remain dismantled"
    module_files = sorted(_LOWERING_DIR.glob("*.py"))
    assert module_files, "hub/lowering/ package must contain Python submodules"

    modules = {path.stem for path in module_files}
    edges: dict[str, set[str]] = {name: set() for name in modules}
    oversized: list[tuple[str, int]] = []
    local_query_ports_defs: list[tuple[str, int, str]] = []
    query_ports_refs: list[tuple[str, int]] = []
    source_recipe_hits: list[tuple[str, int]] = []
    recipe_hits: list[tuple[str, int]] = []
    layer_violations: list[tuple[str, int, str]] = []
    typing_violations: list[tuple[str, int, str]] = []

    for path in module_files:
        text = path.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        if line_count > _MAX_MODULE_LOC:
            oversized.append((path.name, line_count))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _QUERY_PORTS_RX.search(line):
                query_ports_refs.append((path.name, lineno))
            if _RECIPE_TOKEN_RX.search(line):
                source_recipe_hits.append((path.name, lineno))

        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_query_ports"):
                local_query_ports_defs.append((path.name, node.lineno, node.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    if node.module:
                        target = node.module.split(".")[0]
                        if target in modules:
                            edges[path.stem].add(target)
                    else:
                        for alias in node.names:
                            if alias.name in modules:
                                edges[path.stem].add(alias.name)
                elif node.module and any(
                    node.module == prefix or node.module.startswith(f"{prefix}.")
                    for prefix in _FORBIDDEN_LAYER_PREFIXES
                ):
                    layer_violations.append((path.name, node.lineno, node.module))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == prefix or alias.name.startswith(f"{prefix}.")
                        for prefix in _FORBIDDEN_LAYER_PREFIXES
                    ):
                        layer_violations.append((path.name, node.lineno, alias.name))
            elif isinstance(node, ast.Attribute):
                if node.attr == "source_recipe":
                    source_recipe_hits.append((path.name, node.lineno))
                elif node.attr == "recipe":
                    recipe_hits.append((path.name, node.lineno))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _FORBIDDEN_CALLS
            ):
                typing_violations.append((path.name, node.lineno, node.func.id))
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
                typing_violations.append((path.name, node.lineno, node.id))

    color: dict[str, int] = {name: 0 for name in modules}
    cycles: list[list[str]] = []

    def _visit(node_name: str, stack: list[str]) -> None:
        color[node_name] = 1
        for dep in sorted(edges[node_name]):
            if color[dep] == 1:
                cycles.append([*stack[stack.index(dep):], dep])
            elif color[dep] == 0:
                _visit(dep, [*stack, dep])
        color[node_name] = 2

    for name in sorted(modules):
        if color[name] == 0:
            _visit(name, [name])

    assert not oversized, f"hub/lowering modules exceed {_MAX_MODULE_LOC} LOC: {oversized}"
    assert not local_query_ports_defs, f"local def *_query_ports must stay deleted: {local_query_ports_defs}"
    assert not query_ports_refs, f"query_ports references must stay zero in hub/lowering/: {query_ports_refs}"
    assert not source_recipe_hits, f".source_recipe dispatches must stay zero: {source_recipe_hits}"
    assert len(recipe_hits) <= _MAX_UPSTREAM_BLOCKED_RECIPE_REFS, (
        f".recipe refs exceeded ratchet ({len(recipe_hits)} > {_MAX_UPSTREAM_BLOCKED_RECIPE_REFS}): {recipe_hits}"
    )
    assert any(edges.values()), "internal import graph for hub/lowering/ must not be empty"
    assert not cycles, f"internal cycles in hub/lowering/: {cycles}"
    assert not layer_violations, f"Layer-5 boundary violations in hub/lowering/: {layer_violations}"
    assert not typing_violations, f"forbidden Any/object/getattr/hasattr in hub/lowering/: {typing_violations}"


def test_lowering_package_facade_reexports_all_callers() -> None:
    pkg = importlib.import_module("mindie_agent.sim.hub.lowering")
    pkg_namespace = vars(pkg)
    exported = set(pkg.__all__)
    missing_attr: list[tuple[str, str]] = []
    missing_all: list[tuple[str, str]] = []

    for root in (_REPO_ROOT / "mindie_agent", _REPO_ROOT / "tests"):
        for path in root.rglob("*.py"):
            if _LOWERING_DIR in path.parents:
                continue
            source = path.read_text(encoding="utf-8")
            if "hub.lowering" not in source:
                continue
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "mindie_agent.sim.hub.lowering":
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in pkg_namespace:
                            missing_attr.append((str(path.relative_to(_REPO_ROOT)), alias.name))
                        if alias.name not in exported:
                            missing_all.append((str(path.relative_to(_REPO_ROOT)), alias.name))

    assert not missing_attr, f"missing attributes on mindie_agent.sim.hub.lowering: {missing_attr}"
    assert not missing_all, f"symbols imported by callers missing from __all__: {missing_all}"


def test_lowering_package_true_subtraction_pure_ssa_and_zero_private_sibling_imports() -> None:
    module_files = sorted(_LOWERING_DIR.glob("*.py"))
    assert len(module_files) <= _MAX_MODULE_COUNT
    assert {path.stem for path in module_files} == _EXPECTED_MODULES

    total_code_loc = 0
    total_ast_if = 0
    total_ast_ifexp = 0
    total_ast_lambda = 0
    total_nws_all = 0
    total_lstr_nc = 0
    overlong_lines: list[tuple[str, int, int]] = []
    single_line_defs: list[tuple[str, int, str]] = []
    private_sibling_imports: list[tuple[str, int, str]] = []
    core_opspec_hits: list[tuple[str, int]] = []
    core_local_shape_hits: list[tuple[str, int]] = []
    temp_b_hits: list[tuple[str, int]] = []

    for path in module_files:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        total_code_loc += sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))
        total_nws_all += sum(len("".join(line.split())) for line in lines)
        total_lstr_nc += sum(
            len(line.strip()) for line in lines if line.strip() and not line.strip().startswith("#")
        )
        for lineno, line in enumerate(lines, start=1):
            if len(line) > _MAX_LINE_LENGTH:
                overlong_lines.append((path.name, lineno, len(line)))
            if _OPSPEC_TOKEN_RX.search(line):
                core_opspec_hits.append((path.name, lineno))
            if _LOCAL_SHAPE_RX.search(line):
                core_local_shape_hits.append((path.name, lineno))
            if _TEMP_B_RX.search(line):
                temp_b_hits.append((path.name, lineno))
        tree = ast.parse(text, filename=str(path))
        total_ast_if += sum(isinstance(node, ast.If) for node in ast.walk(tree))
        total_ast_ifexp += sum(isinstance(node, ast.IfExp) for node in ast.walk(tree))
        total_ast_lambda += sum(isinstance(node, ast.Lambda) for node in ast.walk(tree))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == node.end_lineno:
                single_line_defs.append((path.name, node.lineno, node.name))
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for alias in node.names:
                    if alias.name.startswith("_"):
                        private_sibling_imports.append((path.name, node.lineno, alias.name))

    assert total_code_loc <= _MAX_TOTAL_CODE_LOC, f"code LOC exceeded ratchet: {total_code_loc} > {_MAX_TOTAL_CODE_LOC}"
    assert total_ast_if <= _MAX_TOTAL_AST_IF, f"ast.If exceeded ratchet: {total_ast_if} > {_MAX_TOTAL_AST_IF}"
    assert total_ast_ifexp <= _MAX_TOTAL_AST_IFEXP, (
        f"ast.IfExp exceeded ratchet: {total_ast_ifexp} > {_MAX_TOTAL_AST_IFEXP}"
    )
    assert total_ast_lambda <= _MAX_TOTAL_AST_LAMBDA, (
        f"ast.Lambda exceeded ratchet in hub/lowering/: {total_ast_lambda} > {_MAX_TOTAL_AST_LAMBDA}"
    )
    assert not overlong_lines, f"lines > {_MAX_LINE_LENGTH} chars forbidden: {overlong_lines}"
    assert not single_line_defs, f"single-line defs forbidden: {single_line_defs}"
    assert len(module_files) == _MAX_MODULE_COUNT, (
        f"all {_MAX_MODULE_COUNT} hub/lowering modules must be pure SSA: {len(module_files)}"
    )
    assert total_nws_all <= _MAX_TOTAL_NWS_ALL, (
        f"total NWS_ALL exceeded ratchet: {total_nws_all} > {_MAX_TOTAL_NWS_ALL}"
    )
    assert total_lstr_nc <= _MAX_TOTAL_LSTR_NC, (
        f"total LSTR_NC exceeded ratchet: {total_lstr_nc} > {_MAX_TOTAL_LSTR_NC}"
    )
    assert not private_sibling_imports, f"private sibling imports forbidden: {private_sibling_imports}"
    assert not core_opspec_hits, f"OpSpec forbidden across all hub/lowering/ modules: {core_opspec_hits}"
    assert not core_local_shape_hits, f".local_shape forbidden across all hub/lowering/ modules: {core_local_shape_hits}"
    assert not temp_b_hits, f"TEMP_B bridge markers forbidden across all hub/lowering/ modules: {temp_b_hits}"


def test_lowering_pure_ssa_collective_backfill_and_native_gqa() -> None:
    from mindie_agent.sim.hub.lowering import compile_logical_program, logical_program_nodes
    from mindie_agent.sim.hub.lowering.semantics import algebraic_semantics, semantic_kind
    from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode
    from mindie_agent.sim.ir.domain_types import AxisName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
    from mindie_agent.sim.ir.physical_plan import HcclCommGroup
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    assert callable(compile_logical_program)
    assert callable(logical_program_nodes)

    cache = CacheDtypeBinding(
        main_kv_dtype=DTypeCode.BF16,
        prefill_kv_handoff_dtype=EMPTY_SLOT,
        index_cache_dtype=EMPTY_SLOT,
        mamba_ssm_state_dtype=DTypeCode.FP32,
        mamba_conv_state_dtype=DTypeCode.BF16,
        gdn_prefill_checkpoint_enabled=False,
        kv_layout="PA_BSND",
        fa_quant_mode="none",
        kv_block_size_tokens=128,
    )
    partial_sem = CollectiveSemantics(collective_kind="allreduce", comm_domain="tp", ordered_group_ranks=())
    coll_node = LogicalOpNode(
        op_id="l0.o_allreduce", semantic_kind="allreduce", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (16, 4096), DTypeCode.BF16, 131072),),
        logical_outputs=(TensorSpec("y", (16, 4096), DTypeCode.BF16, 131072),),
        data_deps=(), control_deps=(), quant_role="allreduce",
        semantics=Slot.of(partial_sem),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
    )
    comm_group = HcclCommGroup(group_id="tp:0,1,2,3", ranks=(0, 1, 2, 3), transport="HCCS")
    backfilled = algebraic_semantics(coll_node, cache, None, 0, 0, comm_group=Slot.of(comm_group))
    assert backfilled.present and isinstance(backfilled.value, CollectiveSemantics)
    assert backfilled.value.ordered_group_ranks == (0, 1, 2, 3)
    assert backfilled.value.reduction.present
    assert backfilled.value.comm_domain == "tp"

    gqa_node = LogicalOpNode(
        op_id="l0.gqa", semantic_kind="gqa", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("q", (8, 32, 128), DTypeCode.BF16, 65536),),
        logical_outputs=(TensorSpec("out", (8, 32, 128), DTypeCode.BF16, 65536),),
        data_deps=(), control_deps=(), quant_role="gqa",
    )
    assert semantic_kind(gqa_node) == "gqa"
    assert logical_program_nodes(((0, (gqa_node,)),)) == ((0, (gqa_node,)),)
