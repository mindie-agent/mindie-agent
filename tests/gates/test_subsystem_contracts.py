# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify frozen subsystem contracts, dependency direction, schema budgets, and control-plane boundaries."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

SUBSYSTEMS: tuple[str, ...] = (
    "remote",
    "coord",
    "knowledge",
    "diagnostics",
    "check",
    "debugger",
    "mcp",
    "install",
    "offload",
    "integrations",
    "exp",
    "workflows",
)
ALL_API_MODULES: tuple[str, ...] = (
    "mindie_agent.core.api",
    *(f"mindie_agent.{name}.api" for name in SUBSYSTEMS),
)
REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "mindie_agent"


def _module_name_for_path(py_path: Path) -> str:
    rel = py_path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_mindie_imports(py_path: Path, current_module: str) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imports: set[str] = set()
    is_pkg = py_path.name == "__init__.py"
    pkg_parts = current_module.split(".") if is_pkg else current_module.split(".")[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent."):
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                if node.module:
                    target = ".".join((*base_parts, node.module))
                else:
                    target = ".".join(base_parts)
                if target == "mindie_agent" or target.startswith("mindie_agent."):
                    imports.add(target)
            elif node.module and (
                node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
            ):
                imports.add(node.module)
    return imports


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    color: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = color.get(nxt, 0)
            if state == 1:
                idx = stack.index(nxt)
                return [*stack[idx:], nxt]
            if state == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        color[node] = 2
        return None

    for node in sorted(graph):
        if color.get(node, 0) == 0:
            found = dfs(node)
            if found is not None:
                return found
    return None


def test_import_all_frozen_api_modules_and_zero_torch() -> None:
    for name in SUBSYSTEMS:
        importlib.import_module(f"mindie_agent.{name}")
    importlib.import_module("mindie_agent.cli")
    for mod_name in ALL_API_MODULES:
        mod = importlib.import_module(mod_name)
        exports = getattr(mod, "__all__", None)
        if exports is None:
            exports = [
                name for name, value in vars(mod).items()
                if not name.startswith("_") and getattr(value, "__module__", None) == mod_name
            ]
        assert exports, f"{mod_name} exposes no API"
        assert all(hasattr(mod, name) and not name.startswith("_") for name in exports), mod_name
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


def test_core_api_keeps_tier2_lazy_modules_unimported() -> None:
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    script = (
        "import sys; "
        "import mindie_agent.core; "
        "import mindie_agent.core.api; "
        "forbidden = ('mindie_agent.core.cli_kit', 'mindie_agent.core.net', 'mindie_agent.core.dfx_trace'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported lazy Tier-2 core modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_all_contract_dataclasses_are_frozen_with_slots() -> None:
    seen: set[int] = set()
    checked_count = 0

    for mod_name in ALL_API_MODULES:
        mod = importlib.import_module(mod_name)
        mod_dc_count = 0
        for obj in vars(mod).values():
            if not isinstance(obj, type) or not dataclasses.is_dataclass(obj):
                continue
            if not obj.__module__.startswith("mindie_agent."):
                continue
            mod_dc_count += 1
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            checked_count += 1
            params = obj.__dataclass_params__  # type: ignore[attr-defined]
            assert params.frozen is True, f"{obj.__module__}.{obj.__name__} must be frozen=True"
            assert "__slots__" in obj.__dict__, (
                f"{obj.__module__}.{obj.__name__} must use slots=True"
            )
        assert mod_dc_count >= 4, (
            f"{mod_name} exported unexpectedly few dataclasses: {mod_dc_count}"
        )

    assert checked_count >= 100


def test_cross_layer_import_dag_acyclic_and_core_zero_upward_imports() -> None:
    py_files = sorted(p for p in PKG_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    known_modules = {_module_name_for_path(p): p for p in py_files}
    module_graph: dict[str, set[str]] = defaultdict(set)
    subsystem_graph: dict[str, set[str]] = defaultdict(set)

    for mod_name, py_path in known_modules.items():
        imports = _extract_mindie_imports(py_path, mod_name)
        parts = mod_name.split(".")
        src_sub = parts[1] if len(parts) >= 2 else ""

        for imp in imports:
            imp_parts = imp.split(".")
            dst_sub = imp_parts[1] if len(imp_parts) >= 2 else ""

            if src_sub == "core":
                assert dst_sub in ("", "core", "contracts"), (
                    f"core module {mod_name} has forbidden upward import: {imp}"
                )

            if imp in known_modules and imp != mod_name:
                module_graph[mod_name].add(imp)
            if src_sub and dst_sub and dst_sub != src_sub:
                subsystem_graph[src_sub].add(dst_sub)

    mod_cycle = _find_cycle(module_graph)
    assert mod_cycle is None, f"Module import cycle detected: {' -> '.join(mod_cycle)}"

    sub_cycle = _find_cycle(subsystem_graph)
    assert sub_cycle is None, f"Subsystem import cycle detected: {' -> '.join(sub_cycle)}"


def test_knowledge_mcp_tool_schemas_exact_byte_budget() -> None:
    from mindie_agent.knowledge.api import (
        KbExplainRequest,
        KbQueryRequest,
        generate_mcp_tool_schemas,
    )

    kb_query, kb_explain = generate_mcp_tool_schemas()
    assert kb_query["name"] == "kb_query"
    assert kb_explain["name"] == "kb_explain"
    assert kb_query["inputSchema"]["additionalProperties"] is False
    assert kb_explain["inputSchema"]["additionalProperties"] is False
    assert tuple(kb_query["inputSchema"]["properties"]) == tuple(
        f.name for f in dataclasses.fields(KbQueryRequest)
    )
    assert tuple(kb_explain["inputSchema"]["properties"]) == tuple(
        f.name for f in dataclasses.fields(KbExplainRequest)
    )

    query_bytes = json.dumps(kb_query, separators=(",", ":")).encode("utf-8")
    explain_bytes = json.dumps(kb_explain, separators=(",", ":")).encode("utf-8")
    assert len(query_bytes) == 526
    assert len(explain_bytes) == 428
    assert len(query_bytes) + len(explain_bytes) == 954


def test_cli_version_entrypoint(capsys: pytest.CaptureFixture[str]) -> None:
    from mindie_agent import cli

    rc = cli.main(["--version"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip() == "mindie-agent 0.2.0"
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


def test_contract_fail_fast_invariants_smoke() -> None:
    from mindie_agent.coord.api import ContainerBinding
    from mindie_agent.core.api import SubmissionState
    from mindie_agent.exp.api import LoadedNativeLib
    from mindie_agent.integrations.api import SimScreenEntry
    from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
    from mindie_agent.remote.api import RpcResponse

    assert RpcResponse(req_id=1, ok=True).submission_state is SubmissionState.COMMITTED

    with pytest.raises(ValueError, match="ssh_port"):
        ContainerBinding(mode="docker_exec", name="c1", image="img:v1", ssh_port=46000)

    with pytest.raises(ValueError, match="CPU-only simulation"):
        OffloadPolicy(
            tier=WorkloadTier.T3,
            command_domain="sim",
            command_name="sweep",
            requires_npu_lease=True,
        )

    with pytest.raises(ValueError, match="pending"):
        SimScreenEntry(
            candidate_id="cand-1",
            status="screened_out",
            hbm_feasible=False,
            predicted_metric=None,
            infra_error_reason="ssh timeout",
        )

    with pytest.raises(ValueError, match="all-zero"):
        LoadedNativeLib(path="/usr/lib/libfoo.so", sha256="0" * 64)
