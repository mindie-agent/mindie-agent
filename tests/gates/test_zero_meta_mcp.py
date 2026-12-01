# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hard CI gates for Zero-Meta MCP gateway, 5-family schema budgets, and adapter purity."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.mcp.host_detect import EXPLICIT_HOST_MAP
from mindie_agent.mcp.router import InProcessKernelExecutor
from mindie_agent.mcp.schemas import (
    FORBIDDEN_HOST_CONTROLS,
    MAX_TOOLS_LIST_BYTES,
    MAX_TOOLS_LIST_TOKENS,
    build_tool_schemas,
)
from mindie_agent.mcp.server import create_server
from tests.integration.test_mcp_remote_kb_e2e import (
    HOST_REMOTE_TOOLS,
    _assert_aclgraph_query,
    _encode_jsonl,
    _local_rpc_worker_pool,
    _seed_local_kb,
)
from tests.integration.test_mcp_remote_kb_e2e import (
    isolated_mcp_environment as isolated_mcp_environment,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_DIR = REPO_ROOT / "mindie_agent" / "mcp"

pytestmark = pytest.mark.usefixtures("isolated_mcp_environment")

FORBIDDEN_ADAPTER_IMPORTS: frozenset[str] = frozenset(
    {
        "asyncio",
        "ctypes",
        "fcntl",
        "http",
        "io",
        "msvcrt",
        "multiprocessing",
        "os",
        "pathlib",
        "shutil",
        "signal",
        "socket",
        "sqlite3",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "time",
        "urllib",
    }
)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="local rpc_worker requires POSIX fcntl")
@pytest.mark.parametrize("cli_host", tuple(EXPLICIT_HOST_MAP))
def test_gate_zero_meta_cold_calls_across_all_eight_hosts(tmp_path: Path, cli_host: str) -> None:
    """Call the native read tool and query a real KB before initialize, with no metadata or hooks."""
    data_home = tmp_path / "data"
    kb_engine = create_read_engine(kb_root=_seed_local_kb(data_home))
    tool_name, path_key, _ = HOST_REMOTE_TOOLS[cli_host]

    with _local_rpc_worker_pool(tmp_path) as (pool, target, workspace, recorded_ops):
        filename = "cold-call.txt"
        expected_text = f"Real RPC read through {cli_host}\n"
        atomic_write_text(workspace / filename, expected_text)
        req = _encode_jsonl({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": {"target": target, path_key: filename}},
        }) + _encode_jsonl({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "kb_query",
                "arguments": {
                    "query": "aclgraph capture blocking",
                    "conditions": {"soc": "Ascend910_93"},
                },
            },
        })
        out = io.BytesIO()
        srv = create_server(
            cli_host=cli_host,
            in_stream=io.BytesIO(req),
            out_stream=out,
            executor=InProcessKernelExecutor(kb_engine=kb_engine, rpc_pool=pool),
            data_home=data_home,
            expose_admin=False,
            enable_update_check=False,
            eof_drain_s=8.0,
        )
        assert srv.serve() == 0
        frames = [json.loads(line) for line in out.getvalue().splitlines()]
        assert sorted(frame["id"] for frame in frames) == [1, 2], frames
        results = {frame["id"]: frame["result"] for frame in frames}

        read_result = results[1]
        assert read_result["isError"] is False, read_result
        read_body = json.loads(read_result["content"][0]["text"])
        assert read_body["kind"] == "text"
        assert read_body["content"] == expected_text
        assert recorded_ops == ["read"]
        _assert_aclgraph_query(results[2])


@pytest.mark.tier0
def test_gate_eight_host_schema_byte_and_token_budgets() -> None:
    """Check schema budgets and reserved controls for each explicit host dialect."""
    assert EXPLICIT_HOST_MAP.keys() == HOST_REMOTE_TOOLS.keys()
    for host, (fam, dial) in EXPLICIT_HOST_MAP.items():
        tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        assert len(tools) == 11
        names = {t["name"] for t in tools}
        read_name, path_key, exec_name = HOST_REMOTE_TOOLS[host]
        assert exec_name in names
        read_schema = next(tool["inputSchema"] for tool in tools if tool["name"] == read_name)
        assert path_key in read_schema["required"]
        assert "mindie_interrupt" not in names
        assert "remote_admin" not in names

        compact = json.dumps({"tools": list(tools)}, separators=(",", ":")).encode("utf-8")
        est_tokens = math.ceil(len(compact) / 3.5)
        assert len(compact) <= MAX_TOOLS_LIST_BYTES, f"{fam}/{dial} exceeded 6500 B: {len(compact)}"
        assert est_tokens <= MAX_TOOLS_LIST_TOKENS, f"{fam}/{dial} exceeded 1800 tok: {est_tokens}"

        kb_tools = build_tool_schemas(fam, dial, surface="kb", expose_admin=False)
        kb_bytes = sum(len(json.dumps(t, separators=(",", ":")).encode("utf-8")) for t in kb_tools)
        assert kb_bytes <= 954, f"{fam}/{dial} KB tools exceeded 954 B: {kb_bytes}"

        # With optional admin enabled, still stays within hard ceiling
        tools_adm = build_tool_schemas(fam, dial, surface="all", expose_admin=True)
        assert len(tools_adm) == 12
        compact_adm = json.dumps({"tools": list(tools_adm)}, separators=(",", ":")).encode("utf-8")
        assert len(compact_adm) <= MAX_TOOLS_LIST_BYTES
        assert math.ceil(len(compact_adm) / 3.5) <= MAX_TOOLS_LIST_TOKENS

        # Every exposed schema locks additionalProperties=False and exposes zero forbidden/reserved keys
        for tool in tools_adm:
            schema = tool["inputSchema"]
            assert schema.get("additionalProperties") is False
            props = set(schema.get("properties", {}))
            assert not (props & FORBIDDEN_HOST_CONTROLS)
            assert not any(k.startswith("_mindie_") for k in props)
            assert "request_nonce" not in props
            assert "context_file" not in props


@pytest.mark.tier0
def test_gate_adapters_ast_purity_zero_io_zero_mutable_globals() -> None:
    """AST gate: adapters.py has 0 I/O, 0 subprocess, 0 network, 0 locks, 0 open(), 0 mutable globals."""
    path = MCP_DIR / "adapters.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in FORBIDDEN_ADAPTER_IMPORTS, f"Forbidden import in adapters.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in FORBIDDEN_ADAPTER_IMPORTS, f"Forbidden from-import in adapters.py: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            pytest.fail(f"Forbidden open() call in adapters.py at line {node.lineno}")

    # Module-level assignments must not bind raw mutable dict/list/set literals
    for stmt in tree.body:
        val = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(val, (ast.Dict, ast.List, ast.Set)):
            pytest.fail(f"Mutable module global in adapters.py at line {stmt.lineno}")


@pytest.mark.tier0
def test_gate_router_line_budget_subtraction_and_timeout_before_oserror() -> None:
    """Enforce router.py <250L, guard <15L, receipt honesty <30L, zero legacy artifacts, TimeoutError<OSError."""
    router_path = MCP_DIR / "router.py"
    router_src = router_path.read_text(encoding="utf-8")
    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    router_lines = lic_mod.strip_license_header(router_src).splitlines()
    assert len(router_lines) < 250, f"router.py must stay <250 business lines, got {len(router_lines)}"

    router_tree = ast.parse(router_src, filename=str(router_path))
    funcs = {n.name: n for n in router_tree.body if isinstance(n, ast.FunctionDef)}
    assert (funcs["_check_reserved_keys"].end_lineno - funcs["_check_reserved_keys"].lineno + 1) < 15
    assert (funcs["_apply_receipt_honesty"].end_lineno - funcs["_apply_receipt_honesty"].lineno + 1) < 30

    banned_tokens = ("BindStore", "FORGED_IDENTITY_KEYS", "request_nonce", "torch_npu")
    for py_file in sorted(MCP_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for tok in banned_tokens:
            assert tok not in src, f"Banned legacy token {tok!r} found in {py_file.name}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                seen_timeout = False
                for handler in node.handlers:
                    names = _handler_type_names(handler.type)
                    if "TimeoutError" in names and "OSError" not in names:
                        seen_timeout = True
                    elif "OSError" in names and not seen_timeout:
                        pytest.fail(
                            f"{py_file.name}:{handler.lineno}: except TimeoutError must precede except OSError"
                        )


def _handler_type_names(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Tuple):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_handler_type_names(elt))
        return out
    return set()


def _load_timeout_gate_module() -> Any:
    gate_path = REPO_ROOT / "scripts" / "ci" / "check_timeout_before_oserror.py"
    spec = importlib.util.spec_from_file_location("check_timeout_before_oserror", gate_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.tier0
def test_gate_timeout_before_oserror_ast_rules() -> None:
    """Unit-test AST rules in scripts/ci/check_timeout_before_oserror.py."""
    gate_mod = _load_timeout_gate_module()

    flagged_cases = (
        "try:\n    pass\nexcept OSError:\n    pass\n",
        "try:\n    pass\nexcept (ValueError, OSError):\n    pass\n",
        "try:\n    pass\nexcept FileNotFoundError:\n    pass\nexcept OSError:\n    pass\n",
        "try:\n    pass\nexcept builtins.OSError:\n    pass\n",
        "try:\n    pass\nexcept (TimeoutError, OSError):\n    pass\nexcept OSError:\n    pass\n",
    )
    for idx, src in enumerate(flagged_cases):
        hits = gate_mod.scan_source(src, f"flagged_{idx}.py")
        assert len(hits) == 1, f"Expected 1 violation for case {idx}, got {hits}"

    allowed_cases = (
        "try:\n    pass\nexcept TimeoutError:\n    raise\nexcept OSError:\n    pass\n",
        "try:\n    pass\nexcept (TimeoutError, OSError):\n    pass\n",
        "try:\n    pass\nexcept builtins.TimeoutError:\n    raise\nexcept builtins.OSError:\n    pass\n",
    )
    for idx, src in enumerate(allowed_cases):
        hits = gate_mod.scan_source(src, f"allowed_{idx}.py")
        assert hits == [], f"Expected 0 violations for case {idx}, got {hits}"


@pytest.mark.case_timeout(60)
@pytest.mark.tier0
def test_gate_repo_wide_timeout_before_oserror() -> None:
    'Repo-wide AST gate: every except OSError under mindie_agent/ must follow except TimeoutError.'
    gate_mod = _load_timeout_gate_module()
    violations = gate_mod.check_repo(REPO_ROOT)
    assert violations == [], (
        f"Found {len(violations)} except OSError violation(s):\n" + "\n".join(violations)
    )


@pytest.mark.tier1
@pytest.mark.parametrize("mode", ("installed", "missing", "broken"))
def test_gate_remote_runner_resolvers_do_not_swallow_unexpected_errors(tmp_path: Path, mode: str) -> None:
    alternate_package = tmp_path / mode
    alternate_package.mkdir()
    if mode == "broken":
        atomic_write_text(alternate_package / "remote.py", 'raise RuntimeError("remote initialization failed")\n')
    script = """
import sys
import mindie_agent
from mindie_agent.check import checkpoint, env_check
from mindie_agent.debugger import slim_moe, triage

mode, alternate_package = sys.argv[1:]
resolvers = [
    module._resolve_default_remote_runner
    for module in (checkpoint, env_check, slim_moe, triage)
]
if mode == "installed":
    from mindie_agent.remote import run_remote_python_json
    assert all(resolve() is run_remote_python_json for resolve in resolvers)
else:
    assert "mindie_agent.remote" not in sys.modules
    mindie_agent.__path__ = [alternate_package]
    for resolve in resolvers:
        if mode == "missing":
            assert resolve() is None, resolve.__module__
        else:
            try:
                resolve()
            except RuntimeError as exc:
                assert str(exc) == "remote initialization failed", exc
            else:
                raise AssertionError(f"{resolve.__module__} suppressed a remote import failure")
"""
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", script, mode, str(alternate_package)),
        Deadline.from_timeout(10),
        cwd=REPO_ROOT,
    ))
    assert result.exit_code == 0, result.stderr.decode()
