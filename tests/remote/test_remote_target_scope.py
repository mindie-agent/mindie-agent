# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for bare-host vs container target decoupling in remote CLI and MCP schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.mcp.schemas import MAX_TOOLS_LIST_BYTES, build_tool_schemas
from mindie_agent.remote.api import ContainerMode, RemoteError
from mindie_agent.remote.cli import _build_parser
from mindie_agent.remote.target import apply_target_scope, clear_caches, resolve_target

pytestmark = pytest.mark.tier0


def _write_pinned_machines(tmp_path: Path) -> Path:
    machines_path = tmp_path / "machines.json"
    doc: dict[str, Any] = {
        "schema_version": "mindie-machines/2",
        "default_alias": "a5-dev",
        "machines": {
            "a5-dev": {
                "ssh_host": "192.0.2.10",
                "ssh_port": 2222,
                "ssh_user": "tester",
                "identity_file": str(tmp_path / "id_ed25519"),
                "container": {
                    "mode": "docker_exec",
                    "name": "legacy-ctr",
                    "container_id": "a" * 64,
                },
                "containers": {
                    "task-ctr": {
                        "mode": "docker_exec",
                        "name": "task-ctr",
                        "container_id": "b" * 64,
                    },
                },
            },
        },
    }
    machines_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    clear_caches()
    return machines_path


def test_apply_target_scope_decouples_host_and_container(tmp_path: Path) -> None:
    machines_path = _write_pinned_machines(tmp_path)

    # Default alias resolves into pinned container unless overridden
    default_spec = resolve_target("a5-dev", machines_path=machines_path)
    assert default_spec.container_mode is ContainerMode.DOCKER_EXEC
    assert default_spec.container_name == "legacy-ctr"

    # --host-only on explicit alias, omitted default, /container, and -docker suffix
    for raw in ("a5-dev", None, "default", "a5-dev/legacy-ctr", "a5-dev-docker"):
        scoped = apply_target_scope(raw, host_only=True, machines_path=machines_path)
        assert scoped == "a5-dev-host"
        spec = resolve_target(scoped, machines_path=machines_path)
        assert spec.container_mode is ContainerMode.NONE
        assert spec.container_name is None
        assert spec.host == "192.0.2.10"
        assert spec.port == 2222
        assert spec.user == "tester"

    # Preserve :cwd suffix across --host-only and --container
    scoped_host_cwd = apply_target_scope("a5-dev/legacy-ctr:/work/run", host_only=True, machines_path=machines_path)
    assert scoped_host_cwd == "a5-dev-host:/work/run"
    spec_host_cwd = resolve_target(scoped_host_cwd, machines_path=machines_path)
    assert spec_host_cwd.container_mode is ContainerMode.NONE
    assert spec_host_cwd.cwd == "/work/run"

    scoped_ctr = apply_target_scope("a5-dev-host:/work/run", container="isolated-ctr", machines_path=machines_path)
    assert scoped_ctr == "a5-dev/isolated-ctr:/work/run"
    spec_ctr = resolve_target(scoped_ctr, machines_path=machines_path)
    assert spec_ctr.container_mode is ContainerMode.DOCKER_EXEC
    assert spec_ctr.container_name == "isolated-ctr"
    assert spec_ctr.cwd == "/work/run"

    # Mapped container inherits pinned container_id when selected via --container
    scoped_mapped = apply_target_scope("a5-dev", container="task-ctr", machines_path=machines_path)
    spec_mapped = resolve_target(scoped_mapped, machines_path=machines_path)
    assert spec_mapped.container_mode is ContainerMode.DOCKER_EXEC
    assert spec_mapped.container_name == "task-ctr"
    assert spec_mapped.container_id == "b" * 64

    # Inline explicit endpoint strips or replaces container cleanly
    assert apply_target_scope("root@192.0.2.10:2222/old-ctr:/work", host_only=True, machines_path=machines_path) == (
        "root@192.0.2.10:2222:/work"
    )
    assert apply_target_scope("root@192.0.2.10:2222/old-ctr:/work", container="new-ctr", machines_path=machines_path) == (
        "root@192.0.2.10:2222/new-ctr:/work"
    )


def test_apply_target_scope_rejects_conflicts_and_invalid_names(tmp_path: Path) -> None:
    machines_path = _write_pinned_machines(tmp_path)
    with pytest.raises(RemoteError) as exc_conflict:
        apply_target_scope("a5-dev", host_only=True, container="other", machines_path=machines_path)
    assert exc_conflict.value.code == "conflicting_target_scope"

    for bad_ctr in ("", "   ", "bad/name", "bad:name"):
        with pytest.raises(RemoteError) as exc_bad:
            apply_target_scope("a5-dev", container=bad_ctr, machines_path=machines_path)
        assert exc_bad.value.code == "invalid_container_override"


def test_remote_cli_parser_supports_host_only_and_container_flags() -> None:
    parser = _build_parser()
    cases = (
        ["bash", "--target", "a5-dev", "--host-only", "--command", "hostname"],
        ["bash", "--target", "a5-dev", "--container", "task-ctr", "--command", "hostname"],
        ["read", "--target", "a5-dev", "--host-only", "--path", "/etc/hosts"],
        ["ls", "--target", "a5-dev", "--container", "task-ctr", "--path", "/tmp"],
        ["probe", "a5-dev", "--host-only"],
        ["validate", "--target", "a5-dev", "--host-only"],
        ["artifact", "manifest", "--target", "a5-dev", "--host-only", "--remote-path", "/tmp"],
        ["job", "list", "--target", "a5-dev", "--container", "task-ctr"],
    )
    for argv in cases:
        ns = parser.parse_args(argv)
        assert bool(ns.host_only) ^ (ns.container is not None)

    with pytest.raises(SystemExit):
        parser.parse_args(["bash", "--target", "a5-dev", "--host-only", "--container", "c1", "--command", "id"])


def test_mcp_schemas_advertise_host_and_container_target_syntax_within_budget() -> None:
    read_tools = {
        "canonical": "remote_read",
        "claude_wb": "remote_Read",
        "agy": "remote_read_file",
        "codex": "remote_read",
        "kimi": "remote_Read",
    }
    for fam, read_name in read_tools.items():
        schemas = build_tool_schemas(fam, "canonical", surface="all")  # type: ignore[arg-type]
        raw_bytes = len(json.dumps(schemas, separators=(",", ":")).encode("utf-8"))
        assert raw_bytes <= MAX_TOOLS_LIST_BYTES
        by_name = {tool["name"]: tool for tool in schemas}
        for tool in schemas:
            assert len(json.dumps(tool, separators=(",", ":")).encode("utf-8")) <= 450
        desc = by_name[read_name]["inputSchema"]["properties"]["target"].get("description", "")
        assert "<registered-alias>" in desc
        assert "-host" in desc
        assert "/ctr" in desc
