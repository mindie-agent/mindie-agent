# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Profiler product CLI, standalone ABI output, and source import contracts."""

import ast
import json
from importlib.util import resolve_name
from io import StringIO
from pathlib import Path

import pytest

from mindie_agent.profiler.cli.main import SUBCOMMANDS, main, run_cli
from mindie_agent.profiler.sim_export import require_sim_export_services
from mindie_agent.profiler.sources.errors import ProfilerUsageError

pytestmark = pytest.mark.tier0


def test_event_identity_uses_snapshot_without_a_direct_reverse_import():
    from mindie_agent.profiler.sources import events

    identity = events.composite_event_identity(
        rank_id="rank0", rank_index=0, source_kind="db", table="TASK",
        device_id="0", stream_id="1", task_id="2", start_ns=100, end_ns=200,
        locator={"row": 1},
    )
    assert identity["payload"]["locator"] == {"row": 1}

    from mindie_agent.profiler.sources import snapshot

    assert snapshot.ProfilerUsageError is events.ProfilerUsageError is ProfilerUsageError
    source = Path(snapshot.__file__).read_text(encoding="utf-8")
    imports = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), snapshot.__package__)
            imports.add(base)
            imports.update(f"{base}.{alias.name}" for alias in node.names)
    assert ProfilerUsageError.__module__ in imports
    assert events.__name__ not in imports


def test_profile_schema_and_help_use_the_alias_name():
    stdout, stderr = StringIO(), StringIO()
    assert run_cli(["profile", "--schema"], stdout=stdout, stderr=stderr) == 0
    doc = json.loads(stdout.getvalue())
    assert doc["schema"] == "mindie-cli-schema/1"
    assert doc["command"] == "mindie profiler profile"
    assert "--root" in {flag for option in doc["options"] for flag in option.get("flags", (option["name"],))}

    help_out = StringIO()
    with pytest.raises(SystemExit) as exc:
        run_cli(["profile", "--help"], stdout=help_out, stderr=stderr)
    assert exc.value.code == 0
    assert "usage: mindie profiler profile" in help_out.getvalue()
    assert "profile" not in SUBCOMMANDS
    assert stderr.getvalue() == ""


@pytest.mark.parametrize(("leaf", "option"), [
    ("abi", "--allowed-phy-ids"),
    ("diff", "--campaign-dir"),
    ("run-plan", "--plan"),
    ("sku", "--sku"),
    ("subgraph", "--observations"),
    ("pr-ab", "--overlay-id"),
])
def test_bench_leaf_schema(leaf, option):
    stdout, stderr = StringIO(), StringIO()
    assert run_cli(["bench", leaf, "--schema"], stdout=stdout, stderr=stderr) == 0
    doc = json.loads(stdout.getvalue())
    assert doc["schema"] == "mindie-cli-schema/1"
    assert doc["command"] == f"mindie profiler bench {leaf}"
    assert option in {entry["name"] for entry in doc["options"]}
    assert stderr.getvalue() == ""


def test_pr_ab_schema_matches_the_inline_execution_parser(capsys):
    from mindie_agent.profiler.bench import pr_overlay

    with pytest.raises(SystemExit) as exc:
        pr_overlay.main(["--schema"])
    assert exc.value.code == 0
    native_doc = json.loads(capsys.readouterr().out)
    native_doc["command"] = "mindie profiler bench pr-ab"
    stdout = StringIO()
    assert run_cli(["bench", "pr-ab", "--schema"], stdout=stdout) == 0
    assert json.loads(stdout.getvalue()) == native_doc


@pytest.mark.parametrize("command", ["inspect-op-abi", "inspect-op"])
def test_inspect_json_envelopes_the_registry_payload(command):
    stdout, stderr = StringIO(), StringIO()
    assert run_cli([command, "--list", "--page", "1", "--json"], stdout=stdout, stderr=stderr) == 0
    doc = json.loads(stdout.getvalue())
    assert doc["schema"] == "mindie.result/1"
    assert doc["payload"]["schema"] == "mindie-op-abi-registry/3"
    assert doc["payload"]["page"] == 1
    assert "stdout_text" not in doc["payload"]
    assert stderr.getvalue() == ""


@pytest.mark.parametrize("page", ["invalid", "0"])
def test_inspect_json_reports_parse_and_usage_errors(page):
    stdout, stderr = StringIO(), StringIO()
    assert run_cli(["inspect-op-abi", "--list", "--page", page, "--json"], stdout=stdout, stderr=stderr) == 2
    doc = json.loads(stdout.getvalue())
    assert doc["schema"] == "mindie.result/1"
    assert doc["exit_code"] == 2
    assert doc["error_code"] == "INVALID_ARGUMENTS"
    assert "page" in doc["message"]
    assert "mindie profiler inspect-op-abi --help" in doc["remediation"]
    assert stderr.getvalue() == ""


def test_inspect_json_output_file_returns_a_receipt(tmp_path):
    target = tmp_path / "registry-page.json"
    stdout, stderr = StringIO(), StringIO()
    args = ["inspect-op-abi", "--list", "--output", str(target), "--json"]
    assert run_cli(args, stdout=stdout, stderr=stderr) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["schema"] == "mindie-op-abi-registry/3"
    doc = json.loads(stdout.getvalue())
    assert doc["schema"] == "mindie.result/1"
    assert doc["payload"] == {"output": str(target)}
    assert stderr.getvalue() == ""


def test_standalone_inspect_accepts_json_flag_and_keeps_raw_payload(capsys):
    assert main(["inspect-op-abi", "--list", "--page", "1", "--json"]) == 0
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert doc["schema"] == "mindie-op-abi-registry/3"
    assert doc["page"] == 1
    assert captured.err == ""


@pytest.mark.parametrize("command", ["sim_export", "sim-export"])
@pytest.mark.parametrize("flags", [[], ["--schema"]])
def test_sim_export_unknown_command_points_to_product_route(command, flags):
    stdout, stderr = StringIO(), StringIO()
    assert run_cli([command, *flags], stdout=stdout, stderr=stderr) == 2
    assert stdout.getvalue() == ""
    assert f"unknown command {command!r}" in stderr.getvalue()
    assert "mindie profiler export-sim-case" in stderr.getvalue()


def test_missing_sim_services_points_to_product_route():
    with pytest.raises(ProfilerUsageError) as exc:
        require_sim_export_services()
    message = str(exc.value)
    assert "Use the product profiler entry point for Sim-backed operations" in message
    assert "mindie profiler export-sim-case" in message
    assert "python3 -m mindie_agent profiler export-sim-case" in message


def test_pr_ab_parser_is_single_source_between_cli_and_bench():
    from mindie_agent.profiler.bench import pr_overlay
    from mindie_agent.profiler.cli import main as cli_main

    assert not hasattr(cli_main, "_pr_ab_schema_parser")
    parser = pr_overlay._pr_ab_parser()
    option_flags = {opt for action in parser._actions for opt in action.option_strings}
    assert {"--repo", "--base", "--candidate", "--overlay-id", "--installed-package-dir", "--trial-cmd"} <= option_flags


def test_repro_op_and_inspect_op_abi_schemas_expose_python_and_page_size():
    for command, flag in (("repro-op", "--python"), ("inspect-op-abi", "--page-size")):
        stdout, stderr = StringIO(), StringIO()
        assert run_cli([command, "--schema"], stdout=stdout, stderr=stderr) == 0
        doc = json.loads(stdout.getvalue())
        assert flag in {entry["name"] for entry in doc["options"]}
        assert stderr.getvalue() == ""
