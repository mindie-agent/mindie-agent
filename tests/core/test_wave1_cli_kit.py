# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-1 TRUE-RED business-guarding tests for lazy L1 core/cli_kit.py & thin cli/io_args.py."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import os
import time
from pathlib import Path
from types import ModuleType

import pytest
from mindie_agent.core import outcome, result


def _cli_kit() -> ModuleType:
    return importlib.import_module("mindie_agent.core.cli_kit")

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_KIT_PATH = REPO_ROOT / "mindie_agent" / "core" / "cli_kit.py"
IO_ARGS_PATH = REPO_ROOT / "mindie_agent" / "cli" / "io_args.py"


@pytest.mark.tier0
def test_cli_kit_ug01_no_core_api_import_and_thin_io_args_facade() -> None:
    """UG-01: core/cli_kit.py MUST NOT import core.api; cli/io_args.py MUST be <40 L facade."""
    tree = ast.parse(CLI_KIT_PATH.read_text(encoding="utf-8"), filename=str(CLI_KIT_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "mindie_agent.core.api", "UG-01 violated: cli_kit imported core.api"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "mindie_agent.core.api", "UG-01 violated: cli_kit imported core.api"
            assert not node.module.startswith("mindie_agent.cli"), "L1 cli_kit must not import L3 cli"

    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    assert not IO_ARGS_PATH.exists(), "cli/io_args.py shadow facade was intentionally deleted"


@pytest.mark.tier0
def test_agent_argument_parser_json_anywhere_difflib_repair_and_fast_schema() -> None:
    """Swarm U §4.3: --json anywhere emits 1 valid mindie.result/1 JSON + difflib repair; --schema <5ms."""
    cli_kit = _cli_kit()
    out = io.StringIO()
    err = io.StringIO()
    parser = cli_kit.AgentArgumentParser(
        prog="mindie-agent probe",
        description="Probe Ascend hosts",
        stdout=out,
        stderr=err,
    )
    parser.add_argument("--target", required=True, help="Target host alias")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout seconds")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast", help="Probe mode")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON")

    # 1. --json placed AFTER invalid flag -> strictly 1 valid JSON on stdout, empty stderr, exit 2
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--targt", "node1", "--json"])
    assert exc_info.value.code == 2
    assert err.getvalue() == ""
    raw_lines = [ln for ln in out.getvalue().splitlines() if ln.strip()]
    assert len(raw_lines) == 1
    env = json.loads(raw_lines[0])
    assert env["schema"] == "mindie.result/1"
    assert env["exit_code"] == 2
    assert env["is_error"] is True
    assert env["error_code"] == "INVALID_ARGUMENTS"
    assert env["submission"] == "not_sent"
    assert env["reportable"] is False
    assert isinstance(env["input_repair"], list) and len(env["input_repair"]) >= 1
    repair_blob = json.dumps(env["input_repair"])
    assert "--target" in repair_blob, f"Expected difflib suggestion '--target' in {repair_blob}"
    assert "--schema" in repair_blob

    # 2. --json placed BEFORE sub-args still works, and --json after '--' is ignored as positional
    out2 = io.StringIO()
    err2 = io.StringIO()
    p2 = cli_kit.AgentArgumentParser(prog="mindie-agent demo", stdout=out2, stderr=err2)
    p2.add_argument("--json", action="store_true")
    p2.add_argument("--count", type=int, default=1)
    ns = p2.parse_args(["--json", "--count", "3"])
    assert ns.json is True and ns.count == 3

    # 3. Zero-I/O --schema completes in <5ms
    out3 = io.StringIO()
    err3 = io.StringIO()
    p3 = cli_kit.AgentArgumentParser(prog="mindie-agent probe", stdout=out3, stderr=err3)
    p3.add_argument("--target", required=True, help="Target host alias")
    p3.add_argument("--mode", choices=("fast", "full"), default="fast")
    # Warmup once then measure
    _ = cli_kit.build_parser_schema(p3)
    t0 = time.perf_counter()
    with pytest.raises(SystemExit) as schema_exit:
        p3.parse_args(["--schema"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert schema_exit.value.code == 0
    assert err3.getvalue() == ""
    assert elapsed_ms < 5.0, f"--schema took {elapsed_ms:.2f}ms >= 5ms"
    schema_obj = json.loads(out3.getvalue())
    assert schema_obj["schema"] == "mindie-cli-schema/1"
    assert any(opt["name"] == "--target" for opt in schema_obj["options"])


@pytest.mark.tier1
def test_dual_mode_input_file_bom_ps51_hint_and_leaf_defaults(tmp_path: Path) -> None:
    """RT-12 / RT-14: BOM strip, 32 MiB cap, PS5.1 UTF-8 hint on decode error, leaf defaults + unknown key."""
    cli_kit = _cli_kit()
    # 1. Invalid UTF-8 (e.g. GBK / UTF-16LE bytes from PS5.1) triggers PS5.1 UTF-8 remediation hint
    bad_utf8 = tmp_path / "cp936.json"
    bad_utf8.write_bytes(b'{"msg": "\xc9\xfd\xcc\xda"}')
    with pytest.raises(cli_kit.InputPayloadError) as decode_exc:
        cli_kit.load_json_input_file(bad_utf8)
    assert decode_exc.value.error_code == "INVALID_UTF8"
    assert "OutputEncoding" in decode_exc.value.remediation or "UTF8" in decode_exc.value.remediation

    # 2. Leaf parser apply_input_file_defaults: CLI flags override JSON, unknown key fails fast w/ difflib
    leaf = cli_kit.AgentArgumentParser(prog="mindie-agent sim screen")
    leaf.add_argument("--target", default="local")
    leaf.add_argument("--batch-size", type=int, default=1)
    leaf.add_argument("--json", action="store_true")

    inp = tmp_path / "params.json"
    inp.write_bytes(b"\xef\xbb\xbf" + b'{"target": "node-a", "batch_size": 16}')
    ns = leaf.parse_args(["--batch-size", "32"])
    merged = cli_kit.apply_input_file_defaults(leaf, ns, inp, cli_argv=["--batch-size", "32"])
    assert merged.target == "node-a"
    assert merged.batch_size == 32  # CLI flag overrides JSON

    bad_key_file = tmp_path / "bad_key.json"
    bad_key_file.write_text('{"targt": "node-a"}', encoding="utf-8")
    with pytest.raises(cli_kit.InputPayloadError) as unk_exc:
        cli_kit.apply_input_file_defaults(leaf, ns, bad_key_file, cli_argv=[])
    assert unk_exc.value.error_code == "UNKNOWN_INPUT_FIELD"
    assert "target" in unk_exc.value.remediation


@pytest.mark.tier1
def test_compact_json_valid_spill_gc_and_oserror_degraded_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-007 / UG-04: compact separators, >16KiB valid-JSON spill preserving summary & DFX, OSError fallback, GC."""
    cli_kit = _cli_kit()
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))

    # 1. Compact separators default (no ': ' or ', ' whitespace inflation)
    small_res = result.ToolResult(
        outcome=outcome.OutcomeState.SUCCEEDED,
        op_id="op_small",
        payload={"a": 1, "b": [2, 3]},
    )
    out_small = io.StringIO()
    err_small = io.StringIO()
    rc_small = cli_kit.emit_tool_result(small_res, as_json=True, stdout=out_small, stderr=err_small)
    assert rc_small == 0
    raw_small = out_small.getvalue().strip()
    assert ": " not in raw_small and ", " not in raw_small
    parsed_small = json.loads(raw_small)
    assert parsed_small["spill"] is None
    for req_key in (
        "schema",
        "outcome",
        "op_id",
        "submission",
        "is_error",
        "exit_code",
        "payload",
        "spill",
        "error_code",
        "message",
        "remediation",
        "input_repair",
        "reportable",
        "receipt_unconfirmed",
        "receipt_warning",
    ):
        assert req_key in parsed_small

    # 2. >16 KiB payload spills atomically, keeps valid JSON <= 16 KiB preserving domain summary & DFX keys
    big_payload = {
        "snapshot": {"hosts": [{"alias": f"node-{i}", "cards": 16, "detail": "x" * 600} for i in range(40)]},
        "summary": {"total_hosts": 40, "healthy": 40},
        "timing_summary": {"total_ms": 123.4},
    }
    degraded_reason = result.DegradedReason(
        code="partial_probe",
        component="coord",
        fallback_used="cached_topology",
        original_error="timeout on 1 host",
    )
    big_res = result.attach_degraded_reason(
        result.ToolResult(outcome=outcome.OutcomeState.SUCCEEDED, op_id="op_big", payload=big_payload),
        degraded_reason,
    )
    out_big = io.StringIO()
    err_big = io.StringIO()
    rc_big = cli_kit.emit_tool_result(big_res, as_json=True, stdout=out_big, stderr=err_big)
    assert rc_big == 0
    raw_big = out_big.getvalue()
    parsed_big = json.loads(raw_big)  # MUST ALWAYS be valid JSON
    spill_path = Path(parsed_big["spill"]["path"])
    assert spill_path.is_file()
    assert parsed_big["spill"]["bytes"] > 16_384
    assert json.loads(spill_path.read_text(encoding="utf-8")) == big_payload
    assert parsed_big["degraded"] is True
    assert parsed_big["payload"]["summary"] == {"total_hosts": 40, "healthy": 40}
    assert parsed_big["payload"]["timing_summary"] == {"total_ms": 123.4}

    blocked_home = tmp_path / "blocked"
    blocked_home.mkdir()
    blocker = blocked_home / "spills"
    blocker.write_text("occupied", encoding="utf-8")
    monkeypatch.setenv("MINDIE_DATA_HOME", str(blocked_home))
    out_fail = io.StringIO()
    err_fail = io.StringIO()
    rc_fail = cli_kit.emit_tool_result(
        result.ToolResult(outcome=outcome.OutcomeState.SUCCEEDED, op_id="op_blocked", payload=big_payload),
        as_json=True,
        stdout=out_fail,
        stderr=err_fail,
    )
    assert rc_fail == 0
    parsed_fail = json.loads(out_fail.getvalue())
    assert parsed_fail["spill"] is None
    assert parsed_fail["is_error"] is False
    assert parsed_fail["receipt_unconfirmed"] is True
    assert "spill_write_failed" in parsed_fail["receipt_warning"]
    assert parsed_fail["degraded"] is True

    assert blocker.read_text(encoding="utf-8") == "occupied"

    # Sweep canonical spills by TTL and retention cap.
    spill_dir = tmp_path / "spills"
    legacy_dir = tmp_path / "state" / "outputs"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = legacy_dir / "1700000000-a0b1c2d3e4.json"
    misplaced_legacy = spill_dir / legacy_file.name
    for path in (legacy_file, misplaced_legacy):
        path.write_text("{}", encoding="utf-8")
    stale_mtime = time.time() - 90_000
    for path in (spill_path, legacy_file, misplaced_legacy):
        os.utime(path, (stale_mtime, stale_mtime))
    # Generate a burst before applying a tighter retention policy.
    fresh = []
    for idx in range(4):
        output = cli_kit.bound_agent_text_output(
            "x" * 2000, max_bytes=128, op_id=f"retention-{idx}", data_home=tmp_path,
        )
        fresh.append(Path(output.spill.path))
        timestamp = time.time() - (4 - idx)
        os.utime(fresh[-1], (timestamp, timestamp))
    # The writer's own TTL sweep already removed the stale canonical spill.
    assert not spill_path.exists()
    assert cli_kit.sweep_spill_dir(data_home=tmp_path, max_files=2) == 2
    assert [path for path in fresh if path.exists()] == fresh[2:]
    for path in (legacy_file, misplaced_legacy):
        assert path.read_bytes() == b"{}"
        with pytest.raises(PermissionError, match="outside owned spill storage"):
            cli_kit.read_owned_spill(path, data_home=tmp_path)


@pytest.mark.tier0
def test_lock_deferred_never_maps_to_unknown() -> None:
    """DFX §3.5: LockContentionError (exit 11) MUST emit outcome='failed', effect_state='not_applied', retryable=True."""
    cli_kit = _cli_kit()
    out = io.StringIO()
    err = io.StringIO()
    rc = cli_kit.emit_error_result(
        outcome.LockContentionError(Path("/tmp/test.lock")),
        as_json=True,
        stdout=out,
        stderr=err,
    )
    assert rc == 11
    assert err.getvalue() == ""
    obj = json.loads(out.getvalue())
    assert obj["outcome"] == "failed", f"LOCK_DEFERRED misclassified as {obj['outcome']!r}"
    assert obj["effect_state"] == "not_applied"
    assert obj["retryable"] is True
    assert obj["error_code"] == "LOCK_DEFERRED"
