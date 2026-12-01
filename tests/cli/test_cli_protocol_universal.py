# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Universal CLI protocol tests for result envelopes, schemas, and zero-write paths."""

from __future__ import annotations

import ast
import json
import os
import sys
import time
from pathlib import Path

import pytest
from mindie_agent.cli.main import SUBCOMMAND_ROUTES, main
from mindie_agent.core.outcome import Deadline, ExitCode, normalize_exit_code
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned

REPO_ROOT = Path(__file__).resolve().parents[2]

CANONICAL_15_KEYS: frozenset[str] = frozenset(
    {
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
    }
)

ALL_CLI_TARGETS: tuple[str, ...] = tuple(sorted(SUBCOMMAND_ROUTES))


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    base = tmp_path / "iso"
    return {
        "HOME": str(base / "home"),
        "USERPROFILE": str(base / "home"),
        "APPDATA": str(base / "appdata"),
        "LOCALAPPDATA": str(base / "localappdata"),
        "XDG_CONFIG_HOME": str(base / "xdg_cfg"),
        "XDG_DATA_HOME": str(base / "xdg_data"),
        "XDG_CACHE_HOME": str(base / "xdg_cache"),
        "MINDIE_CONFIG_HOME": str(base / "mindie_cfg"),
        "MINDIE_DATA_HOME": str(base / "mindie_data"),
        "MINDIE_DIAGNOSTICS_ROOT": str(base / "mindie_diag"),
        "REMOTE_DEV_AUTH_DIR": str(base / "auth"),
        "UV_CACHE_DIR": str(base / "uv_cache"),
        "TMPDIR": str(base / "tmp"),
        "TEMP": str(base / "tmp"),
        "TMP": str(base / "tmp"),
        "MINDIE_OFFLINE": "1",
        "MINDIE_DISABLE_UPDATE_CHECK": "1",
    }


def _ambient_cli_env_keys() -> tuple[str, ...]:
    return tuple(key for key in os.environ if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")))


@pytest.fixture
def isolated_cli_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in _ambient_cli_env_keys():
        monkeypatch.delenv(key)
    for key, value in _isolated_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    return tmp_path / "iso"


def _run_python(tmp_path: Path, *argv: str) -> ProcessOutcome:
    return run_owned(ProcessSpec(
        (sys.executable, "-B", *argv),
        Deadline.from_timeout(10),
        cwd=tmp_path,
        env_overrides=(
            ("PATH", str(tmp_path / "bin")),
            ("PYTHONPATH", str(REPO_ROOT)),
            *_isolated_env(tmp_path).items(),
        ),
        env_unset=_ambient_cli_env_keys(),
    ))


def _run_cli(tmp_path: Path, *argv: str) -> ProcessOutcome:
    return _run_python(tmp_path, "-m", "mindie_agent", *argv)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        snap[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


@pytest.mark.tier0
def test_cli_main_top_level_imports_strictly_4_stdlib_modules() -> None:
    """Hard cold-start invariant: cli/main.py top-level imports stay strictly {__future__, importlib, os, sys}."""
    src_path = REPO_ROOT / "mindie_agent" / "cli" / "main.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    assert found == {"__future__", "importlib", "os", "sys"}


@pytest.mark.tier0
def test_version_json_emits_canonical_15_key_envelope_without_heavy_imports(
    tmp_path: Path,
) -> None:
    """`version --json` emits all 15 canonical `mindie.result/1` keys with 0 heavy imports & 0 writes."""
    iso_root = tmp_path / "iso"
    probe_code = (
        "import sys; "
        "from mindie_agent.cli.main import main; "
        "rc = main(['version', '--json']); "
        "heavy = [m for m in ('torch', 'torch_npu', 'sqlite3', 'json', 'argparse', 'pathlib') if m in sys.modules]; "
        "assert not heavy, f'heavy modules loaded: {heavy}'; "
        "raise SystemExit(rc)"
    )
    # Measure CLI cold-start imports independently of interpreter site initialization.
    proc = _run_python(tmp_path, "-S", "-c", probe_code)
    assert proc.exit_code == ExitCode.OK, proc.stderr
    assert proc.stderr == b""
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected strictly 1 JSON line, got: {proc.stdout!r}"
    obj = json.loads(lines[0])
    assert obj["schema"] == "mindie.result/1"
    assert set(obj.keys()) >= CANONICAL_15_KEYS, (
        f"Missing canonical keys: {sorted(CANONICAL_15_KEYS - set(obj.keys()))}"
    )
    assert obj["outcome"] == "succeeded"
    assert obj["is_error"] is False
    assert obj["exit_code"] == 0
    assert obj["payload"]["version"] == "0.2.0"
    assert _snapshot_tree(iso_root) == {}


@pytest.mark.tier0
@pytest.mark.parametrize("subcmd", [target for target in ALL_CLI_TARGETS if target != "mcp"])
def test_non_mcp_subcommands_invalid_flag_with_json_emit_strict_result_envelope_zero_stderr(
    subcmd: str,
    capsys: pytest.CaptureFixture[str],
    isolated_cli_home: Path,
) -> None:
    rc = main([subcmd, "--nonexistent-wave3-flag", "--json"])
    captured = capsys.readouterr()

    assert rc == ExitCode.USAGE_ERROR, (subcmd, rc, captured)
    assert captured.err == "", f"{subcmd}: expected 0 raw stderr on --json error, got {captured.err!r}"
    out_lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(out_lines) == 1, f"{subcmd}: expected strictly 1 JSON object on stdout, got {captured.out!r}"
    obj = json.loads(out_lines[0])
    assert obj["schema"] == "mindie.result/1", f"{subcmd}: non-canonical envelope: {obj}"
    assert set(obj.keys()) >= CANONICAL_15_KEYS, (
        f"{subcmd}: missing canonical keys: {sorted(CANONICAL_15_KEYS - set(obj.keys()))}"
    )
    assert obj["is_error"] is True
    assert obj["exit_code"] == 2
    assert obj["outcome"] == "failed"
    assert isinstance(obj["error_code"], str) and obj["error_code"]
    assert _snapshot_tree(isolated_cli_home) == {}, f"{subcmd} wrote to disk on invalid-flag error"


@pytest.mark.tier0
def test_mcp_invalid_flag_emits_startup_diagnostic_on_stderr(tmp_path: Path) -> None:
    proc = _run_cli(tmp_path, "mcp", "--nonexistent-wave3-flag", "--json")
    assert proc.exit_code == ExitCode.USAGE_ERROR, proc
    assert proc.stdout == b""
    diagnostic_line, = proc.stderr.splitlines()
    diagnostic = json.loads(diagnostic_line)
    assert diagnostic["schema"] == "mindie-startup-error/1"
    assert diagnostic["error_code"] == "CONFIG_CORRUPT"
    assert "--nonexistent-wave3-flag" in diagnostic["message"]
    assert _snapshot_tree(tmp_path) == {}


@pytest.mark.tier0
@pytest.mark.parametrize("subcmd", ALL_CLI_TARGETS)
def test_all_subcommands_schema_emits_valid_zero_io_manifest(
    subcmd: str,
    capsys: pytest.CaptureFixture[str],
    isolated_cli_home: Path,
) -> None:
    rc = main([subcmd, "--schema"])
    captured = capsys.readouterr()

    assert rc == 0, f"{subcmd} --schema failed rc={rc} stderr={captured.err!r}"
    assert captured.err == "", f"{subcmd} --schema wrote stderr: {captured.err!r}"
    obj = json.loads(captured.out)
    assert obj.get("schema") == "mindie-cli-schema/1", f"{subcmd} --schema wrong schema: {obj}"
    assert "command" in obj and isinstance(obj["command"], str) and obj["command"]
    assert _snapshot_tree(isolated_cli_home) == {}, f"{subcmd} --schema must perform 0 disk writes"


@pytest.mark.tier0
def test_schema_warm_execution_under_5ms_budget(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Declarative `--schema` stays strictly <5ms once module is loaded."""
    assert main(["version", "--schema"]) == 0
    capsys.readouterr()
    t0 = time.perf_counter()
    rc = main(["version", "--schema"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out)["schema"] == "mindie-cli-schema/1"
    assert elapsed_ms < 5.0, f"version --schema took {elapsed_ms:.2f}ms (> 5ms)"


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("argv", "expected_rc", "error_code"),
    [
        (["--version"], ExitCode.OK, None),
        (["-V"], ExitCode.OK, None),
        (["version"], ExitCode.OK, None),
        (["version", "--json"], ExitCode.OK, None),
        (["--help"], ExitCode.OK, None),
        (["-h"], ExitCode.OK, None),
        (["help"], ExitCode.OK, None),
        (["--schema"], ExitCode.OK, None),
        (["doctor", "--json"], ExitCode.OK, None),
        (["diag", "trace", "--json"], ExitCode.USAGE_ERROR, "TRACE_NOT_FOUND"),
        (["diag", "slow", "--json"], ExitCode.OK, None),
        (["diag", "status", "--json"], ExitCode.OK, None),
        (["install", "--host", "codex", "--dry-run"], ExitCode.OK, None),
        (["kb", "--schema"], ExitCode.OK, None),
        (["workflow", "--schema"], ExitCode.OK, None),
        (["workflow", "list", "--json"], ExitCode.OK, None),
        (["workflow", "status", "nonexistent", "--json"], ExitCode.USAGE_ERROR, "CAMPAIGN_NOT_FOUND"),
        (["workflow", "inspect", "nonexistent", "--json"], ExitCode.USAGE_ERROR, "CAMPAIGN_NOT_FOUND"),
        (["workflow", "calibrate-stack", "--profile", "quick", "--dry-run", "--json"], ExitCode.OK, None),
        (
            ["workflow", "profile-capture", "--mode", "msprof", "--dry-run", "--json"],
            ExitCode.USAGE_ERROR,
            "MISSING_CAPTURE_COMMAND",
        ),
    ],
)
def test_readonly_and_fast_paths_perform_zero_disk_writes(
    argv: list[str], expected_rc: ExitCode, error_code: str | None, tmp_path: Path,
) -> None:
    proc = _run_cli(tmp_path, *argv)
    assert proc.exit_code == expected_rc, (argv, proc)
    assert proc.stderr == b"" and proc.stdout.strip(), (argv, proc)
    if error_code is not None:
        result = json.loads(proc.stdout)
        assert result["schema"] == "mindie.result/1"
        assert result["exit_code"] == expected_rc and result["error_code"] == error_code
    assert _snapshot_tree(tmp_path) == {}


@pytest.mark.tier0
def test_operational_subcommand_records_diagnostics_readable_by_cli(tmp_path: Path) -> None:
    plog = tmp_path / "plog-rank0.log"
    plog.write_text(
        "[ERROR] RUNTIME(1234,python):2026-04-01-12:00:00.000 [engine.cc:123] "
        "ReportExceptProc:Task exception! device_id=0, [aicore exception]\n"
        "[ERROR] ASCENDCL(1234,python):2026-04-01-12:00:00.001 "
        "EH9999: Inner Error! rtStreamSynchronize failed, retCode=507015\n",
        encoding="utf-8", newline="\n",
    )
    triage = _run_cli(tmp_path, "dbg", "triage", "--file", str(plog), "--json")
    assert triage.exit_code == 0 and triage.stderr == b"", triage
    payload = json.loads(triage.stdout)["payload"]
    assert payload["root_cause_code"] == "507015"

    ring_path = Path(_isolated_env(tmp_path)["MINDIE_DIAGNOSTICS_ROOT"]) / "logs" / "debugger" / "slot-0.jsonl"
    events = [json.loads(line) for line in ring_path.read_bytes().splitlines()]
    event, = [record for record in events if record.get("incident_id") == payload["diagnostics_incident_id"]]
    assert event["operation"] == "dbg.triage"
    assert event["classification"]["reason_code"] == "507015"

    before = _snapshot_tree(tmp_path / "iso")
    status = _run_cli(tmp_path, "diag", "status", "--json")
    assert status.exit_code == 0 and status.stderr == b"", status
    status_doc = json.loads(status.stdout)
    assert status_doc["schema"] == "mindie-doctor/1"
    assert status_doc["log_root_files"] >= 1 and status_doc["log_root_bytes"] > 0
    assert _snapshot_tree(tmp_path / "iso") == before


@pytest.mark.tier0
@pytest.mark.parametrize("code, expected", [(5, 1), (10, 10), (11, 11), (130, 130)])
def test_exit_code_normalization(code: int, expected: int) -> None:
    assert normalize_exit_code(code) == expected


@pytest.mark.tier0
def test_check_checkpoint_preserves_domain_exit_in_cli(tmp_path: Path) -> None:
    result = _run_cli(tmp_path, "check", "checkpoint", str(tmp_path / "missing-model"), "--json")
    assert result.exit_code == 3 and result.stderr == b"", result
    doc = json.loads(result.stdout)
    assert doc["exit_code"] == result.exit_code and doc["error_code"] == "CHECKPOINT_PREFLIGHT_FAILED"
    assert doc["payload"]["shard_count"] == 0
    issue, = doc["payload"]["issues"]
    assert issue["code"] == "missing_shard" and issue["severity"] == "error"


@pytest.mark.tier0
@pytest.mark.parametrize("action", ["heartbeat", "release", "reclaim"])
def test_lease_mutations_require_a_single_positional_lease_id(tmp_path: Path, action: str) -> None:
    help_result = _run_cli(tmp_path, "lease", action, "--help")
    assert help_result.exit_code == 0 and help_result.stderr == b"", help_result
    assert b"lease_id" in help_result.stdout and b"--target" in help_result.stdout

    result = _run_cli(tmp_path, "lease", action, "node-a", "lease-123", "--json")
    assert result.exit_code == 2 and result.stderr == b"", result
    doc = json.loads(result.stdout)
    assert doc["exit_code"] == 2 and doc["submission"] == "not_sent"
    assert "lease-123" in doc["message"]


@pytest.mark.tier0
@pytest.mark.parametrize("inventory, error_code", [
    ({"hosts": [{"hostname": "node.example"}]}, "MACHINES_SCHEMA_INVALID"),
    ({
        "schema_version": "mindie-machines/2",
        "machines": {"node-a": {"ssh_host": "192.0.2.10", "ssh_user": "operator", "ssh_port": 65536}},
    }, "MACHINES_SCHEMA_INVALID"),
])
def test_doctor_remote_reports_invalid_machine_inventory(tmp_path: Path, inventory: dict, error_code: str) -> None:
    config_home = Path(_isolated_env(tmp_path)["MINDIE_CONFIG_HOME"])
    config_home.mkdir(parents=True)
    machines = config_home / "machines.json"
    machines.write_text(json.dumps(inventory), encoding="utf-8", newline="\n")

    result = _run_cli(tmp_path, "doctor", "--remote", "--json")
    assert result.exit_code == 1 and result.stderr == b"", result
    doc = json.loads(result.stdout)
    assert doc["remote_checked"] and doc["exit_code"] == 1
    remote, = [item for item in doc["checks"] if item["name"] == "remote"]
    assert remote["status"] == "fail" and remote["error_code"] == error_code
    assert "machines.json" in remote["details"]
    if "machines" in inventory:
        assert "node-a" in remote["details"] and "65536" in remote["details"]
    assert json.loads(machines.read_bytes()) == inventory


@pytest.mark.tier0
def test_kb_query_rejects_active_snapshot_without_feed_pin(tmp_path: Path) -> None:
    kb_root = tmp_path / "kb"
    pointer = kb_root / "snapshots" / "active-pointer.json"
    pointer.parent.mkdir(parents=True)
    original = b'{"schema":"mindie-graded-index/3","file":"index-v3-test.json"}'
    pointer.write_bytes(original)
    result = _run_cli(tmp_path, "kb", "query", "--kb-root", str(kb_root), "aclgraph", "--json")
    assert result.exit_code == 1 and result.stderr == b"", result
    doc = json.loads(result.stdout)
    assert doc["error_code"] == "STATE_CORRUPT" and doc["submission"] == "not_sent"
    assert "missing feed_release_dir" in doc["message"]
    assert pointer.read_bytes() == original
    assert list(pointer.parent.iterdir()) == [pointer]


@pytest.mark.tier0
def test_cold_version_json_escapes_control_characters(tmp_path: Path) -> None:
    version = '0.2.0\x01\b\f\n"\\'
    probe = (
        "import sys, mindie_agent; "
        "from mindie_agent.cli.main import main; "
        f"mindie_agent.__version__ = {version!r}; "
        "rc = main(['version', '--json']); "
        "assert 'json' not in sys.modules; "
        "raise SystemExit(rc)"
    )
    proc = _run_python(tmp_path, "-S", "-c", probe)
    assert proc.exit_code == ExitCode.OK and proc.stderr == b"", proc
    assert json.loads(proc.stdout)["payload"]["version"] == version


@pytest.mark.tier0
@pytest.mark.parametrize("command", ["update", "sharing"])
@pytest.mark.parametrize("flags", [("--json", "status"), ("status", "--json"), ("status",)])
def test_lifecycle_status_honors_json_mode(
    command: str,
    flags: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "--json" not in flags:
        monkeypatch.setenv("MINDIE_OUTPUT_FORMAT", "json")
    assert main([command, *flags]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out)["schema"] == f"mindie-{command}-status/1"


@pytest.mark.tier0
def test_mcp_serve_schema_uses_live_flags_and_removed_alias_is_unknown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["mcp", "serve", "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "--host" in help_text and "--surface" in help_text
    assert main(["mcp", "serve", "--schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert {"--host", "--surface"} <= {option["name"] for option in schema["options"]}
    assert main(["--schema"]) == 0
    assert "mcp-serve" not in json.loads(capsys.readouterr().out)["subcommands"]
    assert main(["mcp-serve", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "UNKNOWN_COMMAND"
