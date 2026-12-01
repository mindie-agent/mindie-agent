# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for ultra-thin lazy CLI routing, <25ms/<18MiB cold start, `--input-file`, and exit codes."""

from __future__ import annotations

import ast
import io
import json
import os
import statistics
import sys
from importlib import import_module
from pathlib import Path

import pytest
from mindie_agent.cli.main import SUBCOMMAND_ROUTES, main
from mindie_agent.core import cli_kit
from mindie_agent.core.api import (
    DrvFSUnsupportedError,
    ExitCode,
    LockContentionError,
    OutcomeState,
    PreconditionError,
    TimeoutBudgetError,
    ToolResult,
    attach_receipt_warning,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_CLI_TARGETS: tuple[str, ...] = tuple(sorted(SUBCOMMAND_ROUTES))


def _measure_cold_start_runs(flag: str, runs: int = 10) -> tuple[list[float], list[float]]:
    """Measure actual launches and collect RSS and imports in separate instrumented runs."""
    probe_script = (
        "import sys; "
        "pre = set(sys.modules); "
        "from mindie_agent.cli import main; "
        f"rc = main([{flag!r}]); "
        "heavy = [m for m in ('torch','torch_npu','sqlite3','json','argparse','pathlib') if m in sys.modules and m not in pre]; "
        "from mindie_agent.profiler.memory.process_memory import peak_rss_bytes; "
        "print(f'RSS={peak_rss_bytes()};HEAVY={\",\".join(heavy)}', file=sys.stderr); "
        "raise SystemExit(rc)"
    )
    elapsed_ms: list[float] = []
    rss_mib_list: list[float] = []
    for _ in range(runs):
        launch = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "mindie_agent", flag),
            Deadline.from_timeout(5),
            env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
            env_unset=("MINDIE_OUTPUT_FORMAT",),
        ))
        assert launch.exit_code == ExitCode.OK and launch.stderr == b"", launch
        elapsed_ms.append(launch.elapsed_ms)
        if flag == "--version":
            assert launch.stdout.strip() == b"mindie-agent 0.2.0"
        else:
            assert json.loads(launch.stdout)["schema"] == "mindie-cli-schema/1"

        proc = run_owned(ProcessSpec(
            (sys.executable, "-B", "-c", probe_script),
            Deadline.from_timeout(5),
            env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
            env_unset=("MINDIE_OUTPUT_FORMAT",),
        ))
        assert proc.exit_code == ExitCode.OK, proc
        rss_field, heavy_field = proc.stderr.decode("ascii").strip().split(";")
        assert heavy_field == "HEAVY=", f"Heavy modules leaked on {flag}: {heavy_field}"
        assert rss_field.startswith("RSS=")
        rss_mib_list.append(int(rss_field.removeprefix("RSS=")) / (1024 * 1024))
    return elapsed_ms, rss_mib_list


@pytest.mark.tier1
def test_cli_cold_start_10_runs_latency_and_rss_budget() -> None:
    times_ms, rss_mibs = _measure_cold_start_runs("--version", runs=10)
    median_ms = statistics.median(times_ms)
    peak_rss_mib = max(rss_mibs)

    latency_limit_ms = 50.0 if sys.platform == "win32" else 25.0
    rss_limit_mib = 22.0 if sys.platform == "win32" else 18.0
    assert median_ms < latency_limit_ms, (
        f"CLI --version cold-start median {median_ms:.2f}ms exceeded <{latency_limit_ms}ms "
        f"(samples={[round(x, 2) for x in times_ms]})"
    )
    assert peak_rss_mib < rss_limit_mib, (
        f"CLI --version peak RSS {peak_rss_mib:.2f} MiB exceeded <{rss_limit_mib} MiB "
        f"(samples={[round(x, 2) for x in rss_mibs]})"
    )

    # Root `--schema` shares the exact zero-heavy-import cold-start path.
    schema_ms, schema_rss = _measure_cold_start_runs("--schema", runs=3)
    assert max(schema_rss) < rss_limit_mib
    assert statistics.median(schema_ms) < latency_limit_ms * 2.0


@pytest.mark.tier0
def test_cli_main_top_level_imports_strictly_minimal() -> None:
    src_path = REPO_ROOT / "mindie_agent" / "cli" / "main.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    allowed = {"__future__", "importlib", "os", "sys"}
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    assert found <= allowed, f"Unexpected top-level imports in cli/main.py: {sorted(found - allowed)}"


@pytest.mark.tier0
@pytest.mark.parametrize("command", ALL_CLI_TARGETS)
def test_each_cli_route_resolves_to_a_callable(command: str) -> None:
    module, handler = SUBCOMMAND_ROUTES[command].split(":")
    assert callable(getattr(import_module(module), handler)), (command, module, handler)


@pytest.mark.tier1
@pytest.mark.parametrize(
    "argv",
    [
        ("--version",),
        ("-V",),
        ("version",),
        ("version", "--json"),
        ("--help",),
        ("-h",),
        ("help",),
        (),
        *((command, "--help") for command in ALL_CLI_TARGETS),
    ],
)
def test_live_cli_routes(
    argv: tuple[str, ...], tmp_path: Path, isolate_host_environment: Path,
) -> None:
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "mindie_agent", *argv),
        Deadline.from_timeout(10),
        cwd=tmp_path,
        env_overrides=(
            ("PYTHONPATH", str(REPO_ROOT)),
            ("MINDIE_OFFLINE", "1"),
            ("MINDIE_DISABLE_UPDATE_CHECK", "1"),
        ),
        env_unset=("MINDIE_OUTPUT_FORMAT",),
    ))
    assert result.exit_code == 0 and result.stderr == b"", (argv, result.stderr, result.stdout)
    if argv == ("version", "--json"):
        obj = json.loads(result.stdout)
        assert obj["schema"] == "mindie.result/1"
        assert obj["payload"]["version"] == "0.2.0"
    elif argv in (("--version",), ("-V",), ("version",)):
        assert result.stdout.splitlines() == [b"mindie-agent 0.2.0"]
    else:
        assert b"usage:" in result.stdout.lower(), (argv, result.stdout)
    assert not any(tmp_path.iterdir())
    assert not any((isolate_host_environment / "xdg_data" / "mindie-agent").rglob("*"))


@pytest.mark.tier0
def test_unknown_command_and_json_error_envelope(capsys: pytest.CaptureFixture[str]) -> None:
    rc_text = main(["nonexistent-cmd"])
    err_text = capsys.readouterr().err
    assert rc_text == 2
    assert "unrecognized" in err_text

    rc_json = main(["nonexistent-cmd", "--json"])
    out_json = capsys.readouterr().out
    assert rc_json == 2
    envelope = json.loads(out_json)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["exit_code"] == 2
    assert envelope["is_error"] is True
    assert envelope["error_code"] == "UNKNOWN_COMMAND"


@pytest.mark.tier0
def test_io_args_bom_stripping_stdin_size_cap_and_ps51_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. File with PowerShell 5.1 UTF-8 BOM + Chinese characters
    bom_file = tmp_path / "payload.json"
    bom_file.write_bytes(b"\xef\xbb\xbf" + '{"name": "昇腾910B调优", "k": 1}'.encode())
    loaded = cli_kit.load_json_input_file(bom_file)
    assert loaded == {"name": "昇腾910B调优", "k": 1}

    # 2. Stdin ("-") with raw binary buffer containing UTF-8 BOM
    class _FakeStdin:
        def __init__(self, raw: bytes) -> None:
            self.buffer = io.BytesIO(raw)

    stdin_obj = _FakeStdin(b"\xef\xbb\xbf" + b'{"ok": true}')
    assert cli_kit.load_json_input_file("-", stdin=stdin_obj) == {"ok": True}  # type: ignore[arg-type]

    # 3. StringIO fallback with BOM
    assert cli_kit.load_input_payload("-", stdin=io.StringIO("\ufeffhello")) == "hello"

    # 4. Byte limit enforcement
    with pytest.raises(cli_kit.InputPayloadError) as exc_info:
        cli_kit.load_input_payload(bom_file, max_bytes=8)
    assert exc_info.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_info.value.error_code == "INPUT_TOO_LARGE"

    # 5. Invalid JSON raises InputPayloadError (exit code 2)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8", newline="\n")
    with pytest.raises(cli_kit.InputPayloadError) as bad_info:
        cli_kit.load_json_input_file(bad_json)
    assert bad_info.value.exit_code == ExitCode.USAGE_ERROR

    # 6. PS5.1 UTF-8 stdio reconfiguration
    recorded_reconf: list[tuple[str, str]] = []

    class _DummyStream:
        def reconfigure(self, *, encoding: str, errors: str) -> None:
            recorded_reconf.append((encoding, errors))

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setattr(sys, "stdin", _DummyStream())
    monkeypatch.setattr(sys, "stdout", _DummyStream())
    monkeypatch.setattr(sys, "stderr", _DummyStream())

    cli_kit.reconfigure_stdio_utf8(skip=True)
    assert recorded_reconf == []
    cli_kit.reconfigure_stdio_utf8(skip=False)
    assert os.environ.get("PYTHONUTF8") == "1"
    assert recorded_reconf == [("utf-8", "replace")] * 3


@pytest.mark.tier0
def test_unified_exit_codes_and_receipt_honesty() -> None:
    # Unified exit-code set: 0/1/2/3/4/10/11/130
    expected_codes = frozenset({0, 1, 2, 3, 4, 10, 11, 130})
    assert expected_codes == cli_kit.UNIFIED_EXIT_CODES
    for code in (0, 1, 2, 3, 4, 10, 11, 130):
        assert cli_kit.normalize_exit_code(code) == code
    assert cli_kit.normalize_exit_code(None) == 0
    assert cli_kit.normalize_exit_code(42) == 1

    cases: list[tuple[BaseException, int]] = [
        (TimeoutBudgetError("bad budget"), 2),
        (PreconditionError("PRE", "missing", "fix"), 10),
        (DrvFSUnsupportedError(Path("/mnt/c/db"), "drvfs"), 10),
        (LockContentionError(Path("/tmp/a.lock")), 11),
        (KeyboardInterrupt(), 130),
        (RuntimeError("unexpected"), 1),
    ]
    for exc, expected_rc in cases:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        rc = cli_kit.emit_error_result(exc, as_json=True, stdout=buf_out, stderr=buf_err)
        assert rc == expected_rc
        obj = json.loads(buf_out.getvalue())
        assert obj["schema"] == "mindie.result/1"
        assert obj["exit_code"] == expected_rc
        assert buf_err.getvalue() == ""

    # Receipt Honesty keeps is_error=False and exit_code=0 with receipt_unconfirmed=True
    base = ToolResult(outcome=OutcomeState.SUCCEEDED, op_id="op-1", payload={"saved": True})
    warned = attach_receipt_warning(base, "PROGRESS.md permission denied")
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = cli_kit.emit_tool_result(warned, as_json=True, stdout=out_buf, stderr=err_buf)
    assert rc == 0
    parsed = json.loads(out_buf.getvalue())
    assert parsed["is_error"] is False
    assert parsed["receipt_unconfirmed"] is True
    assert "PROGRESS.md" in parsed["receipt_warning"]


@pytest.mark.tier0
@pytest.mark.parametrize("value", [None, False, True, "", []])
@pytest.mark.parametrize("as_json", [False, True])
def test_dispatch_rejects_invalid_handler_exit_codes(
    value: object, as_json: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.install import cli as install_cli

    monkeypatch.setattr(install_cli, "run_uninstall_cli", lambda argv: value)
    assert main(["uninstall", "--dry-run", *(["--json"] if as_json else [])]) == 1
    captured = capsys.readouterr()
    if as_json:
        assert captured.err == ""
        body = json.loads(captured.out)
        assert (body["error_code"], body["exit_code"], body["is_error"]) == ("CLI_HANDLER_RESULT_INVALID", 1, True)
    else:
        assert captured.out == ""
        assert "[CLI_HANDLER_RESULT_INVALID]" in captured.err


@pytest.mark.tier0
def test_uninstall_uses_live_help_and_fails_closed_for_missing_bindings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.install import cli as install_cli

    assert main(["uninstall", "--help"]) == 0
    assert "--purge-data" in capsys.readouterr().out

    assert main(["uninstall", "--schema"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "--purge-data" in {option["name"] for option in doc["options"]}

    with monkeypatch.context() as missing_parser:
        missing_parser.delattr(install_cli, "_build_uninstall_parser")
        for flag in ("--help", "--schema"):
            assert main(["uninstall", flag, "--json"]) == 10
            assert json.loads(capsys.readouterr().out)["error_code"] == "UNINSTALL_UNAVAILABLE"

    monkeypatch.delattr(install_cli, "run_uninstall_cli")
    for argv in (["--help"], ["--schema"], ["--dry-run"]):
        assert main(["uninstall", *argv, "--json"]) == 10
        body = json.loads(capsys.readouterr().out)
        assert body["error_code"] == "UNINSTALL_UNAVAILABLE"
        assert body["exit_code"] == 10
