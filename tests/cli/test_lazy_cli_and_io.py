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
    # On the aarch64 farm (CPython 3.12.13, 4 KiB pages), VmHWM was 10.55 MiB
    # for Python alone and 10.91 MiB after --version. Importing the profiler's
    # RSS helper alone raised it to about 23.53 MiB, so read VmHWM directly.
    probe_script = (
        "import sys\n"
        "pre = set(sys.modules)\n"
        "from mindie_agent.cli import main\n"
        f"rc = main([{flag!r}])\n"
        "heavy = [m for m in ('torch','torch_npu','sqlite3','json','argparse','pathlib') if m in sys.modules and m not in pre]\n"
        "if sys.platform == 'linux':\n"
        "    with open('/proc/self/status', encoding='ascii') as status:\n"
        "        rss = next(int(line.split()[1]) * 1024 for line in status if line.startswith('VmHWM:'))\n"
        "elif sys.platform == 'win32':\n"
        "    import ctypes\n"
        "    class _PMC(ctypes.Structure):\n"
        "        _fields_ = [('cb', ctypes.c_uint32), ('PageFaultCount', ctypes.c_uint32), "
        "('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t), "
        "('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t), "
        "('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t), "
        "('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]\n"
        "    pmc = _PMC(cb=ctypes.sizeof(_PMC))\n"
        "    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)\n"
        "    assert ok, 'GetProcessMemoryInfo failed'\n"
        "    rss = int(pmc.PeakWorkingSetSize)\n"
        "else:\n"
        "    import resource\n"
        "    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
        "print(f'RSS={rss};HEAVY={\",\".join(heavy)}', file=sys.stderr)\n"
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

    is_slow_spawn_arch = sys.platform == "win32" or (
        sys.platform == "linux" and os.uname().machine.lower() in {"aarch64", "arm64"}
    )
    latency_limit_ms = 120.0 if is_slow_spawn_arch else 25.0
    rss_limit_mib = 24.0 if sys.platform == "win32" else 18.0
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
@pytest.mark.parametrize("flag", ["--help", "--schema"])
def test_coord_lease_renew_routes_to_the_heartbeat_parser(capsys: pytest.CaptureFixture[str], flag: str) -> None:
    assert main(["coord", "lease", "renew", flag]) == 0
    prefixed = capsys.readouterr()
    assert main(["lease", "renew", flag]) == 0
    direct = capsys.readouterr()
    assert prefixed == direct
    assert "--ttl" in prefixed.out


@pytest.mark.tier0
def test_root_cli_help_and_schema_keep_vertical_parsers_lazy() -> None:
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "from mindie_agent.cli.main import main\n"
        "assert main(['--help']) == 0\n"
        "assert main(['--schema']) == 0\n"
        "new_modules = set(sys.modules) - before\n"
        "assert not new_modules & {'argparse', 'json', 'pathlib', 'sqlite3', 'torch', 'torch_npu'}\n"
        "assert not any(name.startswith(('mindie_agent.coord', 'mindie_agent.remote')) for name in new_modules)\n"
    )
    launched = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", probe),
        Deadline.from_timeout(5),
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        env_unset=("MINDIE_OUTPUT_FORMAT",),
    ))
    assert (launched.exit_code, launched.stderr) == (ExitCode.OK, b"")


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
def test_io_args_bom_stripping_stdin_size_cap_and_ps51_utf8(tmp_path: Path) -> None:
    # 1. File with PowerShell 5.1 UTF-8 BOM + Chinese characters
    bom_file = tmp_path / "payload.json"
    bom_file.write_bytes(b"\xef\xbb\xbf" + '{"name": "昇腾910B调优", "k": 1}'.encode())
    loaded = cli_kit.load_json_input_file(bom_file)
    assert loaded == {"name": "昇腾910B调优", "k": 1}

    # 2. Stdin ("-") with real stdlib TextIOWrapper binary buffer containing UTF-8 BOM
    stdin_obj = io.TextIOWrapper(io.BytesIO(b"\xef\xbb\xbf" + b'{"ok": true}'), encoding="utf-8")
    assert cli_kit.load_json_input_file("-", stdin=stdin_obj) == {"ok": True}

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

    # 6. PS5.1 UTF-8 stdio reconfiguration verified in a real child Python process over real OS pipes
    reconf_probe = (
        "import json, os, sys\n"
        "from mindie_agent.core import cli_kit\n"
        "cli_kit.reconfigure_stdio_utf8(skip=True)\n"
        "before_env = os.environ.get('PYTHONUTF8')\n"
        "before_enc = sys.stdout.encoding.lower()\n"
        "cli_kit.reconfigure_stdio_utf8(skip=False)\n"
        "after = {\n"
        "    'before_env': before_env,\n"
        "    'before_enc': before_enc,\n"
        "    'after_env': os.environ.get('PYTHONUTF8'),\n"
        "    'encodings': [sys.stdin.encoding.lower(), sys.stdout.encoding.lower(), sys.stderr.encoding.lower()],\n"
        "    'errors': [sys.stdin.errors, sys.stdout.errors, sys.stderr.errors],\n"
        "    'cjk': '昇腾910B调优',\n"
        "}\n"
        "print(json.dumps(after, ensure_ascii=False))\n"
    )
    proc = run_owned(
        ProcessSpec(
            (sys.executable, "-B", "-c", reconf_probe),
            Deadline.from_timeout(5),
            env_overrides=(("PYTHONPATH", str(REPO_ROOT)), ("PYTHONIOENCODING", "ascii:strict")),
            env_unset=("PYTHONUTF8",),
        )
    )
    assert proc.exit_code == 0 and proc.stderr == b"", proc
    report = json.loads(proc.stdout.decode("utf-8"))
    assert report["before_env"] is None
    assert report["before_enc"] == "ascii"
    assert report["after_env"] == "1"
    assert report["encodings"] == ["utf-8", "utf-8", "utf-8"]
    assert report["errors"] == ["replace", "replace", "replace"]
    assert report["cjk"] == "昇腾910B调优"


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


def _stage_install_cli_override(root: Path, body: str) -> Path:
    pkg_root = root / "override_pkg"
    install_dir = pkg_root / "mindie_agent" / "install"
    install_dir.mkdir(parents=True, exist_ok=True)
    (pkg_root / "mindie_agent" / "__init__.py").write_text(
        "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    (install_dir / "__init__.py").write_text(
        "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    (install_dir / "cli.py").write_text(body, encoding="utf-8")
    return pkg_root


@pytest.mark.tier0
def test_dispatch_rejects_invalid_handler_exit_codes(tmp_path: Path) -> None:
    pkg_root = _stage_install_cli_override(
        tmp_path,
        "import argparse, os\n"
        "VALUES = {'none': None, 'false': False, 'true': True, 'str': '', 'list': []}\n"
        "def _build_uninstall_parser():\n"
        "    p = argparse.ArgumentParser(prog='mindie uninstall')\n"
        "    p.add_argument('--dry-run', action='store_true')\n"
        "    p.add_argument('--json', action='store_true')\n"
        "    return p\n"
        "def run_uninstall_cli(argv):\n"
        "    return VALUES[os.environ['MINDIE_TEST_BAD_RC']]\n",
    )
    harness = (
        "import contextlib, io, json, os\n"
        "from mindie_agent.cli.main import main\n"
        "for key in ('none', 'false', 'true', 'str', 'list'):\n"
        "    os.environ['MINDIE_TEST_BAD_RC'] = key\n"
        "    for as_json in (False, True):\n"
        "        out, err = io.StringIO(), io.StringIO()\n"
        "        argv = ['uninstall', '--dry-run', *(['--json'] if as_json else [])]\n"
        "        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
        "            rc = main(argv)\n"
        "        assert rc == 1, (key, as_json, rc)\n"
        "        if as_json:\n"
        "            assert err.getvalue() == ''\n"
        "            body = json.loads(out.getvalue())\n"
        "            assert (body['error_code'], body['exit_code'], body['is_error']) == ('CLI_HANDLER_RESULT_INVALID', 1, True)\n"
        "        else:\n"
        "            assert out.getvalue() == ''\n"
        "            assert '[CLI_HANDLER_RESULT_INVALID]' in err.getvalue()\n"
    )
    proc = run_owned(
        ProcessSpec(
            (sys.executable, "-B", "-c", harness),
            Deadline.from_timeout(10),
            cwd=tmp_path,
            env_overrides=(("PYTHONPATH", os.pathsep.join((str(pkg_root), str(REPO_ROOT)))),),
            env_unset=("MINDIE_OUTPUT_FORMAT",),
        )
    )
    assert proc.exit_code == 0 and proc.stderr == b"", proc


@pytest.mark.tier0
def test_uninstall_uses_live_help_and_fails_closed_for_missing_bindings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["uninstall", "--help"]) == 0
    assert "--purge-data" in capsys.readouterr().out

    assert main(["uninstall", "--schema"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "--purge-data" in {option["name"] for option in doc["options"]}

    # 1. Missing _build_uninstall_parser fails closed with exit 10 UNINSTALL_UNAVAILABLE.
    no_parser_pkg = _stage_install_cli_override(
        tmp_path / "no_parser",
        "def run_uninstall_cli(argv):\n    return 0\n",
    )
    for flag in ("--help", "--schema"):
        res = run_owned(
            ProcessSpec(
                (sys.executable, "-B", "-m", "mindie_agent", "uninstall", flag, "--json"),
                Deadline.from_timeout(5),
                cwd=tmp_path,
                env_overrides=(("PYTHONPATH", os.pathsep.join((str(no_parser_pkg), str(REPO_ROOT)))),),
                env_unset=("MINDIE_OUTPUT_FORMAT",),
            )
        )
        assert res.exit_code == 10, res
        assert json.loads(res.stdout)["error_code"] == "UNINSTALL_UNAVAILABLE"

    # 2. Missing run_uninstall_cli fails closed with exit 10 UNINSTALL_UNAVAILABLE across all flags.
    no_handler_pkg = _stage_install_cli_override(tmp_path / "no_handler", "# empty broken module\n")
    for extra_argv in (("--help",), ("--schema",), ("--dry-run",)):
        res = run_owned(
            ProcessSpec(
                (sys.executable, "-B", "-m", "mindie_agent", "uninstall", *extra_argv, "--json"),
                Deadline.from_timeout(5),
                cwd=tmp_path,
                env_overrides=(("PYTHONPATH", os.pathsep.join((str(no_handler_pkg), str(REPO_ROOT)))),),
                env_unset=("MINDIE_OUTPUT_FORMAT",),
            )
        )
        assert res.exit_code == 10, res
        body = json.loads(res.stdout)
        assert body["error_code"] == "UNINSTALL_UNAVAILABLE"
        assert body["exit_code"] == 10
