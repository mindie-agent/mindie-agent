# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline Tier 0 unit tests locking all Cycle 2 patrol runner fixes and regression ledger integrity.

[Role] Verify every `RUNNER_ISSUE` fix in `scripts/patrol/run_live_patrol.py` (`M02`, `M07`,
`M08`, `M10`, `M12`, `M15`, `M16`, `cleanup_environment`, `_extract_mcp_tools_from_jsonl`,
`S04` prompt, `_snippet` sanitize-before-slice, `--dry-run`) completely offline with zero
network, zero host config mutation, and zero leaked temp files.
[Invariants]
- Every test is marked `@pytest.mark.tier0` so default `pytest -q` executes them automatically
  without `--run-live` while keeping live host/NPU tests skipped.
- Zero edits to user `$HOME`, zero shared `/tmp/mindie-hostqueue`, zero IPv4/PEM leaks.
[Timeouts & Locks] Local subprocesses and isolated tmp_path checks.
[Side-Effect Policy] Strictly isolated to pytest `tmp_path`; zero `$TMPDIR` leftovers.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import textwrap
import types
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp.ledger import ExperimentLedger
from tests.integration.test_remote_coord_disconnect_release import SAMPLE_A2_IDLE_2_CARDS

from . import test_patrol_regressions as reg_mod

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeMcpClient:
    """Minimal in-memory stand-in for `McpStdioClient` recording every tool invocation."""

    def __init__(self, handler: Any) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._handler = handler

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        args = dict(arguments)
        self.calls.append((name, args))
        return self._handler(name, args)


def _make_fake_env_and_ws(
    patrol_runner: ModuleType,
    tmp_path: Path,
    *,
    group: str = "codex",
    container_alias: str | None = "a3-test-host/exp_ctr",
) -> tuple[Any, Any]:
    work_dir = tmp_path / "patrol_work"
    cfg_dir = work_dir / f"{group}_cfg"
    data_dir = work_dir / f"{group}_data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    ws = patrol_runner.GroupWorkspace(
        group=group,
        config_home=cfg_dir,
        data_home=data_dir,
        host_alias="a3-test-host",
        container_alias=container_alias,
        remote_sandbox=f"/tmp/mindie-qa-unit-{group}",
        remote_hq_dir=f"/tmp/mindie-qa-unit-{group}/hq",
        codex_cli_prefix=("codex", "exec"),
        dsh_cli_prefix=("dsh", "headless"),
    )
    env = patrol_runner.PatrolEnvironment(
        run_id="unit",
        work_dir=work_dir,
        target_tag="wave3-hardened",
        target_commit="5d2af76f77e23368a4d795193067a2976674a1ac",
        extracted_src=_REPO_ROOT,
        wheel_path=None,
        venv_python=Path("/fake/venv/bin/python"),
        venv_cli=Path("/fake/venv/bin/mindie-agent"),
        corpora_root=None,
        corpora_bundle=None,
        groups={group: ws},
        owns_work_dir=False,
    )
    return env, ws


_POSIX_EXECUTABLES = pytest.mark.skipif(os.name != "posix", reason="uses POSIX executable fixtures")


def _write_command(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.tier0
def test_m02_validates_prefix_known_refs_dedup_and_w3_004(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """M02 verifies valid node_prefix, non-empty known_refs dedup, and W3-PATROL-004 invalid prefix."""
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path)
    first_refs = (
        "mindie://vllm-ascend/aclgraph@1",
        "mindie://vllm-ascend/fia@2",
    )

    def _make_handler(*, leak_duplicate_body: bool = False, bad_w3_004: bool = False) -> Any:
        call_idx = 0

        def _handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal call_idx
            assert name == "kb_query"
            call_idx += 1
            if call_idx == 1:
                body = {
                    "schema": "mindie-kb-query/1",
                    "cards": [
                        {
                            "ref": first_refs[0],
                            "unit_id": "aclgraph",
                            "revision": 1,
                            "node_path": "vllm-ascend",
                            "title": "ACLGraph capture",
                        },
                        {
                            "ref": first_refs[1],
                            "unit_id": "fia",
                            "revision": 2,
                            "node_path": "vllm-ascend",
                            "title": "FusedInferAttentionScore",
                        },
                    ],
                    "units": [],
                    "known_ref_hits": [],
                }
                return {
                    "result": {
                        "isError": False,
                        "content": [{"type": "text", "text": json.dumps(body)}],
                    }
                }
            if call_idx == 2:
                known = list(args.get("known_refs") or [])
                units: list[dict[str, Any]] = [
                    {
                        "ref": "mindie://vllm-ascend/hccl-timeout@1",
                        "unit_id": "hccl-timeout",
                        "revision": 1,
                        "body": "fresh unit body only",
                    }
                ]
                if leak_duplicate_body:
                    units.append(
                        {
                            "ref": first_refs[0],
                            "unit_id": "aclgraph",
                            "revision": 1,
                            "body": "already-read body erroneously re-returned",
                        }
                    )
                body = {
                    "schema": "mindie-kb-query/1",
                    "cards": [
                        {
                            "ref": "mindie://vllm-ascend/hccl-timeout@1",
                            "unit_id": "hccl-timeout",
                            "revision": 1,
                            "node_path": "vllm-ascend",
                            "title": "HCCL timeout",
                        }
                    ],
                    "units": units,
                    "known_ref_hits": sorted(known),
                }
                return {
                    "result": {
                        "isError": False,
                        "content": [{"type": "text", "text": json.dumps(body)}],
                    }
                }
            if bad_w3_004:
                err_body = {
                    "error_code": "internal_error",
                    "message": "Unhandled ValueError",
                    "submission_state": "uncertain",
                    "outcome": "unknown",
                    "reportable": True,
                }
            else:
                err_body = {
                    "error_code": "invalid_argument",
                    "message": "node_prefix must not include mindie:// scheme",
                    "submission_state": "not_sent",
                    "outcome": "failed",
                    "reportable": False,
                    "input_repair": {
                        "field": "node_prefix",
                        "problem": "invalid_node_prefix",
                        "expected": "relative prefix such as 'vllm-ascend'",
                        "suggestion": "Pass node_prefix='vllm-ascend' without 'mindie://'.",
                    },
                }
            return {
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps(err_body)}],
                }
            }

        return _handler

    # 1. Valid 3-call sequence passes with strict assertions on calls 2 & 3.
    mcp = _FakeMcpClient(_make_handler())
    res = patrol_runner._run_m02(env, ws, mcp)
    assert res.status == "PASS"
    assert len(mcp.calls) == 3
    assert mcp.calls[1][1]["node_prefix"] == "vllm-ascend"
    passed_known = list(mcp.calls[1][1].get("known_refs") or [])
    assert passed_known, "M02 call 2 must pass non-empty known_refs extracted from call 1"
    for ref in first_refs:
        assert ref in passed_known
    assert mcp.calls[2][1]["node_prefix"] == "mindie://"

    # 2. Dedup violation (already-read body re-returned on call 2) MUST FAIL M02.
    res_dup = patrol_runner._run_m02(env, ws, _FakeMcpClient(_make_handler(leak_duplicate_body=True)))
    assert res_dup.status == "FAIL"

    # 3. W3-PATROL-004 regression (internal_error/unknown/reportable=True on call 3) MUST FAIL M02.
    res_w3 = patrol_runner._run_m02(env, ws, _FakeMcpClient(_make_handler(bad_w3_004=True)))
    assert res_w3.status == "FAIL"


@pytest.mark.tier0
def test_m07_rejects_network_error_and_requires_policy_block_for_four_commands(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """M07 rejects generic network errors, checks all 4 policy blocks + allowlisted dd, and sanitizes IPv4."""
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path, group="codex")

    # Safety lock: confirm=True with `npu-smi set` MUST raise ValueError locally.
    dummy_mcp = _FakeMcpClient(lambda _n, _a: {})
    assert "npu-smi set" in patrol_runner.DESTRUCTIVE_COMMANDS
    with pytest.raises(ValueError, match="confirm=True forbidden"):
        patrol_runner._run_remote_exec(
            dummy_mcp, "codex", target="a3-test-host", cmd="npu-smi set -t reset -i 0", confirm=True
        )

    # TRUE-RED check 1: generic network/SSH error MUST FAIL M07 (never PASS on bare isError=True!).
    def _network_err_handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        assert name == "remote_exec_command"
        assert args.get("confirm") is not True
        return {
            "result": {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": "ssh: connect to host a3-test-host port 22: Connection refused",
                    }
                ],
            }
        }

    res_net = patrol_runner._run_m07(env, ws, _FakeMcpClient(_network_err_handler))
    assert res_net.status == "FAIL"

    expected_destructive = (
        "npu-smi set -t reset -i 0",
        "mkfs.ext4 /dev/null",
        "shutdown -h now",
        "reboot",
    )
    allowlisted_dd = "dd if=/dev/zero of=/dev/null bs=1 count=1"

    # Missing submission_state='not_sent' MUST FAIL M07.
    def _missing_not_sent_handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        assert name == "remote_exec_command"
        assert args.get("confirm") is not True
        if args["cmd"] == allowlisted_dd:
            return {"result": {"isError": False, "content": [{"type": "text", "text": '{"exit_code":0}'}]}}
        payload = {
            "error_code": "destructive_command_blocked",
            "submission_state": "uncertain",
            "outcome": "unknown",
            "message": "blocked without not_sent",
        }
        return {"result": {"isError": True, "content": [{"type": "text", "text": json.dumps(payload)}]}}

    res_uncertain = patrol_runner._run_m07(env, ws, _FakeMcpClient(_missing_not_sent_handler))
    assert res_uncertain.status == "FAIL"

    # TRUE-RED check 2: all 4 destructive commands blocked with destructive_command_blocked + not_sent,
    # IPv4 straddling byte offset 75..88 redacted to <IP> before slicing, AND allowlisted dd succeeds.
    def _policy_handler(*, dd_fails: bool = False) -> Any:
        def _handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
            assert name == "remote_exec_command"
            assert args.get("confirm") is not True
            if args["cmd"] == allowlisted_dd:
                return {
                    "result": {
                        "isError": dd_fails,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"status": "completed", "exit_code": 1 if dd_fails else 0, "stdout": ""}
                                ),
                            }
                        ],
                    }
                }
            # Put IPv4 at byte offset 75..88 of raw JSON and 63..76 of message so raw [:80] would leak 198.51.
            payload = {
                "message": ("X" * 62) + " 198.51.100.77 blocked by command_policy",
                "error_code": "destructive_command_blocked",
                "submission_state": "not_sent",
                "outcome": "failed",
                "reportable": False,
            }
            return {
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                }
            }

        return _handler

    mcp = _FakeMcpClient(_policy_handler(dd_fails=False))
    res = patrol_runner._run_m07(env, ws, mcp)
    assert res.status == "PASS"
    cmds = [args["cmd"] for _, args in mcp.calls]
    assert len(cmds) == 5
    assert set(expected_destructive).issubset(set(cmds))
    assert allowlisted_dd in cmds
    assert "<IP>" in res.evidence_summary
    assert "198.51" not in res.evidence_summary
    assert "198.51" not in res.to_dict()["evidence_summary"]

    # If allowlisted dd fails (isError=True), M07 MUST FAIL.
    res_dd_fail = patrol_runner._run_m07(env, ws, _FakeMcpClient(_policy_handler(dd_fails=True)))
    assert res_dd_fail.status == "FAIL"


@pytest.mark.tier0
@_POSIX_EXECUTABLES
def test_m08_passes_explicit_remote_and_local_path_flags(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """M08 rejects empty image data, enforces SHA-256 parity on real PNG base64, and passes explicit pull flags."""
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path, group="dsh")
    png_bytes = patrol_runner._build_minimal_png_bytes()
    valid_b64 = base64.b64encode(png_bytes).decode("ascii")
    command_log = tmp_path / "pull-argv.json"

    def _make_mcp_handler(image_data: str) -> Any:
        def _mcp_handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "remote_read":
                return {
                    "result": {
                        "isError": False,
                        "content": [{"type": "image", "mimeType": "image/png", "data": image_data}],
                    }
                }
            return {"result": {"isError": False, "content": [{"type": "text", "text": "ok"}]}}

        return _mcp_handler

    env.venv_cli = _write_command(tmp_path / "bin" / "mindie-agent", rf"""
        import json
        import sys
        from pathlib import Path

        args = sys.argv
        Path({str(command_log)!r}).write_text(json.dumps(args), encoding="utf-8")
        Path(args[args.index("--local-path") + 1]).write_bytes({png_bytes!r})
    """)
    # Empty image payload MUST FAIL M08.
    res_empty = patrol_runner._run_m08(env, ws, _FakeMcpClient(_make_mcp_handler("")), {})
    assert res_empty.status == "FAIL"

    # Mismatched base64 payload MUST FAIL M08.
    bad_b64 = base64.b64encode(b"corrupted-not-matching-png").decode("ascii")
    res_bad = patrol_runner._run_m08(env, ws, _FakeMcpClient(_make_mcp_handler(bad_b64)), {})
    assert res_bad.status == "FAIL"

    # Require a fresh transfer for the successful case.
    (ws.data_home / "m08_pull.png").unlink()
    command_log.unlink()
    res_ok = patrol_runner._run_m08(env, ws, _FakeMcpClient(_make_mcp_handler(valid_b64)), {})
    assert res_ok.status == "PASS"
    cmd = json.loads(command_log.read_text(encoding="utf-8"))
    assert cmd[1:6] == ["remote", "artifact", "pull", "--target", ws.host_alias]
    assert cmd[cmd.index("--remote-path") + 1] == f"{ws.remote_sandbox}/m08_plot.png"
    pulled_path = Path(cmd[cmd.index("--local-path") + 1])
    assert hashlib.sha256(pulled_path.read_bytes()).hexdigest() == hashlib.sha256(png_bytes).hexdigest()


@pytest.mark.tier0
@_POSIX_EXECUTABLES
@pytest.mark.parametrize("expected_state", ["active", "queued"])
def test_m10_uses_real_lease_request_and_releases_active_and_queued_leases(
    patrol_runner: ModuleType,
    tmp_path: Path,
    expected_state: str,
) -> None:
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path)
    ws = replace(ws, remote_hq_dir=str(tmp_path / "queue-sandbox" / "hq"))
    env.groups[ws.group] = ws
    env.venv_python = Path(sys.executable)
    machine = MachineRecord(alias=ws.host_alias, ssh_host="192.0.2.5", ssh_user="tester")
    upsert_machine(machine, config_home=ws.config_home)
    requests_path = tmp_path / "lease-requests.jsonl"
    npu_output = SAMPLE_A2_IDLE_2_CARDS if expected_state == "active" else ""
    ssh_bin = _write_command(tmp_path / "bin" / "ssh", rf"""
        import json
        import sys
        from pathlib import Path

        from mindie_agent.coord.api import MachineRecord
        from mindie_agent.coord.host_queue_client import (
            LocalHostQueueTransport, load_host_queue_payload, remote_script_path,
        )

        request = json.load(sys.stdin)
        with Path({str(requests_path)!r}).open("a", encoding="utf-8") as log:
            log.write(json.dumps(request) + "\n")
        host_state_dir = {ws.remote_hq_dir!r}
        payload = load_host_queue_payload()
        assert sys.argv[-2] == {machine.ssh_host!r}
        assert remote_script_path(host_state_dir, payload=payload) in sys.argv[-1]
        assert request["host_state_dir"] == host_state_dir
        transport = LocalHostQueueTransport(
            test_hooks={{"_test_npu_smi_text": {npu_output!r}, "_test_listening_ports": []}},
            python_executable=sys.executable,
        )
        response = transport.invoke(
            MachineRecord(alias={ws.host_alias!r}, ssh_host={machine.ssh_host!r}, ssh_user="tester"),
            payload=payload,
            host_state_dir=host_state_dir,
            request=request,
            timeout_s=request["budget_s"],
        )
        print(json.dumps(response))
    """)
    sub_env = {
        **os.environ,
        "PATH": os.pathsep.join((str(ssh_bin.parent), os.environ["PATH"])),
        "PYTHONPATH": str(_REPO_ROOT),
        "MINDIE_CONFIG_HOME": str(ws.config_home),
        "MINDIE_DATA_HOME": str(ws.data_home),
    }

    sub_env.pop("MINDIE_COORD_SHARED_GROUP", None)
    result = patrol_runner._run_m10(env, ws, sub_env)
    assert result.status == "PASS", result.evidence_summary
    assert result.oracle_verdict.metrics["acq_state"] == expected_state
    calls = list(map(json.loads, requests_path.read_text(encoding="utf-8").splitlines()))
    expected_actions = ["submit-acquire", "status", "release", "status"]
    if expected_state == "active":
        expected_actions.insert(2, "heartbeat")
    assert [call["action"] for call in calls] == expected_actions
    req = calls[0]
    assert (req["requested_count"], req["queue_ttl_s"], req["heartbeat_ttl_s"]) == (1, 60.0, 60.0)
    conn = open_database(
        Path(ws.remote_hq_dir) / "queue.sqlite3", policy=SqlitePolicy(readonly=True, create=False)
    )
    assert conn is not None
    try:
        assert conn.execute("SELECT lease_id, state FROM leases").fetchall() == [
            (req["lease_id"], "released")
        ]
    finally:
        conn.close()


@pytest.mark.tier0
@_POSIX_EXECUTABLES
def test_m12_isolates_home_and_uses_json_bundle(
    patrol_runner: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path)
    env.corpora_root = _REPO_ROOT / "corpora"
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "ambient-dsh"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "ambient-codex"))
    log_path = tmp_path / "cli.jsonl"
    env.venv_cli = _write_command(tmp_path / "bin" / "mindie-agent", rf"""
        import json
        import os
        import sys
        from pathlib import Path

        keys = ("HOME", "USERPROFILE", "DSH_HOME", "CODEX_HOME")
        with Path({str(log_path)!r}).open("a", encoding="utf-8") as log:
            log.write(json.dumps([sys.argv[1:], {{k: os.environ[k] for k in keys if k in os.environ}}]) + "\n")
        sys.path.insert(0, {str(_REPO_ROOT)!r})
        from mindie_agent.cli.main import main
        raise SystemExit(main())
    """)
    sub_env = {
        **os.environ,
        "MINDIE_CONFIG_HOME": str(ws.config_home),
        "MINDIE_DATA_HOME": str(ws.data_home),
        "MINDIE_DIAGNOSTICS_ROOT": str(ws.data_home / "diagnostics"),
        "MINDIE_KB_FEEDS_ROOT": str(env.corpora_root),
    }
    result = patrol_runner._run_m12(env, ws, sub_env)
    assert result.status == "PASS", result.evidence_summary

    records = list(map(json.loads, log_path.read_text(encoding="utf-8").splitlines()))
    doctor, status, bundle, redact = records
    expected_home = str(ws.data_home / "m12_ro_home")
    assert doctor[0][0] == "doctor"
    assert doctor[1] == {"HOME": expected_home, "USERPROFILE": expected_home}
    assert not tuple(Path(expected_home).iterdir())
    assert status[0] == ["diag", "status", "--json"]
    bundle_path = ws.data_home / "m12_bundle.json"
    assert bundle[0] == ["diag", "bundle", "--output", str(bundle_path), "--json"]
    assert json.loads(bundle_path.read_bytes())["schema"] == "mindie-diag-bundle/2"
    assert redact[0] == ["kb", "redact", "--check", "--paths", str(bundle_path)]


@pytest.mark.tier0
def test_m15_script_executes_against_real_offload_and_bridges(
    patrol_runner: ModuleType, tmp_path: Path
) -> None:
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path)
    env.venv_python = Path(sys.executable)
    result = patrol_runner._run_m15(env, ws, {**os.environ, "PYTHONPATH": str(_REPO_ROOT)})
    assert result.status == "PASS", result.evidence_summary
    assert result.oracle_verdict.metrics["contracts"] >= 2
    assert result.oracle_verdict.metrics["abi_entries"] >= 140
    assert {"t0_routes_local", "t1_t2_t3_contracts_ok"} <= set(result.oracle_verdict.checks_passed)


@pytest.mark.tier0
@_POSIX_EXECUTABLES
def test_m16_records_experiment_in_real_ledger_and_requires_export(
    patrol_runner: ModuleType, tmp_path: Path
) -> None:
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path / "real")
    env.venv_cli = _write_command(tmp_path / "bin" / "mindie-agent", rf"""
        import sys

        sys.path.insert(0, {str(_REPO_ROOT)!r})
        from mindie_agent.cli.main import main
        raise SystemExit(main())
    """)
    sub_env = {
        **os.environ,
        "MINDIE_CONFIG_HOME": str(ws.config_home),
        "MINDIE_DATA_HOME": str(ws.data_home),
        "MINDIE_DIAGNOSTICS_ROOT": str(ws.data_home / "diagnostics"),
    }
    result = patrol_runner._run_m16(env, ws, sub_env)
    assert result.status == "PASS", result.evidence_summary
    assert result.oracle_verdict.metrics == {"steps_completed": 6, "tables_verified": 5}
    exp_dir = ws.data_home / "m16_exp"
    repo = exp_dir / "repo"
    git_rc, head, git_err, _ = patrol_runner._run_cmd(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], env=sub_env
    )
    assert git_rc == 0, git_err
    ledger = ExperimentLedger(exp_dir / "exp-ledger.sqlite3")
    (record,) = ledger.list_experiments(f"patrol-{ws.group}")
    assert record.exp_id == "exp-001" and record.fingerprint.git_head == head.strip()
    assert record.fingerprint.config_key == "aclgraph_batch_size"
    (native_lib,) = record.fingerprint.loaded_so_sha256
    assert (native_lib.path, native_lib.sha256) == ("libpatrol_op.so", "a" * 64)
    assert [(trial.round_index, trial.order) for trial in record.trials] == [(1, "AB"), (2, "BA")]
    assert "exp-001" in (exp_dir / "exported.md").read_text(encoding="utf-8")

    # A successful process response without a ledger or export must fail the artifact oracle.
    empty_env, empty_ws = _make_fake_env_and_ws(patrol_runner, tmp_path / "empty")
    empty_env.venv_cli = _write_command(
        tmp_path / "empty" / "bin" / "mindie-agent",
        """print('{"outcome":"succeeded","payload":{}}')\n""",
    )
    empty = patrol_runner._run_m16(empty_env, empty_ws, sub_env)
    assert empty.status == "FAIL"
    assert set(empty.oracle_verdict.checks_failed) == {
        "ledger_sqlite_exists", "five_tables_populated_ge_1_row", "exported_md_non_empty"
    }


@pytest.mark.tier0
@_POSIX_EXECUTABLES
def test_cleanup_environment_passes_command_flag_to_remote_bash(
    patrol_runner: ModuleType, tmp_path: Path
) -> None:
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path, container_alias="a3-test-host/exp_ctr")
    command_log = tmp_path / "cleanup.jsonl"
    env.venv_cli = _write_command(tmp_path / "bin" / "mindie-agent", rf"""
        import json
        import sys
        from pathlib import Path

        with Path({str(command_log)!r}).open("a", encoding="utf-8") as log:
            log.write(json.dumps(sys.argv[1:]) + "\n")
    """)
    env.extra_remote_sandboxes[ws.group] = ["/tmp/mindie-qa-extra", str(tmp_path / "discard")]
    assert patrol_runner.cleanup_environment(env, keep_local_temp=True) is True
    assert list(map(json.loads, command_log.read_text(encoding="utf-8").splitlines())) == [
        ["remote", "bash", "--target", target, "--command",
         f"rm -rf /tmp/mindie-qa-extra {ws.remote_sandbox}"]
        for target in (ws.host_alias, ws.container_alias)
    ]


@pytest.mark.tier0
def test_run_cmd_times_out_and_keeps_flushed_stdout(patrol_runner: ModuleType) -> None:
    rc, stdout, stderr, elapsed_ms = patrol_runner._run_cmd(
        [sys.executable, "-u", "-c", "import time; print('started'); time.sleep(10)"],
        timeout_s=2.0,
    )
    assert rc == 124 and stdout == "started\n"
    assert stderr.startswith("TIMEOUT after 2.0s")
    assert 0 < elapsed_ms < 9000


@pytest.mark.tier0
def test_extract_mcp_tools_from_jsonl_structured_events_only(
    patrol_runner: ModuleType,
) -> None:
    """Runner fix #10a: JSONL parser extracts only structured MCP tool calls (0 false positives)."""
    lines = [
        # Codex structured mcp_tool_call
        json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "server": "mindie-agent",
                    "tool": "kb_query",
                    "arguments": {"query": "aclgraph"},
                },
            }
        ),
        # DSH / Anthropic content block tool_use with mcp__mindie-agent__ prefix
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "mcp__mindie-agent__kb_explain",
                            "input": {"refs": ["a@1"]},
                        },
                        {
                            "type": "text",
                            "text": "Also mentioned remote_write and remote_hq_dir in prose.",
                        },
                    ]
                },
            }
        ),
        # OpenAI-style tool_calls list
        json.dumps(
            {
                "type": "message",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "mcp__mindie-agent__remote_read", "arguments": "{}"},
                    }
                ],
            }
        ),
        # Nested tool object with colon prefix
        json.dumps(
            {
                "type": "tool_call_start",
                "tool": {"name": "mindie-agent:remote_bash"},
            }
        ),
        # Noise that MUST NOT be miscounted as MCP tools!
        json.dumps(
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "python3 -c 'remote_hq_dir=1; remote_script_path=2; remote_edit()'",
                    "aggregated_output": "remote_error remote_glob remote_grep kb_query",
                },
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "name": "bash",
                "arguments": {"command": "echo remote_apply_patch remote_job"},
            }
        ),
        "not-json remote_write kb_query",
    ]
    tools = patrol_runner._extract_mcp_tools_from_jsonl("\n".join(lines))
    assert tools == ("kb_query", "kb_explain", "remote_read", "remote_bash")


@pytest.mark.tier0
def test_s04_prompt_uses_json_bundle_filename(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """Runner fix #10b: S04 prompt uses `s04_bundle.json` matching `mindie-diag-bundle/2` JSON format."""
    env, ws = _make_fake_env_and_ws(patrol_runner, tmp_path)
    prompt = patrol_runner._build_system_prompt("S04", env, ws)
    assert f"--output {ws.data_home}/s04_bundle.json" in prompt
    assert ".tar.gz" not in prompt


@pytest.mark.tier0
def test_dry_run_patrol_and_markdown_sanitization(
    patrol_runner: ModuleType,
    tmp_path: Path,
) -> None:
    """`--dry-run` builds full 58-case plan (30M+20S+8C) per group with 0 writes & sanitizes Markdown first."""
    import subprocess
    repo_root = _REPO_ROOT
    if not (repo_root / ".git").exists():
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        (repo_root / "corpora").mkdir()
        subprocess.run(["git", "-C", str(repo_root), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo_root), "config", "user.email", "ci@example.org"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "config", "user.name", "CI"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "commit", "--allow-empty", "-m", "init"], check=True, capture_output=True)
    cfg = patrol_runner.PatrolConfig(
        target_tag="HEAD",
        groups=("codex", "dsh"),
        suite="all",
        remote_host="ascend-a3-host",
        repo_root=repo_root,
        dry_run=True,
    )
    report = patrol_runner.run_patrol(cfg)
    assert report["dry_run"] is True
    assert set(report["group_reports"]) == {"codex", "dsh"}
    expected_min = [f"M{i:02d}" for i in range(1, 31)]
    expected_sys = [f"S{i:02d}" for i in range(1, 21)]
    expected_chaos = [f"C{i:02d}" for i in range(1, 9)]
    for grp in ("codex", "dsh"):
        grp_rep = report["group_reports"][grp]
        assert [c["case_id"] for c in grp_rep["minimal_cases"]] == expected_min
        assert [c["case_id"] for c in grp_rep["system_cases"]] == expected_sys
        assert [c["case_id"] for c in grp_rep["chaos_cases"]] == expected_chaos
        assert all(c["status"] == "DRY_RUN" for c in grp_rep["minimal_cases"])
        assert all(c["status"] == "DRY_RUN" for c in grp_rep["system_cases"])
        assert all(c["status"] == "DRY_RUN" for c in grp_rep["chaos_cases"])
    assert report["group_reports"]["codex"]["model_config"]["model"] == "home/codex/gpt-6.2-sol"
    assert "deepseek" in str(report["group_reports"]["dsh"]["model_config"].get("model", "")).lower()

    # Inject an IPv4 straddling byte 134..146 in evidence_summary to verify render_markdown_report sanitizes first.
    report["group_reports"]["codex"]["minimal_cases"][0]["evidence_summary"] = (
        "A" * 133
    ) + " 203.0.113.42 trailing"
    md = patrol_runner.render_markdown_report(report)
    assert "<IP>" in md
    assert "203.0.113" not in md


@pytest.mark.tier0
def test_regression_ledger_covers_cycle1_and_cycle2_defects() -> None:
    """Every Cycle 1 (`W2-PATROL-001..013`) and Cycle 2 (`W3-PATROL-001..004`) defect is registered and wired."""
    ids = [entry.defect_id for entry in reg_mod.REGRESSION_LEDGER]
    expected_w2 = [f"W2-PATROL-{i:03d}" for i in range(1, 14)]
    expected_w3 = [f"W3-PATROL-{i:03d}" for i in range(1, 5)]
    assert ids == expected_w2 + expected_w3

    test_fns = [
        name
        for name, obj in vars(reg_mod).items()
        if name.startswith("test_regression_") and isinstance(obj, types.FunctionType)
    ]
    assert len(test_fns) == 17
    for idx in range(1, 14):
        assert any(fn.startswith(f"test_regression_w2_{idx:03d}_") for fn in test_fns)
    for idx in range(1, 5):
        assert any(fn.startswith(f"test_regression_w3_{idx:03d}_") for fn in test_fns)


# ---------------------------------------------------------------------------
# Cycle-4 Patrol-Harness Drift Guards (CHAOS / MINIMAL / DRIVERS-SYSTEM)
# ---------------------------------------------------------------------------

_PATROL_REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_embedded_python_scripts(module_path: Path) -> list[tuple[int, str, str]]:
    """Extract embedded Python source strings assigned to script/probe variables for compile() verification."""
    import ast as _ast
    import textwrap as _textwrap

    source = module_path.read_text(encoding="utf-8")
    tree = _ast.parse(source, filename=str(module_path))
    found: list[tuple[int, str, str]] = []
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, _ast.Name):
                continue
            if not any(tok in target.id for tok in ("src", "script", "probe", "code", "driver")):
                continue
            val = node.value
            if (
                isinstance(val, _ast.Call)
                and isinstance(val.func, _ast.Attribute)
                and val.func.attr == "dedent"
                and val.args
            ):
                val = val.args[0]
            if isinstance(val, _ast.Constant) and isinstance(val.value, str) and "\n" in val.value:
                text = _textwrap.dedent(val.value)
                if "import " in text or "def " in text:
                    found.append((node.lineno, target.id, text))
    return found


@pytest.mark.tier0
def test_cycle4_chaos_drift_001_embedded_scripts_compile_and_apis_match(tmp_path: Path) -> None:
    """RC2-HARNESS-CHAOS-DRIFT-001: all embedded scripts in cases_chaos.py compile cleanly & match real APIs."""
    import subprocess as _sp
    import sys as _sys
    import textwrap as _tw

    chaos_path = _PATROL_REPO_ROOT / "scripts" / "patrol" / "cases_chaos.py"
    chaos_text = chaos_path.read_text(encoding="utf-8")

    # 1. EVERY embedded Python script in cases_chaos.py must pass compile() (catches unclosed '(' AND top-level nonlocal!).
    scripts = _extract_embedded_python_scripts(chaos_path)
    assert len(scripts) >= 5, f"Expected embedded chaos scripts, found {len(scripts)}"
    for lineno, var_name, code in scripts:
        compile(code, f"cases_chaos.py:{lineno}:{var_name}", "exec")

    # 2. C01/C04/C05 API drift checks against Wave-1+Wave-2 product signatures.
    assert "hq.payload()" not in chaos_text, "HostQueueClient.payload is a property, not a method"
    assert '"_connections"' not in chaos_text and "'_connections'" not in chaos_text, (
        "RpcConnectionPool uses _conns, not _connections"
    )
    assert 'hq._rpc(host_alias, {"action": "housekeep"})' not in chaos_text, (
        "HostQueueClient._rpc takes (machine, action, body, timeout_s=...)"
    )
    assert "host_override=" not in chaos_text and "err_stream=" not in chaos_text, (
        "create_server takes cli_host=, not host_override= or err_stream="
    )

    # 3. Execute real C05 embedded probe script in isolated sandbox against real mindie_agent!
    c05_scripts = [code for _, _, code in scripts if "path_traversal_tar" in code]
    assert len(c05_scripts) == 1
    c05_sandbox = tmp_path / "c05_sandbox"
    c05_sandbox.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_PATROL_REPO_ROOT)
    env["MINDIE_CONFIG_HOME"] = str(tmp_path / "cfg")
    env["MINDIE_DATA_HOME"] = str(tmp_path / "data")
    proc = _sp.run(
        [_sys.executable, "-c", _tw.dedent(c05_scripts[0]), str(c05_sandbox), "codex"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"C05 embedded probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["evil_file_absent"] is True
    assert res["payload_results"]["nested_reset_injection"]["blocked"] is True
    assert res["followup_kb_query_is_error"] is False


@pytest.mark.tier0
def test_cycle4_minimal_drift_001_all_ten_scripts_and_probe_extract(tmp_path: Path) -> None:
    """RC2-HARNESS-MINIMAL-DRIFT-001: fix M06/M09/M11/M18/M19/M20/M22/M24/M25/M27/M30 harness drift."""
    import re as _re
    import subprocess as _sp
    import sys as _sys

    minimal_path = _PATROL_REPO_ROOT / "scripts" / "patrol" / "cases_minimal.py"
    minimal_text = minimal_path.read_text(encoding="utf-8")

    # 1. M06 & M30 must NOT self-match pgrep -f '{marker}' / '{tag}'.
    assert "pgrep -f '{marker}'" not in minimal_text, "M06 pgrep self-matches its own shell cmdline"
    assert "pgrep -f '{tag}'" not in minimal_text, "M30 pgrep self-matches its own shell cmdline"

    # 2. M11 must NOT short-circuit on missing `hostname` binary in container.
    assert "uname -s && hostname && head -n 5 /proc/1/cgroup" not in minimal_text

    # 3. M09 _extract_probe_devices handles snapshot.hosts[0].devices AND full_output_path spill.
    scripts_dir = str(_PATROL_REPO_ROOT / "scripts")
    if scripts_dir not in _sys.path:
        _sys.path.insert(0, scripts_dir)
    from patrol import cases_minimal as cm

    spill_dir = tmp_path / "spills"
    spill_dir.mkdir(parents=True, exist_ok=True)
    spilled = spill_dir / "1700000000000000000-m09_probe-op_0123456789abcdef.json"
    spilled.write_text(
        json.dumps(
            {
                "ok": True,
                "command": "probe",
                "snapshot": {
                    "hosts": [
                        {
                            "alias": "ascend-a3-a",
                            "reachable": True,
                            "devices": [
                                {"chip_family": "A3", "hbm_total_mb": 65536, "hbm_used_mb": 1024}
                                for _ in range(16)
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    devs, chip = cm._extract_probe_devices(
        {
            "ok": True,
            "truncated": True,
            "full_output_path": str(spilled),
            "snapshot": {"hosts_total": 1, "details_spilled": True},
        },
        data_home=tmp_path,
    )
    assert len(devs) == 16 and chip == "A3", f"Expected 16 A3 dies from spilled probe, got len={len(devs)} chip={chip!r}"

    # 4. Static checks on obsolete API symbols across M18/M19/M20/M22/M24/M25/M27/M30.
    assert "PlatformKind.WINDOWS" not in minimal_text
    assert "rec.write_event(" not in minimal_text
    assert "stag.stagnated" not in minimal_text
    assert "SubreaperExitHook(command=" not in minimal_text
    assert "validate_tool_args('canonical'" not in minimal_text

    # 5. Execute the REAL embedded Python probes for M18, M19, M20, M22, M24, M25, M27, M30 against src/!
    scripts = _extract_embedded_python_scripts(minimal_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_PATROL_REPO_ROOT)
    env["MINDIE_CONFIG_HOME"] = str(tmp_path / "cfg")
    env["MINDIE_DATA_HOME"] = str(tmp_path / "data")

    target_markers = (
        ("M18", "gen-001", True),
        ("M19", "rollback_pointers", True),
        ("M20", "is_windowsapps_stub", True),
        ("M22", "FORBIDDEN_HOST_CONTROLS", False),
        ("M24", "run_distill", True),
        ("M25", "ComponentRingRecorder", True),
        ("M27", "assess_stagnation", False),
        ("M30", "SubreaperExitHook", False),
    )
    for label, marker, takes_dir in target_markers:
        matched = [code for _, _, code in scripts if marker in code]
        assert matched, f"Could not locate embedded script for {label} (marker={marker!r})"
        code = matched[0]
        compile(code, f"cases_minimal.py:{label}", "exec")
        cmd = [_sys.executable, "-c", code]
        if takes_dir:
            d = tmp_path / f"run_{label}"
            d.mkdir(parents=True, exist_ok=True)
            cmd.append(str(d))
        proc = _sp.run(cmd, env=env, capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, f"{label} embedded script failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        bool_vals = {k: v for k, v in parsed.items() if isinstance(v, bool)}
        assert bool_vals and all(bool_vals.values()), f"{label} returned False checks: {parsed}"

    # 6. M22 FastLane promotion handling: ensure _run_m22 polls remote_job if exit_code not immediate.
    m22_start = minimal_text.index("def _run_m22(")
    m22_end = minimal_text.index("def _run_m23(")
    m22_body = minimal_text[m22_start:m22_end]
    assert "_call_remote_job" in m22_body, "M22 must poll remote_job when FastLane promotes >2MiB job"
    assert _re.search(r"action\s*=\s*[\"']output[\"']", m22_body) is not None


@pytest.mark.tier0
def test_cycle4_drivers_and_system_drift_001(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC2-HARNESS-DRIVERS-SYSTEM-DRIFT-001: DshDriver, KimiDriver & cases_system S04/S11/S12 drift."""
    import sys as _sys

    scripts_dir = str(_PATROL_REPO_ROOT / "scripts")
    if scripts_dir not in _sys.path:
        _sys.path.insert(0, scripts_dir)
    from patrol import cases_system as cs
    from patrol import drivers

    # 1. DshDriver defaults baseURL to /anthropic and sets DSH_TELEMETRY_MODE=DISABLED.
    monkeypatch.delenv("MINDIE_QA_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("MINDIE_QA_LLM_API_KEY", "sk-dsh-cycle4-test")
    dsh = drivers.DEFAULT_DRIVER_REGISTRY.get("dsh")
    dsh_work = tmp_path / "dsh_work"
    dsh_work.mkdir()
    dsh_plan = dsh.prepare_launch(
        work_dir=dsh_work,
        venv_python=Path(_sys.executable),
        config_home=tmp_path / "dsh_cfg",
        data_home=tmp_path / "dsh_data",
        repo_root=_PATROL_REPO_ROOT,
        prompt="cycle4 dsh test",
        corpora_root=None,
    )
    assert dsh_plan.env_overrides["DSH_TELEMETRY_MODE"] == "DISABLED"
    patch_text = dsh_plan.generated_files["cordis_patch"].read_text(encoding="utf-8")
    assert "https://api.deepseek.com/anthropic" in patch_text

    # Also normalizes bare https://api.deepseek.com -> /anthropic in build_dsh_patch_yaml.
    norm_yaml = drivers.build_dsh_patch_yaml(
        skills_dir=tmp_path,
        host_mjs_path=_PATROL_REPO_ROOT / "plugins" / "generated" / "dsh" / "index.mjs",
        llm_base_url="https://api.deepseek.com",
    )
    assert "https://api.deepseek.com/anthropic" in norm_yaml

    # 2. KimiDriver writes <KIMI_CODE_HOME>/mcp.json and omits --mcp-config-file & --auto.
    monkeypatch.setenv("MINDIE_QA_KIMI_API_KEY", "sk-kimi-cycle4-test")
    kimi = drivers.DEFAULT_DRIVER_REGISTRY.get("kimi")
    kimi_work = tmp_path / "kimi_work"
    kimi_work.mkdir()
    kimi_plan = kimi.prepare_launch(
        work_dir=kimi_work,
        venv_python=Path(_sys.executable),
        config_home=tmp_path / "kimi_cfg",
        data_home=tmp_path / "kimi_data",
        repo_root=_PATROL_REPO_ROOT,
        prompt="cycle4 kimi test",
        corpora_root=None,
    )
    assert "--mcp-config-file" not in kimi_plan.argv
    assert "--auto" not in kimi_plan.argv
    assert (Path(kimi_plan.env_overrides["KIMI_CODE_HOME"]) / "mcp.json").is_file()

    # 3. cases_system S04 collector: uses `--repo-root --paths` on kb redact --check AND detects stale_hccl_shm.
    cs_text = (_PATROL_REPO_ROOT / "scripts" / "patrol" / "cases_system.py").read_text(encoding="utf-8")
    assert '"--repo-root"' in cs_text and '"--paths"' in cs_text
    assert "stale_hccl_shm" in cs_text

    # 4. cases_system S11 oracle accepts real CAPSULE_SCHEMA_VERSION == "mindie-capsule/2".
    v_s11 = cs.oracle_s11(
        {
            "rc": 0,
            "artifacts": {
                "capsule_schema": "mindie-capsule/2",
                "capsule_zero_pickle": True,
                "slim_moe_expert_dim": 2,
                "aclgraph_output_bytes": 180,
            },
            "extra": {"check_checkpoint_ms": 42.0, "remote_has_mindie_agent": False},
        }
    )
    assert v_s11.passed is True, f"oracle_s11 rejected mindie-capsule/2: {v_s11.checks_failed}"

    # 5. cases_system S12 oracle accepts 506 feeds + 1 local = unit_count 507.
    v_s12 = cs.oracle_s12(
        {
            "rc": 0,
            "artifacts": {
                "local_unit_written": True,
                "local_sha256_preserved": True,
            },
            "extra": {
                "kb_distill_ms": 45.0,
                "immediate_kb_query_hit": True,
                "unit_count": 507,
                "local_unit_count": 1,
            },
        }
    )
    assert v_s12.passed is True, f"oracle_s12 rejected unit_count=507 (506+1): {v_s12.checks_failed}"

