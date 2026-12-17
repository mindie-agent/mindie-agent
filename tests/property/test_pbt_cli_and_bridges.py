# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based business-invariant tests for CLI kit, Receipt Honesty, DFX trace honesty, and bridges."""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
import socket
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as run_mindie_cli
from mindie_agent.coord import host_queue_client as hq_mod
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.lease_index import default_leases_index_path
from mindie_agent.core import cli_kit
from mindie_agent.core.api import (
    Deadline,
    EffectState,
    ExitCode,
    LockContentionError,
    OutcomeState,
    ToolResult,
    attach_receipt_warning,
)
from mindie_agent.core.observability import OpTraceSnapshot, register_trace_sink
from mindie_agent.core.process import SpawnSpec, spawn_owned
from mindie_agent.exp import cli as exp_cli
from mindie_agent.mcp.api import AdapterFamily, DialectVariant, SurfaceMode
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.server import create_server
from mindie_agent.offload.router import parse_lease_receipt
from mindie_agent.remote.api import AuthProfile, TargetSpec
from mindie_agent.remote.ops_files import get_rpc_worker_source
from mindie_agent.remote.ssh_pool import RpcConnection, RpcConnectionPool
from mindie_agent.workflows import kernel as wf_kernel
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)

from ._pbt import for_all, gen_cli_flag_fuzz, gen_host_alias

_FAMILIES: tuple[tuple[str, AdapterFamily, DialectVariant], ...] = (
    ("dsh", "canonical", "dsh"),
    ("oc", "canonical", "opencode"),
    ("cc", "claude_wb", "cc"),
    ("agy", "agy", "agy"),
    ("codex", "codex", "codex"),
    ("kimi", "kimi", "kimi"),
)

_ACTIVE_SCHEMA_LEAVES: tuple[tuple[str, str], ...] = (
    ("host", "add"),
    ("host", "list"),
    ("host", "remove"),
    ("host", "set-default"),
    ("host", "mesh"),
    ("lease", "acquire"),
    ("lease", "status"),
    ("lease", "heartbeat"),
    ("lease", "release"),
    ("lease", "compile"),
    ("lease", "gang"),
    ("lease", "reclaim"),
    ("lease", "list"),
    ("sim", "explain"),
    ("sim", "predict"),
    ("sim", "compare"),
    ("sim", "reconcile"),
    ("sim", "sweep"),
    ("sim", "catalog"),
    ("sim", "calibrate"),
    ("profiler", "capture"),
    ("profiler", "analyze"),
    ("profiler", "correlate"),
    ("profiler", "compare"),
    ("profiler", "sql"),
    ("profiler", "inventory"),
    ("profiler", "aclgraph"),
    ("profiler", "inspect-op"),
    ("profiler", "inspect-op-abi"),
    ("profiler", "bench"),
)

_P1B_LEAF_HELP_TARGETS: tuple[tuple[str, str], ...] = (
    ("profiler", "capture"),
    ("profiler", "analyze"),
    ("profiler", "correlate"),
    ("profiler", "compare"),
    ("profiler", "sql"),
    ("profiler", "bench"),
    ("sim", "explain"),
    ("sim", "predict"),
    ("sim", "compare"),
    ("sim", "reconcile"),
    ("sim", "sweep"),
    ("sim", "catalog"),
    ("sim", "calibrate"),
)

_P1B_REMOTE_SCHEMA_LEAVES: tuple[tuple[str, ...], ...] = (
    ("read",),
    ("write",),
    ("edit",),
    ("apply-patch",),
    ("glob",),
    ("grep",),
    ("ls",),
    ("bash",),
    ("job",),
    ("probe",),
    ("validate",),
    ("auth", "setup"),
    ("auth", "status"),
    ("artifact", "pull"),
    ("artifact", "push"),
)


def _snapshot_tree(root: Path) -> set[str]:
    if not root.exists():
        return set()
    return {str(p.relative_to(root)) for p in root.rglob("*")}


def _no_shrink(_sample: Any) -> tuple[Any, ...]:
    return ()


def _run_cli_captured(argv: list[str]) -> tuple[int, str, str]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            rc = int(run_mindie_cli(argv))
        except SystemExit as exc:
            rc = 0 if exc.code is None else (int(exc.code) if isinstance(exc.code, int) else 1)
    return rc, buf_out.getvalue(), buf_err.getvalue()


# ---------------------------------------------------------------------------
# 1. P6 / P4.1 Receipt Honesty Property (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_p6_p41_receipt_honesty_across_layers(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """P6/P4.1: Local receipt/index/spill/mirror bookkeeping failure NEVER turns a succeeded primary op into error."""

    npu_smi = """\
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    remote_file = remote_dir / "remote.txt"
    remote_content = "real remote content\n"
    remote_file.write_bytes(remote_content.encode("utf-8"))

    worker = tmp_path / "rpc_worker.py"
    worker.write_text(get_rpc_worker_source(), encoding="utf-8")

    def connect_worker(
        target: TargetSpec, _auth: AuthProfile | None, auth_hash: str, _deadline: Deadline,
    ) -> RpcConnection:
        proc = spawn_owned(SpawnSpec((sys.executable, "-I", "-u", str(worker))))
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=target.pool_key(auth_hash),
            stdin=proc.stdin, stdout=proc.stdout, stderr=proc.stderr, process=proc,
        )

    pool = RpcConnectionPool(connector=connect_worker)
    request.addfinalizer(pool.close_all)
    executor = InProcessKernelExecutor(rpc_pool=pool)
    case_idx = 0

    # The worker's direct-read opener requires POSIX directory descriptors and O_NOFOLLOW.
    if sys.platform == "win32":
        receipt_tool, receipt_path = "remote_ls", remote_dir
        file_stat = remote_file.stat()
        expected_payload: dict[str, Any] = {
            "count": 1,
            "truncated": False,
            "entries": [{
                "name": remote_file.name, "rel_path": remote_file.name, "type": "file",
                "size": file_stat.st_size, "mtime_ns": file_stat.st_mtime_ns,
                "mode": stat.S_IMODE(file_stat.st_mode), "is_symlink": False,
            }],
        }
    else:
        receipt_tool, receipt_path = "remote_read", remote_file
        expected_payload = {"content": remote_content}

    def _gen(rng: random.Random) -> dict[str, Any]:
        err_kind = rng.choice(("oserror", "permission_error", "lock_contention"))
        layer = rng.choice(("core_result", "cli_kit_spill", "mcp_router_server", "host_queue", "workflow_kernel"))
        alias = gen_host_alias(rng)
        return {
            "err_kind": err_kind,
            "layer": layer,
            "alias": alias,
            "op_id": f"op_pbt_{rng.randint(1000, 99999)}",
            "hq_action": rng.choice(("acquire", "heartbeat", "release")),
            "msg": f"disk bookkeeping fault #{rng.randint(1, 999)}",
        }

    def _make_exc(sample: dict[str, Any]) -> Exception:
        if sample["err_kind"] == "permission_error":
            return PermissionError(sample["msg"])
        if sample["err_kind"] == "lock_contention":
            return LockContentionError(tmp_path / "bookkeeping.lock", sample["msg"])
        return OSError(sample["msg"])

    def _prop(sample: dict[str, Any]) -> None:
        nonlocal case_idx
        case_idx += 1
        layer = sample["layer"]

        if layer == "core_result":
            base: ToolResult[dict[str, Any]] = ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=sample["op_id"],
                payload={"committed": True},
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
            warned = attach_receipt_warning(base, sample["msg"])
            assert warned.is_error is False
            assert warned.exit_code is ExitCode.OK
            assert warned.outcome is OutcomeState.SUCCEEDED
            assert warned.receipt_unconfirmed is True
            assert warned.receipt_warning == sample["msg"]
            return

        if layer == "cli_kit_spill":
            data_home = tmp_path / f"case-{case_idx}"
            data_home.mkdir()
            (data_home / "spills").write_text("occupied", encoding="utf-8")
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            res = ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=sample["op_id"],
                payload={"ok": True, "summary": "ok", "blob": "x" * 2048},
                is_error=False,
                exit_code=ExitCode.OK,
                effect_state=EffectState.COMPLETED,
            )
            rc = cli_kit.emit_tool_result(
                res,
                as_json=True,
                spill_threshold_bytes=128,
                data_home=data_home,
                stdout=buf_out,
                stderr=buf_err,
            )
            assert rc == 0
            doc = json.loads(buf_out.getvalue())
            assert doc["is_error"] is False
            assert doc["outcome"] == "succeeded"
            assert doc["exit_code"] == 0
            assert doc["receipt_unconfirmed"] is True
            assert isinstance(doc["receipt_warning"], str) and doc["receipt_warning"].strip()
            assert doc["degraded"] is True
            assert any(reason["code"] == "spill_write_failed" for reason in doc["degraded_reasons"])
            return

        if layer == "mcp_router_server":
            def _fail_receipt(_res: Any) -> None:
                raise _make_exc(sample)

            # Test both direct MCPRouter and full MCPStdioServer framing.
            router = MCPRouter(executor=executor, on_receipt=_fail_receipt)
            router.bind_session(resolve_host_session(cli_host="dsh"))
            target = "tester@192.0.2.10:22"
            args = {"path": str(receipt_path), "target": target}
            direct = router.call_tool(receipt_tool, args)
            assert direct["isError"] is False, direct
            direct_body = json.loads(direct["content"][0]["text"])
            assert {key: direct_body[key] for key in expected_payload} == expected_payload
            assert direct_body["receipt_unconfirmed"] is True
            assert isinstance(direct_body["receipt_warning"], str) and direct_body["receipt_warning"].strip()

            req_line = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": receipt_tool, "arguments": args},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            out_bio = io.BytesIO()
            srv = create_server(
                cli_host="dsh",
                in_stream=io.BytesIO(req_line),
                out_stream=out_bio,
                executor=executor,
                on_receipt=_fail_receipt,
                enable_update_check=False,
                eof_drain_s=5.0,
            )
            assert srv.serve() == 0
            wire_resp = json.loads(out_bio.getvalue().splitlines()[0])["result"]
            assert wire_resp["isError"] is False, wire_resp
            wire_body = json.loads(wire_resp["content"][0]["text"])
            assert {key: wire_body[key] for key in expected_payload} == expected_payload
            assert wire_body["receipt_unconfirmed"] is True
            assert isinstance(wire_body["receipt_warning"], str) and wire_body["receipt_warning"].strip()
            return

        if layer == "host_queue":
            machine = MachineRecord(
                alias=sample["alias"],
                ssh_host="192.0.2.10",
                ssh_user="tester",
                ssh_port=22,
            )
            root = tmp_path / f"case-{case_idx}"
            queue = root / "queue"
            data_home = root / "data"
            client = hq_mod.HostQueueClient(
                transport=hq_mod.LocalHostQueueTransport(
                    python_executable=sys.executable,
                    test_hooks={"_test_npu_smi_text": npu_smi, "_test_listening_ports": []},
                ),
                host_state_dir=str(queue),
                data_home=data_home,
            )
            lease_request = LeaseRequest(host_alias=machine.alias, owner="pbt", requested_count=1)
            index = default_leases_index_path(data_home=data_home)
            index.parent.mkdir(parents=True)
            action = sample["hq_action"]
            if action == "acquire":
                index.mkdir()
                receipt = client.submit_acquire(lease_request, machine=machine)
            else:
                acquired = client.submit_acquire(lease_request, machine=machine)
                assert acquired.state == "active" and not acquired.receipt_unconfirmed
                index.unlink()
                index.mkdir()
                lease_key = {
                    "lease_id": acquired.lease_id,
                    "coordination_epoch": acquired.coordination_epoch,
                    "fence_token": acquired.fence_token,
                }
                if action == "heartbeat":
                    with pytest.raises(ValueError, match="Heartbeat TTL"):
                        client.heartbeat(machine, ttl_s=7200, **lease_key)
                    receipt = client.heartbeat(machine, ttl_s=600, **lease_key)
                    assert receipt.expires_at > acquired.expires_at
                else:
                    receipt = client.release(machine, quiet=True, **lease_key)
                assert receipt.lease_id == acquired.lease_id
            assert receipt.state == ("released" if action == "release" else "active")
            assert receipt.submission_state == "confirmed"
            assert receipt.receipt_unconfirmed is True
            assert "leases_index_update_failed" in receipt.receipt_warning
            assert (queue / "queue.sqlite3").is_file()
            observed = client.observe_lease(
                machine, lease_id=receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch, fence_token=receipt.fence_token,
            )
            assert observed.state == receipt.state
            assert observed.expires_at == receipt.expires_at
            return

        # SQLite can commit while the checkpoint destination is occupied by a directory.
        wf_state = tmp_path / f"case-{case_idx}"
        kernel = wf_kernel.CampaignKernel(state_dir=wf_state)
        spec = CampaignSpec(
            workflow_type=WorkflowType.CALIBRATE_STACK,
            campaign_id=f"camp-{sample['op_id']}",
            stages=(StageSpec(stage_id="S1", stage_order=0),),
            units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"k": 1}),),
        )

        (wf_state / spec.campaign_id / "checkpoint.json").mkdir(parents=True)

        def _ok_unit(_ctx: UnitContext) -> UnitExecutionResult:
            return UnitExecutionResult(state=UnitState.SUCCEEDED, summary={"ok": True})

        summary = kernel.run(spec, _ok_unit, install_signal_handlers=False)
        assert summary.state is CampaignState.SUCCEEDED
        assert summary.exit_code is ExitCode.OK
        assert summary.receipt_unconfirmed is True
        assert "checkpoint.json mirror write failed" in summary.receipt_warning
        persisted = kernel.status(spec.campaign_id)
        assert persisted is not None and persisted.state is CampaignState.SUCCEEDED

    for_all(_gen, _prop, examples=35, name="p6_p41_receipt_honesty_across_layers", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 2. rc3a P1-13 MCP Failure DFX Trace Honesty Property (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_rc3a_p1_13_mcp_failure_dfx_trace_honesty(tmp_path: Path) -> None:
    """rc3a P1-13: Whenever an MCP tool call returns isError=True, its recorded DFX trace NEVER has outcome=='succeeded'."""
    def _gen(rng: random.Random) -> dict[str, Any]:
        cli_host, family, _dial = rng.choice(_FAMILIES)
        fail_kind = rng.choice(
            (
                "adapter_unknown_key",
                "adapter_forbidden_control",
                "adapter_reserved_key",
                "command_blocked",
                "ssh_refused",
                "campaign_not_found",
                "workflow_unknown_param",
                "workflow_handler_is_error",
            )
        )
        return {
            "cli_host": cli_host,
            "family": family,
            "fail_kind": fail_kind,
            "nonce": rng.randint(1, 99999),
        }

    def _prop(sample: dict[str, Any]) -> None:
        snapshots: list[OpTraceSnapshot] = []
        register_trace_sink(snapshots.append)
        try:
            fail_kind = sample["fail_kind"]
            nonce = sample["nonce"]

            bash_tool = {
                "canonical": ("remote_bash", "command"),
                "claude_wb": ("remote_Bash", "command"),
                "agy": ("remote_run_command", "CommandLine"),
                "codex": ("remote_exec_command", "cmd"),
                "kimi": ("remote_Bash", "command"),
            }[sample["family"]]

            surface: SurfaceMode = "all"
            if fail_kind == "adapter_unknown_key":
                tool_name, tool_args = "kb_query", {"query": "oom", f"bogus_{nonce}": 1}
            elif fail_kind == "adapter_forbidden_control":
                tool_name, command_arg = bash_tool
                tool_args = {command_arg: "echo ok", "password": "secret"}
            elif fail_kind == "adapter_reserved_key":
                tool_name, tool_args = "kb_query", {"query": "oom", "_mindie_bind_id": "forged"}
            elif fail_kind == "workflow_unknown_param":
                surface = "workflow"
                tool_name = "mindie_workflow"
                tool_args = {"action": "start", "workflow": "calibrate-stack", "params": {f"bogus_wf_{nonce}": True}}
            elif fail_kind == "workflow_handler_is_error":
                surface = "workflow"
                tool_name = "mindie_workflow"
                tool_args = {"action": "start", "workflow": "calibrate-stack", "params": {"profile": "nonexistent_profile"}}
            elif fail_kind == "campaign_not_found":
                surface = "workflow"
                tool_name = "mindie_workflow"
                tool_args = {"action": "abort", "campaign_id": f"missing-{nonce}"}
            else:
                tool_name, command_arg = bash_tool
                command = "reboot" if fail_kind == "command_blocked" else "echo ok"
                tool_args = {command_arg: command, "target": refused_target}

            req_bytes = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": tool_args},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            out_bio = io.BytesIO()
            srv = create_server(
                cli_host=sample["cli_host"],
                surface=surface,
                in_stream=io.BytesIO(req_bytes),
                out_stream=out_bio,
                data_home=tmp_path / "trace_data",
                enable_update_check=False,
                eof_drain_s=5.0,
            )
            assert srv.serve() == 0
            resp = json.loads(out_bio.getvalue().splitlines()[0])["result"]
            assert resp["isError"] is True, resp
            mcp_snaps = [s for s in snapshots if s.surface == "mcp"]
            assert len(mcp_snaps) == 1
            snap = mcp_snaps[0]
            body = json.loads(resp["content"][0]["text"])
            assert snap.command_or_tool == tool_name
            assert snap.outcome is (
                OutcomeState.UNKNOWN if body.get("outcome") == "unknown" else OutcomeState.FAILED
            )
            assert snap.error_code == body["error_code"]
            if fail_kind == "campaign_not_found":
                assert snap.error_code.lower() == "campaign_not_found"
            elif fail_kind == "workflow_handler_is_error":
                assert snap.error_code == "INVALID_ARGUMENTS"
        finally:
            register_trace_sink(None)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_endpoint:
        # Keep the port reserved without listening, so real OpenSSH gets a refusal.
        closed_endpoint.bind(("127.0.0.1", 0))
        host, port = closed_endpoint.getsockname()
        refused_target = f"tester@{host}:{port}"
        for_all(_gen, _prop, examples=40, name="rc3a_p1_13_mcp_failure_dfx_trace_honesty", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 3. G1/G2 Zero-Write Leaf --schema Across host / lease / sim / profiler (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_g1_g2_zero_write_leaf_schema_coord_sim_profiler(
    isolate_host_environment: Path,
) -> None:
    """G1/G2: Operational leaf --schema for host/lease/sim/profiler exits 0, writes 0 files, and returns leaf schema."""
    watched_roots = (
        Path(os.environ["MINDIE_CONFIG_HOME"]),
        Path(os.environ["MINDIE_DATA_HOME"]),
        Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]),
        Path(os.environ["TMPDIR"]),
    )

    def _gen(rng: random.Random) -> tuple[str, str]:
        return rng.choice(_ACTIVE_SCHEMA_LEAVES)

    def _prop(pair: tuple[str, str]) -> None:
        domain, verb = pair
        before = {str(r): _snapshot_tree(r) for r in watched_roots}
        rc, out_txt, err_txt = _run_cli_captured([domain, verb, "--schema"])
        after = {str(r): _snapshot_tree(r) for r in watched_roots}

        assert rc == 0, f"{domain} {verb} --schema exited {rc}; stderr={err_txt!r}"
        assert err_txt == "", f"Unexpected stderr on {domain} {verb} --schema: {err_txt!r}"
        assert before == after, f"{domain} {verb} --schema wrote disk files under {isolate_host_environment}"
        doc = json.loads(out_txt)
        assert doc.get("schema") == "mindie-cli-schema/1"
        cmd_str = str(doc.get("command", ""))
        assert verb in cmd_str, f"Expected leaf schema for {domain} {verb}, got parent fallback {cmd_str!r}"
        subs = doc.get("subcommands", [])
        assert verb not in subs, (
            f"Schema for {domain} {verb} fell back to parent group listing {verb!r}: {subs}"
        )
        if pair not in {
            ("sim", "compare"),
            ("profiler", "capture"),
            ("profiler", "aclgraph"),
            ("profiler", "bench"),
        }:
            assert subs == [], f"Leaf schema {domain} {verb} unexpectedly returned subcommands={subs}"

    for_all(_gen, _prop, examples=40, name="g1_g2_zero_write_leaf_schema_coord_sim_profiler", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 4. RT-LIVE-014 cli_kit InputRepairHint Hyphenated Flag Parser (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_rt_live_014_cli_kit_hyphenated_choice_repair_hint() -> None:
    """RT-LIVE-014: Hyphenated argparse choice names NEVER produce corrupted suffix fragments ('-check', '-dir', ...) as field."""

    def _prop(sample: dict[str, Any]) -> None:
        choices: list[str] = sample["hyphenated_choices"]
        bad_choice: str = sample["bad_choice"]

        bad_suffixes = {
            f"-{part}"
            for ch in choices
            for part in ch.split("-")[1:]
            if part
        }

        buf_out = io.StringIO()
        buf_err = io.StringIO()
        parser = cli_kit.AgentArgumentParser(
            prog="mindie-agent pbt-sub",
            stdout=buf_out,
            stderr=buf_err,
        )
        parser.add_argument("subcommand", choices=choices)
        parser.add_argument("--json", action="store_true")

        # 2. End-to-end AgentArgumentParser --json error path.
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([bad_choice, "--json"])
        assert exc_info.value.code == 2
        doc = json.loads(buf_out.getvalue())
        repair_field = doc["input_repair"][0]["field"]
        assert repair_field not in bad_suffixes, (
            f"AgentArgumentParser emitted corrupted suffix fragment {repair_field!r} for choices {choices!r}"
        )

    for_all(gen_cli_flag_fuzz, _prop, examples=35, name="rt_live_014_cli_kit_hyphenated_choice_repair_hint", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 5. RT-LIVE-019 / CLI #a Leaf --help Zero-Write & Exit 0 (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_rt_live_019_cli_a_leaf_help_zero_write_and_exit_zero() -> None:
    """RT-LIVE-019 / CLI #a: Operational bridge leaf --help/-h exits 0 with leaf help and zero disk writes."""
    watched_roots = (
        Path(os.environ["MINDIE_CONFIG_HOME"]),
        Path(os.environ["MINDIE_DATA_HOME"]),
        Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]),
        Path(os.environ["TMPDIR"]),
    )

    def _gen(rng: random.Random) -> tuple[str, str, str]:
        domain, verb = rng.choice(_P1B_LEAF_HELP_TARGETS)
        flag = rng.choice(("--help", "-h"))
        return (domain, verb, flag)

    def _prop(sample: tuple[str, str, str]) -> None:
        domain, verb, flag = sample
        before = {str(r): _snapshot_tree(r) for r in watched_roots}
        rc, out_txt, err_txt = _run_cli_captured([domain, verb, flag])
        after = {str(r): _snapshot_tree(r) for r in watched_roots}

        assert rc == 0, f"`mindie-agent {domain} {verb} {flag}` failed with rc={rc}, stderr={err_txt!r}"
        assert before == after, f"`mindie-agent {domain} {verb} {flag}` created files on disk"
        assert verb in out_txt.lower() or "usage:" in out_txt.lower(), (
            f"`mindie-agent {domain} {verb} {flag}` missing leaf usage/help text: {out_txt!r}"
        )

    for_all(_gen, _prop, examples=30, name="rt_live_019_cli_a_leaf_help_zero_write_and_exit_zero", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 6. G1/G2 / CLI #a `remote <verb> --schema` Leaf Descent (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_g1_g2_remote_leaf_schema_not_parent_fallback() -> None:
    """G1/G2: `mindie-agent remote <verb> --schema` returns leaf-specific schema, never parent group fallback."""
    watched_roots = (
        Path(os.environ["MINDIE_CONFIG_HOME"]),
        Path(os.environ["MINDIE_DATA_HOME"]),
        Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"]),
        Path(os.environ["TMPDIR"]),
    )

    def _gen(rng: random.Random) -> tuple[str, ...]:
        return rng.choice(_P1B_REMOTE_SCHEMA_LEAVES)

    def _prop(verb_path: tuple[str, ...]) -> None:
        before = {str(r): _snapshot_tree(r) for r in watched_roots}
        rc, out_txt, err_txt = _run_cli_captured(["remote", *verb_path, "--schema"])
        after = {str(r): _snapshot_tree(r) for r in watched_roots}

        assert rc == 0, f"remote {' '.join(verb_path)} --schema exited {rc}: {err_txt!r}"
        assert before == after
        doc = json.loads(out_txt)
        assert doc.get("schema") == "mindie-cli-schema/1"
        leaf_verb = verb_path[-1]
        assert leaf_verb in str(doc.get("command", "")), (
            f"remote {' '.join(verb_path)} --schema returned parent fallback command={doc.get('command')!r}"
        )
        assert doc.get("subcommands", []) == [], (
            f"remote {' '.join(verb_path)} --schema returned parent group subcommands={doc.get('subcommands')!r}"
        )

    for_all(_gen, _prop, examples=30, name="g1_g2_remote_leaf_schema_not_parent_fallback", shrink=_no_shrink)


# ---------------------------------------------------------------------------
# 8. CLI #e Cross-Command Envelope Unwrap (screen-import & lease-file) (ACTIVE GREEN)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_pbt_cli_e_envelope_unwrap_screen_import_and_lease_file(tmp_path: Path) -> None:
    """CLI #e: `exp screen-import` unwraps `sim screen --json` envelopes; `--lease-file` unwraps `lease acquire --json`."""

    def _gen(rng: random.Random) -> dict[str, Any]:
        mode = rng.choice(("screen_import_envelope", "lease_acquire_envelope", "lease_result_envelope"))
        alias = gen_host_alias(rng)
        cid_num = rng.randint(1, 9999)
        phy_ids = sorted(rng.sample(range(8), k=rng.randint(1, 4)))
        return {
            "mode": mode,
            "alias": alias,
            "cid_num": cid_num,
            "lease_id": f"lease-pbt-{cid_num}",
            "fence": rng.randint(1, 500),
            "phy_ids": phy_ids,
        }

    def _prop(sample: dict[str, Any]) -> None:
        mode = sample["mode"]
        if mode == "screen_import_envelope":
            work = tmp_path / f"scr_{sample['cid_num']}"
            work.mkdir(parents=True, exist_ok=True)
            db_path = work / "exp.sqlite3"
            camp = f"camp-{sample['cid_num']}"
            # Initialize campaign cleanly.
            init_out = io.StringIO()
            with contextlib.redirect_stdout(init_out):
                rc_init = exp_cli.run_cli(["init", "--campaign", camp, "--ledger", str(db_path), "--exist-ok", "--json"])
            assert rc_init == 0

            # Exact `mindie.result/1` envelope emitted by `mindie-agent sim screen --json`.
            sim_screen_envelope = {
                "schema": "mindie.result/1",
                "outcome": "succeeded",
                "op_id": f"op_scr_{sample['cid_num']}",
                "submission": "committed",
                "is_error": False,
                "exit_code": 0,
                "payload": {
                    "schema_version": "sim-screen-result/1",
                    "metric_name": "throughput_tok_s",
                    "direction": "maximize",
                    "baseline_metric": 1000.0,
                    "execution_backend": "c11",
                    "candidates": [
                        {
                            "candidate_id": f"cand-pass-{sample['cid_num']}",
                            "status": "pass",
                            "hbm_feasible": True,
                            "predicted_metric": 1250.0,
                            "baseline_metric": 1000.0,
                            "predicted_ratio": 1.25,
                            "reject_reason": None,
                            "infra_error_reason": None,
                        },
                        {
                            "candidate_id": f"cand-pend-{sample['cid_num']}",
                            "status": "pending",
                            "hbm_feasible": None,
                            "predicted_metric": None,
                            "baseline_metric": 1000.0,
                            "predicted_ratio": None,
                            "reject_reason": None,
                            "infra_error_reason": "timeout:remote sim timed out",
                        },
                    ],
                },
            }
            screen_file = work / "screen.json"
            screen_file.write_text(json.dumps(sim_screen_envelope), encoding="utf-8")

            imp_out = io.StringIO()
            imp_err = io.StringIO()
            with contextlib.redirect_stdout(imp_out), contextlib.redirect_stderr(imp_err):
                rc_imp = exp_cli.run_cli(
                    [
                        "screen-import",
                        "--campaign",
                        camp,
                        "--screen-file",
                        str(screen_file),
                        "--ledger",
                        str(db_path),
                        "--json",
                    ]
                )
            assert rc_imp == 0, f"exp screen-import failed to unwrap mindie.result/1: {imp_out.getvalue()!r}"
            imp_doc = json.loads(imp_out.getvalue())
            assert imp_doc["is_error"] is False
            assert imp_doc["payload"]["queued_count"] == 1
            assert imp_doc["payload"]["pending_preserved_count"] == 1
            return

        # Lease acquire --json -> parse_lease_receipt / profiler --lease-file unwrap.
        phy_ids: list[int] = sample["phy_ids"]
        raw_receipt = {
            "schema_version": "mindie-lease-receipt/1",
            "lease_id": sample["lease_id"],
            "mode": "exclusive",
            "state": "active",
            "owner": "pbt-user",
            "host": sample["alias"],
            "host_alias": sample["alias"],
            "coordination_epoch": "epoch-pbt-unwrap",
            "fence_token": sample["fence"],
            "allowed_phy_ids": phy_ids,
            "ascend_rt_visible_devices": ",".join(str(p) for p in phy_ids),
            "expires_at": "2099-12-31T23:59:59Z",
        }
        if mode == "lease_acquire_envelope":
            # Exact JSON emitted by `mindie-agent lease acquire ... --json` (`coord/cli.py`).
            wrapped: dict[str, Any] = {
                "ok": True,
                "command": "lease acquire",
                "receipt": raw_receipt,
            }
        else:
            wrapped = {
                "schema": "mindie.result/1",
                "outcome": "succeeded",
                "op_id": f"op_lease_{sample['cid_num']}",
                "is_error": False,
                "exit_code": 0,
                "payload": {"ok": True, "command": "lease acquire", "receipt": raw_receipt},
            }

        lease_file = tmp_path / f"lease_{sample['cid_num']}_{mode}.json"
        lease_file.write_text(json.dumps(wrapped), encoding="utf-8")
        injection = parse_lease_receipt(lease_file)
        assert injection.lease_id == sample["lease_id"]
        assert injection.host == sample["alias"]
        assert injection.fence_token == sample["fence"]
        assert injection.allowed_phy_ids == tuple(phy_ids)

    for_all(_gen, _prop, examples=30, name="cli_e_envelope_unwrap_screen_import_and_lease_file", shrink=_no_shrink)


# ---------------------------------------------------------------------------
