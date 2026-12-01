# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Behavioral tests for native mindie-lease-receipt/1 injection and kv_len_contract (PROF-G4).

[Role]
  Verify strict parsing/validation of ``mindie-lease-receipt/1`` via
  ``--lease-file`` and ``--lease-json``, Gang environment injection,
  fail-closed exit code 2 on malformed receipts or conflicting CLI overrides,
  T3 CLI wiring across ``fabric-probe``, ``repro-op``, and ``bench``
  subcommands, and the additive ``kv_len_contract`` field on
  ``observation_row_v2``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mindie_agent.profiler.__main__ import main as profiler_main
from mindie_agent.profiler.abi.op_api_registry import bind_captured_occurrence
from mindie_agent.profiler.bench import abi, campaign_runner, fabric_probe, observations, pr_overlay
from mindie_agent.profiler.bench import main as bench_main
from mindie_agent.profiler.bench.campaign_store import PLAN_V2_SCHEMA, seal_payload
from mindie_agent.profiler.bench.l0_presets import build_l0_plan
from mindie_agent.profiler.capture import lease_receipt, native_capture
from mindie_agent.profiler.cli import capture as cli_capture
from mindie_agent.profiler.repro import repro_op


def _make_receipt(**overrides: Any) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "lease-npu-001",
        "fence_token": 42,
        "coordination_epoch": "epoch-7",
        "allowed_phy_ids": [2, 3],
        "ascend_rt_visible_devices": "2,3",
        "host_alias": "asc-a3-01",
    }
    receipt.update(overrides)
    return receipt


def _make_gang_receipt(**overrides: Any) -> dict[str, Any]:
    receipt = _make_receipt(
        lease_id="lease-gang-002",
        fence_token=99,
        coordination_epoch=3,
        allowed_phy_ids=[4, 5, 6, 7],
        ascend_rt_visible_devices="4,5,6,7",
        nnodes=2,
        node_rank=1,
        master_addr="192.0.2.10",
        master_port=30123,
        local_rank=0,
    )
    receipt.update(overrides)
    return receipt


def _make_repro_binding_file(tmp_path: Path) -> Path:
    binding = bind_captured_occurrence(
        {
            "op_type": "aclnnApplyRotaryPosEmbV2",
            "cann_version": "9.0",
            "input_shapes": ["[4,8,128]"] * 4,
            "input_names": ["query_ref", "key_ref", "cos", "sin"],
            "input_dtypes": ["BF16"] * 4,
            "input_formats": ["ND"] * 4,
            "attrs": {"layout": 1, "rotary_mode": "half"},
        }
    )
    assert binding["status"] == "bound"
    path = tmp_path / "repro_binding.json"
    path.write_text(json.dumps(binding), encoding="utf-8")
    return path


def _make_git_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Lease Test",
        "GIT_AUTHOR_EMAIL": "ci@example.invalid",
        "GIT_COMMITTER_NAME": "Lease Test",
        "GIT_COMMITTER_EMAIL": "ci@example.invalid",
    }
    cfg = ("-c", "user.name=Lease Test", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false")

    def run_git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *cfg, "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=git_env,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout

    run_git("init", "-q")
    (repo / "mod.py").write_text("X = 1\n", encoding="utf-8")
    run_git("add", "-A")
    run_git("commit", "-qm", "base")
    base = run_git("rev-parse", "HEAD").strip()
    (repo / "mod.py").write_text("X = 2\n", encoding="utf-8")
    run_git("add", "-A")
    run_git("commit", "-qm", "pr")
    return repo, base


# ---------------------------------------------------------------------------
# 1. Core parser, validator, Gang env injection, and conflict checks
# ---------------------------------------------------------------------------


def test_lease_receipt_pure_cpu_import_and_file_json_parsing(tmp_path: Path) -> None:
    assert "torch_npu" not in sys.modules
    receipt = _make_receipt()
    lease_path = tmp_path / "lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    parser = argparse.ArgumentParser()
    lease_receipt.add_lease_arguments(parser)

    ns_file = parser.parse_args(["--lease-file", str(lease_path)])
    ov_file = lease_receipt.resolve_lease_overlay(ns_file)
    assert ov_file is not None
    assert ov_file["lease_id"] == "lease-npu-001"
    assert ov_file["fence_token"] == 42
    assert ov_file["coordination_epoch"] == "epoch-7"
    assert ov_file["allowed_phy_ids"] == [2, 3]
    assert ov_file["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"
    assert ov_file["has_gang"] is False

    ns_json = parser.parse_args(["--lease-json", json.dumps(_make_receipt(coordination_epoch=0))])
    ov_json = lease_receipt.resolve_lease_overlay(ns_json)
    assert ov_json is not None
    assert ov_json["coordination_epoch"] == 0
    assert ov_json["env"]["MINDIE_COORDINATION_EPOCH"] == "0"
    assert ov_json["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"
    assert ov_json["env"]["MINDIE_LEASE_ID"] == "lease-npu-001"
    assert ov_json["env"]["MINDIE_FENCE_TOKEN"] == "42"
    assert "MASTER_ADDR" not in ov_json["env"]
    assert "NNODES" not in ov_json["env"]

    # Uppercase ASCEND_RT_VISIBLE_DEVICES JSON field is also accepted when consistent.
    upper_receipt = _make_receipt()
    upper_receipt.pop("ascend_rt_visible_devices")
    upper_receipt["ASCEND_RT_VISIBLE_DEVICES"] = "2,3"
    ov_upper = lease_receipt.parse_lease_receipt(upper_receipt)
    assert ov_upper["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"


def test_lease_receipt_gang_env_injection_and_scoped_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    gang_top = _make_gang_receipt()
    ov = lease_receipt.parse_lease_receipt(gang_top)
    assert ov["has_gang"] is True
    assert ov["MASTER_ADDR"] == "192.0.2.10"
    assert ov["MASTER_PORT"] == "30123"
    assert ov["NNODES"] == "2"
    assert ov["NODE_RANK"] == "1"

    base_env = {"PATH": "/usr/bin", "ASCEND_RT_VISIBLE_DEVICES": "0"}
    merged = lease_receipt.apply_lease_env(base_env, ov)
    assert base_env["ASCEND_RT_VISIBLE_DEVICES"] == "0"  # caller dict untouched
    assert merged["ASCEND_RT_VISIBLE_DEVICES"] == "4,5,6,7"
    assert merged["MINDIE_LEASE_ID"] == "lease-gang-002"
    assert merged["MINDIE_FENCE_TOKEN"] == "99"
    assert merged["MINDIE_COORDINATION_EPOCH"] == "3"
    assert merged["MASTER_ADDR"] == "192.0.2.10"
    assert merged["MASTER_PORT"] == "30123"
    assert merged["NNODES"] == "2"
    assert merged["NODE_RANK"] == "1"
    assert merged["LOCAL_RANK"] == "0"

    # Nested gang dict form (emitted by coord.LeaseReceipt.to_receipt_dict()).
    nested = _make_receipt(
        allowed_phy_ids=[0, 1],
        ascend_rt_visible_devices="0,1",
        gang={
            "master_addr": "192.0.2.20",
            "master_port": 31000,
            "nnodes": 4,
            "node_rank": 2,
            "nproc_per_node": 2,
        },
    )
    ov_nested = lease_receipt.parse_lease_receipt(nested)
    assert ov_nested["has_gang"] is True
    assert ov_nested["env"]["MASTER_ADDR"] == "192.0.2.20"
    assert ov_nested["env"]["MASTER_PORT"] == "31000"
    assert ov_nested["env"]["NNODES"] == "4"
    assert ov_nested["env"]["NODE_RANK"] == "2"

    # scoped_lease_env restores os.environ even when body raises.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "9")
    monkeypatch.delenv("MINDIE_LEASE_ID", raising=False)
    with pytest.raises(RuntimeError, match="boom"), lease_receipt.scoped_lease_env(ov):
        assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "4,5,6,7"
        assert os.environ["MINDIE_LEASE_ID"] == "lease-gang-002"
        raise RuntimeError("boom")
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "9"
    assert "MINDIE_LEASE_ID" not in os.environ


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        _make_receipt(schema_version="mindie-lease-receipt/2"),
        _make_receipt(lease_id=""),
        _make_receipt(lease_id="   "),
        _make_receipt(fence_token=0),
        _make_receipt(fence_token=-1),
        _make_receipt(fence_token=True),
        _make_receipt(fence_token="42"),
        _make_receipt(coordination_epoch=-1),
        _make_receipt(coordination_epoch="-1"),
        _make_receipt(coordination_epoch=""),
        _make_receipt(coordination_epoch=True),
        _make_receipt(coordination_epoch=None),
        _make_receipt(allowed_phy_ids=[]),
        _make_receipt(allowed_phy_ids=[-1]),
        _make_receipt(allowed_phy_ids=[2, 2], ascend_rt_visible_devices="2,2"),
        _make_receipt(ascend_rt_visible_devices=""),
        _make_receipt(ascend_rt_visible_devices="0,1"),  # disagrees with [2, 3]
        _make_receipt(ascend_rt_visible_devices="3,2"),  # order disagrees with [2, 3]
        _make_receipt(nnodes=2, node_rank=0),  # Gang missing master_addr/master_port
        _make_receipt(nnodes=2, node_rank=2, master_addr="192.0.2.1", master_port=30000),
        _make_receipt(nnodes=2, node_rank=0, master_addr="192.0.2.1", master_port=0),
        _make_receipt(nnodes=1, gang={"nnodes": 2, "master_addr": "192.0.2.1", "master_port": 30000}),
    ],
)
def test_lease_receipt_rejects_malformed_or_invalid_fields(bad_payload: dict[str, Any]) -> None:
    with pytest.raises(lease_receipt.LeaseReceiptError):
        lease_receipt.parse_lease_receipt(bad_payload)


def test_lease_receipt_rejects_mutual_exclusion_and_cli_conflicts(tmp_path: Path) -> None:
    receipt = _make_gang_receipt()
    lease_path = tmp_path / "gang.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    parser = argparse.ArgumentParser()
    lease_receipt.add_lease_arguments(parser)

    # Mutually exclusive --lease-file and --lease-json.
    both = parser.parse_args(["--lease-file", str(lease_path), "--lease-json", json.dumps(receipt)])
    with pytest.raises(lease_receipt.LeaseReceiptError, match="mutually exclusive"):
        lease_receipt.resolve_lease_overlay(both)

    # Matching explicit overrides succeed.
    matching = parser.parse_args(
        [
            "--lease-file",
            str(lease_path),
            "--allowed-phy-ids",
            "4..7",
            "--devices",
            "4,5,6,7",
            "--fence-token",
            "99",
            "--master-addr",
            "192.0.2.10",
            "--master-port",
            "30123",
            "--nnodes",
            "2",
            "--node-rank",
            "1",
        ]
    )
    resolved = lease_receipt.resolve_lease_overlay(matching)
    assert resolved is not None
    assert resolved["lease_id"] == "lease-gang-002"

    # Conflicting explicit CLI overrides fail closed.
    conflict_cases = [
        ["--lease-file", str(lease_path), "--allowed-phy-ids", "0,1"],
        ["--lease-file", str(lease_path), "--devices", "4,5"],
        ["--lease-file", str(lease_path), "--fence-token", "100"],
        ["--lease-file", str(lease_path), "--master-addr", "192.0.2.99"],
        ["--lease-file", str(lease_path), "--master-port", "30999"],
        ["--lease-file", str(lease_path), "--nnodes", "4"],
        ["--lease-file", str(lease_path), "--node-rank", "0"],
    ]
    for argv in conflict_cases:
        ns = parser.parse_args(argv)
        with pytest.raises(lease_receipt.LeaseReceiptError, match="conflict"):
            lease_receipt.resolve_lease_overlay(ns)


# ---------------------------------------------------------------------------
# 2. T3 CLI Wiring: fabric-probe, repro-op, bench {abi, run-plan, sku, subgraph, pr-ab}
# ---------------------------------------------------------------------------


def test_fabric_probe_cli_lease_injection_and_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _make_gang_receipt(allowed_phy_ids=[0, 1], ascend_rt_visible_devices="0,1")
    lease_path = tmp_path / "lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    rc = fabric_probe.main(
        [
            "--world-size",
            "2",
            "--ranks-per-node",
            "2",
            "--duration-s",
            "20",
            "--lease-file",
            str(lease_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["allowed_phy_ids"] == [0, 1]
    assert payload["lease"]["lease_id"] == "lease-gang-002"
    assert payload["lease"]["fence_token"] == 99
    assert payload["lease"]["coordination_epoch"] == 3
    assert payload["lease"]["nnodes"] == 2
    assert payload["lease"]["node_rank"] == 1

    # Conflicting --allowed-phy-ids and --fence-token fail closed with exit code 2.
    rc_bad_phy = fabric_probe.main(
        ["--world-size", "2", "--lease-file", str(lease_path), "--allowed-phy-ids", "6,7"]
    )
    assert rc_bad_phy == 2
    assert "conflict" in capsys.readouterr().err

    rc_bad_tok = profiler_main(
        ["fabric-probe", "--world-size", "2", "--lease-json", json.dumps(receipt), "--fence-token", "7"]
    )
    assert rc_bad_tok == 2
    assert "conflict" in capsys.readouterr().err

    # Campaign dry-run delegation forwards lease cleanly.
    camp_dir = tmp_path / "fabric_camp"
    rc_camp = fabric_probe.main(
        [
            "--world-size",
            "2",
            "--ranks-per-node",
            "2",
            "--duration-s",
            "20",
            "--campaign-dir",
            str(camp_dir),
            "--dry-run",
            "--lease-file",
            str(lease_path),
        ]
    )
    assert rc_camp == 0
    camp_payload = json.loads(capsys.readouterr().out)
    assert camp_payload["status"] == "dry_run"
    assert camp_payload["lease"]["lease_id"] == "lease-gang-002"


def test_repro_op_cli_pure_cpu_and_run_lease_env_injection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding_path = _make_repro_binding_file(tmp_path)
    receipt = _make_gang_receipt()
    lease_path = tmp_path / "repro_lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    # 1. Pure-CPU generation (without --run) attaches lease provenance and spawns no subprocess.
    out_dir = tmp_path / "repro_gen"
    rc = repro_op.main(
        ["--row", str(binding_path), "--output-dir", str(out_dir), "--lease-file", str(lease_path)]
    )
    assert rc == 0
    gen_summary = json.loads(capsys.readouterr().out)
    assert gen_summary["status"] == "ready"
    assert gen_summary["lease"]["lease_id"] == "lease-gang-002"
    assert gen_summary["lease"]["fence_token"] == 99
    assert "execution" not in gen_summary

    # 2. --run --dry-run runs generated repro.py in a real subprocess with injected lease env.
    captured_env: dict[str, str] = {}
    orig_exec = repro_op._execute_repro_script

    def spy_exec(script_path: Path, *, env, dry_run: bool = False, timeout_s=None):
        captured_env.update(dict(env))
        return orig_exec(script_path, env=env, dry_run=dry_run, timeout_s=timeout_s)

    monkeypatch.setattr(repro_op, "_execute_repro_script", spy_exec)
    rc_run = repro_op.main(
        [
            "--row",
            str(binding_path),
            "--run",
            "--dry-run",
            "--lease-json",
            json.dumps(receipt),
        ]
    )
    assert rc_run == 0
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["execution"]["returncode"] == 0
    assert run_summary["execution"]["result"]["status"] == "dry_run"
    assert captured_env["ASCEND_RT_VISIBLE_DEVICES"] == "4,5,6,7"
    assert captured_env["MINDIE_LEASE_ID"] == "lease-gang-002"
    assert captured_env["MINDIE_FENCE_TOKEN"] == "99"
    assert captured_env["MINDIE_COORDINATION_EPOCH"] == "3"
    assert captured_env["MASTER_ADDR"] == "192.0.2.10"
    assert captured_env["MASTER_PORT"] == "30123"
    assert captured_env["NNODES"] == "2"
    assert captured_env["NODE_RANK"] == "1"

    # 3. Standalone --run --allowed-phy-ids --fence-token (Mode B from profiler_bridge).
    captured_env.clear()
    rc_mode_b = repro_op.main(
        [
            "--row",
            str(binding_path),
            "--run",
            "--dry-run",
            "--allowed-phy-ids",
            "1,2",
            "--fence-token",
            "17",
        ]
    )
    assert rc_mode_b == 0
    capsys.readouterr()
    assert captured_env["ASCEND_RT_VISIBLE_DEVICES"] == "1,2"
    assert captured_env["MINDIE_FENCE_TOKEN"] == "17"

    # 4. Fail-closed exit code 2 on conflicting --fence-token / malformed JSON.
    assert repro_op.main(
        ["--row", str(binding_path), "--lease-file", str(lease_path), "--fence-token", "1"]
    ) == 2
    assert "conflict" in capsys.readouterr().err
    assert repro_op.main(["--row", str(binding_path), "--lease-json", "{bad json"]) == 2
    capsys.readouterr()


def test_bench_subcommands_lease_injection_and_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receipt = _make_gang_receipt(allowed_phy_ids=[2, 3], ascend_rt_visible_devices="2,3")
    lease_path = tmp_path / "bench_lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    # A. bench abi (with fake torch/npu) receives lease env, verifies phy_id, emits portable receipt.
    class FakeNpu:
        def set_device(self, ordinal):
            self.ordinal = ordinal

        def mem_get_info(self):
            return (16 * abi.GIB, 64 * abi.GIB)

        def get_device_properties(self, ordinal):
            return type("Props", (), {"name": "Ascend910B4", "total_memory": 64 * abi.GIB})()

    class FakeTorch:
        npu = FakeNpu()

    observed_abi_env: dict[str, str] = {}

    def fake_resolver(ordinal: int) -> int:
        observed_abi_env["ASCEND_RT_VISIBLE_DEVICES"] = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        observed_abi_env["MINDIE_LEASE_ID"] = os.environ.get("MINDIE_LEASE_ID", "")
        observed_abi_env["MINDIE_FENCE_TOKEN"] = os.environ.get("MINDIE_FENCE_TOKEN", "")
        return 2

    monkeypatch.setattr(abi, "_load_torch", lambda: (FakeTorch(), FakeTorch.npu))
    monkeypatch.setattr(abi, "_platform_resolver", lambda: fake_resolver)
    monkeypatch.delenv(abi.LOCAL_RANK_ENV, raising=False)
    monkeypatch.delenv(abi.VISIBLE_DEVICES_ENV, raising=False)

    abi_out = tmp_path / "abi.json"
    assert bench_main(["abi", "--lease-file", str(lease_path), "--out", str(abi_out)]) == 0
    capsys.readouterr()
    abi_payload = json.loads(abi_out.read_text(encoding="utf-8"))
    assert abi_payload["status"] == "ok"
    assert abi_payload["device"]["allowed_phy_ids"] == [2, 3]
    assert abi_payload["lease"]["lease_id"] == "lease-gang-002"
    assert abi.portable_violations(abi_payload) == []
    assert observed_abi_env == {
        "ASCEND_RT_VISIBLE_DEVICES": "2,3",
        "MINDIE_LEASE_ID": "lease-gang-002",
        "MINDIE_FENCE_TOKEN": "99",
    }
    assert abi.VISIBLE_DEVICES_ENV not in os.environ  # restored by scoped_lease_env

    # bench abi conflict -> exit 2
    assert bench_main(["abi", "--lease-file", str(lease_path), "--allowed-phy-ids", "0"]) == 2
    capsys.readouterr()

    # B. bench run-plan --dry-run with Gang lease succeeds without false conflict on defaults.
    l0_plan = build_l0_plan(sku="DAV_2201", domains=[1], dtypes=["bf16"])
    sliced = l0_plan["cases"][:1]
    small_plan = seal_payload(
        {**l0_plan, "cases": sliced, "reverse_index": {c["case_id"]: [] for c in sliced}},
        "plan_sha256",
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(small_plan), encoding="utf-8")
    assert small_plan["schema"] == PLAN_V2_SCHEMA

    rc_rp = bench_main(
        [
            "run-plan",
            "--plan",
            str(plan_path),
            "--campaign-dir",
            str(tmp_path / "camp_rp"),
            "--dry-run",
            "--lease-file",
            str(lease_path),
        ]
    )
    assert rc_rp == 0
    rp_out = json.loads(capsys.readouterr().out)
    assert rp_out["status"] == "dry_run"
    assert rp_out["lease"]["lease_id"] == "lease-gang-002"
    assert abi.portable_violations(rp_out) == []

    # bench run-plan conflict on --nnodes / --fence-token -> exit 2.
    assert (
        campaign_runner.main(
            [
                "--plan",
                str(plan_path),
                "--campaign-dir",
                str(tmp_path / "camp_rp"),
                "--dry-run",
                "--lease-file",
                str(lease_path),
                "--nnodes",
                "8",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # C. bench sku --dry-run with --lease-json.
    rc_sku = bench_main(
        [
            "sku",
            "--domain",
            "1",
            "--dtype",
            "bf16",
            "--limit",
            "1",
            "--campaign-dir",
            str(tmp_path / "camp_sku"),
            "--dry-run",
            "--lease-json",
            json.dumps(receipt),
        ]
    )
    assert rc_sku == 0
    sku_out = json.loads(capsys.readouterr().out)
    assert sku_out["lease"]["lease_id"] == "lease-gang-002"
    assert (
        bench_main(
            [
                "sku",
                "--limit",
                "1",
                "--dry-run",
                "--lease-file",
                str(lease_path),
                "--fence-token",
                "1",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # D. bench subgraph --dry-run with --lease-file (both v2 plan and conflict check).
    rc_sub = bench_main(
        [
            "subgraph",
            "--plan",
            str(plan_path),
            "--campaign-dir",
            str(tmp_path / "camp_sub"),
            "--dry-run",
            "--lease-file",
            str(lease_path),
        ]
    )
    assert rc_sub == 0
    sub_out = json.loads(capsys.readouterr().out)
    assert sub_out["lease"]["lease_id"] == "lease-gang-002"
    assert (
        bench_main(
            [
                "subgraph",
                "--plan",
                str(plan_path),
                "--dry-run",
                "--lease-file",
                str(lease_path),
                "--devices",
                "0,1",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # E. bench pr-ab injects lease + Gang env into real ABBA trial subprocesses and fails closed on conflict.
    repo, base = _make_git_repo(tmp_path)
    env_dump = tmp_path / "pr_ab_env.jsonl"
    probe_code = (
        "import json, os\n"
        f"with open({str(env_dump)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({\n"
        "        'vis': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
        "        'lease': os.environ.get('MINDIE_LEASE_ID'),\n"
        "        'token': os.environ.get('MINDIE_FENCE_TOKEN'),\n"
        "        'epoch': os.environ.get('MINDIE_COORDINATION_EPOCH'),\n"
        "        'master': os.environ.get('MASTER_ADDR'),\n"
        "        'port': os.environ.get('MASTER_PORT'),\n"
        "        'nnodes': os.environ.get('NNODES'),\n"
        "        'rank': os.environ.get('NODE_RANK'),\n"
        "    }) + chr(10))\n"
        "print(json.dumps({'duration_ms': 1.25, 'outputs_ok': True}))\n"
    )
    trial_script = tmp_path / "trial_probe.py"
    trial_script.write_text(probe_code, encoding="utf-8")
    trial_cmd = f'"{sys.executable.replace(chr(92), "/")}" "{str(trial_script).replace(chr(92), "/")}"'
    overlay_root = tmp_path / "pr_ab_lease_wt"
    rc_prab = pr_overlay.main(
        [
            "--repo",
            str(repo),
            "--base",
            base,
            "--candidate",
            "HEAD",
            "--overlay-id",
            "lease-prab",
            "--overlay-root",
            str(overlay_root),
            "--trial-cmd",
            trial_cmd,
            "--trials",
            "1",
            "--remove",
            "--lease-file",
            str(lease_path),
        ]
    )
    assert rc_prab == 0
    prab_out = json.loads(capsys.readouterr().out)
    assert prab_out["lease"]["lease_id"] == "lease-gang-002"
    assert not overlay_root.exists()
    seen_envs = [json.loads(line) for line in env_dump.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(seen_envs) == 2
    for item in seen_envs:
        assert item == {
            "vis": "2,3",
            "lease": "lease-gang-002",
            "token": "99",
            "epoch": "3",
            "master": "192.0.2.10",
            "port": "30123",
            "nnodes": "2",
            "rank": "1",
        }
    assert (
        pr_overlay.main(
            [
                "--repo",
                str(repo),
                "--base",
                base,
                "--candidate",
                "HEAD",
                "--overlay-id",
                "bad-lease",
                "--lease-file",
                str(lease_path),
                "--fence-token",
                "5",
            ]
        )
        == 2
    )
    capsys.readouterr()


def test_capture_cli_lease_env_injection_and_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    receipt = _make_gang_receipt(allowed_phy_ids=[2, 3], ascend_rt_visible_devices="2,3")
    lease_path = tmp_path / "capture_lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")

    # 1. Real launch-mode child subprocess receives all lease + Gang env vars via capture_profile.
    fake_root = tmp_path / "fake_cann"
    fake_root.mkdir(parents=True, exist_ok=True)
    fake_so = fake_root / "libdummy.so"
    fake_so.write_bytes(b"")
    fake_install = native_capture.Cann9Installation(
        cann_root=fake_root,
        arch="aarch64",
        arch_dir=fake_root,
        version="9.2.1",
        major_version=9,
        minor_version=2,
        innerversion="V100",
        acl_include_dir=fake_root,
        mspti_include_dir=fake_root,
        libascendcl_so=fake_so,
        libmsprofiler_so=fake_so,
        libmspti_so=fake_so,
        msprof_bin=fake_so,
    )
    orig_build_preload = native_capture.build_preload_env

    def _safe_preload_env(install, shim_so, shm_path, *, gear_code, base_env=None):
        env = orig_build_preload(install, shim_so, shm_path, gear_code=gear_code, base_env=base_env)
        env.pop("LD_PRELOAD", None)
        return env

    monkeypatch.setattr(native_capture, "discover_cann9", lambda *_a, **_kw: fake_install)
    monkeypatch.setattr(native_capture, "capability_matrix", lambda *_a, **_kw: {"native_shim": True})
    monkeypatch.setattr(native_capture, "ensure_capture_shim_binary", lambda *_a, **_kw: fake_so)
    monkeypatch.setattr(native_capture, "build_preload_env", _safe_preload_env)

    env_dump = tmp_path / "capture_child_env.json"
    child_script = tmp_path / "child_env_probe.py"
    child_script.write_text(
        "import json, os\n"
        f"with open({str(env_dump)!r}, 'w', encoding='utf-8') as fh:\n"
        "    json.dump({\n"
        "        'ASCEND_RT_VISIBLE_DEVICES': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
        "        'MINDIE_LEASE_ID': os.environ.get('MINDIE_LEASE_ID'),\n"
        "        'MINDIE_FENCE_TOKEN': os.environ.get('MINDIE_FENCE_TOKEN'),\n"
        "        'MINDIE_COORDINATION_EPOCH': os.environ.get('MINDIE_COORDINATION_EPOCH'),\n"
        "        'MINDIE_ALLOWED_PHY_IDS': os.environ.get('MINDIE_ALLOWED_PHY_IDS'),\n"
        "        'MINDIE_BENCH_ALLOWED_PHY_IDS': os.environ.get('MINDIE_BENCH_ALLOWED_PHY_IDS'),\n"
        "        'LOCAL_RANK': os.environ.get('LOCAL_RANK'),\n"
        "        'MASTER_ADDR': os.environ.get('MASTER_ADDR'),\n"
        "        'MASTER_PORT': os.environ.get('MASTER_PORT'),\n"
        "        'NNODES': os.environ.get('NNODES'),\n"
        "        'NODE_RANK': os.environ.get('NODE_RANK'),\n"
        "    }, fh)\n",
        encoding="utf-8",
    )
    cap_out = tmp_path / "capture_report.json"
    cli_capture.main(
        [
            "--output-dir",
            str(tmp_path / "cap_run"),
            "--shm-dir",
            str(tmp_path / "cap_shm"),
            "--output",
            str(cap_out),
            "--warmup-timeout-s",
            "2.0",
            "--capture-timeout-s",
            "1.0",
            "--cleanup-grace-s",
            "0.2",
            "--lease-file",
            str(lease_path),
            "--",
            sys.executable,
            str(child_script),
        ]
    )
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["lease"]["lease_id"] == "lease-gang-002"
    assert cli_summary["lease"]["fence_token"] == 99
    saved_report = json.loads(cap_out.read_text(encoding="utf-8"))
    assert saved_report["lease"]["lease_id"] == "lease-gang-002"
    assert saved_report["lease"]["allowed_phy_ids"] == [2, 3]
    child_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert child_env == {
        "ASCEND_RT_VISIBLE_DEVICES": "2,3",
        "MINDIE_LEASE_ID": "lease-gang-002",
        "MINDIE_FENCE_TOKEN": "99",
        "MINDIE_COORDINATION_EPOCH": "3",
        "MINDIE_ALLOWED_PHY_IDS": "2,3",
        "MINDIE_BENCH_ALLOWED_PHY_IDS": "2,3",
        "LOCAL_RANK": "0",
        "MASTER_ADDR": "192.0.2.10",
        "MASTER_PORT": "30123",
        "NNODES": "2",
        "NODE_RANK": "1",
    }

    # 2. --prepare-session injects lease env into inject_env and attaches lease provenance.
    rc_prep = cli_capture.main(
        [
            "--prepare-session",
            "lease_prep_sess",
            "--output-dir",
            str(tmp_path / "prep_out"),
            "--shm-dir",
            str(tmp_path / "cap_shm"),
            "--lease-json",
            json.dumps(receipt),
        ]
    )
    assert rc_prep == 0
    prep_payload = json.loads(capsys.readouterr().out)
    assert prep_payload["status"] == "standby_ready"
    assert prep_payload["lease"]["lease_id"] == "lease-gang-002"
    assert prep_payload["inject_env"]["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"
    assert prep_payload["inject_env"]["MINDIE_LEASE_ID"] == "lease-gang-002"
    assert prep_payload["inject_env"]["MINDIE_FENCE_TOKEN"] == "99"
    assert prep_payload["inject_env"]["MASTER_ADDR"] == "192.0.2.10"
    assert prep_payload["inject_env"]["NNODES"] == "2"

    # 3. Fail-closed exit code 2 on conflicting overrides / malformed lease before capture_profile runs.
    def _must_not_run(*_a, **_kw):
        raise AssertionError("capture_profile must not run when lease conflicts")

    monkeypatch.setattr(cli_capture, "capture_profile", _must_not_run)
    for bad_argv in (
        ["--lease-file", str(lease_path), "--allowed-phy-ids", "0,1", "--", "echo", "hi"],
        ["--lease-file", str(lease_path), "--devices", "6,7", "--", "echo", "hi"],
        ["--lease-file", str(lease_path), "--fence-token", "7", "--", "echo", "hi"],
        ["--lease-file", str(lease_path), "--nnodes", "4", "--", "echo", "hi"],
        ["--lease-file", str(lease_path), "--lease-json", json.dumps(receipt), "--", "echo", "hi"],
        ["--lease-json", "{malformed", "--", "echo", "hi"],
    ):
        assert profiler_main(["capture", *bad_argv]) == 2
        assert capsys.readouterr().err.strip()


# ---------------------------------------------------------------------------
# 3. Additive kv_len_contract field on observation_row_v2
# ---------------------------------------------------------------------------


def test_observation_row_v2_includes_kv_len_contract_per_sequence() -> None:
    row = observations.observation_row_v2(
        env_fingerprint_id="env-a3-cann9-abcdef0123456789",
        canonical_key_digest="deadbeef01234567",
        acquisition_uid="acq-1",
        observed_clock_mhz=1650.0,
        clock_operator="busy_union",
        capture_mode="eager",
        plan_id="plan-1",
        case={"case_id": "c1", "hardware": "Ascend910_9382", "dtype": "bf16", "shape": {"seq_len": 2048}},
        run_id="run-1",
        split="train",
        boundary="device_kernel",
        timing_mode="eager",
        residency="cold_hbm",
        trial=0,
        repeat_index=0,
        rank=0,
        duration_ms=0.42,
        source="capture://bench-unit/c1.json",
    )
    assert row["schema"] == "mindie-bench-observation/2"
    assert row["kv_len_contract"] == "per_sequence"
    assert row["env_fingerprint_id"] == "env-a3-cann9-abcdef0123456789"
    assert row["canonical_key_digest"] == "deadbeef01234567"
    assert row["clock_operator"] == "busy_union"
    assert row["duration_ms"] == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# 4. RC-3: Sealed campaign_sha256 with lease metadata & rank-0-only --out emit
# ---------------------------------------------------------------------------


def test_rc3_campaign_manifest_and_out_seal_valid_with_lease_and_rank0_only_emit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-3: Lease metadata must be included BEFORE campaign_sha256 sealing; only rank 0 emits --out."""
    import types

    from mindie_agent.profiler.bench import timing
    from mindie_agent.profiler.bench.campaign_store import verify_seal

    receipt = _make_gang_receipt(allowed_phy_ids=[2, 3], ascend_rt_visible_devices="2,3")
    l0_plan = build_l0_plan(sku="DAV_2201", domains=[1], dtypes=["bf16"])
    sliced = l0_plan["cases"][:1]
    small_plan = seal_payload(
        {**l0_plan, "cases": sliced, "reverse_index": {c["case_id"]: [] for c in sliced}},
        "plan_sha256",
    )
    plan_path = tmp_path / "rc3_plan.json"
    plan_path.write_text(json.dumps(small_plan), encoding="utf-8")

    class _FakeNpu:
        def set_device(self, ordinal: int) -> None:
            self.ordinal = ordinal

        def mem_get_info(self) -> tuple[int, int]:
            return (16 * abi.GIB, 64 * abi.GIB)

        def get_device_properties(self, ordinal: int) -> Any:
            return types.SimpleNamespace(name="Ascend910B4", total_memory=64 * abi.GIB, clock_rate_mhz=1650.0)

        def synchronize(self) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.__path__ = []  # type: ignore[attr-defined]
    fake_torch.npu = _FakeNpu()  # type: ignore[attr-defined]
    fake_dist = types.ModuleType("torch.distributed")
    fake_dist.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_torch.distributed = fake_dist  # type: ignore[attr-defined]
    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.npu = fake_torch.npu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(abi, "_platform_resolver", lambda: (lambda _ord: 2))
    monkeypatch.setenv(abi.LOCAL_RANK_ENV, "0")
    monkeypatch.delenv(abi.VISIBLE_DEVICES_ENV, raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    def fake_admit_context(**kw: Any) -> dict[str, Any]:
        return {
            "torch": kw["torch"],
            "torch_npu": kw["torch_npu"],
            "device": {"ordinal": 0, "physical_id": 2, "allowed_phy_ids": list(kw["allowed_phy_ids"])},
            "protocol": timing.MeasurementProtocol(timing.TorchTimingRuntime(None, allow_cpu_smoke=True), warmups=0, trials=1, repeats=1),
            "allow_cpu_smoke": True,
        }

    monkeypatch.setattr(timing, "admit_context", fake_admit_context)
    monkeypatch.setattr(timing, "close_context", lambda _ctx: None)

    camp_dir = tmp_path / "rc3_camp"
    out_path = tmp_path / "rc3_out.json"
    rc = campaign_runner.main(
        [
            "--plan", str(plan_path),
            "--campaign-dir", str(camp_dir),
            "--allow-cpu-smoke",
            "--lease-json", json.dumps(receipt),
            "--out", str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    out_manifest = json.loads(out_path.read_text(encoding="utf-8"))
    disk_manifests = list(camp_dir.rglob("campaign_manifest.json"))
    assert len(disk_manifests) == 1
    disk_manifest = json.loads(disk_manifests[0].read_text(encoding="utf-8"))

    assert out_manifest["lease"]["lease_id"] == "lease-gang-002"
    assert disk_manifest["lease"]["lease_id"] == "lease-gang-002"
    assert verify_seal(out_manifest, "campaign_sha256") is True
    assert verify_seal(disk_manifest, "campaign_sha256") is True
    assert out_manifest["campaign_sha256"] == disk_manifest["campaign_sha256"]
    assert abi.portable_violations(out_manifest) == []

    # Rank != 0 under WORLD_SIZE > 1 must NOT write --out.
    rank1_out = tmp_path / "rank1_should_not_exist.json"
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        campaign_runner,
        "execute_campaign",
        lambda *_a, **_kw: dict(out_manifest),
    )

    class _NoopRuntime:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.dist = None
            self.groups: dict[str, Any] = {}
            self.initialized = False

        def init_process_group(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(campaign_runner, "TorchJointRuntime", _NoopRuntime)
    rc_rank1 = campaign_runner.main(
        [
            "--plan", str(plan_path),
            "--campaign-dir", str(camp_dir),
            "--allow-cpu-smoke",
            "--world-size", "2",
            "--lease-json", json.dumps(receipt),
            "--out", str(rank1_out),
        ]
    )
    assert rc_rank1 == 0
    assert not rank1_out.exists()
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# 5. RC-9: Standalone --devices normalization across T3 CLIs + fail-closed exit 2
# ---------------------------------------------------------------------------


def test_rc9_standalone_devices_override_across_t3_clis_and_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-9: Standalone --devices must normalize onto allowed_phy_ids across all T3 CLIs and fail closed on conflicts."""
    import types

    from mindie_agent.profiler.bench import timing

    # 1. fabric-probe: --devices produces identical allowed_phy_ids to --allowed-phy-ids.
    for flag, expected in (("--devices", [4, 5]), ("--allowed-phy-ids", [4, 5])):
        rc = profiler_main(["fabric-probe", "--world-size", "2", "--ranks-per-node", "2", flag, "4,5"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["allowed_phy_ids"] == expected
    # Matching --devices and --allowed-phy-ids succeeds; conflicting fails closed with exit 2.
    assert profiler_main(["fabric-probe", "--world-size", "2", "--ranks-per-node", "2", "--devices", "4,5", "--allowed-phy-ids", "4..5"]) == 0
    capsys.readouterr()
    assert profiler_main(["fabric-probe", "--world-size", "2", "--ranks-per-node", "2", "--devices", "4,5", "--allowed-phy-ids", "0,1"]) == 2
    assert "conflict" in capsys.readouterr().err
    assert profiler_main(["fabric-probe", "--world-size", "2", "--ranks-per-node", "2", "--devices", "bad"]) == 2
    capsys.readouterr()

    # 2. repro-op: standalone --devices injects ASCEND_RT_VISIBLE_DEVICES / MINDIE_ALLOWED_PHY_IDS.
    binding_path = _make_repro_binding_file(tmp_path)
    captured_env: dict[str, str] = {}
    orig_exec = repro_op._execute_repro_script

    def spy_exec(script_path: Path, *, env: Any, dry_run: bool = False, timeout_s: Any = None) -> dict[str, Any]:
        captured_env.update(dict(env))
        return orig_exec(script_path, env=env, dry_run=dry_run, timeout_s=timeout_s)

    monkeypatch.setattr(repro_op, "_execute_repro_script", spy_exec)
    assert repro_op.main(["--row", str(binding_path), "--run", "--dry-run", "--devices", "4,5"]) == 0
    capsys.readouterr()
    assert captured_env["ASCEND_RT_VISIBLE_DEVICES"] == "4,5"
    assert captured_env["MINDIE_ALLOWED_PHY_IDS"] == "4,5"
    assert repro_op.main(["--row", str(binding_path), "--dry-run", "--devices", "4,5", "--allowed-phy-ids", "0,1"]) == 2
    assert "conflict" in capsys.readouterr().err

    # 3. bench abi: standalone --devices populates allowed_phy_ids on device receipt.
    class _FakeNpu:
        def set_device(self, ordinal: int) -> None:
            self.ordinal = ordinal

        def mem_get_info(self) -> tuple[int, int]:
            return (16 * abi.GIB, 64 * abi.GIB)

        def get_device_properties(self, ordinal: int) -> Any:
            return types.SimpleNamespace(name="Ascend910B4", total_memory=64 * abi.GIB)

    class _FakeTorch:
        npu = _FakeNpu()

    monkeypatch.setattr(abi, "_load_torch", lambda: (_FakeTorch(), _FakeTorch.npu))
    monkeypatch.setattr(abi, "_platform_resolver", lambda: (lambda _ord: 4))
    monkeypatch.setenv(abi.LOCAL_RANK_ENV, "0")
    monkeypatch.delenv(abi.VISIBLE_DEVICES_ENV, raising=False)
    monkeypatch.delenv(abi.ALLOWED_PHY_IDS_ENV, raising=False)
    abi_out = tmp_path / "rc9_abi.json"
    assert bench_main(["abi", "--devices", "4,5", "--out", str(abi_out)]) == 0
    capsys.readouterr()
    abi_payload = json.loads(abi_out.read_text(encoding="utf-8"))
    assert abi_payload["status"] == "ok"
    assert abi_payload["device"]["allowed_phy_ids"] == [4, 5]
    assert bench_main(["abi", "--devices", "4,5", "--allowed-phy-ids", "0,1"]) == 2
    assert "conflict" in capsys.readouterr().err

    # 4. bench run-plan: standalone --devices passes allowed_phy_ids=(4, 5) into admit_context.
    l0_plan = build_l0_plan(sku="DAV_2201", domains=[1], dtypes=["bf16"])
    sliced = l0_plan["cases"][:1]
    small_plan = seal_payload(
        {**l0_plan, "cases": sliced, "reverse_index": {c["case_id"]: [] for c in sliced}},
        "plan_sha256",
    )
    plan_path = tmp_path / "rc9_plan.json"
    plan_path.write_text(json.dumps(small_plan), encoding="utf-8")

    fake_torch_mod = types.ModuleType("torch")
    fake_torch_mod.__path__ = []  # type: ignore[attr-defined]
    fake_torch_mod.npu = _FakeNpu()  # type: ignore[attr-defined]
    fake_dist_mod = types.ModuleType("torch.distributed")
    fake_dist_mod.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_torch_mod.distributed = fake_dist_mod  # type: ignore[attr-defined]
    fake_torch_npu_mod = types.ModuleType("torch_npu")
    fake_torch_npu_mod.npu = fake_torch_mod.npu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist_mod)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu_mod)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    admitted_phy: list[Any] = []

    def spy_admit_context(**kw: Any) -> dict[str, Any]:
        admitted_phy.append(kw["allowed_phy_ids"])
        return {
            "torch": kw["torch"],
            "torch_npu": kw["torch_npu"],
            "device": {"ordinal": 0, "physical_id": 4, "allowed_phy_ids": list(kw["allowed_phy_ids"])},
            "protocol": timing.MeasurementProtocol(timing.TorchTimingRuntime(None, allow_cpu_smoke=True), warmups=0, trials=1, repeats=1),
            "allow_cpu_smoke": True,
        }

    monkeypatch.setattr(timing, "admit_context", spy_admit_context)
    monkeypatch.setattr(timing, "close_context", lambda _ctx: None)
    rc_rp = campaign_runner.main(
        [
            "--plan", str(plan_path),
            "--campaign-dir", str(tmp_path / "rc9_camp"),
            "--allow-cpu-smoke",
            "--devices", "4,5",
        ]
    )
    assert rc_rp == 0
    capsys.readouterr()
    assert admitted_phy == [(4, 5)]
    assert campaign_runner.main(
        [
            "--plan", str(plan_path),
            "--campaign-dir", str(tmp_path / "rc9_camp"),
            "--dry-run",
            "--devices", "4,5",
            "--allowed-phy-ids", "0,1",
        ]
    ) == 2
    assert "conflict" in capsys.readouterr().err


def test_rc3_r2_rank1_skips_early_out_writes_and_nongather_merge_is_not_writer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-3 (R2): RANK=1, WORLD_SIZE=2 must never emit --out on dry-run/unavailable or write ungathered manifests."""
    from unittest.mock import patch

    out_path = tmp_path / "shared_dry_run.json"
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with patch.object(campaign_runner, "_atomic_write_json") as writer:
        rc = campaign_runner.main_sku(["--limit", "1", "--dry-run", "--out", str(out_path)])
        assert rc == 0
        assert writer.call_count == 0
    assert not out_path.exists()
    assert capsys.readouterr().out == ""

    # torch_npu_unavailable on RANK=1, WORLD_SIZE=2 also suppresses --out write and returns exit 3.
    l0_plan = build_l0_plan(sku="DAV_2201", domains=[1], dtypes=["bf16"])
    sliced = l0_plan["cases"][:1]
    small_plan = seal_payload(
        {**l0_plan, "cases": sliced, "reverse_index": {c["case_id"]: [] for c in sliced}},
        "plan_sha256",
    )
    plan_path = tmp_path / "rc3_unavail_plan.json"
    plan_path.write_text(json.dumps(small_plan), encoding="utf-8")
    unavail_out = tmp_path / "shared_unavail.json"
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    rc_unavail = campaign_runner.main(
        [
            "--plan", str(plan_path),
            "--campaign-dir", str(tmp_path / "rc3_unavail_camp"),
            "--allow-cpu-smoke",
            "--out", str(unavail_out),
        ]
    )
    assert rc_unavail == 3
    assert not unavail_out.exists()
    assert capsys.readouterr().out == ""

    # _merge_world_case_records must never return is_writer=True for rank > 0 when gather is unavailable.
    assert campaign_runner._merge_world_case_records(
        {}, plan_case_count=0, rank=1, world_size=2, runtime=None
    )[-1] is False
    assert campaign_runner._merge_world_case_records(
        {}, plan_case_count=0, rank=0, world_size=1, runtime=None
    )[-1] is True


def test_rc9_r2_pr_ab_standalone_overrides_and_invalid_allowed_phy_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-9(a) R2: bench pr-ab injects standalone --devices/Gang flags and rejects invalid --allowed-phy-ids."""
    repo, base = _make_git_repo(tmp_path)
    env_dump = tmp_path / "pr_ab_standalone_env.jsonl"
    trial_script = tmp_path / "standalone_probe.py"
    trial_script.write_text(
        "import json, os\n"
        f"with open({str(env_dump)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({\n"
        "        'vis': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
        "        'phy': os.environ.get('MINDIE_ALLOWED_PHY_IDS'),\n"
        "        'bphy': os.environ.get('MINDIE_BENCH_ALLOWED_PHY_IDS'),\n"
        "        'tok': os.environ.get('MINDIE_FENCE_TOKEN'),\n"
        "        'addr': os.environ.get('MASTER_ADDR'),\n"
        "        'port': os.environ.get('MASTER_PORT'),\n"
        "        'nnodes': os.environ.get('NNODES'),\n"
        "        'nrank': os.environ.get('NODE_RANK'),\n"
        "    }) + chr(10))\n"
        "print(json.dumps({'duration_ms': 1.25, 'outputs_ok': True}))\n",
        encoding="utf-8",
    )
    trial_cmd = f'"{Path(sys.executable).as_posix()}" "{trial_script.as_posix()}"'
    overlay_root = tmp_path / "pr_ab_standalone_wt"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("MINDIE_FENCE_TOKEN", raising=False)
    rc = pr_overlay.main(
        [
            "--repo", str(repo),
            "--base", base,
            "--candidate", "HEAD",
            "--overlay-id", "standalone-ovl",
            "--overlay-root", str(overlay_root),
            "--trial-cmd", trial_cmd,
            "--trials", "1",
            "--remove",
            "--devices", "4,5",
            "--fence-token", "17",
            "--master-addr", "192.0.2.5",
            "--master-port", "30100",
            "--nnodes", "2",
            "--node-rank", "1",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "lease" not in payload
    assert not overlay_root.exists()
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    assert "MINDIE_FENCE_TOKEN" not in os.environ
    seen = [json.loads(line) for line in env_dump.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(seen) == 2
    for item in seen:
        assert item == {
            "vis": "4,5",
            "phy": "4,5",
            "bphy": "4,5",
            "tok": "17",
            "addr": "192.0.2.5",
            "port": "30100",
            "nnodes": "2",
            "nrank": "1",
        }

    # Invalid standalone --allowed-phy-ids must fail closed with exit 2 (even without --lease-*).
    assert pr_overlay.main(
        [
            "--repo", str(repo),
            "--base", base,
            "--candidate", "HEAD",
            "--overlay-id", "bad-phy",
            "--allowed-phy-ids", "not-a-device",
        ]
    ) == 2
    assert "invalid" in capsys.readouterr().err.lower()
    assert bench_main(["abi", "--allowed-phy-ids", "not-a-device"]) == 2
    capsys.readouterr()
    assert profiler_main(["fabric-probe", "--world-size", "2", "--allowed-phy-ids", "not-a-device"]) == 2
    capsys.readouterr()

