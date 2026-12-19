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
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.__main__ import main as profiler_main
from mindie_agent.profiler.bench import abi, campaign_runner, fabric_probe, observations
from mindie_agent.profiler.bench import main as bench_main
from mindie_agent.profiler.bench.campaign_store import seal_payload
from mindie_agent.profiler.bench.l0_presets import build_l0_plan
from mindie_agent.profiler.capture import lease_receipt
from mindie_agent.profiler.cli import capture as cli_capture
from mindie_agent.profiler.sources.errors import ProfilerUsageError
from tests.profiler.live_npu_bench_support import visible_live_phy_ids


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
        container="profile-primary",
        nodes=[
            {"node_rank": 1, "container": "profile-secondary"},
            {"node_rank": 0, "container": "profile-primary"},
        ],
    )
    receipt.update(overrides)
    return receipt


@pytest.mark.parametrize("fault", ["missing_node", "missing_nodes", "wrong_container"])
def test_capture_rejects_inconsistent_gang_topology(fault, capsys):
    receipt = _make_gang_receipt()
    if fault == "missing_node":
        receipt["nodes"].pop()
    elif fault == "missing_nodes":
        receipt.pop("nodes")
    else:
        receipt["container"] = "different-container"
    assert profiler_main(["capture", "--dry-run", "--lease-json", json.dumps(receipt), "--", "workload"]) == 2
    error = capsys.readouterr().err
    expected = "rank-0 container" if fault == "wrong_container" else "Gang nodes must match declared nnodes"
    assert expected in error


@pytest.mark.parametrize("nodes, error", [
    ([{"node_rank": False}, {"node_rank": 1}], "integer node_rank"),
    ([{"node_rank": 0}, {"node_rank": True}], "integer node_rank"),
    ([{"node_rank": 0}, {"node_rank": "1"}], "integer node_rank"),
    ([{"node_rank": 0}, 1], "integer node_rank"),
    ([{"node_rank": 0}, {"node_rank": 0}], "exactly once"),
    ([{"node_rank": 0}, {"node_rank": 99}], "exactly once"),
])
def test_lease_rejects_invalid_gang_node_ranks(nodes, error):
    with pytest.raises(lease_receipt.LeaseReceiptError, match=error):
        lease_receipt.parse_lease_receipt(_make_gang_receipt(nodes=nodes, container=None))


def test_lease_normalizes_rank_zero_container():
    receipt = _make_gang_receipt(container=" profile-primary ")
    receipt["nodes"][1]["container"] = "\tprofile-primary\n"
    assert lease_receipt.parse_lease_receipt(receipt)["container"] == "profile-primary"


def test_capture_dry_run_redacts_credential_values_in_stdout_and_file(tmp_path, capsys):
    workload = [
        sys.executable, "serve", "m", "--api-key", "audit-api-key", "--token=audit-token",
        "--password", "audit password", "--header", "Authorization: Bearer short",
        "Authorization:", "Bearer", "audit-split-header", "--literal", "two words", "",
        "--accessToken", "audit-access", "--authToken=audit-auth", "--refreshToken:audit-refresh",
        "--clientSecret", "audit-client", "--apiSecret=audit-secret", "--idToken", "audit-id",
        "sessionToken=audit-session", "--tokenizer", "vocab.json", "--max_tokens=32",
        '--headers={"accessToken":"audit-embedded secret"}',
    ]
    output = tmp_path / "plan.json"
    assert profiler_main(["capture", "--dry-run", "--", *workload]) == 0
    stdout_plan = json.loads(capsys.readouterr().out)
    assert profiler_main(["capture", "--dry-run", "--output", str(output), "--", *workload]) == 0
    output_plan = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == {"output": str(output)}
    expected = [
        sys.executable, "serve", "m", "--api-key", "[REDACTED:SECRET]", "--token=[REDACTED:SECRET]",
        "--password", "[REDACTED:SECRET]", "--header", "Authorization: [REDACTED:SECRET]",
        "Authorization:", "[REDACTED:SECRET]", "[REDACTED:SECRET]", "--literal", "two words", "",
        "--accessToken", "[REDACTED:SECRET]", "--authToken=[REDACTED:SECRET]", "--refreshToken:[REDACTED:SECRET]",
        "--clientSecret", "[REDACTED:SECRET]", "--apiSecret=[REDACTED:SECRET]", "--idToken", "[REDACTED:SECRET]",
        "sessionToken=[REDACTED:SECRET]", "--tokenizer", "vocab.json", "--max_tokens=32",
        '--headers={"accessToken":[REDACTED:SECRET]}',
    ]
    assert stdout_plan["command"] == output_plan["command"] == expected
    assert "audit-" not in json.dumps(stdout_plan)
    assert "audit-" not in output.read_text(encoding="utf-8")


def test_capture_dry_run_enforces_multi_worker_cv_ceiling(capsys):
    args = ["capture", "--dry-run", "--expected-workers", "2", "--max-cv-pct"]
    assert profiler_main([*args, "16", "--", sys.executable]) == 2
    assert "max_cv_pct must be <= 15.0 for multi-worker capture" in capsys.readouterr().err
    assert profiler_main([*args, "15", "--", sys.executable]) == 0
    assert json.loads(capsys.readouterr().out)["max_cv_pct"] == 15.0
    assert profiler_main(["capture", "--dry-run", "--max-cv-pct", "16", "--", sys.executable]) == 0
    assert json.loads(capsys.readouterr().out)["max_cv_pct"] == 16.0


def _write_executable(path: Path, source: str) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)
    return path


def _recording_python(tmp_path: Path, *keys: str) -> tuple[Path, Path]:
    receipt = tmp_path / "repro_child_env.json"
    executable = _write_executable(
        tmp_path / "bin" / "python3",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(receipt)!r}).write_text(json.dumps({{key: os.environ[key] for key in {keys!r}}}))\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n",
    )
    return executable, receipt


def _single_case_plan(tmp_path: Path, *, world_size: int = 1, sku: str = "DAV_2201") -> tuple[Path, dict[str, Any]]:
    plan = build_l0_plan(sku=sku, domains=[1], dtypes=["bf16"])
    cases = plan["cases"][:1]
    small_plan = seal_payload(
        {**plan, "world_size": world_size, "cases": cases, "reverse_index": {c["case_id"]: [] for c in cases}},
        "plan_sha256",
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(small_plan), encoding="utf-8")
    return path, small_plan


def _live_dies(*, min_count: int = 1) -> tuple[list[int], str]:
    dies = list(visible_live_phy_ids(min_count=min_count))
    return dies, ",".join(map(str, dies))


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
        nodes=[{"node_rank": rank} for rank in range(4)],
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
            "4",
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

    rc_bad_tok = fabric_probe.main(
        ["--world-size", "4", "--lease-json", json.dumps(receipt), "--fence-token", "7"]
    )
    assert rc_bad_tok == 2
    assert "conflict" in capsys.readouterr().err

    # Campaign dry-run delegation forwards lease cleanly.
    camp_dir = tmp_path / "fabric_camp"
    rc_camp = fabric_probe.main(
        [
            "--world-size",
            "4",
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


@pytest.mark.live_npu
def test_bench_abi_binds_live_lease_and_standalone_devices(tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch_npu")
    allowed, mask = _live_dies()
    lease_path = tmp_path / "bench_lease.json"
    receipt = _make_gang_receipt(allowed_phy_ids=allowed, ascend_rt_visible_devices=mask)
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MINDIE_LEASE_ID", "outer-lease")
    monkeypatch.setenv("MINDIE_FENCE_TOKEN", "5")

    abi_out = tmp_path / "abi.json"
    assert bench_main(["abi", "--lease-file", str(lease_path), "--out", str(abi_out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    payload = json.loads(abi_out.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["device"]["allowed_phy_ids"] == allowed
    assert payload["device"]["visible_devices"] == sorted(allowed)
    assert payload["device"]["physical_id"] == allowed[0]
    assert payload["device"]["ordinal"] == 0
    assert payload["device"]["verified"] is True
    assert payload["lease"]["lease_id"] == "lease-gang-002"
    assert payload["lease"]["fence_token"] == 99
    assert payload["lease"]["ascend_rt_visible_devices"] == mask
    assert abi.portable_violations(payload) == []
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == mask
    assert os.environ["MINDIE_LEASE_ID"] == "outer-lease"
    assert os.environ["MINDIE_FENCE_TOKEN"] == "5"

    standalone_out = tmp_path / "standalone.json"
    assert bench_main(["abi", "--devices", mask, "--out", str(standalone_out)]) == 0
    standalone = json.loads(standalone_out.read_text(encoding="utf-8"))
    assert standalone["status"] == "ok"
    assert standalone["device"]["allowed_phy_ids"] == allowed
    assert standalone["device"]["physical_id"] == allowed[0]
    assert standalone["device"]["verified"] is True

    # Campaign admission must consume the standalone allowlist even when a
    # launcher supplies a different visibility mask.
    visible_die = allowed[0]
    excluded_die = allowed[1] if len(allowed) >= 2 else (visible_die + 1)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(visible_die))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("NNODES", "1")
    monkeypatch.setenv("NODE_RANK", "0")
    plan_path, _ = _single_case_plan(tmp_path, sku="Ascend950DT_9582")
    rejected_out = tmp_path / "rejected.json"
    capsys.readouterr()
    assert profiler_main([
        "bench", "run-plan", "--plan", str(plan_path), "--campaign-dir", str(tmp_path / "reject-campaign"),
        "--allow-cpu-smoke", "--devices", str(excluded_die), "--out", str(rejected_out),
    ]) == 2
    error = capsys.readouterr().err
    assert "bench_physical_die_not_allowed" in error
    assert f"physical die {visible_die}, allowed [{excluded_die}]" in error
    assert not rejected_out.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="native capture requires Linux")
def test_capture_cli_lease_env_injection_and_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,3")
    cann_root = tmp_path / "cann"
    arch = cann_root / "aarch64-linux"
    arch.mkdir(parents=True)
    (arch / "ascend_toolkit_install.info").write_text("version=9.2.1\narch=aarch64\n", encoding="utf-8")
    monkeypatch.setenv("MINDIE_CANN_ROOT", str(cann_root))
    receipt = _make_gang_receipt(
        allowed_phy_ids=[2, 3], ascend_rt_visible_devices="2,3", state="active",
        owner="operator", resources_released=False,
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    lease_path = tmp_path / "capture_lease.json"
    lease_path.write_text(json.dumps(receipt), encoding="utf-8")
    smi_info = """| NPU Name | Health | Power(W) Temp(C) |
| Chip Phy-ID | Bus-Id | AICore(%) HBM-Usage(MB) |
+===+===+===+
| 0 950DT_9582 | OK | 82.5 40 |
| 0 2 | 0000:C1:00.0 | 0 50/98304 |
| 1 950DT_9582 | OK | 82.5 40 |
| 0 3 | 0000:C2:00.0 | 0 50/98304 |
| No running processes found in NPU 0..1 |
"""
    smi = _write_executable(
        tmp_path / "bin" / "npu-smi",
        f"#!{sys.executable}\nimport sys\n"
        f"if sys.argv[1:] != ['info']:\n    raise SystemExit(2)\nprint({smi_info!r})\n",
    )
    _write_executable(
        smi.parent / "msprof",
        f"#!{sys.executable}\n"
        "import os, shlex, sys\n"
        "options = dict(arg.split('=', 1) for arg in sys.argv[1:])\n"
        "if options.get('--export') != 'on':\n"
        "    argv = shlex.split(options['--application'])\n"
        "    os.execv(argv[0], argv)\n",
    )
    monkeypatch.setenv("PATH", str(smi.parent))
    keys = (
        "ASCEND_RT_VISIBLE_DEVICES", "MINDIE_LEASE_ID", "MINDIE_FENCE_TOKEN",
        "MINDIE_COORDINATION_EPOCH", "MINDIE_ALLOWED_PHY_IDS", "MINDIE_BENCH_ALLOWED_PHY_IDS",
        "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "NNODES", "NODE_RANK",
    )
    env_dump = tmp_path / "capture_child_env.json"
    child_script = tmp_path / "child_env_probe.py"
    child_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(env_dump)!r}).write_text(json.dumps({{key: os.environ[key] for key in {keys!r}}}))\n",
        encoding="utf-8",
    )
    cap_out = tmp_path / "capture_report.json"
    args = [
        "--output-dir", str(tmp_path / "cap_run"), "--shm-dir", str(tmp_path / "cap_shm"),
        "--output", str(cap_out), "--warmup-timeout-s", "2", "--capture-timeout-s", "1",
        "--cleanup-grace-s", "0.2",
    ]
    command = ["--", sys.executable, str(child_script)]
    assert cli_capture.main([*args, "--lease-file", str(lease_path), *command]) == 1
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["lease"]["lease_id"] == "lease-gang-002"
    assert cli_summary["lease"]["fence_token"] == 99
    saved_report = json.loads(cap_out.read_text(encoding="utf-8"))
    assert saved_report["lease"]["lease_id"] == "lease-gang-002"
    assert saved_report["lease"]["allowed_phy_ids"] == [2, 3]
    assert saved_report["backend"] == "msprof"
    assert saved_report["failure_class"] == "no_steps_detected"
    assert saved_report["process_exit_code"] == 0
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {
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

    env_dump.unlink()
    cap_out.unlink()
    for bad_argv in (
        ["--lease-file", str(lease_path), "--allowed-phy-ids", "0,1"],
        ["--lease-file", str(lease_path), "--devices", "6,7"],
        ["--lease-file", str(lease_path), "--fence-token", "7"],
        ["--lease-file", str(lease_path), "--nnodes", "4"],
        ["--lease-file", str(lease_path), "--lease-json", json.dumps(receipt)],
        ["--lease-json", "{malformed"],
    ):
        assert profiler_main(["capture", *args, *bad_argv, *command]) == 2
        assert capsys.readouterr().err.strip()
        assert not env_dump.exists()
        assert not cap_out.exists()


@pytest.mark.live_npu
@pytest.mark.skipif(sys.platform != "linux", reason="native capture requires Linux")
def test_capture_prepare_session_injects_live_lease(tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch_npu")
    if shutil.which("npu-smi") is None:
        pytest.skip("npu-smi is required for capture die admission")
    allowed, mask = _live_dies()
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", mask)
    receipt = _make_gang_receipt(
        allowed_phy_ids=allowed, ascend_rt_visible_devices=mask,
        state="active", owner="operator", resources_released=False,
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    assert cli_capture.main([
        "--prepare-session", "lease_prep_sess", "--output-dir", str(tmp_path / "prep_out"),
        "--shm-dir", str(tmp_path / "cap_shm"), "--cache-root", str(tmp_path / "cache"),
        "--lease-json", json.dumps(receipt),
    ]) == 0
    prep_payload = json.loads(capsys.readouterr().out)
    assert prep_payload["status"] == "standby_ready"
    assert prep_payload["lease"]["lease_id"] == "lease-gang-002"
    assert prep_payload["inject_env"]["ASCEND_RT_VISIBLE_DEVICES"] == mask
    assert prep_payload["inject_env"]["MINDIE_LEASE_ID"] == "lease-gang-002"
    assert prep_payload["inject_env"]["MINDIE_FENCE_TOKEN"] == "99"
    assert prep_payload["inject_env"]["MASTER_ADDR"] == "192.0.2.10"
    assert prep_payload["inject_env"]["NNODES"] == "2"
    assert Path(prep_payload["shim_so"]).is_file()
    assert Path(prep_payload["shm_path"]).is_file()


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
    from mindie_agent.profiler.bench.campaign_store import verify_seal
    from mindie_agent.profiler.bench.env_fingerprint import probe_env_fingerprint

    receipt = _make_receipt(lease_id="lease-gang-002")
    lease = lease_receipt.lease_receipt_metadata(lease_receipt.parse_lease_receipt(receipt))
    plan_path, plan = _single_case_plan(tmp_path)
    case = plan["cases"][0]
    heldout = seal_payload(
        {**plan, "cases": [{**case, "split": "heldout"}]}, "plan_sha256",
    )
    training = tmp_path / "training.json"
    training.write_text(json.dumps({"canonical_key_digests": [case["canonical_key_digest"]]}), encoding="utf-8")
    plan_path.write_text(json.dumps(heldout), encoding="utf-8")
    env_fingerprint = probe_env_fingerprint(sku=plan["sku"], allow_npu_smi=False)
    camp_dir = tmp_path / "rc3_camp"
    out_manifest = campaign_runner.execute_campaign(
        campaign_runner.load_campaign_plan(plan_path),
        campaign_dir=camp_dir,
        env_fingerprint=env_fingerprint,
        lease_metadata=lease,
        training_manifest=training,
    )
    assert out_manifest["blocked_cases"][0]["status"] == "blocked"
    assert out_manifest["blocked_cases"][0]["reason"].startswith("heldout_training_overlap")
    disk_manifests = list(camp_dir.rglob("campaign_manifest.json"))
    assert len(disk_manifests) == 1
    disk_manifest = json.loads(disk_manifests[0].read_text(encoding="utf-8"))
    assert out_manifest["lease"]["lease_id"] == "lease-gang-002"
    assert disk_manifest["lease"]["lease_id"] == "lease-gang-002"
    assert verify_seal(out_manifest, "campaign_sha256") is True
    assert verify_seal(disk_manifest, "campaign_sha256") is True
    assert out_manifest["campaign_sha256"] == disk_manifest["campaign_sha256"]
    assert abi.portable_violations(out_manifest) == []
    assert disk_manifest == out_manifest

    # Exercise the real campaign path without a distributed gather backend.
    world_plan = seal_payload({**heldout, "world_size": 2}, "plan_sha256")
    worker_dir = tmp_path / "worker"
    with pytest.raises(ProfilerUsageError, match="bench_multirank_gather_unavailable"):
        campaign_runner.execute_campaign(
            world_plan, campaign_dir=worker_dir, env_fingerprint=env_fingerprint,
            rank=1, world_size=2, lease_metadata=lease, training_manifest=training,
        )
    assert list(worker_dir.rglob("campaign_manifest.json")) == []
    assert json.loads(disk_manifests[0].read_text(encoding="utf-8")) == disk_manifest

    # The public CLI route writes rank 0's requested preview and suppresses rank 1's.
    plan_path.write_text(json.dumps(world_plan), encoding="utf-8")
    monkeypatch.setenv("WORLD_SIZE", "2")
    args = [
        "--plan", str(plan_path), "--campaign-dir", str(camp_dir),
        "--dry-run", "--lease-json", json.dumps(receipt),
    ]
    rank0_out = tmp_path / "rank0.json"
    monkeypatch.setenv("RANK", "0")
    assert campaign_runner.main([*args, "--out", str(rank0_out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"
    rank0_preview = json.loads(rank0_out.read_text(encoding="utf-8"))
    assert rank0_preview["rank"] == 0
    assert rank0_preview["lease"] == lease
    rank1_out = tmp_path / "rank1.json"
    monkeypatch.setenv("RANK", "1")
    assert campaign_runner.main([*args, "--out", str(rank1_out)]) == 0
    assert not rank1_out.exists()
    rank1_preview = json.loads(capsys.readouterr().out)
    assert rank1_preview["rank"] == 1
    assert rank1_preview["lease"] == lease


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
def test_campaign_live_seal_and_rank0_only_output(request, tmp_path, monkeypatch):
    from tests.conftest import record_live_npu_case_evidence

    pytest.importorskip("torch_npu")
    from mindie_agent.profiler.bench.campaign_store import verify_seal

    allowed, _ = _live_dies(min_count=2)
    allowed = allowed[:2]
    mask = ",".join(map(str, allowed))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", mask)
    plan_path, _ = _single_case_plan(tmp_path, world_size=2, sku="Ascend950DT_9582")
    camp_dir = tmp_path / "campaign"
    entry = tmp_path / "run_plan.py"
    lease = _make_receipt(allowed_phy_ids=allowed, ascend_rt_visible_devices=mask)
    entry.write_text(
        f"""
import contextlib
import io
import os
from pathlib import Path
from mindie_agent.profiler.bench import campaign_runner

rank = int(os.environ["RANK"])
directory = Path({str(tmp_path)!r})
out = directory / f"rank{{rank}}.json"
stdout = io.StringIO()
with contextlib.redirect_stdout(stdout):
    rc = campaign_runner.main([
        "--plan", {str(plan_path)!r}, "--campaign-dir", {str(camp_dir)!r},
        "--allow-cpu-smoke", "--lease-json", {json.dumps(lease)!r}, "--out", str(out),
    ])
(directory / f"rank{{rank}}.stdout").write_text(stdout.getvalue(), encoding="utf-8")
raise SystemExit(rc)
""",
        encoding="utf-8",
    )
    repo = Path(campaign_runner.__file__).resolve().parents[3]
    torchrun_tmp = tmp_path / "torchrun_tmp"
    torchrun_tmp.mkdir(parents=True, exist_ok=True)
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", str(entry)),
        env_overrides=(
            ("PYTHONPATH", os.pathsep.join(filter(None, (str(repo), os.environ.get("PYTHONPATH"))))),
            ("TMPDIR", str(torchrun_tmp)),
            ("TEMP", str(torchrun_tmp)),
            ("TMP", str(torchrun_tmp)),
        ),
        deadline=Deadline.from_timeout(80),
        max_capture_bytes=256 * 1024,
    ))
    assert result.exit_code == 0, result.stderr.decode()
    assert (tmp_path / "rank0.stdout").read_text(encoding="utf-8").strip()
    assert (tmp_path / "rank1.stdout").read_text(encoding="utf-8") == ""
    assert not (tmp_path / "rank1.json").exists()
    rank0 = json.loads((tmp_path / "rank0.json").read_text(encoding="utf-8"))
    manifests = list(camp_dir.rglob("campaign_manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert verify_seal(rank0, "campaign_sha256")
    assert verify_seal(manifest, "campaign_sha256")
    assert rank0 == manifest
    assert rank0["lease"] == lease_receipt.lease_receipt_metadata(lease_receipt.parse_lease_receipt(lease))
    assert abi.portable_violations(rank0) == []
    record_live_npu_case_evidence(
        request,
        execution_mode="eager",
        backend="hccl",
        cli_invoked=False,
    )


# ---------------------------------------------------------------------------
# 5. RC-9: Standalone --devices normalization across T3 CLIs + fail-closed exit 2
# ---------------------------------------------------------------------------


def test_rc3_r2_rank1_skips_early_out_writes_and_nongather_merge_is_not_writer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC-3 (R2): RANK=1, WORLD_SIZE=2 must never emit --out on dry-run/unavailable or write ungathered manifests."""
    out_path = tmp_path / "shared_dry_run.json"
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    rc = campaign_runner.main_sku(["--limit", "1", "--dry-run", "--out", str(out_path)])
    assert rc == 0
    assert not out_path.exists()
    assert list(tmp_path.glob(f".{out_path.name}.tmp.*")) == []
    assert json.loads(capsys.readouterr().out)["rank"] == 1

    # A fresh isolated interpreter has no site-packages or NPU runtime.
    plan_path, _ = _single_case_plan(tmp_path, world_size=2)
    unavail_out = tmp_path / "shared_unavail.json"
    campaign_dir = tmp_path / "rc3_unavail_camp"
    repo = Path(campaign_runner.__file__).resolve().parents[3]
    child = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-S", "-c", f"""
import sys
sys.path.insert(0, {str(repo)!r})
from mindie_agent.profiler.bench import campaign_runner
raise SystemExit(campaign_runner.main(sys.argv[1:]))
""", "--plan", str(plan_path), "--campaign-dir", str(campaign_dir),
              "--allow-cpu-smoke", "--out", str(unavail_out)),
        deadline=Deadline.from_timeout(10),
    ))
    assert child.exit_code == 3, child.stderr.decode()
    assert not unavail_out.exists()
    assert child.stdout == b""

    # _merge_world_case_records must never return is_writer=True for rank > 0 when gather is unavailable.
    assert campaign_runner._merge_world_case_records(
        {}, plan_case_count=0, rank=1, world_size=2, runtime=None
    )[-1] is False
    assert campaign_runner._merge_world_case_records(
        {}, plan_case_count=0, rank=0, world_size=1, runtime=None
    )[-1] is True


def test_parse_lease_receipt_unwraps_cli_json_and_mindie_result_envelopes(tmp_path: Path) -> None:
    """`lease acquire --json > lease.json` envelopes must load directly in `profiler --lease-file`."""
    raw = _make_receipt()
    cli_env = {"ok": True, "command": "lease acquire", "receipt": raw}
    parsed_cli = lease_receipt.parse_lease_receipt(cli_env)
    assert parsed_cli["lease_id"] == raw["lease_id"]
    assert parsed_cli["allowed_phy_ids"] == [2, 3]

    lease_file = tmp_path / "lease_acquire_cli.json"
    lease_file.write_text(json.dumps(cli_env), encoding="utf-8")
    loaded = lease_receipt.load_lease_file(lease_file)
    assert loaded["lease_id"] == raw["lease_id"]

    result_env = {
        "schema": "mindie.result/1",
        "outcome": "succeeded",
        "is_error": False,
        "payload": cli_env,
    }
    assert lease_receipt.parse_lease_receipt(result_env)["lease_id"] == raw["lease_id"]

    with pytest.raises(lease_receipt.LeaseReceiptError, match="lease acquire failed"):
        lease_receipt.parse_lease_receipt({"ok": False, "error_code": "NO_FREE_NPU", "receipt": raw})
    with pytest.raises(lease_receipt.LeaseReceiptError, match="wrapped lease command failed"):
        lease_receipt.parse_lease_receipt(
            {"schema": "mindie.result/1", "outcome": "failed", "is_error": True, "payload": cli_env}
        )


