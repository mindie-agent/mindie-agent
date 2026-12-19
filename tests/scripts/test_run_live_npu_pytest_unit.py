# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline unit tests for the first-party `scripts/ci/run_live_npu_pytest.py` runner."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.remote import ContainerMode

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "scripts" / "ci" / "run_live_npu_pytest.py"

_FOUR_DIE_A5_SMI_INFO = (
    "| npu-smi 26.2.0 Version: 26.2.0 |\n"
    "| NPU Name      | Health    | Power(W) Temp(C) |\n"
    "| Bus-Id        | AICore(%) | HBM-Usage(MB)    |\n"
    "+===============+===========+=================+\n"
    "| 0 Ascend950DT | OK        | 390.0 48        |\n"
    "| 0000:C1:00.0  | 0         | 4860 / 98304    |\n"
    "+===============+===========+=================+\n"
    "| 1 Ascend950DT | OK        | 391.0 49        |\n"
    "| 0000:C2:00.0  | 0         | 4862 / 98304    |\n"
    "+===============+===========+=================+\n"
    "| 2 Ascend950DT | OK        | 392.0 49        |\n"
    "| 0000:C3:00.0  | 0         | 4862 / 98304    |\n"
    "+===============+===========+=================+\n"
    "| 3 Ascend950DT | OK        | 393.0 50        |\n"
    "| 0000:C4:00.0  | 0         | 4862 / 98304    |\n"
    "+===============+===========+=================+\n"
    "| NPU PID | Process name | Process memory(MB) |\n"
    "+=========+==============+====================+\n"
    "| No running processes found in NPU 0 |\n"
    "| No running processes found in NPU 1 |\n"
    "| No running processes found in NPU 2 |\n"
    "| No running processes found in NPU 3 |\n"
)

# Machine has UB between (0, 1), but ONLY HCCS between (2, 3)!
_MIXED_UB_AND_HCCS_TOPO = (
    "        NPU0  NPU1  NPU2  NPU3\n"
    "NPU0    X     UB    HCCS  HCCS\n"
    "NPU1    UB    X     HCCS  HCCS\n"
    "NPU2    HCCS  HCCS  X     HCCS\n"
    "NPU3    HCCS  HCCS  HCCS  X\n"
)


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_live_npu_pytest_mod", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_npu_runner_exports_mindie_live_npu_and_stages_inside_container() -> None:
    runner = _load_runner()
    default_pytest_args = [
        "tests/workflows/test_calibrate_stack_live_npu.py",
        "tests/profiler",
        "tests/sim/test_stage_e_foundation_live_npu.py",
        "tests/sim/runtime/test_math_constraints_live_npu.py",
        "tests/scripts/test_stage_e_closure_clis_live_npu.py",
        "-ra",
    ]

    docker_cmd = runner._build_remote_execution_command(
        dies_csv="12",
        remote_tar="/tmp/run123.tar.gz",
        remote_dir="/tmp/run123",
        timeout_s=180.0,
        marker="live_npu",
        pytest_args=default_pytest_args,
        container_mode=ContainerMode.NONE,
        container="mindie-off-nightly-a3",
    )
    assert "MINDIE_LIVE_NPU=1" in docker_cmd
    assert "-e MINDIE_LIVE_NPU=1" in docker_cmd
    assert "ASCEND_RT_VISIBLE_DEVICES=12" in docker_cmd
    assert "docker exec -i mindie-off-nightly-a3" in docker_cmd
    assert "tar -xzf - -C /tmp/run123" in docker_cmd
    assert " ".join(default_pytest_args) in docker_cmd

    direct_cmd = runner._build_remote_execution_command(
        dies_csv="12,13",
        remote_tar="/tmp/run456.tar.gz",
        remote_dir="/tmp/run456",
        timeout_s=120.0,
        marker="live_npu",
        pytest_args=["tests/profiler/test_bench_device_abi.py"],
        container_mode=ContainerMode.DOCKER_EXEC,
        container="bound-container",
    )
    assert "MINDIE_LIVE_NPU=1" in direct_cmd
    assert "ASCEND_RT_VISIBLE_DEVICES=12,13" in direct_cmd
    assert "tar -xzf /tmp/run456.tar.gz -C /tmp/run456" in direct_cmd

    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    defaults = [
        node.value for node in ast.walk(ast.parse(runner_src))
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List)
        and any(isinstance(target, ast.Name) and target.id == "pytest_args" for target in node.targets)
    ]
    assert [ast.literal_eval(value) for value in defaults] == [default_pytest_args]
    assert "2>/dev/null || true" not in runner_src


def test_r29_observe_allocated_dies_inspects_exact_pair_never_echoes_expected_topology() -> None:
    """R29: non-UB allocated pair (2, 3) on a machine with UB elsewhere observes 2die_hccs and rejects 2die_ub."""
    runner = _load_runner()

    sku_ub, topo_ub, recs_ub = runner.observe_allocated_dies_from_smi(
        _FOUR_DIE_A5_SMI_INFO,
        _MIXED_UB_AND_HCCS_TOPO,
        (0, 1),
        phase="pre",
        check_health=True,
    )
    assert sku_ub == "Ascend950DT_9582"
    assert topo_ub == "2die_ub"
    assert [r["phy_id"] for r in recs_ub] == [0, 1]
    assert runner.validate_observed_topology(topo_ub, "2die_ub", dies=(0, 1), host_alias="a5") == "2die_ub"

    # Allocated pair (2, 3) has HCCS even though (0, 1) on the same machine has UB!
    sku_hccs, topo_hccs, recs_hccs = runner.observe_allocated_dies_from_smi(
        _FOUR_DIE_A5_SMI_INFO,
        _MIXED_UB_AND_HCCS_TOPO,
        (2, 3),
        phase="pre",
        check_health=True,
    )
    assert sku_hccs == "Ascend950DT_9582"
    assert topo_hccs == "2die_hccs"
    assert [r["phy_id"] for r in recs_hccs] == [2, 3]
    assert runner.validate_observed_topology(topo_hccs, "", dies=(2, 3), host_alias="a5") == "2die_hccs"
    with pytest.raises(RuntimeError, match="Target topology mismatch"):
        runner.validate_observed_topology(topo_hccs, "2die_ub", dies=(2, 3), host_alias="a5")

    # Single die observes 1die without needing topo table.
    sku_1, topo_1, _ = runner.observe_allocated_dies_from_smi(
        _FOUR_DIE_A5_SMI_INFO,
        "",
        (3,),
        phase="pre",
    )
    assert (sku_1, topo_1) == ("Ascend950DT_9582", "1die")

    # Heterogeneous SKU across allocated dies fails closed (card 0 A3 phy=0 vs card 1 A5 phy=1).
    hetero_smi = _FOUR_DIE_A5_SMI_INFO.replace("| 0 Ascend950DT | OK", "| 0 Ascend910_9362 | OK")
    with pytest.raises(RuntimeError, match="Heterogeneous canonical SKUs"):
        runner.observe_allocated_dies_from_smi(hetero_smi, _MIXED_UB_AND_HCCS_TOPO, (0, 1), phase="pre")

    # Missing physical die fails closed.
    with pytest.raises(RuntimeError, match="not present in npu-smi info"):
        runner.observe_allocated_dies_from_smi(_FOUR_DIE_A5_SMI_INFO, _MIXED_UB_AND_HCCS_TOPO, (0, 7), phase="pre")

    # Busy allocated die fails closed while busy unrelated die does not false-trigger.
    busy_die2_smi = _FOUR_DIE_A5_SMI_INFO.replace(
        "| No running processes found in NPU 2 |",
        "| 2 4242 | python3 | 512 |",
    )
    assert runner.observe_allocated_dies_from_smi(busy_die2_smi, _MIXED_UB_AND_HCCS_TOPO, (0, 1), phase="pre")[1] == "2die_ub"
    with pytest.raises(RuntimeError, match="not idle"):
        runner.observe_allocated_dies_from_smi(busy_die2_smi, _MIXED_UB_AND_HCCS_TOPO, (2, 3), phase="pre")

    # Unhealthy die fails when check_health=True (fault-isolated runs).
    unhealthy_smi = _FOUR_DIE_A5_SMI_INFO.replace("| 0 Ascend950DT | OK", "| 0 Ascend950DT | Warning")
    with pytest.raises(RuntimeError, match="health gate"):
        runner.observe_allocated_dies_from_smi(unhealthy_smi, "", (0,), phase="post", check_health=True)

    # Asymmetric topology cell fails closed.
    asym_topo = _MIXED_UB_AND_HCCS_TOPO.replace("NPU1    UB    X", "NPU1    HCCS  X")
    with pytest.raises(RuntimeError, match="Asymmetric npu-smi topo"):
        runner.observe_allocated_dies_from_smi(_FOUR_DIE_A5_SMI_INFO, asym_topo, (0, 1), phase="pre")


def test_r29_conftest_local_observation_overrides_forged_env_hints() -> None:
    """R29: conftest local npu-smi observation can never be overridden by forged env SKU/topology."""
    from tests.conftest import observe_local_live_npu_identity

    sku, topo, source = observe_local_live_npu_identity(
        ["2", "3"],
        smi_info_text=_FOUR_DIE_A5_SMI_INFO,
        smi_topo_text=_MIXED_UB_AND_HCCS_TOPO,
        env_sku="Ascend910_9362",
        env_topo="2die_ub",
        live_flag=True,
    )
    assert (sku, topo, source) == ("Ascend950DT_9582", "2die_hccs", "local_npu_smi")

    # R2-18: absent npu-smi observation NEVER trusts unanchored runner_env SKU/topology fallback!
    sku_off, topo_off, src_off = observe_local_live_npu_identity(
        ["0"],
        smi_info_text=None,
        smi_topo_text=None,
        env_sku="Ascend950DT_9582",
        env_topo="2die_ub",
        live_flag=True,
    )
    assert sku_off == ""
    assert topo_off == "unknown"
    assert src_off == "unverified_runner_env"


def test_r30_and_r2_14_full_coordinator_grant_runner_enforcement_and_conftest_guard(tmp_path: Path) -> None:
    """R30 & R2-14: runner exports full validated coordinator grant JSON on ALL live runs and refuses bare lease IDs."""
    runner = _load_runner()
    future_exp = "2099-01-01T00:00:00Z"

    norm_grant = runner.build_coordinator_lease_grant(
        lease_id="lease-norm-1",
        coordination_epoch="ep-norm",
        fence_token=9,
        devices=(0,),
        expires_at=future_exp,
        mode="exclusive",
        fault_isolated=False,
        host_alias="a5-host",
    )

    # Without --fault-isolated, command exports full MINDIE_ACTIVE_LEASE_JSON + MINDIE_TARGET_HOST
    # and explicitly unsets fault-isolation env vars.
    normal_cmd = runner._build_remote_execution_command(
        dies_csv="0",
        remote_tar="/tmp/r.tar.gz",
        remote_dir="/tmp/r",
        timeout_s=60.0,
        marker="live_npu",
        pytest_args=["tests/kernel/test_s08a_hw_tools_live_npu.py"],
        container_mode=ContainerMode.NONE,
        container="msim-s5c-a5",
        lease_grant=norm_grant,
        fault_isolated=False,
    )
    assert "unset MINDIE_LIVE_NPU_FAULT_ISOLATED" in normal_cmd
    assert "MINDIE_FAULT_ISOLATION_LEASE_JSON" in normal_cmd and "unset" in normal_cmd
    assert "MINDIE_LIVE_NPU_FAULT_ISOLATED=1" not in normal_cmd
    assert "-e MINDIE_LEASE_ID=lease-norm-1" in normal_cmd
    assert "-e MINDIE_FENCE_TOKEN=9" in normal_cmd
    assert "-e MINDIE_COORDINATION_EPOCH=ep-norm" in normal_cmd
    assert "-e MINDIE_ACTIVE_LEASE_JSON=" in normal_cmd
    assert "-e MINDIE_TARGET_HOST=a5-host" in normal_cmd
    assert "HCCL_USE_NET_LAYER=0" not in normal_cmd

    ub_cmd = runner._build_remote_execution_command(
        dies_csv="0,1",
        remote_tar="/tmp/r.tar.gz",
        remote_dir="/tmp/r",
        timeout_s=60.0,
        marker="live_npu",
        pytest_args=["tests/kernel/test_comm_fusion_live_npu.py"],
        container_mode=ContainerMode.NONE,
        container="freyfwt-nightly-a5-20261208",
        observed_topology="2die_ub",
        fault_isolated=False,
    )
    assert "-e HCCL_USE_NET_LAYER=0" in ub_cmd

    # R2-14: fault_isolated=True without full validated lease_grant (even if bare fault_lease_id is given!) fails closed.
    with pytest.raises(ValueError, match="lease_grant"):
        runner._build_remote_execution_command(
            dies_csv="0",
            remote_tar="/tmp/r.tar.gz",
            remote_dir="/tmp/r",
            timeout_s=60.0,
            marker="live_npu",
            pytest_args=["tests/kernel/test_s08a_hw_tools_live_npu.py"],
            container_mode=ContainerMode.NONE,
            container="msim-s5c-a5",
            fault_isolated=True,
            fault_lease_id="bare-lease-rejected",
            fault_coordination_epoch="ep-7",
        )

    fi_grant = runner.build_coordinator_lease_grant(
        lease_id="lease-fi-1",
        coordination_epoch="ep-7",
        fence_token=13,
        devices=(0,),
        expires_at=future_exp,
        mode="exclusive",
        fault_isolated=True,
        host_alias="a5-host",
    )
    fi_cmd = runner._build_remote_execution_command(
        dies_csv="0",
        remote_tar="/tmp/r.tar.gz",
        remote_dir="/tmp/r",
        timeout_s=60.0,
        marker="live_npu",
        pytest_args=["tests/kernel/test_s08a_hw_tools_live_npu.py"],
        container_mode=ContainerMode.NONE,
        container="msim-s5c-a5",
        lease_grant=fi_grant,
        fault_isolated=True,
    )
    assert "-e MINDIE_LIVE_NPU_FAULT_ISOLATED=1" in fi_cmd
    assert "-e MINDIE_LIVE_FAULT_LEASE_ID=lease-fi-1" in fi_cmd
    assert "-e MINDIE_LIVE_FAULT_COORD_EPOCH=ep-7" in fi_cmd
    assert "-e MINDIE_FAULT_ISOLATION_LEASE_JSON=" in fi_cmd
    assert "-e MINDIE_ACTIVE_LEASE_JSON=" in fi_cmd

    # Outer lease verification rejects shared mode, expired expires_at, and missing/zero fence_token.
    shared_status = {
        "coordination_epoch": "ep-7",
        "leases": [
            {
                "lease_id": "lease-shared",
                "state": "active",
                "mode": "shared",
                "coordination_epoch": "ep-7",
                "fence_token": 4,
                "expires_at": future_exp,
                "allowed_phy_ids": [0],
            }
        ],
    }
    with pytest.raises(RuntimeError, match="mode='exclusive'"):
        runner.verify_outer_lease_ownership(
            shared_status,
            lease_id="lease-shared",
            expected_epoch="ep-7",
            requested_devices=(0,),
            require_fault_isolated=True,
        )

    expired_status = {
        "coordination_epoch": "ep-7",
        "leases": [
            {
                "lease_id": "lease-exp",
                "state": "active",
                "mode": "exclusive",
                "coordination_epoch": "ep-7",
                "fence_token": 5,
                "expires_at": "2020-01-01T00:00:00Z",
                "allowed_phy_ids": [0],
            }
        ],
    }
    with pytest.raises(RuntimeError, match="expired"):
        runner.verify_outer_lease_ownership(
            expired_status,
            lease_id="lease-exp",
            expected_epoch="ep-7",
            requested_devices=(0,),
            require_fault_isolated=False,
        )

    no_fence_status = {
        "coordination_epoch": "ep-7",
        "leases": [
            {
                "lease_id": "lease-nofence",
                "state": "active",
                "mode": "exclusive",
                "coordination_epoch": "ep-7",
                "fence_token": 0,
                "expires_at": future_exp,
                "allowed_phy_ids": [0],
            }
        ],
    }
    with pytest.raises(RuntimeError, match="fence_token"):
        runner.verify_outer_lease_ownership(
            no_fence_status,
            lease_id="lease-nofence",
            expected_epoch="ep-7",
            requested_devices=(0,),
            require_fault_isolated=False,
        )

    exclusive_status = {
        "coordination_epoch": "ep-7",
        "leases": [
            {
                "lease_id": "lease-excl",
                "state": "active",
                "mode": "exclusive",
                "coordination_epoch": "ep-7",
                "fence_token": 19,
                "expires_at": future_exp,
                "allowed_phy_ids": [0],
            }
        ],
    }
    verified = runner.verify_outer_lease_ownership(
        exclusive_status,
        lease_id="lease-excl",
        expected_epoch="ep-7",
        requested_devices=(0,),
        require_fault_isolated=True,
        host_alias="a5-host",
    )
    assert verified["verified"] is True
    assert verified["fault_isolated"] is True
    assert verified["fence_token"] == 19
    assert verified["grant"]["lease_id"] == "lease-excl"
    assert verified["grant"]["fault_isolated"] is True
    assert verified["grant"]["mode"] == "exclusive"

    # Real pytest subprocess proves conftest enforces full coordinator grant JSON and records grant in EVERY report.
    sample = tmp_path / "test_fault_iso_probe.py"
    atomic_write_text(
        sample,
        "import pytest\n\n"
        "@pytest.mark.fault_isolated\n"
        "def test_fault_iso_sample(fault_isolated_npu_lease):\n"
        "    assert fault_isolated_npu_lease['fault_isolated'] is True\n"
        "    assert fault_isolated_npu_lease['lease_id'] == 'lease-fi-9'\n"
        "    assert fault_isolated_npu_lease['fence_token'] == 21\n",
    )
    normal_sample = tmp_path / "test_normal_grant_probe.py"
    atomic_write_text(
        normal_sample,
        "def test_normal_batch_sample():\n"
        "    assert True\n",
    )

    def _run_probe(extra_env: dict[str, str], report_name: str, target_file: Path = sample) -> dict:
        report_path = tmp_path / report_name
        unset_keys = tuple(
            k
            for k in (
                "MINDIE_LIVE_NPU_FAULT_ISOLATED",
                "MINDIE_LIVE_FAULT_LEASE_ID",
                "MINDIE_LIVE_FAULT_COORD_EPOCH",
                "MINDIE_FAULT_ISOLATION_LEASE_JSON",
                "MINDIE_ACTIVE_LEASE_JSON",
                "MINDIE_LEASE_ID",
                "MINDIE_FENCE_TOKEN",
                "MINDIE_COORDINATION_EPOCH",
            )
            if k not in extra_env
        )
        proc = run_owned(
            ProcessSpec(
                argv=(
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-c",
                    str(REPO_ROOT / "pyproject.toml"),
                    "-o",
                    "addopts=-ra --strict-markers",
                    "--basetemp",
                    str(tmp_path / f"bt_{report_name}"),
                    "-p",
                    "tests.conftest",
                    "--live-npu-report",
                    str(report_path),
                    str(target_file),
                ),
                cwd=REPO_ROOT,
                env_overrides=tuple(extra_env.items()),
                env_unset=unset_keys,
                deadline=Deadline.from_timeout(20),
            )
        )
        assert report_path.is_file(), proc.stdout.decode("utf-8", errors="replace") + proc.stderr.decode("utf-8", errors="replace")
        return json.loads(report_path.read_text(encoding="utf-8"))

    # Without fault-isolation grant -> skipped with FAULT_ISOLATION_LEASE_REQUIRED
    rep_no_lease = _run_probe({}, "rep_no_lease.json")
    assert rep_no_lease["environment"]["fault_isolated"] is False
    c_no = next(iter(rep_no_lease["cases"].values()))
    assert c_no["skipped"] is True
    assert "FAULT_ISOLATION_LEASE_REQUIRED:" in c_no["skip_reason"]
    assert c_no["fault_isolation_unverified"] is True
    assert c_no["passed_strict"] is False

    # R2-14: Bare MINDIE_LIVE_FAULT_LEASE_ID + epoch WITHOUT full validated grant JSON -> STILL SKIPPED!
    rep_bare_id = _run_probe(
        {
            "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
            "MINDIE_LIVE_FAULT_LEASE_ID": "lease-fi-9",
            "MINDIE_LIVE_FAULT_COORD_EPOCH": "ep-9",
        },
        "rep_bare_id.json",
    )
    assert rep_bare_id["environment"]["fault_isolated"] is False
    c_bare = next(iter(rep_bare_id["cases"].values()))
    assert c_bare["skipped"] is True
    assert "FAULT_ISOLATION_LEASE_REQUIRED:" in c_bare["skip_reason"]
    assert c_bare["fault_isolation_unverified"] is True

    # R2-14: Full validated fault-isolation grant -> passes strictly and records full grant in report!
    full_fi_grant = runner.build_coordinator_lease_grant(
        lease_id="lease-fi-9",
        coordination_epoch="ep-9",
        fence_token=21,
        devices=(0,),
        expires_at=future_exp,
        mode="exclusive",
        fault_isolated=True,
        host_alias="a5-host",
    )
    rep_ok = _run_probe(
        {
            "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
            "MINDIE_LIVE_FAULT_LEASE_ID": "lease-fi-9",
            "MINDIE_LIVE_FAULT_COORD_EPOCH": "ep-9",
            "MINDIE_FAULT_ISOLATION_LEASE_JSON": json.dumps(full_fi_grant),
            "MINDIE_ACTIVE_LEASE_JSON": json.dumps(full_fi_grant),
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        },
        "rep_ok.json",
    )
    assert rep_ok["environment"]["fault_isolated"] is True
    assert rep_ok["environment"]["lease_id"] == "lease-fi-9"
    assert rep_ok["environment"]["coordination_epoch"] == "ep-9"
    assert rep_ok["environment"]["fence_token"] == 21
    assert rep_ok["environment"]["fault_isolation_lease_id"] == "lease-fi-9"
    assert rep_ok["environment"]["fault_isolation_grant"]["fence_token"] == 21
    assert rep_ok["environment"]["recorded_at"]
    c_ok = next(iter(rep_ok["cases"].values()))
    assert c_ok["passed_strict"] is True
    assert c_ok["fault_isolation_unverified"] is False

    # R2-14: Normal (non-fault-isolated) batch report ALSO records real lease_id, coordination_epoch, fence_token, lease_grant!
    rep_norm = _run_probe(
        {
            "MINDIE_ACTIVE_LEASE_JSON": json.dumps(norm_grant),
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        },
        "rep_norm.json",
        target_file=normal_sample,
    )
    assert rep_norm["environment"]["fault_isolated"] is False
    assert rep_norm["environment"]["lease_id"] == "lease-norm-1"
    assert rep_norm["environment"]["coordination_epoch"] == "ep-norm"
    assert rep_norm["environment"]["fence_token"] == 9
    assert rep_norm["environment"]["lease_grant"]["lease_id"] == "lease-norm-1"
    assert rep_norm["environment"]["fault_isolation_grant"] is None
