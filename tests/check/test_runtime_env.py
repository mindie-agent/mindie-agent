# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only serving preflight against a container, its selected PID and the runtime."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.check.api import HostEnvProbe, PreflightIssue
from mindie_agent.check.env_check import (
    _check_host_probe_rules,
    _device_observation,
    build_remote_env_script,
    check_comm,
    check_env,
)
from mindie_agent.core.ascend_env import parse_visible_devices
from mindie_agent.core.outcome import Deadline, PreconditionError
from mindie_agent.core.process import ProcessSpec, run_owned


@pytest.mark.tier0
@pytest.mark.parametrize("address", ["127.0.0.1", "::1", "localhost"])
def test_local_api_address_does_not_override_distributed_socket_checks(address: str) -> None:
    env = {"VLLM_HOST_IP": address}
    assert check_env(env=env).valid
    explicit = check_env(env={**env, "HCCL_SOCKET_IFNAME": "lo"})
    assert [issue.env_keys for issue in explicit.conflicts] == [("HCCL_SOCKET_IFNAME",)]
    distributed = check_env(
        env={**env, "HCCL_SOCKET_IFNAME": "eth0", "GLOO_SOCKET_IFNAME": "eth0"}, multi_node=True,
    )
    assert [issue.env_keys for issue in distributed.conflicts] == [("VLLM_HOST_IP",)]


@pytest.mark.tier0
@pytest.mark.parametrize(("container", "nodes", "mask", "failure"), [
    (True, (2,), "0", ""),
    (True, (2,), "2", "visible_devices_out_of_range"),
    (True, (2, 6), "0,1", ""),
    (True, (2, 6), "0,2", "visible_devices_out_of_range"),
    (True, (2, 6), "1,1", "visible_devices_invalid"),
    (False, (2, 6), "2,6", ""),
    (False, (2, 6), "0", "visible_devices_out_of_range"),
])
def test_runtime_device_ids_match_for_env_and_comm(
    container: bool, nodes: tuple[int, ...], mask: str, failure: str,
) -> None:
    host = HostEnvProbe(
        is_container=container, cann_home=None, cann_version=None, cann_env_sourced=True,
        driver_version=None, davinci_devices=tuple(f"/dev/davinci{n}" for n in nodes),
        visible_devices_env=mask, shm_total_mb=8192, shm_free_mb=8192,
        ulimit_nofile_soft=65535, ulimit_memlock_kb=-1,
    )
    issues: list[PreflightIssue] = []
    _check_host_probe_rules(host, multi_node=False, issues=issues)
    assert [issue.code for issue in issues] == ([failure] if failure else [])
    observation = _device_observation(host, local_rank=0)
    if failure:
        assert observation.issue is not None and observation.issue.code == "invalid_device_mapping"
    else:
        assert observation.status == "checked" and observation.issue is None
        outside = _device_observation(host, local_rank=len(parse_visible_devices(mask)))
        assert outside.issue is not None and "LOCAL_RANK" in outside.issue.detail


@pytest.mark.tier0
def test_pid_only_credits_its_exact_executable_custom_api_mapping(tmp_path: Path) -> None:
    proc = tmp_path / "31"
    proc.mkdir()
    (proc / "environ").write_bytes(
        b"ASCEND_CUSTOM_OPP_PATH=/opt/vendor/a/:/opt/vendor/b\x00LD_LIBRARY_PATH=/usr/lib\x00"
    )
    first = "/opt/vendor/a/op_api/lib"
    second = "/opt/vendor/b/op_api/lib"
    first_map = f"7f000-80000 r-xp 00001000 00:0a 12345   {first}/libcust_opapi.so\n"
    second_map = f"80000-81000 r-xp 00001000 00:0a 12346   {second}/libcust_opapi.so\n"
    (proc / "maps").write_text(
        first_map
        + second_map.replace("r-xp", "r--p")
        + second_map.replace("op_api", "op_impl")
        + second_map.replace("libcust_opapi", "libother")
        + second_map.replace(".so", ".so (deleted)")
        + second_map.rstrip("\n"),
        encoding="utf-8", newline="\n",
    )
    report = check_env(pid=31, proc_root=tmp_path)
    assert dict(report.recommended_env)["LD_LIBRARY_PATH"] == f"{second}:/usr/lib"
    problem, = (issue for issue in report.conflicts if issue.code == "missing_custom_op_library_path")
    assert second in problem.detail and first not in problem.detail
    (proc / "maps").write_text(first_map + second_map, encoding="utf-8", newline="\n")
    assert "LD_LIBRARY_PATH" not in dict(check_env(pid=31, proc_root=tmp_path).recommended_env)
    (proc / "maps").unlink()
    unobserved = check_env(pid=31, proc_root=tmp_path)
    assert dict(unobserved.recommended_env)["LD_LIBRARY_PATH"] == f"{first}:{second}:/usr/lib"


@pytest.mark.tier0
def test_rule2_allows_self_loaded_fla_npu_wheel_opp_without_weakening_external_overlays(
    tmp_path: Path,
) -> None:
    fla_opp = "/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp"
    fla_vendor = f"{fla_opp}/vendors/fla_npu_transformer"
    base_ld = "/usr/local/Ascend/cann/lib64"

    # Official vllm-ascend container env (with or without FLA_NPU_OPP_PATH, trailing slash).
    for env in (
        {"ASCEND_CUSTOM_OPP_PATH": fla_vendor, "FLA_NPU_OPP_PATH": fla_opp, "LD_LIBRARY_PATH": base_ld},
        {"ASCEND_CUSTOM_OPP_PATH": f"{fla_vendor}/", "LD_LIBRARY_PATH": base_ld},
        {
            "ASCEND_CUSTOM_OPP_PATH": "/workspace/custom_fla/opp/vendors/fla_npu_transformer",
            "FLA_NPU_OPP_PATH": "/workspace/custom_fla/opp",
            "LD_LIBRARY_PATH": base_ld,
        },
    ):
        report = check_env(env=env)
        assert report.valid is True, report.conflicts
        assert report.conflicts == ()
        assert report.recommended_env == ()

    # Mixed OPP: fla_npu + external overlay -> flags ONLY the external overlay until LD_LIBRARY_PATH includes it.
    ext_vendor = "/opt/custom/vendor"
    mixed = check_env(
        env={
            "ASCEND_CUSTOM_OPP_PATH": f"{ext_vendor}:{fla_vendor}",
            "FLA_NPU_OPP_PATH": fla_opp,
            "LD_LIBRARY_PATH": base_ld,
        }
    )
    assert mixed.valid is False
    (issue,) = [c for c in mixed.conflicts if c.code == "missing_custom_op_library_path"]
    assert f"{ext_vendor}/op_api/lib" in issue.detail
    assert fla_vendor not in issue.detail
    assert dict(mixed.recommended_env)["LD_LIBRARY_PATH"] == f"{ext_vendor}/op_api/lib:{base_ld}"

    mixed_ok = check_env(
        env={
            "ASCEND_CUSTOM_OPP_PATH": f"{ext_vendor}:{fla_vendor}",
            "FLA_NPU_OPP_PATH": fla_opp,
            "LD_LIBRARY_PATH": f"{ext_vendor}/op_api/lib:{base_ld}",
        }
    )
    assert mixed_ok.valid is True

    # Traversal, relative paths, root FLA_NPU_OPP_PATH, and enable_custom_ops without OPP must still fail.
    for bad_env, enable_custom in (
        ({"ASCEND_CUSTOM_OPP_PATH": f"{fla_opp}/vendors/../../evil/vendor", "FLA_NPU_OPP_PATH": fla_opp}, False),
        ({"ASCEND_CUSTOM_OPP_PATH": "fla_npu/opp/vendors/fla_npu_transformer"}, False),
        ({"ASCEND_CUSTOM_OPP_PATH": "/vendors/custom", "FLA_NPU_OPP_PATH": "/"}, False),
        ({"FLA_NPU_OPP_PATH": fla_opp, "LD_LIBRARY_PATH": base_ld}, True),
    ):
        bad = check_env(env=bad_env, enable_custom_ops=enable_custom)
        assert bad.valid is False
        assert any(c.code == "missing_custom_op_library_path" for c in bad.conflicts)

    # /proc/<pid>/environ without /proc/<pid>/maps exempts fla_npu while still catching external vendor.
    proc = tmp_path / "77"
    proc.mkdir()
    (proc / "environ").write_bytes(
        (
            f"ASCEND_CUSTOM_OPP_PATH={ext_vendor}:{fla_vendor}\x00"
            f"FLA_NPU_OPP_PATH={fla_opp}\x00"
            f"LD_LIBRARY_PATH={base_ld}\x00"
        ).encode()
    )
    pid_report = check_env(pid=77, proc_root=tmp_path)
    assert dict(pid_report.recommended_env)["LD_LIBRARY_PATH"] == f"{ext_vendor}/op_api/lib:{base_ld}"

    # Isolated remote probe forwards FLA_NPU_OPP_PATH for relocated fla_npu installs while blocking secrets.
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    custom_opp = "/workspace/relocated_fla/opp"
    custom_vendor = f"{custom_opp}/vendors/fla_npu_transformer"

    def _run_remote_probe(_target: str, script: str, payload: dict[str, object]) -> dict[str, object]:
        result = run_owned(ProcessSpec(
            (sys.executable, "-I", "-S", "-c", script),
            Deadline.from_timeout(10),
            env_overrides=(
                ("ASCEND_CUSTOM_OPP_PATH", custom_vendor),
                ("FLA_NPU_OPP_PATH", custom_opp),
                ("LD_LIBRARY_PATH", base_ld),
                ("VLLM_API_KEY", "sk-must-not-leak"),
            ),
            stdin_bytes=json.dumps(payload).encode(),
        ))
        assert result.exit_code == 0, result.stderr
        parsed = json.loads(result.stdout)
        assert parsed["env"]["FLA_NPU_OPP_PATH"] == custom_opp
        assert "VLLM_API_KEY" not in parsed["env"]
        return parsed

    remote = check_env(target="a5-dev.example", shm_dir=shm_dir, remote_runner=_run_remote_probe)
    assert not any(c.code == "missing_custom_op_library_path" for c in remote.conflicts)
    assert "LD_LIBRARY_PATH" not in dict(remote.recommended_env)
    assert "FLA_NPU_OPP_PATH" in build_remote_env_script()


@pytest.mark.tier1
@pytest.mark.parametrize(("check_shm", "field", "invalid"), [
    (True, "shm_enumeration_status", "not_requested"),
    (False, "shm_enumeration_status", "ok"),
    (True, "shm_entries_scanned", True),
    (True, "shm_entries_scanned", -1),
    (False, "shm_entries_scanned", 1),
    (True, "env_truncated", 0),
])
def test_comm_rejects_corrupted_probe_fields(
    tmp_path: Path, check_shm: bool, field: str, invalid: object,
) -> None:
    def read_probe(_target: str, script: str, payload: dict[str, object]) -> dict[str, object]:
        result = run_owned(ProcessSpec(
            (sys.executable, "-I", "-S", "-c", script),
            Deadline.from_timeout(10),
            stdin_bytes=json.dumps(payload).encode(),
        ))
        assert result.exit_code == 0, result.stderr
        data = json.loads(result.stdout)
        assert isinstance(data, dict) and data["schema"] == "mindie-remote-env-probe/2"
        data[field] = invalid
        return data

    with pytest.raises(PreconditionError) as caught:
        check_comm(target="node.example", check_shm=check_shm, shm_dir=tmp_path, remote_runner=read_probe)
    assert caught.value.error_code == "COMM_EVIDENCE_UNAVAILABLE"


@pytest.mark.live_npu
@pytest.mark.case_timeout(80)
@pytest.mark.skipif(
    os.environ.get("MINDIE_LIVE_NPU") != "1" or not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    reason="Requires MINDIE_LIVE_NPU=1 and a leased Ascend device mask",
)
def test_leased_device_mask_matches_runtime() -> None:
    selected = parse_visible_devices(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    report = check_env()
    assert report.host_probe is not None and report.host_probe.davinci_devices
    assert not [issue for issue in report.conflicts if issue.code.startswith("visible_devices_")]
    comm = check_comm(check_shm=False, env_overrides={"LOCAL_RANK": "0"})
    devices = next(item for item in comm.observations if item.item == "devices")
    assert devices.status == "checked" and devices.issue is None
    # Only this isolated target workload imports the device runtime.
    workload = (
        "import sys, torch, torch_npu\n"
        "assert torch.npu.device_count() == int(sys.argv[1])\n"
        "torch.npu.set_device(0)\n"
        "x = torch.ones((8, 8), device='npu')\n"
        "assert torch.equal((x @ x).cpu(), torch.full((8, 8), 8.0))\n"
    )
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", workload, str(len(selected))),
        Deadline.from_timeout(65.0),
    ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")[-1000:]
