# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Task-level placement through real route selection, CLI errors and isolated child processes."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.core.outcome import Deadline, MindieCoreError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.task_target import TASK_TARGET_ENV, resolve_task_target, task_target
from mindie_agent.integrations.context import placement_target
from mindie_agent.integrations.profile_analysis import run_inplace_profile_analysis
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import (
    RemoteExecResult,
    execute_offloaded,
    execute_with_auto_lease,
)
from mindie_agent.offload.router import OffloadRoutingError, RemoteHostCandidate, route_workload
from mindie_agent.remote.api import RemoteError
from mindie_agent.remote.target import resolve_target
from mindie_agent.workflows import model_advisor, model_ceiling

_HOSTS = (
    RemoteHostCandidate("bigger", "bigger.example", cpu_cores=128, available_ram_gib=512),
    RemoteHostCandidate("task", "task.example", cpu_cores=4, available_ram_gib=8, container_name="default-box"),
)


@pytest.mark.parametrize("binding", ["auto", "local", "default", " ", "x/y/z", "bad host", "task/-x", "local/box"])
def test_invalid_binding_never_becomes_local_or_fleet_auto(binding: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, binding)
    with pytest.raises(InputPayloadError) as error:
        resolve_task_target("auto")
    assert error.value.error_code == "INVALID_TASK_TARGET"
    instant = OffloadPolicy(WorkloadTier.T0, "doctor", "info")
    assert route_workload(instant).location == "local"


def test_remote_default_inherits_the_assigned_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    registry = tmp_path / "machines.json"
    registry.write_text(json.dumps({
        "schema_version": "mindie-machines/2",
        "default_alias": "fleet",
        "machines": {
            "fleet": {"ssh_host": "fleet.example", "ssh_user": "user"},
            "task": {"ssh_host": "task.example", "ssh_user": "user"},
        },
    }))
    monkeypatch.setenv(TASK_TARGET_ENV, "task/worker")
    for target in (None, "", " default ", "auto"):
        spec = resolve_target(target, machines_path=registry)
        assert (spec.host, spec.container_name) == ("task.example", "worker")
    assert resolve_target("task", machines_path=registry).container_name is None
    assert resolve_target("fleet", machines_path=registry).host == "fleet.example"
    with pytest.raises(RemoteError) as denied:
        resolve_target("local", machines_path=registry)
    assert denied.value.code == "TASK_TARGET_LOCAL_FORBIDDEN"
    monkeypatch.setenv(TASK_TARGET_ENV, "bad host")
    with pytest.raises(RemoteError) as invalid:
        resolve_target(None, machines_path=registry)
    assert invalid.value.code == "INVALID_TASK_TARGET"
    monkeypatch.delenv(TASK_TARGET_ENV)
    for target in (None, "", "default"):
        assert resolve_target(target, machines_path=registry).host == "fleet.example"


@pytest.mark.parametrize(("target", "box"), [
    ("task", "default-box"), ("task-host", None), ("task/worker", "worker"), ("task-host/worker", "worker"),
])
def test_planning_keeps_registered_host_and_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str, box: str | None,
) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, target)
    registry = tmp_path / "machines.json"
    registry.write_text(json.dumps({
        "schema_version": "mindie-machines/2", "machines": {
            "task": {"ssh_host": "task.example", "ssh_user": "user",
                     "container": {"mode": "docker_exec", "name": "default-box"}},
        },
    }))
    for policy in (
        OffloadPolicy(WorkloadTier.T2, "profiler", "analyze", requires_zero_raw_pull=True),
        OffloadPolicy(WorkloadTier.T1, "workflow", "model-ceiling"),
        OffloadPolicy(WorkloadTier.T2, "sim", "sweep"),
    ):
        decision = route_workload(policy, machines=_HOSTS)
        assert (decision.location, decision.target_host, decision.target_container) == ("remote", target, box)
        resolved = resolve_target(decision.target_host, machines_path=registry)
        assert (resolved.host, resolved.container_name) == ("task.example", box)
    for workflow in (model_ceiling, model_advisor):
        assert workflow._build_placement_metadata("auto", False)["target_host"] == target
        assert workflow._resolve_resume_placement(
            {"placement": {"mode": "local"}}, target=None, force_local=None,
        ) == (target, False)
        assert workflow._resolve_resume_placement({}, target="bigger", force_local=None) == ("bigger", False)


def test_unavailable_target_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, "unavailable")
    with pytest.raises(OffloadRoutingError) as error:
        route_workload(OffloadPolicy(WorkloadTier.T1, "sim", "predict"), machines=_HOSTS)
    assert error.value.error_code == "TARGET_CAPACITY_UNAVAILABLE"
    decision = route_workload(OffloadPolicy(WorkloadTier.T1, "sim", "predict", target="bigger"), machines=_HOSTS)
    assert decision.target_host == "bigger"
    assert placement_target("auto", force_local=False, tier="T1").host == "unavailable"
    with pytest.raises(InputPayloadError) as local:
        placement_target("auto", force_local=True, tier="T1")
    assert local.value.error_code == "TASK_TARGET_LOCAL_FORBIDDEN"
    monkeypatch.delenv(TASK_TARGET_ENV)
    assert resolve_task_target(None) is None
    assert resolve_task_target("auto") == "auto"
    assert resolve_task_target("local", force_local=True) == "local"


def test_queue_never_discards_a_task_container_for_an_automatic_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, "task-host/worker")
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    with pytest.raises(MindieCoreError) as error:
        execute_with_auto_lease(policy, ("capture",), machines=_HOSTS)
    assert error.value.error_code == "T3_TARGET_REQUIRED"
    assert "container" in str(error.value)


@pytest.mark.parametrize(("flags", "expected"), [
    ([], "missing-task-host"), (["--target", "auto"], "missing-task-host"), (["--target=other-host"], "other-host"),
])
def test_product_sim_routes_before_worker_execution(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flags: list[str], expected: str,
) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, "missing-task-host")
    assert main(["sim", "build-accel", "--check", *flags, "--json"]) != 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["error_code"] == "TARGET_CAPACITY_UNAVAILABLE"
    assert expected in reply["message"]


def test_sim_bound_local_and_unsupported_commands_fail_before_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, "task/box")
    for flags in (["--target", "local"], ["--force-local"]):
        assert main(["sim", "build-accel", "--check", *flags, "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error_code"] == "TASK_TARGET_LOCAL_FORBIDDEN"
    for argv in (["compare", "cohorts"], ["matrix"], ["headroom"]):
        assert main(["sim", *argv, "--json"]) == 2
        message = json.loads(capsys.readouterr().out)["message"]
        assert "checkout" in message and "task/box" in message
    assert main(["sim", "headroom", "--schema", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "mindie-cli-schema/1"
    assert main(["sim", "catalog", "--quant", "--json"]) == 0
    assert "bf16" in json.loads(capsys.readouterr().out)["payload"]["quant"]["presets"]


@pytest.mark.parametrize("command", ["doctor", "remote-guide"])
def test_sim_readiness_probes_use_the_task_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str,
) -> None:
    monkeypatch.setenv(TASK_TARGET_ENV, "missing-task-host")
    assert main(["sim", command, "--no-compile", "--json"]) != 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["error_code"] == "TARGET_CAPACITY_UNAVAILABLE"
    assert "missing-task-host" in reply["message"]
    assert main(["sim", command, "--force-local", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "TASK_TARGET_LOCAL_FORBIDDEN"


@pytest.mark.skipif(os.name != "posix", reason="Worker shell protocol uses POSIX sh")
@pytest.mark.parametrize("explicit", [False, True])
def test_worker_clears_coordinator_binding(monkeypatch: pytest.MonkeyPatch, explicit: bool) -> None:
    assigned = "task-host/worker"
    if explicit:
        monkeypatch.delenv(TASK_TARGET_ENV, raising=False)
    else:
        monkeypatch.setenv(TASK_TARGET_ENV, assigned)
    target = assigned if explicit else "auto"
    root = Path(__file__).resolve().parents[2]

    def shell(host: str, command: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        assert host == "task-host/worker"
        outcome = run_owned(ProcessSpec(
            ("sh", "-c", command), Deadline.from_timeout(timeout_s), cwd=Path(cwd) if cwd else root,
            env_overrides=((TASK_TARGET_ENV, "worker-default/container"),),
        ))
        assert outcome.exit_code == 0, outcome.stderr.decode()
        return RemoteExecResult(True, outcome.exit_code, outcome.stdout.decode(), outcome.stderr.decode())

    argv = (sys.executable, "-c", "import os,json; print(json.dumps({'binding':os.getenv('MINDIE_TASK_TARGET')}))")
    for policy in (
        OffloadPolicy(WorkloadTier.T2, "profiler", "inventory", target=target, requires_zero_raw_pull=True),
        OffloadPolicy(WorkloadTier.T1, "workflow", "model-advisor", target=target),
    ):
        receipt = execute_offloaded(
            policy, route_workload(policy, machines=_HOSTS), argv, remote_runner=shell,
            env_overrides=() if explicit else ((TASK_TARGET_ENV, "other"),), auto_sync_package=False,
        )
        assert receipt.exit_code == 0 and receipt.parsed_json == {"binding": ""}
        assert task_target() == (None if explicit else assigned)

    trace = root / "tests/profiler/fixtures/r64_sfa_service/kernel_details.csv"
    result = run_inplace_profile_analysis(
        trace, host=assigned if explicit else None, source="csv", full_range=True, remote_runner=shell, machines=_HOSTS,
    )
    assert result["ok"] and result["location"] == "remote" and result["host"] == assigned
    assert result["top_kernels"][0]["name"] == "KvQuantSparseFlashAttention"
