# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
import math
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pytest
from mindie_agent.coord import cli
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueError
from mindie_agent.coord.lease_manager import run_with_managed_lease
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.platform import PlatformKind
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import hosts, shim
from mindie_agent.offload.executor import (
    RemoteExecResult,
    _build_reconcile_command,
    _probe_remote_package,
)
from mindie_agent.remote.cli import _build_parser as build_remote_parser
from mindie_agent.workflows.api import (
    CampaignSpec,
    FailureClass,
    StageSpec,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

from coord.test_p1c_onboarding_and_coord import _run
from coord.test_t1p_lease_hardening import _make_local_hq
from install.test_gui_rt3_closure import _apply, _read_json, _write_json

from ._pbt import for_all


@pytest.mark.tier1
class TestGuiHostRegistration:
    def test_workbuddy_preserves_sibling_keys_across_registries(self, tmp_path, monkeypatch):
        def check(case):
            number, connector_exists, damaged_registry = case
            side_key = f"user-{number}"
            with TemporaryDirectory(dir=tmp_path) as directory, monkeypatch.context() as env:
                root = Path(directory)
                wb = root / ".workbuddy"
                env.setenv("MINDIE_DATA_HOME", str(root))
                env.setenv("WORKBUDDY_HOME", str(wb))
                plugins = wb / "plugins"
                connector = plugins / "marketplaces" / hosts.WB_CONNECTOR_MARKETPLACE
                if connector_exists:
                    connector.mkdir(parents=True)
                settings = _write_json(wb / "settings.json", {
                    "enabledPlugins": {side_key: True}, "claw": {"legacyOwnerUid": side_key},
                })
                known = _write_json(plugins / "known_marketplaces.json", {side_key: {"custom": number}})
                installed = _write_json(plugins / "installed_plugins.json", {"version": 2, "plugins": {side_key: []}})
                driver = hosts.WorkBuddyHostInstaller()
                assert driver.verify_readonly(driver.detect()).status == "not_installed"
                receipt = _apply(driver, root)
                assert receipt.verified, receipt.message
                assert driver.verify_readonly(driver.detect()).status == "healthy"
                account = wb / "plugin-account-state" / f"{side_key}.json"
                assert account.is_file() is connector_exists
                damaged = (settings, known, installed)[damaged_registry]
                before = damaged.read_bytes()
                damaged.write_text("{}", encoding="utf-8")
                assert driver.verify_readonly(driver.detect()).status == "misconfigured"
                damaged.write_bytes(before)
                assert driver.uninstall(driver.detect()).verified
                assert driver.verify_readonly(driver.detect()).status == "not_installed"
                assert _read_json(settings)["enabledPlugins"] == {side_key: True}
                assert _read_json(known) == {side_key: {"custom": number}}
                assert _read_json(installed)["plugins"] == {side_key: []}
                if connector_exists:
                    assert _read_json(account)["plugins"] == {}

        for_all(lambda rng: (rng.randrange(1000), rng.choice((False, True)), rng.randrange(3)), check, examples=12)

    def test_antigravity_lifecycle_owns_only_the_bundle(self, tmp_path, monkeypatch):
        def check(case):
            number, has_global, stale_on_uninstall = case
            unrelated = {f"existing-{number}": {"command": "echo"}} if has_global else {}
            with TemporaryDirectory(dir=tmp_path) as directory, monkeypatch.context() as env:
                root = Path(directory)
                agy = root / "antigravity"
                env.setenv("MINDIE_DATA_HOME", str(root))
                env.setenv("AGY_CONFIG_DIR", str(agy))
                global_mcp = agy / "mcp_config.json"
                if has_global:
                    _write_json(global_mcp, {"mcpServers": unrelated})
                driver = hosts.AntigravityHostInstaller()
                assert _apply(driver, root).verified
                assert driver.verify_readonly(driver.detect()).status == "healthy"
                assert global_mcp.exists() is has_global
                assert not (agy / "skills").exists()
                if stale_on_uninstall:
                    _write_json(global_mcp, {"mcpServers": {**unrelated, "mindie-agent": {"command": "stale"}}})
                assert driver.uninstall(driver.detect()).verified
                assert driver.verify_readonly(driver.detect()).status == "not_installed"
                if global_mcp.exists():
                    assert _read_json(global_mcp)["mcpServers"] == unrelated

        for_all(lambda rng: (rng.randrange(1000), rng.choice((False, True)), rng.choice((False, True))), check, examples=12)

    def test_dsh_root_mapping_preserves_named_user_plugins(self, tmp_path, monkeypatch):
        def check(plugin_count):
            with TemporaryDirectory(dir=tmp_path) as directory, monkeypatch.context() as env:
                root = Path(directory)
                dsh = root / ".dsh"
                dsh.mkdir()
                env.setenv("MINDIE_DATA_HOME", str(root))
                env.setenv("DSH_HOME", str(dsh))
                patch = dsh / "cordis.patch.yml"
                configs = {f"user-{index}": {"name": f"@user/plugin-{index}", "level": index} for index in range(plugin_count)}
                patch.write_text(json.dumps({"plugins": configs}), encoding="utf-8")
                driver = hosts.DshHostInstaller()
                assert _apply(driver, root).verified
                assert driver.verify_readonly(driver.detect()).status == "healthy"
                assert driver.uninstall(driver.detect()).verified
                ops = hosts._load_dsh_cordis_yaml(patch.read_text(encoding="utf-8"))
                assert ops == [{"insert": [
                    {"id": name, "name": config["name"], "config": {"level": config["level"]}}
                    for name, config in configs.items()
                ]}]

        for_all(lambda rng: rng.randint(1, 8), check, examples=8)


@pytest.mark.tier0
class TestLauncherAndRecoveryCommands:
    def test_resolvers_and_launchers_across_path_shapes(self, tmp_path, monkeypatch):
        def check(case):
            name, platform = case
            with monkeypatch.context() as env:
                xdg = tmp_path / name / "xdg"
                override = tmp_path / name / "override"
                env.setenv("XDG_CONFIG_HOME", str(xdg))
                env.delenv("OPENCODE_CONFIG_DIR", raising=False)
                oc = hosts.OpenCodeHostInstaller(platform_kind=platform)
                assert oc._config_dir() == xdg / "opencode"
                env.setenv("OPENCODE_CONFIG_DIR", str(override))
                assert oc._config_dir() == override
                env.setenv("OMP_HOME", str(override))
                assert hosts.OmpHostInstaller(platform_kind=platform)._config_dir() == override.resolve()
                interpreter = override / "python.exe"
                launcher = override / "current" / "mindie_shim.py"
                script = shim.render_cli_wrapper(
                    signed_python=interpreter, shim_path=launcher, platform_kind=PlatformKind.WSL2,
                ).decode()
                lines = [line.strip() for line in script.splitlines()]
                assert shlex.split(next(line for line in lines if line.startswith("installed_home="))) == [
                    f"installed_home={override}",
                ]
                assert shlex.split(next(line for line in lines if line.startswith("launcher="))) == [
                    f"launcher={launcher}",
                ]
                assert 'python="$data_home/runtime/runtimes/$slot/.venv/bin/python"' in lines
                assert [shlex.split(line) for line in lines if line.startswith("exec ")] == [
                    ["exec", python, "-I", "-S", "-B", "-X", "utf8", "$launcher", "$@"]
                    for python in ("$python", "python3")
                ]
                cmd = shim.render_cli_wrapper(signed_python=interpreter, platform_kind=PlatformKind.WIN32).decode("ascii")
                handoff = cmd.splitlines()[-1]
                assert handoff.startswith("(goto) 2>nul & ")
                if str(interpreter).isascii():
                    cmd_python = str(interpreter).replace("%", "%%")
                    assert handoff == (
                        f'(goto) 2>nul & "{cmd_python}" -B -X utf8 "%~dp0..\\current\\mindie_shim.py" %*'
                    )
                else:
                    assert f'-File "%~dp0{shim.WIN_LAUNCHER_PS1_NAME}" %*' in handoff
                    sidecars = shim.render_win_launcher_sidecars(interpreter)
                    metadata = json.loads(sidecars[shim.WIN_LAUNCHER_JSON_NAME])
                    assert metadata["python"] == str(interpreter)
                    assert metadata["shim"] == r"..\current\mindie_shim.py"

        for_all(
            lambda rng: (rng.choice(("plain", "with spaces", "apostrophe's", "用户")), rng.choice(tuple(PlatformKind))),
            check,
            examples=24,
            shrink=lambda case: (("plain", case[1]),) if case[0] != "plain" else (),
        )

    def test_status_command_roundtrips_quoted_arguments(self):
        parser = build_remote_parser()

        def check(case):
            job, target = case
            parsed = parser.parse_args(shlex.split(_build_reconcile_command(target, job))[2:])
            assert (parsed.action, parsed.job_id, parsed.target) == ("status", job, target)

        def gen(rng):
            return tuple(f"x{rng.randrange(1000)} '{rng.choice(('space', '$value', '孴', '&'))}'" for _ in range(2))

        for_all(gen, check, examples=24)


@pytest.mark.tier1
class TestRecoveryState:
    def test_cold_python_reports_missing_dotted_modules(self, tmp_path):
        def runner(_target, command, _cwd, timeout):
            python, *args = shlex.split(command)
            process = run_owned(ProcessSpec((python, "-S", *args), Deadline.from_timeout(timeout), cwd=tmp_path))
            assert process.exit_code == 0, process.stderr
            return RemoteExecResult(True, 0, process.stdout.decode(), process.stderr.decode())

        def check(case):
            entry, dependency = case
            result = _probe_remote_package(
                "cold", "mindie-agent", sys.executable, runner, entry_point=entry, runtime_dependencies=(dependency,),
            )
            assert result["has_entry_point"] is (entry is None)
            assert result["missing_runtime_deps"] == [dependency]

        def gen(rng):
            suffix = f"mod{rng.randrange(1000)}.entry"
            entry = rng.choice((None, f"mindie_agent.{suffix}", f"missing_parent.{suffix}", f"json.{suffix}"))
            return entry, f"absent_dep.{suffix}"

        for_all(gen, check, examples=12)

    def test_explicit_stage_replay_resets_exhausted_failure_budgets(self, tmp_path):
        def check(limit):
            with TemporaryDirectory(dir=tmp_path) as directory:
                run_opts = WorkflowRunOptions(campaign_id="budget", from_stage="stage", resume=True)
                kernel = CampaignKernel(state_dir=Path(directory))
                spec = CampaignSpec(
                    workflow_type=WorkflowType.CALIBRATE_STACK, campaign_id="budget", max_failures=limit,
                    stages=(StageSpec(stage_id="stage", stage_order=0),),
                    units=tuple(WorkUnitSpec(unit_id=f"unit{n}", stage_id="stage", unit_order=n) for n in range(limit + 1)),
                )
                failed = UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL, failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="TEST_FAILURE", message="exhaust budget",
                )
                first = kernel.run(spec, lambda _ctx: failed)
                assert first.exit_code == ExitCode.DOMAIN_GATE_3
                attempts = []

                def succeed(context):
                    attempts.append(context.unit_spec.unit_id)
                    return UnitExecutionResult(state=UnitState.SUCCEEDED)

                resumed = kernel.run(spec, succeed, options=run_opts)
                assert resumed.exit_code == ExitCode.OK
                assert attempts == [unit.unit_id for unit in spec.units]

        for_all(lambda rng: rng.randint(1, 4), check, examples=8)

    def test_saturated_runs_cancel_their_own_queue_entries(self, tmp_path):
        machines = tmp_path / "machines.json"
        upsert_machine(MachineRecord(alias="full", ssh_host="192.0.2.4", machine_type="A2"), path=machines)
        client = _make_local_hq(tmp_path, machines, tmp_path / "data", tmp_path / "queue")
        held = client.submit_acquire(LeaseRequest(host_alias="full", owner="holder"))
        assert held.state == "active"

        def check(case):
            owner, background = case
            with pytest.raises(HostQueueError) as failure:
                run_with_managed_lease("full", ("true",), owner=owner, background=background, client=client)
            assert failure.value.error_code == "lease_not_active"
            status = client.status("full")
            assert [lease["lease_id"] for lease in status["leases"] if lease["state"] == "active"] == [held.lease_id]
            assert not any(lease["state"] == "queued" for lease in status["leases"])

        for_all(lambda rng: (f"owner-{rng.randrange(1000)}", rng.choice((False, True))), check, examples=8)

    def test_host_add_preserves_explicit_probe_budgets(self, tmp_path):
        observed: list[float] = []
        machines = tmp_path / "machines.json"

        def ssh_runner(machine, _script, timeout_s, _cancel_token):
            assert (machine.alias, machine.ssh_host) == ("probe", "192.0.2.5")
            observed.append(timeout_s)
            return 1, "", "unreachable"

        deps = cli.CoordCliDeps(
            config_home=tmp_path / "cfg", data_home=tmp_path / "data",
            machines_path=machines, probe_runner=ssh_runner,
        )

        def check(override):
            flags = [] if override is None else ["--timeout", str(override)]
            observed.clear()
            rc, out, err = _run(["host", "add", "probe", "--host", "192.0.2.5", "--json", *flags], deps)
            assert rc == ExitCode.RUNTIME_ERROR, (out, err)
            receipt = json.loads(out)
            assert receipt["registered"] is True and receipt["ok"] is False
            assert receipt["error_code"] == "probe_ssh_failed"
            probe = receipt["probe"]
            assert probe["attempted"] is True
            assert probe["reachable"] is False
            assert probe["error_code"] == "probe_ssh_failed"
            assert load_machines(path=machines).get("probe").ssh_host == "192.0.2.5"
            expected = 10.0 if override is None else override
            assert observed == [pytest.approx(expected, abs=0.15)]
            # Converting a large monotonic timestamp to a deadline can round by one ULP.
            assert observed[0] <= expected + math.ulp(monotonic())

        check(None)
        for_all(
            lambda rng: rng.randrange(100, 500) / 100, check, examples=8,
            shrink=lambda value: (1.0,) if value > 1.0 else (),
        )
