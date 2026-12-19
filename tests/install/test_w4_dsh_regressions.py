# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 4 regressions for W3-PATROL-001 (DSH index.mjs apply void) & W3-PATROL-002 (stock ~/.dsh doctor)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.install import doctor, hosts, plugins_gen, shim
from mindie_agent.install.api import HostDetection


@pytest.mark.tier0
def test_w4_dsh_index_mjs_apply_returns_undefined() -> None:
    """W3-PATROL-001: Shipped & compiled DSH `index.mjs` `apply()` must return `undefined` (void)."""
    repo_root = Path(__file__).resolve().parents[2]
    index_mjs = repo_root / "plugins" / "generated" / "dsh" / "index.mjs"
    assert index_mjs.is_file(), f"Missing shipped DSH plugin: {index_mjs}"

    # Verify SSOT generator compiles identical index.mjs with zero drift.
    compiled = plugins_gen.compile_host_plugin("dsh")
    shipped_text = index_mjs.read_text(encoding="utf-8")
    assert compiled["index.mjs"] == shipped_text
    assert plugins_gen.compile_all_plugins(check_only=True).ok is True
    assert "hooksCount" not in shipped_text
    assert "return { server:" not in shipped_text

    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")
    probe_js = (
        f"const mod = await import({json.dumps(index_mjs.resolve().as_uri())});\n"
        "const stubUrl = 'data:text/javascript,export function apply() {}';\n"
        "const emptyCtx = { agents: { list: () => [] }, on: () => {}, effect: () => {} };\n"
        "const retEmpty = await mod.apply(emptyCtx, { mcpPluginUrl: stubUrl });\n"
        "let disposed = 0;\n"
        "const mountedPlugins = [];\n"
        "const events = [];\n"
        "let cleanupCb = null;\n"
        "const activeCtx = {\n"
        "  agents: {\n"
        "    list: () => [{\n"
        "      session: { id: 'sess-1' },\n"
        "      ctx: {\n"
        "        plugin: async (plug, spec) => {\n"
        "          mountedPlugins.push({ serverName: spec.serverName, transport: spec.transport });\n"
        "          return { dispose: async () => { disposed += 1; } };\n"
        "        },\n"
        "      },\n"
        "    }],\n"
        "  },\n"
        "  on: (ev) => { events.push(ev); },\n"
        "  effect: (fn) => { cleanupCb = fn(); },\n"
        "};\n"
        "const retActive = await mod.apply(activeCtx, { mcpPluginUrl: stubUrl });\n"
        "if (typeof cleanupCb === 'function') await cleanupCb();\n"
        "console.log(JSON.stringify({\n"
        "  retEmptyIsUndefined: retEmpty === undefined,\n"
        "  retEmptyType: typeof retEmpty,\n"
        "  retActiveIsUndefined: retActive === undefined,\n"
        "  retActiveType: typeof retActive,\n"
        "  mountedPlugins,\n"
        "  events,\n"
        "  disposed,\n"
        "}));\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", probe_js],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM probe failed: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["retEmptyIsUndefined"] is True and payload["retEmptyType"] == "undefined"
    assert payload["retActiveIsUndefined"] is True and payload["retActiveType"] == "undefined"
    assert payload["mountedPlugins"] == [{"serverName": "mindie-agent", "transport": "stdio"}]
    assert payload["events"] == ["agent/created", "agent/disposed"]
    assert payload["disposed"] == 1


@pytest.mark.tier1
@pytest.mark.parametrize(
    "stock_patch",
    [
        "[]\n",
        "# Stock DSH headless profile\n[]\n",
        '- id: custom-plugin\n  name: "@acme/custom"\n  config:\n    expr: !!js "1 + 1"\n',
    ],
    ids=["empty-array", "comment-and-array", "user-entries-with-js-tag"],
)
def test_w4_dsh_doctor_stock_profile_is_not_installed(
    stock_patch: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W3-PATROL-002 (a): Stock `~/.dsh/profiles/headless/cordis.patch.yml` -> `not_installed` & `doctor` rc=0."""
    dsh_dir = tmp_path / "home" / ".dsh"
    prof_patch = dsh_dir / "profiles" / "headless" / "cordis.patch.yml"
    prof_patch.parent.mkdir(parents=True, exist_ok=True)
    prof_patch.write_text(stock_patch, encoding="utf-8")

    monkeypatch.setenv("DSH_HOME", str(dsh_dir))
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DSH_PROFILE", raising=False)

    det = HostDetection(
        host_id="dsh",
        installed=True,
        binary_path=Path("/opt/homebrew/bin/dsh"),
        config_dir=dsh_dir,
        detected_version="0.2.0-rc.2",
    )
    health = hosts.DshHostInstaller()._verify_installed_readonly(det)
    assert health.status == "not_installed"
    assert health.remediation is not None and "mindie-agent install --host dsh" in health.remediation

    cfg_dir = tmp_path / "fresh_cfg"
    data_dir = tmp_path / "fresh_data"
    report = doctor.run_doctor_checks(
        config_home=cfg_dir,
        data_home=data_dir,
        host_installers=[hosts.DshHostInstaller()],
    )
    assert report.ok is True
    assert report.exit_code is ExitCode.OK
    dsh_item = next(item for item in report.hosts if item.host_id == "dsh")
    assert dsh_item.status == "not_installed"

    rc = doctor.run_doctor(["--json", "--config-home", str(cfg_dir), "--data-home", str(data_dir)])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["ok"] is True
    assert next(h for h in cli_payload["hosts"] if h["host_id"] == "dsh")["status"] == "not_installed"


@pytest.mark.tier1
def test_w4_dsh_half_installed_and_corrupt_states_are_misconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W3-PATROL-002 (b): Half-installed / corrupt DSH configurations remain `misconfigured`."""
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DSH_PROFILE", raising=False)
    drv = hosts.DshHostInstaller()

    # Case 1: Managed block present in profile cordis.patch.yml while index.mjs is missing.
    dsh_half_profile = tmp_path / "dsh_half_profile"
    prof_patch = dsh_half_profile / "profiles" / "headless" / "cordis.patch.yml"
    prof_patch.parent.mkdir(parents=True, exist_ok=True)
    prof_patch.write_text(
        f"{hosts._DSH_PATCH_START}\n"
        "- insert:\n"
        "    - id: mindie-agent-host\n"
        f"{hosts._DSH_PATCH_END}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DSH_HOME", str(dsh_half_profile))
    det1 = HostDetection("dsh", True, Path("/opt/homebrew/bin/dsh"), dsh_half_profile, "0.2.0-rc.2")
    assert drv._verify_installed_readonly(det1).status == "misconfigured"
    rep1 = doctor.run_doctor_checks(
        config_home=tmp_path / "cfg1",
        data_home=tmp_path / "data1",
        host_installers=[drv],
    )
    assert rep1.ok is False and rep1.exit_code is ExitCode.RUNTIME_ERROR
    assert any(c.error_code == "HOST_MISCONFIGURED" for c in rep1.checks)

    # Case 2: bundle cordis.patch.yml present while index.mjs is missing.
    dsh_half_bundle = tmp_path / "dsh_half_bundle"
    bundle_patch = dsh_half_bundle / "plugins" / "mindie-agent" / "cordis.patch.yml"
    bundle_patch.parent.mkdir(parents=True, exist_ok=True)
    bundle_patch.write_text("- insert: []\n", encoding="utf-8")
    det2 = HostDetection("dsh", True, Path("/opt/homebrew/bin/dsh"), dsh_half_bundle, "0.2.0-rc.2")
    assert drv._verify_installed_readonly(det2).status == "misconfigured"

    # Case 3: index.mjs present but profile cordis.patch.yml is invalid / lacks schema markers.
    dsh_bad_patch = tmp_path / "dsh_bad_patch"
    entry = dsh_bad_patch / "plugins" / "mindie-agent" / "index.mjs"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text('export async function apply() { import("@deepseek-ai/dsh-mcp-client"); }\n', encoding="utf-8")
    bad_prof = dsh_bad_patch / "profiles" / "headless" / "cordis.patch.yml"
    bad_prof.parent.mkdir(parents=True, exist_ok=True)
    bad_prof.write_text("invalid: true\n", encoding="utf-8")
    det3 = HostDetection("dsh", True, Path("/opt/homebrew/bin/dsh"), dsh_bad_patch, "0.2.0-rc.2")
    assert drv._verify_installed_readonly(det3).status == "misconfigured"

    # Case 4: Unreadable / corrupt non-UTF-8 profile cordis.patch.yml.
    dsh_corrupt_bytes = tmp_path / "dsh_corrupt_bytes"
    corrupt_prof = dsh_corrupt_bytes / "profiles" / "headless" / "cordis.patch.yml"
    corrupt_prof.parent.mkdir(parents=True, exist_ok=True)
    corrupt_prof.write_bytes(b"\xff\xfe\x00\x80")
    det4 = HostDetection("dsh", True, Path("/opt/homebrew/bin/dsh"), dsh_corrupt_bytes, "0.2.0-rc.2")
    assert drv._verify_installed_readonly(det4).status == "misconfigured"


@pytest.mark.tier1
def test_w4_dsh_valid_installed_is_healthy_and_doctor_ok(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W3-PATROL-002 (c): Valid DSH install over stock profile verifies `healthy` & `doctor` rc=0."""
    dsh_dir = tmp_path / "home" / ".dsh"
    prof_patch = dsh_dir / "profiles" / "headless" / "cordis.patch.yml"
    prof_patch.parent.mkdir(parents=True, exist_ok=True)
    prof_patch.write_text("[]\n", encoding="utf-8")

    data_dir = tmp_path / "data_valid"
    cfg_dir = tmp_path / "cfg_valid"
    monkeypatch.setenv("DSH_HOME", str(dsh_dir))
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DSH_PROFILE", raising=False)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_dir))

    shim_res = shim.write_shim_and_wrapper(data_home=data_dir)
    drv = hosts.DshHostInstaller()
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(10.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True

    det = drv.detect()
    assert drv.verify_readonly(det).status == "healthy"
    rep = doctor.run_doctor_checks(
        config_home=cfg_dir,
        data_home=data_dir,
        host_installers=[drv],
    )
    assert rep.ok is True and rep.exit_code is ExitCode.OK
    assert next(h for h in rep.hosts if h.host_id == "dsh").status == "healthy"

    # Also verify installed bundle's index.mjs omits plain-object return.
    installed_index = (dsh_dir / "plugins" / "mindie-agent" / "index.mjs").read_text(encoding="utf-8")
    assert "return { server:" not in installed_index
    assert "hooksCount" not in installed_index


    web_patch = dsh_dir / "profiles" / "web" / "cordis.patch.yml"
    for path in (prof_patch, web_patch):
        blocks = hosts._load_dsh_cordis_yaml(path.read_text(encoding="utf-8"))
        ids = [item["id"] for block in blocks for item in block["insert"]]
        assert ids == ["mindie-agent-skill", "mindie-agent-host"]

    web_patch.write_text("[]\n", encoding="utf-8")
    legacy = doctor.run_doctor_checks(config_home=cfg_dir, data_home=data_dir, host_installers=[drv])
    assert legacy.ok
    [health] = legacy.hosts
    assert health.status == "healthy" and health.unregistered_profiles == ("web",)
    assert health.remediation and "install --host dsh" in health.remediation
    assert all(check.error_code != "HOST_MISCONFIGURED" for check in legacy.checks)
    assert drv.apply(plan, deadline=Deadline.from_timeout(10)).verified
    assert drv.verify_readonly(det).unregistered_profiles == ()
