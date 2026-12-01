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
import os
import re
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import PlatformKind
from mindie_agent.install import hosts, installer, shim


def _write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _apply(driver, tmp_path: Path):
    entry = tmp_path / "current" / "mindie_shim.py"
    entry.parent.mkdir(exist_ok=True)
    entry.touch()
    plan = driver.plan(driver.detect(), shim_path=entry, signed_python=Path(sys.executable))
    return driver.apply(plan, deadline=Deadline.from_timeout(10))


@pytest.mark.tier1
@pytest.mark.parametrize("connector_present", [False, True])
def test_workbuddy_593_registry_and_account_lifecycle(tmp_path, monkeypatch, connector_present):
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    root = tmp_path / ".workbuddy"
    monkeypatch.setenv("WORKBUDDY_HOME", str(root))
    plugins = root / "plugins"
    marketplace = plugins / "marketplaces" / hosts.WB_MARKETPLACE
    connector = plugins / "marketplaces" / hosts.WB_CONNECTOR_MARKETPLACE
    plugin_id, connector_id = hosts.WB_PLUGIN_ID, hosts.WB_CONNECTOR_ID
    old = plugins / "cache" / hosts.WB_MARKETPLACE / "mindie-agent" / "0.0.1"
    old.mkdir(parents=True)
    (old / "old.json").touch()
    preserved_dir = old.with_name("user-cache")
    preserved_dir.mkdir()
    known = _write_json(plugins / "known_marketplaces.json", {"other": {"type": "git"}})
    installed = _write_json(plugins / "installed_plugins.json", {"version": 2, "plugins": {"other": []}})
    settings = _write_json(root / "settings.json", {"theme": "dark", "enabledPlugins": {"other": True}, "claw": {"legacyOwnerUid": "legacy"}})
    account = _write_json(root / "plugin-account-state" / "existing.json", {
        "version": 1, "identityKey": "existing|corp", "local": "keep", "plugins": {"other": {"enabled": True}},
    })
    _write_json(root / "storage" / "skeleton" / "account-snapshot.json", {"primary": {"uid": "snapshot", "enterpriseId": "enterprise"}})
    _write_json(root / "connectors" / "linked" / "connector-states.json", {"accountIdentityKey": "linked|team"})
    _write_json(root / "connectors" / "unsafe" / "connector-states.json", {"accountIdentityKey": "../escape|team"})
    if connector_present:
        catalog = _write_json(connector / ".codebuddy-plugin" / "marketplace.json", {
            "plugins": [{"name": "other"}, {"name": "mindie-agent"}, {"name": "mindie-agent"}],
        })

    driver = hosts.WorkBuddyHostInstaller()
    receipt = _apply(driver, tmp_path)
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    assert driver.verify_readonly(driver.detect()).status == "healthy"
    assert not old.exists() and preserved_dir.is_dir()
    market_record = _read_json(known)[hosts.WB_MARKETPLACE]
    assert market_record["installLocation"] == str(marketplace)
    assert market_record["source"] == {"source": "directory", "path": str(marketplace)}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", market_record["lastUpdated"])
    records = _read_json(installed)["plugins"]
    cache = Path(records[plugin_id][0]["installPath"])
    bundle = marketplace / "plugins" / "mindie-agent"
    assert sorted(p.relative_to(bundle) for p in bundle.rglob("*") if p.is_file()) == sorted(
        p.relative_to(cache) for p in cache.rglob("*") if p.is_file()
    )
    assert all(p.read_bytes() == (cache / p.relative_to(bundle)).read_bytes() for p in bundle.rglob("*") if p.is_file())
    assert _read_json(settings)["enabledPlugins"][plugin_id] is True
    assert not (root / "accounts").exists()
    if connector_present:
        assert _read_json(settings)["enabledPlugins"][connector_id] is False
        assert (Path(records[connector_id][0]["installPath"]) / ".mcp.json").is_file()
        assert (connector / "connectors" / "mindie-agent" / ".mcp.json").is_file()
        assert [entry["name"] for entry in _read_json(catalog)["plugins"]] == ["mindie-agent", "other"]
        for uid, enterprise in (("existing", "corp"), ("snapshot", "enterprise"), ("linked", "team"), ("legacy", "")):
            state = _read_json(account.with_name(f"{uid}.json"))
            assert state["identityKey"] == f"{uid}|{enterprise}"
            assert state["plugins"][connector_id]["enabled"] is True
        assert not (root / "escape.json").exists()
        activated = _read_json(account)["plugins"][connector_id]["activatedAt"]
        assert _apply(driver, tmp_path).verified
        assert _read_json(account)["plugins"][connector_id]["activatedAt"] == activated
    else:
        assert connector_id not in records
        assert not account.with_name("snapshot.json").exists()

    installed.unlink()
    assert driver.verify_readonly(driver.detect()).status == "misconfigured"
    _write_json(installed, {"version": 2, "plugins": records})
    assert driver.uninstall(driver.detect()).outcome is OutcomeState.SUCCEEDED
    assert driver.verify_readonly(driver.detect()).status == "not_installed"
    assert _read_json(known) == {"other": {"type": "git"}}
    assert _read_json(installed) == {"version": 2, "plugins": {"other": []}}
    assert _read_json(settings)["enabledPlugins"] == {"other": True}
    assert _read_json(account)["plugins"] == {"other": {"enabled": True}}
    assert _read_json(account)["local"] == "keep"
    if connector_present:
        assert _read_json(catalog)["plugins"] == [{"name": "other"}]
        assert not (connector / "connectors" / "mindie-agent").exists()
        stale = _read_json(account)
        stale["plugins"][connector_id] = {"enabled": True}
        _write_json(account, stale)
        assert driver.verify_readonly(driver.detect()).status == "misconfigured"
        assert driver.uninstall(driver.detect()).verified
        assert driver.verify_readonly(driver.detect()).status == "not_installed"


@pytest.mark.tier1
def test_antigravity_236_bundle_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    root = tmp_path / "agy"
    monkeypatch.setenv("AGY_CONFIG_DIR", str(root))
    global_path = _write_json(root / "mcp_config.json", {"mcpServers": {"custom": {"command": "echo"}}})
    original = global_path.read_bytes()
    driver = hosts.AntigravityHostInstaller()
    assert _apply(driver, tmp_path).verified
    bundle = root / "plugins" / "mindie-agent"
    manifest = _read_json(bundle / "plugin.json")
    assert set(manifest) == {"name", "version", "description", "logo", "author", "homepage", "repository"}
    assert manifest["logo"] == "assets/logo.svg" and (bundle / manifest["logo"]).is_file()
    server = _read_json(bundle / "mcp_config.json")["mcpServers"]["mindie-agent"]
    assert set(server) == {"command", "args", "env", "timeoutSeconds"}
    assert server["timeoutSeconds"] == 660
    assert global_path.read_bytes() == original
    assert not (root / "skills").exists()
    assert driver.verify_readonly(driver.detect()).status == "healthy"
    _write_json(global_path, {"mcpServers": {"custom": {"command": "echo"}, "mindie-agent": {"command": "old"}}})
    assert driver.uninstall(driver.detect()).verified
    assert driver.verify_readonly(driver.detect()).status == "not_installed"
    assert _read_json(global_path) == json.loads(original)


@pytest.mark.tier0
@pytest.mark.parametrize("platform", [PlatformKind.WIN32, PlatformKind.WSL2, PlatformKind.DARWIN])
def test_opencode_v2_config_precedence(tmp_path, monkeypatch, platform):
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    driver = hosts.OpenCodeHostInstaller(platform_kind=platform)
    assert driver._config_dir() == tmp_path / ".config" / "opencode"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert driver._config_dir() == tmp_path / "xdg" / "opencode"
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "explicit"))
    assert driver._config_dir() == tmp_path / "explicit"


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="POSIX OMP executable and symlink fixture")
def test_omp_home_and_partial_link_rollback(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OMP_HOME", raising=False)
    root = tmp_path / ".omp"
    (root / "agent").mkdir(parents=True)
    driver = hosts.OmpHostInstaller(platform_kind=PlatformKind.WSL2)
    assert driver._config_dir() == root
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    lock = root / "plugins" / "omp-plugins.lock.json"
    link = root / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"

    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    omp = binary_dir / "omp"
    omp.write_text(
        "#!/bin/sh\n"
        f"""exec "{sys.executable}" - "$@" <<'PYTHON'\n"""
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"assert Path(os.environ['OMP_HOME']) == Path({str(root)!r})\n"
        "assert sys.argv[1:3] == ['plugin', 'link']\n"
        "assert (Path(sys.argv[3]) / '.mcp.json').is_file()\n"
        f"lock = Path({str(lock)!r})\n"
        f"link = Path({str(link)!r})\n"
        "link.parent.mkdir(parents=True, exist_ok=True)\n"
        "lock.write_text(json.dumps({'dependencies': {'unrelated': '1.0.0'}}))\n"
        f"link.symlink_to(Path({str(tmp_path / 'missing')!r}), target_is_directory=True)\n"
        "PYTHON\n",
        encoding="utf-8",
    )
    omp.chmod(0o755)
    monkeypatch.setenv("PATH", str(binary_dir))
    receipt = _apply(driver, tmp_path)
    assert receipt.outcome is OutcomeState.FAILED
    assert "not confirmed after link" in receipt.message
    assert not lock.exists() and not os.path.lexists(link)
    assert (root / "agent").is_dir()


@pytest.mark.tier1
def test_win_wrappers_and_posix_no_site(tmp_path):
    base = tmp_path / "data with spaces"
    python = tmp_path / "signed python.exe"
    python.write_bytes(b"MZ")
    result = shim.write_shim_and_wrapper(data_home=base, signed_python=python, platform_kind=PlatformKind.WIN32)
    assert result.line_count <= 55
    for name in ("mindie", "mindie-agent"):
        cmd = (base / "bin" / f"{name}.cmd").read_bytes()
        assert cmd.decode("ascii").splitlines()[-1].startswith("(goto) 2>nul & ")
        shell = (base / "bin" / name).read_bytes()
        assert shell.count(b"\n") == 3 and b"\r" not in shell
        assert b" -S " in shell and b"../current/mindie_shim.py" in shell
    removed = installer.uninstall_mindie_agent(
        installer.UninstallOptions(data_home=base, config_home=tmp_path / "cfg", platform_kind=PlatformKind.WIN32),
        host_installers=[],
    )
    assert removed.outcome is OutcomeState.SUCCEEDED
    assert not any((base / "bin" / name).exists() for name in ("mindie", "mindie-agent", "mindie.cmd", "mindie-agent.cmd"))
    posix = shim.render_cli_wrapper(signed_python=Path(sys.executable), platform_kind=PlatformKind.WSL2)
    assert b" -S " in posix
