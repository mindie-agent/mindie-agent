# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native host contract tests for P1-10 (DSH), P1-11 (OpenCode), P1-12 (Codex), and P2-3 (OMP)."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import doctor, hosts, plugins_gen, shim
from mindie_agent.install.api import HostDetection


def _make_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o755)
    return path


def _collect_ids(obj: object) -> list[str]:
    ids: list[str] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("id"), str):
            ids.append(obj["id"])
        for val in obj.values():
            ids.extend(_collect_ids(val))
    elif isinstance(obj, list):
        for item in obj:
            ids.extend(_collect_ids(item))
    return ids


# ---------------------------------------------------------------------------
# P1-10: DSH 0.2.0-rc.2 top-level YAML array migration & strict verification
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_p1_10_dsh_merge_migrates_top_level_mapping_to_array_idempotently() -> None:
    """Legacy top-level mapping `plugins:` / `insert:` migrates deterministically to a top-level YAML array."""
    ssot = plugins_gen.load_ssot()
    patch_body = plugins_gen._render_dsh_cordis_patch_yml(ssot, ssot.hosts["dsh"])

    legacy_mapping = (
        "plugins:\n"
        "  - id: user-plugin-a\n"
        "    name: '@user/a'\n"
        "    config:\n"
        '      expr: !!js "1 + 2"\n'
        "insert:\n"
        "  - id: user-plugin-b\n"
        "    name: '@user/b'\n"
    )
    merged = hosts._merge_dsh_profile_patch(legacy_mapping, patch_body)
    parsed = hosts._load_dsh_cordis_yaml(merged)
    assert isinstance(parsed, list), f"Expected top-level YAML array, got {type(parsed).__name__}"
    assert "!!js" in merged
    ids = _collect_ids(parsed)
    assert "user-plugin-a" in ids
    assert "user-plugin-b" in ids
    assert ids.count("mindie-agent-skill") == 1
    assert ids.count("mindie-agent-host") == 1

    # Re-merging must stay top-level array and strictly idempotent.
    merged_twice = hosts._merge_dsh_profile_patch(merged, patch_body)
    parsed_twice = hosts._load_dsh_cordis_yaml(merged_twice)
    assert isinstance(parsed_twice, list)
    ids_twice = _collect_ids(parsed_twice)
    assert "user-plugin-a" in ids_twice and "user-plugin-b" in ids_twice
    assert ids_twice.count("mindie-agent-skill") == 1
    assert ids_twice.count("mindie-agent-host") == 1

    # Unsupported non-patch mapping keys must fail loudly instead of emitting invalid schema.
    with pytest.raises(PreconditionError) as exc_info:
        hosts._merge_dsh_profile_patch("unrelated_key: 123\n", patch_body)
    assert exc_info.value.error_code == "HOST_CONFIG_CORRUPT"


@pytest.mark.tier1
def test_p1_10_dsh_apply_verify_and_uninstall_enforce_array_and_no_silent_catch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DshHostInstaller migrates legacy maps, rejects dict YAML / broken URI / silent catch, and keeps stock not_installed."""
    dsh_home = tmp_path / "dsh_home"
    data_home = tmp_path / "data_dsh"
    prof_patch = dsh_home / "profiles" / "headless" / "cordis.patch.yml"
    prof_patch.parent.mkdir(parents=True, exist_ok=True)
    prof_patch.write_text(
        "plugins:\n  - id: corp-tool\n    name: '@corp/tool'\n",
        encoding="utf-8",
    )
    root_patch = dsh_home / "cordis.patch.yml"
    root_mapping = "plugins:\n  root-tool:\n    name: '@corp/root'\n    enabled: true\n"
    root_patch.write_text(root_mapping, encoding="utf-8")
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    monkeypatch.delenv("DSH_PROFILE", raising=False)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.DshHostInstaller()
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True, rcpt.message

    parsed_prof = hosts._load_dsh_cordis_yaml(prof_patch.read_text(encoding="utf-8"))
    assert isinstance(parsed_prof, list)
    assert "corp-tool" in _collect_ids(parsed_prof)
    det = drv.detect()
    assert drv.verify_readonly(det).status == "healthy"
    root_array = root_patch.read_text(encoding="utf-8")
    root_doc = hosts._load_dsh_cordis_yaml(root_array)
    assert isinstance(root_doc, list)
    assert "root-tool" in _collect_ids(root_doc)
    assert {"id": "root-tool", "name": "@corp/root", "config": {"enabled": True}} in root_doc[0]["insert"]
    root_patch.write_text(root_mapping, encoding="utf-8")
    assert drv.verify_readonly(det).status == "misconfigured"
    root_patch.write_text(root_array, encoding="utf-8")

    # Negative 1: top-level YAML dict (even containing insert entries) must be rejected as misconfigured.
    valid_prof_txt = prof_patch.read_text(encoding="utf-8")
    entry_uri = (dsh_home / "plugins" / "mindie-agent" / "index.mjs").resolve().as_uri()
    prof_patch.write_text(
        "insert:\n"
        "  - id: mindie-agent-skill\n"
        '    name: "@deepseek-ai/dsh-skill-filesystem"\n'
        "    config:\n"
        "      watch: false\n"
        "  - id: mindie-agent-host\n"
        f'    name: "{entry_uri}"\n',
        encoding="utf-8",
    )
    bad_dict = drv.verify_readonly(det)
    assert bad_dict.status == "misconfigured"
    assert "array" in bad_dict.details.lower()

    # Negative 2: broken file:// URI in mindie-agent-host.name must fail verification.
    missing_uri = (dsh_home / "plugins" / "mindie-agent" / "nonexistent.mjs").resolve().as_uri()
    prof_patch.write_text(
        "- insert:\n"
        "    - id: mindie-agent-skill\n"
        '      name: "@deepseek-ai/dsh-skill-filesystem"\n'
        "      config:\n"
        "        watch: false\n"
        "    - id: mindie-agent-host\n"
        f'      name: "{missing_uri}"\n',
        encoding="utf-8",
    )
    assert drv.verify_readonly(det).status == "misconfigured"

    # A second valid entry is still a different registration and must not supply a refresh surface.
    alternate = dsh_home / "plugins" / "mindie-agent" / "alternate.mjs"
    shutil.copyfile(dsh_home / "plugins" / "mindie-agent" / "index.mjs", alternate)
    redirected = valid_prof_txt.replace(entry_uri, alternate.resolve().as_uri())
    assert redirected != valid_prof_txt
    prof_patch.write_text(redirected, encoding="utf-8")
    assert drv.verify_readonly(det).status == "misconfigured"
    with pytest.raises(PreconditionError) as unverified:
        hosts.read_registered_surface(det, data_home=data_home)
    assert unverified.value.error_code == "HOST_REGISTRATION_UNVERIFIED"

    # Negative 3: silent catch swallow in index.mjs must fail verification.
    prof_patch.write_text(valid_prof_txt, encoding="utf-8")
    entry_path = dsh_home / "plugins" / "mindie-agent" / "index.mjs"
    orig_entry = entry_path.read_text(encoding="utf-8")
    entry_path.write_text(
        'export async function apply(ctx) { try { await import("@deepseek-ai/dsh-mcp-client"); } catch { return; } }\n',
        encoding="utf-8",
    )
    bad_catch = drv.verify_readonly(det)
    assert bad_catch.status == "misconfigured"
    assert "swallow" in bad_catch.details.lower()

    # Restore valid index.mjs and confirm uninstall leaves valid array preserving corp-tool.
    entry_path.write_text(orig_entry, encoding="utf-8")
    assert drv.verify_readonly(det).status == "healthy"
    un_rcpt = drv.uninstall(det)
    assert un_rcpt.outcome is OutcomeState.SUCCEEDED
    after_un = yaml.safe_load(prof_patch.read_text(encoding="utf-8"))
    assert isinstance(after_un, list)
    assert _collect_ids(after_un) == ["corp-tool"]
    assert drv.verify_readonly(det).status == "not_installed"


# ---------------------------------------------------------------------------
# P1-11: OpenCode V2 native config & contract verification
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1_11_opencode_v2_native_config_upgrade_and_uninstall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenCode V2 emits clean `mcp.servers` + `plugins` and preserves user entries."""
    oc_home = tmp_path / "oc_v2"
    data_home = tmp_path / "data_oc_v2"
    bin_dir = tmp_path / "oc_v2_bin"
    _make_exec(
        bin_dir / "opencode",
        f"#!{sys.executable}\nimport sys\nif '--version' in sys.argv: print('v2.4.3'); sys.exit(0)\nsys.exit(0)\n",
    )
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(oc_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("PATH", str(bin_dir))

    oc_home.mkdir(parents=True, exist_ok=True)
    cfg_path = oc_home / "opencode.json"
    cfg_path.write_text(
        json.dumps(
            {
                "plugins": ["/opt/user-v2-plugin", str(oc_home / "plugins" / "mindie-agent" / "index.mjs")],
                "mcp": {
                    "servers": {"user-v2-srv": {"type": "local", "command": ["/bin/true"]}},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.OpenCodeHostInstaller()
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True, rcpt.message

    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    bundle_str = str(oc_home / "plugins" / "mindie-agent")
    assert "/opt/user-v2-plugin" in doc["plugins"]
    assert bundle_str in doc["plugins"]
    assert not any(str(p).endswith("index.mjs") for p in doc["plugins"])
    assert "user-v2-srv" in doc["mcp"]["servers"]
    srv = doc["mcp"]["servers"]["mindie-agent"]
    assert srv["type"] == "local"
    assert srv["command"] == list(plan.mcp_command)
    assert srv["enabled"] is True
    assert srv["timeout"] == hosts.EXPECTED_TOOL_TIMEOUT_MS
    assert drv.verify_readonly(drv.detect()).status == "healthy"

    # Uninstall removes MindIE from plugins and mcp.servers while keeping user entries intact.
    un_rcpt = drv.uninstall(drv.detect())
    assert un_rcpt.outcome is OutcomeState.SUCCEEDED
    after = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert after["plugins"] == ["/opt/user-v2-plugin"]
    assert "user-v2-srv" in after["mcp"]["servers"]
    assert "mindie-agent" not in after["mcp"]["servers"]
    assert drv.verify_readonly(drv.detect()).status == "not_installed"


@pytest.mark.tier1
def test_p1_11_opencode_verify_rejects_missing_and_mismatched_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenCode V2 readonly verifier rejects missing opencode.json, missing plugins, and missing package.json."""
    oc_home = tmp_path / "oc_bad"
    data_home = tmp_path / "data_oc_bad"
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(oc_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.OpenCodeHostInstaller()
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert drv.apply(plan, deadline=Deadline.from_timeout(15.0)).outcome is OutcomeState.SUCCEEDED
    det = drv.detect()
    cfg_path = oc_home / "opencode.json"
    valid_v2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    v2_srv = valid_v2["mcp"]["servers"]["mindie-agent"]

    # 1. Missing opencode.json -> misconfigured.
    cfg_path.unlink()
    assert drv.verify_readonly(det).status == "misconfigured"

    # 2. V2 mcp.servers without plugins entry -> misconfigured.
    cfg_path.write_text(
        json.dumps({"mcp": {"servers": {"mindie-agent": v2_srv}}}),
        encoding="utf-8",
    )
    assert drv.verify_readonly(det).status == "misconfigured"

    # 3. V2 config with missing package.json -> misconfigured.
    cfg_path.write_text(json.dumps(valid_v2), encoding="utf-8")
    det_v2 = HostDetection("oc", True, None, oc_home, "2.4.3")
    pkg_path = oc_home / "plugins" / "mindie-agent" / "package.json"
    pkg_backup = pkg_path.read_text(encoding="utf-8")
    pkg_path.unlink()
    assert drv.verify_readonly(det_v2).status == "misconfigured"
    pkg_path.write_text(pkg_backup, encoding="utf-8")
    assert drv.verify_readonly(det_v2).status == "healthy"


# ---------------------------------------------------------------------------
# P1-12: Codex 0.172.0 native $CODEX_HOME/hooks.json registration & verification
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1_12_codex_native_hooks_json_register_preserve_user_hooks_and_uninstall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex registers Option A Interrupt hook in `$CODEX_HOME/hooks.json`, preserves user hooks, and keeps ssot untouched."""
    codex_home = tmp_path / "codex_home"
    data_home = tmp_path / "data_codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))

    # Plant pre-existing user config.toml & user hooks.json (other event + user Interrupt hook).
    (codex_home / "config.toml").write_text(
        'model = "gpt-5"\n\n[mcp_servers.user_tool]\ncommand = "/bin/echo"\n',
        encoding="utf-8",
    )
    user_hooks_init = {
        "$schema": "https://example.invalid/codex-hooks.schema.json",
        "hooks": {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo pre"}]}],
            "Interrupt": [{"matcher": "user", "hooks": [{"type": "command", "command": "echo user-int"}]}],
        },
    }
    hooks_path = codex_home / "hooks.json"
    hooks_path.write_text(json.dumps(user_hooks_init, indent=2) + "\n", encoding="utf-8")

    # Stock user config + user hooks without MindIE must report not_installed.
    drv = hosts.CodexHostInstaller()
    assert drv.verify_readonly(drv.detect()).status == "not_installed"

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert plan.hooks_count == 1
    assert hooks_path in plan.target_paths

    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True, rcpt.message
    assert drv.verify_readonly(drv.detect()).status == "healthy"

    # Re-applying is strictly idempotent (still exactly 1 mindie_interrupt hook).
    rcpt2 = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt2.outcome is OutcomeState.SUCCEEDED and rcpt2.verified is True, rcpt2.message

    merged_hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert merged_hooks["$schema"] == user_hooks_init["$schema"]
    assert merged_hooks["hooks"]["PreToolUse"] == user_hooks_init["hooks"]["PreToolUse"]
    interrupt_groups = merged_hooks["hooks"]["Interrupt"]
    assert interrupt_groups[0] == user_hooks_init["hooks"]["Interrupt"][0]
    mindie_entries = [
        entry
        for grp in interrupt_groups
        for entry in grp["hooks"]
        if entry.get("tool") == "mindie_interrupt"
    ]
    assert mindie_entries == [
        {
            "type": "mcp_tool",
            "server": "mindie_agent",
            "tool": "mindie_interrupt",
            "arguments": {"turn_id": "${turn_id}"},
            "timeout": 3,
        }
    ]
    # ssot.yaml contract untouched for untouched integration tests.
    ssot = plugins_gen.load_ssot()
    assert ssot.hosts["codex"].hooks[0].server == "mindie-agent"

    # Uninstall strips only MindIE hook and preserves all user hooks + user config.toml.
    un_rcpt = drv.uninstall(drv.detect())
    assert un_rcpt.outcome is OutcomeState.SUCCEEDED
    after_hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert after_hooks == user_hooks_init
    assert "[mcp_servers.user_tool]" in (codex_home / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.mindie_agent]" not in (codex_home / "config.toml").read_text(encoding="utf-8")

    # Fresh install (no user hooks) followed by uninstall removes hooks.json cleanly.
    fresh_home = tmp_path / "codex_fresh"
    monkeypatch.setenv("CODEX_HOME", str(fresh_home))
    plan_f = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert drv.apply(plan_f, deadline=Deadline.from_timeout(15.0)).outcome is OutcomeState.SUCCEEDED
    assert (fresh_home / "hooks.json").is_file()
    assert drv.uninstall(drv.detect()).outcome is OutcomeState.SUCCEEDED
    assert not (fresh_home / "hooks.json").exists()


@pytest.mark.tier1
def test_p1_12_codex_verify_rejects_missing_mismatched_and_legacy_native_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex readonly verifier checks `$CODEX_HOME/hooks.json` against actual `[mcp_servers.<key>]`."""
    codex_home = tmp_path / "codex_bad"
    data_home = tmp_path / "data_codex_bad"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.CodexHostInstaller()
    plan = drv.plan(drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert drv.apply(plan, deadline=Deadline.from_timeout(15.0)).outcome is OutcomeState.SUCCEEDED
    det = drv.detect()
    hooks_path = codex_home / "hooks.json"
    orig_hooks = hooks_path.read_text(encoding="utf-8")

    # 1. Missing $CODEX_HOME/hooks.json -> misconfigured.
    hooks_path.unlink()
    assert drv.verify_readonly(det).status == "misconfigured"

    # 2. Server mismatch ("mindie-agent" instead of config.toml key "mindie_agent") -> misconfigured.
    hooks_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "Interrupt": [
                        {
                            "hooks": [
                                {
                                    "type": "mcp_tool",
                                    "server": "mindie-agent",
                                    "tool": "mindie_interrupt",
                                    "arguments": {"turn_id": "${turn_id}"},
                                    "timeout": 3,
                                }
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    bad_srv = drv.verify_readonly(det)
    assert bad_srv.status == "misconfigured" and "mindie_agent" in bad_srv.details

    # 3. Legacy flat list format -> misconfigured.
    hooks_path.write_text(
        json.dumps(
            {
                "hooks": [
                    {
                        "event": "Interrupt",
                        "type": "mcp_tool",
                        "server": "mindie_agent",
                        "tool": "mindie_interrupt",
                        "timeout": 3,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert drv.verify_readonly(det).status == "misconfigured"

    # 4. Missing arguments.turn_id -> misconfigured.
    hooks_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "Interrupt": [
                        {
                            "hooks": [
                                {
                                    "type": "mcp_tool",
                                    "server": "mindie_agent",
                                    "tool": "mindie_interrupt",
                                    "timeout": 3,
                                }
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert drv.verify_readonly(det).status == "misconfigured"

    # Restoring valid native hooks.json returns healthy.
    hooks_path.write_text(orig_hooks, encoding="utf-8")
    assert drv.verify_readonly(det).status == "healthy"


# ---------------------------------------------------------------------------
# P2-3: OMP strict symlink target & extension entry readability verification
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink link-state verification")
def test_p2_3_omp_rejects_dangling_mismatched_and_unreadable_links(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMP verification strictly resolves node_modules link, rejects dangling/mismatched/unreadable entries."""
    omp_home = tmp_path / "omp_home"
    data_home = tmp_path / "data_omp"
    omp_bin_dir = tmp_path / "omp_bin"
    monkeypatch.setenv("OMP_HOME", str(omp_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("PATH", str(omp_bin_dir))

    _make_exec(
        omp_bin_dir / "omp",
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["plugin", "link"] and len(args) == 3:
    nm = Path(os.environ["OMP_HOME"]) / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"
    nm.parent.mkdir(parents=True, exist_ok=True)
    if nm.exists() or nm.is_symlink():
        nm.unlink()
    nm.symlink_to(Path(args[2]).resolve())
    pkg = Path(os.environ["OMP_HOME"]) / "plugins" / "package.json"
    pkg.write_text(json.dumps({{"dependencies": {{"@mindie-agent/omp-plugin": "file:" + args[2]}}}}))
    pkg.with_name("omp-plugins.lock.json").write_text(json.dumps({{"plugins": {{
        "@mindie-agent/omp-plugin": {{"version": "0.2.0", "enabledFeatures": None, "enabled": True}}
    }}}}))

    sys.exit(0)
sys.exit(2)
""",
    )

    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.OmpHostInstaller()
    det = drv.detect()
    plan = drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True, rcpt.message
    assert drv.verify_readonly(det).status == "healthy"

    plugin_dir = data_home / "plugins" / "omp"
    nm_link = omp_home / "plugins" / "node_modules" / "@mindie-agent" / "omp-plugin"
    assert nm_link.is_symlink()

    # A genuine native lock row cannot mask a broken node_modules link.
    nm_link.unlink()
    nm_link.symlink_to(tmp_path / "deleted_target_dir")
    ok_dang, _p, det_dang = hosts._verify_omp_link_state(omp_home, plugin_dir)
    assert ok_dang is False and "dangling" in det_dang.lower()
    health_dang = drv.verify_readonly(det)
    assert health_dang.status == "misconfigured", f"Dangling OMP link falsely passed: {health_dang}"

    lock_path = omp_home / "plugins" / "omp-plugins.lock.json"
    valid_lock = lock_path.read_bytes()

    # 3. Symlink pointing to a DIFFERENT directory (wrong target) -> misconfigured!
    wrong_dir = tmp_path / "wrong_plugin_dir"
    shutil.copytree(plugin_dir, wrong_dir)
    nm_link.unlink()
    nm_link.symlink_to(wrong_dir.resolve())
    ok_wrong, _p2, det_wrong = hosts._verify_omp_link_state(omp_home, plugin_dir)
    assert ok_wrong is False and "mismatch" in det_wrong.lower()
    assert drv.verify_readonly(det).status == "misconfigured"

    # 4. Valid target symlink, but extension entry index.ts is missing -> misconfigured!
    nm_link.unlink()
    nm_link.symlink_to(plugin_dir.resolve())
    index_ts = plugin_dir / "index.ts"
    orig_index = index_ts.read_text(encoding="utf-8")
    index_ts.unlink()
    assert drv.verify_readonly(det).status == "misconfigured"

    # 5. Extension entry symlink escaping plugin_dir -> misconfigured!
    outside_ts = tmp_path / "outside.ts"
    outside_ts.write_text("export default {};\n", encoding="utf-8")
    index_ts.symlink_to(outside_ts)
    assert drv.verify_readonly(det).status == "misconfigured"
    index_ts.unlink()

    # 6. Unreadable extension entry (chmod 0o000 when non-root) -> misconfigured!
    index_ts.write_text(orig_index, encoding="utf-8")
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        index_ts.chmod(0o000)
        try:
            assert drv.verify_readonly(det).status == "misconfigured"
        finally:
            index_ts.chmod(0o644)

    # Restore valid state -> healthy again!
    assert drv.verify_readonly(det).status == "healthy"

    pkg_path = omp_home / "plugins" / "package.json"
    pkg_path.write_text(json.dumps({"dependencies": {"@mindie-agent/omp-plugin": "file:" + str(wrong_dir)}}))
    assert drv.verify_readonly(det).status == "misconfigured"
    pkg_path.unlink()
    assert drv.verify_readonly(det).status == "healthy"

    for overrides in ({"version": "9.9.9"}, {"enabled": False}, {"source": str(wrong_dir)}):
        lock = json.loads(valid_lock)
        lock["plugins"]["@mindie-agent/omp-plugin"].update(overrides)
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        assert drv.verify_readonly(det).status == "misconfigured"
    lock_path.unlink()
    assert drv.verify_readonly(det).status == "misconfigured"
    lock_path.write_bytes(valid_lock)
    nm_link.unlink()
    nm_link.mkdir()
    assert drv.verify_readonly(det).status == "misconfigured"
    nm_link.rmdir()
    nm_link.symlink_to(plugin_dir)
    assert drv.verify_readonly(det).status == "healthy"



@pytest.mark.tier1
def test_p1_10_dsh_deployed_index_mjs_propagates_errors_and_returns_void(tmp_path: Path) -> None:
    """Smoke-check deployed DSH index.mjs: returns undefined on success and throws on import/attach error."""
    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js is required for the DSH JavaScript runtime contract")
    bundle = plugins_gen.compile_host_plugin("dsh")
    entry = tmp_path / "index.mjs"
    entry.write_text(bundle["index.mjs"], encoding="utf-8")
    client = tmp_path / "client.mjs"
    client.write_text("export function apply() {}\n", encoding="utf-8")
    probe = (
        f"const mod = await import({json.dumps(entry.resolve().as_uri())});\n"
        f"const clientUrl = {json.dumps(client.resolve().as_uri())};\n"
        "let importThrew = false;\n"
        "try {\n"
        f"  await mod.apply({{ logger: console }}, {{ mcpPluginUrl: {json.dumps((tmp_path / 'missing.mjs').as_uri())} }});\n"
        "} catch { importThrew = true; }\n"
        "let attachThrew = false;\n"
        "try {\n"
        "  await mod.apply({\n"
        "    logger: console,\n"
        "    agents: { list: () => [{ session: { id: 's1' }, ctx: { plugin: async () => { throw new Error('boom'); } } }] },\n"
        "  }, { mcpPluginUrl: clientUrl });\n"
        "} catch { attachThrew = true; }\n"
        "const result = await mod.apply({}, { mcpPluginUrl: clientUrl });\n"
        "console.log(JSON.stringify({ importThrew, attachThrew, returnedVoid: result === undefined }));\n"
    )
    proc = run_owned(ProcessSpec((node_bin, "--input-type=module", "-e", probe), Deadline.from_timeout(10)))
    assert proc.exit_code == ExitCode.OK, proc.stderr
    assert json.loads(proc.stdout) == {"importThrew": True, "attachThrew": True, "returnedVoid": True}


@pytest.mark.tier1
@pytest.mark.parametrize("damage", ["missing-executable", "missing-shim", "wrong-host", "detached-manifest"])
def test_kimi_native_health_requires_launcher_and_registration(tmp_path: Path, monkeypatch, damage: str) -> None:
    data, config = tmp_path / "data", tmp_path / "kimi"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data))
    monkeypatch.setenv("KIMI_CODE_HOME", str(config))
    launcher = shim.write_shim_and_wrapper(data_home=data)
    kimi = hosts.KimiHostInstaller()
    plan = kimi.plan(kimi.detect(), shim_path=launcher.shim_path, signed_python=launcher.signed_python)
    receipt = kimi.apply(plan, deadline=Deadline.from_timeout(10.0))
    assert receipt.verified and receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    assert kimi.verify_readonly(kimi.detect()).status == "healthy"
    assert hosts.read_registered_surface(kimi.detect(), data_home=data) == "all"

    native = config / "mcp.json"
    manifest = data / "plugins" / "kimi" / "kimi.plugin.json"
    assert manifest.is_file()
    if damage == "detached-manifest":
        shutil.rmtree(config)
    else:
        doc = json.loads(native.read_text(encoding="utf-8"))
        server = doc["mcpServers"]["mindie-agent"]
        if damage == "missing-executable":
            server["command"] = str(tmp_path / "missing-python")
        elif damage == "missing-shim":
            server["args"][3] = str(tmp_path / "different-entry.py")
        else:
            server["args"][-1:] = ["other", "kimi"]
        native.write_text(json.dumps(doc), encoding="utf-8")

    report = doctor.run_doctor_checks(data_home=data, host_installers=[kimi, hosts.OpenCodeHostInstaller()])
    check = next(item for item in report.checks if item.name == "hosts")
    assert check.status == "fail" and check.error_code == "HOST_MISCONFIGURED"
    assert "Not installed: oc" in check.details and "Unhealthy: kimi:misconfigured" in check.details
    assert not report.ok
    with pytest.raises(PreconditionError) as exc:
        hosts.read_registered_surface(kimi.detect(), data_home=data)
    assert exc.value.error_code == "HOST_REGISTRATION_UNVERIFIED"

@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable fixture")
def test_claude_reconciles_loose_registration_through_native_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tmp_path / "claude"
    data = tmp_path / "data"
    binary = _make_exec(tmp_path / "bin" / "claude", f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path

cfg = Path(os.environ["CLAUDE_CONFIG_DIR"])
registry = cfg / "plugins"
known = registry / "known_marketplaces.json"
installed = registry / "installed_plugins.json"
settings = cfg / "settings.json"
cache = registry / "cache/mindie-agent-marketplace/mindie-agent/0.2.0"
name = "mindie-agent-marketplace"
identity = "mindie-agent@" + name
args = sys.argv[1:]
with (cfg / "operations").open("a") as log:
    print(" ".join(args), file=log)
if args[:2] == ["plugin", "validate"]:
    bundle = Path(args[2])
    assert json.loads((bundle / ".claude-plugin/marketplace.json").read_text())["owner"]["name"] == "Ascend MindIE"
elif args[:3] == ["plugin", "marketplace", "add"]:
    known.write_text(json.dumps({{name: {{"source": {{"source": "directory", "path": args[3]}}}}}}))
elif args == ["plugin", "install", "--scope", "user", identity]:
    source = Path(json.loads(known.read_text())[name]["source"]["path"])
    shutil.copytree(source, cache, dirs_exist_ok=True)
    installed.write_text(json.dumps({{"version": 2, "plugins": {{identity: [
        {{"scope": "user", "version": "0.2.0", "installPath": str(cache)}}
    ]}}}}))
    settings.write_text(json.dumps({{"enabledPlugins": {{identity: True}}}}))
elif args == ["plugin", "list", "--json"]:
    print(json.dumps([{{"id": identity, "version": "0.2.0", "scope": "user", "enabled": True}}]))
elif args == ["plugin", "uninstall", "--scope", "user", identity]:
    installed.write_text('{{"version": 2, "plugins": {{}}}}')
    settings.write_text('{{"enabledPlugins": {{}}}}')
elif args == ["plugin", "marketplace", "remove", name]:
    known.unlink()
else:
    sys.exit(2)
""")
    monkeypatch.setenv("PATH", str(binary.parent))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data))
    for name in ("mindie-agent", "mindie-optimize", "mindie-workflows", "unrelated"):
        skill = cfg / "skills" / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(name, encoding="utf-8")
    loose_mcp = cfg / ".claude.json"
    loose_mcp.write_text('{"mcpServers":{"mindie-agent":{},"unrelated":{}}}', encoding="utf-8")

    driver = hosts.ClaudeCodeHostInstaller()
    launcher = shim.write_shim_and_wrapper(data_home=data)
    detection = driver.detect()
    plan = driver.plan(detection, shim_path=launcher.shim_path, signed_python=launcher.signed_python)
    for _ in range(2):
        receipt = driver.apply(plan, deadline=Deadline.from_timeout(10))
        assert receipt.verified and receipt.native_discovery == "verified", receipt.message
    operations = (cfg / "operations").read_text().splitlines()
    assert sum(line.startswith("plugin validate ") for line in operations) == 2
    assert sum(line.startswith("plugin marketplace add ") for line in operations) == 1
    assert sum(line.startswith("plugin install --scope user ") for line in operations) == 1
    assert list((cfg / "skills").iterdir()) == [cfg / "skills" / "unrelated"]
    assert json.loads(loose_mcp.read_text())["mcpServers"] == {"unrelated": {}}
    assert hosts.read_registered_surface(detection, data_home=data) == "all"
    cache = cfg / "plugins/cache/mindie-agent-marketplace/mindie-agent/0.2.0/.mcp.json"
    tampered = json.loads(cache.read_text())
    tampered["mcpServers"]["mindie-agent"]["command"] = "/opt/mindie/runtime/runtimes/slot-1/python"
    cache.write_text(json.dumps(tampered), encoding="utf-8")
    assert driver.verify_readonly(detection).status == "stale_pointer"

    unrelated_cache = cfg / "plugins/cache/another-marketplace/other-plugin/1/.mcp.json"
    unrelated_cache.parent.mkdir(parents=True)
    unrelated_cache.write_text("{}", encoding="utf-8")
    assert driver.uninstall(detection).outcome is OutcomeState.SUCCEEDED
    assert not cache.parent.parent.exists()
    assert not (cfg / "plugins/known_marketplaces.json").exists()
    assert json.loads((cfg / "plugins/installed_plugins.json").read_text())["plugins"] == {}
    assert json.loads((cfg / "settings.json").read_text())["enabledPlugins"] == {}
    assert unrelated_cache.read_text(encoding="utf-8") == "{}"
    assert driver.verify_readonly(detection).status == "not_installed"
    assert json.loads(loose_mcp.read_text())["mcpServers"] == {"unrelated": {}}
    assert (cfg / "skills/unrelated/SKILL.md").is_file()


@pytest.mark.tier0
@pytest.mark.parametrize(("host_id", "app"), [("agy", "Antigravity.app"), ("wb", "WorkBuddy.app")])
def test_macos_host_discovery_uses_info_plist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_id: str, app: str,
) -> None:
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PATH", str(bin_dir))
    contents = home / "Applications" / app / "Contents"
    executable = _make_exec(contents / "MacOS" / "Native App", "#!/bin/sh\nexit 0\n")
    (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": executable.name}))
    assert hosts.get_host_installer(host_id, platform_kind=PlatformKind.DARWIN).detect().binary_path == executable
