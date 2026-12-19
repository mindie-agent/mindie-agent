# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for install/{updater,shim,hosts}.py."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline, ExitCode, LockContentionError, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import hosts as h
from mindie_agent.install import shim
from mindie_agent.install import updater as u

from .test_install_and_updater import _build_synthetic_wheel


@pytest.mark.tier1
def test_w3_updater_backoff_and_downgrade_guard(tmp_path: Path) -> None:
    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    state = u.UpdateState(1000.0, 0.0, 1, 4600.0, None, None, "offline")
    u.write_update_state(state, cache_home=cache_home)
    saved = u.read_update_state(cache_home=cache_home)
    assert saved == state
    assert not u.should_check_for_update(saved, now_epoch=4599.0)
    assert u.should_check_for_update(saved, now_epoch=4600.0)

    new_wheels = tmp_path / "new"
    old_wheels = tmp_path / "old"
    _build_synthetic_wheel(new_wheels, "2.0.0")
    _build_synthetic_wheel(old_wheels, "1.0.0")
    initial = u.apply_update(
        data_home=data_home, wheelhouse_dir=new_wheels, channel_revision=8,
        no_uv=True, airgap=True, skip_corpora=True, refresh_hosts=False,
    )
    assert initial.outcome is OutcomeState.SUCCEEDED, initial
    runtime = data_home / "runtime"
    pointer = runtime / "pointers.json"
    prior = pointer.read_bytes()
    options = dict(
        data_home=data_home, wheelhouse_dir=old_wheels, channel_revision=9, allow_same_version=True,
        no_uv=True, airgap=True, skip_corpora=True, refresh_hosts=False,
    )
    lockfile = runtime / "update.lock"
    with FileLock(lockfile), pytest.raises(LockContentionError) as held:
        u.apply_update(**options)
    assert held.value.exit_code == ExitCode.LOCK_DEFERRED and lockfile.is_file()

    res = u.apply_update(**options)
    assert res.outcome is OutcomeState.FAILED and res.error_code == "DOWNGRADE_FORBIDDEN"
    assert res.exit_code is ExitCode.PRECONDITION_DENIED and res.probe is None
    assert "from 2.0.0 (rev 8) to 1.0.0 (rev 9)" in res.message
    assert pointer.read_bytes() == prior
    assert {p.name for p in (runtime / "runtimes").iterdir()} == {initial.slot_id}


@pytest.mark.tier1
def test_w3_shim_custom_data_home_and_isolated_flag(tmp_path: Path) -> None:
    src = shim.render_shim_source()
    assert len(src.splitlines()) < 50
    data_home = tmp_path / "custom data"
    shim_path = data_home / "current" / "mindie_shim.py"
    shim_path.parent.mkdir(parents=True)
    shim_path.write_text(src, encoding="utf-8", newline="\n")
    probe = run_owned(ProcessSpec(
        (sys.executable, "-I", "-B", str(shim_path)),
        Deadline.from_timeout(10),
        env_overrides=(("MINDIE_DATA_HOME", ""), ("XDG_DATA_HOME", str(tmp_path / "xdg"))),
    ))
    assert probe.exit_code == 10, probe.stderr
    assert probe.stdout == b""
    error = json.loads(probe.stderr)
    assert error["error_code"] == "RUNTIME_MISSING"
    assert str(data_home.resolve() / "runtime" / "pointers.json") in error["message"]

    tree = ast.parse(src)
    av = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "argv" for t in n.targets)
    )
    flags = [x.value for x in av.elts if isinstance(x, ast.Constant)]
    assert "-I" in flags


@pytest.mark.tier0
@pytest.mark.parametrize("kind", ["permission", "directory"])
def test_transaction_rollback_preserves_unreadable_config(tmp_path: Path, kind: str) -> None:
    existing = tmp_path / "config.zip"
    if kind == "permission":
        if os.name == "nt":
            pytest.skip("Windows chmod does not control read permission")
        existing.write_bytes(b"existing config")
        existing.chmod(0o000)
        if os.access(existing, os.R_OK):
            existing.chmod(0o600)
            pytest.skip("current user can read mode-000 files")
        failure = PermissionError
    else:
        existing.mkdir()
        (existing / "user-data").write_bytes(b"existing config")
        failure = OSError

    prior = tmp_path / "prior.json"
    prior.write_bytes(b'{"user":true}\n')
    writer = h._TransactionalWriter()
    writer.write_text(prior, "{}\n")
    try:
        with pytest.raises(failure):
            writer.write_text(existing, "{}\n")
        writer.rollback()
    finally:
        if kind == "permission":
            existing.chmod(0o600)
    contents = existing if kind == "permission" else existing / "user-data"
    assert contents.read_bytes() == b"existing config"
    assert prior.read_bytes() == b'{"user":true}\n'


@pytest.mark.tier1
def test_w3_wb_marketplace_merge_preserves_user_plugin(tmp_path: Path) -> None:
    wb_root = tmp_path / "wb_root"
    mkt = wb_root / ".codebuddy-plugin" / "marketplace.json"
    mkt.parent.mkdir(parents=True)
    mkt.write_text(
        json.dumps({"name": "team", "plugins": [{"name": "team-plugin", "source": "./plugins/team"}]}),
        encoding="utf-8",
        newline="\n",
    )
    w2 = h._TransactionalWriter()
    h._write_compiled_bundle(h.compile_host_plugin("wb"), wb_root, w2)
    names = [p["name"] for p in json.loads(mkt.read_text(encoding="utf-8"))["plugins"]]
    assert "team-plugin" in names and "mindie-agent" in names
    ok, detail = h.verify_wb_manifest_consistency(wb_root)
    assert ok is True, detail


@pytest.mark.tier1
def test_w3_qa_dsh_cordis_array_semver_doctor_v2_and_dry_run_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline regressions for W2-PATROL-002, 003, 006, 007, 010."""
    import shutil

    from mindie_agent.install import doctor, plugins_gen
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    repo_root = Path(__file__).resolve().parents[2]

    # W2-PATROL-002 & 003: shipped DSH cordis.patch.yml array schema + self-contained index.mjs
    dsh_dir = repo_root / "plugins" / "generated" / "dsh"
    patch_txt = (dsh_dir / "cordis.patch.yml").read_text(encoding="utf-8")
    index_txt = (dsh_dir / "index.mjs").read_text(encoding="utf-8")
    assert patch_txt.lstrip().startswith("- insert:")
    assert "@deepseek-ai/dsh-skill-filesystem" in patch_txt and "watch: false" in patch_txt
    assert "ctx.mcp.register" not in index_txt
    assert '"mindie-host-js"' not in index_txt
    assert "@deepseek-ai/dsh-mcp-client" in index_txt and 'export const inject = ["agents"]' in index_txt
    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin and Path(node_bin).is_file():
        res_node = run_owned(ProcessSpec(
            (node_bin, "--input-type=module", "-e", f"import({json.dumps((dsh_dir / 'index.mjs').resolve().as_uri())})"),
            Deadline.from_timeout(10),
            cwd=tmp_path,
        ))
        assert res_node.exit_code == 0, res_node.stderr

    # W2-PATROL-003: DshHostInstaller installs profile cordis.patch.yml & preserves user entries
    dsh_home = tmp_path / "dsh_home"
    prof_patch = dsh_home / "profiles" / "headless" / "cordis.patch.yml"
    prof_patch.parent.mkdir(parents=True)
    prof_patch.write_text("# user header\n[]\n", encoding="utf-8", newline="\n")
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data_dsh"))
    shim_res = shim.write_shim_and_wrapper(data_home=tmp_path / "data_dsh")
    dsh_drv = h.DshHostInstaller()
    plan = dsh_drv.plan(dsh_drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert plan.target_paths[0] == prof_patch
    rcpt = dsh_drv.apply(plan, deadline=Deadline.from_timeout(10.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True
    merged_txt = prof_patch.read_text(encoding="utf-8")
    assert "- insert:" in merged_txt and "@deepseek-ai/dsh-skill-filesystem" in merged_txt
    assert "[]" not in merged_txt
    assert dsh_drv.verify_readonly(dsh_drv.detect()).status == "healthy"

    # W2-PATROL-006: plugins/ssot.yaml hosts.dsh.semver_range accepts real dsh 0.2.0-rc.2
    ssot = plugins_gen.load_ssot()
    assert Version("0.2.0rc2") in SpecifierSet(ssot.hosts["dsh"].semver_range, prereleases=True)

    # W2-PATROL-007: doctor --remote parses mindie-machines/2 ssh_host/ssh_user/ssh_port
    cfg_doc = tmp_path / "cfg_doc"
    cfg_doc.mkdir()
    (cfg_doc / "machines.json").write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "machines": {
                    "a3-node": {"ssh_host": "192.0.2.12", "ssh_port": 2222, "ssh_user": "ascend"},
                },
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rep = doctor.run_doctor_checks(remote=True, probe_remote_ssh=False, config_home=cfg_doc, data_home=tmp_path / "d_doc")
    remote_item = next(c for c in rep.checks if c.name == "remote")
    assert "1 remote target(s) configured" in remote_item.details

    # Dry-run uses the native planners with 0 disk writes or bundle compilation.
    dry_data = tmp_path / "dry_data"
    dry_cfg = tmp_path / "dry_cfg"
    probe = run_owned(ProcessSpec(
        (
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; from mindie_agent.cli.main import main; "
                f"rc = main(['install', '--host', 'codex', '--dry-run', '--data-home', {str(dry_data)!r}, '--config-home', {str(dry_cfg)!r}]); "
                "leaked = [m for m in ('yaml', 'packaging', 'mindie_agent.install.plugins_gen', 'mindie_agent.install.updater') if m in sys.modules]; "
                "assert not leaked, f'leaked={leaked}'; raise SystemExit(rc)"
            ),
        ),
        Deadline.from_timeout(10),
        cwd=repo_root,
        env_unset=("PYTHONPATH", "PYTHONSAFEPATH"),
    ))
    assert probe.exit_code == 0, probe.stderr
    assert not dry_data.exists() and not dry_cfg.exists()
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH (all Python assertions passed)")


@pytest.mark.tier1
def test_bug72_channel_url_credentials_and_tokens_never_persisted_or_leaked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG-72: Basic Auth user:pass and sensitive query tokens in --channel-url never touch disk or status stdout."""
    from mindie_agent.install import channel as ch
    from mindie_agent.install import cli as install_cli

    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    cfg_home = tmp_path / "cfg"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cache_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))

    secret_pass = "S3cr3tMirror" + "Pass99"
    secret_tok = "tok_secret_" + "999"
    secret_url = f"https://corpuser:{secret_pass}@127.0.0.1:1/release-channel.json?token={secret_tok}&channel=stable"

    # 1. normalize_channel_url strips creds & scrubs token while staying valid for validate_channel_url.
    norm = ch.normalize_channel_url(secret_url)
    expected_query = "token" + "=REDACTED&channel=stable"
    assert norm == f"https://127.0.0.1:1/release-channel.json?{expected_query}"
    assert ch.validate_channel_url(norm) == norm
    assert secret_pass not in norm and "corpuser" not in norm and secret_tok not in norm

    # 2. write_cached_channel + read_cached_channel_entry roundtrip with zero creds/tokens on disk.
    from .test_install_and_updater import _valid_channel_payload

    sample_channel = json.dumps(_valid_channel_payload())
    cache_file = ch.write_cached_channel(sample_channel, channel_url=secret_url, cache_home=cache_home)
    cache_text = cache_file.read_text(encoding="utf-8")
    assert secret_pass not in cache_text and "corpuser" not in cache_text and secret_tok not in cache_text
    cached_entry = ch.read_cached_channel_entry(channel_url=secret_url, cache_home=cache_home)
    assert cached_entry is not None and cached_entry.channel_url == norm

    # 3. Failing check_for_update persists secret-free update-state.json and update status --json leaks zero secrets.
    res = u.check_for_update(
        channel_url=secret_url,
        data_home=data_home,
        cache_home=cache_home,
        config_home=cfg_home,
        force=True,
        deadline=Deadline.from_timeout(5.0),
    )
    assert res.ok is False
    state_text = (cache_home / "update-state.json").read_text(encoding="utf-8")
    assert secret_pass not in state_text and "corpuser" not in state_text and secret_tok not in state_text
    assert json.loads(state_text)["channel_url"] == norm

    capsys.readouterr()
    rc = install_cli.run_update(["status", "--json", "--data-home", str(data_home), "--cache-home", str(cache_home)])
    assert rc == 0
    status_out = capsys.readouterr().out
    assert secret_pass not in status_out and "corpuser" not in status_out and secret_tok not in status_out
    assert json.loads(status_out)["update_state"]["channel_url"] == norm

    # 4. Pre-existing legacy dirty update-state.json on disk is STILL scrubbed on read_update_state() / status!
    dirty_doc = json.loads(state_text)
    dirty_doc["channel_url"] = secret_url
    (cache_home / "update-state.json").write_text(json.dumps(dirty_doc), encoding="utf-8")
    read_back = u.read_update_state(cache_home=cache_home)
    assert read_back is not None and read_back.channel_url == norm


@pytest.mark.tier0
def test_bug73_update_and_sharing_parent_home_flags_not_clobbered_by_subparsers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG-73: parent --config-home/--data-home/--cache-home before subcommand must not be clobbered to None."""
    from mindie_agent.install import cli as install_cli

    ambient_cfg = tmp_path / "ambient_cfg"
    ambient_data = tmp_path / "ambient_data"
    ambient_cache = tmp_path / "ambient_cache"
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(ambient_cfg))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(ambient_data))
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(ambient_cache))

    # 1. `mindie sharing --config-home <iso> set/status` must target <iso>, never ambient_cfg!
    iso_cfg = tmp_path / "iso_cfg"
    other_cfg = tmp_path / "other_cfg"
    assert install_cli.run_sharing(["--config-home", str(iso_cfg), "set", "diag-only", "--clear-roots", "--json"]) == 0
    assert (iso_cfg / "privacy.json").is_file()
    assert not (ambient_cfg / "privacy.json").exists()
    capsys.readouterr()

    assert install_cli.run_sharing(["--config-home", str(iso_cfg), "status", "--json"]) == 0
    status_doc = json.loads(capsys.readouterr().out)
    assert Path(status_doc["privacy_path"]) == iso_cfg / "privacy.json"
    assert status_doc["tier"] == "diag-only"

    # Subcommand flag still overrides parent flag when both are supplied.
    assert install_cli.run_sharing(
        ["--config-home", str(iso_cfg), "status", "--config-home", str(other_cfg), "--json"]
    ) == 0
    assert Path(json.loads(capsys.readouterr().out)["privacy_path"]) == other_cfg / "privacy.json"

    # All 5 sharing subparsers preserve parent --config-home.
    sp = install_cli._build_sharing_parser()
    for sub_argv in (
        ["--config-home", str(iso_cfg), "status"],
        ["--config-home", str(iso_cfg), "set", "local-only"],
        ["--config-home", str(iso_cfg), "allow-root", str(tmp_path)],
        ["--config-home", str(iso_cfg), "revoke-root", str(tmp_path)],
        ["--config-home", str(iso_cfg), "revoke"],
    ):
        assert sp.parse_args(sub_argv).config_home == iso_cfg

    # 2. `mindie update --data-home <iso_d> --cache-home <iso_c> status` must read <iso_c>, not ambient_cache!
    iso_data = tmp_path / "iso_data"
    iso_cache = tmp_path / "iso_cache"
    u.write_update_state(
        u.UpdateState(
            last_check_epoch=2000.0,
            channel_cached_at_epoch=2000.0,
            consecutive_failures=0,
            next_retry_after_epoch=0.0,
            available_version="9.9.9",
            available_revision=99,
            last_error=None,
            channel_url="https://mirror.example.com/channel.json",
            last_successful_check_epoch=2000.0,
        ),
        cache_home=iso_cache,
    )
    assert install_cli.run_update(
        ["--data-home", str(iso_data), "--cache-home", str(iso_cache), "status", "--json"]
    ) == 0
    upd_doc = json.loads(capsys.readouterr().out)
    assert upd_doc["update_state"]["available_version"] == "9.9.9"

    # All 4 update subparsers preserve parent --data-home / --cache-home.
    up = install_cli._build_update_parser()
    for sub_argv in (
        ["--data-home", str(iso_data), "--cache-home", str(iso_cache), "status"],
        ["--data-home", str(iso_data), "--cache-home", str(iso_cache), "check"],
        ["--data-home", str(iso_data), "--cache-home", str(iso_cache), "apply"],
    ):
        parsed_u = up.parse_args(sub_argv)
        assert parsed_u.data_home == iso_data and parsed_u.cache_home == iso_cache
    assert up.parse_args(["--data-home", str(iso_data), "rollback"]).data_home == iso_data
