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
import contextlib
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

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
def test_w3_shim_custom_data_home_and_isolated_flag() -> None:
    src = shim.render_shim_source()
    assert len(src.splitlines()) < 50
    err_buf = io.StringIO()
    with patch.dict(os.environ, {"MINDIE_DATA_HOME": "", "XDG_DATA_HOME": "/fixture/xdg"}):
        ns = {"__file__": "/fixture/custom/current/mindie_shim.py", "__name__": "shim_probe"}
        exec(compile(src, "mindie_shim.py", "exec"), ns)
        with contextlib.redirect_stderr(err_buf), pytest.raises(SystemExit) as exc_info:
            ns["main"]()
    assert exc_info.value.code == 10
    assert "/fixture/custom/runtime/pointers.json" in err_buf.getvalue()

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
    import sys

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
    assert node_bin and Path(node_bin).is_file(), "node is required to import the generated DSH plugin"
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
