# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C TRUE-RED regressions for SSH onboarding, ~/.ssh/config alias preservation, and key paths."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from mindie_agent.core.api import EffectState, OutcomeState, ProcessOutcome, ProcessSpec
from mindie_agent.remote.api import AuthError, RemoteError
from mindie_agent.remote.auth import ensure_key, setup_access
from mindie_agent.remote.ssh_pool import (
    RpcConnectionPool,
    build_ssh_argv,
    resolve_ssh_command_for_machine,
)
from mindie_agent.remote.target import (
    clear_caches,
    parse_ssh_config,
    resolve_target,
    update_machine_entry,
)

if os.name == "posix":
    from tests.remote.test_remote_ops import isolated_env as isolated_env
    from tests.remote.test_remote_ops import local_worker_pool as local_worker_pool


def _ok_out(stdout: bytes = b"") -> ProcessOutcome:
    return ProcessOutcome(OutcomeState.SUCCEEDED, 0, stdout, b"", False, False, False, False, 1.0)


def _fail_out(rc: int = 255, stderr: bytes = b"Permission denied (publickey).\n") -> ProcessOutcome:
    return ProcessOutcome(OutcomeState.FAILED, rc, b"", stderr, False, False, False, False, 1.0)


@pytest.mark.tier1
def test_ssh_config_include_and_alias_preserved_in_ssh_argv(tmp_path: Path) -> None:
    """Codex #20/#22: Include + ProxyJump aliases stay intact in build_ssh_argv and setup_access."""
    clear_caches()
    ssh_dir = Path.home() / ".ssh"
    conf_d = ssh_dir / "config.d"
    conf_d.mkdir(parents=True, exist_ok=True)
    (conf_d / "ascend.conf").write_text(
        "Host npu-bastion\n"
        "  HostName 198.51.100.40\n"
        "  User ascend\n"
        "  Port 2222\n"
        "  ProxyJump jump-1.example\n"
        "  IdentityFile ~/.ssh/corp_ed25519\n",
        encoding="utf-8",
    )
    (ssh_dir / "config").write_text("Include config.d/*.conf\n", encoding="utf-8")

    parsed = parse_ssh_config()
    assert "npu-bastion" in parsed
    assert parsed["npu-bastion"]["hostname"] == "198.51.100.40"
    assert parsed["npu-bastion"]["proxyjump"] == "jump-1.example"

    spec = resolve_target("npu-bastion")
    assert spec.source == "ssh_config"
    assert spec.alias == "npu-bastion"
    assert spec.host == "198.51.100.40"
    assert spec.port == 2222
    assert spec.user == "ascend"

    argv = build_ssh_argv(spec, "echo ok", ssh_bin="/usr/bin/ssh")
    dash_idx = argv.index("--")
    assert argv[dash_idx + 1] == "npu-bastion", (
        f"build_ssh_argv must pass ~/.ssh/config alias 'npu-bastion' so ProxyJump works, got {argv!r}"
    )


@pytest.mark.tier1
def test_setup_access_verifies_registered_identity_first_and_bootstraps_mindie_key(
    tmp_path: Path,
) -> None:
    """Codex #20: setup_access tries configured identity_file FIRST and bootstraps MindIE key."""
    clear_caches()
    corp_key = tmp_path / "my keys" / "corp_ed25519"
    corp_key.parent.mkdir(parents=True)
    corp_key.write_text("CORP-PRIVATE-KEY\n", encoding="utf-8")
    Path(f"{corp_key}.pub").write_text("ssh-ed25519 AAAAC3CorpKey corp@host\n", encoding="utf-8")

    # Seed MindIE keypair first
    def _keygen_runner(spec: ProcessSpec) -> ProcessOutcome:
        if "keygen" in Path(spec.argv[0]).name:
            f_idx = spec.argv.index("-f")
            kf = Path(spec.argv[f_idx + 1])
            kf.write_text("MINDIE-PRIVATE-KEY\n", encoding="utf-8")
            Path(f"{kf}.pub").write_text("ssh-ed25519 AAAAC3MindieKey mindie\n", encoding="utf-8")
            return _ok_out()
        return _fail_out()

    mindie_priv, _ = ensure_key(runner=_keygen_runner)

    # Register machine with corp_key (containing a space in path!)
    update_machine_entry(
        "key-only-a3",
        {
            "ssh_host": "198.51.100.77",
            "ssh_port": 2222,
            "ssh_user": "ascend",
            "identity_file": str(corp_key),
        },
    )

    ssh_calls: list[tuple[str, ...]] = []
    mindie_key_installed = {"done": False}

    def _key_only_server(spec: ProcessSpec) -> ProcessOutcome:
        ssh_calls.append(spec.argv)
        remote_cmd = spec.argv[-1]
        used_key = spec.argv[spec.argv.index("-i") + 1] if "-i" in spec.argv else None
        if used_key == str(corp_key):
            if "authorized_keys" in remote_cmd:
                mindie_key_installed["done"] = True
                return _ok_out(b"__MINDIE_KEY_INSTALLED__=1\n__MINDIE_AUTH_OK__=1\n")
            return _ok_out(b"__MINDIE_AUTH_OK__=1\n")
        if used_key == mindie_priv and mindie_key_installed["done"]:
            if "__MINDIE_VERIFY_OK__" in remote_cmd:
                return _ok_out(b"__MINDIE_VERIFY_OK__=1\n")
            return _ok_out(b"__MINDIE_AUTH_OK__=1\n")
        return _fail_out()

    res = setup_access("key-only-a3", ssh_runner=_key_only_server, ssh_bin="/usr/bin/ssh")
    assert res.verified is True
    assert mindie_key_installed["done"] is True
    assert res.profile.identity_file == mindie_priv
    assert len(ssh_calls) == 2
    assert "-i" in ssh_calls[0] and str(corp_key) in ssh_calls[0]


@pytest.mark.tier1
def test_setup_access_bootstraps_over_ambient_ssh_agent_before_password_required(
    tmp_path: Path,
) -> None:
    """Codex #20: if MindIE key fails, try ambient SSH (agent/~/.ssh/id_*) before password_required."""
    clear_caches()

    def _keygen_runner(spec: ProcessSpec) -> ProcessOutcome:
        f_idx = spec.argv.index("-f")
        kf = Path(spec.argv[f_idx + 1])
        kf.write_text("MINDIE-PRIVATE-KEY\n", encoding="utf-8")
        Path(f"{kf}.pub").write_text("ssh-ed25519 AAAAC3MindieKey mindie\n", encoding="utf-8")
        return _ok_out()

    mindie_priv, _ = ensure_key(runner=_keygen_runner)
    installed = {"done": False}
    seen_identities_only: list[bool] = []

    def _agent_server(spec: ProcessSpec) -> ProcessOutcome:
        has_id_only = "IdentitiesOnly=yes" in spec.argv
        seen_identities_only.append(has_id_only)
        remote_cmd = spec.argv[-1]
        used_key = spec.argv[spec.argv.index("-i") + 1] if "-i" in spec.argv else None
        if not has_id_only and used_key is None and "authorized_keys" in remote_cmd:
            installed["done"] = True
            return _ok_out(b"__MINDIE_KEY_INSTALLED__=1\n__MINDIE_AUTH_OK__=1\n")
        if used_key == mindie_priv and installed["done"]:
            return _ok_out(b"__MINDIE_VERIFY_OK__=1\n")
        return _fail_out()

    res = setup_access("ascend@198.51.100.88:22", ssh_runner=_agent_server, ssh_bin="/usr/bin/ssh")
    assert res.verified is True
    assert installed["done"] is True
    assert False in seen_identities_only, "Must attempt ambient SSH without IdentitiesOnly=yes"


@pytest.mark.tier1
def test_setup_access_still_fails_password_required_when_all_keys_fail() -> None:
    """When MindIE key and ambient SSH both fail with no password, raise password_required."""
    clear_caches()

    def _keygen_and_fail(spec: ProcessSpec) -> ProcessOutcome:
        if "keygen" in Path(spec.argv[0]).name:
            f_idx = spec.argv.index("-f")
            kf = Path(spec.argv[f_idx + 1])
            kf.write_text("MINDIE-KEY\n", encoding="utf-8")
            Path(f"{kf}.pub").write_text("ssh-ed25519 AAAAC3Test mindie\n", encoding="utf-8")
            return _ok_out()
        return _fail_out()

    with pytest.raises(AuthError) as exc_info:
        setup_access("root@198.51.100.91:22", ssh_runner=_keygen_and_fail, ssh_bin="/usr/bin/ssh")
    assert exc_info.value.code == "password_required"


@pytest.mark.tier1
def test_resolve_ssh_command_for_machine_allows_spaces_in_identity_file(tmp_path: Path) -> None:
    """Codex #20: identity_file paths with interior spaces work, while leading '-' is rejected."""
    key_dir = tmp_path / "My SSH Keys"
    key_dir.mkdir()
    key_file = key_dir / "id_ed25519"
    key_file.write_text("KEY\n", encoding="utf-8")

    argv = resolve_ssh_command_for_machine(
        {
            "alias": "spaced-key-node",
            "ssh_host": "192.0.2.15",
            "ssh_user": "ascend",
            "ssh_port": 22,
            "identity_file": str(key_file),
        },
        "true",
        ssh_bin="/usr/bin/ssh",
    )
    assert "-i" in argv and str(key_file) in argv

    with pytest.raises(RemoteError):
        resolve_ssh_command_for_machine(
            {
                "alias": "bad-key",
                "ssh_host": "192.0.2.15",
                "ssh_user": "ascend",
                "ssh_port": 22,
                "identity_file": "-oProxyCommand=id",
            },
            "true",
            ssh_bin="/usr/bin/ssh",
        )


@pytest.mark.tier1
def test_rt_live_008_isolated_home_passes_dash_f_and_preserves_ssh_config_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-LIVE-008: isolated $HOME injects '-F $HOME/.ssh/config' & avoids forcing MindIE key over ProxyJump."""
    fake_home = tmp_path / "isolated_home"
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir(parents=True)
    cfg_file = ssh_dir / "config"
    cfg_file.write_text(
        "Host ascend-a2-qa\n"
        "  HostName 203.0.113.99\n"
        "  User root\n"
        "  Port 2222\n"
        "  ProxyJump jump-2.example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    # Seed a default MindIE key to prove resolve_ssh_command_for_machine doesn't shadow ProxyJump config!
    mindie_key = tmp_path / "cfg_mindie" / "ssh" / "keys" / "id_ed25519"
    mindie_key.parent.mkdir(parents=True)
    mindie_key.write_text("MINDIE-KEY\n", encoding="utf-8")
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg_mindie"))
    clear_caches()

    argv = resolve_ssh_command_for_machine(
        {
            "alias": "ascend-a2-qa",
            "ssh_host": "ascend-a2-qa",
            "ssh_user": "root",
            "ssh_port": 2222,
        },
        "uname -a",
        ssh_bin="/usr/bin/ssh",
    )
    assert "-F" in argv and argv[argv.index("-F") + 1] == str(cfg_file)
    assert argv[argv.index("--") + 1] == "ascend-a2-qa"
    assert "IdentitiesOnly=yes" not in argv, (
        f"Must not force IdentitiesOnly=yes + MindIE key when ~/.ssh/config has ProxyJump: {argv!r}"
    )


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Local worker fixture requires POSIX remote paths")
def test_rt_live_021_remote_ops_emit_non_null_effect_state(
    tmp_path: Path,
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
) -> None:
    """RT-LIVE-021: real worker receipts report completed operations."""
    from mindie_agent.core.api import SubmissionState
    from mindie_agent.remote.api import (
        RemoteApplyPatchRequest,
        RemoteEditRequest,
        RemoteGlobRequest,
        RemoteLsRequest,
        RemoteReadRequest,
        RemoteWriteRequest,
    )
    from mindie_agent.remote.ops_files import (
        remote_edit,
        remote_ls,
        remote_read,
        remote_write,
        result_from_remote_error,
    )
    from mindie_agent.remote.ops_patch import remote_apply_patch
    from mindie_agent.remote.ops_search import remote_glob

    pool, target, workspace = local_worker_pool
    state_dir = tmp_path / "state"
    written = remote_write(
        RemoteWriteRequest(path="a.txt", content="hi\n", target=target),
        pool=pool,
        state_dir=state_dir,
    )
    assert not written.is_error and written.effect_state is EffectState.COMPLETED, written
    assert (workspace / "a.txt").read_bytes() == b"hi\n"

    edited = remote_edit(
        RemoteEditRequest(path="a.txt", old_string="hi", new_string="yo", target=target),
        pool=pool,
        state_dir=state_dir,
    )
    assert not edited.is_error and edited.effect_state is EffectState.COMPLETED, edited
    read = remote_read(
        RemoteReadRequest(path="a.txt", target=target), pool=pool, state_dir=state_dir,
    )
    assert not read.is_error and read.effect_state is EffectState.COMPLETED, read
    assert read.payload is not None and read.payload["content"] == "yo\n"

    patched = remote_apply_patch(
        RemoteApplyPatchRequest(
            patch="*** Begin Patch\n*** Add File: b.txt\n+x\n*** End Patch\n",
            target=target,
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert not patched.is_error and patched.effect_state is EffectState.COMPLETED, patched
    assert (workspace / "b.txt").read_bytes() == b"x\n"

    listed = remote_ls(RemoteLsRequest(path=".", target=target), pool=pool)
    assert not listed.is_error and listed.effect_state is EffectState.COMPLETED, listed
    assert listed.payload is not None
    assert {entry["rel_path"] for entry in listed.payload["entries"]} == {"a.txt", "b.txt"}

    globbed = remote_glob(RemoteGlobRequest(pattern="*.txt", path=".", target=target), pool=pool)
    assert not globbed.is_error and globbed.effect_state is EffectState.COMPLETED, globbed
    assert globbed.payload is not None
    assert {match["rel_path"] for match in globbed.payload["matches"]} == {"a.txt", "b.txt"}

    # Pre-send failure -> NOT_APPLIED; uncertain -> UNKNOWN with reconcile_command
    r_pre = result_from_remote_error(
        "op-1", RemoteError("bad_path", "bad", submission_state=SubmissionState.NOT_SENT)
    )
    assert r_pre.effect_state is EffectState.NOT_APPLIED
    r_unc = result_from_remote_error(
        "op-2", RemoteError("timeout_mid_write", "lost", submission_state=SubmissionState.UNCERTAIN)
    )
    assert r_unc.effect_state is EffectState.UNKNOWN
    assert r_unc.reconcile_command and r_unc.retryable is False


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Local worker fixture requires POSIX remote paths")
@pytest.mark.skipif(shutil.which("rg") is None, reason="Ripgrep is required for real worker grep")
def test_rt_live_021_remote_grep_emits_completed_effect_state(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
) -> None:
    from mindie_agent.core.io import atomic_write_text
    from mindie_agent.remote.api import RemoteGrepRequest
    from mindie_agent.remote.ops_search import remote_grep

    pool, target, workspace = local_worker_pool
    atomic_write_text(workspace / "match.txt", "needle\n")
    result = remote_grep(
        RemoteGrepRequest(pattern="needle", path=".", target=target), pool=pool,
    )
    assert not result.is_error and result.effect_state is EffectState.COMPLETED, result
    assert result.payload is not None
    assert [match["rel_path"] for match in result.payload["matches"]] == ["match.txt"]
