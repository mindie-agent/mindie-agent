# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for consent after revoking an authorized project root."""

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core import consent, process
from mindie_agent.core.consent import ConsentState, ConsentTier
from mindie_agent.core.outcome import Deadline, ExitCode, PreconditionError

pytestmark = pytest.mark.tier0

_ACTIONS = ("kb_publish_public", "diag_report_public", "kb_distill_local")


def _sharing(config_home: Path, *args: str) -> int:
    return main(["sharing", "--config-home", str(config_home), *args])


def _assert_decisions(config_home: Path, expected: ConsentState, *paths: Path | None) -> None:
    for action in _ACTIONS:
        for path in paths:
            decision = consent.evaluate_consent(action, project_path=path, config_home=config_home)
            assert decision.state is expected, (action, path, decision)


def test_revoke_only_project_root_withdraws_every_capability(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, safe, secret = (tmp_path / name for name in ("cfg", "safe", "secret"))
    safe.mkdir()
    assert _sharing(cfg, "set", "contribute-all", "--project-root", str(safe)) == 0
    _assert_decisions(cfg, ConsentState.ALLOWED, safe)
    _assert_decisions(cfg, ConsentState.WITHDRAWN, secret, None)
    capsys.readouterr()

    assert _sharing(cfg, "revoke-root", str(safe)) == 0
    output = capsys.readouterr().out
    assert "Revoked outbound sharing consent because no authorized project roots remain" in output
    assert "tier=local-only" in output
    _assert_decisions(cfg, ConsentState.WITHDRAWN, secret, safe, None)

    assert _sharing(cfg, "status", "--project", str(safe), "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["state"] == "withdrawn"
    assert status["reason"] == "no_authorized_project_roots"
    assert status["actions"] == dict.fromkeys(_ACTIONS, "withdrawn")


def test_revoking_two_roots_preserves_access_until_the_last_is_removed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, safe1, safe2, secret = (tmp_path / name for name in ("cfg", "safe1", "safe2", "secret"))
    safe1.mkdir()
    safe2.mkdir()
    assert _sharing(
        cfg, "set", "contribute-all", "--project-root", str(safe1), "--project-root", str(safe2),
    ) == 0
    capsys.readouterr()

    assert _sharing(cfg, "revoke-root", str(safe1)) == 0
    _assert_decisions(cfg, ConsentState.ALLOWED, safe2)
    _assert_decisions(cfg, ConsentState.WITHDRAWN, safe1, secret, None)
    capsys.readouterr()

    assert _sharing(cfg, "revoke-root", str(safe2), "--json") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "last_project_root_revoked"
    assert result["record"]["tier"] == "local-only"
    assert result["record"]["scope_key"] != "global"
    assert result["record"]["project_roots"] == []
    assert result["record"]["choice_revision"] == 3
    _assert_decisions(cfg, ConsentState.WITHDRAWN, safe1, safe2, secret, None)


def test_allow_then_revoke_root_withdraws_even_local_distillation(tmp_path: Path) -> None:
    cfg, safe, secret = (tmp_path / name for name in ("cfg", "safe", "secret"))
    safe.mkdir()
    assert _sharing(cfg, "allow-root", str(safe)) == 0
    assert consent.evaluate_consent(
        "kb_distill_local", project_path=safe, config_home=cfg,
    ).state is ConsentState.ALLOWED

    assert _sharing(cfg, "revoke-root", str(safe)) == 0
    _assert_decisions(cfg, ConsentState.WITHDRAWN, safe, secret, None)
    assert _sharing(cfg, "revoke-root", str(safe)) == 0
    _assert_decisions(cfg, ConsentState.WITHDRAWN, safe, secret, None)


def test_revoke_root_without_existing_consent_cannot_grant_access(tmp_path: Path) -> None:
    project = tmp_path / "project"
    assert _sharing(tmp_path, "revoke-root", str(project)) == 0
    _assert_decisions(tmp_path, ConsentState.WITHDRAWN, project, None)


def test_empty_scope_stays_withdrawn_after_tier_change(tmp_path: Path) -> None:
    consent.write_consent(
        tier=ConsentTier.LOCAL_ONLY, project_roots=[], updated_by="test", config_home=tmp_path,
    )
    assert _sharing(tmp_path, "set", "contribute-all") == 0
    _assert_decisions(tmp_path, ConsentState.WITHDRAWN, tmp_path / "secret", None)


def test_revoke_withdraws_and_explicit_global_allows(tmp_path: Path) -> None:
    project = tmp_path / "project"
    assert _sharing(tmp_path, "set", "contribute-all") == 10
    assert not (tmp_path / "privacy.json").exists()
    assert _sharing(tmp_path, "set", "contribute-all", "--clear-roots") == 0
    _assert_decisions(tmp_path, ConsentState.ALLOWED, project, None)
    assert _sharing(tmp_path, "revoke-root", str(project)) == 0
    _assert_decisions(tmp_path, ConsentState.ALLOWED, project, None)

    assert _sharing(tmp_path, "revoke") == 0
    _assert_decisions(tmp_path, ConsentState.WITHDRAWN, project, None)

    assert _sharing(tmp_path, "set", "contribute-all", "--clear-roots") == 0
    _assert_decisions(tmp_path, ConsentState.ALLOWED, project, None)


def test_revoke_root_cannot_restore_roots_from_a_stale_revision(tmp_path: Path) -> None:
    safe1, safe2 = tmp_path / "safe1", tmp_path / "safe2"
    safe1.mkdir()
    safe2.mkdir()
    assert _sharing(
        tmp_path, "set", "contribute-all", "--project-root", str(safe1), "--project-root", str(safe2),
    ) == 0
    snapshot = consent.read_consent(config_home=tmp_path).record
    assert snapshot is not None
    remaining = [root for root in snapshot.project_roots if Path(root) != safe1.resolve()]
    assert [Path(root) for root in remaining] == [safe2.resolve()]

    assert _sharing(tmp_path, "revoke") == ExitCode.OK
    withdrawn = consent.read_consent(config_home=tmp_path).record
    assert withdrawn is not None and withdrawn.choice_revision == snapshot.choice_revision + 1
    with pytest.raises(PreconditionError) as stale:
        consent.write_consent(
            tier=snapshot.tier, project_roots=remaining, updated_by="stale-edit",
            config_home=tmp_path, expected_revision=snapshot.choice_revision,
        )
    assert stale.value.error_code == "CONSENT_CHANGED"
    assert consent.read_consent(config_home=tmp_path).record == withdrawn
    _assert_decisions(tmp_path, ConsentState.WITHDRAWN, safe1, safe2, None)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX write permission bits")
@pytest.mark.parametrize("read_only", ["config-home", "lock-file"])
def test_revoke_root_reports_permission_denied_and_can_retry(tmp_path: Path, read_only: str) -> None:
    cfg, project = tmp_path / "cfg", tmp_path / "project"
    project.mkdir()
    assert _sharing(cfg, "set", "contribute-all", "--project-root", str(project)) == ExitCode.OK
    privacy = cfg / "privacy.json"
    before = privacy.read_bytes()
    lock = cfg / "privacy.lock"
    unprivileged_id = 65534
    if os.geteuid() == 0:
        for entry in (cfg, privacy, lock):
            os.chown(entry, unprivileged_id, unprivileged_id)

    child = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.consent import ConsentState, read_consent\n"
        "from mindie_agent.install.cli import run_sharing\n"
        "if os.geteuid() == 0:\n"
        "    os.setgroups([])\n"
        f"    os.setgid({unprivileged_id})\n"
        f"    os.setuid({unprivileged_id})\n"
        "assert read_consent(config_home=Path('.')).state is ConsentState.ALLOWED\n"
        "try:\n"
        "    raise SystemExit(run_sharing(sys.argv[1:]))\n"
        "except PermissionError:\n"
        "    print('PermissionError', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
    )
    path, mode = (cfg, 0o500) if read_only == "config-home" else (lock, 0o400)
    original_mode = path.stat().st_mode
    path.chmod(mode)
    try:
        result = process.run_owned(
            process.ProcessSpec(
                argv=(sys.executable, "-B", "-c", child, "--config-home", ".", "revoke-root", str(project.resolve())),
                cwd=cfg,
                env_overrides=(("PYTHONPATH", str(Path(__file__).resolve().parents[2])),),
                deadline=Deadline.from_timeout(5.0),
            )
        )
        assert result.exit_code == ExitCode.RUNTIME_ERROR and result.stderr == b"PermissionError\n", result
        assert privacy.read_bytes() == before
        assert set(cfg.iterdir()) == {lock, privacy}
    finally:
        path.chmod(original_mode)

    assert _sharing(cfg, "revoke-root", str(project)) == ExitCode.OK
    _assert_decisions(cfg, ConsentState.WITHDRAWN, project, None)


def _symlink_or_skip_win32_priv(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except TimeoutError:
        raise
    except OSError as exc:
        if sys.platform != "win32" or getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows requires symlink creation privileges")


def test_revoke_root_rejects_symlinked_consent_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, project = tmp_path / "cfg", tmp_path / "project"
    project.mkdir()
    assert _sharing(cfg, "set", "contribute-all", "--project-root", str(project)) == ExitCode.OK
    capsys.readouterr()
    privacy = cfg / "privacy.json"
    relocated = privacy.rename(tmp_path / "original.json")
    before = relocated.read_bytes()
    _symlink_or_skip_win32_priv(privacy, relocated)

    assert _sharing(cfg, "revoke-root", str(project), "--json") == ExitCode.PRECONDITION_DENIED
    assert "CONSENT_UNAVAILABLE" in capsys.readouterr().out
    assert privacy.is_symlink()
    assert relocated.read_bytes() == before
    _assert_decisions(cfg, ConsentState.UNAVAILABLE, project, None)


def test_allow_root_rejects_regular_file_without_writing_consent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = tmp_path / "cfg"
    regular_file = tmp_path / "file"
    regular_file.touch()

    assert _sharing(cfg, "allow-root", str(regular_file), "--json") == ExitCode.PRECONDITION_DENIED
    assert "INVALID_PROJECT_ROOT" in capsys.readouterr().out
    assert not (cfg / "privacy.json").exists()
    _assert_decisions(cfg, ConsentState.WITHDRAWN, regular_file, None)


def test_sharing_revoke_fails_closed_for_kb_distill_local(tmp_path: Path) -> None:
    """Full `sharing revoke` must not widen `kb_distill_local` to unauthorized dirs."""
    cfg = tmp_path / "cfg"
    safe = tmp_path / "safe"
    secret = tmp_path / "secret"
    safe.mkdir()
    secret.mkdir()

    assert main(["sharing", "--config-home", str(cfg), "allow-root", str(safe)]) == 0
    assert (
        consent.evaluate_consent("kb_distill_local", config_home=cfg, project_path=secret).state
        is ConsentState.WITHDRAWN
    )
    assert main(["sharing", "--config-home", str(cfg), "revoke"]) == 0
    rec = consent.read_consent(config_home=cfg).record
    assert rec is not None
    assert rec.tier is ConsentTier.LOCAL_ONLY
    assert rec.scope_key == "project_roots"
    assert rec.project_roots == ()
    for action in ("kb_publish_public", "diag_report_public", "kb_distill_local"):
        for target in (secret, safe, None):
            dec = consent.evaluate_consent(action, config_home=cfg, project_path=target)
            assert dec.state is ConsentState.WITHDRAWN, (action, target, dec)


def test_sharing_set_rejects_conflicting_project_root_and_clear_roots(tmp_path: Path) -> None:
    """`--project-root` combined with `--clear-roots` must fail closed without writing."""
    cfg = tmp_path / "cfg"
    safe = tmp_path / "safe"
    safe.mkdir()

    rc = main(
        [
            "sharing",
            "--config-home",
            str(cfg),
            "set",
            "contribute-all",
            "--project-root",
            str(safe),
            "--clear-roots",
        ]
    )
    assert rc != 0
    assert not (cfg / "privacy.json").exists()


def test_sharing_rejects_blank_project_root(tmp_path: Path) -> None:
    """Empty/whitespace root paths must not silently expand to CWD."""
    cfg = tmp_path / "cfg"
    assert main(["sharing", "--config-home", str(cfg), "allow-root", ""]) != 0
    assert main(["sharing", "--config-home", str(cfg), "set", "contribute-all", "--project-root", "   "]) != 0
    assert not (cfg / "privacy.json").exists()
