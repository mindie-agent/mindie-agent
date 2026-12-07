# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C TRUE-RED regressions for P0-6 sharing remediation and P1-8/Codex #6 empty KB + offline sync."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

import pytest
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.redact import redact_text_local
from mindie_agent.knowledge import cli as kb_cli
from mindie_agent.knowledge import maintenance, snapshot
from mindie_agent.knowledge.api import KbQueryRequest
from mindie_agent.knowledge.query_engine import create_read_engine


def _make_corpora_tarball(dest: Path, *, wrapped_dir: str | None = None) -> Path:
    src = dest.parent / f"_src_{dest.stem}"
    root = (src / wrapped_dir) if wrapped_dir else src
    (root / "nodes" / "vllm-ascend").mkdir(parents=True)
    (root / "vocab").mkdir(parents=True)
    (root / "evidence").mkdir(parents=True)
    (root / "evidence" / ".gitkeep").write_text("", encoding="utf-8")
    (root / "corpus-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-corpus/3",
                "corpus_version": "0.2.0",
                "nodes_dir": "nodes",
                "vocab_dir": "vocab",
                "evidence_dir": "evidence",
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "vocab" / "vocab-manifest.json").write_text(
        json.dumps({"schema": "mindie-vocab/1", "version": "1", "files": []}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "nodes" / "vllm-ascend" / "unit-cann-offline-smoke.md").write_text(
        "---\n"
        "schema: mindie-graded-unit/1\n"
        "id: unit-cann-offline-smoke\n"
        "revision: 1\n"
        "tier: L1\n"
        "category: axiom\n"
        "evidence_strength: software_contract\n"
        "status: active\n"
        "title: CANN offline bundle smoke axiom\n"
        "summary: Verifies offline corpora sync populates KB units.\n"
        "conditions: {}\n"
        "triggers:\n"
        "  keywords: [cann, offline, smoke]\n"
        "  error_signatures: []\n"
        "inherits_from: []\n"
        "replaced_by: []\n"
        "provenance:\n"
        "  source_type: software_spec\n"
        "  source_locator: mindie-agent-test\n"
        "  evidence_refs: []\n"
        "---\n"
        "Always sync corpora bundles offline in air-gapped environments.\n",
        encoding="utf-8",
        newline="\n",
    )
    with tarfile.open(dest, "w:gz") as tf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                tf.add(path, arcname=path.relative_to(src).as_posix())
    return dest


@pytest.mark.tier1
@pytest.mark.parametrize("data_mode", ["writable", "readonly"])
def test_cold_doctors_read_the_wheel_feed_without_writing(
    tmp_path: Path, data_mode: str,
) -> None:
    import shutil
    import sys

    from mindie_agent.core.outcome import Deadline, OutcomeState
    from mindie_agent.core.process import ProcessSpec, run_owned

    repo_pkg = Path(__file__).resolve().parents[2] / "mindie_agent"
    site_pkg = tmp_path / "site_pkg"
    installed_pkg = site_pkg / "mindie_agent"
    shutil.copytree(
        repo_pkg,
        installed_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "_bundled"),
    )
    # The copied package has no wheel metadata, so runtime version lookup uses the source manifest.
    shutil.copyfile(repo_pkg.parent / "pyproject.toml", site_pkg / "pyproject.toml")
    bundled = installed_pkg / "_bundled"
    bundled.mkdir(parents=True)
    archive = _make_corpora_tarball(bundled / "corpora.tar.gz")

    diag_root = tmp_path / "diag_unused"
    if data_mode == "writable":
        data = tmp_path / "data_writable"
        data.mkdir()
    elif os.name == "nt":
        # On Windows NTFS, directory chmod(0o555) does not block child creation;
        # placing MINDIE_DATA_HOME beneath a regular file blocks any mkdir attempt.
        blocker = tmp_path / "data_blocker_file"
        blocker.write_bytes(b"readonly-guard")
        data = blocker / "data_readonly"
    else:
        data = tmp_path / "data_readonly"
        data.mkdir()
        data.chmod(0o555)

    env_overrides = (
        ("PYTHONPATH", str(site_pkg)),
        ("MINDIE_DATA_HOME", str(data)),
        ("MINDIE_CONFIG_HOME", str(tmp_path / "cfg_unused")),
        ("MINDIE_DIAGNOSTICS_ROOT", str(diag_root)),
    )
    env_unset = ("MINDIE_KB_HOME", "MINDIE_KB_FEEDS_ROOT")

    try:
        kb_proc = run_owned(
            ProcessSpec(
                argv=(sys.executable, "-B", "-m", "mindie_agent", "kb", "doctor", "--json"),
                cwd=tmp_path,
                deadline=Deadline.from_timeout(20.0),
                env_overrides=env_overrides,
                env_unset=env_unset,
            )
        )
        assert kb_proc.outcome is OutcomeState.SUCCEEDED, kb_proc.stderr.decode("utf-8", errors="replace")
        kb = json.loads(kb_proc.stdout.decode("utf-8"))["payload"]
        assert kb["unit_count"] == kb["feed_unit_count"] == 1
        assert kb["tier_counts"] == {"L1": 1, "L2": 0, "L3": 0, "L4": 0}
        assert kb["db_health"] == "missing"
        assert not data.exists() or list(data.iterdir()) == []
        assert not diag_root.exists()

        doc_proc = run_owned(
            ProcessSpec(
                argv=(sys.executable, "-B", "-m", "mindie_agent", "doctor", "--json"),
                cwd=tmp_path,
                deadline=Deadline.from_timeout(20.0),
                env_overrides=env_overrides,
                env_unset=env_unset,
            )
        )
        assert doc_proc.outcome is OutcomeState.SUCCEEDED, doc_proc.stdout.decode("utf-8", errors="replace")
        checks = json.loads(doc_proc.stdout.decode("utf-8"))["checks"]
        corpus = next(check for check in checks if check["name"] == "kb_corpora")
        assert corpus["status"] == "ok"
        assert corpus["details"] == f"units=1, release={archive.resolve()}, corpus_version=0.2.0"
        assert not data.exists() or list(data.iterdir()) == []
        assert not diag_root.exists()
    finally:
        if os.name != "nt" and data.is_dir():
            data.chmod(0o755)


@pytest.mark.tier1
def test_kb_distill_consent_denied_remediation_uses_sharing_allow_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-6: kb distill consent denial recommends `mindie sharing allow-root <ws_root>`."""
    cfg = tmp_path / "cfg"
    kb_root = tmp_path / "kb"
    ws_root = tmp_path / "workspace"
    ws_root.mkdir()
    other_root = tmp_path / "other"
    other_root.mkdir()
    write_consent(
        tier=ConsentTier.LOCAL_ONLY,
        project_roots=(str(other_root),),
        updated_by="test",
        config_home=cfg,
    )

    rc = kb_cli.main(
        [
            "--json",
            "--kb-root",
            str(kb_root),
            "--config-home",
            str(cfg),
            "distill",
            "--title",
            "Test unit",
            "--observation",
            "Observed metric",
            "--workspace-root",
            str(ws_root),
        ]
    )
    assert rc == 10
    doc = json.loads(capsys.readouterr().out)
    assert doc["error_code"] == "CONSENT_DENIED"
    assert doc["remediation"] == redact_text_local(
        f"Authorize local capture with: mindie sharing allow-root {ws_root}"
    )
    assert "--allow-root" not in doc["remediation"]


@pytest.mark.tier1
def test_empty_kb_surfaces_corpora_empty_in_query_and_doctor_and_recovers_via_offline_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-8 / Codex #6: 0-unit KB surfaces corpora_empty + offline sync repair; offline bundle recovers."""
    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT", raising=False)

    kb_root = tmp_path / "empty_kb"
    cfg = tmp_path / "cfg"
    offline_command = "mindie kb sync --offline-bundle <mindie-corpora.tar.gz>"
    empty_snapshot = snapshot.build_snapshot()
    snapshot.write_snapshot(empty_snapshot, kb_root / "snapshots")
    before_read = {path: path.read_bytes() if path.is_file() else None for path in kb_root.rglob("*")}

    # 1. kb doctor on 0-unit KB surfaces corpora_empty + actionable offline sync remediation
    doc_rep = maintenance.run_doctor(kb_root=kb_root, config_home=cfg)
    assert doc_rep.unit_count == 0
    assert doc_rep.ok is False
    assert doc_rep.severity == "warn"
    assert "corpora_empty" in doc_rep.warnings
    assert doc_rep.remediation is not None
    assert offline_command in doc_rep.remediation
    assert doc_rep.snapshot_digest == empty_snapshot.snapshot_digest

    rc_doc = kb_cli.main(["--json", "--kb-root", str(kb_root), "--config-home", str(cfg), "doctor"])
    assert rc_doc == ExitCode.RUNTIME_ERROR
    doc_json = json.loads(capsys.readouterr().out)
    assert doc_json["error_code"] == "CORPORA_EMPTY"
    assert doc_json["remediation"] == doc_rep.remediation

    # 2. kb query on 0-unit KB surfaces corpora_empty + remediation
    eng = create_read_engine(kb_root=kb_root)
    q_resp = eng.kb_query(KbQueryRequest(query="CANN"))
    assert q_resp.cards == ()
    assert q_resp.units == ()
    assert "corpora_empty" in q_resp.warnings
    assert q_resp.remediation == doc_rep.remediation

    rc_q = kb_cli.main(["--json", "--kb-root", str(kb_root), "query", "CANN"])
    assert rc_q == 0
    q_payload = json.loads(capsys.readouterr().out)["payload"]
    assert q_payload["cards"] == []
    assert q_payload["units"] == []
    assert "corpora_empty" in q_payload["warnings"]
    assert q_payload["remediation"] == doc_rep.remediation

    assert {path: path.read_bytes() if path.is_file() else None for path in kb_root.rglob("*")} == before_read
    assert not cfg.exists()

    # 3. Recover via `mindie kb sync --offline-bundle <tar.gz>` (including wrapped directory tarball)
    bundle = _make_corpora_tarball(tmp_path / "mindie-corpora-0.2.0.tar.gz", wrapped_dir="corpora")
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{sha}  {bundle.name}\n", encoding="utf-8", newline="\n")

    rc_sync = kb_cli.main(
        ["--json", "--kb-root", str(kb_root), "sync", "--offline-bundle", str(bundle)]
    )
    assert rc_sync == 0
    sync_json = json.loads(capsys.readouterr().out)
    assert sync_json["payload"]["unit_count"] == 1

    # 4. After offline sync, kb doctor and kb query are healthy with 0 warnings!
    doc_after = maintenance.run_doctor(kb_root=kb_root, config_home=cfg)
    assert doc_after.ok is True
    assert doc_after.severity == "ok"
    assert doc_after.warnings == ()
    assert doc_after.unit_count == 1

    q_after = create_read_engine(kb_root=kb_root).kb_query(KbQueryRequest(query="CANN"))
    assert q_after.warnings == ()
    assert q_after.remediation is None
    assert [(card.unit_id, card.revision) for card in q_after.cards] == [("unit-cann-offline-smoke", 1)]
    assert [(unit.unit_id, unit.revision) for unit in q_after.units] == [("unit-cann-offline-smoke", 1)]
