# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for knowledge write/C6/sync/publish/maintenance/CLI."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.outcome import Deadline, OutcomeState, StateCorruptError
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.knowledge import cli as kb_cli
from mindie_agent.knowledge.api import (
    CORPUS_SCHEMA_VERSION,
    DistillMaterial,
    DistillProposal,
    ForgeKind,
    KbQueryRequest,
    UnitProvenance,
    UnitTriggers,
)
from mindie_agent.knowledge.distill import (
    allows_capture,
    allows_publication,
    compact_unit_body,
    compute_scope_digest,
    parse_distill_payload,
    run_distill,
    value_gate,
)
from mindie_agent.knowledge.git_host import (
    BareGitPushAdapter,
    GitHubAdapter,
    build_git_host_adapter,
)
from mindie_agent.knowledge.maintenance import (
    RetrievalEvalCase,
    evaluate_retrieval_suite,
    run_doctor,
    run_lint,
    run_publication_check,
    run_redact_check,
)
from mindie_agent.knowledge.publish import reconcile_intents, run_publish
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import build_snapshot
from mindie_agent.knowledge.state_store import (
    SCHEMA_USER_VERSION,
    KbStateStore,
    inspect_db_health,
    list_recent_rejected_readonly,
)
from mindie_agent.knowledge.sync import run_sync


def _build_deterministic_bundle(corpus_dir: Path, bundle_dir: Path) -> tuple[Path, Path]:
    """Create deterministic corpora-bundle.tar.gz + SHA256SUMS for offline sync tests."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tar_path = bundle_dir / "corpora-bundle.tar.gz"
    sums_path = bundle_dir / "SHA256SUMS"
    entries: list[Path] = []
    for name in ("corpus-manifest.json", "nodes", "vocab", "evidence"):
        p = corpus_dir / name
        if p.is_file():
            entries.append(p)
        elif p.is_dir():
            entries.extend(c for c in sorted(p.rglob("*")) if c.is_file() and not c.is_symlink())

    def _reset_info(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 1767225600
        ti.mode = 0o644
        return ti

    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for file_path in sorted(entries, key=lambda item: item.relative_to(corpus_dir).as_posix()):
            tf.add(file_path, arcname=file_path.relative_to(corpus_dir).as_posix(), recursive=False, filter=_reset_info)
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    sums_path.write_text(f"{digest}  corpora-bundle.tar.gz\n", encoding="utf-8", newline="\n")
    return tar_path, sums_path

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _run_git(cwd: Path, *args: str) -> str:
    git_bin = resolve_git()
    assert git_bin is not None
    res = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(cwd), *args),
            deadline=Deadline.from_timeout(30.0),
            env_overrides=(("GIT_TERMINAL_PROMPT", "0"),),
        )
    )
    assert res.outcome is OutcomeState.SUCCEEDED, res.stderr.decode("utf-8", errors="replace")
    return res.stdout.decode("utf-8", errors="replace").strip()


def _make_unit_md(
    unit_id: str,
    *,
    tier: str = "L2",
    category: str = "sop",
    evidence_strength: str = "reproduced_empirical",
    revision: int = 1,
    status: str = "active",
    title: str = "AclGraph Capture Guard",
    summary: str = "Guard static aclgraph capture invariants on Ascend.",
    inherits_from: list[str] | None = None,
    replaced_by: list[str] | None = None,
    evidence_refs: list[str] | None = None,
    keywords: list[str] | None = None,
    body: str = "## Procedure\n\nVerify Ascend910_93 static graph capture invariants cleanly.\n",
) -> str:
    lines = [
        "---",
        "schema: mindie-graded-unit/1",
        f"id: {unit_id}",
        f"revision: {revision}",
        f"tier: {tier}",
        f"category: {category}",
        f"evidence_strength: {evidence_strength}",
        f"status: {status}",
        f"title: {title}",
        f"summary: {summary}",
        "conditions:",
        "  soc: [Ascend910_93]",
        "  framework: [vllm-ascend>=0.7.0]",
    ]
    if keywords:
        lines.append("triggers:")
        lines.append("  keywords:")
        for kw in keywords:
            lines.append(f"    - {kw}")
    if inherits_from:
        lines.append("inherits_from:")
        for p in inherits_from:
            lines.append(f"  - {p}")
    if replaced_by:
        lines.append("replaced_by:")
        for r in replaced_by:
            lines.append(f"  - {r}")
    lines.extend(
        [
            "provenance:",
            "  source_type: commit",
            "  source_locator: ascend/vllm-ascend@1234567890abcdef:graph.py",
        ]
    )
    if evidence_refs:
        lines.append("  evidence_refs:")
        for er in evidence_refs:
            lines.append(f"    - {er}")
    lines.append("---")
    lines.append("")
    lines.append(body.rstrip("\n"))
    return "\n".join(lines) + "\n"


def _make_minimal_corpus(root: Path) -> Path:
    (root / "nodes" / "_common").mkdir(parents=True, exist_ok=True)
    (root / "nodes" / "vllm-ascend" / "aclgraph").mkdir(parents=True, exist_ok=True)
    (root / "vocab").mkdir(parents=True, exist_ok=True)
    (root / "evidence" / "vllm-ascend").mkdir(parents=True, exist_ok=True)

    (root / "evidence" / "vllm-ascend" / "capture-proof.json").write_text(
        json.dumps({"verified": True}) + "\n", encoding="utf-8", newline="\n"
    )
    (root / "nodes" / "_common" / "unit-ascend-global-baseline.md").write_text(
        _make_unit_md(
            "unit-ascend-global-baseline",
            tier="L1",
            category="axiom",
            evidence_strength="hardware_spec",
            title="Ascend Global Baseline",
            summary="Global memory alignment axiom.",
            keywords=["memory", "alignment", "ascend"],
        ),
        encoding="utf-8",
        newline="\n",
    )
    (root / "nodes" / "vllm-ascend" / "aclgraph" / "unit-aclgraph-capture-sop.md").write_text(
        _make_unit_md(
            "unit-aclgraph-capture-sop",
            tier="L2",
            category="sop",
            inherits_from=["unit-ascend-global-baseline"],
            evidence_refs=["docs/evidence/capture-proof.json"],
            keywords=["aclgraph", "capture", "static"],
        ),
        encoding="utf-8",
        newline="\n",
    )
    (root / "corpus-manifest.json").write_text(
        json.dumps(
            {
                "schema": CORPUS_SCHEMA_VERSION,
                "corpus_version": "0.2.0",
                "unit_schema": "mindie-graded-unit/1",
                "nodes_dir": "nodes",
                "vocab_dir": "vocab",
                "evidence_dir": "evidence",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "vocab" / "vocab-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-vocab/1",
                "version": "1.0.0",
                "files": ["ascend_compounds.yaml", "cjk_en_aliases.yaml", "stopwords.yaml"],
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "vocab" / "ascend_compounds.yaml").write_text("aclgraph: [acl, graph]\n", encoding="utf-8", newline="\n")
    (root / "vocab" / "cjk_en_aliases.yaml").write_text("groups:\n  - [图模式, aclgraph]\n", encoding="utf-8", newline="\n")
    (root / "vocab" / "stopwords.yaml").write_text("stopwords: [the, and]\n", encoding="utf-8", newline="\n")
    return root


def _build_gitleaks_cli(tmp_path: Path, *, leak: bool = False) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    py_driver = tmp_path / "gitleaks_driver.py"
    if leak:
        driver_body = (
            "import json, sys\n"
            "if 'version' in sys.argv:\n"
            "    print('8.30.1')\n"
            "    sys.exit(0)\n"
            "print(json.dumps([{'File': 'item_0000_unit-contrib-sample.md', 'RuleID': 'generic-api-key', 'StartLine': 1, 'StartColumn': 1, 'Secret': 'abc'}]))\n"
            "sys.exit(1)\n"
        )
    else:
        driver_body = (
            "import sys\n"
            "if 'version' in sys.argv:\n"
            "    print('8.30.1')\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
    py_driver.write_text(driver_body, encoding="utf-8")
    if os.name == "nt":
        cmd = tmp_path / "gitleaks.cmd"
        cmd.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_driver}" %*\r\nexit /b %ERRORLEVEL%\r\n',
            encoding="utf-8",
        )
        return cmd
    script = tmp_path / "gitleaks"
    script.write_text(f"#!{sys.executable}\n{driver_body}", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _make_distill_proposal(
    unit_id: str = "unit-local-aclgraph-guard",
    *,
    node_path: str = "vllm-ascend/aclgraph",
    tier: str = "L2",
    category: str = "sop",
    evidence_strength: str = "single_observation",
    body: str = "## Verified Procedure\n\nPin workspace buffers before aclgraph capture to avoid stale addresses.\n",
    source_locator: str = "ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py",
    ablation_receipt: dict[str, Any] | None = None,
    supersedes: tuple[str, ...] = (),
) -> tuple[tuple[DistillMaterial, ...], DistillProposal]:
    materials = (
        DistillMaterial(
            kind="experiment",
            outcome="verified",
            source_locator=source_locator,
            content="Verified deterministic graph capture with pinned workspace buffers.",
            evidence_refs=(source_locator,),
            repetitions=2,
        ),
    )
    proposal = DistillProposal(
        unit_id=unit_id,
        node_path=node_path,
        tier=tier,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        evidence_strength=evidence_strength,  # type: ignore[arg-type]
        title="Pin Workspace Buffers Before AclGraph Capture",
        summary="Pin workspace buffers before aclgraph capture on Ascend910_93.",
        conditions={"soc": ["Ascend910_93"], "framework": ["vllm-ascend>=0.7.0"]},
        triggers=UnitTriggers(keywords=("aclgraph", "workspace", "capture")),
        inherits_from=(),
        provenance=UnitProvenance(
            source_type="experiment",
            source_locator=source_locator,
            evidence_refs=(source_locator,),
            ablation_receipt=ablation_receipt,
            supersedes=supersedes,
        ),
        body=body,
    )
    return materials, proposal


# ---------------------------------------------------------------------------
# 1. state_store.py Tests (4-table DDL, irreversible trigger, 0-create health)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_state_store_ddl_irreversible_trigger_and_zero_create_health(
    tmp_path: Path,
) -> None:
    db_dir = tmp_path / "kb_missing"
    db_path = db_dir / "kb-state.sqlite3"

    # Zero-create inspect_db_health on missing DB
    health, detail = inspect_db_health(db_path)
    assert health == "missing"
    assert detail == "not_initialized"
    assert not db_dir.exists()
    assert not db_path.exists()

    # Orphan -wal without main DB -> corrupt, 0 files created
    db_dir.mkdir(parents=True)
    Path(f"{db_path}-wal").write_bytes(b"orphan")
    health, detail = inspect_db_health(db_path)
    assert health == "corrupt"
    assert detail == "orphan_wal_without_main_db"
    assert not db_path.exists()
    Path(f"{db_path}-wal").unlink()

    # Zero-byte DB -> corrupt
    db_path.write_bytes(b"")
    health, detail = inspect_db_health(db_path)
    assert health == "corrupt"
    assert detail == "zero_byte_database"
    db_path.unlink()

    # Symlink DB -> corrupt
    real_target = tmp_path / "other.db"
    real_target.write_bytes(b"abc")
    db_path.symlink_to(real_target)
    health, detail = inspect_db_health(db_path)
    assert health == "corrupt"
    assert detail == "symlink_disallowed"
    db_path.unlink()

    # Full 4-table DDL + PRAGMA user_version + irreversible trigger
    store = KbStateStore(db_path)
    store.initialize()
    assert inspect_db_health(db_path) == ("ok", "healthy")

    conn = open_database(db_path)
    assert conn is not None
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"rejected_history", "publish_intents", "summary_ledger", "meta"} <= tables
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert "trg_meta_local_only_immutable" in triggers
    finally:
        conn.close()

    # Irreversible origin_tier='local-only' enforced both in Python and SQLite trigger
    assert store.record_unit_origin("unit-secret-local", "local-only") == "local-only"
    assert store.record_unit_origin("unit-secret-local", "contribute", sticky=True) == "local-only"
    with pytest.raises(sqlite3.IntegrityError, match="irreversible"):
        store.record_unit_origin("unit-secret-local", "contribute", sticky=False)

    # SummaryLedger claim & replay block
    claimed, st = store.claim_summary_call("digest-1", model_id="m1")
    assert claimed is True and st == "claimed"
    store.update_summary_call("digest-1", state="outcome_unknown", error_code="timeout")
    claimed2, st2 = store.claim_summary_call("digest-1", model_id="m1")
    assert claimed2 is False and st2 == "outcome_unknown"

    # Rejected history & publish intents
    row_id = store.record_rejected(
        scope_digest="sha256:abc",
        summary="Bad heuristic",
        conditions={"soc": "Ascend910_93"},
        reason="refuted",
    )
    assert row_id > 0
    assert len(store.query_rejected("sha256:abc")) == 1


@pytest.mark.tier1
def test_state_store_wal_reader_and_writer_contention_across_processes(tmp_path: Path) -> None:
    db_path = tmp_path / "kb-state.sqlite3"
    store = KbStateStore(db_path)
    store.record_rejected(
        scope_digest="sha256:parent",
        summary="committed",
        conditions={},
        reason="refuted",
    )
    child_code = """\
import sqlite3
import sys

from mindie_agent.core.outcome import Deadline
from mindie_agent.knowledge.state_store import KbStateStore

store = KbStateStore(sys.argv[1])
blocked = sys.argv[2] == "blocked"
(parent_entry,) = store.query_rejected("sha256:parent", deadline=Deadline.from_timeout(2))
assert parent_entry.summary == ("committed" if blocked else "updated")
try:
    row_id = store.record_rejected(
        scope_digest="sha256:child",
        summary="child write",
        conditions={},
        reason="refuted",
        deadline=Deadline.from_timeout(0.3 if blocked else 2),
    )
except TimeoutError as exc:
    assert blocked
    assert isinstance(exc.__cause__, sqlite3.OperationalError)
    assert "locked" in str(exc.__cause__).lower()
    print("writer blocked by SQLite lock")
else:
    assert not blocked and row_id > 0
    print("writer committed")
"""

    def run_child(lock_state: str) -> str:
        result = run_owned(
            ProcessSpec(
                argv=(sys.executable, "-B", "-c", child_code, str(db_path), lock_state),
                cwd=Path(__file__).resolve().parents[2],
                deadline=Deadline.from_timeout(5),
            )
        )
        assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode(errors="replace")
        return result.stdout.decode().strip()

    conn = open_database(db_path)
    assert conn is not None
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE rejected_history SET summary = ? WHERE scope_digest = ?", ("updated", "sha256:parent"))
        assert run_child("blocked") == "writer blocked by SQLite lock"
        conn.commit()
    finally:
        conn.close()

    assert store.query_rejected("sha256:child") == ()
    assert run_child("released") == "writer committed"
    (child_entry,) = store.query_rejected("sha256:child")
    assert child_entry.summary == "child write"
    assert inspect_db_health(db_path) == ("ok", "healthy")


@pytest.mark.tier1
@pytest.mark.parametrize("damage", ("schema", "rejected-data-page"))
def test_avoidance_history_rejects_an_unhealthy_present_database(tmp_path: Path, damage: str) -> None:
    kb_root = tmp_path / "kb"
    db_path = kb_root / "kb-state.sqlite3"
    assert list_recent_rejected_readonly(db_path) == ()
    assert not kb_root.exists()

    store = KbStateStore(db_path)
    store.record_rejected(
        scope_digest="sha256:guard-history",
        summary="Capture removed the stream guard.",
        conditions={"soc": "Ascend910_93"},
        reason="reproduced regression",
    )
    history = list_recent_rejected_readonly(db_path)
    assert [entry.summary for entry in history] == ["Capture removed the stream guard."]
    assert history[0].conditions == {"soc": "Ascend910_93"}

    if damage == "schema":
        conn = open_database(db_path)
        try:
            conn.execute("DROP TABLE rejected_history")
        finally:
            conn.close()
        with pytest.raises(StateCorruptError, match="missing_required_tables:rejected_history"):
            list_recent_rejected_readonly(db_path)
    else:
        conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True))
        try:
            page_size = conn.execute("PRAGMA page_size").fetchone()[0]
            root_page = conn.execute(
                "SELECT rootpage FROM sqlite_master WHERE name = 'rejected_history'"
            ).fetchone()[0]
        finally:
            conn.close()
        with db_path.open("r+b") as db:
            # Corrupt the history B-tree while leaving sqlite_master and its schema readable.
            db.seek((root_page - 1) * page_size)
            db.write(b"\xff")
        assert inspect_db_health(db_path) == ("ok", "healthy")
        with pytest.raises(sqlite3.DatabaseError, match="malformed"):
            list_recent_rejected_readonly(db_path)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("schema", "extra_fields", "error"),
    [
        ("mindie-distill-candidate/1", {}, "requires a supported or verified verdict"),
        ("mindie-distill-candidate/1", {"verdict": "  "}, "requires a supported or verified verdict"),
        ("mindie-distill-candidate/1", {"verdict": "refuted"}, "requires a supported or verified verdict"),
        (None, {}, "Unsupported distill schema"),
        ("mindie-distill-input/99", {}, "Unsupported distill schema"),
        ("mindie-distill-input/2", {"materials": []}, "Conflicting fields"),
        ("mindie-distill-candidate/1", {"materials": [], "verdict": "verified"}, "Conflicting fields"),
        ("mindie-distill-input/1", {}, "Conflicting fields"),
    ],
)
def test_distill_cli_rejects_evidence_without_an_unambiguous_schema_and_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    schema: str | None, extra_fields: dict[str, Any], error: str,
) -> None:
    kb_root = tmp_path / "kb"
    config = tmp_path / "config"
    write_consent(
        tier=ConsentTier.LOCAL_ONLY, project_roots=[str(tmp_path)], updated_by="tester", config_home=config
    )
    payload = {
        "title": "Capture stream guard",
        "observation": "Guarded graph capture completed across three trials.",
        "domain": "aclgraph",
        "evidence_refs": ["measurements/capture.json"],
        **extra_fields,
    }
    if schema is not None:
        payload["schema"] = schema
    source = tmp_path / "distill.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    status = kb_cli.main([
        "--json", "--kb-root", str(kb_root), "--config-home", str(config),
        "distill", "--workspace-root", str(tmp_path), "--input-file", str(source),
    ])
    assert status != 0
    assert error in capsys.readouterr().out
    assert not kb_root.exists()


@pytest.mark.tier0
def test_distill_dispatch_preserves_explicit_materials_and_verified_candidate(tmp_path: Path) -> None:
    state, workspace, materials, _ = parse_distill_payload({
        "schema": "mindie-distill-input/1",
        "task_state": "verified_milestone",
        "workspace_root": str(tmp_path),
        "materials": [{
            "kind": "diagnosis", "outcome": "verified",
            "source_locator": "measurements/capture.json", "content": "Capture passed.",
        }],
    })
    assert (state, workspace, materials[0].outcome) == ("verified_milestone", tmp_path, "verified")

    state, _, materials, proposal = parse_distill_payload({
        "schema": "mindie-distill-candidate/1",
        "verdict": "verified",
        "title": "Capture stream guard",
        "observation": "Capture passed with the guard enabled.",
        "domain": "aclgraph",
        "evidence_refs": ["measurements/capture.json"],
    }, default_workspace_root=tmp_path)
    assert (state, materials[0].outcome) == ("completed", "verified")
    assert proposal is not None and "Capture passed with the guard enabled." in proposal.body


# ---------------------------------------------------------------------------
# 2. distill.py Tests (proposal-first, Track 1 redaction, value_gate, sticky)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_distill_milestone_consent_redaction_value_gate_and_sticky_origin(tmp_path: Path) -> None:
    github_pat = "ghp_" + "1234567890abcdefghij1234567890abcd"
    home_path = "/Users/" + "alice"

    kb_root = tmp_path / "kb"
    cfg_home = tmp_path / "cfg"
    ws = tmp_path / "workspace"
    ws.mkdir()
    write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)

    materials, proposal = _make_distill_proposal(
        body=(
            "## Procedure\n\n"
            f"Never hardcode {home_path}/private/repo or token={github_pat}.\n"
            "Always pin workspace buffers before aclgraph capture.\n"
        )
    )

    # Rejects Stop / in_flight
    bad_state = run_distill(
        task_state="Stop", workspace_root=ws, materials=materials, proposal=proposal, kb_root=kb_root, config_home=cfg_home
    )
    assert not bad_state.ok and "invalid_task_state" in bad_state.reason

    # Rejects unauthorized workspace outside project_roots
    other_ws = tmp_path / "other_ws"
    other_ws.mkdir()
    assert not allows_capture(other_ws, config_home=cfg_home).allowed
    denied = run_distill(
        task_state="verified_milestone",
        workspace_root=other_ws,
        materials=materials,
        proposal=proposal,
        kb_root=kb_root,
        config_home=cfg_home,
    )
    assert not denied.ok and denied.reason.startswith("consent_denied:")

    # Successful proposal-first distill (<100ms, model_calls=0, Track-1 redacted, repo@sha:path preserved)
    receipt = run_distill(
        task_state="verified_milestone",
        workspace_root=ws,
        materials=materials,
        proposal=proposal,
        kb_root=kb_root,
        config_home=cfg_home,
    )
    assert receipt.ok is True
    assert receipt.action == "written"
    assert receipt.model_calls == 0
    assert receipt.origin_tier == "local-only"
    assert receipt.redaction_hits >= 2
    assert receipt.snapshot_digest.startswith("sha256:")

    written_md = (kb_root / "local" / "nodes" / "vllm-ascend" / "aclgraph" / "unit-local-aclgraph-guard.md").read_text(
        encoding="utf-8"
    )
    assert home_path not in written_md
    assert github_pat not in written_md
    assert "ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py" in written_md

    # Immediately queryable via pure read-only KnowledgeEngine
    engine = create_read_engine(kb_root=kb_root)
    q_resp = engine.kb_query(
        KbQueryRequest(
            query="pin workspace buffers aclgraph capture",
            conditions={"soc": "Ascend910_93", "framework": "vllm-ascend>=0.7.0"},
        )
    )
    assert any(c.unit_id == "unit-local-aclgraph-guard" for c in q_resp.cards)

    # Upgrade consent to contribute-kb -> REQ-026 fail-closed without project_path, allowed with project_path=ws
    write_consent(tier=ConsentTier.CONTRIBUTE_KB, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)
    assert not allows_publication("https://example.org/org/repo.git", config_home=cfg_home).allowed
    assert allows_publication("https://example.org/org/repo.git", project_path=ws, config_home=cfg_home).allowed
    mats2, prop2 = _make_distill_proposal(
        body="## Updated Procedure\n\nPin workspace buffers and validate graph replay parity.\n"
    )
    rec2 = run_distill(
        task_state="completed", workspace_root=ws, materials=mats2, proposal=prop2, kb_root=kb_root, config_home=cfg_home
    )
    assert rec2.ok and rec2.origin_tier == "local-only"

    # value_gate rejects L4 reproduced_empirical without ablation_receipt & rejected_history duplicates
    l4_mats, l4_prop = _make_distill_proposal(
        unit_id="unit-l4-no-receipt", tier="L4", category="mutator", evidence_strength="reproduced_empirical"
    )
    ok_vg, reason_vg = value_gate(l4_prop, l4_mats)
    assert not ok_vg and "independent_verified_captures" in reason_vg

    store = KbStateStore(kb_root / "kb-state.sqlite3")
    scope = compute_scope_digest(prop2.node_path, prop2.conditions)
    store.record_rejected(
        scope_digest=scope, summary=prop2.summary, conditions=prop2.conditions, reason="regressed"
    )
    ok_dup, reason_dup = value_gate(prop2, mats2, store=store)
    assert not ok_dup and reason_dup == "matches_rejected_history"

    # compact_unit_body enforces <= 8 KiB
    huge = "| col1 | col2 |\n| --- | --- |\n" + ("| " + "x" * 200 + " | " + "y" * 200 + " |\n") * 40
    compacted = compact_unit_body(huge)
    assert len(compacted.encode("utf-8")) <= 8192


# ---------------------------------------------------------------------------
# 3. sync.py Tests (atomic feeds swap, NEVER touches local/, rejects tampered)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_sync_offline_bundle_preserves_local_and_rejects_poisoned(tmp_path: Path) -> None:
    corpus_dir = _make_minimal_corpus(tmp_path / "corpus")
    bundle_dir = tmp_path / "bundle"
    tar_path, sums_path = _build_deterministic_bundle(corpus_dir, bundle_dir)

    kb_root = tmp_path / "kb"
    missing_rc = run_sync(kb_root=kb_root, offline_bundle=bundle_dir / "missing.tar.gz")
    assert missing_rc.error_code == "sync_validation_failed"
    assert not kb_root.exists()

    # Pre-seed local/ file that sync MUST NEVER touch
    local_file = kb_root / "local" / "nodes" / "vllm-ascend" / "aclgraph" / "unit-my-local-note.md"
    local_file.parent.mkdir(parents=True)
    local_content = _make_unit_md("unit-my-local-note", title="Local Only Note")
    local_file.write_text(local_content, encoding="utf-8", newline="\n")
    before_sha = hashlib.sha256(local_file.read_bytes()).hexdigest()

    rc = run_sync(kb_root=kb_root, offline_bundle=tar_path)
    assert rc.ok is True
    assert rc.changed is True
    assert rc.unit_count == 3  # 2 feed + 1 local
    assert rc.local_unit_count == 1
    assert hashlib.sha256(local_file.read_bytes()).hexdigest() == before_sha
    pointers = tuple(kb_root / folder / "active-pointer.json" for folder in ("feeds", "snapshots"))
    before_pointers = tuple(pointer.read_bytes() for pointer in pointers)

    # Corrupt SHA256SUMS -> rejected, active feed preserved
    sums_path.write_text("0" * 64 + "  corpora-bundle.tar.gz\n", encoding="utf-8", newline="\n")
    bad_rc = run_sync(kb_root=kb_root, offline_bundle=tar_path)
    assert bad_rc.ok is False
    assert bad_rc.error_code == "sync_validation_failed"
    assert bad_rc.feeds_digest == rc.feeds_digest
    assert not tuple(kb_root.glob("kb-state.sqlite3*"))

    # Poisoned bundle with .py script inside nodes/ -> rejected
    (corpus_dir / "nodes" / "evil.py").write_text("print('pwn')\n", encoding="utf-8", newline="\n")
    poison_tar, _ = _build_deterministic_bundle(corpus_dir, tmp_path / "poison_bundle")
    poison_rc = run_sync(kb_root=kb_root, offline_bundle=poison_tar)
    assert poison_rc.ok is False
    assert "script" in poison_rc.message.lower()
    assert not tuple(kb_root.glob("kb-state.sqlite3*"))
    assert tuple(pointer.read_bytes() for pointer in pointers) == before_pointers


# ---------------------------------------------------------------------------
# 4. publish.py & git_host.py Tests (fail-closed, intents, unknown, reconcile, BareGit, HTTP adapters)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.tier1
def test_publish_fail_closed_bare_git_unknown_reconcile_and_receipt_honesty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kb_root = tmp_path / "kb"
    cfg_home = tmp_path / "cfg"
    ws = tmp_path / "ws"
    ws.mkdir()

    # Seed a local-only unit first -> verify publish blocks it even after upgrading consent
    write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)
    mats_lo, prop_lo = _make_distill_proposal(unit_id="unit-irreversible-local")
    assert run_distill(
        task_state="completed", workspace_root=ws, materials=mats_lo, proposal=prop_lo, kb_root=kb_root, config_home=cfg_home
    ).ok

    write_consent(tier=ConsentTier.CONTRIBUTE_KB, project_roots=[str(ws)], updated_by="tester", config_home=cfg_home)
    bare_remote = tmp_path / "org" / "remote.git"
    bare_remote.mkdir(parents=True)
    _run_git(bare_remote, "init", "--bare", "-b", "main")
    seed_repo = tmp_path / "seed"
    seed_repo.mkdir()
    _run_git(seed_repo, "init", "-b", "main")
    _run_git(seed_repo, "config", "user.name", "tester")
    _run_git(seed_repo, "config", "user.email", "tester@example.org")
    (seed_repo / "README.md").write_text("# Remote\n", encoding="utf-8")
    _run_git(seed_repo, "add", "README.md")
    _run_git(seed_repo, "commit", "-m", "init")
    _run_git(seed_repo, "remote", "add", "origin", str(bare_remote))
    _run_git(seed_repo, "push", "origin", "main")

    # Attempting to publish local-only unit -> blocked (local_only_unit_forbidden)
    r_lo = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-irreversible-local",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
    )
    assert not r_lo.ok and r_lo.error_code == "local_only_unit_forbidden"

    # Now distill a contribute-eligible unit
    mats_c, prop_c = _make_distill_proposal(unit_id="unit-contrib-sample")
    rec_c = run_distill(
        task_state="completed", workspace_root=ws, materials=mats_c, proposal=prop_c, kb_root=kb_root, config_home=cfg_home
    )
    assert rec_c.ok and rec_c.origin_tier == "contribute"

    # Fail-Closed: missing Gitleaks binary blocks outbound publish
    monkeypatch.setenv("MINDIE_GITLEAKS_BIN", str(tmp_path / "absent-gitleaks"))
    r_nogl = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-sample",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
    )
    assert not r_nogl.ok and r_nogl.state == "rejected" and r_nogl.error_code == "outbound_redaction_blocked"

    # Discover the scanner on PATH and fail closed on reported findings.
    monkeypatch.delenv("MINDIE_GITLEAKS_BIN")
    gl_leak = _build_gitleaks_cli(tmp_path / "gl_leak", leak=True)
    gl_ok = _build_gitleaks_cli(tmp_path / "gl_ok")
    original_path = os.environ["PATH"]
    monkeypatch.setenv("PATH", str(gl_leak.parent), prepend=os.pathsep)
    r_leak = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-sample",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
    )
    assert not r_leak.ok and r_leak.error_code == "outbound_redaction_blocked"
    assert _run_git(bare_remote, "branch", "--list").strip() == "* main"

    # A clean scan permits the branch to be pushed to the isolated bare repo.
    monkeypatch.setenv("PATH", os.pathsep.join((str(gl_ok.parent), original_path)))
    r_ok = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-sample",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
        adapter=BareGitPushAdapter(),
    )
    assert r_ok.ok is True
    assert r_ok.state == "submitted"
    assert r_ok.branch_name.startswith("contrib/pub-")
    assert r_ok.pr_url and r_ok.branch_name in r_ok.pr_url
    remote_branches = _run_git(bare_remote, "branch", "--list")
    assert r_ok.branch_name in remote_branches

    # Real HTTP 504 Gateway Timeout during forge PR -> freezes to state='unknown', blocks next publish, then --reconcile resolves!
    class _GatewayTimeoutHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(504)
            self.end_headers()
            self.wfile.write(b'{"message":"gateway timeout"}')

        def do_POST(self) -> None:
            self.send_response(504)
            self.end_headers()
            self.wfile.write(b'{"message":"gateway timeout"}')

        def log_message(self, format: str, *args: object) -> None:
            return

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    timeout_srv = HTTPServer(("127.0.0.1", 0), _GatewayTimeoutHandler)
    timeout_port = timeout_srv.server_address[1]
    timeout_thread = threading.Thread(target=timeout_srv.serve_forever, daemon=True)
    timeout_thread.start()
    try:
        mats_c2, prop_c2 = _make_distill_proposal(unit_id="unit-contrib-timeout")
        assert run_distill(
            task_state="completed", workspace_root=ws, materials=mats_c2, proposal=prop_c2, kb_root=kb_root, config_home=cfg_home
        ).ok
        r_to = run_publish(
            target_repo=bare_remote.as_posix(),
            forge="github",
            unit_ids=("unit-contrib-timeout",),
            kb_root=kb_root,
            config_home=cfg_home,
            project_path=ws,
            adapter=GitHubAdapter(api_base=f"http://127.0.0.1:{timeout_port}"),
            gitleaks_bin=gl_ok,
        )
        assert not r_to.ok and r_to.state == "unknown" and r_to.error_code == "forge_timeout_unknown", r_to.message
    finally:
        timeout_srv.shutdown()
        timeout_srv.server_close()
        timeout_thread.join(timeout=2.0)

    # Next publish immediately blocked until reconciled
    r_blk = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-timeout",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
        gitleaks_bin=gl_ok,
    )
    assert not r_blk.ok and r_blk.error_code == "unresolved_publish_intent"

    # Read-only reconcile does NOT mutate state
    rec_ro = reconcile_intents(kb_root=kb_root, adapter=BareGitPushAdapter())
    assert len(rec_ro) == 1
    assert rec_ro[0].head_matches is True
    assert rec_ro[0].updated_state is None
    assert len(KbStateStore(kb_root / "kb-state.sqlite3").list_unresolved_intents()) == 1

    # Explicit --mark-resolved closes unknown intent
    rec_done = reconcile_intents(kb_root=kb_root, batch_id=r_to.batch_id, adapter=BareGitPushAdapter(), mark_resolved=True)
    assert rec_done[0].updated_state == "submitted"
    assert len(KbStateStore(kb_root / "kb-state.sqlite3").list_unresolved_intents()) == 0

    # Receipt Honesty: remote PR succeeds, local SQLite receipt update fails -> ok=True + receipt_unconfirmed=True
    mats_c3, prop_c3 = _make_distill_proposal(unit_id="unit-contrib-honesty")
    assert run_distill(
        task_state="completed", workspace_root=ws, materials=mats_c3, proposal=prop_c3, kb_root=kb_root, config_home=cfg_home
    ).ok
    db_path = kb_root / "kb-state.sqlite3"
    conn = open_database(db_path)
    assert conn is not None
    try:
        conn.execute("""
            CREATE TRIGGER reject_submitted_receipt
            BEFORE UPDATE OF state ON publish_intents
            WHEN NEW.state = 'submitted'
            BEGIN
                SELECT RAISE(ABORT, 'receipt storage unavailable');
            END
        """)
    finally:
        conn.close()

    r_hon = run_publish(
        target_repo=str(bare_remote),
        forge="git",
        unit_ids=("unit-contrib-honesty",),
        kb_root=kb_root,
        config_home=cfg_home,
        project_path=ws,
        adapter=BareGitPushAdapter(),
        gitleaks_bin=gl_ok,
    )
    assert r_hon.ok is True
    assert r_hon.receipt_unconfirmed is True
    assert r_hon.receipt_warning and "receipt storage unavailable" in r_hon.receipt_warning
    (pending,) = KbStateStore(db_path).list_unresolved_intents()
    assert pending.batch_id == r_hon.batch_id and pending.state == "intent"
    assert _run_git(bare_remote, "rev-parse", r_hon.branch_name) == pending.expected_head


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("forge", "api_prefix", "branch_path", "pr_path", "list_query", "auth_headers", "branch_response"),
    (
        pytest.param(
            "github", "", "/repos/org/repo/git/ref/heads/contrib%2Fb1", "/repos/org/repo/pulls",
            "state=all&head=org%3Acontrib%2Fb1&base=release%2Fmain",
            {"Authorization": "Bearer test-token", "X-GitHub-Api-Version": "2022-11-28"},
            {"object": {"sha": "a" * 40}}, id="github",
        ),
        pytest.param(
            "gitcode", "/api/v5", "/repos/org/repo/branches/contrib%2Fb1", "/repos/org/repo/pulls",
            "state=all&head=contrib%2Fb1&base=release%2Fmain",
            {"Authorization": "Bearer test-token"}, {"commit": {"sha": "b" * 40}}, id="gitcode",
        ),
        pytest.param(
            "gitlab", "/api/v4", "/projects/org%2Frepo/repository/branches/contrib%2Fb1",
            "/projects/org%2Frepo/merge_requests",
            "state=all&source_branch=contrib%2Fb1&target_branch=release%2Fmain",
            {"PRIVATE-TOKEN": "test-token"}, {"commit": {"id": "c" * 40}}, id="gitlab",
        ),
        pytest.param(
            "gitea", "/api/v1", "/repos/org/repo/branches/contrib%2Fb1", "/repos/org/repo/pulls",
            "state=all",
            {"Authorization": "token test-token"}, {"commit": {"id": "d" * 40}}, id="gitea",
        ),
    ),
)
def test_forge_http_adapter_contract(
    forge: ForgeKind,
    api_prefix: str,
    branch_path: str,
    pr_path: str,
    list_query: str,
    auth_headers: dict[str, str],
    branch_response: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing_path = f"{api_prefix}{pr_path}?{list_query}"
    create_path = f"{api_prefix}{pr_path}"
    if forge == "gitlab":
        created_url, number = "https://forge.example/mr/7", 7
        created = {"web_url": created_url, "iid": number}
        payload = {
            "title": "Test contribution", "description": "Evidence and results",
            "source_branch": "contrib/b1", "target_branch": "release/main",
        }
    else:
        created_url, number = f"https://{forge}.example/pr/42", 42
        created = {"html_url": created_url, "number": number}
        payload = {
            "title": "Test contribution", "body": "Evidence and results",
            "head": "contrib/b1", "base": "release/main",
        }
    responses = {
        ("GET", api_prefix + branch_path): (200, branch_response),
        ("GET", listing_path): (200, []),
        ("POST", create_path): (201, created),
    }
    checked_headers = ("Authorization", "PRIVATE-TOKEN", "X-GitHub-Api-Version", "Accept", "Content-Type")
    calls: list[tuple[str, str, dict[str, str], bytes]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def _send(self, code: int, body: Any) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _handle_request(self) -> None:
            headers = {name: self.headers[name] for name in checked_headers if name in self.headers}
            length = int(self.headers.get("Content-Length", "0"))
            calls.append((self.command, self.path, headers, self.rfile.read(length)))
            self._send(*responses.get((self.command, self.path), (404, {"error": "unexpected route"})))

        do_GET = do_POST = _handle_request

    monkeypatch.setenv(f"{forge.upper()}_TOKEN", "test-token")
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with HTTPServer(("127.0.0.1", 0), _Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}{api_prefix}"
            adapter = build_git_host_adapter(forge, api_base=base)
            result = adapter.create_or_update_pr(
                target_repo="org/repo",
                head_branch="contrib/b1",
                base_branch="release/main",
                title="Test contribution",
                body="Evidence and results",
                deadline=Deadline.from_timeout(5),
            )
        finally:
            server.shutdown()
            thread.join()

    assert result == ("submitted", created_url, number)
    assert [(method, path) for method, path, _, _ in calls] == list(responses)
    expected_headers = {"Accept": "application/json", **auth_headers}
    for _, _, headers, body in calls[:2]:
        assert headers == expected_headers
        assert body == b""
    _, _, headers, body = calls[2]
    assert headers == {**expected_headers, "Content-Type": "application/json"}
    assert json.loads(body) == payload


# ---------------------------------------------------------------------------
# 5. maintenance.py & cli.py Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_maintenance_redact_lint_pubcheck_doctor_eval_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = _make_minimal_corpus(tmp_path / "corpus")
    _run_git(corpus, "init", "-b", "main")
    _run_git(corpus, "config", "user.name", "tester")
    _run_git(corpus, "config", "user.email", "tester@example.org")
    _run_git(corpus, "add", "-A")
    _run_git(corpus, "commit", "-m", "base")

    # publication_check passes clean
    pc_ok = run_publication_check(corpus, base_revision="HEAD")
    assert pc_ok.ok is True and pc_ok.unit_count == 2 and pc_ok.evidence_checked == 1

    # Pure git mv subdivision does NOT require revision bump!
    src_u = corpus / "nodes" / "vllm-ascend" / "aclgraph" / "unit-aclgraph-capture-sop.md"
    dst_dir = corpus / "nodes" / "vllm-ascend" / "aclgraph" / "subnode"
    dst_dir.mkdir()
    moved_u = dst_dir / src_u.name
    _run_git(corpus, "mv", src_u.relative_to(corpus).as_posix(), moved_u.relative_to(corpus).as_posix())
    pc_mv = run_publication_check(corpus, base_revision="HEAD")
    assert pc_mv.ok is True

    # Semantic edit without revision bump fails publication_check --base-revision, and lint --bump-revisions fixes it
    moved_u.write_text(moved_u.read_text(encoding="utf-8") + "\nExtra rule.\n", encoding="utf-8", newline="\n")
    pc_fail = run_publication_check(corpus, base_revision="HEAD")
    assert pc_fail.ok is False and any("Revision bump required" in e for e in pc_fail.errors)

    lint_bump = run_lint(corpus, bump_revisions=True, base_rev="HEAD", check_duplicates=True, advisory_max_units=1)
    assert lint_bump.ok is True
    assert "unit-aclgraph-capture-sop" in lint_bump.bumped_units
    assert run_publication_check(corpus, base_revision="HEAD").ok is True

    # redact --check catches secrets in .py source files (exit 3)
    secret_py = tmp_path / "repo_scan" / "app.py"
    secret_py.parent.mkdir()
    home_path = "/Users/" + "alice"
    password = "abc" + "123456"
    secret_py.write_text(
        f'PATH = "{home_path}/code/secret"\nPW = "密码：{password}"\n', encoding="utf-8"
    )
    red_rep = run_redact_check(repo_root=secret_py.parent)
    assert not red_rep.ok and len(red_rep.findings) >= 2
    assert kb_cli.main(["--json", "redact", "--check", "--repo-root", str(secret_py.parent)]) == 3

    # kb doctor creates ZERO files/DBs on missing KB root
    empty_kb = tmp_path / "never_created_kb"
    cfg = tmp_path / "cfg_doc"
    doc_rep = run_doctor(kb_root=empty_kb, config_home=cfg)
    assert doc_rep.ok is True and doc_rep.db_health == "missing"
    assert not empty_kb.exists()
    assert kb_cli.main(["--json", "--kb-root", str(empty_kb), "--config-home", str(cfg), "doctor"]) == 0
    assert not empty_kb.exists()

    # evaluate_retrieval_suite + subdivision invariance
    snap = build_snapshot(feeds_root=corpus)
    eval_rep = evaluate_retrieval_suite(
        snap,
        (
            RetrievalEvalCase(
                name="aclgraph",
                query="aclgraph capture static",
                conditions={"soc": "Ascend910_93", "framework": "vllm-ascend>=0.7.0"},
                expected_unit_ids=("unit-aclgraph-capture-sop",),
                expected_foundation_ids=("unit-ascend-global-baseline",),
                subdivision_moves={"unit-aclgraph-capture-sop": "vllm-ascend/aclgraph/deep/leaf"},
            ),
        ),
    )
    assert eval_rep.recall_at_k == 1.0
    assert eval_rep.mrr == 1.0
    assert eval_rep.subdivision_invariance_passed is True

    # CLI index + query + explain + publication-check + lint dispatch
    idx_kb = tmp_path / "cli_kb"
    assert kb_cli.main(["--json", "--kb-root", str(idx_kb), "index", "--feeds-root", str(corpus)]) == 0
    assert kb_cli.main(["--json", "--kb-root", str(idx_kb), "query", "aclgraph capture", "--feeds-root", str(corpus)]) == 0
    assert kb_cli.main(["--json", "--kb-root", str(idx_kb), "explain", "unit-aclgraph-capture-sop@2", "--feeds-root", str(corpus)]) == 0
    assert kb_cli.main(["--json", "lint", "--root", str(corpus)]) == 0
    assert kb_cli.main(["--json", "publication-check", "--root", str(corpus)]) == 0
    _ = capsys.readouterr()

    # BUG-14: missing --evidence path fails deterministically as USAGE_ERROR (rc=2, reportable=False)
    missing_ev = tmp_path / "does_not_exist_evidence.log"
    rc_missing = kb_cli.main([
        "--json", "distill",
        "--title", "ACLGraph memory overhead check",
        "--observation", "Observed 180MB capture pool overhead on 910B.",
        "--evidence", str(missing_ev),
    ])
    out_missing = json.loads(capsys.readouterr().out)
    assert rc_missing == 2
    assert out_missing["exit_code"] == 2
    assert out_missing["submission"] == "not_sent"
    assert out_missing["reportable"] is False
    assert out_missing["error_code"] == "EVIDENCE_FILE_NOT_FOUND"
    assert str(missing_ev.name) in out_missing["message"]
