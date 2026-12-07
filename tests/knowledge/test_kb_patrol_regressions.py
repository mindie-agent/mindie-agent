# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Cycle 1 live-patrol offline regressions for knowledge (`W2-PATROL-008`, `W2-PATROL-013`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
from mindie_agent.knowledge.cli import main as kb_cli_main
from mindie_agent.knowledge.maintenance import run_publication_check
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import resolve_active_feeds_root
from mindie_agent.knowledge.sync import run_sync

REPO_ROOT = Path(__file__).resolve().parents[2]

_SAMPLE_UNIT_MD = """---
schema: mindie-graded-unit/1
id: unit-aclgraph-capture-guard
revision: 2
tier: L2
category: sop
evidence_strength: software_contract
status: active
title: ACLGraph Capture Guard
summary: Validate Ascend chip and CANN conditions before enabling ACLGraph capture.
conditions:
  ascend_chip: Ascend910_93
  cann_version: ">=8.0"
triggers:
  keywords:
    - aclgraph
    - capture
inherits_from: []
replaced_by: []
provenance:
  source_type: doc
  source_locator: docs/aclgraph.md
---

# ACLGraph Capture Guard

Use static shapes when capturing ACLGraph on Ascend910_93.
"""


def _write_mini_corpus(root: Path) -> Path:
    (root / "nodes" / "vllm-ascend" / "aclgraph").mkdir(parents=True, exist_ok=True)
    (root / "vocab").mkdir(parents=True, exist_ok=True)
    (root / "evidence").mkdir(parents=True, exist_ok=True)
    (root / "corpus-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-corpus/3",
                "corpus_version": "0.2.99-test",
                "nodes_dir": "nodes",
                "vocab_dir": "vocab",
                "evidence_dir": "evidence",
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "nodes" / "vllm-ascend" / "aclgraph" / "unit-aclgraph-capture-guard.md").write_text(
        _SAMPLE_UNIT_MD,
        encoding="utf-8",
        newline="\n",
    )
    return root


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.mark.tier1
def test_w2_patrol_008_kb_feeds_root_override_and_cli_json_positions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """W2-PATROL-008: MINDIE_KB_FEEDS_ROOT works read-only and kb CLI accepts --json/--navigation-only after subcommand."""
    corpus_dir = _write_mini_corpus(tmp_path / "ro_corpus")
    before_tree = _snapshot_tree(corpus_dir)
    empty_kb = tmp_path / "empty_kb"

    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(corpus_dir))
    monkeypatch.setenv("MINDIE_KB_HOME", str(empty_kb))

    # resolve_active_feeds_root honors MINDIE_KB_FEEDS_ROOT by default, but sync can bypass via allow_env_override=False
    feeds_root, release_sha, corpus_ver = resolve_active_feeds_root(empty_kb)
    assert feeds_root == corpus_dir.resolve()
    assert release_sha == ""
    assert corpus_ver == "0.2.99-test"
    assert resolve_active_feeds_root(empty_kb, allow_env_override=False) == (None, "", "0.2.0")

    # CLI accepts --json both before and after subcommand, plus --navigation-only, emitting mindie.result/1
    for argv in (
        ["query", "aclgraph", "--json"],
        ["--json", "query", "aclgraph"],
        ["query", "aclgraph", "--navigation-only", "--json"],
    ):
        rc = kb_cli_main(argv)
        captured = capsys.readouterr()
        assert rc == 0, f"kb {argv} failed: {captured.err}"
        assert captured.err == ""
        env = json.loads(captured.out)
        assert env["schema"] == "mindie.result/1"
        assert env["outcome"] == "succeeded"
        assert env["is_error"] is False
        assert env["exit_code"] == 0
        payload = env["payload"]
        assert len(payload["cards"]) == 1
        assert payload["cards"][0]["unit_id"] == "unit-aclgraph-capture-guard"

    # Zero writes into MINDIE_KB_FEEDS_ROOT and zero files created in empty kb_root
    assert _snapshot_tree(corpus_dir) == before_tree
    assert not empty_kb.exists()

    # kb explain also accepts --json after the subcommand and wraps in mindie.result/1
    rc_exp = kb_cli_main(
        [
            "explain",
            "mindie://vllm-ascend/aclgraph/unit-aclgraph-capture-guard@2",
            "--intent",
            "reference",
            "--json",
        ]
    )
    exp_cap = capsys.readouterr()
    assert rc_exp == 0, f"kb explain failed: {exp_cap.err}"
    assert exp_cap.err == ""
    exp_env = json.loads(exp_cap.out)
    assert exp_env["schema"] == "mindie.result/1"
    exp_payload = exp_env["payload"]
    assert len(exp_payload["units"]) == 1
    assert _snapshot_tree(corpus_dir) == before_tree
    assert not empty_kb.exists()


@pytest.mark.tier1
def test_w2_patrol_013_kb_explain_conditions_not_matched_advises_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2-PATROL-013 (RC3a): unknown conditions deliver reference_only body (ready_to_apply=False); hard mismatch blocks & advises intent='reference'."""
    corpus_dir = _write_mini_corpus(tmp_path / "ro_corpus_013")
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(corpus_dir))

    engine = create_read_engine()
    ref = "mindie://vllm-ascend/aclgraph/unit-aclgraph-capture-guard@2"

    # 1. Default intent='apply' with omitted (unknown) conditions delivers full body with ready_to_apply=False
    resp_unknown = engine.kb_explain(KbExplainRequest(refs=(ref,)))
    assert resp_unknown.ready_to_apply is False
    assert len(resp_unknown.units) == 1
    assert resp_unknown.units[0].unit_id == "unit-aclgraph-capture-guard"
    assert resp_unknown.units[0].applicability_state == "unknown"
    assert resp_unknown.units[0].ready_to_apply is False
    assert resp_unknown.units[0].route == "reference_only"
    assert set(resp_unknown.units[0].missing_conditions) == {"ascend_chip", "cann_version"}
    assert "static shapes" in resp_unknown.units[0].body

    # 2. Hard condition mismatch under intent='apply' STILL blocks body delivery with remediation + input_repair
    mismatched_conditions = {"ascend_chip": "Ascend310P", "cann_version": "7.0"}
    resp_mismatch = engine.kb_explain(
        KbExplainRequest(refs=(ref,), conditions=mismatched_conditions, intent="apply")
    )
    assert resp_mismatch.ready_to_apply is False
    assert resp_mismatch.units == ()
    assert len(resp_mismatch.unresolved) == 1
    entry = resp_mismatch.unresolved[0]
    assert entry["ref"] == ref
    assert entry["error_code"] == "conditions_not_matched"
    assert entry["applicability_state"] == "mismatch"

    reference_args = f"refs=['{ref}'], intent='reference'"
    assert reference_args in entry["remediation"]

    repair = entry["input_repair"]
    assert isinstance(repair, Mapping)
    assert repair["field"] == "intent"
    assert "intent='reference' with explicit @REV refs" in repair["suggestion"]
    assert repair["example"] == f"kb_explain({reference_args})"

    # 3. Following the hint with intent='reference' succeeds immediately
    resp_ref = engine.kb_explain(
        KbExplainRequest(refs=(ref,), conditions=mismatched_conditions, intent="reference")
    )
    assert resp_ref.unresolved == ()
    assert resp_ref.ready_to_apply is False
    assert [unit.ref for unit in resp_ref.units] == [ref]
    assert resp_ref.units[0].applicability_state == "mismatch"
    assert resp_ref.units[0].route == "reference_only"
    assert "static shapes" in resp_ref.units[0].body


@pytest.mark.tier0
def test_w3_patrol_004_uri_normalize_node_prefix_rejects_uri_scheme_and_malformed() -> None:
    """W3-PATROL-004 (RC3a): normalize_node_prefix normalizes mindie:// & nodes/ while rejecting non-mindie schemes and traversal."""
    from mindie_agent.knowledge.uri import normalize_node_prefix

    assert normalize_node_prefix(None) is None
    assert normalize_node_prefix("") is None
    assert normalize_node_prefix("   ") is None
    assert normalize_node_prefix("mindie://") is None
    assert normalize_node_prefix("mindie:///") is None
    assert normalize_node_prefix("/vllm-ascend/") == "vllm-ascend"
    assert normalize_node_prefix("mindie://vllm-ascend") == "vllm-ascend"
    assert normalize_node_prefix("mindie://vllm-ascend/oom") == "vllm-ascend/oom"
    assert normalize_node_prefix("nodes/vllm-ascend/aclgraph/a3") == "vllm-ascend/aclgraph/a3"
    assert normalize_node_prefix("vllm-ascend/aclgraph/a3") == "vllm-ascend/aclgraph/a3"
    assert normalize_node_prefix("vllm-ascend//oom") == "vllm-ascend/oom"
    assert normalize_node_prefix("UPPER") == "upper"
    assert normalize_node_prefix("a\\b") == "a/b"

    for bad_uri in ("http://example.com/vllm-ascend", "https://example.com/a", "file:///etc/passwd"):
        with pytest.raises(ValueError, match="URI scheme"):
            normalize_node_prefix(bad_uri)

    for bad_seg in ("../etc", "_common/sub", "con", "C:\\Windows", "a\x00b"):
        with pytest.raises(ValueError):
            normalize_node_prefix(bad_seg)


def _run_git(cwd: Path, *args: str) -> str:
    git_bin = resolve_git()
    assert git_bin is not None, "git executable required for single-repo sync test"
    res = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(cwd), *args),
            deadline=Deadline.from_timeout(30.0),
            env_overrides=(("GIT_TERMINAL_PROMPT", "0"),),
        )
    )
    assert res.outcome is OutcomeState.SUCCEEDED, res.stderr.decode("utf-8", errors="replace")
    return res.stdout.decode("utf-8", errors="replace").strip()


@pytest.mark.tier0
def test_in_repo_corpora_manifest_and_no_nested_git() -> None:
    """Single-repo authority: REPO_ROOT/corpora/ exists with mindie-corpus/3 manifest and zero nested .git."""
    corpora_dir = REPO_ROOT / "corpora"
    manifest_path = corpora_dir / "corpus-manifest.json"
    assert manifest_path.is_file(), f"Missing in-repo corpora manifest: {manifest_path}"
    assert not (corpora_dir / ".git").exists(), "In-repo corpora/ must not contain a nested .git directory"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "mindie-corpus/3"


@pytest.mark.tier1
def test_in_repo_corpora_publication_report() -> None:
    """Check all 535 units and report any evidence that still requires redaction."""
    report = run_publication_check(REPO_ROOT / "corpora")
    assert report.ok is (not report.redaction_findings)
    assert report.unit_count == 535
    assert report.evidence_checked > 0
    assert report.errors == ()
    assert report.redaction_blocked is bool(report.redaction_findings)


@pytest.mark.tier1
def test_in_repo_corpora_auto_discovered_zero_write_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without MINDIE_KB_FEEDS_ROOT or active-pointer.json, read path auto-discovers REPO_ROOT/corpora zero-write."""
    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT", raising=False)
    monkeypatch.delenv("MINDIE_KB_HOME", raising=False)
    empty_kb = tmp_path / "empty_kb_autodiscover"
    assert not empty_kb.exists()

    feeds_root, release_sha, corpus_ver = resolve_active_feeds_root(empty_kb)
    assert feeds_root == (REPO_ROOT / "corpora").resolve()
    assert release_sha == ""
    assert corpus_ver
    # Sync contract preserved: allow_env_override=False still reports no synced pointer on empty_kb.
    assert resolve_active_feeds_root(empty_kb, allow_env_override=False) == (None, "", "0.2.0")

    engine = create_read_engine(kb_root=empty_kb)
    resp = engine.kb_query(KbQueryRequest(query="aclgraph"))
    assert len(resp.cards) > 0, "Auto-discovered in-repo corpora/ must return matching cards for 'aclgraph'"
    assert not empty_kb.exists(), "Auto-discovered read query must perform zero disk writes to empty_kb"


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("query", "runbook", "revision"),
    (
        ("vLLM-Ascend ACL 图整图和分段图如何选，图捕获分桶与内存池有什么关系？",
         "full-piecewise-bucket-and-mempool", 1),
        ("vLLM-Ascend ACL 图捕获失效，重放失败怎么定位？", "capture-invalidation-triage", 4),
        ("整图和分段图如何选，图捕获分桶与内存池有什么关系？", "full-piecewise-bucket-and-mempool", 1),
        ("图捕获失效，重放失败怎么定位？", "capture-invalidation-triage", 4),
        ("图模式整图和分段图如何选？", "full-piecewise-bucket-and-mempool", 1),
        ("静态图失效，重放失败怎么定位？", "capture-invalidation-triage", 4),
        ("昇腾ACL图分桶与内存池配置", "full-piecewise-bucket-and-mempool", 1),
        ("昇腾ACL图重放失败与失效定位", "capture-invalidation-triage", 4),
        ("vLLM-Ascend的ACL图分桶与内存池", "full-piecewise-bucket-and-mempool", 1),
    ),
)
def test_chinese_graph_queries_rank_dedicated_runbook_first(
    tmp_path: Path, query: str, runbook: str, revision: int,
) -> None:
    engine = create_read_engine(kb_root=tmp_path / "kb")
    first = engine.kb_query(KbQueryRequest(query=query)).cards[0]
    assert (first.unit_id, first.revision) == (f"unit-vllm-ascend-aclgraph-{runbook}-sop", revision)


@pytest.mark.tier1
def test_run_sync_single_repo_git_source_with_corpora_subdir(tmp_path: Path) -> None:
    """Single-repo git sync supports repositories whose corpus lives under ./corpora/ (not repo root)."""
    repo_dir = tmp_path / "single_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# MindIE-Agent Single Repo Fixture\n", encoding="utf-8")
    corpora_sub = _write_mini_corpus(repo_dir / "corpora")
    (corpora_sub / "vocab" / "vocab-manifest.json").write_text(
        json.dumps({"schema": "mindie-vocab/1", "version": "1.0.0"}) + "\n",
        encoding="utf-8",
    )
    (corpora_sub / "evidence" / "README.md").write_text("# Synthetic Evidence\n", encoding="utf-8")
    assert not (repo_dir / "corpus-manifest.json").exists()

    _run_git(repo_dir, "init", "-b", "main")
    _run_git(repo_dir, "config", "user.name", "tester")
    _run_git(repo_dir, "config", "user.email", "tester@example.org")
    _run_git(repo_dir, "config", "commit.gpgsign", "false")
    _run_git(repo_dir, "add", "-A")
    _run_git(repo_dir, "commit", "-m", "init single-repo corpora")

    kb_root = tmp_path / "synced_kb"
    rc = run_sync(kb_root=kb_root, git_source=str(repo_dir))
    assert rc.ok is True, f"Single-repo git sync failed: {rc.error_code}: {rc.message}"
    assert rc.unit_count == 1
    assert rc.corpus_version == "0.2.99-test"
    assert (kb_root / "feeds" / "active-pointer.json").is_file()


@pytest.mark.tier1
def test_git_host_http_json_routes_through_core_net_and_enforces_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ENT002 regression: git_host._http_json routes via core.net.build_outbound_opener (offline, CA, HTTPS, 4 MiB)."""
    import http.server
    import threading

    from mindie_agent.knowledge import git_host

    assert not hasattr(git_host, "_build_ssl_context"), "Raw _build_ssl_context bypass must stay deleted"

    # 1. Offline guard (MINDIE_OFFLINE=1) fails fast via core.net -> ForgeError
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    with pytest.raises(git_host.ForgeError, match="MINDIE_OFFLINE|airgap|network policy"):
        git_host._http_json(
            "GET",
            "https://gitcode.com/api/v5/repos/Ascend/MindIE-Agent/pulls",
            headers={},
            deadline=Deadline.from_timeout(5.0),
        )
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)

    # 2. Invalid MINDIE_CA_BUNDLE fails closed via core.net.build_ssl_context -> ForgeError
    bad_ca = tmp_path / "bad-ca.pem"
    bad_ca.write_text("not a valid certificate\n", encoding="utf-8")
    monkeypatch.setenv("MINDIE_CA_BUNDLE", str(bad_ca))
    with pytest.raises(git_host.ForgeError, match="Invalid CA bundle|network policy"):
        git_host._http_json(
            "GET",
            "https://gitcode.com/api/v5/repos/Ascend/MindIE-Agent/pulls",
            headers={},
            deadline=Deadline.from_timeout(5.0),
        )
    monkeypatch.delenv("MINDIE_CA_BUNDLE", raising=False)

    # 3. Non-loopback plaintext http:// is rejected by core.net https_only=True policy
    with pytest.raises(git_host.ForgeError, match="HTTPS-only|plaintext HTTP"):
        git_host._http_json(
            "GET",
            "http://example.com/api/v5/pulls",
            headers={},
            deadline=Deadline.from_timeout(5.0),
        )

    # 4. Real loopback HTTP server verifies core.net opener routing, JSON response, and 4 MiB bounded read
    received_requests: list[tuple[str, str, str]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received_requests.append(
                (
                    self.path,
                    self.headers.get("Authorization", ""),
                    self.headers.get("User-Agent", ""),
                )
            )
            if self.path == "/ok":
                body = b'{"status":"ok","items":[1,2]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/oversized":
                body = b"x" * (git_host.MAX_FORGE_RESPONSE_BYTES + 64)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, data = git_host._http_json(
            "GET",
            f"http://127.0.0.1:{port}/ok",
            headers={"Authorization": "Bearer test-token"},
            deadline=Deadline.from_timeout(5.0),
        )
        assert status == 200
        assert data == {"status": "ok", "items": [1, 2]}
        assert received_requests == [("/ok", "Bearer test-token", "mindie-agent/0.2.0")]

        with pytest.raises(git_host.ForgeError, match="4 MiB"):
            git_host._http_json(
                "GET",
                f"http://127.0.0.1:{port}/oversized",
                headers={},
                deadline=Deadline.from_timeout(5.0),
            )
        assert received_requests[-1][0] == "/oversized"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.tier1
def test_knowledge_rejects_missing_or_blank_corpus_version(tmp_path: Path) -> None:
    from mindie_agent.knowledge.snapshot import IndexIntegrityError, load_snapshot_from_file
    from mindie_agent.knowledge.sync import _validate_staged_corpus

    stage = tmp_path / "stage"
    for d in ("nodes", "vocab", "evidence"):
        (stage / d).mkdir(parents=True)
    (stage / "vocab" / "aliases.json").write_text("{}", encoding="utf-8")
    (stage / "vocab" / "synonyms.json").write_text("{}", encoding="utf-8")
    (stage / "vocab" / "abbreviations.json").write_text("{}", encoding="utf-8")
    (stage / "corpus-manifest.json").write_text(
        json.dumps({
            "schema": "mindie-kb-corpus/1",
            "nodes_dir": "nodes",
            "vocab_dir": "vocab",
            "evidence_dir": "evidence",
            "corpus_version": "",
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="corpus_version"):
        _validate_staged_corpus(stage)

    snap_file = tmp_path / "snapshot.json"
    snap_file.write_text(
        json.dumps({"schema": "mindie-graded-index/3", "units": [], "unit_count": 0, "corpus_version": "  "}),
        encoding="utf-8",
    )
    with pytest.raises(IndexIntegrityError, match="corpus_version"):
        load_snapshot_from_file(snap_file, feeds_root=tmp_path, local_root=tmp_path, snapshots_dir=tmp_path)
