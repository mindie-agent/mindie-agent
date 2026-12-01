# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for corpora active-pointer unification, snapshot warming, and git_host TLS.

Covers:
1. RC3A-CORPORA-POINTER-MISMATCH-003:
   - `updater.ingest_corpora_archive()` writes `<kb_root>/feeds/active-pointer.json` (NOT `active.json`)
     with canonical `mindie-kb-feeds-pointer/1` schema (`release_dir` = `<sha16>`, no `"r/"` prefix)
     AND immediately builds/warms `<kb_root>/snapshots/active-pointer.json` so `kb doctor` reports
     `unit_count > 0` and `kb query` finds the ingested units right away.
   - `knowledge/snapshot.py:resolve_active_feeds_root()` defensively strips an accidental leading
     `"r/"` (or `"r\\"`) prefix on `release_dir` while still rejecting path-traversal values.
2. Codex #3 (`knowledge/git_host.py`):
   - `_git_ls_remote_head()` respects user-configured `GIT_SSL_NO_VERIFY=1` / `http.sslVerify=false`
     and `MINDIE_INSECURE_TLS=1`.
   - `_http_json()` honors `MINDIE_INSECURE_TLS=1` against self-signed corporate intranet forge TLS
     and sanitizes signed/auth URLs on error messages.
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import shutil
import ssl
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.observability import OpTraceSnapshot, register_trace_sink, trace_operation
from mindie_agent.core.outcome import Deadline, OutcomeState, StateCorruptError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import updater
from mindie_agent.knowledge import cli, git_host, maintenance, query_engine, snapshot
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest


def _make_valid_corpus_tarball(dest: Path, *, unit_id: str, corpus_version: str = "0.2.9.post1") -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.dumps(
        {
            "schema": "mindie-corpus/3",
            "corpus_version": corpus_version,
            "unit_schema": "mindie-graded-unit/1",
            "nodes_dir": "nodes",
            "vocab_dir": "vocab",
            "evidence_dir": "evidence",
        }
    ).encode("utf-8")
    unit_md = (
        "---\n"
        f"id: {unit_id}\n"
        "schema: mindie-graded-unit/1\n"
        "revision: 1\n"
        "tier: L2\n"
        "category: sop\n"
        "evidence_strength: reproduced_empirical\n"
        "domain_path: ascend/h1-pointer-check\n"
        "title: H1 Corpora Pointer Verification Unit\n"
        "summary: Unique H1 verification unit for zxqwv9174 corpora pointer warming test.\n"
        "conditions:\n"
        "  hardware:\n"
        "  - Ascend 910B (Atlas A2)\n"
        "inherits_from: []\n"
        "provenance:\n"
        "  source_type: code\n"
        "  source_locator: h1/test@0001:unit.md\n"
        f"  source_digest: {'a' * 64}\n"
        "  evidence_refs: []\n"
        "  supersedes: []\n"
        "triggers:\n"
        "  keywords:\n"
        "  - zxqwv9174\n"
        "  - h1-pointer-warming\n"
        "  error_signatures:\n"
        "  - ZXQWV9174_ERR\n"
        "---\n"
        "# H1 Pointer Verification\n\n"
        "Verified body content for zxqwv9174.\n"
    ).encode()
    with tarfile.open(dest, "w:gz") as tf:
        for arcname, payload in (
            ("corpus-manifest.json", manifest),
            (f"nodes/ascend/{unit_id}.md", unit_md),
            ("evidence/.keep", b""),
        ):
            ti = tarfile.TarInfo(arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, sha


@pytest.mark.tier1
def test_rc3a_corpora_ingest_writes_canonical_active_pointer_and_warms_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CORPORA-POINTER-MISMATCH-003: ingest_corpora_archive writes active-pointer.json + warms snapshot."""
    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT", raising=False)
    monkeypatch.delenv("MINDIE_KB_HOME", raising=False)
    data_home = tmp_path / "data"
    kb_root = data_home / "kb"
    unit_id = "unit-h1-zxqwv9174-corpora-pointer"
    archive, sha = _make_valid_corpus_tarball(
        tmp_path / "bundle" / "mindie-corpora-0.2.9.tar.gz",
        unit_id=unit_id,
        corpus_version="0.2.9.post1",
    )

    rel_dir = updater.ingest_corpora_archive(archive, data_home=data_home, expected_sha256=sha)
    assert rel_dir == kb_root / "feeds" / "r" / sha[:16]

    # 1. Canonical feeds/active-pointer.json written (and legacy active.json NOT written)
    pointer_path = kb_root / "feeds" / "active-pointer.json"
    assert pointer_path.is_file(), "ingest_corpora_archive must write kb/feeds/active-pointer.json"
    assert not (kb_root / "feeds" / "active.json").exists(), "legacy active.json must not be written"
    ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert ptr["schema_version"] == "mindie-kb-feeds-pointer/1"
    assert ptr["release_sha"] == sha
    assert ptr["release_dir"] == sha[:16]
    assert not ptr["release_dir"].startswith("r/")
    assert ptr["corpus_version"] == "0.2.9.post1"
    assert isinstance(ptr["updated_at"], str) and ptr["updated_at"]

    # 2. Snapshot index warmed immediately on disk
    assert (kb_root / "snapshots" / "active-pointer.json").is_file(), (
        "ingest_corpora_archive must immediately warm kb/snapshots/active-pointer.json"
    )

    # 3. resolve_active_feeds_root resolves the ingested dir without falling back to repo ./corpora/
    resolved_root, resolved_sha, resolved_ver = snapshot.resolve_active_feeds_root(
        kb_root, allow_env_override=False, allow_repo_fallback=False
    )
    assert resolved_root == rel_dir
    assert resolved_sha == sha
    assert resolved_ver == "0.2.9.post1"

    # 4. kb doctor immediately reports unit_count > 0 and kb query/explain find the unique unit
    doc = maintenance.run_doctor(kb_root=kb_root, config_home=tmp_path / "cfg")
    assert doc.ok is True
    assert doc.unit_count == 1
    assert doc.feed_unit_count == 1
    assert doc.snapshot_digest

    engine = query_engine.create_read_engine(kb_root=kb_root)
    q_resp = engine.kb_query(KbQueryRequest(query="zxqwv9174"))
    returned_ids = {c.unit_id for c in (*q_resp.cards, *q_resp.reference_cards, *q_resp.foundation_cards, *q_resp.units)}
    assert unit_id in returned_ids, f"Expected {unit_id} in kb_query response: {q_resp}"
    ex_resp = engine.kb_explain(KbExplainRequest(refs=(unit_id,)))
    assert ex_resp.units and "Verified body content for zxqwv9174" in ex_resp.units[0].body


@pytest.mark.tier1
@pytest.mark.parametrize("legacy_layout", ("full-release-id", "prefixed-custom-tag"))
def test_legacy_feed_requires_explicit_migration(tmp_path: Path, legacy_layout: str) -> None:
    data_home = tmp_path / "data"
    kb_root = data_home / "kb"
    unit_id = "unit-h1-zxqwv9174-corpora-pointer"
    archive, sha = _make_valid_corpus_tarball(tmp_path / "bundle.tar.gz", unit_id=unit_id)
    canonical_root = updater.ingest_corpora_archive(archive, data_home=data_home, expected_sha256=sha)
    if legacy_layout == "full-release-id":
        legacy_root = kb_root / "feeds" / "releases" / sha
        old_dir = f"r/{sha[:16]}"
    else:
        legacy_root = canonical_root.with_name("custom-release")
        old_dir = "r/custom-release"
    legacy_root.parent.mkdir(exist_ok=True)
    canonical_root.rename(legacy_root)
    pointer_path = kb_root / "feeds" / "active-pointer.json"
    pointer = json.loads(pointer_path.read_bytes())
    pointer["release_dir"] = old_dir
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")

    snapshot_pointer = kb_root / "snapshots" / "active-pointer.json"
    old_snapshot_pointer = json.loads(snapshot_pointer.read_bytes())
    del old_snapshot_pointer["feed_release_dir"]
    snapshot_pointer.write_text(json.dumps(old_snapshot_pointer), encoding="utf-8")

    with pytest.raises(StateCorruptError, match="migrate-feed-pointer"):
        snapshot.resolve_active_feeds_root(kb_root, allow_env_override=False)
    assert not canonical_root.exists()
    assert cli.main(["--json", "--kb-root", str(kb_root), "index", "--migrate-feed-pointer"]) == 0
    assert json.loads(pointer_path.read_bytes())["release_dir"] == sha[:16]
    assert snapshot.resolve_active_feeds_root(kb_root, allow_env_override=False) == (
        canonical_root, sha, "0.2.9.post1"
    )

    engine = query_engine.create_read_engine(kb_root=kb_root)
    explained = engine.kb_explain(KbExplainRequest(refs=(f"{unit_id}@1",), intent="reference"))
    assert explained.units[0].unit_id == unit_id
    assert "Verified body content for zxqwv9174" in explained.units[0].body


@pytest.mark.tier1
def test_git_host_respects_intranet_tls_opt_in_and_sanitizes_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """git_host._git_ls_remote_head & _http_json honor intranet TLS opt-in and sanitize signed URLs."""
    openssl_bin = shutil.which("openssl")
    if openssl_bin is None and not (os.environ.get("CI") or sys.platform.startswith("linux")):
        pytest.skip("openssl executable required for local TLS")
    assert openssl_bin is not None, "openssl executable required for local TLS in CI and on Linux"

    forge_token = "ForgeTok" + "99"
    forge_signature = "ForgeSig" + "77"
    forge_password = "ForgePass" + "88"
    head = "a" * 40
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("MINDIE_INSECURE_TLS", "1")
    openssl_config = tmp_path / "openssl.cnf"
    openssl_config.write_text("[req]\ndistinguished_name = dn\n[dn]\n", encoding="utf-8", newline="\n")
    cert_file = tmp_path / "srv.pem"
    key_file = tmp_path / "srv.key"
    proc = run_owned(ProcessSpec(
        argv=(
            openssl_bin,
            "req",
            "-config",
            str(openssl_config),
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_file),
            "-out",
            str(cert_file),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ),
        deadline=Deadline.from_timeout(30),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")

    class _ForgeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/fail"):
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"err")
                return
            if self.path.partition("?")[0] == "/repo.git/info/refs":
                body = f"{head}\trefs/heads/main\n".encode("ascii")
                content_type = "text/plain"
            elif self.path == "/repo.git/HEAD":
                body = b"ref: refs/heads/main\n"
                content_type = "text/plain"
            else:
                body = b'{"ok":true}'
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ForgeHandler)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    srv.socket = srv_ctx.wrap_socket(srv.socket, server_side=True)
    port = int(srv.server_address[1])
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        traces: list[OpTraceSnapshot] = []
        register_trace_sink(traces.append)
        try:
            with trace_operation("test_git_host_ls_remote"):
                exists, sha = git_host._git_ls_remote_head(
                    f"https://127.0.0.1:{port}/repo.git",
                    "main",
                    deadline=Deadline.from_timeout(5),
                )
        finally:
            register_trace_sink(None)
        assert (exists, sha) == (True, head)
        assert "[WARN]" in capsys.readouterr().err
        assert any(code == "INSECURE_TLS_OPT_IN" for code, _ in traces[-1].degraded_reasons)

        status, data = git_host._http_json(
            "GET",
            f"https://127.0.0.1:{port}/ok",
            headers={},
            deadline=Deadline.from_timeout(5.0),
        )
        assert status == 200 and data == {"ok": True}

        with pytest.raises(git_host.ForgeError) as forge_err:
            git_host._http_json(
                "GET",
                f"https://127.0.0.1:{port}/fail?private_token={forge_token}&X-Amz-Signature={forge_signature}",
                headers={},
                deadline=Deadline.from_timeout(5.0),
            )
        assert forge_err.value.status_code == 500
        assert forge_token not in str(forge_err.value)
        assert forge_signature not in str(forge_err.value)

        with pytest.raises(git_host.ForgeError) as forge_auth_err:
            git_host._http_json(
                "GET",
                f"https://user:{forge_password}@127.0.0.1:{port}/fail?private_token={forge_token}",
                headers={},
                deadline=Deadline.from_timeout(5.0),
            )
        assert forge_password not in str(forge_auth_err.value)
        assert forge_token not in str(forge_auth_err.value)
    finally:
        srv.shutdown()
        srv.server_close()
        t_srv.join(timeout=2.0)
