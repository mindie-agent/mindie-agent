# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 RC3A TRUE-RED business-guarding tests for bundle_doctor, reporter, outbox, cli, and lazy init.

Covers:
- bundle_doctor.py: canonical machines.json keys + remote.ssh_pool.build_ssh_argv() +
  shlex.quote() (MA-P0-04/REQ-005), unescaped UTF-8 redaction (REQ-009).
- reporter.py: enable_gitleaks=True default + --gitleaks-bin (REQ-010), default provider
  "gitcode" + real GitCode OpenAPI v5 transport on core.net (REQ-025),
  core.net.git_transport_environment() ([LOST-02]/ENT-GAP-012), expire_stale_pending()
  before enqueue() (PERF-023), strictly 0-write --dry-run (REQ-025), and project_path
  consent threading (REQ-026).
- outbox.py: claim_batch() consent_revision filtering & revocation withdrawal (REQ-012),
  plus zero-create module-level expire_stale_pending() export.
- diagnostics/cli.py on core/cli_kit.py: zero raw stderr on BundleRedactionError /
  argparse errors under --json, --schema introspection.
- diagnostics/__init__.py: PEP 562 lazy __getattr__ keeping heavy submodules unimported
  on bare `import mindie_agent.diagnostics` (PERF-009).
"""

from __future__ import annotations

import ast
import http.server
import io
import json
import socketserver
import stat
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.sqlite import open_database

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_SRC_DIR = REPO_ROOT / "mindie_agent" / "diagnostics"
BUNDLE_DOCTOR_PATH = DIAG_SRC_DIR / "bundle_doctor.py"
CLI_PATH = DIAG_SRC_DIR / "cli.py"


class _RecordingIssueTransport:
    """In-memory IssueTransport stub for deterministic reporter drain testing."""

    def __init__(self, *, provider: str = "gitcode", repository: str = "Ascend/MindIE-Agent") -> None:
        self.provider = provider
        self.repository = repository
        self.response_bytes_used = 0
        self.max_response_bytes = 8 * 1024 * 1024
        self.created_issues: list[tuple[str, str, tuple[str, ...]]] = []
        self.created_comments: list[tuple[int, str]] = []

    def begin_cycle(self, *, timeout_s: float = 30.0) -> None:
        _ = timeout_s

    def search_issues(
        self, marker: str, *, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        _ = (marker, page, per_page)
        return (), False

    def list_recent_issues(
        self, *, since_iso: str, page: int, per_page: int = 30
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        _ = (since_iso, page, per_page)
        return (), False

    def list_issue_comments(
        self, issue_number: int, *, page: int, per_page: int = 25
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        _ = (issue_number, page, per_page)
        return (), False

    def create_issue(
        self, *, title: str, body: str, labels: Sequence[str] = ()
    ) -> tuple[int, str]:
        num = len(self.created_issues) + 101
        self.created_issues.append((title, body, tuple(labels)))
        host = "gitcode.com" if self.provider == "gitcode" else "github.com"
        return num, f"https://{host}/{self.repository}/issues/{num}"

    def create_comment(self, issue_number: int, *, body: str) -> str:
        self.created_comments.append((issue_number, body))
        host = "gitcode.com" if self.provider == "gitcode" else "github.com"
        return f"https://{host}/{self.repository}/issues/{issue_number}#comment-1"


def _make_fake_gitleaks(tmp_path: Path, *, leak: bool = False) -> Path:
    """Create a cross-platform mock gitleaks executable passing semver >= 8.30.1."""
    if sys.platform == "win32":
        script = tmp_path / "fake_gitleaks.cmd"
        detect_rc = "1" if leak else "0"
        body = (
            "@echo off\n"
            'if "%1"=="version" (\n'
            "  echo v8.30.1\n"
            "  exit /b 0\n"
            ")\n"
            f'if "{detect_rc}"=="1" echo [{{"RuleID":"fake","StartLine":1,"StartColumn":1,"Secret":"s"}}]\n'
            f"exit /b {detect_rc}\n"
        )
        script.write_text(body, encoding="utf-8", newline="\n")
        return script

    script = tmp_path / "fake_gitleaks"
    detect_block = (
        "echo '[{\"RuleID\":\"fake-secret\",\"StartLine\":1,\"StartColumn\":1,\"Secret\":\"leak\"}]'\nexit 1\n"
        if leak
        else "exit 0\n"
    )
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "version" ]; then\n'
        "  echo v8.30.1\n"
        "  exit 0\n"
        "fi\n"
        f"{detect_block}",
        encoding="utf-8",
        newline="\n",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# ---------------------------------------------------------------------------
# 1. bundle_doctor.py: SSH SSOT (MA-P0-04/REQ-005) & UTF-8 redaction (REQ-009)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="SSH probe fixture uses a POSIX executable")
def test_bundle_doctor_ssh_probe_canonical_keys_build_ssh_argv_and_shlex_quote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MA-P0-04/REQ-005: bundle_doctor reads ssh_host/ssh_user/ssh_port/identity_file/auth_ref via build_ssh_argv + shlex.quote."""
    src = BUNDLE_DOCTOR_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(BUNDLE_DOCTOR_PATH))
    imported_from: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_from.setdefault(node.module, set()).update(alias.name for alias in node.names)

    assert "render_shell_ssh_cmd" in imported_from.get("mindie_agent.remote.ssh_pool", set())
    assert "build_ssh_argv" in imported_from.get("mindie_agent.remote.ssh_pool", set()), (
        "bundle_doctor.py must build SSH argv via mindie_agent.remote.ssh_pool.build_ssh_argv"
    )

    from mindie_agent.diagnostics import bundle_doctor
    from mindie_agent.remote.api import AuthProfile
    from mindie_agent.remote.auth import save_auth_profile

    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir(parents=True)
    diag_root = tmp_path / "diag"
    data_home = tmp_path / "data"

    key_dir = tmp_path / "my keys"
    key_dir.mkdir(parents=True)
    custom_key = key_dir / "ascend_a2_id"
    custom_key.write_text("dummy-key\n", encoding="utf-8")

    auth_key = key_dir / "auth_ref_key"
    auth_key.write_text("dummy-auth-key\n", encoding="utf-8")
    save_auth_profile(
        AuthProfile(
            auth_id="prof-a3",
            host="198.51.100.3",
            port=2203,
            user="a3user",
            identity_file=str(auth_key),
            identity_sha256="b" * 64,
        )
    )

    machines_doc = {
        "schema": "mindie-machines/1",
        "default_alias": "npu-a2",
        "machines": {
            "npu-a2": {
                "ssh_host": "192.0.2.40",
                "ssh_user": "ascend_dev",
                "ssh_port": 2222,
                "identity_file": str(custom_key),
            },
            "npu-a3": {
                "ssh_host": "198.51.100.3",
                "ssh_user": "a3user",
                "ssh_port": 2203,
                "auth_ref": "prof-a3",
            },
            "evil-opt": {
                "ssh_host": "-oProxyCommand=id",
                "ssh_user": "dev",
                "ssh_port": 22,
            },
        },
    }
    (cfg_home / "machines.json").write_text(json.dumps(machines_doc), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_path = tmp_path / "ssh-argv.txt"
    ssh = bin_dir / "ssh"
    ssh.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$TEST_SSH_ARGV"\n'
        'printf "Linux ascend-a2 5.10 aarch64\\n"\n',
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("TEST_SSH_ARGV", str(argv_path))

    report_a2 = bundle_doctor.run_doctor(
        probe_remote=True,
        remote_alias="npu-a2",
        config_home=cfg_home,
        data_home=data_home,
        diagnostics_root=diag_root,
    )
    argv_a2 = argv_path.read_text(encoding="utf-8").splitlines()
    assert "-l" in argv_a2 and argv_a2[argv_a2.index("-l") + 1] == "ascend_dev"
    assert "-p" in argv_a2 and argv_a2[argv_a2.index("-p") + 1] == "2222"
    assert "-i" in argv_a2 and argv_a2[argv_a2.index("-i") + 1] == str(custom_key)
    assert "--" in argv_a2, "build_ssh_argv must place `--` terminator before ssh_host"
    assert argv_a2[argv_a2.index("--") + 1] == "192.0.2.40"

    rem_check = next(c for c in report_a2.checks if c.check_id == "remote_inventory_and_ssh")
    escape_cmd = str(dict(rem_check.details)["escape_command"])
    assert "192.0.2.40" in escape_cmd
    assert "2222" in escape_cmd
    assert f"'{custom_key}'" in escape_cmd or f'"{custom_key}"' in escape_cmd

    argv_path.unlink()
    bundle_doctor.run_doctor(
        probe_remote=True,
        remote_alias="npu-a3",
        config_home=cfg_home,
        data_home=data_home,
        diagnostics_root=diag_root,
    )
    argv_a3 = argv_path.read_text(encoding="utf-8").splitlines()
    assert "-i" in argv_a3 and argv_a3[argv_a3.index("-i") + 1] == str(auth_key)
    assert argv_a3[argv_a3.index("--") + 1] == "198.51.100.3"

    argv_path.unlink()
    report_evil = bundle_doctor.run_doctor(
        probe_remote=True,
        remote_alias="evil-opt",
        config_home=cfg_home,
        data_home=data_home,
        diagnostics_root=diag_root,
    )
    assert not argv_path.exists(), "Invalid SSH inventory entry must be rejected before spawn"
    evil_check = next(c for c in report_evil.checks if c.check_id == "remote_inventory_and_ssh")
    assert dict(evil_check.details).get("probe_ok") is False


@pytest.mark.tier1
def test_bundle_doctor_scans_unescaped_utf8_for_cjk_secrets_req009(tmp_path: Path) -> None:
    """REQ-009: bundle_doctor scans unescaped UTF-8 (ensure_ascii=False) so CJK secrets are caught."""
    from mindie_agent.diagnostics import bundle_doctor, ring

    diag_root = tmp_path / "diag"
    cfg_home = tmp_path / "cfg"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    ring.close_all_recorders()

    password = "Synthetic" + "Cjk99"
    # ring.record_failure redacts attributes at write time; test that AND clone its valid record with an unredacted CJK secret to verify bundle_doctor REQ-009.
    ring.record_failure(
        "sim",
        "cjk_clean_op",
        RuntimeError("boom"),
        attributes=(("note", "昇腾算子执行正常"),),
        diagnostics_root=diag_root,
        config_home=cfg_home,
    )
    ring.record_failure(
        "sim",
        "cjk_pre_redacted_op",
        RuntimeError("boom"),
        attributes=(("note", f"初始化失败 密码：{password}"),),
        diagnostics_root=diag_root,
        config_home=cfg_home,
    )
    slot_file = diag_root / "logs" / "sim" / "slot-0.jsonl"
    raw_lines = [line for line in slot_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert password not in "\n".join(raw_lines)
    clean_rec = json.loads(raw_lines[0])
    leaky_rec = json.loads(json.dumps(clean_rec))
    leaky_rec["incident_id"] = "1" * 32
    leaky_rec["operation"] = "cjk_secret_op"
    leaky_rec["evidence"]["attributes"] = {"note": f"初始化失败 密码：{password}"}
    slot_file.write_text(
        json.dumps(leaky_rec, ensure_ascii=False) + "\n" + json.dumps(clean_rec, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    receipt, bundle_text = bundle_doctor.build_bundle(
        logs_root=diag_root / "logs",
        mode="public",
    )
    assert receipt.events_dropped_redaction == 1, (
        "REQ-009: CJK password secret was hidden by ensure_ascii=True escaping"
    )
    assert receipt.events_included == 1
    assert password not in bundle_text
    assert "昇腾算子执行正常" in bundle_text, "Clean non-ASCII text should be serialized unescaped"

    snap = bundle_doctor.local_snapshot(logs_root=diag_root / "logs", config_home=cfg_home)
    by_op = {item.operation: item for item in snap}
    assert by_op["cjk_secret_op"].reporting_eligibility == "redaction_blocked"
    assert by_op["cjk_clean_op"].reporting_eligibility == "eligible"


# ---------------------------------------------------------------------------
# 2. reporter.py: REQ-010, REQ-025, core.net ([LOST-02]), PERF-023, REQ-026
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_reporter_defaults_gitleaks_true_and_supports_gitleaks_bin_req010(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-010: enable_gitleaks defaults True (fail-closed) and CLI exposes --gitleaks-bin."""
    from mindie_agent.diagnostics import reporter, ring
    from mindie_agent.diagnostics.cli import run_diag_cli

    diag_root = tmp_path / "diag"
    cfg_home = tmp_path / "cfg"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    ring.close_all_recorders()
    ring.record_failure(
        "sim",
        "gitleaks_gate_op",
        RuntimeError("boom"),
        diagnostics_root=diag_root,
        config_home=cfg_home,
    )

    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("MINDIE_GITLEAKS_BIN", raising=False)
    fake = _RecordingIssueTransport()
    pending_receipt = reporter.run_report_drain(
        dry_run=False,
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=fake,
    )
    assert len(fake.created_issues) == 0
    [pending] = pending_receipt.items
    assert pending.outcome == "retry_scheduled"
    assert pending.error_code == "gitleaks_missing"

    fake_gl = _make_fake_gitleaks(tmp_path, leak=False)
    retried = reporter.run_report_drain(
        diagnostics_root=diag_root,
        config_home=cfg_home,
        transport=fake,
        gitleaks_bin=fake_gl,
    )
    [published] = retried.items
    assert published.fingerprint == pending.fingerprint
    assert published.outcome == "published"
    assert len(fake.created_issues) == 1
    diag_root2 = tmp_path / "diag2"
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag_root2))
    ring.record_failure(
        "sim",
        "gitleaks_cli_op",
        RuntimeError("boom"),
        diagnostics_root=diag_root2,
        config_home=cfg_home,
    )
    out = io.StringIO()
    err = io.StringIO()
    rc = run_diag_cli(
        ["report", "--dry-run", "--gitleaks-bin", str(fake_gl), "--json"],
        stdout=out,
        stderr=err,
    )
    assert rc == 0, f"Unexpected stderr: {err.getvalue()}"
    assert err.getvalue() == ""
    payload = json.loads(out.getvalue())
    assert payload["provider"] == "gitcode"
    assert payload["status"] == "dry_run"
    assert payload["items"][0]["outcome"] == "dry_run_ready"


@pytest.mark.tier1
def test_reporter_defaults_gitcode_and_openapi_v5_transport_with_core_net_req025(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-025/ENT-GAP-012: default provider is gitcode backed by real GitCode OpenAPI v5 via core.net."""
    from mindie_agent.diagnostics import reporter, ring

    diag_root = tmp_path / "diag"
    cfg_home = tmp_path / "cfg"
    monkeypatch.setenv("MINDIE_OFFLINE", "0")
    monkeypatch.delenv("GITCODE_TOKEN", raising=False)
    monkeypatch.setenv("PATH", "")
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_home)
    ring.record_failure(
        "sim",
        "default_transport",
        RuntimeError("boom"),
        diagnostics_root=diag_root,
        config_home=cfg_home,
    )

    receipt = reporter.run_report_drain(diagnostics_root=diag_root, config_home=cfg_home)
    assert (receipt.provider, receipt.repository) == ("gitcode", "Ascend/MindIE-Agent")
    assert receipt.ingested_count == 1
    assert receipt.attempted_count == 0
    assert receipt.receipt_warning == "gitcode_unauthenticated"

    link = reporter.build_source_permalink(
        "mindie_agent.diagnostics.ring", 10, git_commit="a" * 40
    )
    assert link == f"https://gitcode.com/Ascend/MindIE-Agent/blob/{'a' * 40}/mindie_agent/diagnostics/ring.py#L10"

    requests_seen: list[dict[str, Any]] = []
    server_mode = {"html_interstitial": False}

    class _GitCodeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def _capture_and_reply(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body_bytes = self.rfile.read(length) if length > 0 else b""
            requests_seen.append(
                {
                    "method": method,
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(body_bytes.decode("utf-8")) if body_bytes else None,
                }
            )
            if server_mode["html_interstitial"]:
                html = b"<!DOCTYPE html><html><body>Corp SSO Login Required</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if method == "POST" and self.path.endswith("/issues"):
                resp = json.dumps(
                    {"number": 42, "html_url": "https://gitcode.com/Ascend/MindIE-Agent/issues/42"}
                ).encode("utf-8")
                self.send_response(201)
            elif method == "POST" and self.path.endswith("/comments"):
                resp = json.dumps(
                    {"html_url": "https://gitcode.com/Ascend/MindIE-Agent/issues/42#note_1"}
                ).encode("utf-8")
                self.send_response(201)
            elif method == "GET" and "/comments" in self.path:
                resp = json.dumps([{"id": 1, "body": "existing comment"}]).encode("utf-8")
                self.send_response(200)
            else:
                resp = json.dumps(
                    [{"number": 42, "title": "[diag]", "body": "<!-- mindie-fault:abc -->", "state": "open"}]
                ).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self) -> None:
            self._capture_and_reply("GET")

        def do_POST(self) -> None:
            self._capture_and_reply("POST")

    class _ReusableServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ReusableServer(("127.0.0.1", 0), _GitCodeHandler)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    try:
        for proxy_k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.delenv(proxy_k, raising=False)
        token = "gc_" + "test_token_12345"
        monkeypatch.setenv("GITCODE_TOKEN", token)
        monkeypatch.setenv("PATH", "")

        api_base = f"http://127.0.0.1:{port}/api/v5"
        transport = reporter.GitCodeIssueTransport(
            repository="Ascend/MindIE-Agent",
            api_base=api_base,
            allow_loopback_http=True,
        )
        transport.begin_cycle(timeout_s=10.0)

        num, url = transport.create_issue(
            title="[diag][sim] crash",
            body="<!-- mindie-incident:abc -->\nbody",
            labels=("diagnostics",),
        )
        assert num == 42
        assert url == "https://gitcode.com/Ascend/MindIE-Agent/issues/42"

        issues, _ = transport.list_recent_issues(since_iso="2026-11-01T00:00:00Z", page=1)
        assert len(issues) == 1
        found, _ = transport.search_issues("mindie-fault:abc", page=1)
        assert len(found) == 1
        comments, _ = transport.list_issue_comments(42, page=1)
        assert len(comments) == 1
        comment_url = transport.create_comment(42, body="additional occurrence")
        assert "note_1" in comment_url
        assert transport.response_bytes_used > 0

        post_issue_req = requests_seen[0]
        assert post_issue_req["method"] == "POST"
        assert post_issue_req["path"] == "/api/v5/repos/Ascend/MindIE-Agent/issues"
        assert post_issue_req["auth"] == f"Bearer {token}"
        assert post_issue_req["body"]["title"] == "[diag][sim] crash"

        server_mode["html_interstitial"] = True
        with pytest.raises(reporter.TransportError):
            transport.list_recent_issues(since_iso="2026-11-01T00:00:00Z", page=1)

        server_mode["html_interstitial"] = False
        before_count = len(requests_seen)
        monkeypatch.setenv("MINDIE_OFFLINE", "1")
        with pytest.raises(reporter.TransportError):
            transport.list_recent_issues(since_iso="2026-11-01T00:00:00Z", page=1)
        assert len(requests_seen) == before_count
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier0
def test_reporter_git_transport_environment_preserves_safe_http_slots_lost02() -> None:
    """[LOST-02]/ENT-GAP-012: reporter uses core.net.git_transport_environment() without blanking proxy/CA."""
    from mindie_agent.diagnostics import reporter

    caller_env = {
        "PATH": "/usr/bin",
        "HTTPS_PROXY": "http://proxy.example.com:8080",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "http.proxy",
        "GIT_CONFIG_VALUE_0": "http://gitproxy.example.com:8080",
        "GIT_CONFIG_KEY_1": "credential.helper",
        "GIT_CONFIG_VALUE_1": "!evil-helper",
        "GIT_CONFIG_PARAMETERS": "'credential.helper=!evil'",
        "GH_TOKEN": "ghp_" + "must_strip_12345",
        "GITHUB_TOKEN": "gho_" + "must_strip_12345",
        "GITCODE_TOKEN": "gc_" + "must_strip_12345",
        "GIT_ASKPASS": "/bin/evil",
    }
    clean = reporter.build_transport_env(caller_env)
    assert clean.get("GIT_CONFIG_COUNT") == "1", (
        f"[LOST-02]: safe http.proxy GIT_CONFIG slot must be preserved, got {clean!r}"
    )
    assert clean.get("GIT_CONFIG_KEY_0") == "http.proxy"
    assert clean.get("GIT_CONFIG_VALUE_0") == "http://gitproxy.example.com:8080"
    assert clean.get("GIT_TERMINAL_PROMPT") == "0"
    assert "GIT_CONFIG_KEY_1" not in clean
    assert "GIT_CONFIG_PARAMETERS" not in clean
    for forbidden in ("GH_TOKEN", "GITHUB_TOKEN", "GITCODE_TOKEN", "GIT_ASKPASS"):
        assert forbidden not in clean

    overrides = dict(reporter._transport_env_overrides(caller_env))
    assert overrides.get("GIT_CONFIG_COUNT") == "1"
    assert overrides.get("GIT_TERMINAL_PROMPT") == "0"
    assert "schannel" not in json.dumps(overrides).lower()


@pytest.mark.tier1
def test_reporter_expires_stale_pending_before_enqueue_perf023(tmp_path: Path) -> None:
    """PERF-023: expire_stale_pending(7d) MUST run BEFORE enqueue() so stale rows never drop fresh incidents."""
    from mindie_agent.diagnostics import outbox as outbox_mod
    from mindie_agent.diagnostics import reporter, ring

    diag_perf = tmp_path / "diag_perf"
    cfg_perf = tmp_path / "cfg_perf"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_perf)
    ring.close_all_recorders()

    db_path = diag_perf / "state" / "reporter.sqlite3"
    t0 = 1_700_000_000.0
    t_after_8d = t0 + 8.0 * 86400.0

    with outbox_mod.Outbox.open_writable(db_path):
        pass
    conn = open_database(db_path)
    assert conn is not None
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = [
            (
                f"fp_{i:04d}",
                f"bf_{i:04d}",
                f"fs_{i:04d}",
                f"{i:032x}",
                f'["{i:032x}"]',
                "sim",
                f"stale_op_{i}",
                "Ascend/MindIE-Agent",
                "gitcode",
                1,
                '{"tier":"diag-only","choice_revision":1,"scope_key":"global"}',
                "{}",
                t0,
                t0,
                1,
                "pending",
                0,
                0.0,
                0.0,
                None,
                None,
                None,
                None,
                None,
                t0,
            )
            for i in range(outbox_mod.ACTIVE_CAPACITY)
        ]
        conn.executemany(
            "INSERT INTO outbox VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()

    ring.record_failure(
        "sim",
        "fresh_incident_after_8d",
        RuntimeError("fresh-bug"),
        diagnostics_root=diag_perf,
        config_home=cfg_perf,
    )
    fake = _RecordingIssueTransport()
    receipt = reporter.run_report_drain(
        dry_run=False,
        diagnostics_root=diag_perf,
        config_home=cfg_perf,
        transport=fake,
        enable_gitleaks=False,
        now=t_after_8d,
    )
    assert receipt.expired_pending_count == outbox_mod.ACTIVE_CAPACITY
    assert receipt.ingested_count == 1, "PERF-023: fresh incident was dropped by stale >7d rows"
    assert receipt.attempted_count == 1
    assert len(fake.created_issues) == 1


@pytest.mark.tier1
def test_reporter_dry_run_strictly_zero_write_req025(tmp_path: Path) -> None:
    """REQ-025: --dry-run creates 0 outbox/lock files and computes 7d expiry strictly in-memory."""
    from mindie_agent.diagnostics import outbox as outbox_mod
    from mindie_agent.diagnostics import reporter, ring

    diag_dry = tmp_path / "diag_dry"
    cfg_dry = tmp_path / "cfg_dry"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_dry)
    ring.close_all_recorders()

    ring.record_failure(
        "sim",
        "dry_run_op",
        RuntimeError("dry-bug"),
        diagnostics_root=diag_dry,
        config_home=cfg_dry,
    )
    assert not (diag_dry / "state").exists()
    dry_receipt = reporter.run_report_drain(
        dry_run=True,
        diagnostics_root=diag_dry,
        config_home=cfg_dry,
        enable_gitleaks=False,
    )
    assert dry_receipt.status == "dry_run"
    assert dry_receipt.attempted_count == 1
    assert dry_receipt.items[0].outcome == "dry_run_ready"
    assert not (diag_dry / "state").exists(), (
        "REQ-025: --dry-run must be strictly zero-write (must not create state/ or reporter.sqlite3)"
    )

    t0 = 1_700_000_000.0
    t_after_8d = t0 + 8.0 * 86400.0
    diag_dry2 = tmp_path / "diag_dry2"
    db_dry2 = diag_dry2 / "state" / "reporter.sqlite3"
    with outbox_mod.Outbox.open_writable(db_dry2) as obx:
        obx.enqueue(
            fingerprint="stale_dry_fp",
            build_fingerprint="bf_stale",
            fault_signature="fs_stale",
            incident_id="a" * 32,
            component="sim",
            operation="stale_dry",
            repository="Ascend/MindIE-Agent",
            provider="gitcode",
            consent_revision=1,
            consent_json="{}",
            payload_json="{}",
            seen_at=t0,
        )
    dry2 = reporter.run_report_drain(
        dry_run=True,
        diagnostics_root=diag_dry2,
        config_home=cfg_dry,
        enable_gitleaks=False,
        now=t_after_8d,
    )
    assert dry2.expired_pending_count == 1
    with outbox_mod.Outbox.open_writable(db_dry2) as obx:
        row = obx.get_entry("stale_dry_fp")
        assert row is not None and row.state == "pending", "dry-run must never mutate existing SQLite rows"


@pytest.mark.tier1
def test_reporter_and_ring_thread_project_path_consent_req026(tmp_path: Path) -> None:
    """REQ-026: project_path is threaded into evaluate_consent() in both ring and reporter."""
    from mindie_agent.diagnostics import reporter, ring

    allowed_proj = tmp_path / "authorized_repo"
    allowed_proj.mkdir()
    allowed_sub = allowed_proj / "nested"
    allowed_sub.mkdir()
    outside_proj = tmp_path / "untrusted_repo"
    outside_proj.mkdir()

    cfg_proj = tmp_path / "cfg_proj"
    diag_proj = tmp_path / "diag_proj"
    write_consent(
        tier=ConsentTier.DIAG_ONLY,
        project_roots=[str(allowed_proj)],
        updated_by="test",
        config_home=cfg_proj,
    )
    ring.close_all_recorders()

    ring.record_failure(
        "sim",
        "outside_op",
        RuntimeError("outside"),
        diagnostics_root=diag_proj,
        config_home=cfg_proj,
        project_path=outside_proj,
    )
    assert not (diag_proj / "logs" / "sim" / "reportable-0.jsonl").exists()

    ring.record_failure(
        "sim",
        "inside_op",
        RuntimeError("inside"),
        diagnostics_root=diag_proj,
        config_home=cfg_proj,
        project_path=allowed_sub,
    )
    assert (diag_proj / "logs" / "sim" / "reportable-0.jsonl").is_file()

    denied = reporter.run_report_drain(
        dry_run=True,
        diagnostics_root=diag_proj,
        config_home=cfg_proj,
        project_path=outside_proj,
        enable_gitleaks=False,
    )
    assert denied.status == "skipped_consent"

    allowed = reporter.run_report_drain(
        dry_run=True,
        diagnostics_root=diag_proj,
        config_home=cfg_proj,
        project_path=allowed_sub,
        enable_gitleaks=False,
    )
    assert allowed.status == "dry_run"
    assert allowed.attempted_count == 1


# ---------------------------------------------------------------------------
# 3. outbox.py: consent_revision filtering (REQ-012) & expire_stale_pending export
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_outbox_claim_batch_filters_consent_revision_and_expire_export_req012(
    tmp_path: Path,
) -> None:
    """REQ-012: claim_batch() filters by expected_consent_revision & withdraws stale-rev pending rows."""
    from mindie_agent.diagnostics import outbox as outbox_mod
    from mindie_agent.diagnostics import reporter, ring

    db_path = tmp_path / "state" / "reporter.sqlite3"
    t0 = 1_700_000_000.0
    with outbox_mod.Outbox.open_writable(db_path) as obx:
        obx.enqueue(
            fingerprint="fp_rev1",
            build_fingerprint="bf_1",
            fault_signature="fs_1",
            incident_id="1" * 32,
            component="sim",
            operation="old_rev_op",
            repository="Ascend/MindIE-Agent",
            provider="gitcode",
            consent_revision=1,
            consent_json="{}",
            payload_json="{}",
            seen_at=t0,
        )
        obx.enqueue(
            fingerprint="fp_rev2",
            build_fingerprint="bf_2",
            fault_signature="fs_2",
            incident_id="2" * 32,
            component="sim",
            operation="new_rev_op",
            repository="Ascend/MindIE-Agent",
            provider="gitcode",
            consent_revision=2,
            consent_json="{}",
            payload_json="{}",
            seen_at=t0,
        )
        claimed = obx.claim_batch(
            8,
            lease_token="tok_r2",
            expected_consent_revision=2,
            now=t0 + 1.0,
        )
        assert [e.fingerprint for e in claimed] == ["fp_rev2"]
        old_entry = obx.get_entry("fp_rev1")
        assert old_entry is not None and old_entry.state == "withdrawn", (
            "REQ-012: older-revision pending row must transition to 'withdrawn'"
        )

    diag_e2e = tmp_path / "diag_e2e"
    cfg_e2e = tmp_path / "cfg_e2e"
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_e2e)
    ring.close_all_recorders()

    e2e_db = diag_e2e / "state" / "reporter.sqlite3"
    with outbox_mod.Outbox.open_writable(e2e_db) as obx:
        obx.enqueue(
            fingerprint="pre_revoke_fp",
            build_fingerprint="bf_pre",
            fault_signature="fs_pre",
            incident_id="3" * 32,
            component="sim",
            operation="pre_revoke_op",
            repository="Ascend/MindIE-Agent",
            provider="gitcode",
            consent_revision=1,
            consent_json="{}",
            payload_json=json.dumps(
                {
                    "schema": "mindie.diag.event/2",
                    "incident_id": "3" * 32,
                    "component": "sim",
                    "operation": "pre_revoke_op",
                    "status": "error",
                    "classification": {"category": "internal", "reason_code": "bug", "reportable": True},
                }
            ),
            seen_at=t0,
        )

    write_consent(tier=ConsentTier.LOCAL_ONLY, updated_by="test", config_home=cfg_e2e)
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg_e2e)

    fake = _RecordingIssueTransport()
    drain_res = reporter.run_report_drain(
        dry_run=False,
        diagnostics_root=diag_e2e,
        config_home=cfg_e2e,
        transport=fake,
        enable_gitleaks=False,
        now=t0 + 10.0,
    )
    assert drain_res.attempted_count == 0
    assert len(fake.created_issues) == 0
    with outbox_mod.Outbox.open_writable(e2e_db) as obx:
        row = obx.get_entry("pre_revoke_fp")
        assert row is not None and row.state == "withdrawn"

    assert callable(getattr(outbox_mod, "expire_stale_pending", None))
    assert callable(getattr(reporter, "expire_stale_pending", None))
    absent_diag = tmp_path / "absent_diag"
    assert outbox_mod.expire_stale_pending(diagnostics_root=absent_diag, now=t0 + 10 * 86400) == 0
    assert not absent_diag.exists(), "expire_stale_pending() must not create DB when absent"


# ---------------------------------------------------------------------------
# 4. diagnostics/cli.py on core/cli_kit.py + PEP 562 lazy __init__.py (PERF-009)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_diag_cli_uses_cli_kit_zero_raw_stderr_and_schema(tmp_path: Path) -> None:
    """Exercise real bundle redaction, structured argument errors, and schema output."""
    cli_src = CLI_PATH.read_text(encoding="utf-8")
    cli_tree = ast.parse(cli_src, filename=str(CLI_PATH))
    cli_kit_imports: set[str] = set()
    for node in ast.walk(cli_tree):
        if isinstance(node, ast.ImportFrom) and node.module == "mindie_agent.core.cli_kit":
            cli_kit_imports.update(alias.name for alias in node.names)
    assert {"AgentArgumentParser", "emit_error_result"} <= cli_kit_imports, (
        f"diagnostics/cli.py must migrate to core.cli_kit, got {cli_kit_imports}"
    )

    from mindie_agent.diagnostics import cli as diag_cli
    attachment = tmp_path / "support.log"
    private_value = "10." + "24.36.48"
    attachment.write_text(f"worker address: {private_value}\n", encoding="utf-8")
    bundle = tmp_path / "bundle.json"
    out_bundle, err_bundle = io.StringIO(), io.StringIO()
    assert diag_cli.run_diag_cli(
        ["bundle", "--mode", "public", "--include-file", str(attachment), "-o", str(bundle), "--json"],
        stdout=out_bundle, stderr=err_bundle,
    ) == 0
    assert err_bundle.getvalue() == ""
    [exported] = json.loads(bundle.read_text(encoding="utf-8"))["attachments"]
    assert exported["name"] == attachment.name and exported["redactions_applied"] == 1
    assert private_value not in exported["content"]
    assert "worker address:" in exported["content"]

    malformed = tmp_path / "triage.json"
    malformed.write_text('{"schema":"mindie-triage/2",', encoding="utf-8")
    rejected_path = tmp_path / "rejected.json"
    out_bad_bundle, err_bad_bundle = io.StringIO(), io.StringIO()
    rc = diag_cli.run_diag_cli(
        ["bundle", "--from-triage", str(malformed), "-o", str(rejected_path), "--json"],
        stdout=out_bad_bundle, stderr=err_bad_bundle,
    )
    assert rc == 2 and err_bad_bundle.getvalue() == ""
    error = json.loads(out_bad_bundle.getvalue())
    assert error["schema"] == "mindie.result/1" and error["is_error"] is True
    assert error["error_code"] == "VALIDATION_ERROR" and error["effect_state"] == "not_applied"
    assert "Invalid JSON in --from-triage" in error["message"]
    assert not rejected_path.exists()

    out_arg = io.StringIO()
    err_arg = io.StringIO()
    rc_arg = diag_cli.run_diag_cli(
        ["report", "--providr", "gitcode", "--json"], stdout=out_arg, stderr=err_arg
    )
    assert rc_arg == 2
    assert err_arg.getvalue() == "", f"Expected zero stderr on argparse --json error, got: {err_arg.getvalue()!r}"
    arg_env = json.loads(out_arg.getvalue())
    assert arg_env["schema"] == "mindie.result/1"
    assert arg_env["exit_code"] == 2
    assert arg_env["error_code"] == "INVALID_ARGUMENTS"
    assert "--provider" in json.dumps(arg_env.get("input_repair", []))

    out_schema = io.StringIO()
    err_schema = io.StringIO()
    rc_schema = diag_cli.run_diag_cli(["--schema"], stdout=out_schema, stderr=err_schema)
    assert rc_schema == 0
    assert err_schema.getvalue() == ""
    schema_obj = json.loads(out_schema.getvalue())
    assert schema_obj["schema"] == "mindie-cli-schema/1"


@pytest.mark.tier1
def test_diagnostics_init_pep562_lazy_keeps_heavy_submodules_unimported_perf009() -> None:
    """PERF-009: bare `import mindie_agent.diagnostics` leaves heavy submodules unimported."""
    script = (
        "import json, sys\n"
        "import mindie_agent.diagnostics as d\n"
        "forbidden = [\n"
        "    'mindie_agent.diagnostics.bundle_doctor',\n"
        "    'mindie_agent.diagnostics.reporter',\n"
        "    'mindie_agent.diagnostics.outbox',\n"
        "    'mindie_agent.diagnostics.ring',\n"
        "    'mindie_agent.diagnostics.trace_query',\n"
        "    'mindie_agent.diagnostics.classifier',\n"
        "    'mindie_agent.diagnostics.evidence',\n"
        "    'mindie_agent.diagnostics.cli',\n"
        "    'sqlite3', 'ssl', 'urllib.request', 'ctypes',\n"
        "]\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "missing = []\n"
        "for name in ('configure', 'record_trace_event', 'query_trace', 'run_diag_status', 'expire_stale_pending'):\n"
        "    try:\n"
        "        ok = callable(getattr(d, name))\n"
        "    except AttributeError:\n"
        "        ok = False\n"
        "    if not ok:\n"
        "        missing.append(name)\n"
        "print(json.dumps({'loaded': loaded, 'missing': missing}))\n"
    )
    proc = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", script), Deadline.from_timeout(10), cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
    ))
    assert proc.exit_code == 0, proc.stderr or proc.stdout
    info = json.loads(proc.stdout.strip())
    assert info["loaded"] == [], f"PERF-009: bare import mindie_agent.diagnostics eagerly loaded {info['loaded']}"
    assert info["missing"] == [], f"Missing lazy exports on mindie_agent.diagnostics: {info['missing']}"
