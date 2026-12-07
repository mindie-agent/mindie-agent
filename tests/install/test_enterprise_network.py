# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 zero-internet E2E enterprise network tests (`ENT-T1-01..07`): real 407 proxy, MITM TLS CA, HTML SSO, --airgap, MAX_PATH=260."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import select
import shutil
import socket
import ssl
import subprocess
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core import io as core_io
from mindie_agent.core import net as core_net
from mindie_agent.core import platform as core_platform
from mindie_agent.core.outcome import Deadline, PreconditionError
from mindie_agent.install import channel, updater
from mindie_agent.knowledge.snapshot import load_compact_feed_manifest

from scripts import install as standalone_install

_NET_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "MINDIE_CA_BUNDLE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PIP_CERT",
    "MINDIE_OFFLINE",
    "MINDIE_CHANNEL_URL",
    "MINDIE_DISABLE_UPDATE_CHECK",
)


@pytest.fixture(autouse=True)
def _clean_net_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Strictly isolate network/CA/proxy/data/config env vars across every test."""
    for name in _NET_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "mindie_data"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "mindie_cfg"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "mindie_diag"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))


def _find_openssl_binary() -> str | None:
    found = shutil.which("openssl")
    if found is not None:
        return found
    git_bin = shutil.which("git")
    if git_bin is not None:
        git_path = Path(git_bin).resolve()
        for base in (git_path.parent, git_path.parent.parent):
            for rel in (Path("usr") / "bin" / "openssl.exe", Path("mingw64") / "bin" / "openssl.exe"):
                cand = base / rel
                if cand.is_file():
                    return str(cand)
    return None


def _generate_mitm_ca_and_leaf_cert(cert_dir: Path) -> tuple[Path, Path, Path]:
    """Generate a real self-signed MITM root CA + 127.0.0.1 leaf cert using LibreSSL/OpenSSL-portable config."""
    openssl_bin = _find_openssl_binary()
    assert openssl_bin is not None, "openssl binary required for real MITM TLS test"
    cert_dir.mkdir(parents=True, exist_ok=True)

    ca_key = cert_dir / "ca.key"
    ca_pem = cert_dir / "ca.pem"
    leaf_key = cert_dir / "leaf.key"
    leaf_csr = cert_dir / "leaf.csr"
    leaf_pem = cert_dir / "leaf.pem"

    ca_cnf = cert_dir / "ca.cnf"
    ca_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_ca\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = MindIE-Test-Corp-MITM-CA\n"
        "[v3_ca]\n"
        "basicConstraints = critical,CA:TRUE\n"
        "keyUsage = critical,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier = hash\n",
        encoding="utf-8",
    )
    leaf_cnf = cert_dir / "leaf.cnf"
    leaf_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "req_extensions = v3_req\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = 127.0.0.1\n"
        "[v3_req]\n"
        "basicConstraints = CA:FALSE\n"
        "keyUsage = digitalSignature,keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        "subjectAltName = IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_pem),
            "-days",
            "2",
            "-config",
            str(ca_cnf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            openssl_bin,
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(leaf_key),
            "-out",
            str(leaf_csr),
            "-config",
            str(leaf_cnf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            openssl_bin,
            "x509",
            "-req",
            "-in",
            str(leaf_csr),
            "-CA",
            str(ca_pem),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(leaf_pem),
            "-days",
            "2",
            "-extfile",
            str(leaf_cnf),
            "-extensions",
            "v3_req",
        ],
        check=True,
        capture_output=True,
    )
    return ca_pem, leaf_pem, leaf_key


def _start_https_server(
    leaf_pem: Path,
    leaf_key: Path,
    handler_cls: type[BaseHTTPRequestHandler],
) -> tuple[HTTPServer, int, threading.Thread]:
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(leaf_pem), keyfile=str(leaf_key))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, int(srv.server_port), thread


@pytest.mark.tier1
def test_ent_t1_01_real_http_proxy_407_and_cross_origin_redirect_header_scrub(
    tmp_path: Path,
) -> None:
    """ENT-T1-01: Real local HTTP proxy returning 407 -> PROXY_AUTH_REQUIRED; 302 redirect scrubs auth headers & never leaks creds."""
    secret_pw = "RedactedTok99!"
    expected_auth = "Basic " + base64.b64encode(f"corpuser:{secret_pw}".encode()).decode("ascii")
    origin_seen_headers: list[dict[str, str]] = []

    # 1. Local target origin behind cross-origin 302 redirect
    class _TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            origin_seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    target_srv = HTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = int(target_srv.server_port)
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()

    # 2. Local HTTP/CONNECT proxy requiring Proxy-Authorization (407 when absent/wrong)
    class _AuthProxyHandler(BaseHTTPRequestHandler):
        def do_CONNECT(self) -> None:
            auth = self.headers.get("Proxy-Authorization", "")
            if auth != expected_auth:
                self.send_response(407, "Proxy Authentication Required")
                self.send_header("Proxy-Authenticate", 'Basic realm="corp"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(502, "Bad Gateway")
            self.end_headers()

        def do_GET(self) -> None:
            auth = self.headers.get("Proxy-Authorization", "")
            if auth != expected_auth:
                body = b"Proxy auth required"
                self.send_response(407, "Proxy Authentication Required")
                self.send_header("Proxy-Authenticate", 'Basic realm="corp"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/final")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    proxy_srv = HTTPServer(("127.0.0.1", 0), _AuthProxyHandler)
    proxy_port = int(proxy_srv.server_port)
    threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

    try:
        # (a) Unauthenticated request through real HTTPS CONNECT proxy -> 407 -> PROXY_AUTH_REQUIRED
        # Note: core/net.py:557-559 passes parsed.netloc directly (userinfo-in-proxy-URL tracked for Wave 4).
        bad_proxy_env = {"HTTPS_PROXY": f"http://127.0.0.1:{proxy_port}"}
        opener_407 = core_net.build_outbound_opener(env=bad_proxy_env)
        req_407 = urllib.request.Request("https://release.corp.invalid/release-channel.json")
        with pytest.raises((urllib.error.HTTPError, urllib.error.URLError, OSError)) as http_err:
            opener_407.open(req_407, timeout=5.0)
        assert "407" in str(http_err.value)
        classified = core_net.classify_network_failure(
            http_err.value,
            url="https://corpuser:WrongPass@release.corp.invalid/release-channel.json",
            env=bad_proxy_env,
        )
        assert classified.error_code == "PROXY_AUTH_REQUIRED"
        assert classified.reportable is False
        assert classified.doc_ref.endswith("#profile-b-auth-proxy")
        assert "WrongPass" not in json.dumps(classified.to_dict())

        # (b) Cross-origin redirect strips Authorization & Proxy-authorization headers
        # Use a redirector HTTPS/HTTP server on 127.0.0.1:<p1> -> 127.0.0.1:<target_port>
        class _Redirector(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/final")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        redir_srv = HTTPServer(("127.0.0.1", 0), _Redirector)
        redir_port = int(redir_srv.server_port)
        threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
        try:
            opener_redir = core_net.build_outbound_opener(allow_loopback_http=True, env={})
            req_r = urllib.request.Request(
                f"http://127.0.0.1:{redir_port}/start",
                headers={
                    "Authorization": f"Bearer {secret_pw}",
                    "Proxy-Authorization": expected_auth,
                },
            )
            with opener_redir.open(req_r, timeout=5.0) as resp:
                assert json.loads(resp.read().decode("utf-8")) == {"ok": True}
            assert len(origin_seen_headers) == 1
            assert "authorization" not in origin_seen_headers[0]
            assert "proxy-authorization" not in origin_seen_headers[0]
        finally:
            redir_srv.shutdown()
            redir_srv.server_close()

        # (c) sanitize_url never leaks password credentials
        sanitized = core_net.sanitize_url(f"http://corpuser:{secret_pw}@proxy.example.com:8080/x?token={secret_pw}")
        assert secret_pw not in sanitized
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


@pytest.mark.tier1
def test_ent_t1_02_real_mitm_self_signed_tls_rejected_by_default_and_recovered_via_ca_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ENT-T1-02: Local self-signed MITM TLS rejected -> CORP_CA_UNTRUSTED; recovered via --ca-bundle & SSL_CERT_FILE."""
    ca_pem, leaf_pem, leaf_key = _generate_mitm_ca_and_leaf_cert(tmp_path / "certs")
    payload_bytes = json.dumps({"schema": "mindie-channel/1", "ok": True}).encode("utf-8")

    class _TlsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/downgrade":
                self.send_response(302)
                self.send_header("Location", "http://example.invalid/plain")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv, port, _ = _start_https_server(leaf_pem, leaf_key, _TlsHandler)
    try:
        url = f"https://127.0.0.1:{port}/release-channel.json"

        # 1. Default trust store MUST reject self-signed MITM cert -> CORP_CA_UNTRUSTED
        opener_default = core_net.build_outbound_opener(env={})
        with pytest.raises((urllib.error.URLError, ssl.SSLError)) as exc_info:
            opener_default.open(url, timeout=5.0)
        classified = core_net.classify_network_failure(exc_info.value, url=url, env={})
        assert classified.error_code == "CORP_CA_UNTRUSTED"
        assert classified.reportable is False
        assert classified.doc_ref.endswith("#profile-a-proxy-mitm-ca")

        # 2. Explicit --ca-bundle recovers cleanly
        opener_ca = core_net.build_outbound_opener(ca_bundle=ca_pem, env={})
        with opener_ca.open(url, timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        # 3. SSL_CERT_FILE env recovers cleanly
        monkeypatch.setenv("SSL_CERT_FILE", str(ca_pem))
        opener_env = core_net.build_outbound_opener()
        with opener_env.open(url, timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        # 4. Invalid explicit --ca-bundle fails fast with CA_BUNDLE_INVALID (exit 10)
        bad_ca = tmp_path / "nonexistent-ca.pem"
        with pytest.raises(core_net.EnterpriseNetworkError) as bad_exc:
            core_net.build_ssl_context(ca_bundle=bad_ca)
        assert bad_exc.value.exit_code == 10
        assert bad_exc.value.structured.error_code == "CA_BUNDLE_INVALID"

        # 5. HTTPS -> HTTP downgrade redirect rejected fail-closed
        with pytest.raises((core_net.EnterpriseNetworkError, urllib.error.URLError, ValueError)):
            opener_ca.open(f"https://127.0.0.1:{port}/downgrade", timeout=5.0)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier1
def test_ent_t1_03_real_html_sso_interstitial_detected_fail_closed(tmp_path: Path) -> None:
    """ENT-T1-03: HTTP 200 HTML SSO interstitial (even spoofed octet-stream) classified as GITCODE_RELEASE_BLOCKED."""
    ca_pem, leaf_pem, leaf_key = _generate_mitm_ca_and_leaf_cert(tmp_path / "sso_certs")
    sso_html = b"<!DOCTYPE html><html><head><title>Corp SSO Login</title></head><body>Sign in</body></html>"

    class _SsoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            ct = "text/html; charset=utf-8" if self.path == "/html" else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(sso_html)))
            self.end_headers()
            self.wfile.write(sso_html)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv, port, _ = _start_https_server(leaf_pem, leaf_key, _SsoHandler)
    try:
        for path in ("/html", "/spoofed"):
            url = f"https://127.0.0.1:{port}{path}"
            with pytest.raises(core_net.EnterpriseNetworkError) as exc_info:
                channel.fetch_release_channel(url, ca_bundle=ca_pem)
            assert exc_info.value.structured.error_code == "GITCODE_RELEASE_BLOCKED"
            assert exc_info.value.structured.reportable is False
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier1
@pytest.mark.parametrize("airgap", [True, False], ids=["option", "environment"])
def test_ent_t1_04_airgap_zero_network_fails_outbound_and_succeeds_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    airgap: bool,
) -> None:
    """ENT-T1-04: Offline mode rejects channel fetches before connecting and permits local ingestion."""
    if not airgap:
        monkeypatch.setenv("MINDIE_OFFLINE", "1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/release-channel.json"
        with pytest.raises(core_net.EnterpriseNetworkError) as air_exc:
            channel.fetch_release_channel(
                url, airgap=airgap, allow_loopback_http=True, deadline=Deadline.from_timeout(2),
            )
        assert air_exc.value.exit_code == 10
        assert air_exc.value.structured.error_code == "INCOMPLETE_AIRGAP_BUNDLE"
        assert not select.select([listener], [], [], 0)[0], "Offline fetch opened a TCP connection"

    # 2. Local offline bundle discovery + strict filename-bound SHA256SUMS + corpora ingest succeed offline
    bundle_dir = tmp_path / "offline-drop"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    wh_tgz = bundle_dir / "mindie-agent-0.2.0-wheelhouse.tar.gz"
    with tarfile.open(wh_tgz, "w:gz") as tf:
        data = b"wheel-bytes"
        ti = tarfile.TarInfo("mindie_agent-0.2.0-py3-none-any.whl")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    wh_sha = hashlib.sha256(wh_tgz.read_bytes()).hexdigest()

    corpora_tgz = bundle_dir / "mindie-corpora-0.2.0.tar.gz"
    with tarfile.open(corpora_tgz, "w:gz") as tf:
        cm = json.dumps({"schema": "mindie-corpus/3", "corpus_version": "0.2.0", "nodes_dir": "nodes"}).encode("utf-8")
        cmi = tarfile.TarInfo("corpora/corpus-manifest.json")
        cmi.size = len(cm)
        tf.addfile(cmi, io.BytesIO(cm))
        u = b"---\nunit_id: unit-offline-1\nrevision: 1\ntier: L1\n---\n# Offline Unit\n"
        ti = tarfile.TarInfo("corpora/nodes/ascend/unit-offline-1.md")
        ti.size = len(u)
        tf.addfile(ti, io.BytesIO(u))
    corp_sha = hashlib.sha256(corpora_tgz.read_bytes()).hexdigest()

    sums_path = bundle_dir / "SHA256SUMS"
    sums_path.write_text(
        f"{wh_sha}  {wh_tgz.name}\n{corp_sha}  {corpora_tgz.name}\n",
        encoding="utf-8",
    )
    parsed = channel.parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    assert parsed[wh_tgz.name] == wh_sha
    assert parsed[corpora_tgz.name] == corp_sha

    data_home = tmp_path / "offline_data"
    ingested = updater.ingest_corpora_archive(corpora_tgz, data_home=data_home, expected_sha256=corp_sha)
    compact_manifest = load_compact_feed_manifest(ingested)
    assert (ingested / "compact-paths.json").is_file()
    files_map, _ = compact_manifest
    matched_disk = [disk_rel for logical, disk_rel in files_map.items() if logical.endswith("unit-offline-1.md")]
    assert matched_disk and (ingested / matched_disk[0]).is_file()

    # 3. 1-byte tamper in expected sha fails closed (CHECKSUM_MISMATCH)
    bad_sha = ("0" if corp_sha[0] != "0" else "1") + corp_sha[1:]
    with pytest.raises(PreconditionError) as tamper_exc:
        updater.ingest_corpora_archive(corpora_tgz, data_home=tmp_path / "tamper_data", expected_sha256=bad_sha)
    assert tamper_exc.value.error_code == "CHECKSUM_MISMATCH"


@pytest.mark.tier1
def test_ent_t1_05_loopback_proxy_bypass_cidr_no_proxy_and_socks5_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ENT-T1-05: Loopback opener ignores poisoned proxy; CIDR NO_PROXY matches; socks5 fails fast."""
    class _LocalHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"loopback":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _LocalHandler)
    port = int(srv.server_port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)

        loop_opener = core_net.build_loopback_opener()
        with loop_opener.open(f"http://127.0.0.1:{port}/ping", timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"loopback": "ok"}

        assert core_net.matches_no_proxy("127.0.0.2", "127.0.0.0/8") is True
        assert core_net.matches_no_proxy("192.0.2.5", "127.0.0.0/8") is False

        with pytest.raises(core_net.EnterpriseNetworkError) as socks_exc:
            core_net.resolve_proxies_for_url(
                "https://gitcode.com/Ascend/MindIE-Agent",
                env={"HTTPS_PROXY": "socks5://127.0.0.1:1080"},
            )
        assert socks_exc.value.structured.error_code == "DNS_OR_FIREWALL_BLOCKED"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier0
def test_ent_t1_07_max_path_260_extended_path_preflight_and_deep_archive_extraction(
    tmp_path: Path,
) -> None:
    """ENT-T1-07: Windows MAX_PATH=260 extended path prefixing, >110-char preflight fail-closed, and 180-char archive extraction."""
    deep_win_path = "C:\\Users\\testuser\\AppData\\Local\\mindie-agent\\" + ("nested_segment\\" * 16) + "unit.md"
    assert len(deep_win_path) > 260
    ext = core_platform.to_win_extended_path(deep_win_path, force=True)
    assert ext.startswith("\\\\?\\C:\\"), f"Expected \\\\?\\ prefix for >260 path, got: {ext}"

    unc_deep = "\\\\corp-nas\\share\\" + ("subdir\\" * 36) + "file.json"
    ext_unc = core_platform.to_win_extended_path(unc_deep, force=True)
    assert ext_unc.startswith("\\\\?\\UNC\\corp-nas\\share\\")

    long_data_home = "C:\\Users\\" + ("very_long_username_segment_" * 4) + "\\mindie_data"
    assert len(long_data_home) > 110
    allow_long_paths = core_platform.is_win_long_paths_enabled()
    ok_budget, msg = core_platform.check_win_path_budget(long_data_home)
    assert ok_budget is allow_long_paths
    if allow_long_paths:
        assert msg is None
    else:
        assert msg is not None and "MAX_PATH=260" in msg

    # Exercise the standalone installer's path length check on every platform.
    with pytest.raises(standalone_install._InstallCliError, match="MAX_PATH") as too_long:
        standalone_install._check_win_path_length("slot_python", Path(ext), 260)
    assert too_long.value.error_code == "LONG_PATH_EXCEEDED"
    standalone_install._check_win_path_length("slot_python", Path(r"C:\ma\python.exe"), 260)

    # Short data_home passes budget even on LongPathsEnabled=0
    ok_short, msg_short = core_platform.check_win_path_budget("C:\\ma")
    assert ok_short is True and msg_short is None

    # Real archive extraction with 180-char member path succeeds via safe_extract_archive
    deep_member = "corpora/nodes/" + ("ascend_subsystem_hierarchy/" * 5) + "unit_long_path_verified_v1.md"
    assert len(deep_member) >= 165
    arc_path = tmp_path / "deep.tar.gz"
    with tarfile.open(arc_path, "w:gz") as tf:
        body = b"# Deep unit\n"
        ti = tarfile.TarInfo(deep_member)
        ti.size = len(body)
        tf.addfile(ti, io.BytesIO(body))
    dest = tmp_path / "feeds" / "r" / "0123456789abcdef"
    core_io.safe_extract_archive(arc_path, dest)
    extracted = Path(core_platform.to_win_extended_path(dest / deep_member))
    assert extracted.is_file()
    assert extracted.read_text(encoding="utf-8") == "# Deep unit\n"
