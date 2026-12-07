# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify enterprise networking policy and lazy core imports."""

from __future__ import annotations

import base64
import http.server
import importlib
import os
import shutil
import socket
import ssl
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned


def _net() -> ModuleType:
    return importlib.import_module("mindie_agent.core.net")


@contextmanager
def _local_http_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> Iterator[tuple[http.server.ThreadingHTTPServer, int]]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.tier1
def test_ca_bundle_6_level_precedence_and_invalid_fail_fast(tmp_path: Path) -> None:
    """Swarm E §2.1: 6-level CA precedence and fail-fast CA_BUNDLE_INVALID (exit_code=10)."""
    net = _net()
    pem_sample = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n"
    p_cli = tmp_path / "cli.pem"
    p_mindie = tmp_path / "mindie.pem"
    p_ssl = tmp_path / "ssl.pem"
    p_req = tmp_path / "req.pem"
    p_curl = tmp_path / "curl.pem"
    p_pip = tmp_path / "pip.pem"
    for p in (p_cli, p_mindie, p_ssl, p_req, p_curl, p_pip):
        p.write_text(pem_sample, encoding="utf-8")

    env = {
        "MINDIE_CA_BUNDLE": str(p_mindie),
        "SSL_CERT_FILE": str(p_ssl),
        "REQUESTS_CA_BUNDLE": str(p_req),
        "CURL_CA_BUNDLE": str(p_curl),
        "PIP_CERT": str(p_pip),
    }

    assert net.resolve_ca_bundle(ca_bundle=p_cli, env=env).path == str(p_cli)
    assert net.resolve_ca_bundle(env=env).path == str(p_mindie)
    del env["MINDIE_CA_BUNDLE"]
    assert net.resolve_ca_bundle(env=env).path == str(p_ssl)
    del env["SSL_CERT_FILE"]
    assert net.resolve_ca_bundle(env=env).path == str(p_req)
    del env["REQUESTS_CA_BUNDLE"]
    assert net.resolve_ca_bundle(env=env).path == str(p_curl)
    del env["CURL_CA_BUNDLE"]
    assert net.resolve_ca_bundle(env=env).path == str(p_pip)
    del env["PIP_CERT"]
    sys_res = net.resolve_ca_bundle(env=env)
    assert sys_res.source == "system" and sys_res.path is None

    # Missing file -> CA_BUNDLE_INVALID (exit=10)
    with pytest.raises(net.EnterpriseNetworkError) as missing_exc:
        net.resolve_ca_bundle(ca_bundle=tmp_path / "missing.pem", env={})
    assert missing_exc.value.error_code == "CA_BUNDLE_INVALID"
    assert int(missing_exc.value.exit_code) == 10
    assert missing_exc.value.reportable is False

    # Non-PEM file -> CA_BUNDLE_INVALID (exit=10)
    bad_pem = tmp_path / "not-a-cert.txt"
    bad_pem.write_text("<html>not a certificate</html>", encoding="utf-8")
    with pytest.raises(net.EnterpriseNetworkError) as bad_exc:
        net.resolve_ca_bundle(ca_bundle=bad_pem, env={})
    assert bad_exc.value.error_code == "CA_BUNDLE_INVALID"
    assert int(bad_exc.value.exit_code) == 10


@pytest.mark.tier1
def test_cross_origin_redirect_strips_authorization_and_proxy_authorization() -> None:
    """ENT-GAP-002: Cross-origin redirect MUST strip Authorization and Proxy-authorization headers."""
    redirect_token = "super_secret_" + "token_1234"

    net = _net()
    received_headers: dict[str, str] = {}

    class _TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            for k, v in self.headers.items():
                received_headers[k.lower()] = v
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    with _local_http_server(_TargetHandler) as (_, target_port):
        target_url = f"http://127.0.0.1:{target_port}/final"

        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", target_url)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

        with _local_http_server(_RedirectHandler) as (_, redir_port):
            opener = net.build_outbound_opener(
                env={}, https_only=False, allow_loopback_http=True
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{redir_port}/start",
                headers={
                    "Authorization": f"Bearer {redirect_token}",
                    "Proxy-Authorization": "Basic dXNlcjpwYXNz",
                    "X-Custom-Safe": "keep-me",
                },
            )
            with opener.open(req, timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.read() == b'{"ok":true}'

    assert "authorization" not in received_headers
    assert "proxy-authorization" not in received_headers
    assert received_headers.get("x-custom-safe") == "keep-me"


@pytest.mark.tier1
def test_cidr_no_proxy_all_proxy_scheme_check_and_loopback_opener() -> None:
    """ENT-GAP-003: CIDR NO_PROXY, fail-fast ALL_PROXY socks5://, loopback bypass + no-redirect."""
    cidr_bypass_ip = "10." + "5.6.7"

    net = _net()
    assert net.matches_no_proxy("10." + "20.30.40", "10.0.0.0/8, .corp.example") is True
    assert net.matches_no_proxy("192.168." + "1.5", "10.0.0.0/8, 192.168.0.0/16") is True
    assert net.matches_no_proxy("203.0.113.5", "10.0.0.0/8, 192.168.0.0/16") is False
    assert net.matches_no_proxy("pkg.corp.example", ".corp.example") is True

    # CIDR NO_PROXY bypasses HTTPS_PROXY
    env_cidr = {
        "HTTPS_PROXY": "http://proxy.corp.example:8080",
        "NO_PROXY": "10.0.0.0/8,localhost",
    }
    assert net.resolve_proxies_for_url(f"https://{cidr_bypass_ip}/release.json", env=env_cidr) == {}
    assert net.resolve_proxies_for_url("https://gitcode.com/Ascend/MindIE-Agent", env=env_cidr) == {
        "https": "http://proxy.corp.example:8080"
    }

    # Unsupported socks5:// ALL_PROXY fails fast instead of silent bypass
    with pytest.raises(net.EnterpriseNetworkError) as socks_exc:
        net.resolve_proxies_for_url(
            "https://gitcode.com/Ascend/MindIE-Agent",
            env={"ALL_PROXY": "socks5://127.0.0.1:1080"},
        )
    assert socks_exc.value.error_code == "DNS_OR_FIREWALL_BLOCKED"

    # Loopback opener ignores poisoned proxy env AND refuses redirects
    class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redir":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"loopback-ok")

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    with _local_http_server(_LoopbackHandler) as (_, port):
        poisoned_env = {
            "HTTP_PROXY": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1",
            "ALL_PROXY": "http://127.0.0.1:1",
        }
        loop_opener = net.build_loopback_opener(env=poisoned_env)
        with loop_opener.open(f"http://127.0.0.1:{port}/ok", timeout=5.0) as resp:
            assert resp.read() == b"loopback-ok"
        with pytest.raises(urllib.error.HTTPError) as redir_exc:
            loop_opener.open(f"http://127.0.0.1:{port}/redir", timeout=5.0)
        assert redir_exc.value.code == 302


@pytest.mark.tier1
def test_git_transport_env_offline_sanitize_html_redacted_env_9code_classifier_and_probe(
    tmp_path: Path,
) -> None:
    """Swarm E E-1: git_transport_environment, assert_network_allowed, sanitize_url, HTML sniff, 9 codes, probe."""
    url_password = "TopSecret" + "99"
    query_token = "abc" + "123"
    proxy_password = "SuperSecret" + "Pwd"
    private_ip = "10." + "20.30.40"

    net = _net()
    ca_file = tmp_path / "corp.pem"
    ca_file.write_text("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n", encoding="utf-8")

    # 1. git_transport_environment preserves user http.* keys (including intranet sslVerify=false) & never forces schannel
    caller_env = {
        "PATH": "/usr/bin",
        "HTTPS_PROXY": "http://proxy.example.com:8080",
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "http.proxy",
        "GIT_CONFIG_VALUE_0": "http://proxy.example.com:8080",
        "GIT_CONFIG_KEY_1": "http.sslVerify",
        "GIT_CONFIG_VALUE_1": "false",
        "GIT_CONFIG_KEY_2": "http.sslCAInfo",
        "GIT_CONFIG_VALUE_2": str(ca_file),
    }
    git_env = net.git_transport_environment(env=caller_env, ca_bundle=ca_file)
    assert git_env["GIT_TERMINAL_PROMPT"] == "0"
    assert git_env["GCM_INTERACTIVE"] == "never"
    assert git_env["GIT_SSL_CAINFO"] == str(ca_file)
    # Never forces schannel; respects corporate intranet user http.sslVerify=false
    joined_vals = " ".join(f"{k}={v}" for k, v in git_env.items()).lower()
    assert "schannel" not in joined_vals
    assert git_env.get("GIT_CONFIG_COUNT") == "3"
    assert git_env.get("GIT_CONFIG_KEY_1") == "http.sslVerify"
    assert git_env.get("GIT_CONFIG_VALUE_1") == "false"

    # 2. assert_network_allowed under MINDIE_OFFLINE=1
    with pytest.raises(net.EnterpriseNetworkError) as off_exc:
        net.assert_network_allowed("download release", env={"MINDIE_OFFLINE": "1"})
    assert off_exc.value.error_code == "INCOMPLETE_AIRGAP_BUNDLE"
    assert int(off_exc.value.exit_code) == 10

    # 3. sanitize_url strips userinfo & token query params
    clean_url = net.sanitize_url(f"https://alice:{url_password}@proxy.example.com:8443/dl?token={query_token}&v=2")
    assert url_password not in clean_url
    assert query_token not in clean_url
    assert "proxy.example.com:8443/dl" in clean_url

    # 4. detect_html_interstitial
    assert net.detect_html_interstitial(b'{"schema":"ok"}', content_type="text/html; charset=utf-8") is True
    assert net.detect_html_interstitial(b"  <!DOCTYPE html><html><body>SSO Login</body></html>") is True
    assert net.detect_html_interstitial(b'{"schema":"ok"}', content_type="application/json") is False

    # 5. collect_redacted_net_env returns var NAMES ONLY (zero credential leakage)
    secret_env = {
        "HTTPS_PROXY": f"http://corpuser:{proxy_password}@{private_ip}:8080",
        "MINDIE_CA_BUNDLE": str(ca_file),
        "MINDIE_OFFLINE": "0",
    }
    env_names = net.collect_redacted_net_env(env=secret_env)
    assert "HTTPS_PROXY" in env_names and "MINDIE_CA_BUNDLE" in env_names
    assert all(proxy_password not in item and private_ip not in item for item in env_names)

    # 6. All 9 enterprise error codes deterministically classified with reportable=False
    cases = [
        (net.EnterpriseNetworkError(net.classify_network_failure("offline", stage="airgap")), "INCOMPLETE_AIRGAP_BUNDLE"),
        (ValueError("SHA256 checksum mismatch for wheelhouse.tar.gz"), "CHECKSUM_MISMATCH"),
        (OSError(36, "File name too long (ENAMETOOLONG)"), "LONG_PATH_EXCEEDED"),
        (urllib.error.HTTPError("https://x", 407, "Proxy Authentication Required", {}, None), "PROXY_AUTH_REQUIRED"),
        (ssl.SSLCertVerificationError(1, "certificate verify failed: self-signed"), "CORP_CA_UNTRUSTED"),
        (RuntimeError("uv failed downloading python-build-standalone"), "UV_DOWNLOAD_BLOCKED"),
        (RuntimeError("SSO login page"), "GITCODE_RELEASE_BLOCKED"),
        (RuntimeError("Could not find a version satisfying wheel from pypi index"), "PYPI_INDEX_BLOCKED"),
        (socket.gaierror(-2, "Name or service not known"), "DNS_OR_FIREWALL_BLOCKED"),
    ]
    seen_codes: set[str] = set()
    for idx, (exc_obj, expected_code) in enumerate(cases):
        if expected_code == "GITCODE_RELEASE_BLOCKED":
            classified = net.classify_network_failure(
                exc_obj,
                stage="release",
                url="https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/release-channel.json",
                content_type="text/html",
                body_prefix=b"<html>SSO</html>",
                env=secret_env,
            )
        elif expected_code == "PYPI_INDEX_BLOCKED":
            classified = net.classify_network_failure(
                exc_obj, stage="pypi", url="https://pypi.org/simple/", env=secret_env
            )
        elif expected_code == "UV_DOWNLOAD_BLOCKED":
            classified = net.classify_network_failure(exc_obj, stage="uv", env=secret_env)
        elif expected_code == "INCOMPLETE_AIRGAP_BUNDLE":
            classified = net.classify_network_failure(
                RuntimeError("MINDIE_OFFLINE enabled"), stage="airgap", env={"MINDIE_OFFLINE": "1"}
            )
        else:
            classified = net.classify_network_failure(exc_obj, stage=f"s{idx}", env=secret_env)
        assert classified.error_code == expected_code
        assert classified.schema == "mindie-enterprise-net-error/1"
        assert classified.reportable is False
        assert classified.doc_ref.startswith("docs/install/enterprise-network.md#")
        seen_codes.add(classified.error_code)
    assert len(seen_codes) == 9

    # 6b. Malformed X.509 body inside PEM markers is rejected by OpenSSL inside build_ssl_context
    with pytest.raises(net.EnterpriseNetworkError) as ssl_bad:
        net.build_ssl_context(ca_bundle=ca_file, env={})
    assert ssl_bad.value.error_code == "CA_BUNDLE_INVALID"
    assert int(ssl_bad.value.exit_code) == 10

    # 7. Zero-write probe_enterprise_network against real local server
    class _OkHandler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    with _local_http_server(_OkHandler) as (_, port):
        report = net.probe_enterprise_network(
            urls=[f"http://127.0.0.1:{port}/health"],
            env={},
            timeout_s=5.0,
        )
        assert report.offline is False
        assert report.ca_source == "system"
        assert report.error is None
        assert any(c.status == "ok" for c in report.checks)


def _openssl_for_tls_tests() -> str | None:
    openssl_bin = shutil.which("openssl")
    ci = os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")
    if openssl_bin is None and ci:
        pytest.fail("CI requires openssl on PATH to exercise the local TLS regressions")
    return openssl_bin


def _make_tls_certificate(
    openssl_bin: str, cert_file: Path, key_file: Path, hostname: str, subject_alt_name: str
) -> None:
    config_file = cert_file.with_suffix(".cnf")
    atomic_write_text(config_file, "[req]\ndistinguished_name = dn\n[dn]\n")
    proc = run_owned(
        ProcessSpec(
            argv=(
                openssl_bin,
                "req",
                "-config",
                str(config_file),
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
                f"/CN={hostname}",
                "-addext",
                f"subjectAltName={subject_alt_name}",
            ),
            deadline=Deadline.from_timeout(10),
        )
    )
    if proc.exit_code != 0 or proc.timed_out:
        pytest.fail(f"openssl certificate generation failed: {proc.stderr.decode(errors='replace').strip()}")


@pytest.mark.tier1
def test_real_local_https_server_custom_ca_trusted_vs_system_ca_untrusted(tmp_path: Path) -> None:
    """Swarm E E-1: Real local HTTPS server succeeds with custom --ca-bundle and classifies untrusted CA."""
    openssl_bin = _openssl_for_tls_tests()
    if openssl_bin is None:
        pytest.skip("openssl binary not available for ephemeral test cert")
    net = _net()

    cert_file = tmp_path / "server.pem"
    key_file = tmp_path / "server.key"
    _make_tls_certificate(openssl_bin, cert_file, key_file, "127.0.0.1", "IP:127.0.0.1")

    class _TlsHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"tls":"ok"}')

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TlsHandler)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    server.socket = srv_ctx.wrap_socket(server.socket, server_side=True)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"https://127.0.0.1:{port}/check"
        # 1. With matching CA bundle -> succeeds over real TLS 1.2+
        trusted_opener = net.build_outbound_opener(ca_bundle=cert_file, env={}, https_only=True)
        with trusted_opener.open(url, timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.read() == b'{"tls":"ok"}'

        # 2. Without custom CA bundle -> fails TLS verification & classifies as CORP_CA_UNTRUSTED
        default_opener = net.build_outbound_opener(env={}, https_only=True)
        with pytest.raises(urllib.error.URLError) as tls_exc:
            default_opener.open(url, timeout=5.0)
        classified = net.classify_network_failure(tls_exc.value, stage="download", url=url, env={})
        assert classified.error_code == "CORP_CA_UNTRUSTED"
        assert classified.reportable is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.tier1
def test_authenticated_http_and_https_proxy_sends_proxy_authorization_and_scrubs_on_redirect(
    tmp_path: Path,
) -> None:
    """Real local HTTP/HTTPS CONNECT proxy verifies Proxy-Authorization Basic auth, redirect scrubbing, and zero credential leaks."""
    http_proxy_password = "p%40ss" + "%3A123"
    wrong_proxy_password = "WrongSuperSecret" + "99"
    https_proxy_password = "sec%2F" + "ret"

    net = _net()
    expected_http_auth = "Basic " + base64.b64encode(b"alice:p@ss:123").decode("ascii")
    expected_https_auth = "Basic " + base64.b64encode(b"bob:sec/ret").decode("ascii")

    # 1. Real local origin server for cross-origin redirect target (loopback -> NO proxy)
    origin_headers: dict[str, str] = {}

    class _OriginHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            for k, v in self.headers.items():
                origin_headers[k.lower()] = v
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"origin":"reached"}')

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    # Generate an ephemeral self-signed TLS cert for example.com (when openssl is available)
    tls_ctx: ssl.SSLContext | None = None
    cert_file = tmp_path / "example.pem"
    key_file = tmp_path / "example.key"
    openssl_bin = _openssl_for_tls_tests()
    if openssl_bin is not None:
        _make_tls_certificate(openssl_bin, cert_file, key_file, "example.com", "DNS:example.com")
        tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))

    with _local_http_server(_OriginHandler) as (_, origin_port):
        redirect_target = f"http://127.0.0.1:{origin_port}/after-redirect"
        http_seen: list[tuple[str, str | None]] = []
        connect_seen: list[tuple[str, str | None]] = []
        inner_https_headers: dict[str, str] = {}

        class _AuthProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                auth = self.headers.get("Proxy-Authorization")
                http_seen.append((self.path, auth))
                if auth != expected_http_auth:
                    body = b"proxy auth required"
                    self.send_response(407, "Proxy Authentication Required")
                    self.send_header("Proxy-Authenticate", 'Basic realm="corp"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.endswith("/redir"):
                    self.send_response(302)
                    self.send_header("Location", redirect_target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = b'{"proxied":"http"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_CONNECT(self) -> None:
                auth = self.headers.get("Proxy-Authorization")
                connect_seen.append((self.path, auth))
                if auth != expected_https_auth:
                    self.send_response(407, "Proxy Authentication Required")
                    self.send_header("Proxy-Authenticate", 'Basic realm="corp"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if tls_ctx is None:
                    self.send_response(502, "No local TLS cert")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                self.wfile.flush()
                tls_sock = tls_ctx.wrap_socket(self.connection, server_side=True)
                try:
                    raw_req = b""
                    while b"\r\n\r\n" not in raw_req:
                        chunk = tls_sock.recv(4096)
                        if not chunk:
                            break
                        raw_req += chunk
                    for line in raw_req.decode("latin1").split("\r\n")[1:]:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            inner_https_headers[k.strip().lower()] = v.strip()
                    payload = b'{"proxied":"https"}'
                    tls_sock.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Connection: close\r\n"
                        + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                        + payload
                    )
                finally:
                    tls_sock.close()
                self.close_connection = True

            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

        with _local_http_server(_AuthProxyHandler) as (_, proxy_port):
            # A. Authenticated HTTP_PROXY with URL-encoded special chars in password
            http_env = {
                "HTTP_PROXY": f"http://alice:{http_proxy_password}@127.0.0.1:{proxy_port}",
            }
            http_opener = net.build_outbound_opener(
                env=http_env, https_only=False, allow_loopback_http=True
            )
            with http_opener.open("http://example.com/resource", timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.read() == b'{"proxied":"http"}'
            assert http_seen[-1] == ("http://example.com/resource", expected_http_auth)

            # B. Cross-origin redirect from proxied URL to direct loopback origin strips Proxy-Authorization
            with http_opener.open("http://example.com/redir", timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.read() == b'{"origin":"reached"}'
            assert "proxy-authorization" not in origin_headers

            # C. Wrong credentials -> HTTP 407 classified cleanly without leaking credentials
            bad_env = {
                "HTTP_PROXY": f"http://alice:{wrong_proxy_password}@127.0.0.1:{proxy_port}",
            }
            bad_opener = net.build_outbound_opener(env=bad_env, https_only=False)
            with pytest.raises(urllib.error.HTTPError) as err_407:
                bad_opener.open("http://example.com/resource", timeout=5.0)
            assert err_407.value.code == 407
            classified = net.classify_network_failure(
                err_407.value, stage="download", url="http://example.com/resource", env=bad_env
            )
            assert classified.error_code == "PROXY_AUTH_REQUIRED"
            assert wrong_proxy_password not in str(err_407.value)
            assert wrong_proxy_password not in classified.original_error
            assert wrong_proxy_password not in classified.message

            # D. Authenticated HTTPS_PROXY sends Proxy-Authorization on CONNECT and NEVER to origin
            https_env = {
                "HTTPS_PROXY": f"http://bob:{https_proxy_password}@127.0.0.1:{proxy_port}",
            }
            https_opener = net.build_outbound_opener(
                ca_bundle=cert_file if tls_ctx is not None else None,
                env=https_env,
                https_only=True,
            )
            if tls_ctx is not None:
                with https_opener.open("https://example.com/secure", timeout=5.0) as resp:
                    assert resp.status == 200
                    assert resp.read() == b'{"proxied":"https"}'
                assert connect_seen[-1] == ("example.com:443", expected_https_auth)
                assert "proxy-authorization" not in inner_https_headers
            else:
                with pytest.raises((urllib.error.URLError, OSError)):
                    https_opener.open("https://example.com/secure", timeout=5.0)
                assert connect_seen[-1] == ("example.com:443", expected_https_auth)


@pytest.mark.tier0
def test_bug71_loopback_opener_blocks_file_data_ftp_and_non_loopback(tmp_path: Path) -> None:
    """build_loopback_opener must reject file://, data:, ftp://, and non-loopback hosts."""
    net = _net()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_LOCAL_FILE", encoding="utf-8")

    loop_opener = net.build_loopback_opener()
    out_opener = net.build_outbound_opener()
    disallowed = (urllib.request.FileHandler, urllib.request.DataHandler, urllib.request.FTPHandler)
    assert not any(isinstance(h, disallowed) for h in loop_opener.handlers)
    assert not any(isinstance(h, disallowed) for h in out_opener.handlers)

    for url, expected_scheme in (
        (secret.as_uri(), "file"),
        ("data:text/plain,EXFIL", "data"),
        ("ftp://example.invalid/x", "ftp"),
    ):
        with pytest.raises(urllib.error.URLError, match=f"Disallowed URL scheme: '{expected_scheme}'"):
            loop_opener.open(url, timeout=2.0)

    with pytest.raises(urllib.error.URLError, match="refused non-loopback host"):
        loop_opener.open("http://192.0.2.71/probe", timeout=2.0)
