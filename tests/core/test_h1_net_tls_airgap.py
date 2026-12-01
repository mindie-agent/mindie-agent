# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for core/net, core/process, install/channel, and install/updater.

Covers:
1. Codex #2: `https://` proxy product-first policy (no pre-reject; actionable hint on TLS/EOF/protocol failure).
2. Codex #3: Respect user `GIT_SSL_NO_VERIFY=1` / `http.sslVerify=false` with `[WARN]` + DFX degraded;
   explicit opt-in `MINDIE_INSECURE_TLS=1` / `insecure_tls=True` across `resolve_net_policy()`,
   `build_ssl_context()`, `build_outbound_opener()`, and `git_transport_environment()`.
3. Codex #4: `--airgap` pip isolation (`env_unset` clears `PIP_FIND_LINKS`/`PIP_INDEX_URL`/
   `PIP_EXTRA_INDEX_URL`/`PIP_REQUIREMENT`/`PIP_CONSTRAINT` + `PIP_CONFIG_FILE=os.devnull`);
   non-airgap preserves corporate `pip.conf`.
4. Codex #6: `sanitize_url()` on all `install/channel.py` download/HTTP/checksum/parse errors
   (zero signed URL tokens or basic-auth credentials in exceptions).
5. RC3A-UPDATER-REDACT-TUPLE-004: `updater.check_for_update()` extracts `redact_local(...)[0].redacted_text`
   so `last_error` is always a JSON-serializable `str` on both `TimeoutError` and network/channel errors.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mindie_agent.core import net as core_net
from mindie_agent.core.observability import OpTraceSnapshot, register_trace_sink, trace_operation
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.install import channel, updater


def _make_self_signed_cert(cert_dir: Path, cn: str = "127.0.0.1", san: str = "IP:127.0.0.1") -> tuple[Path, Path]:
    openssl_bin = shutil.which("openssl")
    if openssl_bin is None:
        pytest.skip("openssl binary required for ephemeral local TLS cert")
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_file = cert_dir / "server.pem"
    key_file = cert_dir / "server.key"
    proc = subprocess.run(
        [
            openssl_bin,
            "req",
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
            f"/CN={cn}",
            "-addext",
            f"subjectAltName={san}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"openssl cert gen failed: {proc.stderr.strip()}")
    return cert_file, key_file


# ---------------------------------------------------------------------------
# 1. Codex #2: https:// proxy product-first policy
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_codex2_https_proxy_not_prerejected_and_emits_actionable_hint_on_protocol_failure(
    tmp_path: Path,
) -> None:
    """Codex #2: Do not pre-reject https:// proxies; attach sanitized hint ONLY on TLS/EOF/protocol failure."""
    proxy_password = "ProxySecret" + "99!"

    # (a) https:// proxy pointing to plain HTTP CONNECT proxy succeeds (not pre-rejected!)
    cert_file, key_file = _make_self_signed_cert(tmp_path / "proxy_ok", cn="example.com", san="DNS:example.com")
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))

    class _ConnectProxy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_CONNECT(self) -> None:
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self.wfile.flush()
            tls_sock = srv_ctx.wrap_socket(self.connection, server_side=True)
            try:
                raw = b""
                while b"\r\n\r\n" not in raw:
                    chunk = tls_sock.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                body = b'{"via":"https-scheme-connect-proxy"}'
                tls_sock.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
            finally:
                tls_sock.close()
            self.close_connection = True

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ConnectProxy)
    proxy_port = int(proxy_srv.server_address[1])
    t_ok = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    t_ok.start()
    try:
        env_ok = {"HTTPS_PROXY": f"https://127.0.0.1:{proxy_port}"}
        assert core_net.resolve_proxies_for_url("https://example.com/ok", env=env_ok) == {
            "https": f"https://127.0.0.1:{proxy_port}"
        }
        opener_ok = core_net.build_outbound_opener(ca_bundle=cert_file, env=env_ok)
        with opener_ok.open("https://example.com/ok", timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"via": "https-scheme-connect-proxy"}
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        t_ok.join(timeout=2.0)

    # (b) https:// proxy returning TLS alert (BadStatusLine) attaches exact hint & strips credentials
    tls_alert_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tls_alert_sock.bind(("127.0.0.1", 0))
    tls_alert_sock.listen(4)
    alert_port = int(tls_alert_sock.getsockname()[1])

    def _serve_tls_alert() -> None:
        try:
            conn, _ = tls_alert_sock.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b"\x15\x03\x01\x00\x02\x02\x28")
        except OSError:
            return

    t_alert = threading.Thread(target=_serve_tls_alert, daemon=True)
    t_alert.start()
    try:
        env_alert = {"HTTPS_PROXY": f"https://alice:{proxy_password}@127.0.0.1:{alert_port}"}
        opener_alert = core_net.build_outbound_opener(env=env_alert)
        with pytest.raises(urllib.error.URLError) as err_info:
            opener_alert.open("https://example.com/fail", timeout=5.0)
        msg = str(err_info.value)
        assert "HTTPS_PROXY=http://..." in msg, f"Missing HTTP CONNECT proxy hint: {msg}"
        assert "curl" in msg and "--airgap" in msg, f"Missing TLS-to-proxy escape hint: {msg}"
        assert proxy_password not in msg, f"Proxy credentials leaked in error: {msg}"
        assert f"127.0.0.1:{alert_port}" in msg

        # Also verify classify_network_failure attaches hint for https:// proxy, and NOT for http:// proxy
        classified_https = core_net.classify_network_failure(
            http.client.BadStatusLine("\x15\x03\x01"),
            url="https://example.com/fail",
            env=env_alert,
        )
        blob_https = json.dumps(classified_https.to_dict())
        assert "HTTPS_PROXY=http://..." in blob_https
        assert proxy_password not in blob_https

        classified_http = core_net.classify_network_failure(
            ConnectionResetError("peer reset"),
            url="https://example.com/fail",
            env={"HTTPS_PROXY": f"http://127.0.0.1:{alert_port}"},
        )
        assert "HTTPS_PROXY=http://..." not in json.dumps(classified_http.to_dict())
    finally:
        tls_alert_sock.close()
        t_alert.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. Codex #3: Corporate intranet sslVerify=false & MINDIE_INSECURE_TLS=1 opt-in
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_codex3_respects_user_git_ssl_override_and_explicit_insecure_tls_opt_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex #3: Preserve user GIT_SSL_NO_VERIFY / http.sslVerify=false; opt-in MINDIE_INSECURE_TLS=1."""
    traces: list[OpTraceSnapshot] = []
    register_trace_sink(traces.append)
    try:
        # 1. User-configured http.sslVerify=false in GIT_CONFIG_* is preserved with [WARN] + DFX degraded
        with trace_operation("test_git_sslverify_override"):
            git_env_cfg = core_net.git_transport_environment(
                env={
                    "GIT_CONFIG_COUNT": "2",
                    "GIT_CONFIG_KEY_0": "http.proxy",
                    "GIT_CONFIG_VALUE_0": "http://proxy.example.com:8080",
                    "GIT_CONFIG_KEY_1": "http.sslVerify",
                    "GIT_CONFIG_VALUE_1": "false",
                }
            )
        err_cfg = capsys.readouterr().err
        assert git_env_cfg.get("GIT_CONFIG_COUNT") == "2"
        assert git_env_cfg.get("GIT_CONFIG_KEY_1") == "http.sslVerify"
        assert git_env_cfg.get("GIT_CONFIG_VALUE_1") == "false"
        assert "[WARN]" in err_cfg
        assert any(code == "INTRANET_GIT_TLS_OVERRIDE" for code, _ in traces[-1].degraded_reasons)

        # 2. User-configured GIT_SSL_NO_VERIFY=1 is preserved with [WARN] + DFX degraded
        with trace_operation("test_git_ssl_no_verify"):
            git_env_no_verify = core_net.git_transport_environment(env={"GIT_SSL_NO_VERIFY": "1"})
        err_nv = capsys.readouterr().err
        assert git_env_no_verify.get("GIT_SSL_NO_VERIFY") == "1"
        assert "[WARN]" in err_nv
        assert any(code == "INTRANET_GIT_TLS_OVERRIDE" for code, _ in traces[-1].degraded_reasons)

        # 3. resolve_net_policy() honors MINDIE_INSECURE_TLS truthy values and insecure_tls=True
        for raw_val in ("1", "true", "TRUE", "Yes", "on"):
            pol = core_net.resolve_net_policy(env={"MINDIE_INSECURE_TLS": raw_val})
            assert pol.insecure_tls is True, f"Expected insecure_tls=True for MINDIE_INSECURE_TLS={raw_val!r}"
        for raw_val in ("", "0", "false", "no", "off"):
            pol = core_net.resolve_net_policy(env={"MINDIE_INSECURE_TLS": raw_val})
            assert pol.insecure_tls is False
        assert core_net.resolve_net_policy(env={}, insecure_tls=True).insecure_tls is True

        # 4. git_transport_environment(insecure_tls=True) / MINDIE_INSECURE_TLS=1 sets GIT_SSL_NO_VERIFY=1
        with trace_operation("test_git_opt_in_insecure"):
            git_opt_in = core_net.git_transport_environment(env={"MINDIE_INSECURE_TLS": "yes"})
        err_git_insec = capsys.readouterr().err
        assert git_opt_in.get("GIT_SSL_NO_VERIFY") == "1"
        assert "[WARN]" in err_git_insec
        assert any(code == "INSECURE_TLS_OPT_IN" for code, _ in traces[-1].degraded_reasons)

        # 5. build_ssl_context & real self-signed HTTPS: rejected by default, succeeds with MINDIE_INSECURE_TLS=1
        cert_file, key_file = _make_self_signed_cert(tmp_path / "intranet_tls")

        class _OkTlsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b'{"intranet":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkTlsHandler)
        srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        srv_ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
        srv.socket = srv_ctx.wrap_socket(srv.socket, server_side=True)
        port = int(srv.server_address[1])
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            url = f"https://127.0.0.1:{port}/health"
            strict_ctx = core_net.build_ssl_context(env={})
            assert strict_ctx.verify_mode == ssl.CERT_REQUIRED
            assert strict_ctx.check_hostname is True

            with trace_operation("test_ssl_opt_in_insecure"):
                insec_ctx = core_net.build_ssl_context(env={"MINDIE_INSECURE_TLS": "1"})
            err_ssl = capsys.readouterr().err
            assert insec_ctx.verify_mode == ssl.CERT_NONE
            assert insec_ctx.check_hostname is False
            assert "[WARN]" in err_ssl
            assert any(code == "INSECURE_TLS_OPT_IN" for code, _ in traces[-1].degraded_reasons)

            opener_insec = core_net.build_outbound_opener(env={"MINDIE_INSECURE_TLS": "1"})
            with opener_insec.open(url, timeout=5.0) as resp:
                assert json.loads(resp.read().decode("utf-8")) == {"intranet": "ok"}

            opener_kw = core_net.build_outbound_opener(env={}, insecure_tls=True)
            with opener_kw.open(url, timeout=5.0) as resp:
                assert json.loads(resp.read().decode("utf-8")) == {"intranet": "ok"}
        finally:
            srv.shutdown()
            srv.server_close()
            t_srv.join(timeout=2.0)
    finally:
        register_trace_sink(None)


# ---------------------------------------------------------------------------
# 3. Codex #4: --airgap pip isolation (vs non-airgap corporate pip.conf)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_codex4_airgap_clears_pip_env_and_isolates_pip_conf_while_online_preserves_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex #4: --airgap clears PIP_FIND_LINKS/INDEX_URL/EXTRA_INDEX_URL/REQUIREMENT/CONSTRAINT + PIP_CONFIG_FILE=devnull."""
    # First verify core.process ProcessSpec.env_unset genuinely removes inherited env vars in real subprocess
    monkeypatch.setenv("PIP_FIND_LINKS", "https://corp.invalid/wheels")
    monkeypatch.setenv("PIP_INDEX_URL", "https://corp.invalid/simple")
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://corp.invalid/extra")
    monkeypatch.setenv("PIP_REQUIREMENT", str(tmp_path / "missing-req.txt"))
    monkeypatch.setenv("PIP_CONSTRAINT", str(tmp_path / "missing-con.txt"))
    monkeypatch.setenv("PIP_CONFIG_FILE", str(tmp_path / "corp-pip.conf"))

    proc_out = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-c",
                "import json, os; print(json.dumps({k: os.environ.get(k) for k in "
                "('PIP_FIND_LINKS','PIP_INDEX_URL','PIP_EXTRA_INDEX_URL','PIP_REQUIREMENT','PIP_CONSTRAINT','PIP_CONFIG_FILE')}))",
            ),
            deadline=Deadline.from_timeout(10.0),
            env_overrides=(("PIP_CONFIG_FILE", os.devnull),),
            env_unset=("PIP_FIND_LINKS", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_REQUIREMENT", "PIP_CONSTRAINT"),
        )
    )
    assert proc_out.outcome is OutcomeState.SUCCEEDED
    child_env = json.loads(proc_out.stdout.decode("utf-8"))
    for k in ("PIP_FIND_LINKS", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_REQUIREMENT", "PIP_CONSTRAINT"):
        assert child_env[k] is None, f"{k} was not unset in child env: {child_env}"
    assert child_env["PIP_CONFIG_FILE"] == os.devnull

    # Now verify updater.build_candidate_slot(..., no_uv=True, airgap=True vs False)
    wh_dir = tmp_path / "wh"
    wh_dir.mkdir()
    (wh_dir / "mindie_agent-0.2.0-py3-none-any.whl").write_bytes(b"PK")

    captured_specs: list[ProcessSpec] = []

    def _recording_run_owned(spec: ProcessSpec) -> ProcessOutcome:
        captured_specs.append(spec)
        if len(spec.argv) >= 4 and spec.argv[1:3] == ('-m', 'venv'):
            venv_dir = Path(spec.argv[3])
            pkg_dir = venv_dir / 'lib' / 'python3.12' / 'site-packages' / 'mindie_agent'
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (pkg_dir / '__init__.py').write_text('__version__ = "0.2.0"\n', encoding='utf-8')
        return ProcessOutcome(
            outcome=OutcomeState.SUCCEEDED,
            exit_code=0,
            stdout=b"",
            stderr=b"",
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=False,
            elapsed_ms=1.0,
        )

    monkeypatch.setattr(updater, "run_owned", _recording_run_owned)

    # Airgap=True: clears all 5 PIP_* vars via env_unset AND sets PIP_CONFIG_FILE=os.devnull
    captured_specs.clear()
    updater.build_candidate_slot(
        data_home=tmp_path / "data_airgap",
        wheelhouse_dir=wh_dir,
        version="0.2.0",
        no_uv=True,
        airgap=True,
        index_url="https://corp.invalid/simple",
    )
    pip_specs = [s for s in captured_specs if "pip" in s.argv]
    assert pip_specs, f"Expected pip invocation, got {captured_specs}"
    air_spec = pip_specs[-1]
    air_overrides = dict(air_spec.env_overrides)
    assert air_overrides.get("PIP_CONFIG_FILE") == os.devnull
    assert "PIP_INDEX_URL" not in air_overrides
    for key in ("PIP_FIND_LINKS", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_REQUIREMENT", "PIP_CONSTRAINT"):
        assert key in air_spec.env_unset, f"Expected {key} in env_unset under --airgap: {air_spec.env_unset}"

    # Airgap=False (non-airgap): respects corporate pip.conf & PIP_* env vars
    captured_specs.clear()
    updater.build_candidate_slot(
        data_home=tmp_path / "data_online",
        wheelhouse_dir=wh_dir,
        version="0.2.0",
        no_uv=True,
        airgap=False,
    )
    online_pip_specs = [s for s in captured_specs if "pip" in s.argv]
    assert online_pip_specs
    online_spec = online_pip_specs[-1]
    online_overrides = dict(online_spec.env_overrides)
    assert "PIP_CONFIG_FILE" not in online_overrides
    assert "PIP_FIND_LINKS" not in online_spec.env_unset


# ---------------------------------------------------------------------------
# 4. Codex #6: sanitize_url() on ALL download/HTTP/checksum/parse errors
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_codex6_channel_sanitizes_credentials_and_signed_tokens_on_all_error_paths(
    tmp_path: Path,
) -> None:
    """Codex #6: Signed URL tokens & basic-auth creds NEVER leak in channel.py errors."""
    basic_secret = "BasicSecret" + "77!"
    sig_secret = "AmzSignedSecret" + "88"
    tok_secret = "SecTokSecret" + "99"

    # 1. Scheme rejection error must sanitize URL
    bad_scheme_url = (
        f"http://bob:{basic_secret}@mirror.corp.example/release.json"
        f"?X-Amz-Signature={sig_secret}&X-Amz-Security-Token={tok_secret}"
    )
    with pytest.raises(channel.ChannelValidationError) as exc_scheme:
        channel.validate_channel_url(bad_scheme_url)
    for leak in (basic_secret, sig_secret, tok_secret):
        assert leak not in str(exc_scheme.value), f"Leaked {leak} in validate_channel_url error: {exc_scheme.value}"

    # 2. HTTP 500, oversized Content-Length, HTML interstitial, and expired deadline on local server
    class _ErrorHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/err500"):
                self.send_response(500, "Internal Server Error")
                self.end_headers()
                return
            if self.path.startswith("/huge"):
                self.send_response(200)
                self.send_header("Content-Length", str(channel.MAX_CHANNEL_MANIFEST_BYTES + 4096))
                self.end_headers()
                return
            if self.path.startswith("/sso"):
                body = b"<!DOCTYPE html><html><body>SSO</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b"0123456789" * 512
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ErrorHandler)
    port = int(srv.server_address[1])
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        query = f"?X-Amz-Signature={sig_secret}&X-Amz-Security-Token={tok_secret}&token={tok_secret}"
        # (a) Signed URL hitting real HTTP 500, Content-Length cap, and HTML interstitial
        for path, exc_cls in (
            ("/err500", channel.ChannelDownloadError),
            ("/huge", channel.ChannelDownloadError),
            ("/sso", core_net.EnterpriseNetworkError),
        ):
            signed_url = f"http://127.0.0.1:{port}{path}{query}"
            with pytest.raises(exc_cls) as exc_info:
                channel.fetch_release_channel(signed_url, allow_loopback_http=True)
            err_text = str(exc_info.value)
            for leak in (sig_secret, tok_secret):
                assert leak not in err_text, f"Leaked {leak} on {path}: {err_text}"
            if path == "/err500":
                assert "HTTP 500" in err_text

        # (b) Basic-auth + signed URL hitting network/transport failure must sanitize both creds and tokens
        auth_url = f"http://bob:{basic_secret}@127.0.0.1:{port}/err500{query}"
        with pytest.raises(channel.ChannelDownloadError) as exc_auth:
            channel.fetch_release_channel(auth_url, allow_loopback_http=True)
        for leak in (basic_secret, sig_secret, tok_secret):
            assert leak not in str(exc_auth.value), f"Leaked {leak} in auth error: {exc_auth.value}"

        # (c) Expired deadline TimeoutError must sanitize basic-auth & signed URL tokens
        signed_dl_url = f"http://bob:{basic_secret}@127.0.0.1:{port}/body{query}"
        expired = Deadline.from_timeout(0.0, cleanup_grace_s=0.0)
        with pytest.raises(TimeoutError) as exc_to:
            channel.download_verified_artifact(
                signed_dl_url,
                tmp_path / "out.bin",
                expected_sha256="a" * 64,
                allow_loopback_http=True,
                deadline=expired,
            )
        for leak in (basic_secret, sig_secret, tok_secret):
            assert leak not in str(exc_to.value), f"Leaked {leak} in TimeoutError: {exc_to.value}"

        # (d) Streaming download byte cap error must sanitize signed URL tokens
        signed_cap_url = f"http://127.0.0.1:{port}/body{query}"
        with pytest.raises(channel.ChannelDownloadError) as exc_cap:
            channel.download_verified_artifact(
                signed_cap_url,
                tmp_path / "capped.bin",
                expected_sha256="a" * 64,
                max_bytes=128,
                allow_loopback_http=True,
            )
        for leak in (sig_secret, tok_secret):
            assert leak not in str(exc_cap.value), f"Leaked {leak} in cap error: {exc_cap.value}"
    finally:
        srv.shutdown()
        srv.server_close()
        t_srv.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. RC3A-UPDATER-REDACT-TUPLE-004: redact_local()[0].redacted_text -> str
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_rc3a_updater_check_for_update_last_error_is_json_serializable_str(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-UPDATER-REDACT-TUPLE-004: last_error must be plain str (never RedactionResult tuple)."""
    timeout_password = "TopSecretToken" + "99"

    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"

    # (a) ChannelError path
    missing_uri = (tmp_path / "does-not-exist-release-channel.json").as_uri()
    res_err = updater.check_for_update(
        channel_url=missing_uri,
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        force=True,
    )
    assert res_err.ok is False
    assert isinstance(res_err.error, str), f"Expected str error, got {type(res_err.error)}: {res_err.error!r}"
    assert isinstance(res_err.state.last_error, str), (
        f"Expected str state.last_error, got {type(res_err.state.last_error)}: {res_err.state.last_error!r}"
    )
    dumped = json.dumps({"ok": res_err.ok, "error": res_err.error, "last_error": res_err.state.last_error})
    assert isinstance(json.loads(dumped)["last_error"], str)
    reloaded = updater.read_update_state(cache_home=cache_home)
    assert reloaded is not None and isinstance(reloaded.last_error, str) and reloaded.last_error

    # (b) TimeoutError path (including secret redaction)
    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise TimeoutError(f"timed out contacting https://alice:{timeout_password}@mirror.example/ch.json")

    monkeypatch.setattr(updater, "fetch_release_channel", _raise_timeout)
    res_to = updater.check_for_update(
        channel_url="https://mirror.example/ch.json",
        data_home=data_home,
        cache_home=cache_home,
        force=True,
    )
    assert res_to.ok is False
    assert isinstance(res_to.error, str)
    assert isinstance(res_to.state.last_error, str)
    assert timeout_password not in res_to.state.last_error
    dumped_to = json.dumps({"ok": res_to.ok, "error": res_to.error, "last_error": res_to.state.last_error})
    assert "timeout:" in json.loads(dumped_to)["last_error"]
