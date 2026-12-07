# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import errno
import json
import os
import shutil
import ssl
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.platform import resolve_reporter_db_path
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.diagnostics import bundle_doctor, ring
from mindie_agent.diagnostics.api import DoctorReport
from mindie_agent.install import doctor, hosts, installer, plugins_gen, shim, updater
from mindie_agent.install.cli import run_install

from .test_h1_install_win11 import _generate_self_signed_cert
from .test_install_and_updater import (
    _build_synthetic_wheel,
    _pack_wheelhouse_tar,
    _valid_channel_payload,
)

pytestmark = pytest.mark.tier0


def test_codex_dry_run_previews_native_paths_and_absolute_shim(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    codex_home = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    assert run_install(["--host", "codex", "--data-home", "./tmp-data", "--dry-run", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    codex_plan = plan["host_plans"][0]
    assert codex_plan["target_paths"] == [
        str(codex_home / "config.toml"),
        str(codex_home / "hooks.json"),
        str(codex_home / "skills" / "mindie-agent" / "SKILL.md"),
    ]
    shim_path = tmp_path.resolve() / "tmp-data" / "current" / "mindie_shim.py"
    assert plan["shim_path"] == str(shim_path)
    assert str(shim_path) in codex_plan["mcp_command"]
    assert not codex_home.exists()
    assert not shim_path.parent.parent.exists()

    status, details = hosts._check_command_health(
        sys.executable, ["current/mindie_shim.py", "mcp", "serve", "--host", "codex"], host_id="codex"
    )
    assert status == "misconfigured"
    assert "absolute" in details


def test_install_dry_run_redacts_channel_userinfo(capsys):
    identity, password, token = (uuid4().hex for _ in range(3))
    url = f"https://{identity}:{password}@mirror.example/release-channel.json?token={token}"
    assert run_install(["--host", "codex", "--channel-url", url, "--dry-run", "--json"]) == ExitCode.OK
    output = capsys.readouterr().out
    plan = json.loads(output)["plan"]
    shown = plan["effective_channel_url"]
    assert "mirror.example/release-channel.json" in shown
    assert f"fetch_release_channel:{shown}" in plan["actions"]
    assert all(value not in output for value in (identity, password, token))


@pytest.mark.tier1
def test_install_redacts_channel_display_but_fetch_receives_raw_url(tmp_path, monkeypatch, capsys):
    cert, key = _generate_self_signed_cert(tmp_path / "tls")
    token = uuid4().hex
    authorized = f"/release-channel.json?token={token}"
    requests = []
    responses = {}

    class Mirror(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if urlsplit(self.path).path == "/release-channel.json" and self.path != authorized:
                self.send_error(403)
                return
            body = responses.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.1")
    archive = tmp_path / "mindie-agent-0.2.1-wheelhouse.tar.gz"
    digest, size = _pack_wheelhouse_tar(wheelhouse, archive)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
    with HTTPServer(("127.0.0.1", 0), Mirror) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(cert, key)
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        base = f"https://127.0.0.1:{server.server_port}"
        responses[authorized] = json.dumps(_valid_channel_payload(
            wheelhouse_url=f"{base}/{archive.name}",
            wheelhouse_sha256=digest,
            wheelhouse_bytes=size,
            sha256sums_url=f"{base}/SHA256SUMS",
        )).encode()
        responses[f"/{archive.name}"] = archive.read_bytes()
        responses["/SHA256SUMS"] = f"{digest}  {archive.name}\n".encode()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            args = ["--host", "codex", "--channel-url", f"{base}{authorized}", "--ca-bundle", str(cert),
                    "--no-uv", "--skip-corpora", "--non-interactive", "--json"]
            assert run_install(args + ["--dry-run"]) == ExitCode.OK
            preview = capsys.readouterr().out
            assert requests == []
            assert run_install(args) == ExitCode.OK
            output = capsys.readouterr().out
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert requests == [authorized, "/SHA256SUMS", f"/{archive.name}"]
    receipt = json.loads(output)
    assert receipt["runtime"]["version"] == "0.2.1"
    assert receipt["host_receipts"][0]["host_id"] == "codex"
    assert receipt["host_receipts"][0]["verified"]
    plan = receipt["plan"]
    shown = plan["effective_channel_url"]
    assert shown.startswith(f"{base}/release-channel.json")
    assert f"fetch_release_channel:{shown}" in plan["actions"]
    assert token not in preview and token not in output


@pytest.mark.tier1
@pytest.mark.parametrize("surface", ["all,workflow", "kb"])
def test_codex_refresh_and_repair_preserve_registered_surface(surface, tmp_path, monkeypatch):
    data_home = tmp_path / "data"
    codex_home = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    wh_v1 = tmp_path / "wh_v1"
    _build_synthetic_wheel(wh_v1, "0.2.0")
    installed = installer.install_mindie_agent(installer.InstallOptions(
        hosts=("codex",), data_home=data_home, wheelhouse_dir=wh_v1,
        no_uv=True, airgap=True, skip_corpora=True, surface=surface,
    ))
    assert installed.outcome is OutcomeState.SUCCEEDED, installed
    config = codex_home / "config.toml"
    args = ["--surface", surface]

    wh_v2 = tmp_path / "wh_v2"
    _build_synthetic_wheel(wh_v2, "0.2.1")
    updated = updater.apply_update(
        data_home=data_home, wheelhouse_dir=wh_v2, no_uv=True, airgap=True, skip_corpora=True,
    )
    assert updated.outcome is OutcomeState.SUCCEEDED and updated.previous_slot_id == installed.update.slot_id
    assert tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["mindie_agent"]["args"][-2:] == args

    shim_file = shim.shim_path_for(data_home)
    shim_file.unlink()
    repair = updater.apply_update(data_home=data_home, repair=True)
    assert repair.outcome is OutcomeState.SUCCEEDED and repair.host_refresh is not None
    assert repair.host_refresh.ok and [r.host_id for r in repair.host_refresh.receipts] == ["codex"]
    assert repair.pointers == updated.pointers and shim.verify_shim_readonly(data_home=data_home).ok
    assert tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["mindie_agent"]["args"][-2:] == args
    driver = hosts.CodexHostInstaller()
    assert driver.verify_readonly(driver.detect()).status == "healthy"


@pytest.mark.skipif(os.name == "nt", reason="POSIX user-bin symlinks")
def test_uninstall_reports_failed_launcher_unlink(tmp_path):
    data_home = tmp_path / "data"
    user_bin = Path.home() / ".local" / "bin"
    user_bin.mkdir(parents=True)
    launcher = user_bin / "mindie"
    launcher.symlink_to(data_home / "bin" / launcher.name)
    original_mode = user_bin.stat().st_mode
    user_bin.chmod(0o555)
    try:
        preview = installer.uninstall_mindie_agent(
            installer.UninstallOptions(data_home=data_home, dry_run=True), host_installers={}
        )
        assert launcher in preview.removed_paths and not preview.cleanup_errors
        assert launcher.is_symlink()

        if os.access(user_bin, os.W_OK):
            # Linux farm workers run as root. Remove the child's permission bypass.
            if sys.platform != "linux":
                pytest.skip("A privileged test user needs Linux setpriv to exercise POSIX permissions.")
            setpriv = shutil.which("setpriv")
            if setpriv is None:
                pytest.skip("A privileged test user needs setpriv to exercise POSIX permissions.")
            result = run_owned(ProcessSpec(
                argv=(setpriv, "--bounding-set=-dac_override", sys.executable, "-B", "-m", "mindie_agent",
                      "uninstall", "--data-home", str(data_home), "--json"),
                deadline=Deadline.from_timeout(10),
            ))
            assert result.exit_code == ExitCode.RUNTIME_ERROR, (result.stdout, result.stderr)
            receipt = json.loads(result.stdout)
        else:
            receipt = installer.uninstall_mindie_agent(
                installer.UninstallOptions(data_home=data_home), host_installers={}
            ).to_dict()
    finally:
        user_bin.chmod(original_mode)

    assert receipt["error_code"] == "UNINSTALL_CLEANUP_INCOMPLETE"
    assert receipt["outcome"] == OutcomeState.FAILED
    assert str(launcher) not in receipt["removed_paths"] and launcher.is_symlink()
    assert receipt["cleanup_errors"] == [f"{launcher}: {os.strerror(errno.EACCES)}"]

    retry = installer.uninstall_mindie_agent(installer.UninstallOptions(data_home=data_home), host_installers={})
    assert retry.outcome is OutcomeState.SUCCEEDED
    assert launcher in retry.removed_paths and not launcher.is_symlink()


def test_kimi_share_dir_override(tmp_path, monkeypatch):
    monkeypatch.delenv("KIMI_CODE_HOME", raising=False)
    monkeypatch.delenv("KIMI_HOME", raising=False)
    share = tmp_path / "kimi-share"
    monkeypatch.setenv("KIMI_SHARE_DIR", str(share))
    driver = hosts.KimiHostInstaller()
    assert driver.detect().config_dir == share


@pytest.mark.parametrize("corrupt_outbox", [False, True])
def test_doctor_exposes_diagnostics_status_and_remediation(corrupt_outbox, tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    diag = tmp_path / "diagnostics"
    data = tmp_path / "data"
    monkeypatch.setenv("PATH", str(tmp_path))
    if corrupt_outbox:
        write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="test", config_home=cfg)
        incident = ring.record_failure(
            "install", "activate", RuntimeError("fixture failure"), diagnostics_root=diag, config_home=cfg,
        )
        outbox = resolve_reporter_db_path(diag)
        outbox.parent.mkdir(parents=True, exist_ok=True)
        outbox.write_bytes(b"invalid SQLite database")

    try:
        report: DoctorReport = bundle_doctor.run_diag_status(config_home=cfg, data_home=data, diagnostics_root=diag)
        item = doctor._check_diagnostics_status(config_home=cfg, data_home=data, diagnostics_root=diag)
        if corrupt_outbox:
            assert report.overall_status == "degraded"
            failure, = report.recent_failures
            assert (failure.incident_id, failure.operation) == (incident, "activate")
            assert list((diag / "logs").rglob("reportable-*.jsonl"))
            assert item.status == "warn" and item.details == "status=degraded, recent_failures=1"
            assert "Outbox database" in item.remediation and "inspect before removing" in item.remediation
            assert outbox.read_bytes() == b"invalid SQLite database"
        else:
            assert report.overall_status == "healthy" and report.recent_failures == ()
            assert item.status == "ok" and item.details == "status=healthy, recent_failures=0"
            assert item.remediation is None and not diag.exists()
    finally:
        ring.close_all_recorders()


@pytest.mark.parametrize(
    ("host_id", "manifest"),
    [
        ("cc", ".claude-plugin/plugin.json"),
        ("codex", "plugins/mindie-agent/.codex-plugin/plugin.json"),
        ("wb", "plugins/mindie-agent/plugin.json"),
    ],
)
def test_skill_manifest_paths_are_relative_components(host_id, manifest):
    bundle = plugins_gen.compile_host_plugin(host_id)
    paths = json.loads(bundle[manifest])["skills"]
    assert paths == ["./skills/mindie-agent", "./skills/mindie-optimize", "./skills/mindie-workflows"]

@pytest.mark.tier0
def test_packaged_host_selector_is_shared_and_rejects_unknown_before_install(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data"
    opts = ["--dry-run", "--json", "--data-home", str(data)]
    assert run_install([*opts, "--host", "ALL", "--host", "omp,cc"]) == ExitCode.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["selected_hosts"] == list(installer.ALL_HOST_IDS)
    assert run_install([*opts, "--host", "all,invalid"]) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "UNKNOWN_HOST"
    assert not data.exists()
