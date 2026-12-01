# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED business-guarding tests for enterprise network, airgap, locks, and corpora."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.locks import FileLock
from mindie_agent.core.net import EnterpriseNetworkError
from mindie_agent.core.outcome import (
    Deadline,
    ExitCode,
    LockContentionError,
    OutcomeState,
    PreconditionError,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import channel, installer, updater
from mindie_agent.install import cli as install_cli
from mindie_agent.knowledge.snapshot import load_compact_feed_manifest

from scripts import install as standalone_install

from .test_install_and_updater import _build_synthetic_wheel, _valid_channel_payload

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_corpora_tarball(dest: Path) -> tuple[Path, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
        manifest = json.dumps({"schema": "mindie-corpus/3", "corpus_version": "0.2.0"}).encode("utf-8")
        ti = tarfile.TarInfo("corpora/corpus-manifest.json")
        ti.size = len(manifest)
        tf.addfile(ti, io.BytesIO(manifest))
        unit = b"---\nunit_id: unit-test-1\nrevision: 1\ntier: L1\n---\n# Test Unit\n"
        ti2 = tarfile.TarInfo("corpora/nodes/vllm-ascend/unit-test-1.md")
        ti2.size = len(unit)
        tf.addfile(ti2, io.BytesIO(unit))
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, sha


@pytest.mark.tier0
def test_strict_parse_sha256sums_rejects_duplicates_and_html_interstitial() -> None:
    """ENT-T1-03 / REQ-019: parse_sha256sums rejects duplicate filenames and HTML interstitials."""
    dup = f"{'a' * 64}  mindie-agent.tar.gz\n{'b' * 64}  mindie-agent.tar.gz\n"
    with pytest.raises(channel.ChannelValidationError) as exc_dup:
        channel.parse_sha256sums(dup)
    assert exc_dup.value.error_code == "CHANNEL_INVALID"
    assert str(exc_dup.value) == "Duplicate filename in SHA256SUMS line 2: 'mindie-agent.tar.gz'"

    html = "<!DOCTYPE html><html><body>SSO Login Required</body></html>"
    with pytest.raises(EnterpriseNetworkError) as exc_html:
        channel.parse_sha256sums(html)
    assert exc_html.value.error_code == "GITCODE_RELEASE_BLOCKED"


@pytest.mark.tier0
@pytest.mark.parametrize("lock_name", ("update.lock", "pointers.lock"))
def test_standalone_lock_interoperates_with_core_file_lock(tmp_path: Path, lock_name: str) -> None:
    lock_path = tmp_path / lock_name
    with FileLock(lock_path, deadline=Deadline.from_timeout(5.0)):
        with pytest.raises(standalone_install._InstallCliError) as contention:
            standalone_install._acquire_standalone_lock(lock_path)
        assert contention.value.error_code == "LOCK_DEFERRED"
        assert contention.value.exit_code == ExitCode.LOCK_DEFERRED

    lock_fd = standalone_install._acquire_standalone_lock(lock_path)
    try:
        with pytest.raises(LockContentionError), FileLock(lock_path, deadline=Deadline.from_timeout(0.0)):
            pytest.fail(f"Core FileLock acquired {lock_path} while the standalone lock was held")
    finally:
        standalone_install._release_standalone_lock(lock_fd)
    with FileLock(lock_path, deadline=Deadline.from_timeout(5.0)):
        assert lock_path.is_file()


@pytest.mark.tier0
def test_standalone_rejects_checksum_for_wrong_wheelhouse_filename(tmp_path: Path) -> None:
    archive = tmp_path / "mindie-agent-0.2.1-wheelhouse.tar.gz"
    sums = tmp_path / "SHA256SUMS"
    digest = hashlib.sha256(b"fixture wheelhouse").hexdigest()
    sums.write_text(f"{digest}  other-wheelhouse.tar.gz\n", encoding="utf-8", newline="\n")
    manifest = tmp_path / "release-channel.json"
    manifest.write_text(json.dumps(_valid_channel_payload(
        wheelhouse_url=archive.as_uri(), wheelhouse_sha256=digest,
        sha256sums_url=sums.as_uri(),
    )), encoding="utf-8", newline="\n")
    data = tmp_path / "data"
    proc = run_owned(ProcessSpec(
        (
            sys.executable, str(REPO_ROOT / "scripts" / "install.py"),
            "--channel-url", manifest.as_uri(), "--allow-file-url", "--skip-corpora",
            "--data-home", str(data), "--json",
        ),
        Deadline.from_timeout(10),
        env_overrides=(("MINDIE_INSTALL_STANDALONE", "1"),),
    ))
    assert proc.exit_code == ExitCode.RUNTIME_ERROR, (proc.stdout, proc.stderr)
    result = json.loads(proc.stdout)
    assert result["error_code"] == "CHECKSUM_MISMATCH"
    assert "Wheelhouse filename/digest mismatch" in result["message"]
    assert not (data / "runtime" / "pointers.json").exists()


@pytest.mark.tier1
def test_scripts_install_py_update_lock_contention_exits_11(tmp_path: Path) -> None:
    """REQ-019: scripts/install.py returns exit 11 when update.lock is already held."""
    data_home = tmp_path / "data"
    lock_path = data_home / "runtime" / "update.lock"
    wh_dir = tmp_path / "wh"
    wh_dir.mkdir()
    (wh_dir / "mindie_agent-0.2.0-py3-none-any.whl").write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    with FileLock(lock_path, deadline=Deadline.from_timeout(5.0)):
        proc = run_owned(ProcessSpec(
            argv=(
                sys.executable,
                str(REPO_ROOT / "scripts" / "install.py"),
                "--wheelhouse",
                str(wh_dir),
                "--host",
                "codex",
                "--skip-corpora",
                "--json",
            ),
            env_overrides=(
                ("MINDIE_INSTALL_STANDALONE", "1"),
                ("MINDIE_DATA_HOME", str(data_home)),
                ("MINDIE_CONFIG_HOME", str(tmp_path / "cfg")),
            ),
            deadline=Deadline.from_timeout(10.0),
        ))
        assert proc.exit_code == ExitCode.LOCK_DEFERRED, (proc.stdout, proc.stderr)
        assert json.loads(proc.stdout)["error_code"] == "LOCK_DEFERRED"


@pytest.mark.tier1
def test_channel_and_cli_enterprise_flags_airgap_and_html_interstitial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enterprise flags accepted on CLI; airgap refuses outbound; HTML interstitial classified cleanly."""
    # 1. CLI parsers accept all enterprise flags
    inst_p = install_cli._build_install_parser()
    ns_i = inst_p.parse_args(
        [
            "--airgap",
            "--bundle-dir",
            str(tmp_path),
            "--wheelhouse",
            str(tmp_path),
            "--corpora",
            str(tmp_path / "c.tar.gz"),
            "--ca-bundle",
            str(tmp_path / "ca.pem"),
            "--index-url",
            "https://pypi.example.org/simple",
            "--no-uv",
            "--skip-corpora",
        ]
    )
    assert ns_i.airgap is True
    assert ns_i.no_uv is True
    assert ns_i.skip_corpora is True
    assert ns_i.ca_bundle == tmp_path / "ca.pem"

    upd_p = install_cli._build_update_parser()
    ns_u = upd_p.parse_args(
        [
            "apply",
            "--airgap",
            "--bundle-dir",
            str(tmp_path),
            "--corpora",
            str(tmp_path / "c.tar.gz"),
            "--ca-bundle",
            str(tmp_path / "ca.pem"),
            "--index-url",
            "https://pypi.example.org/simple",
            "--no-uv",
            "--skip-corpora",
        ]
    )
    assert ns_u.airgap is True and ns_u.no_uv is True

    # 2. Airgap refuses outbound fetch with INCOMPLETE_AIRGAP_BUNDLE
    with pytest.raises(EnterpriseNetworkError) as exc_info:
        channel.fetch_release_channel("https://example.invalid/release-channel.json", airgap=True)
    assert exc_info.value.error_code == "INCOMPLETE_AIRGAP_BUNDLE"
    assert exc_info.value.exit_code == ExitCode.PRECONDITION_DENIED

    # 3. Local HTTP server returning HTML interstitial on file/loopback classified as GITCODE_RELEASE_BLOCKED
    class _HtmlHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b"<!DOCTYPE html><html><title>Corporate SSO</title></html>"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _HtmlHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
        url = f"http://127.0.0.1:{srv.server_port}/release-channel.json"
        with pytest.raises(EnterpriseNetworkError) as exc_html:
            channel.fetch_release_channel(
                url, allow_loopback_http=True, deadline=Deadline.from_timeout(5.0)
            )
        assert exc_html.value.error_code == "GITCODE_RELEASE_BLOCKED"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture for the uv process boundary")
def test_uv_download_failure_does_not_fall_back_to_pip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_home = tmp_path / "data"
    wh_dir = tmp_path / "wh"
    _build_synthetic_wheel(wh_dir, "0.2.0")
    uv = tmp_path / "uv"
    uv.write_text(
        r"""#!/bin/sh
printf '%s\n' "$UV_NATIVE_TLS" "$UV_SYSTEM_CERTS" "$UV_PYTHON_DOWNLOADS" "$UV_OFFLINE" "$@" >> "$UV_TEST_LOG"
printf '%s\n' 'Failed to download python-build-standalone' >&2
exit 2
""",
        encoding="utf-8",
        newline="\n",
    )
    uv.chmod(0o755)
    log = tmp_path / "uv-invocation"
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("UV_TEST_LOG", str(log))

    with pytest.raises(PreconditionError) as exc:
        updater.build_candidate_slot(data_home=data_home, wheelhouse_dir=wh_dir, version="0.2.0")
    assert exc.value.error_code == "UV_DOWNLOAD_BLOCKED"
    assert "Failed to download python-build-standalone" in str(exc.value)
    values = log.read_text(encoding="utf-8").splitlines()
    assert len(values) == 9, values
    assert values[:7] == ["true", "true", "never", "1", "venv", "--no-python-downloads", "--python"]
    assert Path(values[7]).is_absolute() and Path(values[7]).is_file()
    slots_dir = data_home / "runtime" / "runtimes"
    venv_dir = Path(values[8])
    assert venv_dir.name == ".venv" and venv_dir.parent.parent == slots_dir
    assert list(slots_dir.iterdir()) == []


@pytest.mark.tier1
def test_rollback_removes_retired_slots(tmp_path: Path) -> None:
    data_home = tmp_path / "data"
    # Verify rollback_pointers invokes gc_retired_slots (PERF-026)
    rt = data_home / "runtime"
    runtimes = rt / "runtimes"
    for s in ("slot-a", "slot-b", "slot-retired"):
        py = updater.slot_python_path(runtimes / s)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"fixture interpreter")
        py.chmod(0o755)
    (rt / "pointers.json").write_text(
        json.dumps(
            {
                "schema": "mindie-runtime-pointers/1",
                "current": "slot-b",
                "previous": "slot-a",
                "channel_revision": 2,
                "updated_at": "2026-11-29T00:00:00Z",
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rb = updater.rollback_pointers(data_home=data_home)
    assert rb.outcome is OutcomeState.SUCCEEDED
    assert not (runtimes / "slot-retired").exists(), "PERF-026: rollback_pointers must run gc_retired_slots()"


@pytest.mark.tier1
def test_installer_channel_url_persistence_corrupt_config_fail_loud_and_corpora_ingest(
    tmp_path: Path,
) -> None:
    """Explicit --channel-url persisted to config.json, corrupt config fails loud, offline corpora ingested (REQ-021)."""
    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir()
    (cfg_home / "config.json").write_text("{corrupt json", encoding="utf-8", newline="\n")
    with pytest.raises(channel.ChannelError) as exc_cfg:
        installer.read_configured_channel_url(config_home=cfg_home)
    assert exc_cfg.value.error_code == "CHANNEL_CONFIG_INVALID"

    # Offline corpora ingestion into $MINDIE_DATA_HOME/kb/feeds/
    data_home = tmp_path / "data"
    corpora_tgz, sha = _make_corpora_tarball(tmp_path / "bundle" / "mindie-corpora-0.2.0.tar.gz")
    ingested = updater.ingest_corpora_archive(corpora_tgz, data_home=data_home, expected_sha256=sha)
    assert ingested.is_dir()
    compact_manifest = load_compact_feed_manifest(ingested)
    assert (ingested / "compact-paths.json").is_file()
    files_map, _ = compact_manifest
    assert "nodes/vllm-ascend/unit-test-1.md" in files_map, f"Corpora unit missing under {ingested}"
    assert (ingested / files_map["nodes/vllm-ascend/unit-test-1.md"]).is_file()

    # Standalone scripts/install.py --check-env --json performs 0 disk writes
    clean_data = tmp_path / "zero_write_data"
    proc = run_owned(ProcessSpec(
        argv=(
            sys.executable,
            str(REPO_ROOT / "scripts" / "install.py"),
            "--check-env",
            "--json",
            "--data-home",
            str(clean_data),
        ),
        env_overrides=(("MINDIE_INSTALL_STANDALONE", "1"),),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert proc.exit_code == ExitCode.OK, proc.stderr
    probe = json.loads(proc.stdout)
    assert probe.get("zero_write") is True
    assert not clean_data.exists()
