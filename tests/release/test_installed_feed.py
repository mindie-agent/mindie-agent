# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the release feed projection and its installed read-only entrypoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError, StateCorruptError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import doctor
from mindie_agent.install.hosts import get_host_installer
from mindie_agent.knowledge import snapshot
from scripts.release import build_release as release
from scripts.release.check_r7_wheel_smoke import _create_venv_and_install

pytestmark = pytest.mark.tier1

_REPO = Path(__file__).resolve().parents[2]
_CORPUS = _REPO / "corpora"
_BUNDLED_CORPUS = "mindie_agent/_bundled/corpora.tar.gz"


@pytest.mark.case_timeout(120)
@pytest.mark.parametrize("backend", ["stdlib", "hatch"])
def test_wheel_and_sdist_keep_the_checkout_feed(tmp_path: Path, backend: str) -> None:
    def hatch_build(root: Path, output: Path, target: str) -> None:
        result = run_owned(ProcessSpec(
            (sys.executable, "-B", "-X", "utf8", "-m", "hatchling", "build", "-t", target, "-d", str(output)),
            # Pass only the backend's import root, keeping the original checkout
            # out of the isolated sdist rebuild even with a --target installation.
            Deadline.from_timeout(30), cwd=root, env_unset=("PYTHONHOME",),
            env_overrides=(("PYTHONPATH", str(Path(hatchling.__file__).resolve().parents[1])),),
        ))
        assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode()

    output = tmp_path / "dist"
    rebuilt = tmp_path / "rebuilt"
    extracted = tmp_path / "source"
    if backend == "hatch":
        hatchling = pytest.importorskip("hatchling")
        hatch_build(_REPO, output, "wheel")
        hatch_build(_REPO, output, "sdist")
    else:
        release._build_wheel_pure_stdlib(_REPO, output)
        release.build_sdist_from_source(_REPO, output)

    sdist, = output.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        archive.extractall(extracted, filter="data")
    source, = extracted.iterdir()
    if backend == "hatch":
        hatch_build(source, rebuilt, "wheel")
    else:
        release._build_wheel_pure_stdlib(source, rebuilt)

    units = sorted(_CORPUS.glob("nodes/**/*.md"))
    evidence = sorted(_CORPUS.glob("evidence/**/*.json"))
    projection = {
        file.relative_to(_CORPUS).as_posix(): hashlib.sha256(file.read_bytes()).digest()
        for file in [
            _CORPUS / "LICENSE", _CORPUS / "corpus-manifest.json",
            _CORPUS / "vocab" / "vocab-manifest.json", *_CORPUS.glob("vocab/*.yaml"),
            *units, *evidence,
        ]
    }
    assert len(units) == 542 and len(projection) == 665
    assert not (source / "corpora").exists()
    bundled_corpus = (source / _BUNDLED_CORPUS).read_bytes()
    assert bundled_corpus[4:8] == b"\0" * 4
    with tarfile.open(fileobj=io.BytesIO(bundled_corpus), mode="r:gz") as archive:
        assert archive.getnames() == sorted(projection)
        for member in archive:
            assert member.isfile()
            assert (member.mtime, member.uid, member.gid, member.uname, member.gname) == (0, 0, 0, "", "")
            with archive.extractfile(member) as stream:
                assert hashlib.sha256(stream.read()).digest() == projection[member.name]
    direct_wheel, = output.glob("*.whl")
    rebuilt_wheel, = rebuilt.glob("*.whl")
    for wheel in (direct_wheel, rebuilt_wheel):
        audit = release.validate_wheel(wheel)
        assert 0 < audit.compressed_bytes < release.MAX_WHEEL_BYTES
        assert 0 < audit.unpacked_bytes < release.MAX_WHEEL_UNPACKED_BYTES
        assert audit.core_dependencies == ("packaging", "pyyaml")
        with zipfile.ZipFile(wheel) as archive:
            assert archive.read(_BUNDLED_CORPUS) == bundled_corpus
            assert all("corpora" not in Path(name).parts for name in archive.namelist())


@pytest.mark.case_timeout(120)
def test_installed_feed_query_and_explain_use_only_the_bundled_cache(tmp_path: Path) -> None:
    result = release.build_release(output_dir=tmp_path / "release", emit_sdist=False)
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    _, installed_cli = _create_venv_and_install(tmp_path / "venv", result.wheelhouse_dir, env)
    executable = installed_cli.with_name(f"mindie{installed_cli.suffix}")
    data_home = Path(os.environ["MINDIE_DATA_HOME"])
    config_home = Path(os.environ["MINDIE_CONFIG_HOME"])

    def read_kb(*args: str) -> dict:
        proc = run_owned(ProcessSpec(
            (str(executable), "kb", *args, "--json"), Deadline.from_timeout(20), cwd=tmp_path,
            env_unset=("PYTHONPATH", "PYTHONHOME"),
            env_overrides=(
                ("MINDIE_OFFLINE", "1"), ("PYTHONDONTWRITEBYTECODE", "1"), ("PYTHONIOENCODING", "utf-8"),
            ),
        ))
        assert proc.exit_code == 0, (proc.stdout.decode(), proc.stderr.decode())
        return json.loads(proc.stdout)

    report = read_kb("doctor")["payload"]
    assert report["unit_count"] == 542 and report["db_health"] == "missing"
    kb_home = data_home / "kb"
    assert not kb_home.exists()
    cards = read_kb("query", "207008")["payload"]["cards"]
    cache, = (kb_home / "bundled").iterdir()
    assert (cache / "corpus-manifest.json").is_file()
    cached_mtime = cache.stat().st_mtime_ns
    assert cards[0]["source_layer"] == "feed"
    assert cards[0]["unit_id"] == "unit-vllm-ascend-cann-error-code-and-hang-crash-triage-sop"
    explained = read_kb("explain", cards[0]["ref"], "--intent", "reference")
    assert explained["payload"]["admitted_count"] == 1
    full_answer = json.loads(Path(explained["full_output_path"]).read_text(encoding="utf-8"))
    assert "207008" in full_answer["units"][0]["body"]
    assert list(kb_home.iterdir()) == [kb_home / "bundled"]
    assert list((kb_home / "bundled").iterdir()) == [cache]
    assert cache.stat().st_mtime_ns == cached_mtime
    assert not config_home.exists()


def _load_isolated_snapshot_module(package_knowledge_dir: Path):
    import importlib.util

    package_knowledge_dir.mkdir(parents=True, exist_ok=True)
    target_py = package_knowledge_dir / "snapshot.py"
    shutil.copyfile(Path(snapshot.__file__), target_py)
    spec = importlib.util.spec_from_file_location("_isolated_knowledge_snapshot", target_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(("name", "kind", "code"), [
    ("nodes/../../outside", tarfile.REGTYPE, "ARCHIVE_PATH_TRAVERSAL"),
    ("/outside", tarfile.REGTYPE, "ARCHIVE_ABSOLUTE_PATH"),
    ("C:\\outside", tarfile.REGTYPE, "ARCHIVE_ABSOLUTE_PATH"),
    ("//?/outside", tarfile.REGTYPE, "ARCHIVE_ABSOLUTE_PATH"),
    ("nodes/link", tarfile.SYMTYPE, "ARCHIVE_SYMLINK_FORBIDDEN"),
    ("nodes/link", tarfile.LNKTYPE, "ARCHIVE_SYMLINK_FORBIDDEN"),
    ("nodes/device", tarfile.CHRTYPE, "ARCHIVE_SYMLINK_FORBIDDEN"),
])
def test_bundled_feed_rejects_unsafe_tar_members(
    tmp_path: Path, name: str, kind: bytes, code: str,
) -> None:
    package = tmp_path / "mindie_agent"
    isolated_snapshot = _load_isolated_snapshot_module(package / "knowledge")
    archive = tmp_path / _BUNDLED_CORPUS
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as tar:
        entry = tarfile.TarInfo(name)
        entry.type = kind
        tar.addfile(entry)

    kb = tmp_path / "kb"
    with pytest.raises(PreconditionError) as error:
        isolated_snapshot.resolve_active_feeds_root(kb)
    assert error.value.error_code == code
    assert list((kb / "bundled").iterdir()) == []


def test_feed_resolution_order_and_broken_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "pyproject.toml").touch()
    package = repo / "mindie_agent" / "knowledge"
    isolated_snapshot = _load_isolated_snapshot_module(package)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    def make_feed(root: Path) -> Path:
        (root / "nodes").mkdir(parents=True)
        shutil.copyfile(_CORPUS / "corpus-manifest.json", root / "corpus-manifest.json")
        return root

    make_feed(cwd / "corpora")
    kb = tmp_path / "kb"
    assert isolated_snapshot.resolve_active_feeds_root(kb)[0] is None
    checkout = make_feed(repo / "corpora")
    assert isolated_snapshot.resolve_active_feeds_root(kb)[0] == checkout
    bundled = make_feed(package / "_bundled" / "corpora")
    assert isolated_snapshot.resolve_active_feeds_root(kb)[0] == bundled
    packaged = make_feed(package.parent / "_bundled" / "corpora")
    assert isolated_snapshot.resolve_active_feeds_root(kb)[0] == packaged

    sha = "a" * 64
    pinned = make_feed(kb / "feeds" / "r" / sha[:16])
    pointer = kb / "feeds" / "active-pointer.json"
    pointer.write_text(json.dumps({
        "schema": "mindie-corpus/3", "release_sha": sha, "release_dir": sha[:16], "corpus_version": "0.2.0",
    }), encoding="utf-8")
    assert isolated_snapshot.resolve_active_feeds_root(kb) == (pinned, sha, "0.2.0")
    override = make_feed(tmp_path / "explicit")
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(override))
    assert isolated_snapshot.resolve_active_feeds_root(kb)[0] == override
    (override / "corpus-manifest.json").unlink()
    with pytest.raises(StateCorruptError, match="missing corpus manifest"):
        isolated_snapshot.SnapshotManager(kb_root=kb).current()
    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT")
    (pinned / "corpus-manifest.json").unlink()
    with pytest.raises(StateCorruptError, match="missing corpus manifest"):
        isolated_snapshot.resolve_active_feeds_root(kb)


def test_doctor_reports_executable_identity_and_integration_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "config"
    data = tmp_path / "data"
    config.mkdir()
    identity = config / "identity"
    identity.touch()
    (config / "machines.json").write_text(json.dumps({
        "schema_version": "mindie-machines/2", "machines": {
            "ready": {"ssh_host": "ready.example", "identity_file": str(identity)},
            "missing": {"ssh_host": "missing.example", "identity_file": str(config / "missing")},
            "ambient": {"ssh_host": "ambient.example"},
        },
    }), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    spawn_marker = tmp_path / "unexpected_doctor_spawn.marker"
    for tool_name in ("codex", "ssh"):
        posix_bin = bin_dir / tool_name
        posix_bin.write_text(
            f"#!/bin/sh\necho {tool_name} >> {str(spawn_marker)!r}\nexit 99\n",
            encoding="utf-8",
            newline="\n",
        )
        posix_bin.chmod(0o755)
        win_cmd = bin_dir / f"{tool_name}.cmd"
        win_cmd.write_text(
            f'@echo {tool_name}>>"{spawn_marker}"\r\n@exit /b 99\r\n',
            encoding="utf-8",
        )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    host = get_host_installer("codex")
    report = doctor.run_doctor_checks(config_home=config, data_home=data, host_installers=[host])
    assert not spawn_marker.exists(), f"Local doctor unexpectedly spawned: {spawn_marker.read_text(encoding='utf-8')}"
    checks = {check.name: check for check in report.checks}
    assert checks["ssh_executable"].status == "ok"
    assert "readable identity files=1" in checks["remote"].details
    assert "missing or unreadable identity files=1" in checks["remote"].details
    assert "credentials unverified for 1" in checks["remote"].details
    assert "authenticated SSH reachability not checked" in checks["remote"].details
    assert report.to_dict()["hosts"][0]["executable_present"] is True
    assert report.hosts[0].status == "not_installed"
    assert not data.exists()
