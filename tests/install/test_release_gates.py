# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end positive and negative tests for release gates (R3/R7), single-repo GitCode authority, SSOT compat, and corpora/ packaging."""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

import pytest
import yaml
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install.channel import (
    DEFAULT_CHANNEL_URL,
    MAX_DOWNLOAD_BYTES,
    lookup_sha256sum,
    parse_sha256sums,
)
from mindie_agent.install.plugins_gen import load_ssot
from scripts.release import build_release as build_release_mod
from scripts.release import check_r3_consumer as r3_mod
from scripts.release import check_r7_wheel_smoke as r7_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / "scripts" / "release"
HOST_JS_DIR = REPO_ROOT / "packages" / "mindie-host-js"
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.py"
SSOT_PATH = REPO_ROOT / "plugins" / "ssot.yaml"

EXPECTED_REPO_URL = "https://gitcode.com/Ascend/MindIE-Agent"
EXPECTED_CHANNEL_URL = (
    "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json"
)

_SYNTHETIC_CORPORA_UNIT_MD = """---
schema: mindie-graded-unit/1
id: unit-synthetic-release-guard
revision: 1
tier: L2
category: sop
evidence_strength: software_contract
status: active
title: Synthetic Release Guard Unit
summary: Minimal valid mindie-graded-unit/1 fixture for release gate verification.
conditions:
  ascend_chip: Ascend910_93
triggers:
  keywords:
    - release
    - guard
inherits_from: []
replaced_by: []
provenance:
  source_type: doc
  source_locator: docs/release-process.md
---

# Synthetic Release Guard Unit

Minimal synthetic corpus unit for deterministic release-gate testing.
"""


def _stage_release_script(root: Path, script: Path) -> None:
    for source in (script, SSOT_PATH):
        staged = root / source.relative_to(REPO_ROOT)
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, staged)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_wheel(
    dest_dir: Path,
    *,
    version: str = "0.2.0",
    requires_dist: tuple[str, ...] = ("PyYAML>=6.0,<7", "packaging>=24.0"),
    extra_files: dict[str, bytes] | None = None,
    compress_type: int = zipfile.ZIP_DEFLATED,
    bootstrap: str = "builtin = mindie_agent.sim.resolve.stack_hooks:register_stack_hooks",
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl_path = dest_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist_info = f"mindie_agent-{version}.dist-info"

    meta_lines = [
        "Metadata-Version: 2.1",
        "Name: mindie-agent",
        f"Version: {version}",
        *(f"Requires-Dist: {req}" for req in requires_dist),
    ]
    files: dict[str, bytes] = {
        "mindie_agent/__init__.py": f'__version__ = "{version}"\n'.encode(),
        f"{dist_info}/METADATA": ("\n".join(meta_lines) + "\n").encode("utf-8"),
        f"{dist_info}/entry_points.txt": (
            "[console_scripts]\n"
            "mindie = mindie_agent.cli:main\n"
            "mindie-agent = mindie_agent.cli:main\n"
            "mindie-askpass = mindie_agent.remote.auth:askpass_main\n"
            + (f"\n[mindie_agent.sim.bootstrap]\n{bootstrap}\n" if bootstrap else "")
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    if extra_files:
        files.update(extra_files)

    record_lines: list[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=compress_type) as zf:
        for rel, data in files.items():
            zf.writestr(rel, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(data)}")
        rec = f"{dist_info}/RECORD"
        record_lines.append(f"{rec},,")
        zf.writestr(rec, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return whl_path


def _make_synthetic_corpora_dir(dest_dir: Path) -> Path:
    """Create a minimal valid `mindie-corpus/3` directory fixture for offline release-gate tests."""
    (dest_dir / "nodes" / "vllm-ascend" / "release").mkdir(parents=True, exist_ok=True)
    (dest_dir / "vocab").mkdir(parents=True, exist_ok=True)
    (dest_dir / "evidence").mkdir(parents=True, exist_ok=True)
    (dest_dir / "corpus-manifest.json").write_text(
        json.dumps(
            {
                "schema": "mindie-corpus/3",
                "corpus_version": "0.2.0-test",
                "nodes_dir": "nodes",
                "vocab_dir": "vocab",
                "evidence_dir": "evidence",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (dest_dir / "vocab" / "vocab-manifest.json").write_text(
        json.dumps({"schema": "mindie-vocab/1", "version": "1.0.0"}) + "\n",
        encoding="utf-8",
    )
    (dest_dir / "LICENSE").write_text("Mulan PSL v2\n", encoding="utf-8")
    (dest_dir / "evidence" / "README.md").write_text("# Synthetic Evidence\n", encoding="utf-8")
    (dest_dir / "nodes" / "vllm-ascend" / "release" / "unit-synthetic-release-guard.md").write_text(
        _SYNTHETIC_CORPORA_UNIT_MD,
        encoding="utf-8",
    )
    return dest_dir


def _make_synthetic_corpora_bundle(
    dest_dir: Path,
    *,
    filename: str = "mindie-corpora-0.2.0.tar.gz",
) -> tuple[Path, str, int]:
    """Pack a deterministic valid `mindie-corpus/3` `.tar.gz` and return `(tar_path, sha256, bytes)`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_dir = _make_synthetic_corpora_dir(dest_dir / "_src")
    tar_path = dest_dir / filename

    files = sorted(
        (p for p in src_dir.rglob("*") if p.is_file() and not p.is_symlink()),
        key=lambda item: item.relative_to(src_dir).as_posix(),
    )
    with tar_path.open("wb") as raw_fh, gzip.GzipFile(
        filename="", mode="wb", compresslevel=6, fileobj=raw_fh, mtime=0
    ) as gz_fh, tarfile.open(fileobj=gz_fh, mode="w") as tf:
        for file_path in files:
            arcname = file_path.relative_to(src_dir).as_posix()
            info = tf.gettarinfo(str(file_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.mode = 0o644
            with file_path.open("rb") as fh:
                tf.addfile(info, fh)

    data = tar_path.read_bytes()
    return tar_path, hashlib.sha256(data).hexdigest(), len(data)


def _make_fake_repo_with_ssot(
    dest_dir: Path,
    *,
    host_overrides: dict[str, str] | None = None,
) -> Path:
    """Create a minimal fake repo containing only `plugins/ssot.yaml` (no `corpora/`)."""
    plugins_dir = dest_dir / "plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(SSOT_PATH.read_text(encoding="utf-8"))
    if host_overrides:
        for host_id, spec in host_overrides.items():
            raw["hosts"][host_id]["semver_range"] = spec
    (plugins_dir / "ssot.yaml").write_text(
        yaml.safe_dump(raw, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return dest_dir


@pytest.mark.tier1
def test_mindie_host_js_core_line_budget_zero_deps_and_node_test(tmp_path: Path) -> None:
    """Verify packages/mindie-host-js core <180L, 0 deps, LF-only, and `node --test` green."""
    required = ("package.json", "index.mjs", "win_process.mjs", "paths.mjs", "index.d.ts", "test.mjs")
    for fname in required:
        fp = HOST_JS_DIR / fname
        assert fp.is_file(), f"Missing required file: {fp}"
        assert b"\r\n" not in fp.read_bytes(), f"{fname} must use LF line endings"

    pkg = json.loads((HOST_JS_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg["type"] == "module"
    assert not pkg.get("dependencies"), "mindie-host-js must have zero third-party dependencies"

    spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert spec is not None and spec.loader is not None
    lic_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lic_mod)
    core_files = ("index.mjs", "win_process.mjs", "paths.mjs")
    total_lines = sum(
        len(lic_mod.strip_license_header((HOST_JS_DIR / f).read_text(encoding="utf-8")).splitlines())
        for f in core_files
    )
    assert total_lines < 180, f"Core JS files exceeded 180 business lines: {total_lines}"

    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")
    node_tmp = tmp_path / "node_tmp"
    node_tmp.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TMPDIR": str(node_tmp), "TEMP": str(node_tmp), "TMP": str(node_tmp)}
    proc = subprocess.run(
        [node_bin, "--test", str(HOST_JS_DIR / "test.mjs")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"node --test failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_single_repo_gitcode_authority_metadata_and_defaults() -> None:
    """BLOCKER-05: enforce single-repo GitCode authority across channel, installer, pyproject, and SSOT."""
    assert DEFAULT_CHANNEL_URL == EXPECTED_CHANNEL_URL

    install_spec = importlib.util.spec_from_file_location("_mindie_install_script", INSTALL_SCRIPT)
    assert install_spec is not None and install_spec.loader is not None
    install_mod = importlib.util.module_from_spec(install_spec)
    install_spec.loader.exec_module(install_mod)
    assert install_mod.DEFAULT_CHANNEL_URL == EXPECTED_CHANNEL_URL

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-B", str(INSTALL_SCRIPT), "--dry-run", "--host", "auto", "--json"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    dry_receipt = json.loads(proc.stdout)
    dry_payload = dry_receipt.get("plan", dry_receipt)
    assert dry_payload["effective_channel_url"] == EXPECTED_CHANNEL_URL

    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    urls = pyproject_data["project"]["urls"]
    assert urls["Homepage"] == EXPECTED_REPO_URL
    assert urls["Repository"] == EXPECTED_REPO_URL

    ssot = load_ssot(SSOT_PATH)
    assert ssot.package.homepage == EXPECTED_REPO_URL
    assert ssot.package.repository == EXPECTED_REPO_URL


@pytest.mark.tier0
def test_static_zero_github_and_separate_corpora_repo_residue() -> None:
    """Static guard: zero `github.com` / `ascend/mindie-corpora` in release/install metadata & knowledge."""
    release_origin_files = (
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "plugins" / "ssot.yaml",
        REPO_ROOT / "scripts" / "install.py",
        REPO_ROOT / "mindie_agent" / "install" / "channel.py",
        REPO_ROOT / "scripts" / "release" / "build_release.py",
        REPO_ROOT / "scripts" / "release" / "check_r3_consumer.py",
    )
    violations: list[str] = []
    for path in release_origin_files:
        lowered = path.read_text(encoding="utf-8").lower()
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "github.com" in lowered:
            violations.append(f"{rel}: contains forbidden 'github.com'")
        if "ascend/mindie-corpora" in lowered:
            violations.append(f"{rel}: contains forbidden 'ascend/mindie-corpora'")

    knowledge_py_files = sorted((REPO_ROOT / "mindie_agent" / "knowledge").rglob("*.py"))
    assert knowledge_py_files, 'Expected Python modules under mindie_agent/knowledge/'
    for path in knowledge_py_files:
        lowered = path.read_text(encoding="utf-8").lower()
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "github.com/ascend/mindie-agent" in lowered:
            violations.append(f"{rel}: contains forbidden 'github.com/ascend/mindie-agent'")
        if "ascend/mindie-corpora" in lowered:
            violations.append(f"{rel}: contains forbidden 'ascend/mindie-corpora'")

    assert not violations, "Legacy origin residue detected:\n" + "\n".join(violations)


@pytest.mark.tier0
def test_repo_wide_zero_legacy_github_ascend_origin_and_unified_channel_defaults() -> None:
    """Repo-wide guard: zero `github.com/Ascend/MindIE-Agent` across src/scripts/pyproject/ssot & unified defaults."""
    from mindie_agent.install import channel as channel_mod
    from mindie_agent.install import installer as installer_mod

    targets: list[Path] = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "plugins" / "ssot.yaml",
    ]
    for root_dir in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            targets.append(path)

    needle = "github.com/ascend/mindie-agent"
    hits: list[str] = []
    for path in targets:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            if needle in line.lower():
                hits.append(f"{rel}:{lineno}: {line.strip()}")

    assert not hits, (
        f"Forbidden legacy 'github.com/Ascend/MindIE-Agent' references ({len(hits)}):\n"
        + "\n".join(hits)
    )
    assert installer_mod.DEFAULT_CHANNEL_URL == channel_mod.DEFAULT_CHANNEL_URL


@pytest.mark.tier1
def test_build_release_host_compat_loaded_dynamically_from_ssot(tmp_path: Path) -> None:
    """BLOCKER-03: remove DEFAULT_HOST_COMPAT and load host_compat dynamically from <repo_root>/plugins/ssot.yaml."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")

    # 1. Default build against real REPO_ROOT loads all 8 hosts from plugins/ssot.yaml + single-repo GitCode URLs.
    rel_default = tmp_path / "rel_default"
    build_release_mod.build_release(
        output_dir=rel_default,
        wheel_path=valid_whl,
        repo_root=REPO_ROOT,
        corpora_bundle=bundle_path,
    )
    ch_default = json.loads((rel_default / "release-channel.json").read_text(encoding="utf-8"))
    expected_compat = load_ssot(SSOT_PATH).host_compat_map()
    assert ch_default["host_compat"] == expected_compat
    assert ch_default["host_compat"]["wb"] == ">=5.0.0,<9.0.0"
    assert ch_default["host_compat"]["dsh"] == ">=0.2.0-rc.1,<5.0.0"
    assert ch_default["host_compat"]["cc"] == ">=1.0.0,<4.0.0"
    assert ch_default["package"]["wheelhouse_url"] == (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/mindie-agent-0.2.0-wheelhouse.tar.gz"
    )
    assert ch_default["package"]["sha256sums_url"] == (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/SHA256SUMS"
    )
    assert ch_default["corpora"]["repo"] == "Ascend/MindIE-Agent"
    assert ch_default["corpora"]["snapshot_tag"] == "v0.2.0"
    assert ch_default["corpora"]["bundle_url"] == (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/mindie-corpora-0.2.0.tar.gz"
    )

    # 2. Anti-hardcoding dynamic load Oracle: mutated fake_repo/plugins/ssot.yaml propagates into release-channel.json.
    fake_repo = _make_fake_repo_with_ssot(
        tmp_path / "fake_repo",
        host_overrides={"wb": ">=5.1.0,<9.0.0"},
    )
    rel_fake = tmp_path / "rel_fake"
    staged = tmp_path / "staged"
    _stage_release_script(staged, RELEASE_DIR / "build_release.py")
    proc = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; from scripts.release import build_release; "
            "assert not hasattr(build_release, 'DEFAULT_HOST_COMPAT'); "
            "raise SystemExit(build_release.main(sys.argv[1:]))",
            "--wheel", str(valid_whl), "--repo-root", str(fake_repo),
            "--corpora-bundle", str(bundle_path), "--output-dir", str(rel_fake),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(staged), str(REPO_ROOT)))},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    ch_fake = json.loads((rel_fake / "release-channel.json").read_text(encoding="utf-8"))
    assert ch_fake["host_compat"]["wb"] == ">=5.1.0,<9.0.0"


@pytest.mark.tier1
def test_build_release_positive_from_source_and_in_repo_corpora(tmp_path: Path) -> None:
    """Full source build packages the release feed, meets the wheel size limit, and passes R3."""
    rel_src = tmp_path / "rel_src"
    res = build_release_mod.build_release(output_dir=rel_src, repo_root=REPO_ROOT, single_platform_dev=True)

    assert not (REPO_ROOT / "dist").exists(), "build_release must never pollute repo dist/"
    assert not (REPO_ROOT / "build").exists(), "build_release must never pollute repo build/"
    assert res.audit.version == "0.2.0"
    assert res.audit.compressed_bytes < build_release_mod.MAX_WHEEL_BYTES, (
        f"Layout S1 wheel must remain <50 MiB compressed, got {res.audit.compressed_bytes} B"
    )
    assert res.audit.unpacked_bytes < build_release_mod.MAX_WHEEL_UNPACKED_BYTES
    assert set(res.audit.core_dependencies) == {"pyyaml", "packaging"}
    assert res.channel_line_count < 30
    assert res.wheelhouse_archive.is_file()
    assert res.sha256sums_path.is_file()
    assert res.channel_path.is_file()
    assert {wheel.name.split("-", 1)[0] for wheel in res.wheelhouse_dir.glob("*-py3-none-any.whl")} == {
        "mindie_agent", "packaging", "pyyaml",
    }
    with tarfile.open(res.sdist_archive, "r:gz") as source:
        members = source.getnames()
    # Rebuilding the wheel from the sdist needs the FeatureDesign sources
    # declared in the Hatch force-include map. No other proofs or CI tools ship.
    assert sorted(name for name in members if "/formal/" in name) == [
        f"mindie_agent-0.2.0/formal/FeatureDesign/{name}.lean"
        for name in ("Calibration", "Checker", "Interval", "Residual", "Routing", "Selection", "Tails")
    ]
    assert not any(name.endswith(("/check_lean_no_sorry.py", "/test.mjs")) for name in members)
    assert "mindie_agent-0.2.0/scripts/release/build_release.py" in members
    assert "mindie_agent-0.2.0/mindie_agent/_bundled/corpora.tar.gz" in members

    # In-repo ./corpora/ auto-packaged to mindie-corpora-0.2.0.tar.gz with real digest & size.
    expected_corpora_archive = rel_src / "mindie-corpora-0.2.0.tar.gz"
    assert res.corpora_archive == expected_corpora_archive
    assert res.corpora_archive.is_file()
    actual_corpora_sha = _sha256_file(res.corpora_archive)
    actual_corpora_size = res.corpora_archive.stat().st_size
    assert res.corpora_sha256 == actual_corpora_sha
    assert res.corpora_sha256 != "0" * 64
    assert res.corpora_bytes == actual_corpora_size
    assert res.corpora_bytes > 100_000

    # SHA256SUMS covers both wheelhouse archive and corpora archive.
    sums = parse_sha256sums(res.sha256sums_path.read_text(encoding="utf-8"))
    assert lookup_sha256sum(sums, "mindie-agent-0.2.0-wheelhouse.tar.gz") == res.wheelhouse_sha256
    assert lookup_sha256sum(sums, "mindie-corpora-0.2.0.tar.gz") == res.corpora_sha256

    # release-channel.json points strictly to single-repo GitCode & SSOT host_compat.
    ch_obj = json.loads(res.channel_path.read_text(encoding="utf-8"))
    assert ch_obj["package"]["wheelhouse_url"] == (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/mindie-agent-0.2.0-wheelhouse.tar.gz"
    )
    assert ch_obj["package"]["sha256sums_url"] == (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/SHA256SUMS"
    )
    assert ch_obj["corpora"] == {
        "repo": "Ascend/MindIE-Agent",
        "snapshot_tag": "v0.2.0",
        "bundle_url": "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/mindie-corpora-0.2.0.tar.gz",
        "bundle_sha256": res.corpora_sha256,
        "bundle_bytes": res.corpora_bytes,
    }
    assert ch_obj["host_compat"] == load_ssot(SSOT_PATH).host_compat_map()

    # Both wheel builders include the required host files and the released corpus feed.
    built_whl = next(res.wheelhouse_dir.glob("mindie_agent-*.whl"))
    assert built_whl.name == "mindie_agent-0.2.0-py3-none-any.whl"
    expected_bundled = {
        "mindie_agent/install/_bundled/plugins/ssot.yaml",
        "mindie_agent/install/_bundled/plugins/templates/SKILL.md.tmpl",
        "mindie_agent/install/_bundled/mindie-host-js/package.json",
        "mindie_agent/install/_bundled/mindie-host-js/index.mjs",
        "mindie_agent/install/_bundled/mindie-host-js/win_process.mjs",
        "mindie_agent/install/_bundled/mindie-host-js/paths.mjs",
        "mindie_agent/install/_bundled/mindie-host-js/index.d.ts",
        "mindie_agent/install/_bundled/skills/mindie-swarm/SKILL.md",
    }
    stdlib_whl = build_release_mod._build_wheel_pure_stdlib(REPO_ROOT, tmp_path / "stdlib_whl")
    assert build_release_mod.validate_wheel(stdlib_whl).version == res.audit.version
    with tarfile.open(expected_corpora_archive, "r:gz") as archive:
        release_feed = {}
        for member in archive:
            with archive.extractfile(member) as stream:
                release_feed[member.name] = stream.read()

    for wheel in (built_whl, stdlib_whl):
        with zipfile.ZipFile(wheel) as archive:
            members = set(archive.namelist())
            assert expected_bundled <= members, f"Missing bundled members: {sorted(expected_bundled - members)}"
            assert not any(m.endswith("test.mjs") for m in members), "test.mjs must never enter wheel"
            assert not any("corpora" in PurePosixPath(name.lower()).parts for name in members)
            bundled_feed = archive.read("mindie_agent/_bundled/corpora.tar.gz")
        with tarfile.open(fileobj=io.BytesIO(bundled_feed), mode="r:gz") as feed:
            bundled_files = {}
            for member in feed:
                with feed.extractfile(member) as stream:
                    bundled_files[member.name] = stream.read()
            assert bundled_files == release_feed

    # Full R3 consumer gate passes on the built source+corpora release.
    r3_report = r3_mod.check_r3_release(release_dir=rel_src)
    assert r3_report.ok is True
    assert r3_report.checks["corpora_archive_verified"] is True
    assert r3_report.checks["corpora_placeholder_rejected"] is True
    assert r3_report.checks["host_compat_matches_ssot"] is True


@pytest.mark.tier1
def test_build_release_cli_corpora_bundle_dir_and_explicit_metadata(tmp_path: Path) -> None:
    """CLI supports --corpora-bundle, deterministic --corpora-dir, explicit --corpora-sha256/bytes, and rejects conflicts."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, bundle_sha, bundle_bytes = _make_synthetic_corpora_bundle(tmp_path / "bundle_src")
    corpora_dir = _make_synthetic_corpora_dir(tmp_path / "corpora_src")

    # 1. CLI --corpora-bundle with custom tag/url/revision injects real sha256/bytes & updates SHA256SUMS.
    out_bundle = tmp_path / "rel_cli_bundle"
    custom_url = (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0-rc2/mindie-corpora-0.2.0.tar.gz"
    )
    proc_bundle = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--output-dir",
            str(out_bundle),
            "--corpora-bundle",
            str(bundle_path),
            "--corpora-tag",
            "v0.2.0-rc2",
            "--corpora-url",
            custom_url,
            "--revision",
            "2",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_bundle.returncode == 0, proc_bundle.stderr
    summary_bundle = json.loads(proc_bundle.stdout)
    assert summary_bundle["ok"] is True
    assert summary_bundle["version"] == "0.2.0"
    assert summary_bundle["core_dependencies"] == ["packaging", "pyyaml"]
    assert summary_bundle["channel_line_count"] < 30

    ch_bundle = json.loads((out_bundle / "release-channel.json").read_text(encoding="utf-8"))
    assert ch_bundle["revision"] == 2
    assert ch_bundle["corpora"]["snapshot_tag"] == "v0.2.0-rc2"
    assert ch_bundle["corpora"]["bundle_url"] == custom_url
    assert ch_bundle["corpora"]["bundle_sha256"] == bundle_sha
    assert ch_bundle["corpora"]["bundle_bytes"] == bundle_bytes
    sums_bundle = parse_sha256sums((out_bundle / "SHA256SUMS").read_text(encoding="utf-8"))
    assert lookup_sha256sum(sums_bundle, bundle_path.name) == bundle_sha

    # 2. CLI --corpora-dir deterministically packs mindie-corpora-0.2.0.tar.gz (identical SHA-256 across runs).
    out_dir_1 = tmp_path / "rel_cli_dir_1"
    out_dir_2 = tmp_path / "rel_cli_dir_2"
    proc_dir_1 = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--output-dir",
            str(out_dir_1),
            "--corpora-dir",
            str(corpora_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_dir_1.returncode == 0, proc_dir_1.stderr
    time.sleep(1.05)  # Guarantee distinct wall-clock seconds to catch non-deterministic gzip MTIME
    proc_dir_2 = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--output-dir",
            str(out_dir_2),
            "--corpora-dir",
            str(corpora_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_dir_2.returncode == 0, proc_dir_2.stderr

    arch_1 = out_dir_1 / "mindie-corpora-0.2.0.tar.gz"
    arch_2 = out_dir_2 / "mindie-corpora-0.2.0.tar.gz"
    assert arch_1.is_file() and arch_2.is_file()
    sha_1, sha_2 = _sha256_file(arch_1), _sha256_file(arch_2)
    assert sha_1 == sha_2, f"--corpora-dir archive is non-deterministic: {sha_1} != {sha_2}"
    ch_dir = json.loads((out_dir_1 / "release-channel.json").read_text(encoding="utf-8"))
    assert ch_dir["corpora"]["bundle_sha256"] == sha_1
    assert ch_dir["corpora"]["bundle_bytes"] == arch_1.stat().st_size > 1
    sums_dir = parse_sha256sums((out_dir_1 / "SHA256SUMS").read_text(encoding="utf-8"))
    assert lookup_sha256sum(sums_dir, "mindie-corpora-0.2.0.tar.gz") == sha_1

    # 3. CLI explicit --corpora-sha256 + --corpora-bytes + --corpora-tag + --corpora-url.
    out_explicit = tmp_path / "rel_cli_explicit"
    explicit_url = (
        "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0-ext/mindie-corpora-0.2.0.tar.gz"
    )
    proc_exp = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--output-dir",
            str(out_explicit),
            "--corpora-sha256",
            bundle_sha,
            "--corpora-bytes",
            str(bundle_bytes),
            "--corpora-tag",
            "v0.2.0-ext",
            "--corpora-url",
            explicit_url,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_exp.returncode == 0, proc_exp.stderr
    ch_exp = json.loads((out_explicit / "release-channel.json").read_text(encoding="utf-8"))
    assert ch_exp["corpora"]["snapshot_tag"] == "v0.2.0-ext"
    assert ch_exp["corpora"]["bundle_url"] == explicit_url
    assert ch_exp["corpora"]["bundle_sha256"] == bundle_sha
    assert ch_exp["corpora"]["bundle_bytes"] == bundle_bytes

    # 4. Conflicting corpora_bundle + corpora_sha256 or corpora_bytes raises ReleaseBuildError.
    wrong_sha = ("f" if bundle_sha[0] != "f" else "e") + bundle_sha[1:]
    with pytest.raises(build_release_mod.ReleaseBuildError):
        build_release_mod.build_release(
            output_dir=tmp_path / "rel_conflict_sha",
            wheel_path=valid_whl,
            corpora_bundle=bundle_path,
            corpora_sha256=wrong_sha,
        )
    with pytest.raises(build_release_mod.ReleaseBuildError):
        build_release_mod.build_release(
            output_dir=tmp_path / "rel_conflict_bytes",
            wheel_path=valid_whl,
            corpora_bundle=bundle_path,
            corpora_bytes=bundle_bytes + 7,
        )


@pytest.mark.tier1
def test_build_release_rejects_missing_corpora_and_placeholders(tmp_path: Path) -> None:
    """BLOCKER-04: hard-reject missing corpora/, all-zero SHA-256, bytes<=1, and 1-byte bundles."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    fake_repo = _make_fake_repo_with_ssot(tmp_path / "fake_no_corpora")
    ssot_compat = load_ssot(SSOT_PATH).host_compat_map()

    # 1. Repo without corpora/ and no explicit corpora args -> ReleaseBuildError & CLI exit 1.
    with pytest.raises(build_release_mod.ReleaseBuildError):
        build_release_mod.build_release(
            output_dir=tmp_path / "out_missing",
            wheel_path=valid_whl,
            repo_root=fake_repo,
        )
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(tmp_path / "out_missing_cli"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_missing.returncode == 1

    # 2. All-zero sha256 or bytes in {0, 1} rejected by build_release(), CLI, and render_release_channel_json().
    bad_cases = (
        ("zero_sha", "0" * 64, 4096),
        ("bytes_one", "a" * 64, 1),
        ("bytes_zero", "a" * 64, 0),
    )
    for label, bad_sha, bad_bytes in bad_cases:
        with pytest.raises(build_release_mod.ReleaseBuildError):
            build_release_mod.build_release(
                output_dir=tmp_path / f"out_{label}",
                wheel_path=valid_whl,
                repo_root=fake_repo,
                corpora_sha256=bad_sha,
                corpora_bytes=bad_bytes,
            )

        proc_bad = subprocess.run(
            [
                sys.executable,
                str(RELEASE_DIR / "build_release.py"),
                "--wheel",
                str(valid_whl),
                "--repo-root",
                str(fake_repo),
                "--output-dir",
                str(tmp_path / f"out_cli_{label}"),
                "--corpora-sha256",
                bad_sha,
                "--corpora-bytes",
                str(bad_bytes),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc_bad.returncode == 1, f"Expected CLI exit 1 for {label}, got {proc_bad.returncode}"

        with pytest.raises(build_release_mod.ReleaseBuildError):
            build_release_mod.render_release_channel_json(
                version="0.2.0",
                revision=1,
                published_at="2026-12-01T00:00:00Z",
                wheelhouse_url="https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/mindie-agent-0.2.0-wheelhouse.tar.gz",
                wheelhouse_sha256="b" * 64,
                wheelhouse_bytes=4096,
                sha256sums_url="https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.0/SHA256SUMS",
                corpora_sha256=bad_sha,
                corpora_bytes=bad_bytes,
                host_compat=ssot_compat,
            )

    # 3. 1-byte file passed to --corpora-bundle rejected by build_release() & CLI.
    tiny_bundle = tmp_path / "tiny-corpora.tar.gz"
    tiny_bundle.write_bytes(b"x")
    with pytest.raises(build_release_mod.ReleaseBuildError):
        build_release_mod.build_release(
            output_dir=tmp_path / "out_tiny",
            wheel_path=valid_whl,
            repo_root=fake_repo,
            corpora_bundle=tiny_bundle,
        )
    proc_tiny = subprocess.run(
        [
            sys.executable,
            str(RELEASE_DIR / "build_release.py"),
            "--wheel",
            str(valid_whl),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(tmp_path / "out_tiny_cli"),
            "--corpora-bundle",
            str(tiny_bundle),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_tiny.returncode == 1


@pytest.mark.tier0
def test_build_release_rejects_oversized_wheels_over_5mib(tmp_path: Path) -> None:
    """Reject wheels whose unpacked (>=200 MiB) OR compressed (>=50 MiB) size violates Layout S1 gate."""
    big_unpacked = _make_synthetic_wheel(
        tmp_path / "big_unpacked",
        extra_files={"mindie_agent/blob.bin": b"A" * (200 * 1024 * 1024 + 16)},
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="200 MiB"):
        build_release_mod.validate_wheel(big_unpacked)

    big_stored = _make_synthetic_wheel(
        tmp_path / "big_stored",
        extra_files={"mindie_agent/blob.bin": b"B" * (50 * 1024 * 1024 + 16)},
        compress_type=zipfile.ZIP_STORED,
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="50 MiB"):
        build_release_mod.validate_wheel(big_stored)


@pytest.mark.tier0
def test_build_release_rejects_illegal_or_missing_dependencies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Enforce exact 2 core deps (PyYAML + packaging), allowing optional dev extras."""
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")

    extra_dep = _make_synthetic_wheel(
        tmp_path / "extra_dep",
        requires_dist=("PyYAML>=6.0,<7", "packaging>=24.0", "requests>=2.31"),
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="Core wheel dependencies"):
        build_release_mod.validate_wheel(extra_dep)
    rc_dep = build_release_mod.main(
        [
            "--wheel",
            str(extra_dep),
            "--output-dir",
            str(tmp_path / "out"),
            "--corpora-bundle",
            str(bundle_path),
        ]
    )
    assert rc_dep == 1
    assert "Core wheel dependencies" in capsys.readouterr().err

    torch_dep = _make_synthetic_wheel(
        tmp_path / "torch_dep",
        requires_dist=("PyYAML>=6.0,<7", "packaging>=24.0", "torch>=2.1"),
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="Core wheel dependencies"):
        build_release_mod.validate_wheel(torch_dep)

    missing_dep = _make_synthetic_wheel(
        tmp_path / "missing_dep",
        requires_dist=("PyYAML>=6.0,<7",),
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="Core wheel dependencies"):
        build_release_mod.validate_wheel(missing_dep)

    with_extras = _make_synthetic_wheel(
        tmp_path / "with_extras",
        requires_dist=("PyYAML>=6.0,<7", "packaging>=24.0", "pytest>=8.3; extra == 'dev'"),
    )
    assert build_release_mod.validate_wheel(with_extras).core_dependencies == ("packaging", "pyyaml")


@pytest.mark.tier0
def test_build_release_rejects_forbidden_dirs_and_leaked_secrets(tmp_path: Path) -> None:
    """Reject wheels containing tests/, docs/, scripts/, corpora/, bytecode, local home paths, or PEM keys."""
    for bad_rel in (
        "tests/test_a.py",
        "docs/arch.md",
        "scripts/install.py",
        "corpora/corpus-manifest.json",
        "mindie_agent/__pycache__/x.pyc",
        "mindie_agent/install/_bundled/mindie-host-js/test.mjs",
    ):
        bad_dir_whl = _make_synthetic_wheel(
            tmp_path / f"dir_{bad_rel.replace('/', '_')}",
            extra_files={bad_rel: b"x = 1\n"},
        )
        with pytest.raises(build_release_mod.ReleaseBuildError, match="Forbidden"):
            build_release_mod.validate_wheel(bad_dir_whl)

    leaked_home = _make_synthetic_wheel(
        tmp_path / "leaked_home",
        extra_files={"mindie_agent/leak.py": b'P = "/Users/alice/private/key.pem"\n'},
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="Leaked local home"):
        build_release_mod.validate_wheel(leaked_home)

    leaked_pem = _make_synthetic_wheel(
        tmp_path / "leaked_pem",
        extra_files={"mindie_agent/key.py": b"K = '''\n-----BEGIN RSA PRIVATE KEY-----\nMIIE\n'''\n"},
    )
    with pytest.raises(build_release_mod.ReleaseBuildError, match="Leaked PEM"):
        build_release_mod.validate_wheel(leaked_pem)


@pytest.mark.tier1
def test_r3_consumer_positive_passes_built_release(tmp_path: Path) -> None:
    """Real `mindie_agent.install.channel` consumer validates a built release end-to-end."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel_dir = tmp_path / "release_ok"
    build_release_mod.build_release(
        output_dir=rel_dir,
        wheel_path=valid_whl,
        corpora_bundle=bundle_path,
    )

    report = r3_mod.check_r3_release(release_dir=rel_dir)
    assert report.ok is True
    assert all(report.checks.values())
    assert report.checks["host_compat_matches_ssot"] is True
    assert report.checks["corpora_archive_verified"] is True
    assert report.checks["corpora_placeholder_rejected"] is True
    assert report.channel_lines < 30

    staged = tmp_path / "staged"
    _stage_release_script(staged, RELEASE_DIR / "check_r3_consumer.py")
    cli_ok = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.release.check_r3_consumer", "--release-dir", str(rel_dir), "--json"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(staged), str(REPO_ROOT)))},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert cli_ok.returncode == 0, cli_ok.stderr
    assert json.loads(cli_ok.stdout)["ok"] is True


@pytest.mark.tier1
def test_r3_consumer_rejects_tampered_archive_and_sha256sums(tmp_path: Path) -> None:
    """Real consumer rejects both 1-byte archive tampering and SHA256SUMS digest mismatches."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel_dir = tmp_path / "release_base"
    build_release_mod.build_release(
        output_dir=rel_dir,
        wheel_path=valid_whl,
        corpora_bundle=bundle_path,
    )

    tampered_dir = tmp_path / "release_tampered_archive"
    shutil.copytree(rel_dir, tampered_dir)
    arch = next(tampered_dir.glob("*-wheelhouse.tar.gz"))
    raw = bytearray(arch.read_bytes())
    raw[-1] ^= 0xFF
    arch.write_bytes(bytes(raw))
    with pytest.raises(r3_mod.R3GateError, match="Streaming verification failed"):
        r3_mod.check_r3_release(release_dir=tampered_dir)
    assert r3_mod.main(["--release-dir", str(tampered_dir)]) == 1

    bad_sums_dir = tmp_path / "release_bad_sums"
    shutil.copytree(rel_dir, bad_sums_dir)
    sums_p = bad_sums_dir / "SHA256SUMS"
    sums_text = sums_p.read_text(encoding="utf-8")
    flipped = ("0" if sums_text[0] != "0" else "1") + sums_text[1:]
    sums_p.write_text(flipped, encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError, match="mismatch"):
        r3_mod.check_r3_release(release_dir=bad_sums_dir)


@pytest.mark.tier1
def test_r3_consumer_rejects_corpora_placeholders_tamper_and_host_compat_drift(
    tmp_path: Path,
) -> None:
    """R3 gate rejects corpora zero-sha256, bytes=1, 1-byte corpora archive tamper, and SSOT host_compat drift."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel_dir = tmp_path / "release_base"
    build_release_mod.build_release(
        output_dir=rel_dir,
        wheel_path=valid_whl,
        corpora_bundle=bundle_path,
    )

    # 1. Zero SHA-256 placeholder in corpora.bundle_sha256
    zero_sha_dir = tmp_path / "release_corpora_zero_sha"
    shutil.copytree(rel_dir, zero_sha_dir)
    ch_zero = zero_sha_dir / "release-channel.json"
    obj_zero = json.loads(ch_zero.read_text(encoding="utf-8"))
    obj_zero["corpora"]["bundle_sha256"] = "0" * 64
    ch_zero.write_text(json.dumps(obj_zero, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError):
        r3_mod.check_r3_release(release_dir=zero_sha_dir)
    assert r3_mod.main(["--release-dir", str(zero_sha_dir)]) == 1

    # 2. Placeholder bytes=1 in corpora.bundle_bytes
    one_byte_dir = tmp_path / "release_corpora_one_byte"
    shutil.copytree(rel_dir, one_byte_dir)
    ch_one = one_byte_dir / "release-channel.json"
    obj_one = json.loads(ch_one.read_text(encoding="utf-8"))
    obj_one["corpora"]["bundle_bytes"] = 1
    ch_one.write_text(json.dumps(obj_one, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError):
        r3_mod.check_r3_release(release_dir=one_byte_dir)
    assert r3_mod.main(["--release-dir", str(one_byte_dir)]) == 1

    # 3. 1-byte tampered mindie-corpora-0.2.0.tar.gz archive
    tampered_corpora_dir = tmp_path / "release_tampered_corpora"
    shutil.copytree(rel_dir, tampered_corpora_dir)
    corp_arch = tampered_corpora_dir / "mindie-corpora-0.2.0.tar.gz"
    assert corp_arch.is_file(), f"Expected corpora archive in release dir: {corp_arch}"
    raw_corp = bytearray(corp_arch.read_bytes())
    raw_corp[-1] ^= 0xFF
    corp_arch.write_bytes(bytes(raw_corp))
    with pytest.raises(r3_mod.R3GateError):
        r3_mod.check_r3_release(release_dir=tampered_corpora_dir)
    assert r3_mod.main(["--release-dir", str(tampered_corpora_dir)]) == 1

    # 4. host_compat drift vs plugins/ssot.yaml (wb mutated back to legacy ">=0.1.0,<2.0.0")
    drift_dir = tmp_path / "release_host_compat_drift"
    shutil.copytree(rel_dir, drift_dir)
    ch_drift = drift_dir / "release-channel.json"
    obj_drift = json.loads(ch_drift.read_text(encoding="utf-8"))
    obj_drift["host_compat"]["wb"] = ">=0.1.0,<2.0.0"
    ch_drift.write_text(json.dumps(obj_drift, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError):
        r3_mod.check_r3_release(release_dir=drift_dir)
    assert r3_mod.main(["--release-dir", str(drift_dir)]) == 1
    cli_drift = subprocess.run(
        [sys.executable, str(RELEASE_DIR / "check_r3_consumer.py"), "--release-dir", str(drift_dir)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert cli_drift.returncode == 1


@pytest.mark.tier1
def test_r3_consumer_rejects_http_downgrade_over_128mib_exact_pin_and_overlong_channel(
    tmp_path: Path,
) -> None:
    """Real consumer rejects http:// downgrade, >128 MiB bytes, exact SemVer pin, and >=30L manifest."""
    valid_whl = _make_synthetic_wheel(tmp_path / "whl")
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel_dir = tmp_path / "release_base"
    build_release_mod.build_release(
        output_dir=rel_dir,
        wheel_path=valid_whl,
        corpora_bundle=bundle_path,
    )

    # HTTP downgrade URL
    http_dir = tmp_path / "release_http"
    shutil.copytree(rel_dir, http_dir)
    ch_http = http_dir / "release-channel.json"
    ch_http.write_text(ch_http.read_text(encoding="utf-8").replace("https://", "http://", 1), encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError, match="Channel manifest validation failed"):
        r3_mod.check_r3_release(release_dir=http_dir)
    assert r3_mod.main(["--release-dir", str(http_dir)]) == 1

    # >128 MiB declared byte size
    big_dir = tmp_path / "release_over_128mib"
    shutil.copytree(rel_dir, big_dir)
    ch_big = big_dir / "release-channel.json"
    obj = json.loads(ch_big.read_text(encoding="utf-8"))
    obj["package"]["wheelhouse_bytes"] = MAX_DOWNLOAD_BYTES + 1
    ch_big.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError, match="128 MiB|validation failed"):
        r3_mod.check_r3_release(release_dir=big_dir)

    # Exact pin (min==max) in host_compat
    pin_dir = tmp_path / "release_exact_pin"
    shutil.copytree(rel_dir, pin_dir)
    ch_pin = pin_dir / "release-channel.json"
    pin_obj = json.loads(ch_pin.read_text(encoding="utf-8"))
    pin_obj["host_compat"]["omp"] = "==1.0.0"
    ch_pin.write_text(json.dumps(pin_obj, separators=(",", ":")) + "\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError, match="Channel manifest validation failed"):
        r3_mod.check_r3_release(release_dir=pin_dir)

    # >=30 lines manifest
    long_dir = tmp_path / "release_overlong"
    shutil.copytree(rel_dir, long_dir)
    ch_long = long_dir / "release-channel.json"
    long_obj = json.loads(ch_long.read_text(encoding="utf-8"))
    ch_long.write_text(json.dumps(long_obj, indent=2) + "\n\n\n\n\n", encoding="utf-8")
    with pytest.raises(r3_mod.R3GateError, match="limit <30"):
        r3_mod.check_r3_release(release_dir=long_dir)


@pytest.mark.tier1
@pytest.mark.case_timeout(150)
def test_r7_wheel_smoke_end_to_end_real_wheel(tmp_path: Path) -> None:
    """Run full isolated R7 wheel smoke (venv, 10x cold start, MCP stdio, CAS n->n+1->n+2 + .inuse GC)."""
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel = build_release_mod.build_release(
        output_dir=tmp_path / "release",
        repo_root=REPO_ROOT,
        corpora_bundle=bundle_path,
        emit_sdist=False,
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(RELEASE_DIR / "check_r7_wheel_smoke.py"),
            "--wheelhouse",
            str(rel.wheelhouse_archive),
            "--json",
        ],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"R7 smoke failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["wheel_version"] == "0.2.0"
    assert payload["cold_start"]["runs"] == 10
    assert payload["cold_start"]["median_ms"] < payload["cold_start"]["budget_ms"]
    assert payload["mcp"]["tool_count"] == 11
    assert payload["mcp"]["tools_bytes"] <= 6500
    assert payload["mcp"]["est_tokens"] <= 1800
    assert payload["mcp"]["kb_bytes"] <= 954
    assert len(payload["generations"]["verified"]) == 3
    assert payload["generations"]["corrupt_probe_rejected"] is True

    # Inspect the installed distribution in isolation. Matching entry_points.txt
    # alone would miss a deleted module or a factory with an invalid return type.
    vpy, _ = r7_mod._create_venv_and_install(
        tmp_path / "bootstrap", rel.wheelhouse_dir, r7_mod._build_isolated_env(tmp_path),
    )
    probe = """\
import sys
from importlib.metadata import distribution
from pathlib import Path

entry, = distribution("mindie-agent").entry_points.select(group="mindie_agent.sim.bootstrap")
assert entry.name == "builtin"
factory = entry.load()
assert factory.__module__ == "mindie_agent.sim.resolve.stack_hooks"
assert Path(sys.modules[factory.__module__].__file__).resolve().is_relative_to(Path(sys.prefix))
hooks = factory()
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.schema.stack_contracts import StackHooks
assert isinstance(hooks, StackHooks)
assert hooks.default_stack_id == "vllm_ascend"
assert hooks.hardware_backend(parse_hardware({"backend": "ascend", "sku": "Ascend910_9362"})) == "ascend"
assert "torch_npu" not in sys.modules
"""
    loaded = run_owned(ProcessSpec(
        (str(vpy), "-I", "-B", "-c", probe), Deadline.from_timeout(20), cwd=tmp_path,
    ))
    assert loaded.exit_code == 0, loaded.stderr


@pytest.mark.tier1
def test_r7_wheel_smoke_rejects_corrupt_stdout_wheel(tmp_path: Path) -> None:
    """Corrupt wheel emitting stdout noise on import fails R7 smoke cleanly with zero temp leaks."""
    bundle_path, _, _ = _make_synthetic_corpora_bundle(tmp_path / "corpora_bundle")
    rel = build_release_mod.build_release(
        output_dir=tmp_path / "release",
        repo_root=REPO_ROOT,
        corpora_bundle=bundle_path,
        emit_sdist=False,
    )
    real_whl = next(rel.wheelhouse_dir.glob("mindie_agent-*.whl"))
    deps_dir = tmp_path / "deps_only"
    deps_dir.mkdir(parents=True, exist_ok=True)
    for dep_whl in rel.wheelhouse_dir.glob("*.whl"):
        if not dep_whl.name.lower().startswith("mindie_agent-"):
            shutil.copy2(dep_whl, deps_dir / dep_whl.name)
    corrupt_whl = r7_mod._reversion_wheel(real_whl, tmp_path / "corrupt", "0.2.0", inject_corrupt_noise=True)

    with pytest.raises(r7_mod.R7SmokeError, match="stdout"):
        r7_mod.run_r7_wheel_smoke(wheel_path=corrupt_whl, wheelhouse_dir=deps_dir, cold_start_runs=2)
    assert (
        r7_mod.main(
            ["--wheel", str(corrupt_whl), "--wheelhouse-dir", str(deps_dir), "--cold-start-runs", "2"]
        )
        == 1
    )


@pytest.mark.tier0
@pytest.mark.parametrize("bootstrap", ["", "builtin = mindie_agent.sim.resolve.stack_hooks:wrong_hook"])
def test_wheel_audit_rejects_missing_or_wrong_sim_bootstrap(tmp_path: Path, bootstrap: str) -> None:
    wheel = _make_synthetic_wheel(tmp_path, bootstrap=bootstrap)
    with pytest.raises(build_release_mod.ReleaseBuildError, match=r"mindie_agent\.sim\.bootstrap"):
        build_release_mod.validate_wheel(wheel)
