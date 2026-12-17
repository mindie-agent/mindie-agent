# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-3 release packaging, offline wheelhouse, R3/R7 gates, and install.sh/install.ps1 tests."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.install.channel import lookup_sha256sum, parse_sha256sums
from scripts.release import build_release as build_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = REPO_ROOT / "scripts" / "release"
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
INSTALL_PY = REPO_ROOT / "scripts" / "install.py"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _isolated_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "APPDATA": str(home / "appdata"),
        "LOCALAPPDATA": str(home / "localappdata"),
        "XDG_CONFIG_HOME": str(home / "xdg-config"),
        "XDG_DATA_HOME": str(home / "xdg-data"),
        "XDG_CACHE_HOME": str(home / "xdg-cache"),
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "MINDIE_CONFIG_HOME": str(home / ".mindie"),
        "MINDIE_DATA_HOME": str(tmp_path / "data"),
        "REMOTE_DEV_AUTH_DIR": str(home / ".mindie" / "ssh"),
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
    }
    if extra:
        env.update(extra)
    return env


def _run_bootstrap(
    argv: tuple[str, ...], tmp_path: Path, env: dict[str, str], *, timeout_s: float = 15.0,
) -> ProcessOutcome:
    unset = tuple(
        name for name in os.environ
        if name.upper().startswith(("XDG_", "MINDIE_", "REMOTE_DEV_", "PYTHON", "_MINDIE_"))
        or name.upper() in {
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
            "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PIP_CERT",
        }
    )
    return run_owned(ProcessSpec(
        argv, Deadline.from_timeout(timeout_s), cwd=tmp_path,
        env_overrides=tuple(env.items()), env_unset=unset,
    ))


def _pwsh() -> str:
    shell = shutil.which("pwsh")
    if os.name == "nt" and (shell is None or "WindowsApps" in Path(shell).parts):
        shell = shutil.which("powershell.exe")
    if shell is None:
        if os.environ.get("CI"):
            pytest.fail("pwsh is required for the PowerShell bootstrap tests in CI")
        pytest.skip("pwsh is required for the PowerShell bootstrap tests")
    return shell


def _posix_shell(name: str = "sh") -> str:
    shell = shutil.which(name)
    if shell is None and os.name == "nt":
        git_bin = shutil.which("git")
        if git_bin:
            cand = Path(git_bin).resolve().parent.parent / "usr" / "bin" / f"{name}.exe"
            if cand.is_file():
                shell = str(cand)
    assert shell is not None, f"{name} is required to test the POSIX bootstrap"
    return shell


def _record_curl_invocation(bin_dir: Path, marker: Path) -> None:
    curl = bin_dir / "curl"
    curl.write_text(
        f"#!/bin/sh\ntouch {shlex.quote(marker.as_posix())}\nexit 99\n",
        encoding="utf-8", newline="\n",
    )
    curl.chmod(0o755)


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (("--host", "all"), ["codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode"]),
        (("--host", "oc, CC", "--host=oc", "--host", "dsh,kimi"), ["oc", "cc", "dsh", "kimi"]),
        (("--host", "auto,cc", "--host", "cc"), ["codex", "cc"]),
        (("--host", "all,unknown"), None),
    ],
)
def test_standalone_python_s_selector_contract(
    tmp_path: Path, selector: tuple[str, ...], expected: list[str] | None,
) -> None:
    native_bin = tmp_path / "bin"
    native_bin.mkdir()
    if os.name == "nt":
        shutil.copyfile(sys.executable, native_bin / "codex.exe")
    else:
        codex = native_bin / "codex"
        codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        codex.chmod(0o755)
    env = _isolated_env(tmp_path, {"PATH": str(native_bin), "MINDIE_INSTALL_STANDALONE": "1"})
    proc = _run_bootstrap(
        (sys.executable, "-S", str(INSTALL_PY), "--dry-run", "--json", *selector), tmp_path, env,
    )
    payload = json.loads(proc.stdout)
    if expected is None:
        assert proc.exit_code == 2 and payload["error_code"] == "UNKNOWN_HOST"
    else:
        assert proc.exit_code == 0
        assert payload["plan"]["selected_hosts"] == expected
    assert not Path(env["MINDIE_DATA_HOME"]).exists()
    assert not Path(env["MINDIE_CONFIG_HOME"]).exists()


# ---------------------------------------------------------------------------
# 1. build_release.py: Offline Wheelhouse + Pure PyYAML + requirements.txt + sdist + install.py
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.case_timeout(240)
def test_build_release_bundles_core_deps_pure_pyyaml_requirements_sdist_and_install_py(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """REQ-018/ENT-GAP-007/PERF-012/REQ-020: default build emits complete offline wheelhouse, sdist & install.py."""
    # Leave room for the installed wheel's deepest paths under Windows MAX_PATH.
    tmp_path = tmp_path_factory.mktemp("rel")
    out_dir = tmp_path / "dist_release"

    proc = run_owned(ProcessSpec(
        (
            sys.executable, "-B", "-X", "utf8",
            str(RELEASE_DIR / "build_release.py"),
            "--out-dir",
            str(out_dir),
            "--json",
        ),
        Deadline.from_timeout(90),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONUTF8", "1"),),
    ))
    assert proc.exit_code == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True

    wh_archive = out_dir / f"mindie-agent-{payload['version']}-wheelhouse.tar.gz"
    assert wh_archive.is_file(), f"Missing wheelhouse archive: {wh_archive}"
    with tarfile.open(wh_archive, "r:gz") as tf:
        members = sorted(m.name for m in tf.getmembers() if m.isfile())
        assert any(re.match(r"^mindie_agent-.*-py3-none-any\.whl$", m) for m in members), members
        assert any(re.match(r"^packaging-.*\.whl$", m, re.I) for m in members), (
            f"packaging wheel missing from wheelhouse.tar.gz: {members}"
        )
        assert any(re.match(r"^pyyaml-.*\.whl$", m, re.I) for m in members), (
            f"PyYAML wheel missing from wheelhouse.tar.gz: {members}"
        )
        pure_pyyaml_names = [
            m for m in members if re.match(r"^pyyaml-.*-py3-none-any\.whl$", m, re.I)
        ]
        assert pure_pyyaml_names, (
            f"Universal pure-Python PyYAML fallback wheel (py3-none-any) missing: {members}"
        )
        assert "requirements.txt" in members, (
            f"requirements.txt for `uv --override` missing from wheelhouse.tar.gz: {members}"
        )

        # Verify pure-Python PyYAML wheel is genuinely purelib with zero native binaries and imports cleanly.
        pure_extract = tmp_path / "pure_pyyaml"
        pure_extract.mkdir(parents=True, exist_ok=True)
        pure_whl_path = pure_extract / pure_pyyaml_names[0]
        whl_member = tf.getmember(pure_pyyaml_names[0])
        assert whl_member.isfile() and whl_member.size > 0
        with tf.extractfile(whl_member) as raw_whl:
            assert pure_whl_path.write_bytes(raw_whl.read()) == whl_member.size
        with zipfile.ZipFile(pure_whl_path, "r") as zf:
            names = zf.namelist()
            assert not any(n.endswith((".so", ".pyd", ".dylib", ".dll", ".pyc")) for n in names), names
            wheel_meta_name = next(n for n in names if n.endswith(".dist-info/WHEEL"))
            wheel_meta = zf.read(wheel_meta_name).decode("utf-8")
            assert "Root-Is-Purelib: true" in wheel_meta
            assert "Tag: py3-none-any" in wheel_meta
            zf.extractall(pure_extract / "site")
        # Execute real Python import of extracted pure-Python PyYAML with -I -S (isolated from host site-packages).
        py_check = run_owned(ProcessSpec(
            (
                sys.executable,
                "-I",
                "-B",
                "-S",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(pure_extract / 'site')!r}); "
                    "import yaml; assert getattr(yaml, '__with_libyaml__', True) is False; "
                    "assert yaml.safe_load('k: [1, 2]') == {'k': [1, 2]}"
                ),
            ),
            Deadline.from_timeout(15),
        ))
        assert py_check.exit_code == 0, py_check.stderr

        # Verify requirements.txt pins mindie-agent, PyYAML, packaging with zero git+ URLs.
        req_member = tf.getmember("requirements.txt")
        assert req_member.isfile() and req_member.size > 0
        with tf.extractfile(req_member) as req_fh:
            req_text = req_fh.read().decode("utf-8")
        assert "git+" not in req_text.lower()
        assert re.search(r"(?im)^mindie-agent==", req_text), req_text
        assert re.search(r"(?im)^pyyaml==", req_text), req_text
        assert re.search(r"(?im)^packaging==", req_text), req_text

    # Verify sdist emitted and clean.
    sdist_path = out_dir / f"mindie_agent-{payload['version']}.tar.gz"
    assert sdist_path.is_file(), f"Missing sdist archive: {sdist_path}"
    with tarfile.open(sdist_path, "r:gz") as stf:
        sdist_members = [m.name for m in stf.getmembers()]
        assert any(m.endswith("/pyproject.toml") for m in sdist_members), sdist_members[:10]
        assert any('/mindie_agent/__init__.py' in m for m in sdist_members)
        sdist_files = [m.split("/", 1)[1] for m in sdist_members]
        assert not any({"tests", "corpora"} & set(Path(m).parts) for m in sdist_files)
        feed_member = next(m for m in sdist_members if m.endswith("/mindie_agent/_bundled/corpora.tar.gz"))
        with stf.extractfile(feed_member) as entry:
            bundled_feed = entry.read()

    with tarfile.open(payload["corpora_archive"], "r:gz") as corpus:
        archive_feed = {member.name for member in corpus.getmembers() if member.isfile()}
    with tarfile.open(fileobj=io.BytesIO(bundled_feed), mode="r:gz") as corpus:
        assert set(corpus.getnames()) == archive_feed
    assert any("/tests/cancellation/" in name for name in archive_feed)

    # Verify install.py copied and both install.py + sdist present in SHA256SUMS.
    install_py_out = out_dir / "install.py"
    assert install_py_out.is_file(), "install.py must be emitted alongside release artifacts"
    sums = parse_sha256sums((out_dir / "SHA256SUMS").read_text(encoding="utf-8"))
    assert lookup_sha256sum(sums, "install.py") == _sha256_file(install_py_out)
    assert lookup_sha256sum(sums, sdist_path.name) == _sha256_file(sdist_path)
    assert lookup_sha256sum(sums, wh_archive.name) == _sha256_file(wh_archive)
    corpora_archive = Path(payload["corpora_archive"])
    assert lookup_sha256sum(sums, corpora_archive.name) == _sha256_file(corpora_archive)
    assert (out_dir / "release-channel.json").is_file()
    assert (out_dir / "wheelhouse" / "requirements.txt").is_file()

    loose_bundle = tmp_path / "loose-bundle"
    loose_bundle.mkdir()
    for artifact in (install_py_out, corpora_archive, out_dir / "SHA256SUMS"):
        shutil.copy2(artifact, loose_bundle)
    shutil.copytree(out_dir / "wheelhouse", loose_bundle / "wheelhouse")
    bootstrapped = _run_bootstrap(
        (
            sys.executable, "-B", "-X", "utf8", str(loose_bundle / "install.py"),
            "--bundle-dir", str(loose_bundle),
            "--airgap", "--host", "agy", "--non-interactive", "--no-uv", "--json",
        ),
        tmp_path,
        _isolated_env(tmp_path, extra={
            "PIP_NO_INDEX": "1",
            "HTTP_PROXY": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1",
            "MINDIE_INSTALL_STANDALONE": "1",
        }),
        # The full corpus is extracted and indexed before the bootstrap emits a receipt.
        timeout_s=90.0,
    )
    assert bootstrapped.exit_code == 0, (
        f"stdout={bootstrapped.stdout.decode('utf-8')}\nstderr={bootstrapped.stderr.decode('utf-8')}"
    )
    installed = json.loads(bootstrapped.stdout)
    assert installed["exit_code"] == 0
    assert Path(installed["shim_path"]).is_file()

    # Run host-surface verification against the exact offline wheelhouse we ship.
    wheelhouse = tmp_path / "unpacked-wheelhouse"
    wheelhouse.mkdir()
    with tarfile.open(wh_archive, "r:gz") as tf:
        for member in tf.getmembers():
            assert member.isfile() and Path(member.name).name == member.name
            with tf.extractfile(member) as entry:
                (wheelhouse / member.name).write_bytes(entry.read())
    wheel, = wheelhouse.glob("mindie_agent-*.whl")
    audit = build_mod.validate_wheel(wheel)
    assert audit.compressed_bytes == payload["wheel_compressed_bytes"]
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("mindie_agent/_bundled/corpora.tar.gz") == bundled_feed
    verified = run_owned(ProcessSpec(
        (
            sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "scripts" / "verify_host_surface.py"),
            "--profile", "mac", "--wheel", str(wheel), "--wheelhouse-dir", str(wheelhouse),
            "--cold-start-runs", "1", "--cold-start-budget-ms", "1000", "--json",
        ),
        Deadline.from_timeout(90),
        cwd=tmp_path,
        env_overrides=(("PYTHONUTF8", "1"),),
    ))
    assert verified.exit_code == 0, (verified.stdout, verified.stderr)
    report = json.loads(verified.stdout)
    assert report["ok"] and report["temp_cleaned"]
    assert not Path(report["temp_dir"]).exists()
    by_name = {result["name"]: result for result in report["checks"]}
    assert by_name["wheel_install"]["status"] == "pass"
    assert by_name["cold_start"]["details"]["version"] == f"mindie-agent {payload['version']}"
    assert by_name["mcp_handshake"]["details"]["zero_meta_kb_ok"]
    for host in report["hosts"]:
        assert by_name[f"host_dry_run:{host}"]["details"]["zero_writes"]


@pytest.mark.tier0
def test_offline_wheel_includes_the_repository_license(tmp_path: Path) -> None:
    wheel = build_mod._build_wheel_pure_stdlib(REPO_ROOT, tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        metadata, = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        dist_info = metadata.removesuffix("/METADATA")
        license_member = f"{dist_info}/licenses/LICENSE"
        assert archive.namelist().count(license_member) == 1
        assert archive.read(license_member) == (REPO_ROOT / "LICENSE").read_bytes()
        assert b"License-File: LICENSE" in archive.read(metadata).splitlines()


@pytest.mark.tier1
def test_build_release_fail_closed_when_core_runtime_deps_missing(tmp_path: Path) -> None:
    """REQ-018/ENT-GAP-007: fail closed when required core runtime dep wheels are missing."""
    empty_extra = tmp_path / "empty_extra"
    empty_extra.mkdir()

    with pytest.raises(build_mod.ReleaseBuildError, match="(?i)(pyyaml|packaging|core.*dep|missing)"):
        build_mod.build_release(
            output_dir=tmp_path / "out_missing_deps",
            repo_root=REPO_ROOT,
            extra_wheelhouse_dir=empty_extra,
            auto_bundle_deps=False,
        )


# ---------------------------------------------------------------------------
# 2. check_r3_consumer.py & check_r7_wheel_smoke.py: Real Wheelhouse Dep Gates & Zero Mask
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_check_r3_consumer_enforces_wheelhouse_deps_and_rejects_missing_dep(tmp_path: Path) -> None:
    """REQ-018: check_r3_consumer inspects real wheelhouse.tar.gz members and fails if PyYAML/requirements missing."""
    from scripts.release import check_r3_consumer as r3_mod

    rel_dir = tmp_path / "rel_good"
    res = build_mod.build_release(output_dir=rel_dir, repo_root=REPO_ROOT)
    report = r3_mod.check_r3_release(release_dir=rel_dir)
    assert report.ok is True
    assert report.checks.get("wheelhouse_core_deps_bundled") is True
    assert report.checks.get("wheelhouse_pyyaml_pure_fallback") is True
    assert report.checks.get("wheelhouse_requirements_txt") is True
    assert report.checks.get("install_py_verified") is True
    assert report.checks.get("sdist_verified") is True

    # Build a tampered release whose wheelhouse.tar.gz strips PyYAML (with valid SHA256SUMS/channel).
    rel_missing_dep = tmp_path / "rel_missing_dep"
    rel_missing_dep.mkdir()
    for fname in ("release-channel.json", "SHA256SUMS", "install.py", res.corpora_archive.name):
        src = rel_dir / fname
        if src.is_file():
            (rel_missing_dep / fname).write_bytes(src.read_bytes())

    stripped_wh = rel_missing_dep / res.wheelhouse_archive.name
    with tarfile.open(res.wheelhouse_archive, "r:gz") as zin, tarfile.open(stripped_wh, "w:gz") as zout:
        for member in zin.getmembers():
            if member.name.lower().startswith("pyyaml-"):
                continue
            fh = zin.extractfile(member)
            zout.addfile(member, fh)

    new_sha = _sha256_file(stripped_wh)
    new_bytes = stripped_wh.stat().st_size
    ch_obj = json.loads((rel_missing_dep / "release-channel.json").read_text(encoding="utf-8"))
    old_sha = ch_obj["package"]["wheelhouse_sha256"]
    ch_obj["package"]["wheelhouse_sha256"] = new_sha
    ch_obj["package"]["wheelhouse_bytes"] = new_bytes
    (rel_missing_dep / "release-channel.json").write_text(
        json.dumps(ch_obj, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    sums_text = (rel_missing_dep / "SHA256SUMS").read_text(encoding="utf-8").replace(old_sha, new_sha)
    (rel_missing_dep / "SHA256SUMS").write_text(sums_text, encoding="utf-8", newline="\n")

    with pytest.raises(r3_mod.R3GateError, match="(?i)(pyyaml|wheelhouse|missing)"):
        r3_mod.check_r3_release(release_dir=rel_missing_dep)


@pytest.mark.tier1
@pytest.mark.case_timeout(150)
def test_check_r7_enforces_genuine_offline_wheelhouse(tmp_path: Path) -> None:
    from scripts.release import check_r7_wheel_smoke as r7_mod

    # Negative: bare directory containing ONLY mindie_agent wheel (missing PyYAML & packaging) MUST FAIL!
    bare_dir = tmp_path / "bare_wheel_only"
    bare_whl = build_mod.build_wheel_from_source(REPO_ROOT, bare_dir)
    with pytest.raises(r7_mod.R7SmokeError, match="(?i)(missing|pyyaml|packaging|offline|failed)"):
        r7_mod.run_r7_wheel_smoke(wheel_path=bare_whl, wheelhouse_dir=bare_dir, cold_start_runs=1)

    # Positive: genuine built offline wheelhouse archive passes full R7 smoke cleanly!
    rel_dir = tmp_path / "rel_for_r7"
    res = build_mod.build_release(output_dir=rel_dir, repo_root=REPO_ROOT)
    report = r7_mod.run_r7_wheel_smoke(
        wheelhouse_archive=res.wheelhouse_archive,
        cold_start_runs=5,
    )
    assert report.ok is True
    assert report.wheel_version == res.audit.version
    assert report.corrupt_probe_rejected is True


# ---------------------------------------------------------------------------
# 3. install.sh: Syntax, HTTPS-only, CA/Proxy Propagation, Air-Gap & SHA256SUMS
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_install_sh_exists_executable_lf_only_and_valid_syntax(tmp_path: Path) -> None:
    """REQ-020/E-3: the POSIX bootstrap is LF-only and parses under sh and bash."""
    assert INSTALL_SH.is_file(), f"Missing repo-root installer: {INSTALL_SH}"
    raw = INSTALL_SH.read_bytes()
    assert b"\r\n" not in raw, "install.sh must use LF line endings"
    if os.name != "nt":
        assert INSTALL_SH.stat().st_mode & stat.S_IXUSR, "install.sh must be executable (+x)"
    for shell in ("sh", "bash"):
        proc = _run_bootstrap((_posix_shell(shell), "-n", INSTALL_SH.as_posix()), tmp_path, _isolated_env(tmp_path))
        assert proc.exit_code == 0, proc.stderr


@pytest.mark.tier1
def test_install_sh_rejects_http_urls_without_invoking_curl(tmp_path: Path) -> None:
    """REQ-020/E-3: install.sh rejects http:// channel/release URLs before invoking curl."""
    assert INSTALL_SH.is_file()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    curl_marker = tmp_path / "curl_invoked.flag"
    _record_curl_invocation(fake_bin, curl_marker)
    env = _isolated_env(tmp_path, {"PATH": os.pathsep.join((str(fake_bin), os.environ.get("PATH", os.defpath)))})
    command = (_posix_shell(), INSTALL_SH.as_posix())

    p_arg = _run_bootstrap(
        (*command, "--channel-url", "http://example.invalid/release-channel.json"),
        tmp_path, env,
    )
    assert p_arg.exit_code == ExitCode.USAGE_ERROR
    assert b"https" in p_arg.stderr.lower()
    assert not curl_marker.exists(), "curl must never be called for rejected http:// URL"

    env_http = dict(env, MINDIE_CHANNEL_URL="http://example.invalid/release-channel.json")
    p_env = _run_bootstrap(command, tmp_path, env_http)
    assert p_env.exit_code == ExitCode.USAGE_ERROR
    assert not curl_marker.exists()


@pytest.mark.tier1
def test_install_sh_airgap_verifies_sha256sums_and_propagates_ca_and_proxy(tmp_path: Path) -> None:
    """REQ-020/E-3: install.sh --airgap/--bundle-dir verifies SHA256SUMS, skips curl, propagates CA/proxy."""
    assert INSTALL_SH.is_file()
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    probe_out = tmp_path / "install_py_probe.json"
    ca_pem = tmp_path / "corp-ca.pem"
    ca_pem.write_bytes(b"-----BEGIN CERTIFICATE-----\nMIIBTEST\n-----END CERTIFICATE-----\n")

    stub_install = bundle_dir / "install.py"
    stub_install.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(probe_out)!r}).write_text(json.dumps({{\n"
        "    'argv': sys.argv[1:],\n"
        "    'env': {k: os.environ.get(k) for k in (\n"
        "        'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE',\n"
        "        'MINDIE_CA_BUNDLE', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'MINDIE_OFFLINE'\n"
        "    )},\n"
        "}), encoding='utf-8')\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
        newline="\n",
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    curl_marker = tmp_path / "curl_called.flag"
    _record_curl_invocation(fake_bin, curl_marker)

    base_env = _isolated_env(
        tmp_path,
        {
            "PATH": os.pathsep.join((str(fake_bin), os.environ.get("PATH", os.defpath))),
            "MINDIE_PYTHON": Path(sys.executable).as_posix(),
            "HTTP_PROXY": "http://proxy.example.com:8080",
            "HTTPS_PROXY": "http://proxy.example.com:8443",
            "NO_PROXY": "127.0.0.1,localhost,.corp.example",
        },
    )

    # Case A: Missing SHA256SUMS fails closed without executing install.py.
    command = (_posix_shell(), INSTALL_SH.as_posix(), "--airgap", "--bundle-dir", bundle_dir.as_posix())
    p_no_sums = _run_bootstrap(command, tmp_path, base_env)
    assert p_no_sums.exit_code == ExitCode.PRECONDITION_DENIED, p_no_sums.stderr
    assert not probe_out.exists()
    assert not curl_marker.exists()

    # Case B: Tampered SHA256SUMS fails closed with CHECKSUM_MISMATCH without executing install.py.
    (bundle_dir / "SHA256SUMS").write_text(f"{'a' * 64}  install.py\n", encoding="utf-8", newline="\n")
    p_bad_sum = _run_bootstrap(command, tmp_path, base_env)
    assert p_bad_sum.exit_code == ExitCode.RUNTIME_ERROR
    assert b"CHECKSUM_MISMATCH" in p_bad_sum.stderr
    assert not probe_out.exists(), "Tampered install.py must NEVER be executed"
    assert not curl_marker.exists()

    # Case C: Valid SHA256SUMS succeeds offline without curl and propagates CA/proxy/args cleanly.
    real_sha = _sha256_file(stub_install)
    (bundle_dir / "SHA256SUMS").write_text(f"{real_sha}  install.py\n", encoding="utf-8", newline="\n")
    p_ok = _run_bootstrap((*command, "--ca-bundle", ca_pem.as_posix(), "--dry-run", "--json"), tmp_path, base_env)
    assert p_ok.exit_code == 0, (p_ok.stdout, p_ok.stderr)
    assert not curl_marker.exists(), "install.sh --airgap must NEVER invoke curl"
    assert probe_out.is_file()
    recorded = json.loads(probe_out.read_text(encoding="utf-8"))
    assert "--airgap" in recorded["argv"]
    assert "--dry-run" in recorded["argv"]
    assert "--json" in recorded["argv"]
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "MINDIE_CA_BUNDLE"):
        assert Path(recorded["env"][name]) == ca_pem
    assert recorded["env"]["HTTP_PROXY"] == "http://proxy.example.com:8080"
    assert recorded["env"]["HTTPS_PROXY"] == "http://proxy.example.com:8443"
    assert recorded["env"]["NO_PROXY"] == "127.0.0.1,localhost,.corp.example"
    assert recorded["env"]["MINDIE_OFFLINE"] == "1"


# ---------------------------------------------------------------------------
# 4. install.ps1: Structural, Encoding, HTTPS-only, CA/Proxy, Air-Gap, SHA256SUMS & Stub Skip
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_install_ps1_parses_and_uses_explicit_file_hashing(tmp_path: Path) -> None:
    raw = INSTALL_PS1.read_bytes()
    assert b"\r\n" not in raw, "install.ps1 must use Unix LF line endings (check_lf_eol.py)"
    assert not raw.startswith(b"\xef\xbb\xbf"), "install.ps1 must not contain UTF-8 BOM"

    parser = """
$ErrorActionPreference = 'Stop'
$tokens = $null
$parseErrors = $null
$tree = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:INSTALL_PS1_UNDER_TEST, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw ($parseErrors -join [Environment]::NewLine) }
$commands = @($tree.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.CommandAst]
}, $true) | ForEach-Object { $_.GetCommandName() } | Where-Object { $_ })
ConvertTo-Json -InputObject $commands -Compress
"""
    env = _isolated_env(tmp_path, {"INSTALL_PS1_UNDER_TEST": str(INSTALL_PS1)})
    result = _run_bootstrap((_pwsh(), "-NoProfile", "-NonInteractive", "-Command", parser), tmp_path, env)
    assert result.exit_code == 0, result.stderr
    commands = {name.casefold().split("\\")[-1] for name in json.loads(result.stdout)}
    assert "get-filehash" in commands
    assert commands.isdisjoint({"invoke-expression", "iex"})


@pytest.mark.tier1
def test_install_ps1_help_https_and_bootstrap_checksum(tmp_path: Path) -> None:
    command = (_pwsh(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(INSTALL_PS1))
    env = _isolated_env(tmp_path, {"MINDIE_PYTHON": str(tmp_path / "missing-python")})
    help_result = _run_bootstrap((*command, "--help"), tmp_path, env)
    assert help_result.exit_code == ExitCode.OK
    assert b"usage: install.ps1" in help_result.stdout

    http_result = _run_bootstrap(
        (*command, "--channel-url", "http://example.invalid/release-channel.json"), tmp_path, env,
    )
    assert http_result.exit_code == ExitCode.USAGE_ERROR
    assert b"HTTPS is strictly required" in http_result.stderr

    env["MINDIE_PYTHON"] = sys.executable
    bundle = tmp_path / "bundle with spaces"
    bundle.mkdir()
    installer = bundle / "install.py"
    installer.write_bytes(INSTALL_PY.read_bytes())
    airgap = (*command, "--airgap", "--bundle-dir", str(bundle), "--dry-run", "--json")
    missing = _run_bootstrap(airgap, tmp_path, env)
    assert missing.exit_code == ExitCode.PRECONDITION_DENIED
    assert b"INCOMPLETE_AIRGAP_BUNDLE" in missing.stderr
    assert missing.stdout == b""

    (bundle / "SHA256SUMS").write_text(f"{_sha256_file(installer)}  different.py\n", encoding="utf-8", newline="\n")
    wrong_name = _run_bootstrap(airgap, tmp_path, env)
    assert wrong_name.exit_code == ExitCode.RUNTIME_ERROR
    assert b"missing install.py entry" in wrong_name.stderr
    assert wrong_name.stdout == b""

    (bundle / "SHA256SUMS").write_text(f"{'0' * 64}  install.py\n", encoding="utf-8", newline="\n")
    mismatch = _run_bootstrap(airgap, tmp_path, env)
    assert mismatch.exit_code == ExitCode.RUNTIME_ERROR
    assert b"install.py SHA-256 mismatch" in mismatch.stderr
    assert mismatch.stdout == b""


@pytest.mark.tier1
@pytest.mark.parametrize("shell", ["sh", "pwsh"])
@pytest.mark.parametrize(("damage", "expected_code", "error_code", "message"), [
    ("missing-wheelhouse", ExitCode.PRECONDITION_DENIED, "INCOMPLETE_AIRGAP_BUNDLE", "No wheelhouse found"),
    ("missing-corpora", ExitCode.PRECONDITION_DENIED, "INCOMPLETE_AIRGAP_BUNDLE", "Missing mindie-corpora-"),
    ("bad-wheelhouse-hash", ExitCode.RUNTIME_ERROR, "CHECKSUM_MISMATCH", "Wheelhouse SHA-256 mismatch"),
])
def test_airgap_bootstrap_propagates_real_installer_failure(
    shell: str, damage: str, expected_code: int, error_code: str, message: str, tmp_path: Path,
) -> None:
    if shell == "sh":
        command = (_posix_shell(), INSTALL_SH.as_posix())
    else:
        command = (_pwsh(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(INSTALL_PS1))
    bundle = tmp_path / "离线 bundle"
    bundle.mkdir()
    installer = bundle / "install.py"
    installer.write_bytes(INSTALL_PY.read_bytes())
    sums = [f"{_sha256_file(installer)}  install.py"]
    if damage != "missing-wheelhouse":
        wheelhouse = bundle / "mindie-agent-0.2.0-wheelhouse.tar.gz"
        with tarfile.open(wheelhouse, "w:gz"):
            pass
        sums.append(f"{_sha256_file(wheelhouse)}  {wheelhouse.name}")
        if damage == "bad-wheelhouse-hash":
            wheelhouse.write_bytes(wheelhouse.read_bytes() + b"tampered")
    (bundle / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")

    env = _isolated_env(tmp_path, {
        "MINDIE_PYTHON": Path(sys.executable).as_posix() if shell == "sh" else sys.executable,
        "MINDIE_INSTALL_STANDALONE": "1",
        "MINDIE_RELEASE_BASE_URL": "https://127.0.0.1:1",
    })
    options = ("--skip-corpora",) if damage == "bad-wheelhouse-hash" else ()
    bundle_arg = bundle.as_posix() if shell == "sh" else str(bundle)
    result = _run_bootstrap((*command, "--airgap", "--bundle-dir", bundle_arg, "--json", *options), tmp_path, env)
    assert result.exit_code == expected_code, (result.stdout, result.stderr)
    payload = json.loads(result.stdout)
    assert payload["outcome"] == OutcomeState.FAILED.value
    assert payload["exit_code"] == expected_code
    assert payload["error_code"] == error_code
    assert message in payload["message"]
    assert not (Path(env["MINDIE_DATA_HOME"]) / "runtime" / "pointers.json").exists()
    assert not (Path(env["MINDIE_CONFIG_HOME"]) / "privacy.json").exists()
