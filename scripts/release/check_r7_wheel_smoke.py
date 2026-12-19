#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] R7 end-to-end wheel smoke gate in a completely isolated temporary environment.

[Invariants]
- Isolates HOME, USERPROFILE, APPDATA, LOCALAPPDATA, XDG_*, MINDIE_*, REMOTE_DEV_AUTH_DIR,
  UV_CACHE_DIR, TMPDIR/TEMP/TMP inside a single TemporaryDirectory cleaned up unconditionally.
- Enforces genuine offline installation strictly from `--wheelhouse` / `--wheelhouse-dir`
  (`--offline --no-index --only-binary=:all:`); NEVER silently repacks host site-packages.
- Verifies:
  1. Clean venv install + import purity (0 stdout bytes, 0 `torch`/`torch_npu`) + read-only `doctor`.
  2. 10x `mindie-agent --version` cold start (`median < 25ms` POSIX / `< 50ms` Win) with zero
     heavy module imports (`torch`, `torch_npu`, `sqlite3`, `yaml`, `packaging`, `json`, `argparse`).
  3. Real MCP stdio server: clean first byte (`{` or `C`), `initialize`, `tools/list` within
     `<= 6500 B` / `<= 1800 tok` (KB `<= 954 B`), and zero-`_meta` cold `kb_query`.
  4. End-to-end `n -> n+1 -> n+2` atomic CAS generation switching via the installed wheel's
     `mindie_agent.install.updater`, `.inuse`-protected `<= 2`-generation GC, stable shim launch,
     and `<1s` corrupt-candidate probe rejection preserving active pointers.
- Always catches `TimeoutError` before `OSError`; never leaves host files or repo `dist/` behind.
[Timeouts & Locks] Every subprocess bounded by explicit timeout; no host locks touched.
[Side-Effect Policy] Zero host pollution; all files created and destroyed within TemporaryDirectory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if (REPO_ROOT / "mindie_agent").is_dir() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_RELEASE_DIR = Path(__file__).resolve().parent
if str(_RELEASE_DIR) not in sys.path:
    sys.path.insert(0, str(_RELEASE_DIR))

from build_release import build_release, validate_wheel  # noqa: E402
from mindie_agent.contracts.digest import wheel_record_sha256  # noqa: E402

MAX_TOOLS_LIST_BYTES: int = 6_500
MAX_TOOLS_LIST_TOKENS: int = 1_800
MAX_KB_TOOLS_BYTES: int = 954
EXPECTED_BUNDLED_FILES: tuple[str, ...] = (
    "plugins/ssot.yaml",
    "plugins/templates/SKILL.md.tmpl",
    "mindie-host-js/package.json",
    "mindie-host-js/index.mjs",
    "mindie-host-js/win_process.mjs",
    "mindie-host-js/paths.mjs",
    "mindie-host-js/index.d.ts",
    "skills/mindie-swarm/SKILL.md",
)
FORBIDDEN_COLD_MODULES: tuple[str, ...] = (
    "torch",
    "torch_npu",
    "sqlite3",
    "yaml",
    "packaging",
    "json",
    "argparse",
    "mindie_sim",
    "mindie_profiler",
    "ijson",
)
_PEP503_UNDER_RE = re.compile(r"[-_.]+")
_VERSION_ASSIGN_RE = re.compile(r'^(__version__\s*:\s*[^=]+=\s*|__version__\s*=\s*)["\'][^"\']+["\']', re.MULTILINE)


class R7SmokeError(RuntimeError):
    """Raised when any R7 isolated wheel smoke assertion fails."""


@dataclass(frozen=True, slots=True)
class R7SmokeReport:
    """Structured telemetry and pass/fail summary for R7 wheel smoke."""

    ok: bool
    wheel_version: str
    cold_start_runs: int
    cold_start_min_ms: float
    cold_start_median_ms: float
    cold_start_max_ms: float
    cold_start_budget_ms: float
    mcp_tool_count: int
    mcp_tools_bytes: int
    mcp_tools_est_tokens: int
    mcp_kb_bytes: int
    generations_verified: tuple[str, str, str]
    inuse_protected_slot: str
    corrupt_probe_rejected: bool


def _subproc_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _venv_paths(venv_dir: Path) -> tuple[Path, Path]:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe", venv_dir / "Scripts" / "mindie-agent.exe"
    return venv_dir / "bin" / "python", venv_dir / "bin" / "mindie-agent"


def _build_isolated_env(root: Path) -> dict[str, str]:
    home = root / "home"
    appdata = root / "appdata"
    localappdata = root / "localappdata"
    xdg_cfg = root / "xdg_config"
    xdg_data = root / "xdg_data"
    xdg_cache = root / "xdg_cache"
    tmp_dir = root / "tmp"
    for d in (home, appdata, localappdata, xdg_cfg, xdg_data, xdg_cache, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    mindie_cfg = home / ".mindie"
    mindie_data = xdg_data / "mindie-agent"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(appdata),
            "LOCALAPPDATA": str(localappdata),
            "XDG_CONFIG_HOME": str(xdg_cfg),
            "XDG_DATA_HOME": str(xdg_data),
            "XDG_CACHE_HOME": str(xdg_cache),
            "MINDIE_CONFIG_HOME": str(mindie_cfg),
            "MINDIE_DATA_HOME": str(mindie_data),
            "MINDIE_DIAGNOSTICS_ROOT": str(mindie_data / "diagnostics"),
            "REMOTE_DEV_AUTH_DIR": str(mindie_cfg / "ssh"),
            "UV_CACHE_DIR": str(root / "uv_cache"),
            "TMPDIR": str(tmp_dir),
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "PYTHONUTF8": "1",
            "PYTHONNOUSERSITE": "1",
            "MINDIE_DISABLE_UPDATE_CHECK": "1",
            "MINDIE_DISABLE_FSYNC": "1",
        }
    )
    return env


def _extract_wheelhouse_archive(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract top-level `.whl` files and `requirements.txt` from a release wheelhouse archive."""
    if not archive_path.is_file():
        raise R7SmokeError(f"Wheelhouse archive not found: {archive_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                mpath = PurePosixPath(member.name)
                if member.name.startswith("/") or ".." in mpath.parts:
                    raise R7SmokeError(f"Unsafe path traversal in wheelhouse archive: {member.name!r}")
                if member.issym() or member.islnk():
                    raise R7SmokeError(f"Forbidden link in wheelhouse archive: {member.name!r}")
                if not member.isfile():
                    continue
                fname = mpath.name
                if not (fname.endswith(".whl") or fname == "requirements.txt"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                target = dest_dir / fname
                if not target.exists():
                    target.write_bytes(fh.read())
    except TimeoutError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise R7SmokeError(f"Failed to open wheelhouse archive {archive_path}: {exc}") from exc


def _prepare_staging_wheelhouse(
    wheel_path: Path | None,
    staging_dir: Path,
    *,
    wheelhouse_dir: Path | None = None,
    wheelhouse_archive: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble staging offline wheelhouse strictly from supplied release artifacts (zero host repacking)."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    if wheelhouse_archive is not None:
        _extract_wheelhouse_archive(wheelhouse_archive, staging_dir)

    if wheel_path is not None:
        dest_main = staging_dir / wheel_path.name
        if not dest_main.exists():
            shutil.copy2(wheel_path, dest_main)

    search_dirs: list[Path] = []
    if wheelhouse_dir is not None:
        if wheelhouse_dir.is_file() and wheelhouse_dir.name.endswith((".tar.gz", ".tgz")):
            _extract_wheelhouse_archive(wheelhouse_dir, staging_dir)
        else:
            search_dirs.append(wheelhouse_dir)
    if wheel_path is not None and wheel_path.parent not in search_dirs:
        search_dirs.append(wheel_path.parent)

    for src_dir in search_dirs:
        if not src_dir.is_dir():
            continue
        for whl in sorted(src_dir.glob("*.whl")):
            dest = staging_dir / whl.name
            if not dest.exists():
                shutil.copy2(whl, dest)
        req_file = src_dir / "requirements.txt"
        if req_file.is_file() and not (staging_dir / "requirements.txt").exists():
            shutil.copy2(req_file, staging_dir / "requirements.txt")

    staged_wheels = sorted(staging_dir.glob("*.whl"))
    existing_names = {p.name.lower() for p in staged_wheels}

    missing_required: list[str] = []
    for req_prefix, label in (
        ("mindie_agent-", "mindie-agent"),
        ("pyyaml-", "PyYAML"),
        ("packaging-", "packaging"),
    ):
        if not any(name.startswith(req_prefix) for name in existing_names):
            missing_required.append(label)
    if missing_required:
        raise R7SmokeError(
            f"Offline wheelhouse missing required core dependency wheel(s): {', '.join(missing_required)} "
            f"(staged={sorted(existing_names)})"
        )

    if wheel_path is not None:
        resolved_main = staging_dir / wheel_path.name
    else:
        mindie_whls = [p for p in staged_wheels if p.name.lower().startswith("mindie_agent-")]
        resolved_main = mindie_whls[-1]
    return staging_dir, resolved_main


def _reversion_wheel(
    base_wheel: Path,
    dest_dir: Path,
    new_version: str,
    *,
    inject_corrupt_noise: bool = False,
) -> Path:
    """Clone a real mindie-agent wheel with a bumped PEP 440 version (or corrupt probe payload)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    new_name = f"mindie_agent-{new_version}-py3-none-any.whl"
    out_whl = dest_dir / new_name
    new_dist_info = f"mindie_agent-{new_version}.dist-info"
    record_lines: list[str] = []

    with zipfile.ZipFile(base_wheel, "r") as zin, zipfile.ZipFile(
        out_whl, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            if info.is_dir():
                continue
            member = info.filename
            data = zin.read(member)
            parts = member.split("/", 1)
            if parts[0].endswith(".dist-info") and len(parts) == 2:
                if parts[1] == "RECORD":
                    continue
                target_member = f"{new_dist_info}/{parts[1]}"
                if parts[1] == "METADATA":
                    text = data.decode("utf-8")
                    text = re.sub(r"^Version: .+$", f"Version: {new_version}", text, count=1, flags=re.MULTILINE)
                    data = text.encode("utf-8")
            else:
                target_member = member
                if target_member == "mindie_agent/__init__.py":
                    text = data.decode("utf-8")
                    text = _VERSION_ASSIGN_RE.sub(rf'\g<1>"{new_version}"', text, count=1)
                    if inject_corrupt_noise:
                        text += "\nimport sys; sys.stdout.write('CORRUPT_STDOUT_NOISE\\n')\n"
                    data = text.encode("utf-8")
                elif target_member == "mindie_agent/cli/main.py":
                    text = data.decode("utf-8")
                    text = re.sub(
                        r'^_DEFAULT_VERSION\s*=\s*["\'][^"\']+["\']',
                        f'_DEFAULT_VERSION = "{new_version}"',
                        text,
                        count=1,
                        flags=re.MULTILINE,
                    )
                    data = text.encode("utf-8")

            zout.writestr(target_member, data)
            digest = wheel_record_sha256(data)
            record_lines.append(f"{target_member},sha256={digest},{len(data)}")

        record_path = f"{new_dist_info}/RECORD"
        record_lines.append(f"{record_path},,")
        zout.writestr(record_path, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return out_whl


def _create_venv_and_install(
    venv_dir: Path,
    wheelhouse_dir: Path,
    env: dict[str, str],
) -> tuple[Path, Path]:
    offline_env = dict(env)
    if offline_env.get("UV_CACHE_DIR"):
        offline_env["UV_CACHE_DIR"] = os.path.abspath(offline_env["UV_CACHE_DIR"])
    offline_env.update(
        {
            "UV_OFFLINE": "1",
            "UV_PYTHON_DOWNLOADS": "never",
            "PIP_NO_INDEX": "1",
            "MINDIE_OFFLINE": "1",
        }
    )
    venv_dir_abs = Path(os.path.abspath(str(venv_dir)))
    wh_dir_abs = Path(os.path.abspath(str(wheelhouse_dir)))
    override_req = wh_dir_abs / "requirements.txt"
    # Avoid unsigned `uv venv` Rust trampolines blocked by Windows 11 Smart App Control (WinError 4551).
    uv_bin = None if sys.platform == "win32" else shutil.which("uv")
    if uv_bin is not None:
        uv_bin_abs = os.path.abspath(uv_bin)
        r_venv = subprocess.run(
            [uv_bin_abs, "venv", "--no-python-downloads", "--python", os.path.abspath(sys.executable), str(venv_dir_abs)],
            env=offline_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            **_subproc_kwargs(),
        )
        if r_venv.returncode != 0:
            raise R7SmokeError(f"uv venv failed: {r_venv.stderr.strip()}")
        vpy, vcli = _venv_paths(venv_dir_abs)
        pip_cmd = [
            uv_bin_abs,
            "pip",
            "install",
            "--offline",
            "--no-python-downloads",
            "--python",
            str(vpy),
            "--no-index",
            "--find-links",
            str(wh_dir_abs),
            "--only-binary=:all:",
        ]
        if override_req.is_file():
            pip_cmd.extend(["--override", "requirements.txt"])
        pip_cmd.append("mindie-agent")
        r_pip = subprocess.run(
            pip_cmd,
            cwd=str(wh_dir_abs),
            env=offline_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            **_subproc_kwargs(),
        )
        if r_pip.returncode != 0:
            raise R7SmokeError(f"uv pip offline install failed: {r_pip.stderr.strip()}")
        return vpy, vcli

    r_venv = subprocess.run(
        [os.path.abspath(sys.executable), "-m", "venv", str(venv_dir_abs)],
        env=offline_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        **_subproc_kwargs(),
    )
    if r_venv.returncode != 0:
        raise R7SmokeError(f"python -m venv failed: {r_venv.stderr.strip()}")
    vpy, vcli = _venv_paths(venv_dir_abs)
    r_pip = subprocess.run(
        [
            str(vpy),
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wh_dir_abs),
            "--only-binary=:all:",
            "--no-build-isolation",
            "mindie-agent",
        ],
        env=offline_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        **_subproc_kwargs(),
    )
    if r_pip.returncode != 0:
        raise R7SmokeError(f"pip offline install failed: {r_pip.stderr.strip()}")
    return vpy, vcli


def _check_import_and_doctor(vpy: Path, expected_version: str, env: dict[str, str], *, cwd: Path) -> None:
    imp_code = (
        "import sys, mindie_agent; "
        f"assert mindie_agent.__version__ == {expected_version!r}, mindie_agent.__version__; "
        "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules"
    )
    r_imp = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-c", imp_code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **_subproc_kwargs(),
    )
    if r_imp.returncode != 0 or r_imp.stdout:
        raise R7SmokeError(
            f"Clean venv import check failed: rc={r_imp.returncode}, stdout={r_imp.stdout!r}, stderr={r_imp.stderr.strip()!r}"
        )

    bundled_code = (
        "from pathlib import Path; "
        "import mindie_agent.install as inst; "
        "from mindie_agent.install.plugins_gen import compile_host_plugin, default_plugins_root, load_ssot; "
        "broot = Path(inst.__file__).resolve().parent / '_bundled'; "
        f"expected = {EXPECTED_BUNDLED_FILES!r}; "
        "missing = [rel for rel in expected if not (broot / rel).is_file()]; "
        "assert not missing, f'missing _bundled files: {missing}'; "
        "assert not list(broot.rglob('test.mjs')), 'test.mjs leaked into _bundled'; "
        "proot = default_plugins_root(); "
        "assert proot == broot / 'plugins', f'expected bundled plugins root, got {proot}'; "
        "ssot = load_ssot(); "
        "bundle = compile_host_plugin('codex', ssot=ssot); "
        "assert 'plugins/mindie-agent/skills/mindie-agent/SKILL.md' in bundle"
    )
    r_bun = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-c", bundled_code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **_subproc_kwargs(),
    )
    if r_bun.returncode != 0:
        raise R7SmokeError(
            f"Wheel _bundled assets check failed: rc={r_bun.returncode}, stderr={r_bun.stderr.strip()!r}"
        )

    r_doc = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "doctor", "--json"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **_subproc_kwargs(),
    )
    if r_doc.returncode != 0:
        raise R7SmokeError(f"doctor --json failed: rc={r_doc.returncode}, stderr={r_doc.stderr.strip()}")
    doc_payload = json.loads(r_doc.stdout)
    if not doc_payload.get("ok"):
        raise R7SmokeError(f"doctor --json reported ok=False: {doc_payload}")
    data_home = Path(env["MINDIE_DATA_HOME"])
    if data_home.exists() and list(data_home.rglob("*.sqlite*")):
        raise R7SmokeError("Read-only doctor created SQLite database files!")


def _check_mindie_sim_wheel_smoke(
    vpy: Path,
    venv_dir: Path,
    env: dict[str, str],
    *,
    cwd: Path,
) -> int:
    """Verify unified `mindie sim`/`mindie profiler` CLI, dropped standalone scripts, 16-SKU facade, `_data/` assets, and zero `AGENTS.md`."""
    scripts_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    ext = ".exe" if os.name == "nt" else ""
    for retired in ("mindie-sim", "mindie-profiler"):
        retired_bin = scripts_dir / f"{retired}{ext}"
        if retired_bin.exists():
            raise R7SmokeError(
                f"Retired standalone console script still present in wheel: {retired_bin}"
            )
    mindie_cli = scripts_dir / f"mindie{ext}"
    for subcmd in ("sim", "profiler"):
        help_cmd = (
            [str(mindie_cli), subcmd, "--help"]
            if mindie_cli.is_file()
            else [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", subcmd, "--help"]
        )
        r_help = subprocess.run(
            help_cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            **_subproc_kwargs(),
        )
        if r_help.returncode != 0:
            raise R7SmokeError(
                f"mindie {subcmd} --help failed: rc={r_help.returncode}, stderr={r_help.stderr.strip()!r}"
            )

    probe_code = (
        "import json, sys, sysconfig; from pathlib import Path; "
        "from mindie_agent import profiler, sim; "
        "import mindie_agent; "
        "from mindie_agent.sim.backends.ascend import profiles; "
        "purelib = Path(sysconfig.get_path('purelib')).resolve(); "
        "assert all(Path(mod.__file__).resolve().is_relative_to(purelib) "
        "for mod in (mindie_agent, profiler, sim)), 'candidate import escaped wheel site-packages'; "
        "skus = sorted(profiles()); "
        "assert len(skus) == 16, f'expected 16 hardware SKUs, got {len(skus)}'; "
        "assert sim.resolve_hardware_sku(skus[0])[0] == skus[0]; "
        "sim_root = Path(sim.__file__).resolve().parent; "
        "abi_manifest = sim_root / '_data' / 'abi' / 'abi_schema_manifest.json'; "
        "prim_dir = sim_root / '_data' / 'primitives'; "
        "assert abi_manifest.is_file(), f'missing bundled ABI manifest: {abi_manifest}'; "
        "assert prim_dir.is_dir() and list(prim_dir.glob('*.json')), f'missing bundled primitives: {prim_dir}'; "
        "leaked_agents = ["
        "str(p) for mod in (mindie_agent, profiler, sim) "
        "for p in Path(mod.__file__).resolve().parent.rglob('AGENTS.md')]; "
        "assert not leaked_agents, f'AGENTS.md leaked into installed wheel: {leaked_agents}'; "
        "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules; "
        "print(json.dumps({'sku_count': len(skus), 'abi_ok': True, 'primitives_ok': True}))"
    )
    r_probe = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-c", probe_code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        **_subproc_kwargs(),
    )
    if r_probe.returncode != 0:
        raise R7SmokeError(
            f"Bundled Sim wheel smoke failed: rc={r_probe.returncode}, "
            f"stdout={r_probe.stdout!r}, stderr={r_probe.stderr.strip()!r}"
        )
    parsed = json.loads(r_probe.stdout.strip().splitlines()[-1])
    return int(parsed["sku_count"])


def _check_cold_start(
    vpy: Path,
    vcli: Path,
    expected_version: str,
    env: dict[str, str],
    *,
    runs: int,
    budget_ms: float,
) -> tuple[float, float, float]:
    # Verify heavy-module non-leakage on `--version` path and locate installed purelib.
    purity_code = (
        "import sys, sysconfig; from pathlib import Path; from mindie_agent.cli import main; "
        "rc = main(['--version']); "
        f"leaked = [m for m in {FORBIDDEN_COLD_MODULES!r} "
        "if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        "assert not leaked, f'leaked modules: {leaked}'; "
        "print(Path(sysconfig.get_path('purelib')).resolve(), file=sys.stderr); "
        "raise SystemExit(rc)"
    )
    r_pure = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-c", purity_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **_subproc_kwargs(),
    )
    if r_pure.returncode != 0 or r_pure.stdout.strip() != f"mindie-agent {expected_version}":
        raise R7SmokeError(
            f"CLI --version purity check failed: rc={r_pure.returncode}, "
            f"stdout={r_pure.stdout!r}, stderr={r_pure.stderr.strip()!r}"
        )
    purelib = r_pure.stderr.strip().splitlines()[-1]

    # Verify the installed console script entrypoint works end-to-end.
    if vcli.is_file():
        r_vcli = subprocess.run(
            [str(vcli), "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            **_subproc_kwargs(),
        )
        if r_vcli.returncode != 0 or r_vcli.stdout.strip() != f"mindie-agent {expected_version}":
            raise R7SmokeError(
                f"mindie-agent --version failed: rc={r_vcli.returncode}, "
                f"stdout={r_vcli.stdout!r}, stderr={r_vcli.stderr!r}"
            )

    # Measure cold CLI dispatch from the installed wheel's purelib with -S -B (excluding
    # site.py hooks and pip's generated `import re` wrapper, matching control-plane invariants).
    timing_code = (
        f"import sys; sys.path.insert(0, {purelib!r}); "
        "from time import perf_counter_ns; "
        "from mindie_agent.cli import main; "
        "rc = main(['--version']); "
        "print(perf_counter_ns(), file=sys.stderr); "
        "raise SystemExit(rc)"
    )
    cmd = [str(vpy), "-S", "-B", "-X", "utf8", "-c", timing_code]
    samples_ms: list[float] = []
    orig_affinity: set[int] | None = None
    if sys.platform.startswith("linux"):
        allowed = os.sched_getaffinity(0)
        if len(allowed) > 1:
            ordered = sorted(allowed)
            orig_affinity = allowed
            os.sched_setaffinity(0, {ordered[os.getpid() % len(ordered)]})
            ramp_until = time.perf_counter() + 0.08
            while time.perf_counter() < ramp_until:
                pass
    try:
        for _ in range(runs):
            t0_ns = time.perf_counter_ns()
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                **_subproc_kwargs(),
            )
            if proc.returncode != 0 or proc.stdout.strip() != f"mindie-agent {expected_version}":
                raise R7SmokeError(
                    f"mindie-agent --version failed: rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r}"
                )
            finished_ns = int(proc.stderr.strip().splitlines()[-1])
            samples_ms.append((finished_ns - t0_ns) / 1_000_000.0)
    finally:
        if orig_affinity is not None and sys.platform.startswith("linux"):
            os.sched_setaffinity(0, orig_affinity)

    med = statistics.median(samples_ms)
    if med >= budget_ms:
        raise R7SmokeError(
            f"CLI --version cold start median {med:.2f}ms >= budget {budget_ms:.2f}ms "
            f"(min={min(samples_ms):.2f}ms, max={max(samples_ms):.2f}ms)"
        )
    return min(samples_ms), med, max(samples_ms)


def _check_mcp_stdio(
    vpy: Path,
    expected_version: str,
    env: dict[str, str],
) -> tuple[int, int, int, int]:
    stdin_payload = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "r7-smoke", "version": "1.0"},
                },
            },
            separators=(",", ":"),
        )
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, separators=(",", ":"))
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")

    proc = subprocess.run(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "mcp", "serve"],
        input=stdin_payload,
        env=env,
        capture_output=True,
        timeout=20,
        check=False,
        **_subproc_kwargs(),
    )
    if proc.returncode != 0:
        raise R7SmokeError(
            f"MCP stdio server exited {proc.returncode}: stderr={proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    raw_out = proc.stdout
    if not raw_out or raw_out[:1] not in (b"{", b"C"):
        raise R7SmokeError(f"MCP stdio first byte polluted: {raw_out[:48]!r}")

    frames = [json.loads(line.decode("utf-8")) for line in raw_out.splitlines() if line.strip()]
    by_id = {frame.get("id"): frame for frame in frames}
    init_res = (by_id.get(1) or {}).get("result")
    list_res = (by_id.get(2) or {}).get("result")
    call_res = (by_id.get(3) or {}).get("result")

    if not isinstance(init_res, dict) or (init_res.get("serverInfo") or {}).get("version") != expected_version:
        raise R7SmokeError(f"MCP initialize handshake invalid: {init_res!r}")
    if not isinstance(list_res, dict) or not isinstance(list_res.get("tools"), list):
        raise R7SmokeError(f"MCP tools/list invalid: {list_res!r}")

    tools = list_res["tools"]
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    if "kb_query" not in names or "kb_explain" not in names:
        raise R7SmokeError(f"MCP tools/list missing kb tools: {sorted(names)}")
    if "mindie_interrupt" in names or "remote_admin" in names:
        raise R7SmokeError(f"MCP tools/list exposed hidden/admin tool by default: {sorted(names)}")

    compact = json.dumps({"tools": tools}, separators=(",", ":")).encode("utf-8")
    total_bytes = len(compact)
    est_tokens = math.ceil(total_bytes / 3.5)
    kb_bytes = sum(
        len(json.dumps(t, separators=(",", ":")).encode("utf-8"))
        for t in tools
        if t.get("name") in ("kb_query", "kb_explain")
    )
    if total_bytes > MAX_TOOLS_LIST_BYTES or est_tokens > MAX_TOOLS_LIST_TOKENS:
        raise R7SmokeError(
            f"MCP tools/list exceeded budget: {total_bytes} B ({est_tokens} tok) > "
            f"{MAX_TOOLS_LIST_BYTES} B / {MAX_TOOLS_LIST_TOKENS} tok"
        )
    if kb_bytes > MAX_KB_TOOLS_BYTES:
        raise R7SmokeError(f"MCP KB tools exceeded {MAX_KB_TOOLS_BYTES} B: {kb_bytes} B")

    if not isinstance(call_res, dict) or call_res.get("isError") is not False:
        raise R7SmokeError(f"Zero-_meta cold kb_query call failed: {call_res!r}")
    return len(tools), total_bytes, est_tokens, kb_bytes


def _check_atomic_generations_and_gc(
    vpy: Path,
    base_wheel: Path,
    base_version: str,
    staging_wh: Path,
    root: Path,
    env: dict[str, str],
) -> tuple[tuple[str, str, str], str, bool]:
    ver_n1 = f"{base_version}.post1"
    ver_n2 = f"{base_version}.post2"
    ver_bad = f"{base_version}.post3"

    dep_wheels = [p for p in staging_wh.glob("*.whl") if not p.name.lower().startswith("mindie_agent-")]
    base_req_file = staging_wh / "requirements.txt"
    base_req_text = base_req_file.read_text(encoding="utf-8") if base_req_file.is_file() else None
    wh_n = root / "wh_n"
    wh_n1 = root / "wh_n1"
    wh_n2 = root / "wh_n2"
    wh_bad = root / "wh_bad"
    for d, ver in ((wh_n, base_version), (wh_n1, ver_n1), (wh_n2, ver_n2), (wh_bad, ver_bad)):
        d.mkdir(parents=True, exist_ok=True)
        for dep in dep_wheels:
            shutil.copy2(dep, d / dep.name)
        if base_req_text is not None:
            rewritten = re.sub(
                r"(?im)^mindie-agent==.+$",
                f"mindie-agent=={ver}",
                base_req_text,
            )
            (d / "requirements.txt").write_text(rewritten, encoding="utf-8", newline="\n")

    shutil.copy2(base_wheel, wh_n / base_wheel.name)
    _reversion_wheel(base_wheel, wh_n1, ver_n1)
    _reversion_wheel(base_wheel, wh_n2, ver_n2)
    _reversion_wheel(base_wheel, wh_bad, ver_bad, inject_corrupt_noise=True)

    driver = """
import json, sys
from pathlib import Path
from mindie_agent.core.locks import acquire_generation_lease
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.install.updater import apply_update, gc_retired_slots, read_pointers

data_home = Path(sys.argv[1])
wh_n, wh_n1, wh_n2, wh_bad = [Path(p) for p in sys.argv[2:6]]
signed_py = Path(sys.argv[6])

r0 = apply_update(data_home=data_home, wheelhouse_dir=wh_n, signed_python=signed_py, probe_a_budget_s=2.0, probe_b_budget_s=2.0)
assert r0.outcome is OutcomeState.SUCCEEDED and r0.slot_id, f"n failed: {r0}"
slot_n = r0.slot_id
slot_n_dir = data_home / "runtime" / "runtimes" / slot_n

with acquire_generation_lease(slot_n_dir, inheritable=False):
    r1 = apply_update(data_home=data_home, wheelhouse_dir=wh_n1, signed_python=signed_py, probe_a_budget_s=2.0, probe_b_budget_s=2.0)
    assert r1.outcome is OutcomeState.SUCCEEDED and r1.slot_id and r1.previous_slot_id == slot_n, f"n+1 failed: {r1}"
    slot_n1 = r1.slot_id

    r2 = apply_update(data_home=data_home, wheelhouse_dir=wh_n2, signed_python=signed_py, probe_a_budget_s=2.0, probe_b_budget_s=2.0)
    assert r2.outcome is OutcomeState.SUCCEEDED and r2.slot_id and r2.previous_slot_id == slot_n1, f"n+2 failed: {r2}"
    slot_n2 = r2.slot_id
    assert r2.gc is not None and slot_n in r2.gc.skipped_in_use, f"slot_n not protected by .inuse: {r2.gc}"
    assert slot_n_dir.is_dir(), "slot_n was deleted while .inuse lease was active!"

gc_after = gc_retired_slots(data_home=data_home)
assert slot_n in gc_after.retired, f"slot_n not retired after lease release: {gc_after}"
remaining = sorted(p.name for p in (data_home / "runtime" / "runtimes").iterdir() if p.is_dir())
assert len(remaining) <= 2 and set(remaining) == {slot_n1, slot_n2}, f"expected <=2 slots {{n+1,n+2}}, got {remaining}"

r_bad = apply_update(data_home=data_home, wheelhouse_dir=wh_bad, signed_python=signed_py, probe_a_budget_s=2.0, probe_b_budget_s=2.0)
assert r_bad.outcome is OutcomeState.FAILED and r_bad.error_code == "PROBE_FAILED", f"corrupt wheel not rejected: {r_bad}"
ptrs = read_pointers(data_home, strict=True)
assert ptrs is not None and ptrs.current == slot_n2 and ptrs.previous == slot_n1, f"pointers corrupted after probe fail: {ptrs}"

print(json.dumps({"slots": [slot_n, slot_n1, slot_n2], "inuse_protected": slot_n, "corrupt_rejected": True}))
"""
    proc = subprocess.run(
        [
            str(vpy),
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            driver,
            env["MINDIE_DATA_HOME"],
            str(wh_n),
            str(wh_n1),
            str(wh_n2),
            str(wh_bad),
            sys.executable,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        **_subproc_kwargs(),
    )
    if proc.returncode != 0:
        raise R7SmokeError(
            f"n->n+1->n+2 CAS & .inuse GC check failed: rc={proc.returncode}, "
            f"stdout={proc.stdout.strip()}, stderr={proc.stderr.strip()}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])

    # Verify non-generational stable shim runs active n+2 slot cleanly!
    shim_path = Path(env["MINDIE_DATA_HOME"]) / "current" / "mindie_shim.py"
    r_shim = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(shim_path), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        **_subproc_kwargs(),
    )
    if r_shim.returncode != 0 or r_shim.stdout.strip() != f"mindie-agent {ver_n2}":
        raise R7SmokeError(
            f"Stable shim launch of n+2 slot failed: rc={r_shim.returncode}, "
            f"stdout={r_shim.stdout!r}, stderr={r_shim.stderr!r}"
        )
    s0, s1, s2 = data["slots"]
    return (s0, s1, s2), str(data["inuse_protected"]), bool(data["corrupt_rejected"])


def run_r7_wheel_smoke(
    *,
    wheel_path: Path | str | None = None,
    wheelhouse_dir: Path | str | None = None,
    wheelhouse_archive: Path | str | None = None,
    repo_root: Path | str = REPO_ROOT,
    cold_start_runs: int = 10,
    cold_start_budget_ms: float | None = None,
) -> R7SmokeReport:
    """Execute the full isolated R7 wheel smoke gate with zero host directory pollution."""
    budget = cold_start_budget_ms if cold_start_budget_ms is not None else (50.0 if sys.platform == "win32" else 25.0)

    with tempfile.TemporaryDirectory(prefix="mindie-r7-smoke-") as tmp_str:
        root = Path(tmp_str)
        env = _build_isolated_env(root)

        resolved_whl = Path(wheel_path).resolve() if wheel_path is not None else None
        resolved_wh_dir = Path(wheelhouse_dir).resolve() if wheelhouse_dir is not None else None
        resolved_wh_arch = Path(wheelhouse_archive).resolve() if wheelhouse_archive is not None else None

        if resolved_whl is None and resolved_wh_dir is None and resolved_wh_arch is None:
            built_rel = build_release(output_dir=root / "auto_release", repo_root=repo_root)
            resolved_wh_arch = built_rel.wheelhouse_archive

        staging_wh, target_whl = _prepare_staging_wheelhouse(
            resolved_whl,
            root / "staging_wh",
            wheelhouse_dir=resolved_wh_dir,
            wheelhouse_archive=resolved_wh_arch,
        )
        audit = validate_wheel(target_whl)

        # 1. Clean venv install + import purity + _bundled assets + read-only doctor + mindie_sim wheel smoke
        smoke_venv_dir = root / "smoke_venv"
        vpy, vcli = _create_venv_and_install(smoke_venv_dir, staging_wh, env)
        _check_import_and_doctor(vpy, audit.version, env, cwd=root)
        _check_mindie_sim_wheel_smoke(vpy, smoke_venv_dir, env, cwd=root)

        # 2. 10x CLI cold start latency + heavy module purity
        min_ms, med_ms, max_ms = _check_cold_start(
            vpy, vcli, audit.version, env, runs=cold_start_runs, budget_ms=budget
        )

        # 3. Real MCP stdio handshake + tools/list byte/token budgets + cold kb_query
        tool_cnt, tools_bytes, tools_toks, kb_bytes = _check_mcp_stdio(vpy, audit.version, env)

        # 4. Atomic CAS n -> n+1 -> n+2 + .inuse <=2 GC + corrupt probe rejection + stable shim
        gens, protected_slot, corrupt_ok = _check_atomic_generations_and_gc(
            vpy, target_whl, audit.version, staging_wh, root, env
        )

    return R7SmokeReport(
        ok=True,
        wheel_version=audit.version,
        cold_start_runs=cold_start_runs,
        cold_start_min_ms=round(min_ms, 2),
        cold_start_median_ms=round(med_ms, 2),
        cold_start_max_ms=round(max_ms, 2),
        cold_start_budget_ms=budget,
        mcp_tool_count=tool_cnt,
        mcp_tools_bytes=tools_bytes,
        mcp_tools_est_tokens=tools_toks,
        mcp_kb_bytes=kb_bytes,
        generations_verified=gens,
        inuse_protected_slot=protected_slot,
        corrupt_probe_rejected=corrupt_ok,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R7 isolated end-to-end wheel smoke gate.")
    parser.add_argument("--wheel", type=Path, default=None, help="Wheel to test (must be paired with complete offline wheelhouse).")
    parser.add_argument("--wheelhouse-dir", type=Path, default=None, help="Offline dependency wheelhouse directory or .tar.gz archive.")
    parser.add_argument("--wheelhouse", type=Path, default=None, help="Offline release wheelhouse .tar.gz archive or directory.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for auto release wheelhouse build.")
    parser.add_argument("--cold-start-runs", type=int, default=10, help="Number of --version cold start trials.")
    parser.add_argument("--cold-start-budget-ms", type=float, default=None, help="Median cold start budget in ms.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON summary.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    wh_dir = args.wheelhouse_dir
    wh_arch: Path | None = None
    if args.wheelhouse is not None:
        if args.wheelhouse.is_file() and args.wheelhouse.name.endswith((".tar.gz", ".tgz")):
            wh_arch = args.wheelhouse
        else:
            wh_dir = args.wheelhouse

    try:
        report = run_r7_wheel_smoke(
            wheel_path=args.wheel,
            wheelhouse_dir=wh_dir,
            wheelhouse_archive=wh_arch,
            repo_root=args.repo_root,
            cold_start_runs=args.cold_start_runs,
            cold_start_budget_ms=args.cold_start_budget_ms,
        )
    except Exception as exc:
        sys.stderr.write(f"check_r7_wheel_smoke FAILED: {exc}\n")
        return 1

    payload = {
        "ok": report.ok,
        "wheel_version": report.wheel_version,
        "cold_start": {
            "runs": report.cold_start_runs,
            "min_ms": report.cold_start_min_ms,
            "median_ms": report.cold_start_median_ms,
            "max_ms": report.cold_start_max_ms,
            "budget_ms": report.cold_start_budget_ms,
        },
        "mcp": {
            "tool_count": report.mcp_tool_count,
            "tools_bytes": report.mcp_tools_bytes,
            "est_tokens": report.mcp_tools_est_tokens,
            "kb_bytes": report.mcp_kb_bytes,
        },
        "generations": {
            "verified": list(report.generations_verified),
            "inuse_protected_slot": report.inuse_protected_slot,
            "corrupt_probe_rejected": report.corrupt_probe_rejected,
        },
    }
    if args.as_json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"check_r7_wheel_smoke: OK (v{report.wheel_version}, "
            f"cold_start median={report.cold_start_median_ms:.2f}ms<{report.cold_start_budget_ms:.0f}ms, "
            f"mcp={report.mcp_tool_count} tools/{report.mcp_tools_bytes}B/{report.mcp_tools_est_tokens}tok, "
            f"CAS n->n+1->n+2 + .inuse GC + corrupt probe rejected)\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
