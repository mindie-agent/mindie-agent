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

"""[Role] Cross-platform 4-machine / 8-host isolated verification CLI for MindIE-Agent wheels.

[Invariants]
- Zero third-party dependencies: pure Python 3.11+ standard library only.
- Isolates HOME, USERPROFILE, APPDATA, LOCALAPPDATA, XDG_*, MINDIE_*, REMOTE_DEV_AUTH_DIR,
  UV_CACHE_DIR, PIP_CACHE_DIR, host config homes, and TMPDIR/TEMP/TMP inside a dedicated
  temporary directory honoring TMPDIR; cleans up unconditionally in `finally:` unless `--keep-temp`.
- `--dry-run` performs zero disk writes and zero system mutations while validating the full
  verification plan for `mac`, `wsl2`, `win11`, or `ascend`.
- Never calls raw `os.kill(pid, 0)`; uses `CREATE_NO_WINDOW` on Windows subprocesses; always
  handles `except TimeoutError: raise` before `except OSError:`.
- Ascend HostQueue checks ALWAYS pass an explicit isolated `--host-state-dir` and never touch
  `/tmp/mindie-hostqueue` or `/var/tmp/mindie-coord/v2`.
[Timeouts & Locks] Every subprocess call carries an explicit bounded timeout; no host locks touched.
[Side-Effect Policy] Zero host config pollution; all temporary artifacts live inside the isolated
temp root and are removed in `finally:` unless `--keep-temp` is explicitly passed.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION: str = "mindie-host-surface-verify/1"
PROFILES: tuple[str, ...] = ("mac", "wsl2", "win11", "ascend")
PROFILE_HOSTS: dict[str, tuple[str, ...]] = {
    "mac": ("codex", "dsh", "cc", "agy", "oc", "kimi"),
    "wsl2": ("codex", "cc", "oc", "kimi", "omp", "dsh", "agy"),
    "win11": ("wb", "codex", "cc", "omp", "agy"),
    "ascend": ("codex", "dsh", "cc", "oc"),
}
HOST_DISPLAY_NAMES: dict[str, str] = {
    "codex": "Codex CLI",
    "cc": "Claude Code",
    "agy": "Antigravity",
    "dsh": "DeepSeek Shell (DSH)",
    "kimi": "Kimi CLI",
    "wb": "WorkBuddy",
    "oc": "OpenCode",
    "omp": "Oh-My-Pi (OMP)",
    "zcode": "ZCode",
}

EXPECTED_MCP_TOOL_COUNT: int = 11
MAX_TOOLS_LIST_BYTES: int = 6_500
MAX_TOOLS_LIST_TOKENS: int = 1_800
MAX_KB_TOOLS_BYTES: int = 954
MAX_WHEEL_BYTES: int = 50 * 1024 * 1024  # 50 MiB compressed ceiling (Layout S1 single wheel)
MAX_WHEEL_UNPACKED_BYTES: int = 200 * 1024 * 1024  # 200 MiB unpacked ceiling (Layout S1 single wheel)
EXPECTED_CORPORA_UNITS: int = 506
FORBIDDEN_STATE_DIRS: frozenset[str] = frozenset({"/tmp/mindie-hostqueue", "/var/tmp/mindie-coord/v2"})

_PEP503_UNDER_RE = re.compile(r"[-_.]+")
_VERSION_RE = re.compile(r"^mindie-agent\s+(\S+)$")

StatusKind = Literal["pass", "fail", "skipped", "dry_run"]
RunnerFn = Callable[..., subprocess.CompletedProcess[bytes]]


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Single verification step outcome."""

    name: str
    status: StatusKind
    duration_ms: float
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "summary": self.summary,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class VerifyConfig:
    """Parsed CLI options governing a host-surface verification run."""

    profile: str
    wheel: Path
    corpora: Path | None = None
    remote_host: str | None = None
    container_name: str | None = None
    wheelhouse_dir: Path | None = None
    machines_file: Path | None = None
    host_state_dir: str | None = None
    cold_start_runs: int = 5
    cold_start_budget_ms: float | None = None
    dry_run: bool = False
    keep_temp: bool = False
    as_json: bool = False


def _subproc_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _default_run_cmd(
    argv: Sequence[str],
    *,
    env: dict[str, str],
    input_bytes: bytes | None = None,
    cwd: Path | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            list(argv),
            input=input_bytes,
            cwd=cwd,
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
            **_subproc_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(argv[:4])}") from exc


def _venv_paths(venv_dir: Path) -> tuple[Path, Path]:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe", venv_dir / "Scripts" / "mindie-agent.exe"
    return venv_dir / "bin" / "python", venv_dir / "bin" / "mindie-agent"


def _default_cold_start_budget_ms(profile: str) -> float:
    if profile == "win11" or sys.platform == "win32":
        return 50.0
    return 25.0


def _build_isolated_env(
    root: Path,
    *,
    machines_file: Path | None = None,
) -> dict[str, str]:
    """Create isolated directories under `root` and return a zero-host-pollution environment."""
    home = root / "home"
    appdata = root / "appdata"
    localappdata = root / "localappdata"
    xdg_cfg = root / "xdg_config"
    xdg_data = root / "xdg_data"
    xdg_cache = root / "xdg_cache"
    tmp_dir = root / "tmp"
    uv_cache = root / "uv_cache"
    pip_cache = root / "pip_cache"
    for directory in (
        home,
        appdata,
        localappdata,
        xdg_cfg,
        xdg_data,
        xdg_cache,
        tmp_dir,
        uv_cache,
        pip_cache,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    mindie_cfg = home / ".mindie"
    mindie_data = xdg_data / "mindie-agent"
    if machines_file is not None and machines_file.is_file():
        mindie_cfg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(machines_file, mindie_cfg / "machines.json")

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
            "CODEX_HOME": str(home / ".codex"),
            "CLAUDE_CONFIG_DIR": str(home / ".claude"),
            "AGY_CONFIG_DIR": str(home / ".gemini" / "antigravity"),
            "DSH_HOME": str(home / ".dsh"),
            "DSH_CONFIG_DIR": str(home / ".dsh"),
            "KIMI_HOME": str(home / ".kimi"),
            "WORKBUDDY_HOME": str(home / ".workbuddy"),
            "OPENCODE_CONFIG_DIR": str(xdg_cfg / "opencode"),
            "OMP_HOME": str(home / ".omp"),
            "UV_CACHE_DIR": str(uv_cache),
            "PIP_CACHE_DIR": str(pip_cache),
            "TMPDIR": str(tmp_dir),
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MINDIE_DISABLE_UPDATE_CHECK": "1",
            "MINDIE_DISABLE_FSYNC": "1",
        }
    )
    return env


def _snapshot_tree(roots: Sequence[Path]) -> set[str]:
    entries: set[str] = set()
    for base in roots:
        if not base.exists():
            continue
        entries.add(str(base))
        for item in base.rglob("*"):
            entries.add(str(item))
    return entries


def _repack_installed_distribution(dist_name: str, out_dir: Path) -> Path | None:
    """Offline helper: repack installed PyYAML/packaging into a wheel if absent in wheelhouse."""
    try:
        dist = importlib_metadata.distribution(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    files = list(dist.files or [])
    if not files:
        return None
    tag = "py3-none-any"
    for rel in files:
        if str(rel).endswith("/WHEEL"):
            try:
                for line in rel.read_text(encoding="utf-8").splitlines():
                    if line.startswith("Tag:"):
                        tag = line.split(":", 1)[1].strip()
                        break
            except TimeoutError:
                raise
            except OSError:
                tag = "py3-none-any"
            break
    norm_name = _PEP503_UNDER_RE.sub("_", dist.metadata["Name"]).lower()
    whl_path = out_dir / f"{norm_name}-{dist.version}-{tag}.whl"
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            src = Path(rel.locate())
            if src.is_file():
                zf.write(src, arcname=rel.as_posix())
    return whl_path


def _prepare_staging_wheelhouse(
    wheel: Path,
    staging_dir: Path,
    *,
    wheelhouse_dir: Path | None = None,
) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wheel, staging_dir / wheel.name)
    search_dirs: list[Path] = []
    if wheelhouse_dir is not None:
        search_dirs.append(wheelhouse_dir)
    if wheel.parent not in search_dirs:
        search_dirs.append(wheel.parent)

    for src_dir in search_dirs:
        if not src_dir.is_dir():
            continue
        for candidate in sorted(src_dir.glob("*.whl")):
            dest = staging_dir / candidate.name
            if not dest.exists():
                shutil.copy2(candidate, dest)

    existing = {p.name.lower() for p in staging_dir.glob("*.whl")}
    for dep in ("PyYAML", "packaging"):
        prefix = dep.lower() + "-"
        if not any(name.startswith(prefix) for name in existing):
            repacked = _repack_installed_distribution(dep, staging_dir)
            if repacked is not None:
                existing.add(repacked.name.lower())
    return staging_dir


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    return data.decode("utf-8", errors="replace")


def _extract_last_json_object(raw_stdout: str) -> dict[str, Any]:
    text = raw_stdout.strip()
    if not text:
        raise ValueError("empty stdout")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            parsed = json.loads(line_s)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"no JSON object found in stdout: {text[:120]!r}")


def _check_wheel_install(
    cfg: VerifyConfig,
    root: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> tuple[CheckResult, Path, Path]:
    t0 = time.perf_counter()
    venv_dir = root / "venv"
    vpy, vcli = _venv_paths(venv_dir)
    if not cfg.wheel.is_file():
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Wheel file does not exist: {cfg.wheel}",
                details={"wheel": str(cfg.wheel)},
            ),
            vpy,
            vcli,
        )

    wheel_bytes = cfg.wheel.stat().st_size
    if wheel_bytes >= MAX_WHEEL_BYTES:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Wheel exceeds 50 MiB ceiling ({wheel_bytes} B >= {MAX_WHEEL_BYTES} B)",
                details={"wheel_bytes": wheel_bytes, "max_bytes": MAX_WHEEL_BYTES},
            ),
            vpy,
            vcli,
        )

    unpacked_bytes: int | None = None
    try:
        with zipfile.ZipFile(cfg.wheel, "r") as zf:
            unpacked_bytes = sum(info.file_size for info in zf.infolist())
    except TimeoutError:
        raise
    except (zipfile.BadZipFile, OSError):
        unpacked_bytes = None
    if unpacked_bytes is not None and unpacked_bytes >= MAX_WHEEL_UNPACKED_BYTES:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=(
                    f"Wheel unpacked size exceeds 200 MiB ceiling "
                    f"({unpacked_bytes} B >= {MAX_WHEEL_UNPACKED_BYTES} B)"
                ),
                details={
                    "wheel_bytes": wheel_bytes,
                    "unpacked_bytes": unpacked_bytes,
                    "max_unpacked_bytes": MAX_WHEEL_UNPACKED_BYTES,
                },
            ),
            vpy,
            vcli,
        )

    staging_wh = _prepare_staging_wheelhouse(
        cfg.wheel, root / "wheelhouse", wheelhouse_dir=cfg.wheelhouse_dir
    )
    # Avoid unsigned `uv venv` Rust trampolines blocked by Windows 11 Smart App Control (WinError 4551).
    uv_bin = None if sys.platform == "win32" else shutil.which("uv")
    if uv_bin is not None:
        r_venv = run_cmd([uv_bin, "venv", "--python", sys.executable, str(venv_dir)], env=env, timeout=60.0)
        if r_venv.returncode != 0:
            return (
                CheckResult(
                    name="wheel_install",
                    status="fail",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"uv venv failed (rc={r_venv.returncode})",
                    details={"stderr": _decode(r_venv.stderr).strip()[:300]},
                ),
                vpy,
                vcli,
            )
        r_pip = run_cmd(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(vpy),
                "--no-index",
                "--find-links",
                str(staging_wh),
                "mindie-agent",
            ],
            env=env,
            timeout=90.0,
        )
    else:
        r_venv = run_cmd([sys.executable, "-m", "venv", str(venv_dir)], env=env, timeout=60.0)
        if r_venv.returncode != 0:
            return (
                CheckResult(
                    name="wheel_install",
                    status="fail",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"python -m venv failed (rc={r_venv.returncode})",
                    details={"stderr": _decode(r_venv.stderr).strip()[:300]},
                ),
                vpy,
                vcli,
            )
        r_pip = run_cmd(
            [
                str(vpy),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(staging_wh),
                "--no-build-isolation",
                "mindie-agent",
            ],
            env=env,
            timeout=90.0,
        )

    if r_pip.returncode != 0:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Offline wheel install failed (rc={r_pip.returncode})",
                details={"stderr": _decode(r_pip.stderr).strip()[:300]},
            ),
            vpy,
            vcli,
        )

    purity_code = (
        "import sys, sysconfig, mindie_agent; from pathlib import Path; "
        "assert Path(mindie_agent.__file__).resolve().is_relative_to("
        "Path(sysconfig.get_path('purelib')).resolve()), 'candidate import escaped wheel site-packages'; "
        "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules"
    )
    checkout = Path(__file__).resolve().parents[1]
    r_imp = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", purity_code],
                    env=env, cwd=checkout, timeout=15.0)
    if r_imp.returncode != 0 or r_imp.stdout:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Import purity check failed (rc={r_imp.returncode})",
                details={
                    "stdout": _decode(r_imp.stdout)[:200],
                    "stderr": _decode(r_imp.stderr).strip()[:200],
                },
            ),
            vpy,
            vcli,
        )

    r_doc = run_cmd(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "doctor", "--json"],
        env=env,
        cwd=root,
        timeout=15.0,
    )
    if r_doc.returncode != 0:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Read-only doctor --json failed (rc={r_doc.returncode})",
                details={"stderr": _decode(r_doc.stderr).strip()[:200]},
            ),
            vpy,
            vcli,
        )

    data_home = Path(env["MINDIE_DATA_HOME"])
    leaked_dbs = list(data_home.rglob("*.sqlite*")) if data_home.exists() else []
    if leaked_dbs:
        return (
            CheckResult(
                name="wheel_install",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary="Read-only doctor created SQLite files",
                details={"files": [str(p) for p in leaked_dbs]},
            ),
            vpy,
            vcli,
        )

    pass_details: dict[str, Any] = {
        "wheel_bytes": wheel_bytes,
        "max_bytes": MAX_WHEEL_BYTES,
        "venv": str(venv_dir),
        "doctor_zero_sqlite": True,
    }
    if unpacked_bytes is not None:
        pass_details["unpacked_bytes"] = unpacked_bytes
        pass_details["max_unpacked_bytes"] = MAX_WHEEL_UNPACKED_BYTES
    return (
        CheckResult(
            name="wheel_install",
            status="pass",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"Isolated wheel install & import purity OK ({wheel_bytes} B < 50 MiB)",
            details=pass_details,
        ),
        vpy,
        vcli,
    )


def _check_cold_start(
    cfg: VerifyConfig,
    vpy: Path,
    vcli: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> CheckResult:
    t0 = time.perf_counter()
    budget_ms = (
        cfg.cold_start_budget_ms
        if cfg.cold_start_budget_ms is not None
        else _default_cold_start_budget_ms(cfg.profile)
    )
    if cfg.profile == "win11" or os.name == "nt" or not vcli.is_file():
        cmd = [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "--version"]
    else:
        cmd = [str(vcli), "--version"]
    samples: list[float] = []
    version_seen = ""
    for _ in range(max(1, cfg.cold_start_runs)):
        s0 = time.perf_counter()
        proc = run_cmd(cmd, env=env, timeout=15.0)
        elapsed_ms = (time.perf_counter() - s0) * 1000.0
        out = _decode(proc.stdout).strip()
        if proc.returncode != 0 or not _VERSION_RE.match(out):
            return CheckResult(
                name="cold_start",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"mindie-agent --version failed (rc={proc.returncode})",
                details={"stdout": out[:120], "stderr": _decode(proc.stderr).strip()[:200]},
            )
        version_seen = out
        samples.append(elapsed_ms)

    med = statistics.median(samples)
    ok = med < budget_ms
    return CheckResult(
        name="cold_start",
        status="pass" if ok else "fail",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        summary=(
            f"{version_seen} median {med:.2f}ms "
            f"{'<' if ok else '>='} {budget_ms:.1f}ms ({len(samples)} runs)"
        ),
        details={
            "version": version_seen,
            "runs": len(samples),
            "min_ms": round(min(samples), 2),
            "median_ms": round(med, 2),
            "max_ms": round(max(samples), 2),
            "budget_ms": budget_ms,
        },
    )


def _check_mcp_handshake(
    cfg: VerifyConfig,
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> CheckResult:
    t0 = time.perf_counter()
    primary_host = PROFILE_HOSTS[cfg.profile][0]
    stdin_payload = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": f"verify-{cfg.profile}", "version": "1.0"},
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
                "params": {"name": "kb_query", "arguments": {"query": "aclgraph", "navigation_only": True}},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")

    proc = run_cmd(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "mcp", "serve", "--host", primary_host],
        env=env,
        input_bytes=stdin_payload,
        timeout=25.0,
    )
    if proc.returncode != 0:
        return CheckResult(
            name="mcp_handshake",
            status="fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"MCP stdio server exited rc={proc.returncode}",
            details={"stderr": _decode(proc.stderr).strip()[:300]},
        )

    raw_out = proc.stdout or b""
    if not raw_out or raw_out[:1] not in (b"{", b"C"):
        return CheckResult(
            name="mcp_handshake",
            status="fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"Polluted MCP first byte: {raw_out[:24]!r}",
            details={},
        )

    try:
        frames = [json.loads(line.decode("utf-8")) for line in raw_out.splitlines() if line.strip()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return CheckResult(
            name="mcp_handshake",
            status="fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=f"Invalid MCP JSON frame: {exc}",
            details={},
        )

    by_id = {frame.get("id"): frame for frame in frames if isinstance(frame, dict)}
    init_res = (by_id.get(1) or {}).get("result")
    list_res = (by_id.get(2) or {}).get("result")
    call_res = (by_id.get(3) or {}).get("result")
    if not isinstance(init_res, dict) or not isinstance(init_res.get("serverInfo"), dict):
        return CheckResult(
            name="mcp_handshake",
            status="fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary="Missing serverInfo in MCP initialize response",
            details={"init": init_res},
        )
    if not isinstance(list_res, dict) or not isinstance(list_res.get("tools"), list):
        return CheckResult(
            name="mcp_handshake",
            status="fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary="Missing tools list in MCP tools/list response",
            details={"tools_list": list_res},
        )

    tools = list_res["tools"]
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    compact = json.dumps({"tools": tools}, separators=(",", ":")).encode("utf-8")
    total_bytes = len(compact)
    est_tokens = math.ceil(total_bytes / 3.5)
    kb_bytes = sum(
        len(json.dumps(t, separators=(",", ":")).encode("utf-8"))
        for t in tools
        if isinstance(t, dict) and t.get("name") in ("kb_query", "kb_explain")
    )

    errors: list[str] = []
    if len(tools) != EXPECTED_MCP_TOOL_COUNT:
        errors.append(f"expected {EXPECTED_MCP_TOOL_COUNT} tools, got {len(tools)}")
    if "kb_query" not in names or "kb_explain" not in names:
        errors.append("missing kb_query/kb_explain")
    if "mindie_interrupt" in names or "remote_admin" in names:
        errors.append("hidden/admin tool leaked into tools/list")
    if total_bytes > MAX_TOOLS_LIST_BYTES or est_tokens > MAX_TOOLS_LIST_TOKENS:
        errors.append(f"tools/list budget exceeded ({total_bytes} B / {est_tokens} tok)")
    if kb_bytes > MAX_KB_TOOLS_BYTES:
        errors.append(f"KB tools budget exceeded ({kb_bytes} B > {MAX_KB_TOOLS_BYTES} B)")
    if not isinstance(call_res, dict) or call_res.get("isError") is not False:
        errors.append("zero-_meta cold kb_query failed")

    return CheckResult(
        name="mcp_handshake",
        status="pass" if not errors else "fail",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        summary=(
            f"Plan delta handshake OK (--host {primary_host}: {len(tools)} tools, {total_bytes} B, ~{est_tokens} tok)"
            if not errors
            else "; ".join(errors)
        ),
        details={
            "host": primary_host,
            "tool_count": len(tools),
            "tools_bytes": total_bytes,
            "est_tokens": est_tokens,
            "kb_bytes": kb_bytes,
            "zero_meta_kb_ok": isinstance(call_res, dict) and call_res.get("isError") is False,
        },
    )


def _check_host_dry_run_surfaces(
    cfg: VerifyConfig,
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    watched_roots = [
        Path(env["HOME"]),
        Path(env["MINDIE_CONFIG_HOME"]),
        Path(env["MINDIE_DATA_HOME"]),
    ]
    for host_id in PROFILE_HOSTS[cfg.profile]:
        t0 = time.perf_counter()
        before = _snapshot_tree(watched_roots)
        proc = run_cmd(
            [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "install", "--host", host_id, "--dry-run", "--json"],
            env=env,
            timeout=15.0,
        )
        after = _snapshot_tree(watched_roots)
        created = sorted(after - before)
        expected_hooks = 1 if host_id == "codex" else 0
        if proc.returncode != 0:
            results.append(
                CheckResult(
                    name=f"host_dry_run:{host_id}",
                    status="fail",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"install --host {host_id} --dry-run failed (rc={proc.returncode})",
                    details={"stderr": _decode(proc.stderr).strip()[:250]},
                )
            )
            continue
        try:
            payload = _extract_last_json_object(_decode(proc.stdout))
        except ValueError as exc:
            results.append(
                CheckResult(
                    name=f"host_dry_run:{host_id}",
                    status="fail",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"install --host {host_id} --dry-run emitted invalid JSON: {exc}",
                    details={},
                )
            )
            continue

        plan_container = payload.get("plan") if isinstance(payload.get("plan"), dict) else payload
        plans = plan_container.get("host_plans") or plan_container.get("plans") or []
        plan_entry = next((p for p in plans if isinstance(p, dict) and p.get("host_id") == host_id), None)
        errors: list[str] = []
        if created:
            errors.append(f"non-zero disk writes during dry-run: {created[:3]}")
        if plan_entry is None:
            errors.append(f"missing host_plan entry for {host_id}")
        else:
            hooks_cnt = plan_entry.get("hooks_count")
            if hooks_cnt != expected_hooks:
                errors.append(f"hooks_count={hooks_cnt} != expected {expected_hooks}")
            mcp_cmd = plan_entry.get("mcp_command") or []
            for tok in mcp_cmd:
                norm = str(tok).replace("\\", "/")
                if "/runtimes/" in norm or "/generations/" in norm:
                    errors.append(f"generational path leaked in mcp_command: {tok}")

        results.append(
            CheckResult(
                name=f"host_dry_run:{host_id}",
                status="pass" if not errors else "fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=(
                    f"{HOST_DISPLAY_NAMES[host_id]} ({host_id}) dry-run OK (0 writes, hooks={expected_hooks})"
                    if not errors
                    else "; ".join(errors)
                ),
                details={
                    "host_id": host_id,
                    "display_name": HOST_DISPLAY_NAMES[host_id],
                    "zero_writes": not created,
                    "expected_hooks": expected_hooks,
                },
            )
        )
    return results


def _check_mac_profile(
    root: Path,
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> list[CheckResult]:
    t0 = time.perf_counter()
    node_bin = shutil.which("node")
    if node_bin is None:
        return [
            CheckResult(
                name="mac_dsh_void_apply",
                status="skipped",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary="Skipped DSH index.mjs void apply() check (node not found in PATH)",
                details={"node_present": False},
            )
        ]

    dsh_dir = root / "dsh_void_check"
    dsh_dir.mkdir(parents=True, exist_ok=True)
    export_code = (
        "from pathlib import Path; import sys; "
        "from mindie_agent.install.plugins_gen import compile_host_plugin, load_ssot; "
        "bundle = compile_host_plugin('dsh', ssot=load_ssot()); "
        "Path(sys.argv[1]).write_text(bundle['index.mjs'], encoding='utf-8')"
    )
    index_mjs = dsh_dir / "index.mjs"
    r_gen = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", export_code, str(index_mjs)], env=env, timeout=15.0)
    if r_gen.returncode != 0 or not index_mjs.is_file():
        return [
            CheckResult(
                name="mac_dsh_void_apply",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Failed to compile DSH index.mjs from wheel (rc={r_gen.returncode})",
                details={"stderr": _decode(r_gen.stderr).strip()[:250]},
            )
        ]

    stub_mjs = dsh_dir / "stub_mcp.mjs"
    stub_mjs.write_text("export default { name: 'stub-mcp', apply() {} };\n", encoding="utf-8")
    node_probe = (
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const mcpUrl = pathToFileURL(process.argv[2]).href;\n"
        "const mockCtx = { agents: { list: () => [] }, on() {}, effect() {} };\n"
        "const ret = await mod.apply(mockCtx, { mcpPluginUrl: mcpUrl });\n"
        "if (ret !== undefined) {\n"
        "  console.error('apply() must return undefined, got:', JSON.stringify(ret));\n"
        "  process.exit(1);\n"
        "}\n"
        "console.log(JSON.stringify({ ok: true, return_type: typeof ret }));\n"
    )
    r_node = run_cmd(
        [node_bin, "--input-type=module", "-e", node_probe, str(index_mjs), str(stub_mjs)],
        env=env,
        timeout=15.0,
    )
    ok = r_node.returncode == 0
    return [
        CheckResult(
            name="mac_dsh_void_apply",
            status="pass" if ok else "fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=(
                "DSH index.mjs apply() returns undefined (Cordis safeCollect compatible)"
                if ok
                else f"DSH index.mjs apply() returned non-void (rc={r_node.returncode})"
            ),
            details={
                "node": node_bin,
                "stdout": _decode(r_node.stdout).strip()[:200],
                "stderr": _decode(r_node.stderr).strip()[:200],
            },
        )
    ]


def _check_wsl2_profile(
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    # 1. OMP G1-G4 gates via installed wheel
    t0 = time.perf_counter()
    omp_code = """
import json
from mindie_agent.install.plugins_gen import compile_host_plugin, load_ssot

bundle = compile_host_plugin("omp", ssot=load_ssot())
banned_g1_code = ("os.execve", '"python3"', "'python3'", ".local/share", "SIGTERM", "systemd")
banned_g1_paths = ("/runtimes/", "/generations/")
banned_g3 = ("bun:sqlite", "/mindie-capture", "mindie_local_search", "experience.py", "omp_transcript.py")
g1_hits = []
g3_hits = []
for rel, text in bundle.items():
    banned_g1 = banned_g1_paths if rel.endswith(".md") else banned_g1_paths + banned_g1_code
    for tok in banned_g1:
        if tok in text:
            g1_hits.append(f"{rel}:{tok}")
    for tok in banned_g3:
        if tok in text:
            g3_hits.append(f"{rel}:{tok}")
assert not g1_hits, f"G1 failed: {g1_hits}"
assert not g3_hits, f"G3 failed: {g3_hits}"
assert "hooks.json" not in bundle, "G3 failed: hooks.json present"

mcp_cfg = json.loads(bundle[".mcp.json"])
srv = mcp_cfg["mcpServers"]["mindie-agent"]
assert srv["timeout"] == 660000, f"G2 timeout mismatch: {srv.get('timeout')}"
assert "--host" in srv["args"] and "omp" in srv["args"], f"G2 args missing --host omp: {srv['args']}"
env_vars = set(srv.get("envVars") or [])
for req in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"):
    assert req in env_vars, f"G2 missing envVar {req}"

pkg_cfg = json.loads(bundle["package.json"])
assert pkg_cfg.get("omp", {}).get("extensions") == ["./index.ts"], f"G3 extensions mismatch: {pkg_cfg}"
print(json.dumps({"ok": True, "files": sorted(bundle), "timeout": srv["timeout"]}))
"""
    r_omp = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", omp_code], env=env, timeout=15.0)
    results.append(
        CheckResult(
            name="wsl2_omp_gates_g1_g4",
            status="pass" if r_omp.returncode == 0 else "fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=(
                "OMP G1-G4 gates passed (timeout=660000, extensions=['./index.ts'], 0 relics)"
                if r_omp.returncode == 0
                else f"OMP G1-G4 gate failed (rc={r_omp.returncode})"
            ),
            details={"stderr": _decode(r_omp.stderr).strip()[:250]},
        )
    )

    # 2. WSL2 DrvFS SQLite guard verification (live WSL2 /mnt/c check; honest skip on non-WSL2 hosts)
    t1 = time.perf_counter()
    drvfs_code = """
import json
import uuid
from pathlib import Path
from mindie_agent.core.outcome import DrvFSUnsupportedError
from mindie_agent.core.platform import PlatformKind, current_platform, is_wsl_drvfs
from mindie_agent.core.sqlite import open_database

if current_platform() is not PlatformKind.WSL2 or not Path("/mnt/c").exists():
    print(json.dumps({"ok": True, "skipped": True, "reason": "not_wsl2_host"}))
else:
    probe_path = Path(f"/mnt/c/mindie-drvfs-probe-{uuid.uuid4().hex[:8]}.sqlite3")
    assert not probe_path.exists(), f"Unexpected pre-existing probe path: {probe_path}"
    assert is_wsl_drvfs(probe_path), f"Real WSL2 /mnt/c path not detected as DrvFS: {probe_path}"
    try:
        open_database(probe_path)
    except DrvFSUnsupportedError as exc:
        assert int(exc.exit_code) == 10, f"expected exit 10, got {exc.exit_code}"
    else:
        raise AssertionError("open_database did not raise DrvFSUnsupportedError on real WSL2 DrvFS path")
    zero_writes = not probe_path.exists()
    assert zero_writes, f"open_database left stray file on /mnt/c: {probe_path}"
    print(json.dumps({"ok": True, "live_wsl_mnt_c": True, "exit_code": 10, "zero_writes": zero_writes}))
"""
    r_drvfs = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", drvfs_code], env=env, timeout=15.0)
    drvfs_stdout = _decode(r_drvfs.stdout).strip()
    drvfs_stderr = _decode(r_drvfs.stderr).strip()
    drvfs_status: StatusKind = "fail"
    drvfs_summary = f"WSL2 DrvFS SQLite guard check failed (rc={r_drvfs.returncode})"
    if r_drvfs.returncode == 0:
        try:
            drvfs_payload = _extract_last_json_object(drvfs_stdout)
        except ValueError as exc:
            drvfs_summary = f"WSL2 DrvFS SQLite guard returned invalid JSON: {exc}"
        else:
            if drvfs_payload.get("ok") is True and drvfs_payload.get("skipped") is True:
                drvfs_status = "skipped"
                reason = str(drvfs_payload.get("reason") or "not_wsl2_host")
                drvfs_summary = f"Skipped WSL2 DrvFS SQLite guard ({reason}; requires real WSL2 /mnt/c)"
            elif (
                drvfs_payload.get("ok") is True
                and drvfs_payload.get("live_wsl_mnt_c") is True
                and drvfs_payload.get("exit_code") == 10
                and drvfs_payload.get("zero_writes") is True
            ):
                drvfs_status = "pass"
                drvfs_summary = (
                    "WSL2 DrvFS SQLite guard rejects real /mnt/c with DrvFSUnsupportedError (exit 10, zero writes)"
                )
            else:
                drvfs_summary = (
                    "WSL2 DrvFS SQLite guard payload failed structural contract "
                    f"(payload={json.dumps(drvfs_payload, separators=(',', ':'))[:180]})"
                )
    results.append(
        CheckResult(
            name="wsl2_drvfs_sqlite_guard",
            status=drvfs_status,
            duration_ms=(time.perf_counter() - t1) * 1000.0,
            summary=drvfs_summary,
            details={
                "stdout": drvfs_stdout[:200],
                "stderr": drvfs_stderr[:200],
            },
        )
    )
    return results


def _check_win11_profile(
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    # 1. Win11 SAC <50L shim & signed python.exe command verification
    t0 = time.perf_counter()
    shim_code = """
import ast, json
from pathlib import Path
from mindie_agent.core.platform import PlatformKind
from mindie_agent.install.shim import MAX_SHIM_LINES, build_host_mcp_command, render_shim_source

src = render_shim_source()
lines = src.splitlines()
ast.parse(src)
assert len(lines) < MAX_SHIM_LINES, f"shim too long: {len(lines)} >= {MAX_SHIM_LINES}"
assert "LockFileEx" in src, "missing Win32 LockFileEx"
assert "0x08000000" in src, "missing CREATE_NO_WINDOW constant"
win_cmd = build_host_mcp_command(
    "wb",
    shim_path=Path("C:/ProgramData/mindie-agent/current/mindie_shim.py"),
    signed_python=Path("C:/Python312/python.exe"),
    platform_kind=PlatformKind.WIN32,
)
assert win_cmd[0].lower().endswith("python.exe"), f"Win32 command not signed python.exe: {win_cmd}"
assert "-B" in win_cmd and "-X" in win_cmd and "utf8" in win_cmd, f"missing -B -X utf8: {win_cmd}"
assert any("current" in str(t) and "mindie_shim.py" in str(t) for t in win_cmd), f"missing stable shim: {win_cmd}"
print(json.dumps({"ok": True, "shim_lines": len(lines), "win_cmd": list(win_cmd)}))
"""
    r_shim = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", shim_code], env=env, timeout=15.0)
    results.append(
        CheckResult(
            name="win11_sac_shim_lt50l",
            status="pass" if r_shim.returncode == 0 else "fail",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            summary=(
                "Win11 SAC <50L shim & signed python.exe -B -X utf8 command verified"
                if r_shim.returncode == 0
                else f"Win11 SAC shim check failed (rc={r_shim.returncode})"
            ),
            details={"stdout": _decode(r_shim.stdout).strip()[:220], "stderr": _decode(r_shim.stderr).strip()[:220]},
        )
    )

    # 2. Nested Job Object & CREATE_NO_WINDOW check
    t1 = time.perf_counter()
    job_code = """
import json, sys
from mindie_agent.core import process as proc_mod
from mindie_agent.core.outcome import Deadline, OutcomeState

assert proc_mod._WIN_CREATE_NO_WINDOW == 0x08000000
assert proc_mod._WIN_CREATE_SUSPENDED == 0x00000004
assert proc_mod._WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE == 0x00002000
res = proc_mod.run_owned(
    proc_mod.ProcessSpec(
        argv=(sys.executable, "-I", "-c", "print('windowless-ok')"),
        deadline=Deadline.from_timeout(10.0),
    )
)
assert res.outcome is OutcomeState.SUCCEEDED and b"windowless-ok" in res.stdout
print(json.dumps({"ok": True, "create_no_window": hex(proc_mod._WIN_CREATE_NO_WINDOW)}))
"""
    r_job = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", job_code], env=env, timeout=15.0)
    results.append(
        CheckResult(
            name="win11_nested_job_no_window",
            status="pass" if r_job.returncode == 0 else "fail",
            duration_ms=(time.perf_counter() - t1) * 1000.0,
            summary=(
                "Windowless nested Job Object (KILL_ON_JOB_CLOSE + CREATE_NO_WINDOW) verified"
                if r_job.returncode == 0
                else f"Windowless Job Object check failed (rc={r_job.returncode})"
            ),
            details={"stderr": _decode(r_job.stderr).strip()[:220]},
        )
    )

    # 3. WorkBuddy (wb) multi-manifest check
    t2 = time.perf_counter()
    wb_code = """
import json
from mindie_agent.install.plugins_gen import compile_host_plugin, load_ssot

ssot = load_ssot()
wb_spec = ssot.hosts["wb"]
assert len(wb_spec.hooks) == 0, f"wb hooks must be empty: {wb_spec.hooks}"
assert wb_spec.extra["min_workbuddy_version"] == "5.0.0"
bundle = compile_host_plugin("wb", ssot=ssot)
assert "hooks.json" not in bundle
print(json.dumps({"ok": True, "wb_files": sorted(bundle)}))
"""
    r_wb = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", wb_code], env=env, timeout=15.0)
    results.append(
        CheckResult(
            name="win11_workbuddy_manifest",
            status="pass" if r_wb.returncode == 0 else "fail",
            duration_ms=(time.perf_counter() - t2) * 1000.0,
            summary=(
                "WorkBuddy (wb) zero-hook multi-manifest bundle verified (min_version=5.0.0)"
                if r_wb.returncode == 0
                else f"WorkBuddy manifest check failed (rc={r_wb.returncode})"
            ),
            details={"stderr": _decode(r_wb.stderr).strip()[:220]},
        )
    )
    return results


def _check_ascend_profile(
    cfg: VerifyConfig,
    vpy: Path,
    env: dict[str, str],
    run_cmd: RunnerFn,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    # 1. Offline 506-unit KB query check
    t0 = time.perf_counter()
    if cfg.corpora is None:
        results.append(
            CheckResult(
                name="ascend_kb_506_offline",
                status="skipped",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary="Skipped 506-unit offline KB query (pass --corpora <path> to enable)",
                details={},
            )
        )
    elif not cfg.corpora.is_dir():
        results.append(
            CheckResult(
                name="ascend_kb_506_offline",
                status="fail",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                summary=f"Corpora path is not a directory: {cfg.corpora}",
                details={"corpora": str(cfg.corpora)},
            )
        )
    else:
        manifest_path = cfg.corpora / "corpus-manifest.json"
        unit_count = None
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                unit_count = manifest.get("unit_count")
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError):
                unit_count = None
        kb_env = dict(env)
        kb_env["MINDIE_KB_FEEDS_ROOT"] = str(cfg.corpora)
        r_kb = run_cmd(
            [
                str(vpy),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-m",
                "mindie_agent",
                "kb",
                "query",
                "HCCL timeout",
                "--navigation-only",
                "--feeds-root",
                str(cfg.corpora),
                "--json",
            ],
            env=kb_env,
            timeout=20.0,
        )
        if r_kb.returncode != 0:
            results.append(
                CheckResult(
                    name="ascend_kb_506_offline",
                    status="fail",
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"Offline KB query failed (rc={r_kb.returncode})",
                    details={"stderr": _decode(r_kb.stderr).strip()[:250]},
                )
            )
        else:
            try:
                kb_payload = _extract_last_json_object(_decode(r_kb.stdout))
                cards = kb_payload.get("cards") or kb_payload.get("results") or []
                count_ok = unit_count is None or unit_count == EXPECTED_CORPORA_UNITS
                ok = bool(cards) and count_ok
                results.append(
                    CheckResult(
                        name="ascend_kb_506_offline",
                        status="pass" if ok else "fail",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        summary=(
                            f"Offline KB query OK (units={unit_count or EXPECTED_CORPORA_UNITS}, cards={len(cards)})"
                            if ok
                            else f"Offline KB query mismatch (units={unit_count}, cards={len(cards)})"
                        ),
                        details={"unit_count": unit_count, "cards_returned": len(cards)},
                    )
                )
            except ValueError as exc:
                results.append(
                    CheckResult(
                        name="ascend_kb_506_offline",
                        status="fail",
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        summary=f"Invalid KB JSON output: {exc}",
                        details={},
                    )
                )

    # 2. Pure-stdlib remote slim-moe payload & CLI surface wiring (check env/checkpoint, dbg triage/slim-moe)
    t1 = time.perf_counter()
    slim_code = """
import ast
import json
from mindie_agent.debugger.slim_moe import build_remote_slim_moe_script

script = build_remote_slim_moe_script()
tree = ast.parse(script)
forbidden = []
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        forbidden.extend(
            alias.name
            for alias in node.names
            if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent.")
        )
    elif isinstance(node, ast.ImportFrom) and node.module and (
        node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
    ):
        forbidden.append(node.module)
assert not forbidden, f"build_remote_slim_moe_script imports mindie_agent on remote host: {forbidden!r}"
print(json.dumps({"ok": True, "script_bytes": len(script)}))
"""
    r_slim = run_cmd([str(vpy), "-I", "-B", "-X", "utf8", "-c", slim_code], env=env, timeout=15.0)
    cli_surfaces = (
        ("check", "env"),
        ("check", "checkpoint"),
        ("dbg", "triage"),
        ("dbg", "slim-moe"),
    )
    missing_surfaces: list[str] = []
    for sub_a, sub_b in cli_surfaces:
        r_help = run_cmd(
            [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", sub_a, sub_b, "--help"],
            env=env,
            timeout=15.0,
        )
        if r_help.returncode != 0:
            missing_surfaces.append(f"{sub_a} {sub_b} (rc={r_help.returncode})")

    dbg_ok = r_slim.returncode == 0 and not missing_surfaces
    results.append(
        CheckResult(
            name="ascend_remote_preflight_and_dbg",
            status="pass" if dbg_ok else "fail",
            duration_ms=(time.perf_counter() - t1) * 1000.0,
            summary=(
                "Remote check env/checkpoint & dbg triage/slim-moe surfaces OK (pure-stdlib remote slim-moe)"
                if dbg_ok
                else f"Remote preflight/dbg surface check failed (slim_rc={r_slim.returncode}, missing={missing_surfaces})"
            ),
            details={
                "slim_moe_pure_stdlib": r_slim.returncode == 0,
                "missing_cli_surfaces": missing_surfaces,
                "stderr": _decode(r_slim.stderr).strip()[:250],
            },
        )
    )

    # 3. Live remote SSH probe, container inspect, HostQueue lease isolation, remote check env
    if not cfg.remote_host:
        for name, label in (
            ("ascend_remote_probe", "remote SSH probe"),
            ("ascend_container_readiness", "container bind readiness"),
            ("ascend_hostqueue_lease_isolation", "isolated HostQueue lease lifecycle"),
            ("ascend_remote_check_env", "remote check env --check-shm"),
        ):
            results.append(
                CheckResult(
                    name=name,
                    status="skipped",
                    duration_ms=0.0,
                    summary=f"Skipped {label} (pass --remote-host <alias> to run live cluster check)",
                    details={},
                )
            )
        return results

    alias = cfg.remote_host
    hq_dir = cfg.host_state_dir or f"/tmp/mindie-verify-{uuid.uuid4().hex[:8]}/hq"
    if hq_dir.rstrip("/") in FORBIDDEN_STATE_DIRS:
        results.append(
            CheckResult(
                name="ascend_hostqueue_lease_isolation",
                status="fail",
                duration_ms=0.0,
                summary=f"Refusing shared HostQueue dir {hq_dir}; use an isolated /tmp/mindie-verify-*/hq path",
                details={"host_state_dir": hq_dir},
            )
        )
        return results

    # 3a. Remote probe (structural JSON contract validation)
    tp = time.perf_counter()
    r_probe = run_cmd(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "probe", alias, "--json"],
        env=env,
        timeout=30.0,
    )
    probe_ok = False
    probe_err = f"Remote SSH probe failed on {alias} (rc={r_probe.returncode})"
    if r_probe.returncode == 0:
        try:
            probe_obj = _extract_last_json_object(_decode(r_probe.stdout))
        except ValueError as exc:
            probe_err = f"Remote SSH probe returned invalid JSON on {alias}: {exc}"
        else:
            effective_probe = probe_obj
            spill_path = probe_obj.get("full_output_path")
            if probe_obj.get("truncated") is True and isinstance(spill_path, str) and spill_path.strip():
                try:
                    sp = Path(spill_path).expanduser().resolve()
                    data_home_raw = env.get("MINDIE_DATA_HOME")
                    allowed_root = Path(data_home_raw).expanduser().resolve() if data_home_raw else sp.parent
                    if sp.is_relative_to(allowed_root) and sp.is_file():
                        loaded_spill = json.loads(sp.read_text(encoding="utf-8"))
                        if isinstance(loaded_spill, dict):
                            effective_probe = loaded_spill
                except TimeoutError:
                    raise
                except (OSError, ValueError):
                    pass
            snap = effective_probe.get("snapshot")
            hosts = snap.get("hosts") if isinstance(snap, dict) else None
            has_reachable_host = isinstance(hosts, list) and any(
                isinstance(h, dict) and h.get("reachable") is True and isinstance(h.get("devices"), list)
                for h in hosts
            )
            if (
                effective_probe.get("ok") is True
                and effective_probe.get("command") == "probe"
                and has_reachable_host
            ):
                probe_ok = True
            else:
                probe_err = f"Remote SSH probe JSON contract invalid on {alias}"
    results.append(
        CheckResult(
            name="ascend_remote_probe",
            status="pass" if probe_ok else "fail",
            duration_ms=(time.perf_counter() - tp) * 1000.0,
            summary=f"Remote SSH probe succeeded on {alias}" if probe_ok else probe_err,
            details={"remote_host": alias, "stderr": _decode(r_probe.stderr).strip()[:200]},
        )
    )

    # 3b. Container inspect (structural JSON contract validation)
    tc = time.perf_counter()
    resolved_ctr_name = cfg.container_name
    if not resolved_ctr_name and cfg.machines_file is not None:
        try:
            raw_machines = json.loads(Path(cfg.machines_file).read_text(encoding="utf-8"))
            machines_list = (
                raw_machines.get("machines")
                if isinstance(raw_machines, dict) and isinstance(raw_machines.get("machines"), list)
                else (raw_machines if isinstance(raw_machines, list) else [])
            )
            alias_entry = next(
                (m for m in machines_list if isinstance(m, dict) and m.get("alias") == alias),
                None,
            )
            if isinstance(alias_entry, dict):
                own_ctr = alias_entry.get("container")
                if isinstance(own_ctr, dict) and isinstance(own_ctr.get("name"), str) and own_ctr["name"].strip():
                    resolved_ctr_name = own_ctr["name"].strip()
                elif isinstance(alias_entry.get("ssh_host"), str):
                    host_key = alias_entry["ssh_host"]
                    for sib in machines_list:
                        if not isinstance(sib, dict) or sib.get("ssh_host") != host_key:
                            continue
                        sib_ctr = sib.get("container")
                        if isinstance(sib_ctr, dict) and isinstance(sib_ctr.get("name"), str) and sib_ctr["name"].strip():
                            resolved_ctr_name = sib_ctr["name"].strip()
                            break
        except TimeoutError:
            raise
        except (OSError, ValueError):
            pass

    ctr_cmd = [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "container", "inspect", alias]
    if resolved_ctr_name:
        ctr_cmd.extend(["--name", resolved_ctr_name])
    ctr_cmd.append("--json")
    r_ctr = run_cmd(
        ctr_cmd,
        env=env,
        timeout=30.0,
    )
    ctr_ok = False
    ctr_err = f"Container inspect failed on {alias} (rc={r_ctr.returncode})"
    if r_ctr.returncode == 0:
        try:
            ctr_obj = _extract_last_json_object(_decode(r_ctr.stdout))
        except ValueError as exc:
            ctr_err = f"Container inspect returned invalid JSON on {alias}: {exc}"
        else:
            ctr_info = ctr_obj.get("container")
            ctr_name = ctr_info.get("container_name") if isinstance(ctr_info, dict) else None
            if (
                ctr_obj.get("ok") is True
                and ctr_obj.get("command") == "container inspect"
                and isinstance(ctr_info, dict)
                and ctr_info.get("exists") is True
                and isinstance(ctr_name, str)
                and bool(ctr_name.strip())
            ):
                ctr_ok = True
            else:
                ctr_err = f"Container inspect JSON contract invalid on {alias}"
    results.append(
        CheckResult(
            name="ascend_container_readiness",
            status="pass" if ctr_ok else "fail",
            duration_ms=(time.perf_counter() - tc) * 1000.0,
            summary=f"Container inspect readiness OK on {alias}" if ctr_ok else ctr_err,
            details={"remote_host": alias, "stderr": _decode(r_ctr.stderr).strip()[:200]},
        )
    )

    # 3c. Isolated HostQueue acquire -> status -> release (always releases in finally)
    tl = time.perf_counter()
    lease_id: str | None = None
    fence_token: int | None = None
    coordination_epoch: str | None = None
    lease_err: str | None = None
    try:
        r_acq = run_cmd(
            [
                str(vpy),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-m",
                "mindie_agent",
                "lease",
                "acquire",
                alias,
                "--count",
                "1",
                "--ttl",
                "60",
                "--host-state-dir",
                hq_dir,
                "--json",
            ],
            env=env,
            timeout=30.0,
        )
        if r_acq.returncode != 0:
            lease_err = f"lease acquire failed (rc={r_acq.returncode})"
        else:
            acq_obj = _extract_last_json_object(_decode(r_acq.stdout))
            receipt = acq_obj.get("receipt") if isinstance(acq_obj.get("receipt"), dict) else acq_obj
            lease_id = str(receipt.get("lease_id") or "") or None
            raw_fence = receipt.get("fence_token")
            fence_token = int(raw_fence) if raw_fence is not None else None
            raw_epoch = receipt.get("coordination_epoch")
            coordination_epoch = str(raw_epoch).strip() if isinstance(raw_epoch, str) and raw_epoch.strip() else None
            if not lease_id:
                lease_err = "lease acquire returned no lease_id"
            else:
                r_st = run_cmd(
                    [
                        str(vpy),
                        "-I",
                        "-B",
                        "-X",
                        "utf8",
                        "-m",
                        "mindie_agent",
                        "lease",
                        "status",
                        alias,
                        "--lease-id",
                        lease_id,
                        "--host-state-dir",
                        hq_dir,
                        "--json",
                    ],
                    env=env,
                    timeout=20.0,
                )
                if r_st.returncode != 0:
                    lease_err = f"lease status failed (rc={r_st.returncode})"
    except ValueError as exc:
        lease_err = f"invalid lease JSON: {exc}"
    finally:
        if lease_id is not None:
            rel_cmd = [
                str(vpy),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-m",
                "mindie_agent",
                "lease",
                "release",
                alias,
                lease_id,
                "--host-state-dir",
                hq_dir,
                "--json",
            ]
            if fence_token is not None:
                rel_cmd.extend(["--fence-token", str(fence_token)])
            if coordination_epoch is not None:
                rel_cmd.extend(["--epoch", coordination_epoch])
            r_rel = run_cmd(rel_cmd, env=env, timeout=20.0)
            if r_rel.returncode != 0 and lease_err is None:
                lease_err = f"lease release failed (rc={r_rel.returncode})"

    results.append(
        CheckResult(
            name="ascend_hostqueue_lease_isolation",
            status="pass" if lease_err is None else "fail",
            duration_ms=(time.perf_counter() - tl) * 1000.0,
            summary=(
                f"Isolated HostQueue acquire -> status -> release OK ({hq_dir})"
                if lease_err is None
                else lease_err
            ),
            details={"host_state_dir": hq_dir, "lease_id": lease_id},
        )
    )

    # 3d. Remote check env --check-shm (structural mindie-env-preflight/1 JSON contract validation)
    te = time.perf_counter()
    r_env = run_cmd(
        [str(vpy), "-I", "-B", "-X", "utf8", "-m", "mindie_agent", "check", "env", alias, "--check-shm", "--json"],
        env=env,
        timeout=30.0,
    )
    env_ok = False
    env_err = f"Remote check env failed on {alias} (rc={r_env.returncode})"
    if r_env.returncode == 0:
        try:
            env_obj = _extract_last_json_object(_decode(r_env.stdout))
        except ValueError as exc:
            env_err = f"Remote check env returned invalid JSON on {alias}: {exc}"
        else:
            if (
                env_obj.get("schema") == "mindie-env-preflight/1"
                and env_obj.get("valid") is True
                and env_obj.get("status") in ("ok", "warning")
                and isinstance(env_obj.get("conflicts"), list)
                and isinstance(env_obj.get("stale_hccl_shm"), list)
                and env_obj.get("deletion_authorized") is False
            ):
                env_ok = True
            else:
                env_err = f"Remote check env JSON contract invalid on {alias}"
    results.append(
        CheckResult(
            name="ascend_remote_check_env",
            status="pass" if env_ok else "fail",
            duration_ms=(time.perf_counter() - te) * 1000.0,
            summary=f"Remote check env --check-shm succeeded on {alias}" if env_ok else env_err,
            details={"remote_host": alias, "stderr": _decode(r_env.stderr).strip()[:200]},
        )
    )
    return results


def _build_dry_run_checks(cfg: VerifyConfig) -> list[CheckResult]:
    budget_ms = (
        cfg.cold_start_budget_ms
        if cfg.cold_start_budget_ms is not None
        else _default_cold_start_budget_ms(cfg.profile)
    )
    wheel_exists = cfg.wheel.is_file()
    wheel_bytes = cfg.wheel.stat().st_size if wheel_exists else None
    checks: list[CheckResult] = [
        CheckResult(
            name="wheel_install",
            status="dry_run",
            duration_ms=0.0,
            summary=f"[dry-run] Would install wheel into isolated temp venv ({cfg.wheel.name})",
            details={
                "wheel": str(cfg.wheel),
                "wheel_exists": wheel_exists,
                "wheel_bytes": wheel_bytes,
                "max_bytes": MAX_WHEEL_BYTES,
                "max_unpacked_bytes": MAX_WHEEL_UNPACKED_BYTES,
                "zero_writes": True,
            },
        ),
        CheckResult(
            name="cold_start",
            status="dry_run",
            duration_ms=0.0,
            summary=f"[dry-run] Would run {cfg.cold_start_runs}x mindie-agent --version (budget <{budget_ms:.1f}ms)",
            details={"runs": cfg.cold_start_runs, "budget_ms": budget_ms},
        ),
        CheckResult(
            name="mcp_handshake",
            status="dry_run",
            duration_ms=0.0,
            summary=(
                f"[dry-run] Would verify Plan delta MCP initialize + tools/list "
                f"({EXPECTED_MCP_TOOL_COUNT} tools, <={MAX_TOOLS_LIST_BYTES} B, zero _meta)"
            ),
            details={
                "host": PROFILE_HOSTS[cfg.profile][0],
                "expected_tools": EXPECTED_MCP_TOOL_COUNT,
                "max_bytes": MAX_TOOLS_LIST_BYTES,
            },
        ),
    ]
    for host_id in PROFILE_HOSTS[cfg.profile]:
        hooks = 1 if host_id == "codex" else 0
        checks.append(
            CheckResult(
                name=f"host_dry_run:{host_id}",
                status="dry_run",
                duration_ms=0.0,
                summary=f"[dry-run] Would run mindie-agent install --host {host_id} --dry-run --json (hooks={hooks})",
                details={"host_id": host_id, "display_name": HOST_DISPLAY_NAMES[host_id], "expected_hooks": hooks},
            )
        )

    if cfg.profile == "mac":
        checks.append(
            CheckResult(
                name="mac_dsh_void_apply",
                status="dry_run",
                duration_ms=0.0,
                summary="[dry-run] Would verify compiled DSH index.mjs apply() returns undefined via Node ESM",
                details={"node_present": shutil.which("node") is not None},
            )
        )
    elif cfg.profile == "wsl2":
        checks.extend(
            [
                CheckResult(
                    name="wsl2_omp_gates_g1_g4",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify OMP G1-G4 gates (timeout=660000, ./index.ts, 0 relics)",
                    details={},
                ),
                CheckResult(
                    name="wsl2_drvfs_sqlite_guard",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify WSL2 DrvFS /mnt/c SQLite guard raises DrvFSUnsupportedError (exit 10)",
                    details={},
                ),
            ]
        )
    elif cfg.profile == "win11":
        checks.extend(
            [
                CheckResult(
                    name="win11_sac_shim_lt50l",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify Win11 SAC <50L shim, LockFileEx, and signed python.exe -B -X utf8",
                    details={},
                ),
                CheckResult(
                    name="win11_nested_job_no_window",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify nested Job Object (KILL_ON_JOB_CLOSE) and CREATE_NO_WINDOW",
                    details={},
                ),
                CheckResult(
                    name="win11_workbuddy_manifest",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify WorkBuddy (wb) zero-hook multi-manifest bundle (min 5.0.0)",
                    details={},
                ),
            ]
        )
    elif cfg.profile == "ascend":
        hq_dir = cfg.host_state_dir or "/tmp/mindie-verify-<run_id>/hq"
        checks.extend(
            [
                CheckResult(
                    name="ascend_kb_506_offline",
                    status="dry_run",
                    duration_ms=0.0,
                    summary=(
                        f"[dry-run] Would query {EXPECTED_CORPORA_UNITS}-unit offline KB at {cfg.corpora}"
                        if cfg.corpora
                        else "[dry-run] Offline 506-unit KB query skipped unless --corpora <path> is provided"
                    ),
                    details={"corpora": str(cfg.corpora) if cfg.corpora else None},
                ),
                CheckResult(
                    name="ascend_remote_preflight_and_dbg",
                    status="dry_run",
                    duration_ms=0.0,
                    summary="[dry-run] Would verify check env/checkpoint & dbg triage/slim-moe surfaces + pure-stdlib remote slim-moe",
                    details={},
                ),
                CheckResult(
                    name="ascend_remote_probe",
                    status="dry_run",
                    duration_ms=0.0,
                    summary=f"[dry-run] Would run mindie-agent probe {cfg.remote_host or '<alias>'} --json",
                    details={"remote_host": cfg.remote_host},
                ),
                CheckResult(
                    name="ascend_container_readiness",
                    status="dry_run",
                    duration_ms=0.0,
                    summary=f"[dry-run] Would run mindie-agent container inspect {cfg.remote_host or '<alias>'} --json",
                    details={"remote_host": cfg.remote_host},
                ),
                CheckResult(
                    name="ascend_hostqueue_lease_isolation",
                    status="dry_run",
                    duration_ms=0.0,
                    summary=f"[dry-run] Would run isolated HostQueue acquire->status->release ({hq_dir})",
                    details={"host_state_dir": hq_dir},
                ),
                CheckResult(
                    name="ascend_remote_check_env",
                    status="dry_run",
                    duration_ms=0.0,
                    summary=f"[dry-run] Would run mindie-agent check env {cfg.remote_host or '<alias>'} --check-shm --json",
                    details={"remote_host": cfg.remote_host},
                ),
            ]
        )
    return checks


def run_verification(
    cfg: VerifyConfig,
    *,
    run_cmd: RunnerFn = _default_run_cmd,
) -> dict[str, Any]:
    """Execute the verification suite for `cfg.profile` with guaranteed temp isolation & cleanup."""
    if cfg.profile not in PROFILES:
        raise ValueError(f"Unsupported profile {cfg.profile!r}; expected one of {PROFILES}")

    if cfg.dry_run:
        checks = _build_dry_run_checks(cfg)
        return _assemble_report(cfg, checks, temp_dir=None, temp_cleaned=True)

    temp_root = Path(tempfile.mkdtemp(prefix=f"mindie-verify-{cfg.profile}-"))
    temp_cleaned = False
    checks: list[CheckResult] = []
    try:
        env = _build_isolated_env(temp_root, machines_file=cfg.machines_file)
        install_res, vpy, vcli = _check_wheel_install(cfg, temp_root, env, run_cmd)
        checks.append(install_res)
        if install_res.status == "pass":
            checks.append(_check_cold_start(cfg, vpy, vcli, env, run_cmd))
            checks.append(_check_mcp_handshake(cfg, vpy, env, run_cmd))
            checks.extend(_check_host_dry_run_surfaces(cfg, vpy, env, run_cmd))
            if cfg.profile == "mac":
                checks.extend(_check_mac_profile(temp_root, vpy, env, run_cmd))
            elif cfg.profile == "wsl2":
                checks.extend(_check_wsl2_profile(vpy, env, run_cmd))
            elif cfg.profile == "win11":
                checks.extend(_check_win11_profile(vpy, env, run_cmd))
            elif cfg.profile == "ascend":
                checks.extend(_check_ascend_profile(cfg, vpy, env, run_cmd))
    finally:
        if not cfg.keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)
            temp_cleaned = not temp_root.exists()

    return _assemble_report(cfg, checks, temp_dir=str(temp_root), temp_cleaned=temp_cleaned)


def _assemble_report(
    cfg: VerifyConfig,
    checks: Sequence[CheckResult],
    *,
    temp_dir: str | None,
    temp_cleaned: bool,
) -> dict[str, Any]:
    passed = sum(1 for c in checks if c.status == "pass")
    failed = sum(1 for c in checks if c.status == "fail")
    skipped = sum(1 for c in checks if c.status == "skipped")
    dry_run_cnt = sum(1 for c in checks if c.status == "dry_run")
    return {
        "schema": SCHEMA_VERSION,
        "ok": failed == 0,
        "profile": cfg.profile,
        "dry_run": cfg.dry_run,
        "platform": platform.system().lower(),
        "wheel": str(cfg.wheel),
        "corpora": str(cfg.corpora) if cfg.corpora is not None else None,
        "remote_host": cfg.remote_host,
        "hosts": list(PROFILE_HOSTS[cfg.profile]),
        "temp_dir": temp_dir,
        "temp_cleaned": temp_cleaned,
        "summary": {
            "total": len(checks),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "dry_run": dry_run_cnt,
        },
        "checks": [c.to_dict() for c in checks],
    }


def _render_human_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"MindIE-Agent Host-Surface Verification ({report['profile']}, dry_run={report['dry_run']})",
        f"Wheel: {report['wheel']} | Hosts: {', '.join(report['hosts'])}",
        f"Result: {'PASS' if report['ok'] else 'FAIL'} "
        f"(total={s['total']}, pass={s['passed']}, fail={s['failed']}, skip={s['skipped']}, dry_run={s['dry_run']})",
    ]
    for chk in report["checks"]:
        lines.append(f"  [{chk['status'].upper():7s}] {chk['name']}: {chk['summary']}")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated 4-machine / 8-host surface verification for MindIE-Agent wheels.",
    )
    parser.add_argument("--profile", required=True, choices=PROFILES, help="Target machine profile.")
    parser.add_argument("--wheel", required=True, type=Path, help="Path to mindie_agent-*.whl.")
    parser.add_argument("--corpora", type=Path, default=None, help="Optional offline mindie-corpora root.")
    parser.add_argument("--remote-host", default=None, help="Optional Ascend remote host alias.")
    parser.add_argument("--container-name", default=None, help="Optional remote container name passed via --name to container inspect.")
    parser.add_argument("--wheelhouse-dir", type=Path, default=None, help="Optional offline dependency wheelhouse.")
    parser.add_argument("--machines-file", type=Path, default=None, help="Optional read-only machines.json seed.")
    parser.add_argument("--host-state-dir", default=None, help="Isolated remote HostQueue dir (never shared default).")
    parser.add_argument("--cold-start-runs", type=int, default=5, help="Number of --version cold-start trials.")
    parser.add_argument("--cold-start-budget-ms", type=float, default=None, help="Override median cold-start ms budget.")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan with zero disk writes.")
    parser.add_argument("--keep-temp", action="store_true", help="Retain isolated temp directory after run.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON report.")
    return parser


def main(argv: Sequence[str] | None = None, *, run_cmd: RunnerFn = _default_run_cmd) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = VerifyConfig(
        profile=args.profile,
        wheel=args.wheel,
        corpora=args.corpora,
        remote_host=args.remote_host,
        container_name=args.container_name,
        wheelhouse_dir=args.wheelhouse_dir,
        machines_file=args.machines_file,
        host_state_dir=args.host_state_dir,
        cold_start_runs=args.cold_start_runs,
        cold_start_budget_ms=args.cold_start_budget_ms,
        dry_run=args.dry_run,
        keep_temp=args.keep_temp,
        as_json=args.as_json,
    )
    report = run_verification(cfg, run_cmd=run_cmd)
    if cfg.as_json:
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(_render_human_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
